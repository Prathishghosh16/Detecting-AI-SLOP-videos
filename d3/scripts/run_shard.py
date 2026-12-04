#!/usr/bin/env python
"""Extract D3 per-frame features for one shard of the manifest.

    python scripts/run_shard.py --shard 0 --num-shards 8 --encoder xclip-b16 --out results/features

Per video: fetch from the remote zip (or --video-dir) -> ffmpeg 8 fps JPEGs -> crop/resize/
normalize -> encode -> delete the raw video. Crash-safe and idempotent:
  * features are flushed every --flush-every videos to part_XXXXX.npz (atomic rename);
  * ids found in existing parts or in failures.jsonl are skipped on restart;
  * --finalize merges parts into shard_XXX.npz (ids, n_frames, offsets, feats, meta).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import d3repro  # noqa: E402,F401
from d3repro.data.decode import DecodeConfig, InsufficientFrames, ffmpeg_version, load_clip  # noqa: E402
from d3repro.data.download import ZipSource, check_disk, free_gb  # noqa: E402
from d3repro.data.manifest import shard_ids  # noqa: E402

log = logging.getLogger("run_shard")


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--num-shards", type=int, required=True)
    p.add_argument("--encoder", default="xclip-b16")
    p.add_argument("--out", default="results/features")
    p.add_argument("--manifest", default="data/manifest.csv")
    p.add_argument("--config", default="configs/d3_xclip.yaml")
    p.add_argument("--tag", default="", help="suffix for the output dir, e.g. 'first2s'")
    p.add_argument("--override", nargs="*", default=[], help="config overrides key=value")
    p.add_argument("--ids-file", help="restrict to ids listed in this file (one per line)")
    p.add_argument("--video-dir", help="read <video-dir>/<source_file> instead of the remote zip")
    p.add_argument("--limit", type=int, help="stop after this many new videos (testing)")
    p.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 2)))
    p.add_argument("--flush-every", type=int, default=50)
    p.add_argument("--device", default=None)
    p.add_argument("--finalize", action="store_true", help="merge parts into shard_XXX.npz and exit")
    return p.parse_args()


def load_cfg(path, overrides) -> tuple[DecodeConfig, dict]:
    raw = yaml.safe_load(Path(path).read_text())
    for kv in overrides:
        k, v = kv.split("=", 1)
        raw[k] = yaml.safe_load(v)
    return DecodeConfig.from_dict(raw), raw


# ----------------------------------------------------------------------------- shard state
def done_ids(shard_dir: Path) -> set[str]:
    ids = set()
    for part in sorted(shard_dir.glob("part_*.npz")):
        with np.load(part, allow_pickle=False) as z:
            ids.update(z["ids"].tolist())
    fails = shard_dir / "failures.jsonl"
    if fails.exists():
        for line in fails.read_text().splitlines():
            if line.strip():
                ids.add(json.loads(line)["id"])
    return ids


def write_part(shard_dir: Path, buf: list[dict]):
    n = len(list(shard_dir.glob("part_*.npz")))
    final = shard_dir / f"part_{n:05d}.npz"
    tmp = shard_dir / f".tmp_part_{n:05d}.npz"
    feats = np.concatenate([b["feats"] for b in buf]).astype(np.float16)
    with open(tmp, "wb") as fh:
        np.savez(fh, ids=np.array([b["id"] for b in buf]),
                 n_frames=np.array([len(b["feats"]) for b in buf], np.int32),
                 feats=feats, meta=np.array([json.dumps(b["meta"]) for b in buf]))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, final)


def finalize(shard_dir: Path, out_file: Path):
    ids, nf, feats, meta, seen = [], [], [], [], set()
    for part in sorted(shard_dir.glob("part_*.npz")):
        with np.load(part, allow_pickle=False) as z:
            off = np.concatenate([[0], np.cumsum(z["n_frames"])])
            for i, vid in enumerate(z["ids"].tolist()):
                if vid in seen:
                    continue  # defensive; parts should never overlap
                seen.add(vid)
                ids.append(vid); nf.append(z["n_frames"][i]); meta.append(z["meta"][i])
                feats.append(z["feats"][off[i]:off[i + 1]])
    nf = np.array(nf, np.int32)
    np.savez(out_file, ids=np.array(ids), n_frames=nf,
             offsets=np.concatenate([[0], np.cumsum(nf)]).astype(np.int64),
             feats=np.concatenate(feats) if feats else np.zeros((0, 0), np.float16),
             meta=np.array(meta))
    log.info("finalized %s: %d videos, %d frames", out_file, len(ids), int(nf.sum()))


# ----------------------------------------------------------------------------- worker
def make_worker(row_by_id, cfg, args, src_holder, tmp_root):
    def work(vid: str) -> dict:
        row = row_by_id[vid]
        meta = {"id": vid, "decode_ok": False}
        t0 = time.time()
        vdir = Path(tempfile.mkdtemp(dir=tmp_root))
        try:
            if args.video_dir:
                path = Path(args.video_dir) / row["source_file"]
            else:
                if not hasattr(src_holder, "zs"):
                    src_holder.zs = ZipSource()
                path = src_holder.zs.fetch(row["source_file"], vdir)
            meta["fetch_s"] = round(time.time() - t0, 3)
            t1 = time.time()
            clip = load_clip(path, vid, cfg)
            m = clip.meta
            meta.update(decode_ok=True, start=clip.start, n_extracted=clip.n_extracted,
                        n_frames_used=int(len(clip.frames)), duration=m.duration, fps=m.fps,
                        width=m.width, height=m.height, codec=m.codec,
                        decode_s=round(time.time() - t1, 3))
            return {"id": vid, "frames": clip.frames, "meta": meta}
        except InsufficientFrames as e:
            meta.update(error="insufficient_frames", detail=str(e))
        except Exception as e:  # recorded, never fatal
            meta.update(error=type(e).__name__, detail=str(e)[:300])
        finally:
            for f in vdir.glob("*"):
                f.unlink(missing_ok=True)  # delete the raw video immediately
            vdir.rmdir()
        return {"id": vid, "frames": None, "meta": meta}
    return work


def main():
    args = parse()
    cfg, raw_cfg = load_cfg(args.config, args.override)
    enc_dir = Path(args.out) / (args.encoder + (f"_{args.tag}" if args.tag else ""))
    shard_dir = enc_dir / f"shard_{args.shard:03d}_parts"
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_file = enc_dir / f"shard_{args.shard:03d}.npz"

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(shard_dir / "run.log")])
    if args.finalize:
        finalize(shard_dir, out_file)
        return

    df = pd.read_csv(args.manifest)
    ids = shard_ids(df["id"].tolist(), args.shard, args.num_shards)
    if args.ids_file:
        keep = {l.strip() for l in Path(args.ids_file).read_text().splitlines() if l.strip()}
        ids = [i for i in ids if i in keep]
    done = done_ids(shard_dir)
    todo = [i for i in ids if i not in done]
    if args.limit:
        todo = todo[: args.limit]
    (shard_dir / "config_used.json").write_text(json.dumps(
        {"cfg": raw_cfg, "ffmpeg": ffmpeg_version(), "args": vars(args)}, indent=1))
    log.info("shard %d/%d: %d ids, %d done, %d todo | ffmpeg: %s | free disk %.1f GB",
             args.shard, args.num_shards, len(ids), len(done), len(todo), ffmpeg_version(), free_gb())
    if not todo:
        log.info("nothing to do")
        return

    from d3repro.features.encoders import FrameEncoder
    enc = FrameEncoder(args.encoder, device=args.device)
    log.info("encoder %s on %s", args.encoder, enc.device)

    import threading
    row_by_id = df.set_index("id").to_dict("index")
    # scratch for in-flight raw videos lives inside the shard dir; anything left by a crash is
    # removed here, so a killed run never leaves videos behind once it is restarted
    tmp_root = shard_dir / "_videos"
    if tmp_root.exists():
        for f in sorted(tmp_root.rglob("*"), reverse=True):
            f.unlink() if f.is_file() else f.rmdir()
        log.info("cleaned stale scratch dir %s", tmp_root)
    tmp_root.mkdir(exist_ok=True)
    work = make_worker(row_by_id, cfg, args, threading.local(), tmp_root)

    buf, n_ok, n_fail, t_start = [], 0, 0, time.time()
    fails_fh = open(shard_dir / "failures.jsonl", "a")
    # bounded in-flight window keeps at most ~2*workers raw videos on disk
    with ThreadPoolExecutor(args.workers) as pool:
        futs, it = [], iter(todo)
        for _ in range(2 * args.workers):
            vid = next(it, None)
            if vid is not None:
                futs.append(pool.submit(work, vid))
        while futs:
            res = futs.pop(0).result()
            vid = next(it, None)
            if vid is not None:
                check_disk(tmp_root)
                futs.append(pool.submit(work, vid))
            if res["frames"] is None:
                n_fail += 1
                fails_fh.write(json.dumps(res["meta"]) + "\n"); fails_fh.flush()
            else:
                t = time.time()
                feats = enc.encode(res["frames"])
                res["meta"]["encode_s"] = round(time.time() - t, 3)
                buf.append({"id": res["id"], "feats": feats, "meta": res["meta"]})
                n_ok += 1
            if len(buf) >= args.flush_every:
                write_part(shard_dir, buf); buf = []
            n = n_ok + n_fail
            if n % 25 == 0 or n == len(todo):
                el = time.time() - t_start
                log.info("%d/%d (ok %d, fail %d) %.2f vid/s, free %.1f GB",
                         n, len(todo), n_ok, n_fail, n / el, free_gb())
    if buf:
        write_part(shard_dir, buf)
    fails_fh.close()
    tmp_root.rmdir()
    finalize(shard_dir, out_file)


if __name__ == "__main__":
    main()
