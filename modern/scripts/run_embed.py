#!/usr/bin/env python
"""Embedding shard runner (spec §5, T3 dry run / T4 extraction): fetch -> sample (classical code) -> std + qeq
224 squares -> every encoder -> fields -> shards; the raw video is deleted straight away.

    python modern/scripts/run_embed.py --ids-file F --out DIR [--encoders facebook/dinov2-small ...]
                                       [--device mps|cuda|cpu] [--shard-size 200] [--workers 3] [--tag NAME]

* Sampling is classical's run_shard.py call exactly (f* per dataset, max_seconds, seed, crop_align), so
  timestamps equal the classical primitives' `t` (checked in the dry run).
* Output: <out>/<encoder>/<variant>/<tag>_<k>.npz + .json (ids listed in the json). A video is done when its id
  is in any json there; failures -> <out>/failures.jsonl. Resumable: rerun the same command.
* Downloads and decoding run in a thread pool; the encoders run in the main thread.
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modern                                    # noqa: F401  (sets HF_HOME before transformers is imported)
import numpy as np
import pandas as pd
import torch

import classical
from classical.config import load_config as load_classical
from classical.data.download import FakePartsHub, GenVideoZip, check_disk, free_gb
from classical.features.decode import sample_clip
from modern.config import config_hash, load_config
from modern.embed import extract as X
from modern.embed.encoders import FrozenEncoder

log = logging.getLogger("run_embed")


def safe(s: str) -> str:
    return s.replace("/", "__")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--encoders", nargs="+")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                    "mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--shard-size", type=int, default=200)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--tag", default="part")
    ap.add_argument("--manifest", default=str(classical.PROJECT_ROOT / "data" / "manifest.parquet"))
    a = ap.parse_args()

    mcfg, ccfg = load_config(), load_classical()
    assert not [k for k in __import__("modern.config", fromlist=["x"]).pending_keys(mcfg) if k.startswith("embed.")]
    encoders = a.encoders or [mcfg["encoders"]["main"]]
    g, qside, s_cfg = mcfg["embed"]["grid"], mcfg["embed"]["qeq_short_side"], ccfg["sampling"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / f"run_embed_{a.tag}.log")])

    ids = [l.strip() for l in Path(a.ids_file).read_text().splitlines() if l.strip()]
    rows = pd.read_parquet(a.manifest).set_index("video_id").loc[ids]
    done = set()
    for e in encoders:
        for v in X.VARIANTS:
            for j in (out / safe(e) / v).glob("*.json"):
                done |= set(json.loads(j.read_text())["ids"])
    fails = out / "failures.jsonl"
    failed = {json.loads(l)["video_id"] for l in fails.read_text().splitlines()} if fails.exists() else set()
    todo = [v for v in ids if v not in done and v not in failed]
    k0 = max([int(p.stem.rsplit("_", 1)[1]) for p in out.glob(f"*/*/{a.tag}_*.json")] + [-1]) + 1

    meta = {"modern_config_hash": config_hash(mcfg), "grid": g, "qeq_short_side": qside, "device": a.device,
            "torch": torch.__version__, "transformers": __import__("transformers").__version__,
            "python": platform.python_version(), "host": platform.node()}
    log.info("%d ids, %d todo, encoders %s, device %s, free %.1f GB, %s", len(ids), len(todo), encoders,
             a.device, free_gb(out), meta)
    encs = {e: FrozenEncoder(e, device=a.device) for e in encoders}

    scratch = Path(tempfile.mkdtemp(dir=out, prefix="_scratch_"))
    fph = FakePartsHub(ccfg["datasets"]["fakeparts"]["repo_id"], ccfg["datasets"]["fakeparts"]["revision"])
    tl = threading.local()

    def fetch_and_sample(vid):
        r = rows.loc[vid]
        d = Path(tempfile.mkdtemp(dir=scratch))
        t0 = time.time()
        try:
            check_disk(d, ccfg)
            if r.dataset == "genvideo":
                tl.z = getattr(tl, "z", None) or GenVideoZip(ccfg["datasets"]["genvideo"]["url"])
                path = tl.z.fetch(r.source_file, d)
            else:
                path = fph.fetch(r.source_file, d)
            nbytes, t1 = path.stat().st_size, time.time()
            clip = sample_clip(str(path), vid, f_star=s_cfg["f_star"][r.dataset], max_seconds=s_cfg["max_seconds"],
                               seed=ccfg["seed"], crop_align=s_cfg["crop_align"],
                               extra_view=lambda f: X.views224(f, qside))
            if min(clip.width, clip.height) < s_cfg["min_short_side"] or len(clip.t) < s_cfg["min_frames"]:
                raise ValueError(f"unusable: {clip.width}x{clip.height}, {len(clip.t)} frames")
            return {"video_id": vid, "t": clip.t, "native_index": clip.native_index, "views": clip.extra, "file_bytes": nbytes,
                    "fetch_s": t1 - t0, "decode_s": time.time() - t1}
        except Exception as e:
            return {"video_id": vid, "error": f"{type(e).__name__}: {str(e)[:300]}"}
        finally:
            shutil.rmtree(d, ignore_errors=True)               # raw video never outlives this call

    buf = {(e, v): [] for e in encoders for v in X.VARIANTS}
    stats, t_start = [], time.time()

    def flush():
        nonlocal k0
        if not buf[(encoders[0], X.VARIANTS[0])]:
            return
        for (e, v), clips in buf.items():
            X.write_shard(out / safe(e) / v / f"{a.tag}_{k0:04d}.npz", clips,
                          {**meta, "encoder": e, "variant": v, "ids": [c["id"] for c in clips]})
            clips.clear()
        k0 += 1

    def bounded(pool, items, ahead):
        """Like pool.map, but at most `ahead` decoded clips wait in RAM (8 GB Mac)."""
        from collections import deque
        q, it = deque(), iter(items)
        for x in it:
            q.append(pool.submit(fetch_and_sample, x))
            if len(q) >= ahead:
                yield q.popleft().result()
        while q:
            yield q.popleft().result()

    with ThreadPoolExecutor(a.workers) as pool:
        for i, res in enumerate(bounded(pool, todo, 2 * a.workers)):
            if "error" in res:
                with open(fails, "a") as fh:
                    fh.write(json.dumps(res) + "\n")
                log.warning("%s failed: %s", res["video_id"], res["error"])
                continue
            t0 = time.time()
            for e, enc in encs.items():
                for j, v in enumerate(X.VARIANTS):
                    f = X.embed_frames(enc, res["views"][:, j], g, a.batch)
                    buf[(e, v)].append({"id": res["video_id"], "t": res["t"], "native_index": res["native_index"], **f})
            stats.append({k: res[k] for k in ("video_id", "file_bytes", "fetch_s", "decode_s")} |
                         {"n_frames": len(res["t"]), "embed_s": time.time() - t0})
            if len(buf[(encoders[0], X.VARIANTS[0])]) >= a.shard_size:
                flush()
            if (i + 1) % 25 == 0:
                el = time.time() - t_start
                log.info("%d/%d videos, %.2f videos/s, free %.1f GB", i + 1, len(todo), (i + 1) / el, free_gb(out))
    flush()
    shutil.rmtree(scratch, ignore_errors=True)
    if stats:
        st = pd.DataFrame(stats)
        st.to_csv(out / f"timing_{a.tag}.csv", mode="a", header=not (out / f"timing_{a.tag}.csv").exists(),
                  index=False)
        log.info("done %d videos in %.0f s (%.2f videos/s); frames %d; per video: fetch %.2f s, decode %.2f s, "
                 "embed %.2f s", len(st), time.time() - t_start, len(st) / (time.time() - t_start),
                 st.n_frames.sum(), st.fetch_s.mean(), st.decode_s.mean(), st.embed_s.mean())


if __name__ == "__main__":
    main()
