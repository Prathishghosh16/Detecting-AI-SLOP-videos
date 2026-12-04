#!/usr/bin/env python
"""T5 shard runner: fetch -> sample -> primitives -> save -> delete raw video.

    python scripts/run_shard.py --shard 0 --num-shards 4 [--variant main|cross3] [--ids-file F] [--out DIR]

* Selected manifest rows only; shard i of N = sorted(ids)[i::N].
* variant main   : f* per dataset (FakeParts 5 fps, GenVideo 3 fps)        (D-C)
  variant cross3 : FakeParts at 3 fps for cross-dataset experiments        (D-C)
* One compressed .npz per video at <out>/<variant>/<safe_id>.npz, written atomically; its existence
  marks the video done (idempotent, resumable). Failures -> <out>/<variant>/failures.jsonl.
* Raw videos live in <out>/<variant>/_scratch/<tmp>/ only while being processed; leftovers from a crash
  are wiped at start-up.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import classical
from classical.config import config_hash, load_config
from classical.data.download import FakePartsHub, GenVideoZip, check_disk, free_gb
from classical.features.decode import sample_clip
from classical.features.primitives import extract_primitives

ROOT = classical.PROJECT_ROOT
log = logging.getLogger("run_shard")


def safe_id(v: str) -> str:
    return v.replace("/", "__")


def save_atomic(path: Path, arrays: dict, meta: dict):
    tmp = path.with_suffix(".tmp.npz")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **arrays, meta=np.array(json.dumps(meta)))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--variant", choices=["main", "cross3"], default="main")
    ap.add_argument("--ids-file")
    ap.add_argument("--out", default=str(ROOT / "data" / "primitives"))
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--save-previews", action="store_true", help="also store first/middle frame views")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    cfg = load_config()
    chash = config_hash(cfg)
    s_cfg = cfg["sampling"]
    out = Path(a.out) / a.variant
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / f"run_shard{a.shard}.log")])

    man = pd.read_csv(ROOT / "data" / "manifest.csv", low_memory=False)
    sel = man[man.selected]
    if a.variant == "cross3":
        sel = sel[sel.dataset == "fakeparts"]
    if a.ids_file:
        keep = {l.strip() for l in Path(a.ids_file).read_text().splitlines() if l.strip()}
        sel = sel[sel.video_id.isin(keep)]
    ids = sorted(sel.video_id)[a.shard::a.num_shards]
    fails_path = out / "failures.jsonl"
    failed = set()
    if fails_path.exists():
        failed = {json.loads(l)["video_id"] for l in fails_path.read_text().splitlines() if l.strip()}
    todo = [v for v in ids if not (out / f"{safe_id(v)}.npz").exists() and v not in failed]
    if a.limit:
        todo = todo[: a.limit]
    rows = sel.set_index("video_id")

    scratch = out / f"_scratch{a.shard}"
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir()
    log.info("variant %s shard %d/%d: %d ids, %d todo, workers %d, cfg %s, free %.1f GB",
             a.variant, a.shard, a.num_shards, len(ids), len(todo), a.workers, chash, free_gb(out))

    gv_local = threading.local()
    fph = FakePartsHub(cfg["datasets"]["fakeparts"]["repo_id"], cfg["datasets"]["fakeparts"]["revision"])
    lock = threading.Lock()

    def work(vid: str) -> dict:
        r = rows.loc[vid]
        f_star = s_cfg["f_star"]["cross_dataset"] if a.variant == "cross3" else s_cfg["f_star"][r.dataset]
        res = {"video_id": vid, "ok": False, "config_hash": chash, "f_star": f_star}
        d = Path(tempfile.mkdtemp(dir=scratch))
        t0 = time.time()
        try:
            check_disk(d, cfg)
            if r.dataset == "genvideo":
                if not hasattr(gv_local, "z"):
                    gv_local.z = GenVideoZip(cfg["datasets"]["genvideo"]["url"])
                path = gv_local.z.fetch(r.source_file, d)
            else:
                path = fph.fetch(r.source_file, d)
            res["file_bytes"] = path.stat().st_size
            t1 = time.time()
            clip = sample_clip(str(path), vid, f_star=f_star, max_seconds=s_cfg["max_seconds"],
                               seed=cfg["seed"], crop_align=s_cfg["crop_align"])
            t2 = time.time()
            if min(clip.width, clip.height) < s_cfg["min_short_side"]:
                raise ValueError(f"too_small: {clip.width}x{clip.height} < {s_cfg['min_short_side']} px")
            if len(clip.t) < s_cfg["min_frames"]:
                raise ValueError(f"insufficient_frames: {len(clip.t)} < {s_cfg['min_frames']}")
            P = extract_primitives(clip)
            t3 = time.time()
            if a.save_previews:
                mid = len(clip.t) // 2
                P.update(prev_g128=clip.g128[[0, mid]], prev_rgb128=clip.rgb128[[0, mid]],
                         prev_crop128=clip.crop128[[0, mid]])
            res.update(ok=True, n_frames=int(len(clip.t)), native_fps=clip.native_fps, width=clip.width,
                       height=clip.height, segment_start=clip.segment_start, crop_fallback=clip.crop_fallback,
                       duration=clip.meta.get("duration"),
                       fetch_s=round(t1 - t0, 3), decode_s=round(t2 - t1, 3), prim_s=round(t3 - t2, 3))
            save_atomic(out / f"{safe_id(vid)}.npz", P, res)
        except Exception as e:
            res["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            with lock, open(fails_path, "a") as fh:
                fh.write(json.dumps(res) + "\n")
        finally:
            shutil.rmtree(d, ignore_errors=True)        # raw video never outlives this call
        return res

    t_start, n_ok, n_fail = time.time(), 0, 0
    with ThreadPoolExecutor(a.workers) as pool:
        # as_completed: one slow / stalled video can no longer block progress reporting
        for i, fut in enumerate(as_completed([pool.submit(work, v) for v in todo]), 1):
            res = fut.result()
            n_ok += res["ok"]
            n_fail += not res["ok"]
            if i % 25 == 0 or i == len(todo):
                log.info("%d/%d (ok %d, fail %d) %.2f vid/s, free %.1f GB", i, len(todo), n_ok, n_fail,
                         i / (time.time() - t_start), free_gb(out))
    shutil.rmtree(scratch, ignore_errors=True)
    log.info("done: ok %d, fail %d in %.0f s", n_ok, n_fail, time.time() - t_start)


if __name__ == "__main__":
    main()
