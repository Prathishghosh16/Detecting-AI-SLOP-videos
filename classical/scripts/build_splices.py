#!/usr/bin/env python
"""T6: splice recipes (JSON, committed) and their materialisation into primitives.

    python scripts/build_splices.py --recipes          # write data/splices/*.json (no downloads)
    python scripts/build_splices.py --materialise      # fetch parts -> sample each segment -> concatenate
                                                       #   -> primitives (+ frame_fake, segment_id) -> delete
Output primitives: data/primitives/splices/<splice_id>.npz (atomic, resumable like run_shard).
"""
from __future__ import annotations

import argparse
import json
import logging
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
from classical.data.download import FakePartsHub, check_disk, free_gb
from classical.data.splice import build_recipes, save_recipes
from classical.features.decode import SampledClip, sample_clip
from classical.features.primitives import extract_primitives

ROOT = classical.PROJECT_ROOT
REC_DIR = ROOT / "data" / "splices"
PRIM_DIR = ROOT / "data" / "primitives" / "splices"
log = logging.getLogger("splices")


def video_meta() -> pd.DataFrame:
    rows = []
    for f in (ROOT / "data/primitives/main").glob("*.npz"):
        with np.load(f, allow_pickle=False) as z:
            m = json.loads(str(z["meta"]))
        rows.append({k: m.get(k) for k in ("video_id", "native_fps", "width", "height", "duration")})
    v = pd.DataFrame(rows).rename(columns={"duration": "duration_s"})
    man = pd.read_csv(ROOT / "data/manifest.csv", low_memory=False)
    v = v.merge(man[["video_id", "dataset", "partition", "label_clip", "generator_or_method", "role"]], on="video_id")
    return v[(v.dataset == "fakeparts") & (v.role == "main")]


VIEW_DIR = ROOT / "data" / "primitives" / "_splice_views"     # derived 128-px views, deleted after use


def cache_views(vid: str, fph: FakePartsHub, f_star: float, cfg: dict, scratch: Path) -> dict:
    """Download one video once, sample it at f* over its full length, keep only the small views."""
    out = VIEW_DIR / (vid.replace("/", "__") + ".npz")
    if out.exists():
        return {"video_id": vid, "ok": True}
    d = Path(tempfile.mkdtemp(dir=scratch))
    try:
        check_disk(d, cfg)
        path = fph.fetch(vid.replace("fakeparts/", "", 1) + ".mp4", d)
        c = sample_clip(str(path), vid, f_star=f_star, segment=(0.0, 1e6), crop_align=cfg["sampling"]["crop_align"])
        tmp = out.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, t=c.t, g128=c.g128, rgb128=c.rgb128, crop128=c.crop128,
                            wh=np.array([c.width, c.height]), fallback=np.array(c.crop_fallback))
        tmp.replace(out)
        return {"video_id": vid, "ok": True}
    except Exception as e:
        return {"video_id": vid, "ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
    finally:
        shutil.rmtree(d, ignore_errors=True)            # the raw video is gone right after sampling


def assemble(rec: dict, cfg: dict) -> dict:
    """Build one splice from cached views: frames with source time in [from, to) moved to the output timeline."""
    try:
        parts = []
        for j, s in enumerate(rec["segments"]):
            with np.load(VIEW_DIR / (s["video_id"].replace("/", "__") + ".npz")) as z:
                k = (z["t"] >= s["from_s"] - 1e-6) & (z["t"] < s["to_s"] - 1e-6)
                parts.append({"t": z["t"][k] - s["from_s"] + s["out_start_s"], "g": z["g128"][k],
                              "rgb": z["rgb128"][k], "crop": z["crop128"][k], "wh": tuple(z["wh"]),
                              "fb": bool(z["fallback"]), "fake": s["label"] == "fake", "j": j})
        if len({p["wh"] for p in parts}) != 1:
            raise ValueError("resolution mismatch between parts")
        t = np.concatenate([p["t"] for p in parts])
        if np.any(np.diff(t) <= 0):
            raise ValueError("non-increasing output timestamps")
        clip = SampledClip(t=t, native_index=np.arange(len(t)), g128=np.concatenate([p["g"] for p in parts]),
                           rgb128=np.concatenate([p["rgb"] for p in parts]),
                           crop128=np.concatenate([p["crop"] for p in parts]), segment_start=0.0,
                           native_fps=None, width=int(parts[0]["wh"][0]), height=int(parts[0]["wh"][1]),
                           crop_fallback=any(p["fb"] for p in parts))
        P = extract_primitives(clip)
        P["frame_fake"] = np.concatenate([np.full(len(p["t"]), p["fake"]) for p in parts])
        P["segment_id"] = np.concatenate([np.full(len(p["t"]), p["j"]) for p in parts])
        meta = {"video_id": rec["splice_id"], "splice": rec, "n_frames": int(len(t)), "ok": True,
                "native_fps": None, "duration": rec["duration_s"], "segment_start": 0.0,
                "crop_fallback": clip.crop_fallback, "width": clip.width, "height": clip.height,
                "config_hash": config_hash(cfg)}
        tmp = PRIM_DIR / f"{rec['splice_id']}.tmp.npz"
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **P, meta=np.array(json.dumps(meta)))
        tmp.replace(PRIM_DIR / f"{rec['splice_id']}.npz")
        return {"splice_id": rec["splice_id"], "ok": True}
    except Exception as e:
        return {"splice_id": rec["splice_id"], "ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipes", action="store_true")
    ap.add_argument("--materialise", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cfg = load_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if a.recipes:
        man = pd.read_csv(ROOT / "data/manifest.csv", low_memory=False)
        recs = build_recipes(video_meta(), man, cfg, cfg["seed"])
        shutil.rmtree(REC_DIR, ignore_errors=True)
        save_recipes(recs, REC_DIR)
        df = pd.DataFrame([{"type": r["type"], "partition": r["partition"], "dur": r["duration_s"],
                            "fake_s": sum(b - a_ for a_, b in r["fake_intervals_s"]),
                            "res": r["resolution"], "pos": r["insert_position"]} for r in recs])
        print(df.groupby(["partition", "type"]).agg(n=("dur", "size"), dur_med=("dur", "median"),
                                                    fake_s_med=("fake_s", "median"),
                                                    res=("res", lambda s: ",".join(sorted(set(s))))).to_string())
        print("positions:", df.pos.value_counts().to_dict())
        vids = {s["video_id"] for r in recs for s in r["segments"]}
        print(f"{len(recs)} recipes using {len(vids)} distinct videos")

    if a.materialise:
        PRIM_DIR.mkdir(parents=True, exist_ok=True)
        VIEW_DIR.mkdir(parents=True, exist_ok=True)
        recs = [json.loads(f.read_text()) for f in sorted(REC_DIR.glob("*.json"))]
        todo = [r for r in recs if not (PRIM_DIR / f"{r['splice_id']}.npz").exists()]
        vids = sorted({s["video_id"] for r in todo for s in r["segments"]})
        scratch = PRIM_DIR / "_scratch"
        shutil.rmtree(scratch, ignore_errors=True)
        scratch.mkdir()
        fph = FakePartsHub(cfg["datasets"]["fakeparts"]["repo_id"], cfg["datasets"]["fakeparts"]["revision"])
        f_star = cfg["sampling"]["f_star"]["fakeparts"]
        log.info("%d recipes, %d todo, %d distinct videos, free %.1f GB", len(recs), len(todo), len(vids),
                 free_gb(PRIM_DIR))
        fails, t0 = [], time.time()
        with ThreadPoolExecutor(a.workers) as pool:                       # 1) each video downloaded once
            futs = [pool.submit(cache_views, v, fph, f_star, cfg, scratch) for v in vids]
            for i, f in enumerate(as_completed(futs), 1):
                r = f.result()
                if not r["ok"]:
                    fails.append(r)
                if i % 50 == 0 or i == len(futs):
                    log.info("views %d/%d (fail %d) %.2f/s", i, len(futs), len(fails), i / (time.time() - t0))
        shutil.rmtree(scratch, ignore_errors=True)
        with ThreadPoolExecutor(a.workers) as pool:                       # 2) assemble splices
            futs = [pool.submit(assemble, r, cfg) for r in todo]
            for i, f in enumerate(as_completed(futs), 1):
                r = f.result()
                if not r["ok"]:
                    fails.append(r)
        n_ok = len(list(PRIM_DIR.glob("*.npz")))
        if fails:
            (PRIM_DIR / "failures.jsonl").write_text("".join(json.dumps(x) + "\n" for x in fails))
        log.info("done: %d splices materialised, %d failures", n_ok, len(fails))
        if n_ok == len(recs):
            shutil.rmtree(VIEW_DIR, ignore_errors=True)                    # derived views no longer needed
            log.info("removed cached views")


if __name__ == "__main__":
    main()
