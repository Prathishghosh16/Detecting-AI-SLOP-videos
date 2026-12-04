#!/usr/bin/env python
"""T6 (part): primitives -> window feature table (one row per window) with labels and diagnostics.

    python scripts/build_table.py --prims data/primitives/main --out data/features/windows_main.parquet
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import classical
from classical.config import config_hash, load_config
from classical.features.families import build_windows

ROOT = classical.PROJECT_ROOT
DIAG_FROM_MAN = ["dataset", "label_clip", "kind", "generator_or_method", "task", "partition", "split_group",
                 "role", "file_bytes"]

ap = argparse.ArgumentParser()
ap.add_argument("--prims", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--ids-file")
a = ap.parse_args()

cfg = load_config()
w = cfg["windows"]
man = pd.read_csv(ROOT / "data" / "manifest.csv", low_memory=False).set_index("video_id")
files = sorted(Path(a.prims).glob("*.npz"))
if a.ids_file:
    keep = {l.strip().replace("/", "__") for l in Path(a.ids_file).read_text().splitlines() if l.strip()}
    files = [f for f in files if f.stem in keep]

rows, n_vid_no_window = [], 0
for f in files:
    with np.load(f, allow_pickle=False) as z:
        P = {k: z[k] for k in z.files if k != "meta"}
        meta = json.loads(str(z["meta"]))
    vid = meta["video_id"]
    if "splice" in meta:                      # splices are not manifest rows: describe them from the recipe
        sp = meta["splice"]
        m = pd.Series({"dataset": sp["dataset"], "label_clip": "fake" if sp["fake_intervals_s"] else "real",
                       "kind": "splice_" + sp["type"], "generator_or_method": "splice/" + sp["type"],
                       "task": "splice", "partition": sp["partition"], "split_group": vid, "role": "splice",
                       "file_bytes": None, "fake_frame_ranges": None})
    else:
        m = man.loc[vid]
    win = build_windows(P, w["length_s"], w["hop_s"], cfg["sampling"]["min_frames"], m.label_clip,
                        m.fake_frame_ranges, cfg["sampling"]["second_order_min_frames"])
    if not win:
        n_vid_no_window += 1
    for k, r in enumerate(win):
        r.update(video_id=vid, window_idx=k, n_windows_in_video=len(win), native_fps=meta["native_fps"],
                 duration_s=meta["duration"], width=meta["width"], height=meta["height"],
                 segment_start=meta["segment_start"], crop_fallback=meta["crop_fallback"],
                 **{c: m[c] for c in DIAG_FROM_MAN})
        rows.append(r)
df = pd.DataFrame(rows)
df["config_hash"] = config_hash(cfg)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(a.out, index=False)
print(f"{len(files)} videos -> {len(df)} windows ({n_vid_no_window} videos with no window) -> {a.out}")
