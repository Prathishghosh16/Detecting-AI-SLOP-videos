#!/usr/bin/env python
"""Build data/manifest.parquet (+ .csv) — the single unified manifest — and print the balance check.

    python scripts/build_manifest.py
"""
import hashlib

import pandas as pd

import classical
from classical.config import config_hash, load_config
from classical.data.manifest import build_manifest

ROOT = classical.PROJECT_ROOT
cfg = load_config()
ex_path = ROOT / "data/exclusions.csv"
excl = set(pd.read_csv(ex_path).video_id) if ex_path.exists() else set()
df = build_manifest(ROOT.parent / "d3/data/modelscope_filelist.json",
                    ROOT / "data/fakeparts_meta/manifests", cfg, excl)
df["config_hash"] = config_hash(cfg)
out = ROOT / "data"
df.to_csv(out / "manifest.csv", index=False, lineterminator="\n")
df.to_parquet(out / "manifest.parquet", index=False)

sel = df[df.selected]
pd.set_option("display.width", 220)
print(f"universe: {len(df)} videos; selected: {len(sel)}; config_hash {df.config_hash.iloc[0]}")
print("\n== Selected: dataset × role × label ==")
print(sel.groupby(["dataset", "role", "label_clip"]).size().to_string())
print("\n== Selected per generator/method ==")
print(sel.groupby(["dataset", "label_clip", "generator_or_method"]).size().to_string())
print("\n== Partition counts (selected, main role) ==")
print(sel[sel.role == "main"].groupby(["dataset", "label_clip", "partition"]).size().unstack().to_string())
print("\n== GenVideo de-dup (whole universe) ==")
gv = df[(df.dataset == "genvideo") & (df.label_clip == "fake")]
print(gv.groupby("generator_or_method").agg(total=("video_id", "size"),
                                            kept=("dedup_dropped", lambda s: int((~s).sum()))).to_string())
print("\ncsv sha256:", hashlib.sha256((out / "manifest.csv").read_bytes()).hexdigest())
