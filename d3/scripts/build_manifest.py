#!/usr/bin/env python
"""Build data/manifest.csv (deterministic) from data/modelscope_filelist.json."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3repro.data.manifest import build_manifest  # noqa: E402

df = build_manifest(ROOT / "data/modelscope_filelist.json")
df.to_csv(ROOT / "data/manifest.csv", index=False, lineterminator="\n")
print(df.groupby(["label", "generator"]).agg(n=("id", "size"), GB=("zip_bytes", lambda s: round(s.sum() / 1e9, 2))))
print("total", len(df), "videos,", round(df.zip_bytes.sum() / 1e9, 2), "GB")
