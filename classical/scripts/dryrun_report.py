#!/usr/bin/env python
"""T4 dry-run report: contact sheet, per-feature distributions by class, throughput, quality gate.

    python scripts/dryrun_report.py --prims data/dryrun/primitives/main --table data/dryrun/windows.parquet
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import classical  # noqa: E402

ROOT = classical.PROJECT_ROOT
REAL, FAKE, INK, MUTED, SURF = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#fcfcfb"
MODEL_FAMS = ("A", "B", "C", "D")

ap = argparse.ArgumentParser()
ap.add_argument("--prims", required=True)
ap.add_argument("--table", required=True)
ap.add_argument("--out", default=str(ROOT / "results" / "dryrun"))
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- throughput + per-video meta
metas, previews = [], {}
for f in sorted(Path(a.prims).glob("*.npz")):
    with np.load(f, allow_pickle=False) as z:
        m = json.loads(str(z["meta"]))
        metas.append(m)
        if "prev_rgb128" in z.files:
            previews[m["video_id"]] = (z["prev_rgb128"][0], z["prev_g128"][0], z["prev_crop128"][0])
vm = pd.DataFrame(metas)
man = pd.read_csv(ROOT / "data" / "manifest.csv", low_memory=False).set_index("video_id")
vm = vm.join(man[["dataset", "label_clip", "generator_or_method"]], on="video_id")
fails = Path(a.prims) / "failures.jsonl"
fail_df = pd.read_json(fails, lines=True) if fails.exists() and fails.stat().st_size else pd.DataFrame()
tp = vm.groupby("dataset")[["fetch_s", "decode_s", "prim_s", "n_frames"]].median().round(3)
tp["MB_per_video"] = (vm.groupby("dataset").file_bytes.median() / 1e6).round(2)
tp.to_csv(out / "throughput_per_video_median.csv")
sizes = [f.stat().st_size for f in Path(a.prims).glob("*.npz")]

# ---------------------------------------------------------------- contact sheet
pick = []
for ds in ("genvideo", "fakeparts"):
    for lab in ("real", "fake"):
        sub = vm[(vm.dataset == ds) & (vm.label_clip == lab)].sort_values("video_id")
        sub = sub.drop_duplicates("generator_or_method") if lab == "fake" else sub
        pick += sub.video_id.head(4).tolist()
pick = [p for p in pick if p in previews]
fig, axes = plt.subplots(len(pick), 3, figsize=(6.2, 1.75 * len(pick)), constrained_layout=True)
fig.patch.set_facecolor(SURF)
for i, vid in enumerate(pick):
    rgb, g, crop = previews[vid]
    r = vm.set_index("video_id").loc[vid]
    for j, (img, title) in enumerate([(rgb[..., ::-1], "rgb128 (resized)"), (g, "g128 (motion / resized spatial)"),
                                      (crop, "crop128 native (spectrum / residuals)")]):
        ax = axes[i, j]
        ax.imshow(img, cmap=None if img.ndim == 3 else "gray", vmin=0, vmax=255)
        ax.set_xticks([]); ax.set_yticks([])
        if i == 0:
            ax.set_title(title, fontsize=7, color=MUTED)
    axes[i, 0].set_ylabel(f"{r.label_clip.upper()}\n{r.generator_or_method}\n{r.width}x{r.height}"
                          f"{' FALLBACK' if r.crop_fallback else ''}", fontsize=6.5, color=INK)
fig.savefig(out / "contact_sheet.png", dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- feature distributions (window level)
df = pd.read_parquet(a.table)
feat_cols = [c for c in df.columns if c.split("_")[0] in MODEL_FAMS]
nan_rate = df[feat_cols].isna().mean()
const = [c for c in feat_cols if df[c].nunique(dropna=True) <= 1]
gate = pd.DataFrame({"nan_rate": nan_rate, "inf": np.isinf(df[feat_cols].astype(float)).sum(),
                     "n_unique": df[feat_cols].nunique()})
gate.to_csv(out / "quality_gate.csv")

ncol = 8
nrow = int(np.ceil(len(feat_cols) / ncol))
for ds in ("genvideo", "fakeparts"):
    d = df[df.dataset == ds]
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 2.0, nrow * 1.45), constrained_layout=True)
    fig.patch.set_facecolor(SURF)
    for ax, c in zip(axes.flat, feat_cols):
        x = d[c].replace([np.inf, -np.inf], np.nan).dropna()
        if x.empty:
            ax.set_axis_off(); continue
        lo, hi = np.percentile(x, [1, 99])
        bins = np.linspace(lo, hi if hi > lo else lo + 1e-6, 25)
        for lab, col in (("real", REAL), ("fake", FAKE)):
            v = d.loc[d.label_clip == lab, c].clip(lo, hi).dropna()
            ax.hist(v, bins=bins, density=True, alpha=0.55, color=col, label=lab)
        ax.set_title(c, fontsize=6, color=INK)
        ax.tick_params(labelsize=5, colors=MUTED)
        ax.set_yticks([])
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    for ax in list(axes.flat)[len(feat_cols):]:
        ax.set_axis_off()
    axes.flat[0].legend(fontsize=6, frameon=False)
    fig.suptitle(f"Dry run, {ds}: 55 model features by class (window level; 1–99th pct)", fontsize=10, color=INK)
    fig.savefig(out / f"feature_dists_{ds}.png", dpi=110)
    plt.close(fig)

# ---------------------------------------------------------------- summary
pd.set_option("display.width", 200)
print(f"videos ok: {len(vm)}, failed: {len(fail_df)}")
if len(fail_df):
    print(fail_df[["video_id", "error"]].to_string(index=False))
print("\n== per-video medians (s) ==\n", tp.to_string())
print(f"\nprimitive files: median {np.median(sizes)/1024:.0f} KB, total {sum(sizes)/1e6:.1f} MB")
print("\n== windows ==\n", df.groupby(["dataset", "label_clip"]).agg(videos=("video_id", "nunique"),
      windows=("video_id", "size"), frames_med=("n_frames", "median")).to_string())
print(f"\nquality gate: {len(feat_cols)} model features; max NaN rate {nan_rate.max():.3f} "
      f"({nan_rate.idxmax()}); constant features: {const or 'none'}")
print("crop fallbacks:", int(vm.crop_fallback.sum()))
