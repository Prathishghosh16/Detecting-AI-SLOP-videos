#!/usr/bin/env python
"""T7 shortcut controls on the main window table (no model of ours involved yet).

    python scripts/run_controls.py   -> results/controls/*.csv + printed summary
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import classical
from classical.eval.controls import (META_COLS, clip_classifier_auc, dataset_identity_probe,
                                     feature_diag_correlations, single_score_auc)
from classical.features.families import SECOND_ORDER_COLS

ROOT = classical.PROJECT_ROOT
OUT = ROOT / "results" / "controls"
OUT.mkdir(parents=True, exist_ok=True)

w = pd.read_parquet(ROOT / "data/features/windows_main.parquet")
w = w[w.role == "main"].reset_index(drop=True)
feat = [c for c in w.columns if c.split("_")[0] in ("A", "B", "C", "D")]

# ---- per-video metadata (file size from the extraction log; bitrate = bytes*8/duration)
meta = []
for f in (ROOT / "data/primitives/main").glob("*.npz"):
    with np.load(f, allow_pickle=False) as z:
        meta.append(json.loads(str(z["meta"])))
vm = pd.DataFrame(meta)[["video_id", "file_bytes", "native_fps", "duration", "width", "height", "n_frames"]]
vm = vm.rename(columns={"duration": "duration_s"})
vm["bitrate"] = vm.file_bytes * 8 / vm.duration_s
w = w.drop(columns=[c for c in ["file_bytes"] if c in w]).merge(vm[["video_id", "file_bytes", "bitrate"]], on="video_id")
w["low_motion"] = (w["A_thumb_f1_mean"] < 0.05).astype(float)          # near-static window (diagnostic)
w["short_side"] = w[["width", "height"]].min(axis=1)

# clip-level table: metadata + clip means of dup_ratio
clip = (w.groupby("video_id").agg(dataset=("dataset", "first"), label_clip=("label_clip", "first"),
                                  generator_or_method=("generator_or_method", "first"),
                                  partition=("partition", "first"), dup_ratio=("dup_ratio", "mean"),
                                  low_motion=("low_motion", "mean"))
        .join(vm.set_index("video_id")))

res = {}
for ds in ("genvideo", "fakeparts"):
    c = clip[clip.dataset == ds]
    # 1. metadata-only baseline
    r = clip_classifier_auc(c, META_COLS)
    r.insert(0, "dataset", ds); res.setdefault("metadata_baseline", []).append(r)
    # 2. duplicate-frame baseline (dup_ratio alone, fixed direction: more duplicates = fake) + near-static
    for name, col in (("dup_ratio", "dup_ratio"), ("low_motion", "low_motion")):
        r = single_score_auc(c, c[col]); r.insert(0, "score", name); r.insert(0, "dataset", ds)
        res.setdefault("single_score_baselines", []).append(r)
res = {k: pd.concat(v, ignore_index=True) for k, v in res.items()}
for k, v in res.items():
    v.to_csv(OUT / f"{k}.csv", index=False)

# 3. dataset-identity probe (all 55 model features; NaN acceleration cols imputed by RF? -> use the 45 complete)
complete = [c for c in feat if c not in SECOND_ORDER_COLS]
probe = dataset_identity_probe(w, complete)
probe.to_csv(OUT / "dataset_identity_probe.csv", index=False)

# 4. feature-diagnostic correlations
diag = ["native_fps", "duration_s", "dup_ratio", "short_side", "file_bytes", "bitrate"]
corr = feature_diag_correlations(w, feat, diag)
corr.to_csv(OUT / "feature_diag_correlations.csv", index=False)
flag = corr[corr.spearman.abs() > 0.5]
flag_tab = (flag.assign(abs_rho=flag.spearman.abs())
            .sort_values("abs_rho", ascending=False)
            .groupby(["feature", "diagnostic"]).agg(max_abs_rho=("abs_rho", "max"),
                                                    where=("dataset", lambda s: ",".join(sorted(set(s))))))
flag_tab.to_csv(OUT / "flagged_correlations.csv")

# ---- summary
pd.set_option("display.width", 220)
mb = res["metadata_baseline"]
print("== 1. Metadata-only baseline (clip level), mean AUROC over generators ==")
print(mb.groupby(["dataset", "split", "model"]).auroc.mean().unstack().round(3).to_string())
print("\nper generator (held-out, best of the two models):")
print(mb[mb.split == "heldout"].groupby(["dataset", "generator"]).auroc.max().round(3).to_string())
sb = res["single_score_baselines"]
print("\n== 2. Single-score baselines (AUROC, best direction), mean over generators ==")
print(sb.groupby(["dataset", "score"]).auroc_best_direction.mean().round(3).to_string())
print("\n== 3. Dataset-identity probe (45 complete features) ==\n", probe.round(3).to_string(index=False))
print(f"\n== 4. Feature–diagnostic correlations: {flag_tab.shape[0]} (feature, diagnostic) pairs with |ρ| > 0.5 ==")
print(flag_tab.groupby("diagnostic").size().to_string())
print("\ntop 15:\n", flag_tab.sort_values("max_abs_rho", ascending=False).head(15).round(2).to_string())
