#!/usr/bin/env python
"""Localisation comparison (test clips, tuned tau, threshold + PELT): classical SVM-55 (T11) vs modern heads
(standard FakeParts split) vs the trivial 'flag the whole clip' baseline (frame F1 / IoU computed from the true
intervals in predicted_intervals.csv).  Writes modern/results/tables/localisation_comparison.{csv,md}."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
B = ROOT / "modern/results/runs/fakeparts/facebook__dinov2-small/std"
RUNS = {"classical SVM-55": ROOT / "classical/results/t11_prf", "modern TCN": B / "tcn/ALL/seed0",
        "modern Transformer": B / "transformer/ALL/seed0", "modern TCN + early fusion": B / "tcn_cf/ALL/seed0"}
rows = []
for name, p in RUNS.items():
    d = pd.read_csv(p / "localisation_metrics.csv")
    for _, r in d[d.tau == "tuned"].iterrows():
        rows.append({"model": name, "method": r.method, "type": r.type, "frame_precision": r.frame_precision,
                     "frame_recall": r.frame_recall, "frame_f1": r.frame_f1, "mean_iou": r.mean_iou,
                     "seg_ap@0.5": r["seg_ap@0.5"], "time_flagged": r.time_flagged, "n_clips": r.n_clips})
P = pd.read_csv(RUNS["modern TCN"] / "predicted_intervals.csv")          # same 500 splices + Cosmos test clips
for typ, g in P.groupby("type"):
    frac = np.array([min(sum(b - a for a, b in json.loads(t)), d) / d for t, d in zip(g.true_fake_s, g.duration_s)])
    f1 = np.where(frac > 0, 2 * frac / (1 + frac), 0.0)
    rows.append({"model": "trivial: flag whole clip", "method": "-", "type": typ, "frame_precision": frac.mean(),
                 "frame_recall": 1.0 if frac.any() else np.nan, "frame_f1": f1.mean() if frac.any() else 0.0,
                 "mean_iou": frac[frac > 0].mean() if frac.any() else np.nan, "seg_ap@0.5": np.nan,
                 "time_flagged": 1.0, "n_clips": len(g)})
R = pd.DataFrame(rows)
out = ROOT / "modern/results/tables"
R.to_csv(out / "localisation_comparison.csv", index=False)
t = R[R.method.isin(["threshold", "-"])]
md = ["# Localisation (test clips, threshold method, tau tuned on validation)", "",
      "Frame F1 per clip type (S3 = real-real control: no fake frames, so the column is the fraction of time falsely flagged).", "",
      t.pivot_table(index="model", columns="type", values="frame_f1", sort=False).drop(columns="S3").join(
          t[t.type == "S3"].set_index("model").time_flagged.rename("S3 false-alarm time")).round(3).to_markdown(), "",
      "Mean IoU", "", t.pivot_table(index="model", columns="type", values="mean_iou", sort=False).drop(columns="S3", errors="ignore").round(3).to_markdown()]
(out / "localisation_comparison.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
