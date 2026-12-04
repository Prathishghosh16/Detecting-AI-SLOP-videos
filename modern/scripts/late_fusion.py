#!/usr/bin/env python
"""Rung 3 late fusion (spec §6.4): per held-out fold, a logistic regression on VALIDATION clips over
[modern clip score, classical clip score] (each at its own validation-chosen aggregation), applied to test.
Classical scores = MD-3 re-run (classical/results/models/md3/<dataset>/<method>/<fold>/).

    python modern/scripts/late_fusion.py --run-root modern/results/runs/fakeparts/facebook__dinov2-small/std/tcn \
        --dataset fakeparts [--classical svm43] [--seed 0]
Writes <run-root>_late_<classical>/<fold>/seed<k>/{metrics.json, operating_points.csv, clips.parquet}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from classical.eval.protocol import auc, operating_point_table

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--classical", default="svm43")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rr = Path(a.run_root)
    out_root = rr.parent / f"{rr.name}_late_{a.classical}"
    rows = []
    for fd in sorted(p for p in rr.iterdir() if (p / f"seed{a.seed}" / "metrics.json").exists()):
        md = fd / f"seed{a.seed}"
        cd = ROOT / "classical/results/models/md3" / a.dataset / a.classical / fd.name
        if not (cd / "metrics.json").exists():
            print("no classical scores for", fd.name)
            continue
        mm, cm = json.loads((md / "metrics.json").read_text()), json.loads((cd / "metrics.json").read_text())
        ma, ca = mm.get("agg", mm["clip_agg"]), cm["clip_agg"]
        def join(m_path, c_path):
            m, c = pd.read_parquet(m_path), pd.read_parquet(c_path)
            j = m[[ma, "y", "gen"]].rename(columns={ma: "modern"}).join(c[[ca]].rename(columns={ca: "classical"}), how="inner")
            return j
        va, te = join(md / "clips_val.parquet", cd / "clips_val.parquet"), join(md / "clips.parquet", cd / "clips_test.parquet")
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0)).fit(va[["modern", "classical"]].values, va.y.values)
        va["fused"] = lr.decision_function(va[["modern", "classical"]].values)
        te["fused"] = lr.decision_function(te[["modern", "classical"]].values)
        g = mm["fold"]
        sel = (te.y == 0) | ((te.y == 1) & ((te.gen == g) if g != "ALL" else True))
        t = te[sel]
        ops = operating_point_table(va, te, "fused", fake_gen=None if g == "ALL" else g)
        od = out_root / fd.name / f"seed{a.seed}"
        od.mkdir(parents=True, exist_ok=True)
        res = {"fold": g, "auroc": auc(t.y, t.fused), "ap": float(average_precision_score(t.y, t.fused)),
               "auroc_modern": auc(t.y, t.modern), "auroc_classical": auc(t.y, t.classical),
               "coef_modern_classical": [float(x) for x in lr[-1].coef_[0]], "n_val": len(va), "n_test": int(sel.sum()),
               "n_test_unmatched": int(len(pd.read_parquet(md / "clips.parquet")) - len(te))}
        (od / "metrics.json").write_text(json.dumps(res, indent=1))
        ops.to_csv(od / "operating_points.csv", index=False)
        te.to_parquet(od / "clips.parquet")
        rows.append(res)
        print(f"{g:32s} AUROC fused {res['auroc']:.3f} | modern {res['auroc_modern']:.3f} | classical {res['auroc_classical']:.3f}")
    if rows:
        print("mean AUROC fused / modern / classical:",
              *(round(float(np.nanmean([r[k] for r in rows])), 3) for k in ("auroc", "auroc_modern", "auroc_classical")))


if __name__ == "__main__":
    main()
