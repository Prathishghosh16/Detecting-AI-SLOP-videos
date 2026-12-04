#!/usr/bin/env python
"""Resolution-matched evaluation (§15 M5 (d)): per held-out fold, keep only the test clips whose resolution occurs
among BOTH the test reals and the test fakes of that fold, so file resolution cannot separate the classes. Scores
and thresholds are the ones already saved (thresholds chosen on full validation, unchanged).

    python modern/scripts/resolution_matched.py
Writes modern/results/tables/resolution_matched{,_summary}.csv.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from classical.eval.protocol import auc, threshold_metrics

ROOT = Path(__file__).resolve().parents[2]
info = pd.read_parquet(ROOT / "modern/data/clip_info.parquet").set_index("video_id")


def matched(c: pd.DataFrame) -> pd.DataFrame:
    c = c.join(info[["res"]], how="left")
    shared = set(c[c.y == 0].res) & set(c[c.y == 1].res)
    return c[c.res.isin(shared)]


def evaluate(pipeline, dataset, model, fold, clips, agg, ops):
    g = fold.replace("__", "/")
    sel = (clips.y == 0) | ((clips.y == 1) & (clips.gen == g))
    c = matched(clips[sel])
    rows = []
    for _, o in ops[ops.level == "clip"].iterrows():
        m = threshold_metrics(c.y, c[agg], o.threshold) if c.y.nunique() == 2 else {}
        rows.append({"pipeline": pipeline, "dataset": dataset, "model": model, "fold": g, "operating_point": o.operating_point,
                     "auroc": auc(c.y, c[agg]) if len(c) else np.nan, "n_real": int((c.y == 0).sum()), "n_fake": int(c.y.sum()),
                     "resolutions": ",".join(sorted(set(c.res.dropna()))), **{k: m.get(k, np.nan) for k in ("precision", "recall", "f1", "fpr")}})
    return rows


def main():
    rows = []
    for mj in (ROOT / "classical/results/models/md3").glob("*/*/*/metrics.json"):
        ds, meth, fold = mj.parts[-4:-1]
        m = json.loads(mj.read_text())
        rows += evaluate("classical", ds, {"svm": "SVM-55", "svm43": "SVM-43", "rf": "RF-55"}.get(meth, meth), fold,
                         pd.read_parquet(mj.parent / "clips_test.parquet"), m["clip_agg"], pd.read_csv(mj.parent / "operating_points.csv"))
    for mj in (ROOT / "modern/results/runs").glob("*/*/*/*/*/seed0/metrics.json"):
        ds, enc, var, head, fold = mj.parts[-7:-2]
        if fold == "ALL" or not (mj.parent / "operating_points.csv").exists():
            continue
        m = json.loads(mj.read_text())
        rows += evaluate("modern", ds, f"{head} [{enc.split('__')[1]}, {var}]", fold, pd.read_parquet(mj.parent / "clips.parquet"),
                         m.get("agg", m.get("clip_agg", "fused")), pd.read_csv(mj.parent / "operating_points.csv"))
    R = pd.DataFrame(rows)
    out = ROOT / "modern/results/tables"
    out.mkdir(parents=True, exist_ok=True)
    R.to_csv(out / "resolution_matched.csv", index=False)
    usable = R[(R.n_real >= 10) & (R.n_fake >= 10)]
    S = usable.groupby(["dataset", "pipeline", "model", "operating_point"]).agg(
        folds=("fold", "nunique"), auroc=("auroc", "mean"), precision=("precision", "mean"), recall=("recall", "mean"),
        f1=("f1", "mean"), n_real=("n_real", "mean"), n_fake=("n_fake", "mean")).round(3).reset_index()
    S.to_csv(out / "resolution_matched_summary.csv", index=False)
    print(S[S.operating_point == "bestf1_val"].to_string(index=False))
    print("\nfolds with >= 10 real and >= 10 fake matched clips:",
          usable.groupby(["dataset", "pipeline", "model"]).fold.nunique().to_dict())


if __name__ == "__main__":
    main()
