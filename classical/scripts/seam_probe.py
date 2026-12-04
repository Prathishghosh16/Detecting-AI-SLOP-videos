#!/usr/bin/env python
"""T7 item 5 — boundary-window probe on materialised splices (seam artifacts).

(i)  cut detectability: S3 windows that straddle a cut vs S3 windows that do not (all real)
(ii) fake vs cut:       S2 straddling windows vs S3 straddling windows (both contain a cut)
RF, 5-fold group CV by splice; 45 features without the acceleration columns (+ all 55 as a second view).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import classical
from classical.features.families import SECOND_ORDER_COLS

ROOT = classical.PROJECT_ROOT
w = pd.read_parquet(ROOT / "data/features/windows_splices.parquet")
w["type"] = w.generator_or_method.str.split("/").str[1]
feat = [c for c in w.columns if c.split("_")[0] in ("A", "B", "C", "D")]
f45 = [c for c in feat if c not in SECOND_ORDER_COLS]


def probe(pos, neg, cols):
    d = pd.concat([pos.assign(y=1), neg.assign(y=0)])
    X, y, g = d[cols].astype(float).fillna(d[cols].median()).values, d.y.values, d.video_id.values
    s = np.zeros(len(d))
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        rf = RandomForestClassifier(300, min_samples_leaf=3, n_jobs=-1, random_state=0,
                                    class_weight="balanced_subsample").fit(X[tr], y[tr])
        s[te] = rf.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, s), int(y.sum()), int((1 - y).sum())


rows = []
s3, s2 = w[w.type == "S3"], w[w.type == "S2"]
for name, cols in (("45 feats", f45), ("55 feats", feat)):
    a, npos, nneg = probe(s3[s3.straddles_cut], s3[~s3.straddles_cut], cols)
    rows.append({"probe": "(i) S3 cut vs no-cut (all real)", "features": name, "auroc": a, "n_pos": npos, "n_neg": nneg})
    a, npos, nneg = probe(s2[s2.straddles_cut], s3[s3.straddles_cut], cols)
    rows.append({"probe": "(ii) S2 cut+fake vs S3 cut-only", "features": name, "auroc": a, "n_pos": npos, "n_neg": nneg})
r = pd.DataFrame(rows)
(ROOT / "results/controls").mkdir(parents=True, exist_ok=True)
r.to_csv(ROOT / "results/controls/seam_probe.csv", index=False)
print(r.round(3).to_string(index=False))
print("\nwindows per type:", w.groupby("type").agg(windows=("video_id", "size"), straddling=("straddles_cut", "sum")).to_dict("index"))
