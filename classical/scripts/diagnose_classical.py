#!/usr/bin/env python
"""Why are accuracy and recall low? Diagnostics for the 55-feature FakeParts SVM (T10 model).

Outputs results/diagnostics/: overfit_check.csv, thresholds.csv, false_alarms_by_source.csv,
missed_by_generator.csv, learning_curve.csv.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.svm import SVC

import classical
from classical.models.pipelines import feature_sets, score, training_sample

ROOT = classical.PROJECT_ROOT
OUT = ROOT / "results" / "diagnostics"
OUT.mkdir(parents=True, exist_ok=True)
b = joblib.load(ROOT / "data/models/svm55_fakeparts.joblib")
M, FS = b["models"], b["features"]
W = pd.read_parquet(ROOT / "data/features/windows_main.parquet")
d = W[(W.role == "main") & (W.dataset == "fakeparts")].copy()
s = pd.Series(np.nan, index=d.index)
full = d.has_second_order.values
s[full] = score(M["full"], d.loc[full, FS["full"]].values.astype(float))
if (~full).any():
    s[~full] = score(M["reduced"], d.loc[~full, FS["reduced"]].values.astype(float))
d["s"] = s
c = d.groupby("video_id").agg(s=("s", "mean"), y=("label_clip", lambda x: int(x.iloc[0] == "fake")),
                              part=("partition", "first"), gen=("generator_or_method", "first"))

# 1. overfitting
pd.DataFrame([{"partition": p, "auroc": roc_auc_score(x.y, x.s), "n_real": int((x.y == 0).sum()),
               "n_fake": int(x.y.sum())} for p, x in c.groupby("part")]).to_csv(OUT / "overfit_check.csv", index=False)

# 2. thresholds (all chosen on validation; test oracle for reference only)
va, te = c[c.part == "val"], c[c.part == "test"]
fpr, tpr, th = roc_curve(va.y, va.s)
rows = []
for name, t in [("1% FPR on val", np.quantile(va[va.y == 0].s, 0.99)), ("5% FPR on val", np.quantile(va[va.y == 0].s, 0.95)),
                ("Youden on val", th[np.argmax(tpr - fpr)]), ("SVM default (0)", 0.0)]:
    p = te.s > t
    rows.append({"threshold": name, "value": t, "accuracy": (p == (te.y == 1)).mean(),
                 "false_alarms": p[te.y == 0].mean(), "recall": p[te.y == 1].mean()})
pd.DataFrame(rows).to_csv(OUT / "thresholds.csv", index=False)

# 3. errors at the default boundary
r, f = te[te.y == 0], te[te.y == 1]
r.groupby("gen").apply(lambda g: pd.Series({"n": len(g), "false_alarm_rate": (g.s > 0).mean(),
                                            "median_score": g.s.median()})).to_csv(OUT / "false_alarms_by_source.csv")
f.groupby("gen").apply(lambda g: pd.Series({"n": len(g), "missed": (g.s <= 0).mean(), "median_score": g.s.median()})) \
    .sort_values("missed", ascending=False).to_csv(OUT / "missed_by_generator.csv")

# 4. learning curve (SVM C=3, gamma=scale, 45 complete features)
cols = feature_sets(d.columns)["reduced"]
tr, tw = d[d.partition == "train"], d[d.partition == "test"]
rng = np.random.default_rng(0)
vids = tr.video_id.unique()
lc = []
for frac in (0.25, 0.5, 1.0):
    keep = set(rng.choice(vids, int(frac * len(vids)), replace=False)) if frac < 1 else set(vids)
    sm = training_sample(tr[tr.video_id.isin(keep)], 4, 42)
    m = Pipeline([("i", SimpleImputer()), ("p", PowerTransformer()), ("s", StandardScaler()),
                  ("m", SVC(C=3, gamma="scale", class_weight="balanced"))])
    m.fit(sm[cols].values, sm.label.values, m__sample_weight=sm.w.values)
    sc = tw.assign(z=m.decision_function(tw[cols].values)).groupby("video_id").agg(
        z=("z", "mean"), y=("label_clip", lambda x: int(x.iloc[0] == "fake")))
    lc.append({"train_fraction": frac, "train_videos": len(keep), "test_auroc": roc_auc_score(sc.y, sc.z)})
pd.DataFrame(lc).to_csv(OUT / "learning_curve.csv", index=False)
for f_ in sorted(OUT.glob("*.csv")):
    print(f"\n== {f_.name} ==\n", pd.read_csv(f_).round(3).to_string(index=False))
