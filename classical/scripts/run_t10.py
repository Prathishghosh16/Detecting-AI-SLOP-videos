#!/usr/bin/env python
"""T10 — clip-level evaluation at a fixed false-alarm rate (55-feature SVM, D-H two-model scheme).

For each dataset: train the final SVM on the TRAIN partition (same grid as T8), choose the clip aggregation
(mean / max / top-2) on validation, set thresholds at the (1 - alpha) quantile of VALIDATION REAL scores
(clip level and window level), then report on the TEST partition:
  * homogeneous control: fully-real and fully-fake test clips (FPR on reals, recall on fakes, per generator)
  * FakeParts splices (test partition): share of S1-S4 clips flagged; S3 = real+real -> false alarms;
    window-level flag rates for windows that straddle a cut vs windows that do not
Saves the models to data/models/ (gitignored) for T11 and predict.py.
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import classical
from classical.config import config_hash, load_config
from classical.models.pipelines import clip_scores, feature_sets, fit_model, score, training_sample

ROOT = classical.PROJECT_ROOT
OUT = ROOT / "results" / "t10"
MOD = ROOT / "data" / "models"
OUT.mkdir(parents=True, exist_ok=True)
MOD.mkdir(parents=True, exist_ok=True)
cfg = load_config()
alpha = cfg["threshold"]["alpha"]
W = pd.read_parquet(ROOT / "data/features/windows_main.parquet")
SPL = pd.read_parquet(ROOT / "data/features/windows_splices.parquet")
fs = feature_sets(W.columns)


def window_scores(models, df):
    s = pd.Series(np.nan, index=df.index)
    full = df.has_second_order.values
    if full.any():
        s[full] = score(models["full"], df.loc[full, fs["full"]].values.astype(float))
    if (~full).any():
        s[~full] = score(models["reduced"], df.loc[~full, fs["reduced"]].values.astype(float))
    return s


summary, per_gen, splice_rows = [], [], []
for ds in ("fakeparts", "genvideo"):
    d = W[(W.role == "main") & (W.dataset == ds)]
    tr, va, te = (d[d.partition == p] for p in ("train", "val", "test"))
    samp = training_sample(tr, cfg["windows"]["max_windows_per_video"], cfg["seed"])
    models, params = {}, {}
    for name, cols in fs.items():
        s = samp if name == "reduced" else samp[samp.has_second_order]
        models[name], params[name] = fit_model("svm", s[cols].values.astype(float), s.label.values, s.w.values,
                                               s.split_group.values, seed=cfg["seed"])
    va = va.assign(s=window_scores(models, va))
    te = te.assign(s=window_scores(models, te))
    lab = lambda df: df.groupby("video_id").agg(y=("label_clip", lambda x: int(x.iloc[0] == "fake")),  # noqa: E731
                                                gen=("generator_or_method", "first"))
    cva, cte = clip_scores(va).join(lab(va)), clip_scores(te).join(lab(te))
    agg = max(["mean", "max", "top2"], key=lambda k: roc_auc_score(cva.y, cva[k]))
    thr_clip = float(np.quantile(cva.loc[cva.y == 0, agg], 1 - alpha))
    thr_win = float(np.quantile(va.loc[va.label_clip == "real", "s"], 1 - alpha))
    joblib.dump({"models": models, "features": fs, "agg": agg, "thr_clip": thr_clip, "thr_win": thr_win,
                 "params": params, "config_hash": config_hash(cfg), "dataset": ds}, MOD / f"svm55_{ds}.joblib")
    flag = cte[agg] > thr_clip
    real, fake = cte.y == 0, cte.y == 1
    summary.append({"dataset": ds, "clip_agg": agg, "auroc": roc_auc_score(cte.y, cte[agg]),
                    "fpr_real_clips": float(flag[real].mean()), "recall_fake_clips": float(flag[fake].mean()),
                    "accuracy": float((flag == cte.y.astype(bool)).mean()), "n_real": int(real.sum()),
                    "n_fake": int(fake.sum()), "window_fpr_real": float((te.loc[te.label_clip == "real", "s"] > thr_win).mean()),
                    "threshold_clip": thr_clip})
    for g, c in cte[fake].groupby("gen"):
        per_gen.append({"dataset": ds, "generator": g, "n": len(c), "recall": float((c[agg] > thr_clip).mean())})

    if ds == "fakeparts":                                     # splices: same model, same thresholds
        sp = SPL[SPL.partition == "test"].copy()
        sp["s"] = window_scores(models, sp)
        sp["type"] = sp.generator_or_method.str.split("/").str[1]
        csp = clip_scores(sp).join(sp.groupby("video_id").type.first())
        for t, c in csp.groupby("type"):
            w = sp[sp.type == t]
            splice_rows.append({
                "type": t, "n_clips": len(c), "truth": {"S1": "real+fake (paired)", "S2": "real+fake", "S3": "real+real",
                                                         "S4": "fake+fake"}[t],
                "clips_flagged": float((c[agg] > thr_clip).mean()),
                "cut_windows_flagged": float((w.loc[w.straddles_cut, "s"] > thr_win).mean()),
                "no_cut_windows_flagged": float((w.loc[~w.straddles_cut, "s"] > thr_win).mean()),
                "real_windows_flagged": float((w.loc[w.phi == 0, "s"] > thr_win).mean()) if (w.phi == 0).any() else np.nan,
                "fake_windows_flagged": float((w.loc[w.phi == 1, "s"] > thr_win).mean()) if (w.phi == 1).any() else np.nan})

S, G, P = pd.DataFrame(summary), pd.DataFrame(per_gen), pd.DataFrame(splice_rows)
S.to_csv(OUT / "clip_level_summary.csv", index=False)
G.to_csv(OUT / "recall_per_generator.csv", index=False)
P.to_csv(OUT / "splice_flag_rates.csv", index=False)
pd.set_option("display.width", 220)
print("== Homogeneous control (test partition, fully-real vs fully-fake clips) ==")
print(S.round(3).to_string(index=False))
print("\n== Recall at the 1% threshold, per generator ==")
print(G.round(3).to_string(index=False))
print("\n== FakeParts test splices: share flagged at the same thresholds ==")
print(P.round(3).to_string(index=False))
