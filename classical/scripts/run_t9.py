#!/usr/bin/env python
"""T9 — feature analysis (CLAUDE.md §7), trimmed per the user (+ fps-leak ranking, option c).

    python scripts/run_t9.py ablation        # family ablation + leak-free set, SVM, all held-out folds
    python scripts/run_t9.py importance      # clusters, grouped permutation importance + stability (8 folds)

SVM hyperparameters are FIXED a priori (C=3, gamma='scale') so no fold's test generator influences them;
the full/reduced two-model scheme of D-H is kept for every feature subset.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.svm import SVC

import classical
from classical.config import load_config
from classical.features.families import SECOND_ORDER_COLS
from classical.models.pipelines import training_sample

ROOT = classical.PROJECT_ROOT
OUT = ROOT / "results" / "t9"
OUT.mkdir(parents=True, exist_ok=True)
cfg = load_config()
W = pd.read_parquet(ROOT / "data/features/windows_main.parquet")
W = W[W.role == "main"].reset_index(drop=True)
FEAT = [c for c in W.columns if c.split("_")[0] in ("A", "B", "C", "D")]
FAMS = ["A", "B", "C", "D"]
LEAK_THRESHOLD = 0.2                   # |paired effect size| in the frame-drop test (control 7)
REP_FOLDS = ["inpainting/rovi", "inpainting/diffueraser", "inpainting/propainter", "t2v/sora_720p",
             "t2v/veo2", "style/anyv2v", "faceswap/insightface", "t2v/cogvideox"]


def svm():
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("pt", PowerTransformer()), ("sc", StandardScaler()),
                     ("m", SVC(kernel="rbf", C=3, gamma="scale", class_weight="balanced", random_state=0))])


def leak_scores() -> pd.Series:
    s = pd.read_csv(ROOT / "results/controls/framedrop_feature_shift.csv").set_index("feature").effect_size.abs()
    return s.reindex(FEAT).fillna(0)


def folds(ds):
    d = W[W.dataset == ds]
    reals, fakes = d[d.label_clip == "real"], d[d.label_clip == "fake"]
    for g in sorted(fakes.generator_or_method.unique()):
        o = fakes[fakes.generator_or_method != g]
        yield (ds, g, pd.concat([o[o.partition == "train"], reals[reals.partition == "train"]]),
               pd.concat([o[o.partition == "val"], reals[reals.partition == "val"]]),
               pd.concat([fakes[fakes.generator_or_method == g], reals[reals.partition == "test"]]))


def fit_pair(tr, cols):
    samp = training_sample(tr, cfg["windows"]["max_windows_per_video"], cfg["seed"])
    red = [c for c in cols if c not in SECOND_ORDER_COLS]
    full = samp[samp.has_second_order]
    mf = svm().fit(full[cols].values, full.label.values, m__sample_weight=full.w.values) if cols else None
    mr = svm().fit(samp[red].values, samp.label.values, m__sample_weight=samp.w.values) if red else None
    return mf, mr, red


def window_scores(models, df, cols):
    mf, mr, red = models
    s = pd.Series(np.nan, index=df.index)
    long_ = df.has_second_order.values
    if mf is not None and long_.any():
        s[long_] = mf.decision_function(df.loc[long_, cols].values)
    short = ~long_ if mf is not None else np.ones(len(df), bool)
    if mr is not None and short.any():
        s[short] = mr.decision_function(df.loc[short, red].values)
    return s


def clip_auc(df, s):
    c = df.assign(s=s).groupby("video_id").agg(s=("s", "mean"), y=("label_clip", lambda x: int(x.iloc[0] == "fake")))
    c = c.dropna()
    return roc_auc_score(c.y, c.s) if c.y.nunique() == 2 else np.nan


# ----------------------------------------------------------------------------------------- ablation
def feature_sets():
    leak = leak_scores()
    sets = {"all 55": FEAT}
    for f in FAMS:
        sets[f"without {f}"] = [c for c in FEAT if c.split("_")[0] != f]
        sets[f"only {f}"] = [c for c in FEAT if c.split("_")[0] == f]
    sets["leak-free"] = [c for c in FEAT if leak[c] < LEAK_THRESHOLD]
    return sets


def ablation_one(ds, g, tr, te, name, cols):
    models = fit_pair(tr, cols)
    return {"dataset": ds, "generator": g, "set": name, "n_features": len(cols),
            "auroc": clip_auc(te, window_scores(models, te, cols))}


def run_ablation():
    sets = feature_sets()
    jobs = [(ds, g, tr, te, n, c) for ds in ("fakeparts", "genvideo") for ds, g, tr, va, te in folds(ds)
            for n, c in sets.items()]
    print(f"{len(jobs)} fits ...", flush=True)
    rows = Parallel(n_jobs=-1, verbose=5)(delayed(ablation_one)(*j) for j in jobs)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "ablation.csv", index=False)
    piv = r.groupby(["dataset", "set"]).auroc.mean().unstack(0)
    order = ["all 55", "leak-free"] + [f"without {f}" for f in FAMS] + [f"only {f}" for f in FAMS]
    piv = piv.reindex(order)
    piv["n_features"] = [len(sets[k]) for k in piv.index]
    piv.to_csv(OUT / "ablation_summary.csv")
    print(piv.round(3).to_string())
    inp = r[r.generator.str.startswith("inpainting")].pivot_table(index="set", columns="generator", values="auroc")
    print("\ninpainting folds:\n", inp.reindex(order).round(3).to_string())
    leak = leak_scores()
    print(f"\nleak-free set drops {len(FEAT) - len(sets['leak-free'])} features with |frame-drop effect| >= "
          f"{LEAK_THRESHOLD}: {sorted(set(FEAT) - set(sets['leak-free']))}")


# ----------------------------------------------------------------------------------------- importance
def clusters_for(tr, cols, thr=0.8):
    rho = tr[cols].astype(float).rank().corr().abs().fillna(0).values
    np.fill_diagonal(rho, 1)
    Z = linkage(squareform(1 - rho, checks=False), method="average")
    lab = fcluster(Z, t=1 - thr, criterion="distance")
    return {k: [c for c, l in zip(cols, lab) if l == k] for k in sorted(set(lab))}


def perm_importance(models, df, cols, groups, reps, seed):
    base = clip_auc(df, window_scores(models, df, cols))
    rng = np.random.default_rng(seed)
    out = {}
    for k, members in groups.items():
        drops = []
        for _ in range(reps):
            d = df.copy()
            perm = rng.permutation(len(d))
            d[members] = d[members].values[perm]          # permute the whole cluster together
            drops.append(base - clip_auc(d, window_scores(models, d, cols)))
        out[k] = float(np.mean(drops))
    return base, out


def importance_fold(ds, g, tr, va, te, n_boot=5, top_k=6):
    cl = clusters_for(tr, FEAT)
    name = {k: " + ".join(v[:3]) + (f" (+{len(v) - 3})" if len(v) > 3 else "") for k, v in cl.items()}
    models = fit_pair(tr, FEAT)
    base_te, imp_te = perm_importance(models, te, FEAT, cl, reps=3, seed=0)      # reported importance
    hits = {k: 0 for k in cl}                                                   # nested stability (val only)
    groups = tr.split_group.unique()
    rng = np.random.default_rng(1)
    for b in range(n_boot):
        keep = set(rng.choice(groups, size=len(groups), replace=True))
        mb = fit_pair(tr[tr.split_group.isin(keep)], FEAT)
        _, imp_va = perm_importance(mb, va, FEAT, cl, reps=1, seed=b)
        for k in sorted(imp_va, key=imp_va.get, reverse=True)[:top_k]:
            hits[k] += 1
    stable = [k for k in cl if hits[k] / n_boot >= 0.7]
    sel = [c for k in stable for c in cl[k]]
    auc_sel = clip_auc(te, window_scores(fit_pair(tr, sel), te, sel)) if sel else np.nan
    leak = leak_scores()
    rows = [{"dataset": ds, "generator": g, "cluster": name[k], "n_members": len(cl[k]),
             "members": ";".join(cl[k]), "family": ",".join(sorted({c.split("_")[0] for c in cl[k]})),
             "perm_importance_test": imp_te[k], "stability_val": hits[k] / n_boot, "selected": k in stable,
             "max_fps_leak": float(leak[cl[k]].max())} for k in cl]
    summ = {"dataset": ds, "generator": g, "auroc_all": base_te, "auroc_selected": auc_sel,
            "n_selected_features": len(sel), "n_clusters": len(cl)}
    return rows, summ


def run_importance():
    jobs = [f for f in folds("fakeparts") if f[1] in REP_FOLDS]
    res = Parallel(n_jobs=4, verbose=5)(delayed(importance_fold)(*j) for j in jobs)
    rows = pd.DataFrame([r for rr, _ in res for r in rr])
    summ = pd.DataFrame([s for _, s in res])
    rows.to_csv(OUT / "cluster_importance.csv", index=False)
    summ.to_csv(OUT / "selected_vs_all.csv", index=False)
    agg = (rows.groupby("members").agg(cluster=("cluster", "first"), family=("family", "first"),
                                       mean_importance=("perm_importance_test", "mean"),
                                       folds_selected=("selected", "sum"), mean_stability=("stability_val", "mean"),
                                       max_fps_leak=("max_fps_leak", "first"), n_folds=("generator", "nunique"))
           .sort_values("mean_importance", ascending=False))
    agg.to_csv(OUT / "cluster_importance_summary.csv")
    pd.set_option("display.width", 220, "display.max_colwidth", 70)
    print(agg.head(15).round(4).to_string(index=False))
    print("\nselected subset vs all (nested selection on validation):\n", summ.round(3).to_string(index=False))


if __name__ == "__main__":
    {"ablation": run_ablation, "importance": run_importance}[sys.argv[1]]()
