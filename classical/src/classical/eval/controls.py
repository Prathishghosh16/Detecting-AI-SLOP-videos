"""Shortcut controls (CLAUDE.md §8.2) — reusable by the modern pipeline (no classical assumptions).

All controls use the fixed partitions from the manifest:
  standard   : train partition -> test partition, all generators mixed
  held-out g : train = other generators' fakes (train partition) + reals (train); test = all fakes of g + reals (test)
Scores are oriented so that higher = more likely fake; AUROC is reported per generator/method.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

META_COLS = ["native_fps", "duration_s", "width", "height", "file_bytes", "bitrate"]


def _models():
    return {
        "logreg": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                LogisticRegression(max_iter=2000, class_weight="balanced")),
        "hgb": HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.1,
                                              class_weight="balanced", random_state=0),
    }


def _auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else np.nan


def heldout_splits(df: pd.DataFrame):
    """Yield (generator, train_idx, test_idx) for leave-one-generator-out within one dataset."""
    reals = df[df.label_clip == "real"]
    fakes = df[df.label_clip == "fake"]
    for g in sorted(fakes.generator_or_method.unique()):
        tr = pd.concat([fakes[(fakes.generator_or_method != g) & (fakes.partition == "train")],
                        reals[reals.partition == "train"]])
        te = pd.concat([fakes[fakes.generator_or_method == g], reals[reals.partition == "test"]])
        yield g, tr.index, te.index


def clip_classifier_auc(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Train simple classifiers on `cols` (clip level); AUROC per generator, standard and held-out."""
    out = []
    y = (df.label_clip == "fake").astype(int)
    X = df[cols].astype(float)
    tr, te = df.index[df.partition == "train"], df.index[df.partition == "test"]
    for mname, model in _models().items():
        model.fit(X.loc[tr], y.loc[tr])
        s = pd.Series(model.predict_proba(X.loc[te])[:, 1], index=te)
        real_te = te[y.loc[te] == 0]
        for g in sorted(df.loc[df.label_clip == "fake", "generator_or_method"].unique()):
            gi = te[(df.loc[te, "generator_or_method"] == g).values]
            idx = real_te.append(gi)
            out.append({"split": "standard", "model": mname, "generator": g, "auroc": _auc(y.loc[idx], s.loc[idx]),
                        "n_fake_test": len(gi)})
        for g, a, b in heldout_splits(df):
            m2 = _models()[mname].fit(X.loc[a], y.loc[a])
            out.append({"split": "heldout", "model": mname, "generator": g,
                        "auroc": _auc(y.loc[b], m2.predict_proba(X.loc[b])[:, 1]),
                        "n_fake_test": int((df.loc[b, "label_clip"] == "fake").sum())})
    return pd.DataFrame(out)


def single_score_auc(df: pd.DataFrame, score: pd.Series) -> pd.DataFrame:
    """AUROC of one fixed score (higher = fake) per generator vs the dataset's reals (all partitions)."""
    y = (df.label_clip == "fake").astype(int)
    reals = df.index[y == 0]
    rows = []
    for g in sorted(df.loc[y == 1, "generator_or_method"].unique()):
        idx = reals.append(df.index[(df.generator_or_method == g).values])
        a = _auc(y.loc[idx], score.loc[idx])
        rows.append({"generator": g, "auroc": a, "auroc_best_direction": max(a, 1 - a)})
    return pd.DataFrame(rows)


def dataset_identity_probe(windows: pd.DataFrame, feat_cols: list[str], seed: int = 0) -> pd.DataFrame:
    """How well do the features predict `dataset`? Reals only and fakes only; 5-fold group CV (video groups)."""
    rows = []
    for lab in ("real", "fake"):
        d = windows[windows.label_clip == lab]
        y = (d.dataset == "fakeparts").astype(int).values
        X = d[feat_cols].astype(float).values
        groups = d.split_group.values
        scores = np.zeros(len(d))
        for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
            rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=seed,
                                        class_weight="balanced_subsample")
            rf.fit(X[tr], y[tr])
            scores[te] = rf.predict_proba(X[te])[:, 1]
        rows.append({"subset": f"{lab} only", "n_windows": len(d), "auroc_dataset_identity": _auc(y, scores)})
    return pd.DataFrame(rows)


def feature_diag_correlations(windows: pd.DataFrame, feat_cols: list[str], diag_cols: list[str]) -> pd.DataFrame:
    """Spearman ρ between each feature and each diagnostic, per dataset × class (reals-only, fakes-only)."""
    rows = []
    for (ds, lab), d in windows.groupby(["dataset", "label_clip"]):
        r = d[feat_cols + diag_cols].astype(float).rank().corr().loc[feat_cols, diag_cols]
        for f in feat_cols:
            for c in diag_cols:
                rows.append({"dataset": ds, "class": lab, "feature": f, "diagnostic": c, "spearman": r.loc[f, c]})
    return pd.DataFrame(rows)
