"""Model pipelines (CLAUDE.md §6) — all preprocessing inside sklearn Pipelines, fit on training folds only.

Methods (D-L: logistic regression dropped as a model baseline):
  gnb   : Yeo-Johnson PowerTransformer -> StandardScaler -> GaussianNB
  maha  : one-class Mahalanobis distance to REAL training windows (Ledoit-Wolf), score = distance
  rf    : RandomForest, class_weight balanced_subsample
  svm   : median imputer -> PowerTransformer -> StandardScaler -> RBF SVC (class_weight balanced)
Two-model scheme (D-H): a full model on the 55 features (windows with >= 5 frames) and a reduced model on
the 45 non-acceleration features (all windows); short windows are scored by the reduced model only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.svm import SVC

from classical.features.families import SECOND_ORDER_COLS


def feature_sets(columns) -> dict[str, list[str]]:
    full = [c for c in columns if c.split("_")[0] in ("A", "B", "C", "D")]
    return {"full": full, "reduced": [c for c in full if c not in SECOND_ORDER_COLS]}


class Mahalanobis(BaseEstimator, ClassifierMixin):
    """One-class reference scorer: fit on real windows only (y == 0); higher score = further from real."""

    def fit(self, X, y, sample_weight=None):
        self.pt_ = PowerTransformer().fit(X[y == 0])
        Z = self.pt_.transform(X[y == 0])
        self.cov_ = LedoitWolf().fit(Z)
        self.classes_ = np.array([0, 1])
        return self

    def decision_function(self, X):
        return self.cov_.mahalanobis(self.pt_.transform(X))

    def predict_proba(self, X):                   # monotone in the distance (only ranks are used)
        d = self.decision_function(X)
        p = 1 - np.exp(-d / max(np.median(d), 1e-9))
        return np.c_[1 - p, p]


def make(method: str, seed: int = 0):
    if method == "gnb":
        return Pipeline([("pt", PowerTransformer()), ("sc", StandardScaler()), ("m", GaussianNB())]), {}
    if method == "maha":
        return Mahalanobis(), {}
    if method == "rf":
        est = RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample", n_jobs=-1,
                                     random_state=seed)
        grid = {"max_depth": [None, 12], "min_samples_leaf": [1, 5], "max_features": ["sqrt", 0.3]}
        return est, grid
    if method == "svm":
        est = Pipeline([("imp", SimpleImputer(strategy="median")), ("pt", PowerTransformer()),
                        ("sc", StandardScaler()),
                        ("m", SVC(kernel="rbf", class_weight="balanced", cache_size=1000, random_state=seed))])
        grid = {"m__C": [0.3, 3, 30], "m__gamma": ["scale", 0.003, 0.03]}
        return est, grid
    raise ValueError(method)


def fit_model(method, X, y, w, groups, seed=0, n_splits=3):
    """Fit with group-k-fold grid search on the given (training-only) data; returns (estimator, best_params)."""
    est, grid = make(method, seed)
    if not grid:
        if method == "maha":
            return est.fit(X, y), {}
        return est.fit(X, y, **({"m__sample_weight": w} if method == "gnb" else {})), {}
    gs = GridSearchCV(est, grid, scoring="roc_auc", cv=GroupKFold(n_splits=n_splits), n_jobs=-1 if method == "svm" else 1,
                      refit=True)
    fit_kw = {"sample_weight": w} if method == "rf" else {"m__sample_weight": w}
    gs.fit(X, y, groups=groups, **fit_kw)
    return gs.best_estimator_, gs.best_params_


def score(est, X) -> np.ndarray:
    if isinstance(est, Pipeline) and isinstance(est[-1], GaussianNB):      # avoid saturated 0/1 ties
        lp = est.predict_log_proba(X)
        return lp[:, 1] - lp[:, 0]
    if hasattr(est, "decision_function") and not isinstance(est, RandomForestClassifier):
        try:
            return np.asarray(est.decision_function(X), float)
        except AttributeError:
            pass
    return est.predict_proba(X)[:, 1]


def training_sample(df: pd.DataFrame, max_per_video: int, seed: int) -> pd.DataFrame:
    """Pure windows only, <= max_per_video per video (seeded), weights so each video counts once and the two
    classes weigh equally at the video level (CLAUDE.md §6.2)."""
    d = df[(df.phi == 0) | (df.phi == 1)].copy()
    d["_r"] = np.random.default_rng(seed).random(len(d))
    d = d.sort_values(["video_id", "_r"]).groupby("video_id", group_keys=False).head(max_per_video)
    n_kept = d.groupby("video_id").video_id.transform("size")
    vids = d.drop_duplicates("video_id")
    n_cls = vids.label.value_counts()
    d["w"] = (1.0 / n_kept) * (len(vids) / (2 * d.label.map(n_cls)))
    return d.drop(columns="_r")


def clip_scores(win: pd.DataFrame, col: str = "s") -> pd.DataFrame:
    g = win.groupby("video_id")[col]
    return pd.DataFrame({"mean": g.mean(), "max": g.max(),
                         "top2": g.apply(lambda s: s.nlargest(2).mean())})
