"""Score cached features and compute per-generator metrics (used by scripts/evaluate.py)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from d3repro.d3.score import d3_score, first_order_score
from d3repro.eval.metrics import ap_auc, pair

# Paper Table 1 (D3, XCLIP-B/16, L2, AP %)
PAPER_AP = {"Crafter": 98.53, "Gen2": 99.39, "HotShot": 98.52, "Lavie": 97.22, "ModelScope": 97.12,
            "MoonValley": 99.52, "MorphStudio": 98.68, "Show_1": 99.18, "Sora": 99.91, "WildScrape": 96.49}


def load_features(feat_dir: str | Path) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Read every shard_*.npz (or, if none, the raw part files) under feat_dir."""
    feat_dir = Path(feat_dir)
    files = sorted(feat_dir.glob("shard_*.npz")) or sorted(feat_dir.glob("shard_*_parts/part_*.npz"))
    feats, metas = {}, []
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            off = np.concatenate([[0], np.cumsum(z["n_frames"])])
            for i, vid in enumerate(z["ids"].tolist()):
                if vid in feats:
                    raise ValueError(f"duplicate id {vid} in {f}")
                feats[vid] = z["feats"][off[i]:off[i + 1]].astype(np.float32)
                metas.append(json.loads(z["meta"][i]))
    return feats, pd.DataFrame(metas)


def dedup_consecutive(F: np.ndarray, tol: float = 1e-3) -> np.ndarray:
    """Drop frames whose feature equals the previous kept frame (repeated source frames)."""
    keep = [0]
    for k in range(1, len(F)):
        if np.abs(F[k] - F[keep[-1]]).max() > tol:
            keep.append(k)
    return F[keep]


def score_all(feats: dict[str, np.ndarray], dt: float = 1 / 8) -> pd.DataFrame:
    rows = []
    for vid, F in feats.items():
        Fd = dedup_consecutive(F)
        rows.append({
            "id": vid,
            "T": len(F),
            "n_identical_pairs": len(F) - len(Fd),  # byte-level repeats survive only when JPEG q is stable
            "d3_l2": d3_score(F, dt, "l2"),
            "d3_cos": d3_score(F, dt, "cos"),
            "fo_l2": first_order_score(F, dt, "l2"),
            "fo_cos": first_order_score(F, dt, "cos"),
        })
    return pd.DataFrame(rows)


# score name -> how to turn the column into "higher = more real"
SCORES = {
    "d3_l2": lambda d: d["d3_l2"],
    "d3_cos": lambda d: d["d3_cos"],
    "fo_l2": lambda d: d["fo_l2"],
    "fo_cos": lambda d: d["fo_cos"],
    # single metadata features, sign fixed a priori (reals: low fps, long, small)
    "meta_neg_fps": lambda d: -d["fps"],
    "meta_duration": lambda d: d["duration"],
    "meta_neg_pixels": lambda d: -(d["width"] * d["height"]),
}


def metrics_table(df: pd.DataFrame, protocols=("paper", "balanced", "all"), seed: int = 42) -> pd.DataFrame:
    reals = df[df.label == "real"]
    out = []
    for gen in sorted(df.loc[df.label == "fake", "generator"].unique()):
        fakes = df[df.generator == gen]
        for proto in protocols:
            r_ids, f_ids = pair(reals.id.values, fakes.id.values, proto, seed=seed)
            sub = df.set_index("id")
            for name, fn in SCORES.items():
                rs, fs = fn(sub.loc[r_ids]).astype(float), fn(sub.loc[f_ids]).astype(float)
                rs, fs = rs[np.isfinite(rs)], fs[np.isfinite(fs)]
                if len(rs) < 2 or len(fs) < 2:
                    continue
                m = ap_auc(rs.values, fs.values)
                out.append({"generator": gen, "protocol": proto, "score": name, **m})
    return pd.DataFrame(out)
