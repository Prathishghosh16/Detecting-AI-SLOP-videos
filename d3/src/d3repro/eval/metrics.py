"""AP / AUROC and the real-fake pairing protocols.

Paper protocol (eval.py:55,78 and datasets.py:74-75 in Zig-HS/D3 @ c798fbc):
  per generator, first 1000 reals + first <=1000 fakes; AP with REAL as the positive
  class and the raw std as score. The repo's "first 1000" follows os.walk order, which is
  not reproducible, so we draw fixed-seed samples instead (DEVIATIONS.md).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def ap_auc(real_scores, fake_scores) -> dict:
    """Scores follow D3's convention: higher = more real."""
    r = np.asarray(real_scores, float)
    f = np.asarray(fake_scores, float)
    s = np.concatenate([r, f])
    is_real = np.concatenate([np.ones_like(r), np.zeros_like(f)])
    return {
        "ap_real_pos": float(average_precision_score(is_real, s)),       # paper's AP
        "ap_fake_pos": float(average_precision_score(1 - is_real, -s)),  # fake as positive
        "auroc": float(roc_auc_score(is_real, s)),                       # symmetric
        "n_real": int(len(r)),
        "n_fake": int(len(f)),
    }


def _sample(ids: np.ndarray, n: int, seed: int) -> np.ndarray:
    ids = np.sort(np.asarray(ids))
    if n >= len(ids):
        return ids
    return np.sort(np.random.default_rng(seed).choice(ids, size=n, replace=False))


def pair(real_ids, fake_ids, protocol: str, seed: int = 42, cap: int = 1000):
    """Return (real_ids, fake_ids) used for one generator under a protocol.

    paper    : same `cap` reals for every generator; fakes capped at `cap`
    balanced : n_real = n_fake = min(len(fakes), cap); reals resampled per generator size
    all      : every real vs every fake
    """
    real_ids = np.asarray(real_ids)
    fake_ids = np.asarray(fake_ids)
    if protocol == "paper":
        return _sample(real_ids, cap, seed), _sample(fake_ids, cap, seed + 1)
    if protocol == "balanced":
        f = _sample(fake_ids, cap, seed + 1)
        return _sample(real_ids, len(f), seed), f
    if protocol == "all":
        return np.sort(real_ids), np.sort(fake_ids)
    raise ValueError(f"unknown protocol {protocol!r}")
