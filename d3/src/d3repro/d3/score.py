"""D3 scores from per-frame features.

Reference: models/D3_model.py:72-80 (Zig-HS/D3 @ c798fbc). The repo omits the 1/Δt factors;
we keep them (paper fidelity). Δt is constant, so std is rescaled by 1/Δt² and every
ranking-based metric (AP, AUROC) is unchanged.

Convention: higher score = more volatile = more likely REAL.
"""
from __future__ import annotations

import numpy as np

MIN_FRAMES = 4  # mathematical minimum for a 2nd-order std (T-2 >= 2); the pipeline itself requires 8


def first_order(F0: np.ndarray, dt: float = 1 / 8, metric: str = "l2") -> np.ndarray:
    """F1(k), k = 1..T-1. l2: distance between consecutive frames; cos: cosine similarity."""
    F0 = np.asarray(F0, dtype=np.float64)
    if F0.ndim != 2:
        raise ValueError(f"F0 must be [T, D], got shape {F0.shape}")
    if metric == "l2":
        d = np.linalg.norm(F0[1:] - F0[:-1], axis=1)
    elif metric in ("cos", "cosine"):
        a = F0 / np.linalg.norm(F0, axis=1, keepdims=True)
        d = (a[1:] * a[:-1]).sum(axis=1)
    else:
        raise ValueError(f"unknown metric {metric!r}")
    return d / dt


def second_order(F0: np.ndarray, dt: float = 1 / 8, metric: str = "l2") -> np.ndarray:
    """F2(k) = (F1(k) - F1(k-1)) / Δt, k = 2..T-1."""
    f1 = first_order(F0, dt, metric)
    return (f1[1:] - f1[:-1]) / dt


def d3_score(F0: np.ndarray, dt: float = 1 / 8, metric: str = "l2") -> float:
    """Std (ddof=1, as torch.std) of the second-order feature. Higher = more real."""
    if np.asarray(F0).shape[0] < MIN_FRAMES:
        raise ValueError(f"need >= {MIN_FRAMES} frames, got {np.asarray(F0).shape[0]}")
    return float(np.std(second_order(F0, dt, metric), ddof=1))


def first_order_score(F0: np.ndarray, dt: float = 1 / 8, metric: str = "l2") -> float:
    """Ablation: std (ddof=1) of the first-order feature.

    The repo has no first-order code; using the same statistic (std) one order lower is
    our assumption for the paper's first- vs second-order ablation (see DEVIATIONS.md).
    """
    if np.asarray(F0).shape[0] < 3:
        raise ValueError("need >= 3 frames for a first-order std")
    return float(np.std(first_order(F0, dt, metric), ddof=1))
