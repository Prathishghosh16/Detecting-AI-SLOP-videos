"""Stages 4–5 — time windows and the feature families A–D (CLAUDE.md §5.2–5.5).

Windows: [t0, t0 + L) in seconds from the first sampled frame, hop H; windows with < min_frames frames are
dropped. Only robust statistics (mean / std / max / ratios) — no higher moments over time (§5.5).
Column naming: <family>_<name>_<stat>; resized-input variants of C/D use families `Crs` / `Drs` (D-G).
"""
from __future__ import annotations

import json

import numpy as np

from classical.features.primitives import FLOW_KEYS

EPS = 1e-6
DESCRIPTORS = ("thumb", "hsv", "lbp")


def window_bounds(t: np.ndarray, length: float, hop: float, min_frames: int) -> list[tuple[float, np.ndarray]]:
    if len(t) == 0:
        return []
    t0s = np.arange(t[0], t[-1] + 1e-9, hop)
    out = []
    for t0 in t0s:
        idx = np.where((t >= t0 - 1e-9) & (t < t0 + length - 1e-9))[0]
        if len(idx) >= min_frames:
            out.append((float(t0), idx))
        if t0 + length >= t[-1] + 1e-9:
            break                       # this window already reaches the last frame
    return out


def second_order(d: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """F1[k] = d[k]/Δt_k ;  F2[k] = (F1[k] − F1[k−1]) / ((Δt_k + Δt_{k−1}) / 2)  (non-uniform)."""
    dt = np.diff(t)
    f1 = d / np.maximum(dt, 1e-6)
    f2 = (f1[1:] - f1[:-1]) / np.maximum((dt[1:] + dt[:-1]) / 2, 1e-6) if len(f1) >= 2 else np.array([])
    return f1, f2


def _spec_frame_feats(p: np.ndarray) -> np.ndarray:
    """13 per-frame spectral features from p(r), r = 1..64."""
    r = np.arange(1, 65, dtype=np.float64)
    p = np.maximum(p.astype(np.float64), 1e-12)
    mid = (r >= 4) & (r <= 40)
    slope, intercept = np.polyfit(np.log(r[mid]), np.log(p[mid]), 1)
    tot = p.sum()
    hf = p[r > 32].sum() / tot
    flat = np.exp(np.mean(np.log(p))) / np.mean(p)
    edges = np.unique(np.round(np.logspace(0, np.log10(65), 9)).astype(int))
    edges = np.clip(np.linspace(1, 65, 9) if len(edges) < 9 else edges, 1, 65).astype(int)
    bands = [p[(r >= edges[i]) & (r < edges[i + 1])].sum() / tot for i in range(8)]
    return np.array([slope, intercept, hf, flat, *bands], np.float64)


SPEC_NAMES = ["slope", "intercept", "hfratio", "flatness"] + [f"band{i}" for i in range(8)]


SECOND_ORDER_COLS = [f"A_{d}_{s}" for d in DESCRIPTORS for s in ("f2_std", "f2_absmax", "ratio")] + ["B_mag_accel_std"]


def window_features(P: dict[str, np.ndarray], idx: np.ndarray, so_min_frames: int = 5) -> dict[str, float]:
    t = P["t"][idx]
    pairs = idx[:-1]                       # pair k = (idx[k], idx[k]+1); consecutive within window
    f: dict[str, float] = {}
    # ---------------- A: second-order temporal (3 descriptors × 6)
    for d in DESCRIPTORS:
        f1, f2 = second_order(P[f"d_{d}"][pairs], t)
        f[f"A_{d}_f1_mean"] = float(f1.mean())
        f[f"A_{d}_f1_std"] = float(f1.std())
        f[f"A_{d}_f1_max"] = float(f1.max())
        f[f"A_{d}_f2_std"] = float(f2.std()) if len(f2) else np.nan
        f[f"A_{d}_f2_absmax"] = float(np.abs(f2).max()) if len(f2) else np.nan
        f[f"A_{d}_ratio"] = float(f2.std() / (f1.mean() + EPS)) if len(f2) else np.nan
    # ---------------- B: optical flow (6 stats × mean/std + flow acceleration)
    fl = P["flow"][pairs]
    for j, k in enumerate(FLOW_KEYS):
        if k == "mag_std":
            continue
        f[f"B_{k}_mean"] = float(fl[:, j].mean())
        f[f"B_{k}_std"] = float(fl[:, j].std())
    mm = fl[:, FLOW_KEYS.index("mag_mean")]
    tm = (t[:-1] + t[1:]) / 2
    f["B_mag_accel_std"] = float((np.diff(mm) / np.maximum(np.diff(tm), 1e-6)).std()) if len(mm) >= 2 else np.nan
    # ---------------- C / D for both spatial inputs
    for fam_c, fam_d, v in (("C", "D", "native"), ("Crs", "Drs", "resized")):
        S = np.array([_spec_frame_feats(p) for p in P[f"spec_{v}"][idx]])
        axd = P[f"axdiag_{v}"][idx].astype(np.float64)
        for j, n in enumerate(SPEC_NAMES):
            f[f"{fam_c}_{n}_mean"] = float(S[:, j].mean())
        f[f"{fam_c}_axdiag_mean"] = float(axd.mean())
        for n in ("slope", "hfratio", "flatness"):
            f[f"{fam_c}_{n}_std"] = float(S[:, SPEC_NAMES.index(n)].std())
        f[f"{fam_c}_axdiag_std"] = float(axd.std())
        R = P[f"res_{v}"][idx]
        for j, n in enumerate(["dn_std", "dn_kurt", "dn_ac1", "npr_std", "npr_kurt", "npr_ac1"]):
            f[f"{fam_d}_{n}_mean"] = float(R[:, j].mean())
        f[f"{fam_d}_rescorr_mean"] = float(P[f"rescorr_{v}"][pairs].mean())
    if len(idx) < so_min_frames:          # D-H: too few frames for a meaningful spread of acceleration
        for c in SECOND_ORDER_COLS:
            f[c] = np.nan
    return f


def window_label(native_index: np.ndarray, fake_ranges_json: str | None, label_clip: str) -> float:
    """Fraction φ of fake frames in the window (from inclusive native-frame ranges)."""
    if label_clip == "real":
        return 0.0
    rng = json.loads(fake_ranges_json) if isinstance(fake_ranges_json, str) else None
    if not rng:                       # GenVideo fakes / FakeParts fakes labelled end-to-end
        return 1.0
    if isinstance(rng[0], (int, float)):
        rng = [rng]
    fake = np.zeros(len(native_index), bool)
    for a, b in rng:
        fake |= (native_index >= a) & (native_index <= b)
    return float(fake.mean())


def diagnostics(P: dict[str, np.ndarray], idx: np.ndarray, dup_eps: float = 1e-3) -> dict[str, float]:
    pairs = idx[:-1]
    return {"n_frames": int(len(idx)),
            "dup_ratio": float((P["d_thumb"][pairs] < dup_eps).mean()),
            "window_span_s": float(P["t"][idx][-1] - P["t"][idx][0])}


def build_windows(P: dict[str, np.ndarray], length: float, hop: float, min_frames: int,
                  label_clip: str, fake_ranges_json: str | None, so_min_frames: int = 5) -> list[dict]:
    rows = []
    for t0, idx in window_bounds(P["t"], length, hop, min_frames):
        if not np.all(np.diff(idx) == 1):
            raise AssertionError("window frames must be consecutive samples")
        if "frame_fake" in P:                       # splices carry an explicit per-frame label
            phi = float(P["frame_fake"][idx].mean())
        else:
            phi = window_label(P["native_index"][idx], fake_ranges_json, label_clip)
        straddle = bool("segment_id" in P and len(np.unique(P["segment_id"][idx])) > 1)
        row = {"window_start_in_video": t0 - float(P["t"][0]), "phi": phi, "straddles_cut": straddle,
               "label": int(phi >= 0.5), "mixed": bool(0 < phi < 1)}
        row.update(diagnostics(P, idx))
        row.update(window_features(P, idx, so_min_frames))
        row["has_second_order"] = bool(len(idx) >= so_min_frames)
        rows.append(row)
    return rows
