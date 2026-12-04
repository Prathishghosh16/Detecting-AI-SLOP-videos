"""Stages 2–3 — per-frame and per-pair primitives (CLAUDE.md §5.2). numpy / scipy / OpenCV / skimage only.

Per frame, for each spatial input v in {native: crop128, resized: g128} (D-G):
  spec_<v>      [64]  radially averaged power spectrum p(r), r = 1..64 (Hann window, mean removed)
  axdiag_<v>    []    energy within ±10° of the axes / within ±10° of the diagonals (r in [4, 64), DC excluded)
  res_<v>       [6]   (std, excess kurtosis, lag-1 horizontal autocorr) of R_dn then of R_npr
Descriptors: thumb [256] (16x16 gray), hsv [128] (H8·S4·V4, L1), lbp [10] (uniform P=8 R=1, L1).

Per consecutive pair (k, k+1):
  d_thumb (L2), d_hsv, d_lbp (Hellinger)  — raw distances; divide by Δt at window time
  Farneback flow on g128, in px/s: mag_mean, mag_std, gmot (|median flow|), local_energy (mean |f − g|),
  div_abs, curl_abs, flow_edge_corr
  rescorr_<v>   Pearson correlation of R_dn between the two frames
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import local_binary_pattern

N = 128
_hann = np.outer(np.hanning(N), np.hanning(N)).astype(np.float32)
_yy, _xx = np.mgrid[-N // 2:N // 2, -N // 2:N // 2]
_r = np.hypot(_yy, _xx)
_rbin = np.floor(_r).astype(int)
_ang = np.degrees(np.arctan2(_yy, _xx)) % 180.0
_ring = (_r >= 4) & (_r < N // 2)
_axis = _ring & ((np.minimum(_ang, 180 - _ang) <= 10) | (np.abs(_ang - 90) <= 10))
_diag = _ring & ((np.abs(_ang - 45) <= 10) | (np.abs(_ang - 135) <= 10))
FARNEBACK = dict(pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
EPS = 1e-12


# ----------------------------------------------------------------------------- per frame
def power_spectrum(img: np.ndarray) -> tuple[np.ndarray, float]:
    x = img.astype(np.float32)
    P = np.abs(np.fft.fftshift(np.fft.fft2((x - x.mean()) * _hann))) ** 2
    s = np.bincount(_rbin.ravel(), P.ravel(), minlength=N)
    c = np.bincount(_rbin.ravel(), minlength=N)
    prof = (s / np.maximum(c, 1))[1:N // 2 + 1]                 # r = 1..64
    axdiag = float(P[_axis].sum() / (P[_diag].sum() + EPS))
    return prof.astype(np.float32), axdiag


def residual_dn(img: np.ndarray) -> np.ndarray:
    x = img.astype(np.float32)
    return x - cv2.medianBlur(img, 3).astype(np.float32)


def residual_npr(img: np.ndarray) -> np.ndarray:
    """NPR (Tan et al., CVPR 2024; official code networks/resnet.py:153-166 @ 781ced3):
    x − up_nearest(down_nearest(x, ½), 2) = x − repeat2x2(x[::2, ::2]). Luma only (D-F)."""
    x = img.astype(np.float32)
    return x - np.repeat(np.repeat(x[::2, ::2], 2, axis=0), 2, axis=1)[: x.shape[0], : x.shape[1]]


def residual_stats(R: np.ndarray) -> tuple[float, float, float]:
    r = R - R.mean()
    sd = float(r.std())
    if sd < 1e-9:
        return 0.0, 0.0, 0.0
    kurt = float((r ** 4).mean() / sd ** 4 - 3.0)
    a, b = r[:, 1:].ravel(), r[:, :-1].ravel()
    ac = float((a * b).mean() / (a.std() * b.std() + EPS))
    return sd, kurt, ac


def hsv_hist(bgr: np.ndarray) -> np.ndarray:
    h = cv2.calcHist([cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)], [0, 1, 2], None, [8, 4, 4],
                     [0, 180, 0, 256, 0, 256]).ravel()
    return (h / (h.sum() + EPS)).astype(np.float32)


def lbp_hist(gray: np.ndarray) -> np.ndarray:
    codes = local_binary_pattern(gray, P=8, R=1, method="uniform")      # values 0..9
    h = np.bincount(codes.astype(int).ravel(), minlength=10)[:10].astype(np.float32)
    return h / (h.sum() + EPS)


def thumb(gray: np.ndarray) -> np.ndarray:
    return cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() / 255.0


# ----------------------------------------------------------------------------- per pair
def hellinger(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.sqrt(max(0.0, 1.0 - np.sum(np.sqrt(p * q)))))


def flow_stats(g0: np.ndarray, g1: np.ndarray, dt: float) -> dict:
    f = cv2.calcOpticalFlowFarneback(g0, g1, None, **FARNEBACK) / max(dt, 1e-6)   # px / s
    u, v = f[..., 0], f[..., 1]
    mag = np.hypot(u, v)
    gm = np.array([np.median(u), np.median(v)])
    local = np.hypot(u - gm[0], v - gm[1])
    du_dy, du_dx = np.gradient(u)
    dv_dy, dv_dx = np.gradient(v)
    fgrad = np.hypot(np.hypot(du_dx, du_dy), np.hypot(dv_dx, dv_dy))
    sob = np.hypot(cv2.Sobel(g0, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g0, cv2.CV_32F, 0, 1, ksize=3))
    a, b = fgrad.ravel(), sob.ravel()
    corr = float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-9 and b.std() > 1e-9 else 0.0
    return {"mag_mean": float(mag.mean()), "mag_std": float(mag.std()), "gmot": float(np.hypot(*gm)),
            "local_energy": float(local.mean()), "div_abs": float(np.abs(du_dx + dv_dy).mean()),
            "curl_abs": float(np.abs(dv_dx - du_dy).mean()), "flow_edge_corr": corr}


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 1e-9 else 0.0


FLOW_KEYS = ["mag_mean", "mag_std", "gmot", "local_energy", "div_abs", "curl_abs", "flow_edge_corr"]
VARIANTS = {"native": "crop128", "resized": "g128"}


def extract_primitives(clip) -> dict[str, np.ndarray]:
    """SampledClip -> dict of arrays (per-frame [T, ...] and per-pair [T-1, ...])."""
    T = len(clip.t)
    out: dict[str, np.ndarray] = {"t": clip.t.astype(np.float64), "native_index": clip.native_index}
    for vname, attr in VARIANTS.items():
        imgs = getattr(clip, attr)
        specs, axd, res, rdn = [], [], [], []
        for im in imgs:
            p, a = power_spectrum(im)
            R1, R2 = residual_dn(im), residual_npr(im)
            specs.append(p); axd.append(a); res.append(residual_stats(R1) + residual_stats(R2)); rdn.append(R1)
        out[f"spec_{vname}"] = np.array(specs, np.float32).reshape(T, 64)
        out[f"axdiag_{vname}"] = np.array(axd, np.float32)
        out[f"res_{vname}"] = np.array(res, np.float32).reshape(T, 6)
        out[f"rescorr_{vname}"] = np.array([pearson(rdn[k], rdn[k + 1]) for k in range(T - 1)], np.float32)
    out["thumb"] = np.array([thumb(g) for g in clip.g128], np.float32).reshape(T, 256)
    out["hsv"] = np.array([hsv_hist(c) for c in clip.rgb128], np.float32).reshape(T, 128)
    out["lbp"] = np.array([lbp_hist(g) for g in clip.g128], np.float32).reshape(T, 10)
    dts = np.diff(clip.t)
    out["d_thumb"] = np.array([np.linalg.norm(out["thumb"][k + 1] - out["thumb"][k]) for k in range(T - 1)],
                              np.float32)
    out["d_hsv"] = np.array([hellinger(out["hsv"][k], out["hsv"][k + 1]) for k in range(T - 1)], np.float32)
    out["d_lbp"] = np.array([hellinger(out["lbp"][k], out["lbp"][k + 1]) for k in range(T - 1)], np.float32)
    fl = [flow_stats(clip.g128[k], clip.g128[k + 1], dts[k]) for k in range(T - 1)]
    out["flow"] = np.array([[d[key] for key in FLOW_KEYS] for d in fl], np.float32).reshape(T - 1, len(FLOW_KEYS))
    return out
