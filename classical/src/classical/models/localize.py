"""Temporal localisation from window scores (CLAUDE.md §8.3) — model-agnostic, reusable by the modern pipeline.

window scores -> per-time score on a fine grid (mean of the windows covering each instant) -> median filter
-> threshold -> intervals (drop < min_len, merge gaps < min_gap).  Alternative: PELT change points on the
window-score sequence (ruptures, l2 cost), a segment is fake when its mean score exceeds the threshold.
Metrics: frame-level F1 on the grid, temporal IoU per clip, segment AP at IoU thresholds, boundary exclusion.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter

GRID = 0.1   # seconds


def timeline(win_starts, win_scores, duration, win_len=2.0, step=GRID):
    t = np.arange(0.0, duration, step) + step / 2
    acc, cnt = np.zeros_like(t), np.zeros_like(t)
    for s0, sc in zip(win_starts, win_scores):
        m = (t >= s0) & (t < min(s0 + win_len, duration))
        acc[m] += sc
        cnt[m] += 1
    if (cnt == 0).any() and (cnt > 0).any():          # instants no window covers: nearest covered value
        idx = np.where(cnt > 0)[0]
        for i in np.where(cnt == 0)[0]:
            j = idx[np.argmin(np.abs(idx - i))]
            acc[i], cnt[i] = acc[j], cnt[j]
    return t, acc / np.maximum(cnt, 1)


def to_intervals(mask, t, step=GRID, min_len=1.0, min_gap=1.0):
    iv, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = t[i] - step / 2
        if (not m or i == len(mask) - 1) and start is not None:
            end = t[i] + step / 2 if m else t[i] - step / 2
            iv.append([start, end])
            start = None
    merged = []
    for a, b in iv:                                   # merge short gaps
        if merged and a - merged[-1][1] < min_gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [[a, b] for a, b in merged if b - a >= min_len]


def mask_from(intervals, t):
    m = np.zeros(len(t), bool)
    for a, b in intervals:
        m |= (t >= a) & (t < b)
    return m


def threshold_localise(t, s, tau, smooth_s=1.0, step=GRID, **kw):
    k = max(1, int(round(smooth_s / step)) | 1)        # odd kernel in samples
    ss = median_filter(s, size=k, mode="nearest") if k > 1 else s
    return to_intervals(ss > tau, t, step, **kw), ss


def pelt_localise(win_starts, win_scores, duration, tau, penalty, win_len=2.0, step=GRID, **kw):
    import ruptures as rpt
    x = np.asarray(win_scores, float).reshape(-1, 1)
    t = np.arange(0.0, duration, step) + step / 2
    if len(x) < 3:
        bkps = [len(x)]
    else:
        bkps = rpt.Pelt(model="l2", min_size=1, jump=1).fit(x).predict(pen=penalty)
    centres = np.asarray(win_starts) + win_len / 2
    s = np.zeros_like(t)
    lo = 0
    for hi in bkps:                                    # segment mean on the window sequence, mapped to time
        seg = slice(lo, hi)
        a = centres[lo] - win_len / 2 if lo > 0 else 0.0
        a = (centres[lo - 1] + centres[lo]) / 2 if lo > 0 else 0.0
        b = (centres[hi - 1] + centres[hi]) / 2 if hi < len(x) else duration
        s[(t >= a) & (t < b)] = x[seg].mean()
        lo = hi
    return to_intervals(s > tau, t, step, **kw), s


def iou(pred, gt, t):
    p, g = mask_from(pred, t), mask_from(gt, t)
    u = (p | g).sum()
    return float((p & g).sum() / u) if u else np.nan


def segment_ap(preds, gts, thr):
    """preds: list over clips of [(a, b, conf)], gts: list over clips of [[a, b]] -> AP at IoU >= thr."""
    flat = sorted([(c, i, a, b) for i, ps in enumerate(preds) for a, b, c in ps], reverse=True)
    n_gt = sum(len(g) for g in gts)
    if n_gt == 0:
        return np.nan
    used = [np.zeros(len(g), bool) for g in gts]
    tp = []
    for c, i, a, b in flat:
        best, bj = 0.0, -1
        for j, (ga, gb) in enumerate(gts[i]):
            inter = max(0.0, min(b, gb) - max(a, ga))
            u = max(b, gb) - min(a, ga)
            o = inter / u if u > 0 else 0
            if o > best and not used[i][j]:
                best, bj = o, j
        if best >= thr:
            used[i][bj] = True
            tp.append(1)
        else:
            tp.append(0)
    if not tp:
        return 0.0
    tp = np.array(tp)
    prec = np.cumsum(tp) / np.arange(1, len(tp) + 1)
    rec = np.cumsum(tp) / n_gt
    # all-point interpolated AP
    mrec = np.r_[0, rec, 1]
    mpre = np.r_[0, prec, 0]
    for k in range(len(mpre) - 2, -1, -1):
        mpre[k] = max(mpre[k], mpre[k + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
