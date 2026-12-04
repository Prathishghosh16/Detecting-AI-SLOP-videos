"""Localisation evaluation for both pipelines — the classical T11 procedure (classical/scripts/run_t11.py) factored
out, with frame PRECISION and RECALL added next to frame F1 (user request: report P/R/F1 everywhere).

A clip = {"id", "type" (S1-S4 / Cosmos), "partition", "duration", "starts" (window starts on the clip timeline),
"scores" (window scores), "gt" (fake intervals), "bounds" (cut / boundary times)}.
Methods: median-filter threshold, PELT. tau "fixed" = 1 % FPR on validation real windows; "tuned" = best frame F1 on
validation clips with real and fake parts (S1, S2, Cosmos). Filter width / penalty chosen on validation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from classical.models.localize import GRID, iou, mask_from, pelt_localise, segment_ap, threshold_localise, timeline

KNOBS = {"threshold": [0.1, 1.0, 2.0], "pelt": [0.5, 1, 2, 5, 10, 20]}


def run(clip, method, tau, knob):
    if method == "threshold":
        t, s = timeline(clip["starts"], clip["scores"], clip["duration"])
        pred, sm = threshold_localise(t, s, tau, smooth_s=knob)
    else:
        pred, sm = pelt_localise(clip["starts"], clip["scores"], clip["duration"], tau, penalty=knob)
        t = np.arange(0.0, clip["duration"], GRID) + GRID / 2
    conf = [(a, b, float(sm[(t >= a) & (t < b)].mean())) for a, b in pred]
    return t, pred, conf


def evaluate(sub: pd.DataFrame, method: str, tau: float, knob) -> dict:
    tp = fp = fn = tpx = fpx = fnx = 0
    ious, flagged, preds, gts = [], [], [], []
    for _, c in sub.iterrows():
        t, pred, conf = run(c, method, tau, knob)
        p, g = mask_from(pred, t), mask_from(c["gt"], t)
        near = np.zeros(len(t), bool)
        for b in c["bounds"]:
            near |= np.abs(t - b) < 1.0
        tp += (p & g).sum(); fp += (p & ~g).sum(); fn += (~p & g).sum()
        tpx += (p & g & ~near).sum(); fpx += (p & ~g & ~near).sum(); fnx += (~p & g & ~near).sum()
        if c["gt"]:
            ious.append(iou(pred, c["gt"], t))
        flagged.append(p.mean())
        preds.append(conf); gts.append(c["gt"])
    div = lambda a, b: a / b if b else np.nan                                      # noqa: E731
    return {"frame_precision": div(tp, tp + fp), "frame_recall": div(tp, tp + fn), "frame_f1": div(2 * tp, 2 * tp + fp + fn),
            "frame_f1_no_boundary": div(2 * tpx, 2 * tpx + fpx + fnx),
            "mean_iou": float(np.nanmean(ious)) if ious else np.nan, "time_flagged": float(np.mean(flagged)),
            "seg_ap@0.3": segment_ap(preds, gts, 0.3), "seg_ap@0.5": segment_ap(preds, gts, 0.5),
            "seg_ap@0.7": segment_ap(preds, gts, 0.7), "n_clips": len(sub)}


def localisation_table(C: pd.DataFrame, tau_fixed: float, methods=("threshold", "pelt")) -> tuple[pd.DataFrame, dict]:
    """Choices on validation, metrics on test per clip type (exactly the T11 protocol)."""
    val, test = C[C.partition == "val"], C[C.partition == "test"]
    tune = val[val.type.isin(["S1", "S2", "Cosmos"])]
    taus = np.quantile(np.concatenate(val.scores.values), np.linspace(0.3, 0.99, 24))
    rows, choice = [], {}
    for m in methods:
        kf = max(KNOBS[m], key=lambda k: np.nan_to_num(evaluate(tune, m, tau_fixed, k)["frame_f1"]))
        tt = max([(t, k) for t in taus for k in KNOBS[m]],
                 key=lambda p: np.nan_to_num(evaluate(tune, m, p[0], p[1])["frame_f1"]))
        choice[m] = {"fixed": (float(tau_fixed), kf), "tuned": (float(tt[0]), tt[1])}
        for variant, (tau, k) in choice[m].items():
            for typ, sub in test.groupby("type"):
                rows.append({"method": m, "tau": variant, "tau_value": tau, "knob": k, "type": typ, **evaluate(sub, m, tau, k)})
    return pd.DataFrame(rows), choice
