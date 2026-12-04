#!/usr/bin/env python
"""T11 — localisation on FakeParts splices (S1-S4) and Cosmos clips with the saved 55-feature SVM (T10).

Methods: (1) median-filter threshold, (2) PELT on the window-score sequence. Thresholds:
  * fixed  : tau = T10 window threshold (1% false alarms on validation real windows)  — the spec's rule
  * tuned  : tau chosen on VALIDATION clips for best frame F1                         — sensitivity variant
Filter width (threshold method) and penalty (PELT) are chosen on validation. Test results per clip type:
frame F1 (with / without +-1 s around every boundary), temporal IoU, segment AP@0.3/0.5/0.7, and the share
of time flagged (false-alarm time on S3). Example timelines -> results/t11/timelines.png
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import classical
from classical.models.localize import (GRID, iou, mask_from, pelt_localise, segment_ap, threshold_localise,
                                       timeline)
from classical.models.pipelines import score

ROOT = classical.PROJECT_ROOT
OUT = ROOT / "results" / "t11"
OUT.mkdir(parents=True, exist_ok=True)
bundle = joblib.load(ROOT / "data/models/svm55_fakeparts.joblib")
M, FS, TAU_FIXED = bundle["models"], bundle["features"], bundle["thr_win"]


def wscore(df):
    s = pd.Series(np.nan, index=df.index)
    full = df.has_second_order.values
    if full.any():
        s[full] = score(M["full"], df.loc[full, FS["full"]].values.astype(float))
    if (~full).any():
        s[~full] = score(M["reduced"], df.loc[~full, FS["reduced"]].values.astype(float))
    return s


# ---- clips: windows + ground truth (fake intervals and all boundaries on the clip's own timeline)
clips = []
spl = pd.read_parquet(ROOT / "data/features/windows_splices.parquet")
spl = spl.assign(s=wscore(spl))
for vid, d in spl.groupby("video_id"):
    rec = json.loads((ROOT / "data/splices" / f"{vid}.json").read_text())
    bounds = sorted({round(s["out_start_s"], 4) for s in rec["segments"]} - {0.0})
    clips.append({"id": vid, "type": rec["type"], "partition": rec["partition"], "duration": rec["duration_s"],
                  "starts": d.sort_values("window_idx").window_start_in_video.values,
                  "scores": d.sort_values("window_idx").s.values,
                  "gt": [list(x) for x in rec["fake_intervals_s"]], "bounds": bounds})
cos = pd.read_parquet(ROOT / "data/features/windows_main.parquet")
cos = cos[cos.role.isin(["cosmos_val", "cosmos_test"])]
cos = cos.assign(s=wscore(cos))
for vid, d in cos.groupby("video_id"):
    d = d.sort_values("window_idx")
    fps = float(d.native_fps.iloc[0])
    b = 40 / fps                                       # real frames 0..39, generated from frame 40
    dur = float(d.duration_s.iloc[0])
    clips.append({"id": vid, "type": "Cosmos", "partition": d.partition.iloc[0], "duration": dur,
                  "starts": d.window_start_in_video.values, "scores": d.s.values,
                  "gt": [[b, dur]], "bounds": [b]})
C = pd.DataFrame(clips)


def run(clip, method, tau, knob):
    if method == "threshold":
        t, _ = timeline(clip["starts"], clip["scores"], clip["duration"])
        pred, sm = threshold_localise(t, timeline(clip["starts"], clip["scores"], clip["duration"])[1], tau, smooth_s=knob)
        conf_src = sm
    else:
        pred, sm = pelt_localise(clip["starts"], clip["scores"], clip["duration"], tau, penalty=knob)
        t = np.arange(0.0, clip["duration"], GRID) + GRID / 2
        conf_src = sm
    conf = [(a, b, float(conf_src[(t >= a) & (t < b)].mean())) for a, b in pred]
    return t, pred, conf


def evaluate(sub, method, tau, knob):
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
    f1 = lambda a, b, c_: 2 * a / (2 * a + b + c_) if (2 * a + b + c_) else np.nan  # noqa: E731
    return {"frame_f1": f1(tp, fp, fn), "frame_f1_no_boundary": f1(tpx, fpx, fnx),
            "mean_iou": float(np.nanmean(ious)) if ious else np.nan, "time_flagged": float(np.mean(flagged)),
            "seg_ap@0.3": segment_ap(preds, gts, 0.3), "seg_ap@0.5": segment_ap(preds, gts, 0.5),
            "seg_ap@0.7": segment_ap(preds, gts, 0.7), "n_clips": len(sub)}


val, test = C[C.partition == "val"], C[C.partition == "test"]
tune_set = val[val.type.isin(["S1", "S2", "Cosmos"])]          # clips with real AND fake parts
all_val_scores = np.concatenate(val.scores.values)
taus = np.quantile(all_val_scores, np.linspace(0.3, 0.99, 24))
knobs = {"threshold": [0.1, 1.0, 2.0], "pelt": [0.5, 1, 2, 5, 10, 20]}
rows, choice = [], {}
for method in ("threshold", "pelt"):
    best_fixed = max(knobs[method], key=lambda k: np.nan_to_num(evaluate(tune_set, method, TAU_FIXED, k)["frame_f1"]))
    grid = [(tau, k) for tau in taus for k in knobs[method]]
    best_tuned = max(grid, key=lambda p: np.nan_to_num(evaluate(tune_set, method, p[0], p[1])["frame_f1"]))
    choice[method] = {"fixed": (TAU_FIXED, best_fixed), "tuned": best_tuned}
    for variant, (tau, k) in choice[method].items():
        for typ, sub in test.groupby("type"):
            rows.append({"method": method, "tau": variant, "tau_value": tau, "knob": k, "type": typ,
                         **evaluate(sub, method, tau, k)})
R = pd.DataFrame(rows)
R.to_csv(OUT / "localisation_metrics.csv", index=False)
(OUT / "choices.json").write_text(json.dumps({m: {v: [float(x) for x in c] for v, c in d.items()}
                                              for m, d in choice.items()}, indent=1))
pd.set_option("display.width", 230)
cols = ["frame_f1", "frame_f1_no_boundary", "mean_iou", "seg_ap@0.3", "seg_ap@0.5", "seg_ap@0.7", "time_flagged", "n_clips"]
for (m, v), d in R.groupby(["method", "tau"], sort=False):
    print(f"\n== {m}, tau {v} = {d.tau_value.iloc[0]:.3f}, knob {d.knob.iloc[0]} ==")
    print(d.set_index("type")[cols].round(3).to_string())

# ---- example timelines (test): one per type, tuned threshold method
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

tau_t, k_t = choice["threshold"]["tuned"]
types = ["S1", "S2", "S3", "Cosmos"]
fig, axes = plt.subplots(len(types), 1, figsize=(9, 2.1 * len(types)), constrained_layout=True)
for ax, typ in zip(axes, types):
    c = test[test.type == typ].sort_values("id").iloc[0]
    t, s = timeline(c["starts"], c["scores"], c["duration"])
    pred, sm = threshold_localise(t, s, tau_t, smooth_s=k_t)
    for a, b in c["gt"]:
        ax.axvspan(a, b, color="#eb6834", alpha=0.18, lw=0, label="true fake")
    for a, b in pred:
        ax.axvspan(a, b, ymin=0, ymax=0.08, color="#2a78d6", alpha=0.9, lw=0, label="predicted fake")
    for b in c["bounds"]:
        ax.axvline(b, color="#52514e", lw=0.8, ls=":", label="cut / boundary")
    ax.plot(t, sm, color="#2a78d6", lw=1.6, label="window score (smoothed)")
    ax.axhline(tau_t, color="#52514e", lw=1, ls="--", label="threshold (tuned)")
    ax.axhline(TAU_FIXED, color="#c3c2b7", lw=1, ls="--", label="threshold (1% FPR)")
    ax.set_title(f"{typ}: {c['id']}", fontsize=9, loc="left")
    ax.set_xlim(0, c["duration"]); ax.tick_params(labelsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
h, l = axes[0].get_legend_handles_labels()
u = dict(zip(l, h))
axes[0].legend(u.values(), u.keys(), fontsize=7, ncol=3, frameon=False, loc="upper left")
axes[-1].set_xlabel("time in clip (s)", fontsize=8)
fig.savefig(OUT / "timelines.png", dpi=130)
print("\nchoices:", json.dumps(choice))

# ---- honesty checks: trivial "flag everything" baseline + threshold sweep (test, threshold method, 1 s filter)
base = []
for typ, sub in test.groupby("type"):
    tp = fp = fn = 0
    ious = []
    for _, c in sub.iterrows():
        t = np.arange(0.0, c["duration"], GRID) + GRID / 2
        g = mask_from(c["gt"], t)
        tp += g.sum(); fp += (~g).sum()
        if c["gt"]:
            ious.append(iou([[0, c["duration"]]], c["gt"], t))
    base.append({"type": typ, "flag_all_frame_f1": 2 * tp / (2 * tp + fp) if tp else 0.0,
                 "flag_all_iou": float(np.mean(ious)) if ious else np.nan})
B = pd.DataFrame(base)
B.to_csv(OUT / "trivial_baseline.csv", index=False)
print("\n== trivial baseline: flag the whole clip as fake ==\n", B.round(3).to_string(index=False))
sweep = []
for q in np.linspace(0.5, 0.995, 12):
    tau = float(np.quantile(np.concatenate(val[val.type == "S3"].scores.values), q))
    r = {"tau_quantile_of_val_S3_windows": round(q, 3), "tau": tau}
    for typ in ("S1", "S2", "Cosmos", "S3"):
        e = evaluate(test[test.type == typ], "threshold", tau, 1.0)
        r[f"{typ}_f1" if typ != "S3" else "S3_time_flagged"] = e["frame_f1"] if typ != "S3" else e["time_flagged"]
    sweep.append(r)
SW = pd.DataFrame(sweep)
SW.to_csv(OUT / "threshold_sweep.csv", index=False)
print("\n== threshold sweep (test): localisation F1 vs false-alarm time on real+real splices ==\n", SW.round(3).to_string(index=False))
