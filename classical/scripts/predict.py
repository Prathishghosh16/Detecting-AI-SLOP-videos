#!/usr/bin/env python
"""Run the classical detector on one video.

    python scripts/predict.py path/to/video.mp4 [--model fakeparts|genvideo] [--max-seconds 30] [--json out.json]

Pipeline: timestamp sampling at the model's f* (FakeParts model: 5 fps) over the first --max-seconds ->
primitives -> 2-s windows (1-s hop) -> 55 features -> saved SVM (full model for windows with >= 5 frames,
reduced 45-feature model otherwise) -> clip score (aggregation chosen on validation) -> label at the threshold
giving 1% false alarms on validation reals. Window-level intervals are reported too, but T11 showed they do
not localise reliably.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import classical
from classical.config import load_config
from classical.features.decode import sample_clip
from classical.features.families import build_windows
from classical.features.primitives import extract_primitives
from classical.models.localize import threshold_localise, timeline
from classical.models.pipelines import score

ROOT = classical.PROJECT_ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--model", default="fakeparts", choices=["fakeparts", "genvideo"])
    ap.add_argument("--max-seconds", type=float, default=30.0)
    ap.add_argument("--json")
    a = ap.parse_args()
    cfg = load_config()
    b = joblib.load(ROOT / "data/models" / f"svm55_{a.model}.joblib")
    f_star = cfg["sampling"]["f_star"][a.model]
    clip = sample_clip(a.video, Path(a.video).name, f_star=f_star, segment=(0.0, a.max_seconds),
                       crop_align=cfg["sampling"]["crop_align"])
    if len(clip.t) < cfg["sampling"]["min_frames"]:
        raise SystemExit(f"too short: {len(clip.t)} frames at {f_star} fps (need {cfg['sampling']['min_frames']})")
    if min(clip.width, clip.height) < cfg["sampling"]["min_short_side"]:
        raise SystemExit(f"too small: {clip.width}x{clip.height}")
    P = extract_primitives(clip)
    win = pd.DataFrame(build_windows(P, cfg["windows"]["length_s"], cfg["windows"]["hop_s"],
                                     cfg["sampling"]["min_frames"], "real", None,
                                     cfg["sampling"]["second_order_min_frames"]))
    fs, M = b["features"], b["models"]
    s = np.empty(len(win))
    full = win.has_second_order.values
    if full.any():
        s[full] = score(M["full"], win.loc[full, fs["full"]].values.astype(float))
    if (~full).any():
        s[~full] = score(M["reduced"], win.loc[~full, fs["reduced"]].values.astype(float))
    agg = {"mean": s.mean(), "max": s.max(), "top2": np.sort(s)[-2:].mean()}[b["agg"]]
    dur = float(clip.t[-1] - clip.t[0]) + 1.0 / f_star
    t, ts = timeline(win.window_start_in_video.values, s, dur)
    intervals, _ = threshold_localise(t, ts, b["thr_win"], smooth_s=1.0)
    out = {"video": a.video, "model": f"SVM, 55 features, trained on {a.model}",
           "analysed_seconds": round(dur, 2), "frames": int(len(clip.t)), "windows": int(len(win)),
           "score": round(float(agg), 4), "threshold": round(b["thr_clip"], 4),
           "label": "AI-generated" if agg > b["thr_clip"] else "real",
           "operating_point": "1% false alarms on validation real videos",
           "window_scores": [{"start_s": round(float(w0), 2), "score": round(float(v), 4)}
                             for w0, v in zip(win.window_start_in_video, s)],
           "suspicious_intervals_s": [[round(x, 2), round(y, 2)] for x, y in intervals],
           "note": "interval localisation is unreliable for this classical model (see results/t11/t11_report.md)"}
    print(f"{Path(a.video).name}: {out['label']}  (score {out['score']} vs threshold {out['threshold']}, "
          f"{out['windows']} windows over {out['analysed_seconds']} s)")
    if out["suspicious_intervals_s"]:
        print("  suspicious intervals (unreliable):", out["suspicious_intervals_s"])
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
