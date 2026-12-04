#!/usr/bin/env python
"""Control 8 — jitter-matched evaluation of the held-out SVM (FakeParts).

Sampling jitter (irregular gaps when the source fps is not a multiple of f*) leaks source fps into the
features (control 7). FakeParts has reals in both regimes: TenK (~30 fps -> regular gaps at 5 fps) and
YouTube-VOS (5-6 fps -> jittery gaps). For each held-out generator we compare its fakes against each real
source separately. If the model leaned on jitter, a generator would score much lower against the reals
that share its regime than against the reals of the other regime.
"""
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

import classical

ROOT = classical.PROJECT_ROOT
OUT = ROOT / "results" / "controls"
jit = pd.read_csv(OUT / "sampling_jitter_by_video.csv").set_index("video_id")
rows = []
for f in sorted((ROOT / "results/models/scores").glob("fakeparts_heldout_svm_*.parquet")):
    s = pd.read_parquet(f).set_index("video_id").join(jit[["dt_cv"]])
    g = s[s.y == 1].gen.iloc[0]
    fake = s[s.y == 1]
    regime = "regular" if fake.dt_cv.median() < 0.2 else "jittery"
    out = {"generator": g, "fake_dt_cv_median": round(float(fake.dt_cv.median()), 3), "regime": regime}
    for name, real in (("vs TenK (regular)", s[(s.y == 0) & (s.gen == "real/tenk_youtube")]),
                       ("vs YouTube-VOS (jittery)", s[(s.y == 0) & (s.gen == "real/youtube_vos_2019")]),
                       ("vs all reals", s[s.y == 0])):
        d = pd.concat([fake, real])
        out[name] = roc_auc_score(d.y, d.score)
    out["same-regime reals"] = out["vs TenK (regular)"] if regime == "regular" else out["vs YouTube-VOS (jittery)"]
    out["other-regime reals"] = out["vs YouTube-VOS (jittery)"] if regime == "regular" else out["vs TenK (regular)"]
    rows.append(out)
t = pd.DataFrame(rows).sort_values(["regime", "generator"])
t["gap (other - same)"] = t["other-regime reals"] - t["same-regime reals"]
t.to_csv(OUT / "jitter_matched_eval.csv", index=False)
pd.set_option("display.width", 220)
print(t.round(3).to_string(index=False))
print("\nmean AUROC by regime:")
print(t.groupby("regime")[["same-regime reals", "other-regime reals", "vs all reals"]].mean().round(3).to_string())
print(f"\noverall mean: same-regime {t['same-regime reals'].mean():.3f} | other-regime {t['other-regime reals'].mean():.3f}"
      f" | all reals {t['vs all reals'].mean():.3f}")
