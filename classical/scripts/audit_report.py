#!/usr/bin/env python
"""T1 audit report from data/audit/audit_manifest.parquet -> results/audit/*.csv + figures.

f* rule (CLAUDE.md §5.2, DECISION 2): the highest rate f such that >= 90% of clips in EVERY class can
provide it without duplicated frames. "Can provide f" := native container frame rate >= f (resampling
below the native rate never repeats a frame).

Note: the content-based `dup_ratio_native` (64x64 gray step < 0.5) turned out to flag NEAR-STATIC clips
(e.g. some CogVideoX / LTX-Video fakes barely move: median full-res step ~0.02-0.1 gray levels), not
repeated source frames, so it is reported only as a diagnostic (`low_motion_frac`), not used for f*.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import classical

ROOT = classical.PROJECT_ROOT
A = ROOT / "data" / "audit"
OUT = ROOT / "results" / "audit"
OUT.mkdir(parents=True, exist_ok=True)
CANDIDATES = [2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 24]

m = pd.read_parquet(A / "audit_manifest.parquet")
ok = m[m.probe_ok == True].copy()  # noqa: E712
ok["class"] = ok.dataset + ":" + ok.label_clip
ok["fps"] = ok.avg_frame_rate.fillna(ok.r_frame_rate)
ok["short_side"] = ok[["width", "height"]].min(axis=1)
ok["pixels"] = ok.width * ok.height

# ---------------------------------------------------------------- per group table
q = lambda p: (lambda s: s.quantile(p))  # noqa: E731
grp = ok.groupby(["dataset", "label_clip", "generator_or_method"]).agg(
    n=("video_id", "size"),
    fps_med=("fps", "median"), fps_min=("fps", "min"), fps_max=("fps", "max"),
    unique_fps_med=("unique_fps", "median"), unique_fps_p10=("unique_fps", q(0.10)),
    low_motion_frac=("dup_ratio_native", lambda s: float((s > 0.5).mean())),
    dur_med=("duration_s", "median"), dur_min=("duration_s", "min"), dur_max=("duration_s", "max"),
    short_side_med=("short_side", "median"), short_side_min=("short_side", "min"),
    res_mode=("width", lambda s: f"{int(s.mode().iloc[0])}x"
              f"{int(ok.loc[s.index, 'height'][s == s.mode().iloc[0]].mode().iloc[0])}"),
    bitrate_kbps_med=("bitrate", lambda s: s.median() / 1e3),
    codecs=("codec", lambda s: ",".join(sorted(s.dropna().unique()))),
    vfr_frac=("dt_cv", lambda s: float((s > 0.05).mean())),
)
grp.round(2).to_csv(OUT / "by_group.csv")

cls = ok.groupby("class").agg(
    n=("video_id", "size"), fps_med=("fps", "median"), unique_fps_p10=("unique_fps", q(0.10)),
    dur_med=("duration_s", "median"), short_side_med=("short_side", "median"),
    bitrate_kbps_med=("bitrate", lambda s: s.median() / 1e3), dup_ratio_med=("dup_ratio_native", "median"))
cls.round(2).to_csv(OUT / "by_class.csv")

# ---------------------------------------------------------------- f* coverage
cov_rows = []
for key, g in list(ok.groupby("class")) + list(ok.groupby("generator_or_method")):
    row = {"group": key, "n": len(g)}
    for f in CANDIDATES:
        row[f"f{f}"] = round(float((g.fps >= f * 0.98).mean()), 3)  # 2% slack (29.97 vs 30 etc.)
    cov_rows.append(row)
cov = pd.DataFrame(cov_rows)
cov.to_csv(OUT / "fstar_coverage.csv", index=False)


def fstar(groups: pd.DataFrame) -> int | None:
    good = [f for f in CANDIDATES if (groups[f"f{f}"] >= 0.9).all()]
    return max(good) if good else None


cls_cov = cov[cov.group.str.contains(":")]
fs = {
    "global (all 4 classes)": fstar(cls_cov),
    "genvideo only": fstar(cls_cov[cls_cov.group.str.startswith("genvideo")]),
    "fakeparts only": fstar(cls_cov[cls_cov.group.str.startswith("fakeparts")]),
}
pd.Series(fs, name="f_star").to_csv(OUT / "fstar.csv")

# ---------------------------------------------------------------- FakeParts metadata vs probe
fp = ok[ok.dataset == "fakeparts"].copy()
fp["fps_abs_err"] = (fp.fps - fp.meta_fps).abs()
fp["dur_abs_err"] = (fp.duration_s - fp.meta_duration_s).abs()
fp.groupby("generator_or_method")[["fps_abs_err", "dur_abs_err"]].max().round(3) \
    .to_csv(OUT / "fakeparts_meta_vs_probe.csv")

# ---------------------------------------------------------------- GenVideo prompt-id check
import cv2  # noqa: E402

gv = ok[(ok.dataset == "genvideo") & (ok.sample_reason == "shared_idx")].copy()
gens = ["MSRVTT", "Crafter", "Gen2", "HotShot", "Lavie", "ModelScope", "MoonValley", "MorphStudio", "Show_1"]


def thumb(vid):
    p = A / "thumbs" / (vid.replace("/", "__").replace(":", "__") + ".jpg")
    return cv2.imread(str(p)) if p.exists() else None


def hsv_hist(img):
    h = cv2.calcHist([cv2.cvtColor(img, cv2.COLOR_BGR2HSV)], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256])
    return (h / h.sum()).ravel()


idxs = sorted(gv.prompt_idx.dropna().astype(int).unique())
H = {}
for _, r in gv.iterrows():
    t = thumb(r.video_id)
    if t is not None:
        H[(r.generator_or_method, int(r.prompt_idx))] = hsv_hist(t)
same, diff = [], []
fake_gens = gens[1:]
for i, ga in enumerate(fake_gens):
    for gb in fake_gens[i + 1:]:
        for k in idxs:
            if (ga, k) in H and (gb, k) in H:
                same.append(np.sqrt(np.sum((np.sqrt(H[(ga, k)]) - np.sqrt(H[(gb, k)])) ** 2)) / np.sqrt(2))
            k2 = idxs[(idxs.index(k) + 1) % len(idxs)]
            if (ga, k) in H and (gb, k2) in H:
                diff.append(np.sqrt(np.sum((np.sqrt(H[(ga, k)]) - np.sqrt(H[(gb, k2)])) ** 2)) / np.sqrt(2))
pid = pd.DataFrame({"pair": ["same prompt idx", "different idx"],
                    "n_pairs": [len(same), len(diff)],
                    "hellinger_median": [np.median(same), np.median(diff)]})
pid.round(3).to_csv(OUT / "prompt_id_check.csv", index=False)

# grid: rows = shared idx, cols = MSRVTT + 8 generators
tile = 96
grid = np.full((len(idxs) * tile, len(gens) * tile, 3), 255, np.uint8)
for i, k in enumerate(idxs):
    for j, g in enumerate(gens):
        row = gv[(gv.generator_or_method == g) & (gv.prompt_idx == k)]
        if len(row):
            t = thumb(row.iloc[0].video_id)
            if t is not None:
                grid[i * tile:(i + 1) * tile, j * tile:(j + 1) * tile] = t
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, ax = plt.subplots(figsize=(len(gens) * 1.15, len(idxs) * 1.15 + 0.6))
ax.imshow(grid[..., ::-1])
ax.set_xticks([j * tile + tile / 2 for j in range(len(gens))], gens, rotation=30, fontsize=8)
ax.set_yticks([i * tile + tile / 2 for i in range(len(idxs))], [f"#{k}" for k in idxs], fontsize=8)
ax.set_title("GenVideo: same file number across generators (middle frames)", fontsize=10)
for s in ax.spines.values():
    s.set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "prompt_id_grid.png", dpi=120)

# ---------------------------------------------------------------- print summary
pd.set_option("display.width", 250)
print("== Failures ==")
print(m[m.probe_ok != True].groupby(["dataset", "generator_or_method"]).size().to_string() or "none")  # noqa: E712
print("\n== By class ==\n", cls.round(2).to_string())
print("\n== By group ==\n", grp[["n", "fps_med", "fps_min", "low_motion_frac", "dur_med",
                                 "res_mode", "short_side_min", "bitrate_kbps_med", "codecs", "vfr_frac"]]
      .round(2).to_string())
print("\n== f* coverage (fraction of clips with native fps >= f) — classes ==\n",
      cls_cov.set_index("group").to_string())
print("\n== f* ==\n", pd.Series(fs).to_string())
print("\n== FakeParts metadata vs probe (max abs error) ==\n",
      pd.read_csv(OUT / "fakeparts_meta_vs_probe.csv").to_string(index=False))
print("\n== Prompt-id check ==\n", pid.round(3).to_string(index=False))
