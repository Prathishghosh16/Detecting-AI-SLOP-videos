#!/usr/bin/env python
"""Control 7 — paired frame-drop test: does the source frame rate itself leak into the features?

Same TenK real videos, extracted twice with the main pipeline (5 fps sampling):
  A = original (~30 fps source)      B = every 5th decoded frame kept (simulated ~6 fps source)
Same video, segment, resolution and codec; only the source frame rate differs (no re-encoding).
Probe: RF, 5-fold group CV (both versions of a video in the same fold) predicting A vs B.
"""
import json
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import classical
from classical.config import load_config
from classical.data.download import FakePartsHub
from classical.features.decode import sample_clip
from classical.features.families import SECOND_ORDER_COLS, build_windows
from classical.features.primitives import extract_primitives

ROOT = classical.PROJECT_ROOT
OUT = ROOT / "results" / "controls"
cfg = load_config()
man = pd.read_csv(ROOT / "data/manifest.csv", low_memory=False)
tenk = man[man.selected & (man.generator_or_method == "real/tenk_youtube") & (man.native_fps >= 29)]
pick = tenk.sort_values("video_id").sample(200, random_state=cfg["seed"])
fph = FakePartsHub(cfg["datasets"]["fakeparts"]["repo_id"], cfg["datasets"]["fakeparts"]["revision"])
scratch = ROOT / "data" / "_framedrop_scratch"
shutil.rmtree(scratch, ignore_errors=True)
scratch.mkdir(parents=True)
S, W = cfg["sampling"], cfg["windows"]


def work(r):
    d = Path(tempfile.mkdtemp(dir=scratch))
    try:
        path = fph.fetch(r.source_file, d)
        rows = []
        for version, k in (("A_30fps", 1), ("B_6fps", 5)):
            clip = sample_clip(str(path), r.video_id, f_star=S["f_star"]["fakeparts"], max_seconds=S["max_seconds"],
                               seed=cfg["seed"], crop_align=S["crop_align"], decimate=k)
            P = extract_primitives(clip)
            for wi, w in enumerate(build_windows(P, W["length_s"], W["hop_s"], S["min_frames"], "real", None,
                                                 S["second_order_min_frames"])):
                w.update(video_id=r.video_id, version=version, window_idx=wi, n_src_frames=len(clip.t))
                rows.append(w)
        return rows
    except Exception as e:
        print("fail", r.video_id, e)
        return []
    finally:
        shutil.rmtree(d, ignore_errors=True)


with ThreadPoolExecutor(8) as pool:
    rows = [w for res in pool.map(work, pick.itertuples()) for w in res]
shutil.rmtree(scratch, ignore_errors=True)
df = pd.DataFrame(rows)
df.to_parquet(ROOT / "data/features/framedrop_windows.parquet", index=False)

feat = [c for c in df.columns if c.split("_")[0] in ("A", "B", "C", "D")]
fam = {"all 55": feat, **{f: [c for c in feat if c.split("_")[0] == f] for f in "ABCD"}}
y = (df.version == "B_6fps").astype(int).values
res = []
for name, cols in fam.items():
    X = df[cols].astype(float)
    X = X.fillna(X.median()).values
    s = np.zeros(len(df))
    for tr, te in GroupKFold(5).split(X, y, df.video_id):
        s[te] = RandomForestClassifier(300, min_samples_leaf=5, n_jobs=-1, random_state=0).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    res.append({"features": name, "auroc_A_vs_B": roc_auc_score(y, s)})
res = pd.DataFrame(res)
# paired per-feature shift (window-matched by video + window index)
pv = df.pivot_table(index=["video_id", "window_idx"], columns="version", values=feat)
shift = []
for c in feat:
    a, b = pv[(c, "A_30fps")], pv[(c, "B_6fps")]
    ok = a.notna() & b.notna()
    if ok.sum() > 20:
        st = wilcoxon(a[ok], b[ok])
        d = (b[ok] - a[ok])
        shift.append({"feature": c, "median_rel_change": float((d / (a[ok].abs() + 1e-9)).median()),
                      "effect_size": float(d.mean() / (d.std() + 1e-12)), "p": st.pvalue})
shift = pd.DataFrame(shift).sort_values("effect_size", key=abs, ascending=False)
res.to_csv(OUT / "framedrop_probe.csv", index=False)
shift.to_csv(OUT / "framedrop_feature_shift.csv", index=False)
print(f"videos: {df.video_id.nunique()} | windows A {int((y==0).sum())}, B {int(y.sum())} | "
      f"median sampled frames A {df[df.version=='A_30fps'].n_src_frames.median():.0f}, B {df[df.version=='B_6fps'].n_src_frames.median():.0f}")
print(res.round(3).to_string(index=False))
print("\nlargest paired shifts (effect size = mean diff / sd of diff):")
print(shift.head(12).round(3).to_string(index=False))
