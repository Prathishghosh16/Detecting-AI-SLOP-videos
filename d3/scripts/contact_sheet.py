#!/usr/bin/env python
"""Visual spot-check: preprocessed frames (after JPEG, crop, resize) for N real + N fake videos.

Re-fetches the videos (small), shows what the encoder sees (de-normalized, BGR->RGB for display).
    python scripts/contact_sheet.py --ids-file data/dryrun_ids.txt --n 5 --out results/dryrun/contact_sheet.png
"""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3repro.data.decode import IMAGENET_MEAN, IMAGENET_STD, DecodeConfig, load_clip  # noqa: E402
from d3repro.data.download import ZipSource  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--ids-file", required=True)
p.add_argument("--n", type=int, default=5)
p.add_argument("--frames", type=int, default=8, help="frames shown per video")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", required=True)
a = p.parse_args()

man = pd.read_csv(ROOT / "data/manifest.csv").set_index("id")
ids = [l.strip() for l in Path(a.ids_file).read_text().splitlines() if l.strip()]
sub = man.loc[ids]
rng = np.random.default_rng(a.seed)
real = sub[sub.label == "real"].sample(a.n, random_state=a.seed)
fake_gens = rng.choice(sorted(sub[sub.label == "fake"].generator.unique()), a.n, replace=False)
fake = pd.concat([sub[sub.generator == g].sample(1, random_state=a.seed) for g in fake_gens])
pick = pd.concat([real, fake])

cfg = DecodeConfig()
zs = ZipSource()
mean = np.array(IMAGENET_MEAN, np.float32)[:, None, None]
std = np.array(IMAGENET_STD, np.float32)[:, None, None]
rows, labels = [], []
with tempfile.TemporaryDirectory() as tmp:
    for vid, r in pick.iterrows():
        path = zs.fetch(r.source_file, tmp)
        clip = load_clip(path, vid, cfg)
        path.unlink()
        imgs = []
        for f in clip.frames[: a.frames]:
            img = np.clip((f * std + mean) * 255, 0, 255).astype(np.uint8).transpose(1, 2, 0)
            imgs.append(img[..., ::-1])  # BGR -> RGB for display only
        rows.append(np.concatenate(imgs, 1))
        m = clip.meta
        labels.append(f"{r.label.upper()} {vid}  |  {m.width}x{m.height} @ {m.fps:.0f} fps, "
                      f"{m.duration:.1f}s, start {clip.start}s, T={len(clip.frames)}")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(len(rows), 1, figsize=(a.frames * 1.6, len(rows) * 1.85), constrained_layout=True)
for ax, img, lab in zip(axes, rows, labels):
    ax.imshow(img)
    ax.set_title(lab, fontsize=8, loc="left", color="#0b0b0b")
    ax.axis("off")
fig.suptitle(f"Preprocessed frames (first {a.frames} of T): 8 fps, JPEG, 10%/side crop, 224x224",
             fontsize=10)
fig.savefig(a.out, dpi=110)
print("wrote", a.out)
