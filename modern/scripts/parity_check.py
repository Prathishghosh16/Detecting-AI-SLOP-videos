#!/usr/bin/env python
"""Mac vs Kaggle parity diagnosis (smoke test v4 output).

    python modern/scripts/parity_check.py modern/data/kaggle_out/smoke_v4/out

Separates the three places Mac and Kaggle can differ:
  1. decoding -> pixels:   raw BGR frames of one GenVideo clip, Mac decode vs Kaggle decode
  2. resize -> 224 input:  Kaggle's 224 squares vs the Mac's squares made from Kaggle's raw frames
  3. encoder arithmetic:   tokens of one fixed synthetic input, Mac CPU vs Kaggle T4
"""
import json
import sys
import tempfile
from pathlib import Path

import modern                                    # noqa: F401
import numpy as np
import pandas as pd

from classical.config import load_config
from classical.data.download import GenVideoZip
from classical.features.decode import sample_clip
from modern.embed import extract as X
from modern.embed.encoders import FrozenEncoder

K = Path(sys.argv[1])
ROOT = Path(__file__).resolve().parents[2]
d = np.load(K / "diag.npz")
vid = (K.parent / "ids.txt").read_text().split()[0]
c = load_config(); s = c["sampling"]
m = pd.read_parquet(ROOT / "classical/data/manifest.parquet").set_index("video_id").loc[vid]
kw = dict(f_star=s["f_star"]["genvideo"], max_seconds=s["max_seconds"], seed=c["seed"], crop_align=s["crop_align"])
with tempfile.TemporaryDirectory() as t:
    p = GenVideoZip(c["datasets"]["genvideo"]["url"]).fetch(m.source_file, t)
    raw = sample_clip(str(p), vid, extra_view=lambda f: f.copy(), **kw)
rep = {"video_id": vid, "timestamps_equal": bool(np.array_equal(raw.t, d["t"]))}
diff = np.abs(raw.extra.astype(int) - d["raw"].astype(int))
rep["1_decode"] = {"max_abs_pixel_diff": int(diff.max()), "mean_abs_pixel_diff": round(float(diff.mean()), 4),
                   "share_pixels_differing": round(float((diff > 0).mean()), 4)}
mac_views = np.stack([X.views224(f) for f in d["raw"]])
dv = np.abs(mac_views.astype(int) - d["views"].astype(int))
rep["2_resize_from_same_raw"] = {"max_abs_diff": int(dv.max()), "share_differing": round(float((dv > 0).mean()), 6)}
x = np.random.default_rng(0).integers(0, 256, (8, 224, 224, 3), dtype=np.uint8)
for mid in ("facebook/dinov2-small", "openai/clip-vit-base-patch16"):
    e = FrozenEncoder(mid, "cpu")
    a, b = e.tokens(x).numpy(), d[mid.split("/")[1] + "_synthetic_tokens"]
    cos = (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)
    rep[f"3_encoder_{mid}"] = {"max_rel_diff": float(np.abs(a - b).max() / np.abs(a).max()), "min_token_cos": float(cos.min())}
    # and: Mac encoder on Kaggle's own 224 inputs vs Mac encoder on Mac-decoded inputs (= effect of decode alone)
    mv = np.stack([X.square224(f) for f in raw.extra])
    ta, tb = e.tokens(mv).numpy()[:, 0], e.tokens(d["views"][:, 0]).numpy()[:, 0]
    rep[f"decode_effect_on_cls_{mid}"] = {"min_cos": float(((ta * tb).sum(-1) / np.linalg.norm(ta, axis=-1) / np.linalg.norm(tb, axis=-1)).min()),
                                          "max_rel_diff": float(np.abs(ta - tb).max() / np.abs(ta).max())}
print(json.dumps(rep, indent=1))
(ROOT / "modern/results/t3/parity_mac_vs_kaggle.json").write_text(json.dumps(rep, indent=1))
