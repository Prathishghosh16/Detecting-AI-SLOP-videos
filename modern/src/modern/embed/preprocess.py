"""Frame -> 224x224 RGB square (T1-b option i): centre square crop of the native frame (the same square the
classical views use) -> bicubic resize with PIL. Passed to classical.features.decode.sample_clip as `extra_view`.

PIL (not OpenCV) on purpose: PIL's bicubic widens its filter when downscaling (anti-aliasing), as the
encoders' own HF processors do; OpenCV's INTER_CUBIC does not, so a 720p source would alias where a 240p
source does not — a resolution-dependent artefact, i.e. a potential shortcut.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

SIZE = 224


def square224(frame_bgr: np.ndarray) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    sq = np.ascontiguousarray(frame_bgr[y0:y0 + s, x0:x0 + s, ::-1])          # BGR -> RGB
    return np.asarray(Image.fromarray(sq).resize((SIZE, SIZE), Image.BICUBIC))
