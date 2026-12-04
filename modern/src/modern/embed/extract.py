"""Per-frame embedding extraction (spec §5, decisions §15 M4/M5, T2-a..e in docs/decisions.md).

Per sampled frame and per variant (`std`, `qeq`), from the encoder's last-layer tokens [1 + P, D]:
  cls            [D]          CLS token
  grid           [g*g, D]     mean of the patch tokens in each grid cell (g = embed.grid = 4); a side that does not
                              divide evenly (CLIP: 14 patches) uses boundaries round(i*side/g) -> 4+3+4+3
  patch_spread   [D]          per-dimension std of the P patch tokens around their mean ("how different are regions")
  patch_dev      [2]          max and mean over patches of ||p - mean(p)||  (one odd region -> large max/mean)
  patch_sketch   [P, 32]      every patch token times a fixed random matrix R [D, k] (entries N(0, 1/k), k = 32, seed 42):
                              ||(p - q) R|| ~ ||p - q|| (Johnson-Lindenstrauss). MD-8: lets the loader compute the
                              patch change across ANY pair of frames, incl. embedding-level splice cuts
  patch_temporal [3]          max, mean, std over patches of ||s_t - s_{t-1}|| on the float16 sketches (patch-level
                              D3 idea; the same function the loader uses at splice cuts); NaN on the
                              first frame of a clip. Raw (not divided by dt); timestamps are stored for that.
Everything that needs all P patch tokens is computed here, then the full tokens are discarded.

Frames come from classical.features.decode.sample_clip(..., extra_view=views224) (MD-1), so timestamps are the
classical ones by construction.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from modern.embed.preprocess import SIZE, square224

VARIANTS = ("std", "qeq")
FIELDS = ("cls", "grid", "patch_spread", "patch_dev", "patch_temporal", "patch_sketch")
SKETCH_K, SKETCH_SEED = 32, 42                  # MD-9: k = 32 (configs/modern.yaml embed.patch_sketch_dim)


def sketch_matrix(d: int, k: int = SKETCH_K, seed: int = SKETCH_SEED) -> np.ndarray:
    return (np.random.default_rng([seed, d, k]).standard_normal((d, k)) / np.sqrt(k)).astype(np.float32)


def qeq224(frame_bgr: np.ndarray, short_side: int = 128) -> np.ndarray:
    """Quality-equalised square (M5 / spec §5.4): same centre square, PIL-bicubic down to 128, then up to 224."""
    h, w = frame_bgr.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    sq = Image.fromarray(np.ascontiguousarray(frame_bgr[y0:y0 + s, x0:x0 + s, ::-1]))
    return np.asarray(sq.resize((short_side, short_side), Image.BICUBIC).resize((SIZE, SIZE), Image.BICUBIC))


def views224(frame_bgr: np.ndarray, qeq_short_side: int = 128) -> np.ndarray:
    """extra_view callback: [2, 224, 224, 3] uint8 RGB, order = VARIANTS."""
    return np.stack([square224(frame_bgr), qeq224(frame_bgr, qeq_short_side)])


def cell_bounds(side: int, g: int) -> list[int]:
    return [int(i * side / g + 0.5) for i in range(g + 1)]


def frame_features(tokens: np.ndarray, g: int) -> dict[str, np.ndarray]:
    """tokens [N, 1 + side*side, D] float -> per-frame fields (patch_temporal excluded: needs frame order)."""
    n, t, d = tokens.shape
    side = int(round((t - 1) ** 0.5))
    assert side * side == t - 1, f"token count {t} is not 1 + square"
    p = tokens[:, 1:].reshape(n, side, side, d)
    b = cell_bounds(side, g)
    grid = np.stack([p[:, b[i]:b[i + 1], b[j]:b[j + 1]].mean((1, 2)) for i in range(g) for j in range(g)], 1)
    flat = p.reshape(n, side * side, d)
    mu = flat.mean(1, keepdims=True)
    dev = np.linalg.norm(flat - mu, axis=2)                                   # [N, P]
    return {"cls": tokens[:, 0], "grid": grid, "patch_spread": flat.std(1),
            "patch_dev": np.stack([dev.max(1), dev.mean(1)], 1),
            "patch_sketch": flat.astype(np.float32) @ sketch_matrix(d)}


def change_stats(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a, b: [..., P, k] patch sketches of the previous / current frame -> [..., 3] max, mean, std of ||b - a||."""
    ch = np.linalg.norm(b.astype(np.float32) - a.astype(np.float32), axis=-1)
    return np.stack([ch.max(-1), ch.mean(-1), ch.std(-1)], -1)


def patch_temporal(sketch: np.ndarray) -> np.ndarray:
    """sketch [T, P, k] of ONE frame sequence in time order -> [T, 3]; row 0 is NaN."""
    out = np.full((len(sketch), 3), np.nan, np.float32)
    if len(sketch) > 1:
        out[1:] = change_stats(sketch[:-1], sketch[1:])
    return out


def embed_frames(encoder, frames_rgb224: np.ndarray, g: int, batch: int = 64) -> dict[str, np.ndarray]:
    """One clip's frames [T, 224, 224, 3] uint8 -> fields, float32 (cast to float16 only when written)."""
    tok = np.concatenate([encoder.tokens(frames_rgb224[i:i + batch]).numpy()
                          for i in range(0, len(frames_rgb224), batch)])
    f = frame_features(tok, g)
    f["patch_temporal"] = patch_temporal(f["patch_sketch"].astype(np.float16))   # as the loader sees it
    return f


# ---------------------------------------------------------------- shards (spec §5.3)
def write_shard(path: Path, clips: list[dict], meta: dict, dtype=np.float16) -> None:
    """clips: [{"id", "t" [T], **fields}] -> one npz with flat arrays + offsets, and a .json sidecar (meta)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = np.array([len(c["t"]) for c in clips], np.int64)
    arr = {"ids": np.array([c["id"] for c in clips]), "n_steps": n,
           "offsets": np.concatenate([[0], np.cumsum(n)]).astype(np.int64),
           "timestamps": np.concatenate([c["t"] for c in clips]).astype(np.float64)}
    if all("native_index" in c for c in clips):                               # source frame index (step labels)
        arr["native_index"] = np.concatenate([c["native_index"] for c in clips]).astype(np.int64)
    for k in FIELDS:
        arr[k] = np.concatenate([c[k] for c in clips]).astype(dtype)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arr)
    tmp.replace(path)                                                          # atomic: no half-written shards
    path.with_suffix(".json").write_text(json.dumps({**meta, "n_clips": len(clips), "n_frames": int(n.sum())},
                                                    indent=1))


def read_shard(path: Path) -> dict[str, dict[str, np.ndarray]]:
    """-> {video_id: {"t": [T], field: [T, ...], ["native_index": [T]]}} (fields as stored, float16)."""
    z = np.load(path)
    o = z["offsets"]
    keys = [k for k in FIELDS + ("native_index",) if k in z.files]             # older shards lack newer fields
    return {str(v): {"t": z["timestamps"][o[i]:o[i + 1]], **{k: z[k][o[i]:o[i + 1]] for k in keys}}
            for i, v in enumerate(z["ids"])}
