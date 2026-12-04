"""T2 tests (spec §5.5): timestamp parity, splice equivalence, pooling/statistics, qeq, fp16 round trip, shards,
and (if weights are cached) determinism and batch invariance of the real encoder."""
import sys
from pathlib import Path

import numpy as np
import pytest

import modern                                    # before classical (HF_HOME)
from modern.embed import extract as X

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "classical" / "tests"))
from test_features import texture, write_video   # noqa: E402  (classical's synthetic-video helpers)

HF = modern.DATA_DIR / "hf_cache"
HAVE_DINO = any(HF.glob("hub/models--facebook--dinov2-small/snapshots/*/model.safetensors"))


class ToyEncoder:
    """Deterministic per-frame 'encoder': 4x4 patches (side 4) of 8-d mean colour/position features."""
    def tokens(self, rgb):
        import torch
        x = rgb.astype(np.float32) / 255.0
        p = x.reshape(len(x), 4, 56, 4, 56, 3).mean((2, 4))                  # [N,4,4,3]
        pos = np.broadcast_to(np.indices((4, 4)).transpose(1, 2, 0)[None] / 4.0, (len(x), 4, 4, 2))
        tok = np.concatenate([p, p ** 2, pos], -1).reshape(len(x), 16, 8)
        return torch.from_numpy(np.concatenate([tok.mean(1, keepdims=True), tok], 1))


def moving_texture(n, h=180, w=320, seed=0):
    t = texture(h, w * 2, seed)
    return np.stack([np.repeat(t[:, 4 * i:4 * i + w, None], 3, 2) for i in range(n)]).astype(np.uint8)


def test_timestamps_identical_to_classical_and_views_shape(tmp_path):
    from classical.features.decode import sample_clip
    p = write_video(tmp_path / "v.mp4", moving_texture(48), 24)
    base = sample_clip(p, "v", f_star=5)
    ext = sample_clip(p, "v", f_star=5, extra_view=X.views224)
    assert np.array_equal(base.t, ext.t) and np.array_equal(base.native_index, ext.native_index)
    assert ext.extra.shape == (len(ext.t), 2, 224, 224, 3) and ext.extra.dtype == np.uint8


def test_splice_equivalence():
    """Per-frame fields of a spliced sequence == the spliced fields; patch_temporal differs only at the cut."""
    enc, a, b = ToyEncoder(), moving_texture(6, seed=1), moving_texture(5, seed=2)
    rgb = lambda v: np.stack([X.square224(f) for f in v])                     # noqa: E731
    fa, fb = X.embed_frames(enc, rgb(a), 2, batch=4), X.embed_frames(enc, rgb(b), 2, batch=3)
    fs = X.embed_frames(enc, rgb(np.concatenate([a, b])), 2, batch=5)
    for k in ("cls", "grid", "patch_spread", "patch_dev", "patch_sketch"):
        assert np.allclose(fs[k], np.concatenate([fa[k], fb[k]]), atol=1e-6), k
    pt = np.concatenate([fa["patch_temporal"], fb["patch_temporal"]])
    assert np.allclose(np.delete(fs["patch_temporal"], 6, 0)[1:], np.delete(pt, 6, 0)[1:], atol=1e-6)
    assert np.isnan(fb["patch_temporal"][0]).all() and np.isfinite(fs["patch_temporal"][6]).all()


def test_grid_cells_including_uneven_clip_grid():
    assert X.cell_bounds(16, 4) == [0, 4, 8, 12, 16] and X.cell_bounds(14, 4) == [0, 4, 7, 11, 14]
    for side in (16, 14):
        b = X.cell_bounds(side, 4)
        cell = np.zeros((side, side))
        for i in range(4):
            for j in range(4):
                cell[b[i]:b[i + 1], b[j]:b[j + 1]] = 4 * i + j
        tok = np.concatenate([np.zeros((1, 1, 1)), cell.reshape(1, -1, 1)], 1)
        assert np.array_equal(X.frame_features(tok, 4)["grid"][0, :, 0], np.arange(16))


def test_patch_statistics_flag_one_odd_patch():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 0.01, (1, 257, 8))
    odd = base.copy()
    odd[0, 100] += 5.0
    f0, f1 = X.frame_features(base, 4), X.frame_features(odd, 4)
    assert f1["patch_dev"][0, 0] / f1["patch_dev"][0, 1] > 10 > f0["patch_dev"][0, 0] / f0["patch_dev"][0, 1]
    assert f1["patch_spread"].shape == (1, 8)
    sk = X.frame_features(np.repeat(base, 3, 0), 4)["patch_sketch"]
    assert sk.shape == (3, 256, X.SKETCH_K)
    assert np.allclose(X.patch_temporal(sk)[1:], 0) and X.patch_temporal(sk[:1]).shape == (1, 3)


def test_qeq_removes_source_resolution_std_does_not():
    """Same content at 720p vs 240p: qeq squares nearly identical, std squares clearly not."""
    import cv2
    hi = np.repeat(texture(720, 720, 3)[..., None], 3, 2).astype(np.uint8)
    lo = cv2.resize(hi, (240, 240), interpolation=cv2.INTER_AREA)
    d = lambda a, b: np.abs(a.astype(float) - b.astype(float)).mean()         # noqa: E731
    d_std = d(X.square224(hi), X.square224(lo))
    d_qeq = d(X.qeq224(hi), X.qeq224(lo))
    assert d_qeq < 0.5 * d_std, (d_qeq, d_std)


def test_shard_round_trip_and_fp16_error(tmp_path):
    enc = ToyEncoder()
    clips = []
    for i, n in enumerate((3, 1, 5)):
        f = X.embed_frames(enc, np.stack([X.square224(x) for x in moving_texture(n, seed=i)]), 4)
        clips.append({"id": f"c{i}", "t": np.arange(n) * 0.2, **f})
    X.write_shard(tmp_path / "s" / "shard_000.npz", clips, {"encoder": "toy"})
    back = X.read_shard(tmp_path / "s" / "shard_000.npz")
    assert list(back) == ["c0", "c1", "c2"] and (tmp_path / "s" / "shard_000.json").exists()
    for c in clips:
        r = back[c["id"]]
        assert np.array_equal(r["t"], c["t"]) and r["grid"].shape == (len(c["t"]), 16, 8)
        for k in X.FIELDS:
            assert r[k].dtype == np.float16
            ok = np.isfinite(c[k])
            assert np.array_equal(np.isnan(r[k]), ~ok)
            assert np.allclose(r[k][ok].astype(np.float32), c[k][ok], rtol=1e-3, atol=1e-4), k


@pytest.mark.skipif(not HAVE_DINO, reason="DINOv2-small weights not cached")
def test_real_encoder_deterministic_batch_invariant_fp16_bounded():
    from modern.embed.encoders import FrozenEncoder
    enc = FrozenEncoder("facebook/dinov2-small")
    frames = np.stack([X.square224(f) for f in moving_texture(7)])
    f1, f2 = X.embed_frames(enc, frames, 4, batch=7), X.embed_frames(enc, frames, 4, batch=3)
    assert f1["cls"].shape == (7, 384) and f1["grid"].shape == (7, 16, 384) and f1["patch_spread"].shape == (7, 384)
    assert f1["patch_dev"].shape == (7, 2) and f1["patch_temporal"].shape == (7, 3)
    for k in X.FIELDS:                                         # batch composition changes nothing (fp16 tolerance)
        assert np.allclose(f1[k], f2[k], atol=2e-3, rtol=1e-3, equal_nan=True), k
    assert np.array_equal(f1["cls"], X.embed_frames(enc, frames, 4, batch=7)["cls"])     # deterministic
    rel = np.abs(f1["cls"].astype(np.float16).astype(np.float32) - f1["cls"]).max() / np.abs(f1["cls"]).max()
    assert rel < 1e-3
    # MD-8: the 16-d sketch approximates the exact patch change (Johnson-Lindenstrauss)
    tok = enc.tokens(frames).numpy()
    exact = np.linalg.norm(tok[1:, 1:] - tok[:-1, 1:], axis=2)
    exact = np.stack([exact.max(1), exact.mean(1)], 1)
    approx = f1["patch_temporal"][1:, :2]
    err = np.abs(approx - exact) / exact
    assert err[:, 1].max() < 0.10 and err[:, 0].max() < 0.40, err   # measured on 173 real pairs: p95 0.08 / 0.27 at k=16


def test_sketch_size_matches_config():
    from modern.config import load_config
    assert load_config()["embed"]["patch_sketch_dim"] == X.SKETCH_K == 32
