"""T1 scaffolding tests."""
import os

import numpy as np
import pytest

import modern                                    # import before classical (HF_HOME, see modern/__init__)
from modern.config import config_hash, load_config, pending_keys


def test_cache_points_inside_modern_data():
    assert os.environ["HF_HOME"].startswith(str(modern.DATA_DIR))


def test_config_loads_hash_stable_and_pending_listed():
    cfg = load_config()
    assert cfg["encoders"]["main"] == "facebook/dinov2-small"
    h = config_hash(cfg)
    assert len(h) == 12 and h == config_hash(dict(reversed(list(cfg.items()))))
    assert cfg["embed"]["grid"] == 4 and not [k for k in pending_keys(cfg) if k.startswith("embed.")]
    assert "fusion.straddling_windows" in pending_keys(cfg)   # undecided items are visible, not silently defaulted


def test_inherited_classical_paths_exist_and_import():
    cfg = load_config()
    for k in ("classical_config", "manifest", "splices"):
        assert (modern.PROJECT_ROOT / cfg["inherit"][k]).exists(), k
    from classical.eval.protocol import choose_agg_and_threshold, metrics, splits_for  # noqa: F401
    from classical.features.decode import sample_clip
    import inspect
    assert "extra_view" in inspect.signature(sample_clip).parameters


def test_square224_shape_dtype_and_centre_crop():
    from modern.embed.preprocess import square224
    f = np.zeros((360, 640, 3), np.uint8)
    f[:, 140:500] = (0, 0, 255)                   # centre 360x360 square is pure red in BGR
    out = square224(f)
    assert out.shape == (224, 224, 3) and out.dtype == np.uint8
    assert (out[..., 0] > 250).all() and (out[..., 1:] < 5).all()      # RGB: red channel first


def test_downscale_is_antialiased():
    """A 1-px checkerboard must average to grey when shrunk (no aliasing), at any source resolution."""
    from modern.embed.preprocess import square224
    for s in (448, 720, 1080):
        cb = ((np.indices((s, s)).sum(0) % 2) * 255).astype(np.uint8)
        out = square224(np.repeat(cb[..., None], 3, 2)).astype(float)
        assert abs(out.mean() - 127.5) < 3 and out.std() < 12, (s, out.std())


HF = modern.DATA_DIR / "hf_cache"


@pytest.mark.skipif(not any(HF.glob("hub/models--facebook--dinov2-small/snapshots/*/model.safetensors")),
                    reason="DINOv2-small weights not cached yet")
def test_encoder_is_frozen_eval_and_normalised_like_its_config():
    import torch
    from modern.embed.encoders import FrozenEncoder
    enc = FrozenEncoder("facebook/dinov2-small")
    assert not enc.model.training
    assert not any(p.requires_grad for p in enc.model.parameters())
    assert torch.allclose(enc.mean.flatten(), torch.tensor([0.485, 0.456, 0.406]))
    x = np.random.default_rng(0).integers(0, 256, (2, 224, 224, 3), dtype=np.uint8)
    tok = enc.tokens(x)
    assert tok.shape == (2, 1 + 16 * 16, 384) and torch.isfinite(tok).all()
    assert torch.allclose(enc.tokens(x[:1]), tok[:1], atol=1e-4)      # batch composition does not matter
