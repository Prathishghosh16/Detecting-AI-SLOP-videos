import numpy as np
import pytest

from d3repro.data.decode import (
    DecodeConfig, InsufficientFrames, crop_center_by_percentage, extract_jpegs, load_clip,
    preprocess_frame, select_frames, window_start,
)
from tests.conftest import step_level


def jpeg_levels(paths):
    import cv2
    return [float(cv2.imread(str(p)).mean()) for p in paths]


# ---------------------------------------------------------------- timestamp sampling
@pytest.mark.parametrize("src_fps", [8, 16, 24, 30])
def test_fps_resampling_is_by_timestamp(video_factory, tmp_path, src_fps):
    """Same timeline at different source fps -> the same 8 fps frames (by content)."""
    v = video_factory(f"v{src_fps}.mp4", src_fps, 2.5)
    jpgs = extract_jpegs(v, tmp_path / f"f{src_fps}", 0, DecodeConfig())
    assert len(jpgs) == 20  # 2.5 s * 8 fps
    levels = jpeg_levels(jpgs)
    expected = [step_level(k / 8) for k in range(20)]
    np.testing.assert_allclose(levels, expected, atol=3)


def test_segment_capped_at_3s(video_factory, tmp_path):
    v = video_factory("long.mp4", 24, 5.0, level_fn=lambda t: 128)
    assert len(extract_jpegs(v, tmp_path / "f", 0, DecodeConfig())) == 24


def test_start_offset_is_honoured(video_factory, tmp_path):
    v = video_factory("v.mp4", 24, 3.0)
    jpgs = extract_jpegs(v, tmp_path / "f", 1, DecodeConfig())
    assert len(jpgs) == 16
    assert jpeg_levels(jpgs)[0] == pytest.approx(step_level(1.0), abs=3)


# ---------------------------------------------------------------- frame-count rules
@pytest.mark.parametrize("n,T", [(24, 16), (16, 16), (15, 8), (12, 8), (8, 8)])
def test_select_frames(n, T):
    assert select_frames(n, DecodeConfig()) == T


@pytest.mark.parametrize("n", [0, 4, 7])
def test_select_frames_too_few(n):
    with pytest.raises(InsufficientFrames):
        select_frames(n, DecodeConfig())


def test_short_clips(video_factory):
    one_s = load_clip(video_factory("1s.mp4", 8, 1.0), "a")    # HotShot-like
    assert one_s.frames.shape == (8, 3, 224, 224) and one_s.n_extracted == 8
    mid = load_clip(video_factory("1p5s.mp4", 24, 1.5), "b")    # 12 frames -> uses 8
    assert mid.frames.shape[0] == 8 and mid.n_extracted == 12
    two = load_clip(video_factory("2s.mp4", 16, 2.0), "c")
    assert two.frames.shape[0] == 16
    with pytest.raises(InsufficientFrames):
        load_clip(video_factory("half.mp4", 24, 0.5), "d")


# ---------------------------------------------------------------- window start
def test_window_start_rules():
    cfg = DecodeConfig()
    assert window_start(2.0, "x", cfg) == 0
    assert window_start(3.0, "x", cfg) == 0
    starts = [window_start(20.0, f"id{i}", cfg) for i in range(200)]
    assert all(0 <= s <= 17 and isinstance(s, int) for s in starts)
    assert len(set(starts)) > 5                                   # actually random across ids
    assert window_start(20.0, "id7", cfg) == window_start(20.0, "id7", cfg)  # deterministic
    assert window_start(20.0, "id7", DecodeConfig(window_mode="first")) == 0


# ---------------------------------------------------------------- crop / resize / normalize
def test_crop_matches_repo():
    img = np.zeros((100, 200, 3), np.uint8)       # landscape: trim 20 px each side horizontally
    assert crop_center_by_percentage(img, 0.1).shape == (100, 160, 3)
    img = np.zeros((300, 101, 3), np.uint8)       # portrait: trim 30 px top and bottom
    assert crop_center_by_percentage(img, 0.1).shape == (240, 101, 3)
    img = np.zeros((64, 64, 3), np.uint8)         # square -> height branch
    assert crop_center_by_percentage(img, 0.1).shape == (52, 64, 3)


def test_preprocess_bgr_imagenet():
    img = np.zeros((50, 80, 3), np.uint8)
    img[..., 0] = 255                              # blue channel in BGR
    out = preprocess_frame(img, DecodeConfig())
    assert out.shape == (3, 224, 224) and out.dtype == np.float32
    # channel 0 stays the BGR "B" plane, normalized with ImageNet's first (R) constants
    assert out[0].mean() == pytest.approx((1 - 0.485) / 0.229, rel=1e-5)
    assert out[2].mean() == pytest.approx((0 - 0.406) / 0.225, rel=1e-5)
    rgb = preprocess_frame(img, DecodeConfig(color_order="rgb"))
    assert rgb[2].mean() == pytest.approx((1 - 0.406) / 0.225, rel=1e-5)


def test_matches_albumentations_if_available():
    A = pytest.importorskip("albumentations")
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (90, 160, 3), dtype=np.uint8)
    t = A.Compose([A.Resize(224, 224), A.Normalize(mean=(0.485, 0.456, 0.406),
                   std=(0.229, 0.224, 0.225), max_pixel_value=255.0, p=1.0)])
    ref = t(image=crop_center_by_percentage(img, 0.1))["image"].transpose(2, 0, 1)
    np.testing.assert_allclose(preprocess_frame(img, DecodeConfig()), ref, atol=1e-5)
