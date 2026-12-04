"""T3 unit tests on synthetic videos (CLAUDE.md §9 T3)."""
import subprocess

import cv2
import numpy as np
import pytest

from classical.features.decode import aligned_center_origin, sample_clip, seeded_start, views
from classical.features.families import build_windows, second_order, window_bounds, window_label
from classical.features.primitives import (extract_primitives, power_spectrum, residual_npr,
                                           residual_stats)


def ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def write_video(path, frames, fps):
    """frames: [N,H,W,3] uint8 BGR -> lossless-ish H.264 (yuv444p, qp 0)."""
    n, h, w, _ = frames.shape
    cmd = [ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p", str(path)]
    subprocess.run(cmd, input=np.ascontiguousarray(frames).tobytes(), check=True)
    return path


def level_video(fps, seconds, size=(96, 128), level=lambda t: 10 * (int(t * 4 + 1e-6) + 1)):
    n = int(round(fps * seconds))
    return np.stack([np.full((*size, 3), min(level(i / fps), 250), np.uint8) for i in range(n)])


def texture(h, w, seed=0):
    rng = np.random.default_rng(seed)
    t = cv2.GaussianBlur(rng.integers(0, 256, (h, w)).astype(np.float32), (0, 0), 2.0)
    t = (t - t.min()) / (t.max() - t.min()) * 255
    return t.astype(np.uint8)


# ----------------------------------------------------------------------------- decode / sampling
@pytest.mark.parametrize("src_fps", [8, 24, 30])
def test_mixed_fps_give_same_timestamps_and_content(tmp_path, src_fps):
    v = write_video(tmp_path / f"v{src_fps}.mp4", level_video(src_fps, 3.0), src_fps)
    c = sample_clip(str(v), "x", f_star=4, max_seconds=8)
    # actual source timestamps are recorded: within half a source interval of the 4 fps ticks
    np.testing.assert_allclose(c.t, np.arange(12) / 4, atol=0.5 / src_fps + 1e-3)
    np.testing.assert_allclose(c.g128.reshape(len(c.t), -1).mean(1), [10 * (k + 1) for k in range(12)], atol=2)


def test_never_upsample(tmp_path):
    """3 fps source sampled at f* = 5 -> the 3 fps frames, no repeats, real Δt = 1/3."""
    v = write_video(tmp_path / "slow.mp4", level_video(3, 4.0), 3)
    c = sample_clip(str(v), "x", f_star=5, max_seconds=8)
    assert len(np.unique(c.native_index)) == len(c.native_index) == 12
    np.testing.assert_allclose(np.diff(c.t), 1 / 3, atol=1e-3)


def test_long_clip_segment_is_seeded_and_capped(tmp_path):
    v = write_video(tmp_path / "long.mp4", level_video(10, 20.0, level=lambda t: int(t * 10) % 250), 10)
    a = sample_clip(str(v), "vid-A", f_star=5, max_seconds=8, seed=42)
    b = sample_clip(str(v), "vid-A", f_star=5, max_seconds=8, seed=42)
    np.testing.assert_array_equal(a.t, b.t)
    assert a.t[-1] - a.t[0] < 8 and len(a.t) == 40
    assert abs(a.t[0] - seeded_start("vid-A", 20.0, 8, 42)) <= 0.1 + 1e-6
    assert seeded_start("vid-A", 20.0, 8, 42) != seeded_start("vid-B", 20.0, 8, 42)


def test_views_alignment_and_fallback():
    big = np.zeros((720, 1280, 3), np.uint8)
    g, rgb, crop, fb = views(big, 16)
    assert g.shape == crop.shape == (128, 128) and rgb.shape == (128, 128, 3) and not fb
    assert aligned_center_origin(720, 128, 16) % 16 == 0 and aligned_center_origin(1280, 128, 16) % 16 == 0
    assert views(np.zeros((100, 120, 3), np.uint8))[3] is True        # short side < 128 -> fallback


# ----------------------------------------------------------------------------- primitives
def test_static_video_has_no_motion_and_full_dup_ratio(tmp_path):
    tex = cv2.cvtColor(texture(128, 128), cv2.COLOR_GRAY2BGR)
    v = write_video(tmp_path / "static.mp4", np.stack([tex] * 30), 10)
    P = extract_primitives(sample_clip(str(v), "s", f_star=5))
    assert np.abs(P["flow"][:, 0]).max() < 0.5                            # px/s
    rows = build_windows(P, 2.0, 1.0, 5, "real", None)
    assert rows and all(r["dup_ratio"] == 1.0 for r in rows)


def test_translating_texture_gives_known_flow(tmp_path):
    """Texture shifted +2 px/frame at 10 fps -> global motion ≈ 20 px/s."""
    big = texture(128, 200, seed=1)
    frames = np.stack([cv2.cvtColor(np.ascontiguousarray(big[:, 2 * i: 2 * i + 128]), cv2.COLOR_GRAY2BGR)
                       for i in range(30)])
    v = write_video(tmp_path / "move.mp4", frames, 10)
    P = extract_primitives(sample_clip(str(v), "m", f_star=10))
    gmot = P["flow"][:, 2]
    assert np.median(gmot) == pytest.approx(20.0, rel=0.15)


def test_noise_spectrum_is_flat_and_residuals_large():
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 256, (128, 128)).astype(np.uint8)
    p, _ = power_spectrum(noise)
    r = np.arange(1, 65)
    slope = np.polyfit(np.log(r[3:40]), np.log(p[3:40]), 1)[0]
    assert abs(slope) < 0.3
    smooth = cv2.GaussianBlur(noise, (0, 0), 3)
    assert np.polyfit(np.log(r[3:40]), np.log(power_spectrum(smooth)[0][3:40]), 1)[0] < -2
    assert residual_stats(residual_npr(noise))[0] > 10 * residual_stats(residual_npr(smooth))[0]


def test_npr_detects_aligned_2x_nearest_upsampling():
    rng = np.random.default_rng(1)
    small = rng.integers(0, 256, (64, 64)).astype(np.uint8)
    up = np.repeat(np.repeat(small, 2, 0), 2, 1)                 # 2x nearest upsample, grid-aligned
    assert residual_stats(residual_npr(up))[0] == 0.0
    shifted = np.roll(up, 1, axis=1)                             # off by one pixel -> grid misaligned
    assert residual_stats(residual_npr(shifted))[0] > 10


def test_duplicated_frames_video(tmp_path):
    """A 10 fps file where each frame is shown twice (5 distinct/s): thumb distances alternate with zeros."""
    texs = [cv2.cvtColor(texture(128, 128, seed=s), cv2.COLOR_GRAY2BGR) for s in range(15)]
    frames = np.stack([t for t in texs for _ in range(2)])
    v = write_video(tmp_path / "dup.mp4", frames, 10)
    P = extract_primitives(sample_clip(str(v), "d", f_star=10))
    d = P["d_thumb"]
    assert (d < 1e-3).mean() == pytest.approx(0.5, abs=0.1)


# ----------------------------------------------------------------------------- windows / families
def test_window_bounds_and_min_frames():
    t = np.arange(0, 5.0, 0.2)                                   # 5 fps, 5 s
    w = window_bounds(t, 2.0, 1.0, 5)
    assert [round(a, 3) for a, _ in w] == [0.0, 1.0, 2.0, 3.0] and all(len(i) == 10 for _, i in w)
    assert window_bounds(np.arange(0, 1.0, 1 / 3), 2.0, 1.0, 5) == []   # 3 frames < min_frames


def test_nonuniform_second_order():
    t = np.array([0.0, 0.2, 0.5, 0.6])
    d = np.array([1.0, 3.0, 1.0])
    f1, f2 = second_order(d, t)
    np.testing.assert_allclose(f1, [5.0, 10.0, 10.0])
    np.testing.assert_allclose(f2, [(10 - 5) / 0.25, 0.0], atol=1e-9)


def test_window_label_from_frame_ranges():
    idx = np.arange(30, 50)                                      # native frames 30..49
    assert window_label(idx, "[40, 128]", "fake") == pytest.approx(0.5)
    assert window_label(idx, "[]", "fake") == 1.0                # labelled fake end-to-end
    assert window_label(idx, None, "real") == 0.0


def test_family_columns_and_determinism(tmp_path):
    big = texture(170, 260, seed=2)
    frames = np.stack([cv2.cvtColor(np.ascontiguousarray(big[i % 7: i % 7 + 160, 3 * i: 3 * i + 160]),
                                    cv2.COLOR_GRAY2BGR) for i in range(30)])
    v = write_video(tmp_path / "fam.mp4", frames, 10)
    rows1 = build_windows(extract_primitives(sample_clip(str(v), "f", f_star=5)), 2.0, 1.0, 5, "fake", "[]")
    rows2 = build_windows(extract_primitives(sample_clip(str(v), "f", f_star=5)), 2.0, 1.0, 5, "fake", "[]")
    assert rows1 == rows2
    cols = rows1[0].keys()
    fam = {k: sum(c.startswith(k + "_") for c in cols) for k in ["A", "B", "C", "D", "Crs", "Drs"]}
    assert fam == {"A": 18, "B": 13, "C": 17, "D": 7, "Crs": 17, "Drs": 7}
    feats = [v for k, v in rows1[0].items() if k.split("_")[0] in ("A", "B", "C", "D")]
    assert np.all(np.isfinite(feats))


def test_short_windows_drop_only_second_order(tmp_path):
    """D-H: a 1-s clip at 3 fps (3 frames) -> one window; the 10 acceleration columns are NaN, the rest finite."""
    from classical.features.families import SECOND_ORDER_COLS
    big = texture(140, 200, seed=3)
    frames = np.stack([cv2.cvtColor(np.ascontiguousarray(big[:, 4 * i: 4 * i + 140]), cv2.COLOR_GRAY2BGR)
                       for i in range(8)])
    v = write_video(tmp_path / "short.mp4", frames, 8)                   # 1 s, like HotShot
    P = extract_primitives(sample_clip(str(v), "h", f_star=3))
    assert len(P["t"]) == 3
    rows = build_windows(P, 2.0, 1.0, 3, "fake", "[]", so_min_frames=5)
    assert len(rows) == 1 and rows[0]["has_second_order"] is False
    r = rows[0]
    assert len(SECOND_ORDER_COLS) == 10 and all(np.isnan(r[c]) for c in SECOND_ORDER_COLS)
    others = [v for k, v in r.items() if k.split("_")[0] in ("A", "B", "C", "D") and k not in SECOND_ORDER_COLS]
    assert len(others) == 45 and np.all(np.isfinite(others))


def test_extra_view_uses_the_same_frames_and_changes_nothing(tmp_path):
    """MD-1: extra_view must see exactly the picked source frames, and must not alter any classical output."""
    from classical.features.decode import views
    tex = cv2.cvtColor(texture(160, 240, 1), cv2.COLOR_GRAY2BGR)
    frames = np.stack([np.roll(tex, 3 * k, axis=1) for k in range(40)])
    v = write_video(tmp_path / "ev.mp4", frames, 24)
    base = sample_clip(str(v), "ev", f_star=5)
    ext = sample_clip(str(v), "ev", f_star=5, extra_view=lambda img: img.copy())
    assert base.extra is None
    for k in ("t", "native_index", "g128", "rgb128", "crop128"):
        assert np.array_equal(getattr(base, k), getattr(ext, k)), k
    assert ext.extra.shape[0] == len(ext.t)
    for j, img in enumerate(ext.extra):                 # the extra frame IS the frame the 128-px views came from
        g, rgb, crop, _ = views(img)
        assert np.array_equal(g, ext.g128[j]) and np.array_equal(rgb, ext.rgb128[j]) and np.array_equal(crop, ext.crop128[j])
