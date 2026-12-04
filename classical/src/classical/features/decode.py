"""Stage 1 — decode and sample by timestamp (CLAUDE.md §5.2).

* Target ticks at start + k / f_star; each tick takes the decoded frame with the nearest timestamp.
* Never upsample: if the source is slower than f_star, several ticks hit the same source frame and the
  repeats are dropped, so every returned frame is a distinct source frame. Real Δt is recorded.
* Long clips: one contiguous segment of max_seconds at a seeded random start (DECISION 6).
* Per frame we keep three 128-px views:
    g128     gray, center square resized with INTER_AREA   (motion, descriptors; also the "resized"
                                                            spatial variant, D-G)
    rgb128   colour version of the same resize             (HSV histogram)
    crop128  gray (luma) central 128x128 at NATIVE resolution, origin aligned to `crop_align` px
             (primary input for spectrum / residuals, D-E/D-G). Short side < 128 -> falls back to g128
             and `crop_fallback` is set.
Optional `extra_view(frame_bgr) -> ndarray` (MD-1, for the modern pipeline): applied to exactly the same
picked source frames, stacked into `SampledClip.extra`. Without it, outputs are unchanged.
No neural networks; numpy / OpenCV / PyAV only.
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

SIZE = 128


@dataclass
class SampledClip:
    t: np.ndarray                 # [T] seconds (from segment start of the file, absolute stream time)
    native_index: np.ndarray      # [T] decode-order index of each source frame (for frame-range labels)
    g128: np.ndarray              # [T,128,128] uint8
    rgb128: np.ndarray            # [T,128,128,3] uint8 (BGR order, OpenCV convention)
    crop128: np.ndarray           # [T,128,128] uint8
    segment_start: float
    native_fps: float | None
    width: int
    height: int
    crop_fallback: bool
    meta: dict = field(default_factory=dict)
    extra: np.ndarray | None = None  # [T, ...] from extra_view (MD-1); None when not requested


def seeded_start(video_id: str, duration: float, max_seconds: float, seed: int) -> float:
    if duration is None or duration <= max_seconds:
        return 0.0
    h = hashlib.sha256(f"{seed}:segment:{video_id}".encode()).digest()
    u = int.from_bytes(h[:8], "big") / 2 ** 64
    return float(u * (duration - max_seconds))


def aligned_center_origin(n: int, size: int, align: int) -> int:
    """Origin of a centered window of `size` in a length-n axis, snapped down to a multiple of `align`."""
    o = (n - size) // 2
    return max(0, (o // align) * align)


def views(frame_bgr: np.ndarray, align: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    h, w = frame_bgr.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    sq = frame_bgr[y0:y0 + s, x0:x0 + s]
    rgb = cv2.resize(sq, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    if s >= SIZE:
        cy, cx = aligned_center_origin(h, SIZE, align), aligned_center_origin(w, SIZE, align)
        crop = cv2.cvtColor(frame_bgr[cy:cy + SIZE, cx:cx + SIZE], cv2.COLOR_BGR2GRAY)
        return g, rgb, crop, False
    return g, rgb, g.copy(), True


def sample_clip(path: str, video_id: str, f_star: float, max_seconds: float = 8.0, seed: int = 42,
                crop_align: int = 16, duration_hint: float | None = None,
                segment: tuple[float, float] | None = None, decimate: int = 1,
                extra_view: Callable[[np.ndarray], np.ndarray] | None = None) -> SampledClip:
    """segment=(start, end) overrides the seeded segment (used by the splice builder).
    decimate=k keeps only every k-th decoded frame (simulates a k-times lower source frame rate; used by the
    paired frame-drop control, never by the main pipeline).
    extra_view=fn additionally stores fn(frame_bgr) for every picked frame (native-resolution BGR frame)."""
    import av

    with av.open(str(path)) as c:
        st = c.streams.video[0]
        rate = st.average_rate or st.guessed_rate
        native_fps = float(rate) if rate else None
        dur = duration_hint
        if dur is None:
            dur = c.duration / 1e6 if c.duration else (float(st.duration * st.time_base) if st.duration else None)
        if segment is not None:
            start, end = float(segment[0]), float(segment[1])
        else:
            start = seeded_start(video_id, dur, max_seconds, seed)
            end = start + max_seconds
        if start > 0:
            c.seek(int(max(0.0, start - 1.0) / st.time_base), stream=st, backward=True, any_frame=False)

        picked: dict[int, tuple] = {}     # native_idx -> (t, g, rgb, crop, fallback); small views only
        state = {"w": 0, "h": 0}

        def record(t, i, fr):
            if i not in picked:                       # never upsample: a source frame is used once
                img = fr.to_ndarray(format="bgr24")
                state["h"], state["w"] = img.shape[:2]
                picked[i] = (t, *views(img, crop_align), extra_view(img) if extra_view else None)

        k, tick, prev, idx = 0, start, None, -1
        for fr in c.decode(st):
            idx += 1
            if decimate > 1 and idx % decimate:
                continue
            t = float(fr.pts * st.time_base) if fr.pts is not None else idx / (native_fps or 1.0)
            if t < start - 1e-6:
                prev = (t, idx, fr)
                continue
            while tick < end - 1e-9 and tick <= t + 1e-9:
                best = (t, idx, fr) if prev is None or abs(t - tick) <= abs(prev[0] - tick) else prev
                record(*best)
                k += 1
                tick = start + k / f_star
            prev = (t, idx, fr)
            if tick >= end - 1e-9:
                break
        # trailing ticks within half a source interval of the last decoded frame
        if prev is not None and native_fps:
            while tick < end - 1e-9 and tick - prev[0] <= 0.5 * decimate / native_fps + 1e-9:
                record(*prev)
                k += 1
                tick = start + k / f_star

    order = sorted(picked)
    ts = [picked[i][0] for i in order]
    gs = [picked[i][1] for i in order]
    rgbs = [picked[i][2] for i in order]
    crops = [picked[i][3] for i in order]
    fallback = any(picked[i][4] for i in order)
    extra = np.stack([picked[i][5] for i in order]) if extra_view and order else None
    width, height = state["w"], state["h"]
    nidx = order

    return SampledClip(
        t=np.array(ts, np.float64), native_index=np.array(nidx, np.int64),
        g128=np.stack(gs) if gs else np.zeros((0, SIZE, SIZE), np.uint8),
        rgb128=np.stack(rgbs) if rgbs else np.zeros((0, SIZE, SIZE, 3), np.uint8),
        crop128=np.stack(crops) if crops else np.zeros((0, SIZE, SIZE), np.uint8),
        segment_start=start, native_fps=native_fps, width=width, height=height, crop_fallback=fallback,
        meta={"duration": dur, "n_ticks": k}, extra=extra,
    )
