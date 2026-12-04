"""Splice recipe invariants (data/splices/*.json) and the per-frame labelling of splice windows."""
import json

import numpy as np
import pytest

import classical
from classical.features.families import build_windows

REC = sorted((classical.DATA_DIR / "splices").glob("*.json"))
pytestmark = pytest.mark.skipif(not REC, reason="run scripts/build_splices.py --recipes first")


@pytest.fixture(scope="module")
def recipes():
    return [json.loads(f.read_text()) for f in REC]


def test_segments_tile_the_timeline(recipes):
    for r in recipes:
        t = 0.0
        for s in r["segments"]:
            assert s["out_start_s"] == pytest.approx(t, abs=1e-3)
            assert s["to_s"] > s["from_s"] >= 0
            t = s["out_start_s"] + s["to_s"] - s["from_s"]
        assert t == pytest.approx(r["duration_s"], abs=1e-3)
        assert 4.0 <= r["duration_s"] <= 8.0


def test_labels_and_fake_intervals(recipes):
    for r in recipes:
        labs = {s["label"] for s in r["segments"]}
        fake_s = sum(b - a for a, b in r["fake_intervals_s"])
        if r["type"] == "S3":
            assert labs == {"real"} and fake_s == 0
        elif r["type"] == "S4":
            assert labs == {"fake"} and fake_s == pytest.approx(r["duration_s"], abs=1e-3)
        else:
            assert labs == {"real", "fake"}
            assert 0.15 * r["duration_s"] - 0.06 <= fake_s <= 0.35 * r["duration_s"] + 1e-3


def test_parts_differ_and_s1_is_aligned(recipes):
    for r in recipes:
        vids = [s["video_id"] for s in r["segments"]]
        assert len(set(vids)) == 2
        if r["type"] == "S1":
            ins = [s for s in r["segments"] if s["label"] == "fake"][0]
            assert ins["from_s"] == pytest.approx(ins["out_start_s"], abs=1e-6)   # same times as the source


def test_splice_windows_use_frame_labels():
    t = np.arange(0, 5.0, 0.2)
    T = len(t)
    P = {"t": t, "native_index": np.arange(T), "frame_fake": (t >= 3.0), "segment_id": (t >= 3.0).astype(int),
         "d_thumb": np.ones(T - 1, np.float32), "d_hsv": np.ones(T - 1, np.float32),
         "d_lbp": np.ones(T - 1, np.float32), "flow": np.ones((T - 1, 7), np.float32)}
    for v in ("native", "resized"):
        P[f"spec_{v}"] = np.ones((T, 64), np.float32)
        P[f"axdiag_{v}"] = np.ones(T, np.float32)
        P[f"res_{v}"] = np.ones((T, 6), np.float32)
        P[f"rescorr_{v}"] = np.ones(T - 1, np.float32)
    rows = build_windows(P, 2.0, 1.0, 3, "fake", None)
    assert [r["phi"] for r in rows] == [0.0, 0.0, 0.5, 1.0]
    assert [r["straddles_cut"] for r in rows] == [False, False, True, False]
