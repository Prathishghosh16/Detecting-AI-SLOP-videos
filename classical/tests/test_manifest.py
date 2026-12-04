"""Invariants of the committed unified manifest (data/manifest.csv)."""
import json

import pandas as pd
import pytest

import classical
from classical.data.manifest import partition_of, quota_fill

MAN = classical.DATA_DIR / "manifest.csv"
pytestmark = pytest.mark.skipif(not MAN.exists(), reason="run scripts/build_manifest.py first")


@pytest.fixture(scope="module")
def m():
    return pd.read_csv(MAN, low_memory=False)


def test_universe_and_unique_ids(m):
    assert len(m) == 18584 + 85115
    assert m.video_id.is_unique


def test_no_group_straddles_partitions(m):
    assert (m.groupby("split_group").partition.nunique() == 1).all()


def test_edited_fakes_share_partition_with_their_source_real(m):
    fk = m[m.source_id.notna() & m.source_id.str.startswith("fakeparts/real/", na=False)]
    part = m.set_index("video_id").partition
    assert (fk.partition.values == part.loc[fk.source_id].values).all()


def test_cosmos_test_only_from_test_partition(m):
    c = m[m.role == "cosmos_test"]
    assert len(c) == 300 and (c.partition == "test").all() and (c.kind == "fake_partial_natural").all()
    assert not ((m.role == "main") & (m.kind == "fake_partial_natural")).any()


def test_dedup_one_generator_per_prompt(m):
    kept = m[(m.dataset == "genvideo") & m.prompt_idx.notna() & ~m.dedup_dropped]
    assert kept.prompt_idx.is_unique
    assert not m[m.selected & m.dedup_dropped].shape[0]


def test_selection_sizes_and_balance(m):
    s = m[m.selected & (m.role == "main")]
    c = s.groupby(["dataset", "label_clip"]).size()
    assert (c == 1500).all()
    fp_real = s[(s.dataset == "fakeparts") & (s.label_clip == "real")].generator_or_method.value_counts()
    assert fp_real["real/tenk_youtube"] == fp_real["real/youtube_vos_2019"] == 750


def test_source_reals_of_selected_edits_are_selected(m):
    s = m[m.selected & (m.role == "main")]
    src = set(s.source_id.dropna()) & set(m[m.label_clip == "real"].video_id)
    assert src <= set(s.video_id)


def test_frame_ranges_parse(m):
    fp = m[m.dataset == "fakeparts"].head(500)
    for r, f in zip(fp.real_frame_ranges, fp.fake_frame_ranges):
        json.loads(r), json.loads(f)


def test_quota_fill_redistributes():
    g = pd.DataFrame({"video_id": [f"a{i}" for i in range(10)] + [f"b{i}" for i in range(100)],
                      "generator_or_method": ["a"] * 10 + ["b"] * 100})
    out = quota_fill(g, 60, seed=0).generator_or_method.value_counts()
    assert out["a"] == 10 and out["b"] == 50


def test_partition_is_stable():
    assert partition_of("x", 42) == partition_of("x", 42)
