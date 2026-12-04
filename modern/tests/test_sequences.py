"""T5 tests: labels match ranges, splices mirror the evaluation recipes, no cross-partition / cross-dataset /
held-out-generator mixing, crops keep a cut, batch composition, collate, classical window grid."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import modern                                     # noqa: F401
from modern.data import sequences as S
from modern.embed import extract as X

F = 5.0
ROOT = Path(__file__).resolve().parents[2]


def seq(vid, n, label, group="1280x720", dataset="fakeparts", partition="train", gen="g", fps=25.0):
    rng = np.random.default_rng(abs(hash(vid)) % 2**32)
    x = {"cls": rng.normal(size=(n, 4)).astype(np.float16), "grid": rng.normal(size=(n, 16, 4)).astype(np.float16),
         "patch_spread": rng.normal(size=(n, 4)).astype(np.float16), "patch_dev": rng.random((n, 2)).astype(np.float16),
         "patch_sketch": rng.normal(size=(n, 6, 3)).astype(np.float16)}
    x["patch_temporal"] = X.patch_temporal(x["patch_sketch"]).astype(np.float16)
    return S.Seq(vid, np.arange(n) / F, x, np.full(n, int(label == "fake"), np.int8),
                 {"dataset": dataset, "label_clip": label, "generator": gen, "partition": partition, "group": group,
                  "native_fps": fps, "kind": "uncut", "cut_steps": []})


def pool_seqs():
    d = {}
    for i in range(6):
        d[f"r{i}"] = seq(f"r{i}", 40, "real")
        d[f"f{i}"] = seq(f"f{i}", 25 + i, "fake", gen=("A", "B")[i % 2])
    d["odd"] = seq("odd", 40, "fake", group="640x360")           # no real partner in its group
    return d


def test_step_labels_from_inclusive_ranges():
    ni = np.array([0, 5, 10, 39, 40, 41, 128])
    assert S.step_labels(ni, "[40, 128]", "fake", 7).tolist() == [0, 0, 0, 0, 1, 1, 1]
    assert S.step_labels(ni, "[[0, 5], [41, 41]]", "fake", 7).tolist() == [1, 1, 0, 0, 0, 1, 0]
    assert S.step_labels(None, None, "fake", 3).tolist() == [1, 1, 1]          # end-to-end fake (T5-b)
    assert S.step_labels(ni, "[40, 128]", "real", 7).sum() == 0
    with pytest.raises(ValueError):
        S.step_labels(None, "[1, 2]", "fake", 3)


@pytest.mark.parametrize("kind", S.KINDS)
def test_splice_mirrors_recipe_rules_and_labels(kind):
    rng = np.random.default_rng(0)
    c = seq("c", 40, "real" if kind[0] == "R" else "fake")
    i = seq("i", 30, "real" if kind[1] == "R" else "fake")
    for _ in range(200):
        s = S.make_splice(c, i, kind, rng, F)
        n = len(s.t)
        assert 20 <= n <= 40 and np.allclose(np.diff(s.t), 1 / F)              # 4-8 s, uniform grid
        segs = s.meta["recipe"]["segments"]
        ins = [g for g in segs if g["video_id"] == "i"][0]
        frac = (ins["to_step"] - ins["from_step"]) / n
        assert 0.15 - 0.5 / n <= frac <= 0.35 + 0.5 / n                      # insert 15-35 % (step rounding)
        exp = {"RR": 0, "FF": n, "RF": ins["to_step"] - ins["from_step"], "FR": n - (ins["to_step"] - ins["from_step"])}
        assert s.y.sum() == exp[kind]
        assert 1 <= len(s.meta["cut_steps"]) <= 2
        cont = X.patch_temporal(s.x["patch_sketch"])                          # one continuous stream (MD-8)
        assert np.allclose(s.x["patch_temporal"][1:], cont[1:], atol=2e-2)     # incl. the cut steps
        # every non-temporal field is an exact copy of its source steps (embedding-level splice is exact)
        k = 0
        for g in segs:
            src = c if g["video_id"] == "c" else i
            m = g["to_step"] - g["from_step"]
            assert np.array_equal(s.x["grid"][k:k + m], src.x["grid"][g["from_step"]:g["to_step"]])
            k += m
    assert S.make_splice(seq("short", 10, "real"), i, kind, rng, F) is None   # carrier < 4 s


def test_pool_respects_partition_dataset_fold_and_groups():
    d = pool_seqs()
    with pytest.raises(AssertionError):
        S.SplicePool(d | {"v": seq("v", 40, "real", partition="val")}, list(d) + ["v"], F)
    with pytest.raises(AssertionError):
        S.SplicePool(d | {"gv": seq("gv", 40, "real", dataset="genvideo")}, list(d) + ["gv"], F)
    slow = S.SplicePool(d | {"slow": seq("slow", 40, "real", fps=4.0)}, list(d) + ["slow"], F)
    assert all(x.id != "slow" for v in slow.by.values() for x in v)           # MD-7: native fps >= f*
    allowed = [v for v, s in d.items() if s.meta["generator"] != "B"]          # held-out generator B
    p = S.SplicePool(d, allowed, F)
    rng = np.random.default_rng(1)
    for k in S.KINDS:
        for _ in range(100):
            s = p.sample(k, rng)
            ids = {g["video_id"] for g in s.meta["recipe"]["segments"]}
            assert not ids & {v for v, x in d.items() if x.meta["generator"] == "B"}
            assert len({d[v].meta["group"] for v in ids}) == 1                # one splice group
    assert "640x360" not in p.pairs["RF"]


def test_crops_keep_a_cut_and_length():
    rng = np.random.default_rng(2)
    p = S.SplicePool(pool_seqs(), list(pool_seqs()), F)
    for k in S.KINDS:
        for _ in range(200):
            s = p.sample(k, rng)
            c = S.crop(s, rng, F)
            assert len(c.t) <= 20 and (len(c.t) >= 10 or len(c.t) == len(s.t))
            assert c.meta["cut_steps"] and all(0 < x < len(c.t) for x in c.meta["cut_steps"])
    short = seq("s", 6, "fake")
    assert S.crop(short, rng, F) is short


def test_batch_composition_and_genvideo_has_no_splices():
    d = pool_seqs()
    p = S.SplicePool(d, list(d), F)
    unc = {"real": [s for s in d.values() if s.meta["label_clip"] == "real"],
           "fake": [s for s in d.values() if s.meta["label_clip"] == "fake"]}
    b = S.sample_batch(unc, p, 50, np.random.default_rng(3), F)
    kinds = pd.Series([s.meta["kind"] for s in b]).value_counts()
    assert kinds["uncut"] == 20 and all(28 // 4 <= kinds[k] <= 30 // 4 + 1 for k in S.KINDS)
    lab = pd.Series([s.meta["label_clip"] for s in b if s.meta["kind"] == "uncut"]).value_counts()
    assert lab["real"] == lab["fake"] == 10
    gv = S.sample_batch(unc, None, 16, np.random.default_rng(3), F)
    assert all(s.meta["kind"] == "uncut" for s in gv)
    col = S.collate(b)
    T = max(len(s.t) for s in b)
    assert col["grid"].shape == (50, T, 16, 4) and col["mask"].sum() == sum(len(s.t) for s in b)
    assert (col["y"][~col["mask"]] == -1).all() and (col["grid"][~col["mask"]] == 0).all()


DRY = ROOT / "modern/data/embeddings/dryrun"


@pytest.mark.skipif(not DRY.exists(), reason="dry-run embeddings not present")
def test_real_sequences_labels_and_classical_window_grid():
    info = pd.read_parquet(ROOT / "modern/data/clip_info.parquet").set_index("video_id")
    emb = S.load_embeddings(DRY, "facebook/dinov2-small", "std")
    prim = ROOT / "classical/data/primitives/main"                      # dry-run shards predate native_index
    ni = {v: np.load(prim / f"{v.replace('/', '__')}.npz")["native_index"] for v in emb}
    for v in emb:
        assert np.array_equal(np.load(prim / f"{v.replace('/', '__')}.npz")["t"], emb[v]["t"])
    seqs = S.build_sequences(emb, info, ni)
    W = pd.read_parquet(ROOT / "classical/data/features/windows_main.parquet",
                        columns=["video_id", "window_start_in_video", "n_frames", "role"])
    W = W[W.role == "main"]
    checked = 0
    for vid, s in seqs.items():
        assert s.y.sum() == (len(s.y) if info.loc[vid, "label_clip"] == "fake" else 0)
        w = S.steps_to_windows(emb[vid]["t"], np.zeros(len(s.t)), 2.0, 1.0, 3)
        cw = W[W.video_id == vid].sort_values("window_start_in_video")
        if len(cw):
            assert w.n_steps.tolist() == cw.n_frames.tolist(), vid               # identical window membership
            checked += 1
    assert checked >= 90


SPL = ROOT / "classical/data/primitives/splices"


@pytest.mark.skipif(not SPL.exists(), reason="classical splice primitives not present")
def test_eval_splices_match_classical_timestamps_and_labels_for_all_500():
    """Feed the assembler the classical main-primitive timestamps (identical to ours, T3) plus a per-frame tag, and
    compare with the classical splice primitives: same output timestamps, same frame labels, same segment ids."""
    from modern.data.eval_splices import assemble, load_recipes
    recs = load_recipes(ROOT / "classical/data/splices")
    assert len(recs) == 500
    prim = ROOT / "classical/data/primitives/main"
    cache, ok = {}, 0
    for r in recs:
        for s in r["segments"]:
            v = s["video_id"]
            if v not in cache:
                t = np.load(prim / f"{v.replace('/', '__')}.npz")["t"]
                cache[v] = {"t": t, "tag": np.arange(len(t))}
        sq = assemble(r, cache)
        z = np.load(SPL / f"{r['splice_id']}.npz")
        assert np.allclose(sq.t, z["t"], atol=1e-9), r["splice_id"]
        assert np.array_equal(sq.y, z["frame_fake"].astype(np.int8)) and np.array_equal(sq.meta["segment_id"], z["segment_id"])
        ok += 1
    assert ok == 500


def test_eval_splice_cut_change_equals_continuous_stream():
    from modern.data.eval_splices import assemble
    a, b = seq("a", 30, "real"), seq("b", 30, "fake")
    emb = {v: {"t": s.t, **s.x} for v, s in (("a", a), ("b", b))}
    rec = {"splice_id": "x", "type": "S2", "partition": "test", "dataset": "fakeparts", "fake_intervals_s": [[2.0, 3.0]],
           "segments": [{"video_id": "a", "from_s": 0.0, "to_s": 2.0, "out_start_s": 0.0, "label": "real"},
                        {"video_id": "b", "from_s": 1.0, "to_s": 2.0, "out_start_s": 2.0, "label": "fake"},
                        {"video_id": "a", "from_s": 3.0, "to_s": 5.0, "out_start_s": 3.0, "label": "real"}]}
    s = assemble(rec, emb)
    assert s.meta["cut_steps"] == [10, 15] and s.y.sum() == 5
    cont = X.patch_temporal(s.x["patch_sketch"])
    assert np.allclose(s.x["patch_temporal"][1:], cont[1:], atol=2e-2)


def test_load_embeddings_filters_ids_and_memmaps_sketches(tmp_path):
    rng = np.random.default_rng(0)
    clips = []
    for i in range(3):
        n = 5 + i
        sk = rng.normal(size=(n, 6, 32)).astype(np.float32)
        clips.append({"id": f"c{i}", "t": np.arange(n) / 5, "cls": rng.normal(size=(n, 4)), "grid": rng.normal(size=(n, 16, 4)),
                      "patch_spread": rng.random((n, 4)), "patch_dev": rng.random((n, 2)), "patch_sketch": sk,
                      "patch_temporal": X.patch_temporal(sk)})
    X.write_shard(tmp_path / "facebook__dinov2-small" / "std" / "a_0000.npz", clips, {})
    a = S.load_embeddings(tmp_path, "facebook/dinov2-small", "std")
    for _ in range(2):                                                         # second call reuses the cache
        b = S.load_embeddings(tmp_path, "facebook/dinov2-small", "std", ids=["c0", "c2"], sketch_cache=tmp_path / "c/sk.npy")
        assert list(b) == ["c0", "c2"] and isinstance(b["c2"]["patch_sketch"], np.memmap)
        assert all(np.array_equal(a[v]["patch_sketch"], b[v]["patch_sketch"]) for v in b)


def test_classical_step_features_average_windows_and_blank_near_cuts():
    from modern.data.classical_feats import step_features
    t = np.arange(20) / F                                                       # 4 s at 5 fps -> windows at 0, 1, 2 s
    W = pd.DataFrame({"video_id": "v", "window_idx": [0, 1, 2], "f": [1.0, 3.0, np.nan]})
    sf = step_features(W, {"v": t}, ["f"], 2.0, 1.0, 3)["v"][:, 0]
    assert np.allclose(sf[:5], 1.0) and np.allclose(sf[5:10], 2.0) and np.allclose(sf[10:15], 3.0) and np.isnan(sf[15:]).all()
    a, b = seq("a", 40, "real"), seq("b", 40, "fake")
    for s_ in (a, b):
        s_.x["classical"] = np.ones((40, 3), np.float32)
    sp = S.make_splice(a, b, "RF", np.random.default_rng(0), F)
    tt = sp.t
    near = np.zeros(len(tt), bool)
    for c in sp.meta["cut_steps"]:
        near |= np.abs(tt - tt[c]) < S.CUT_RADIUS_S
    assert np.isnan(sp.x["classical"][near]).all() and np.isfinite(sp.x["classical"][~near]).all()
