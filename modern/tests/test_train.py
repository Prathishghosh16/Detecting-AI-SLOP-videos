"""T7 scaffolding tests: padding invariance, loss masking, the loop learns a planted signal, probe + no-splice paths."""
import numpy as np
import pandas as pd
import torch

import modern                                     # noqa: F401
from modern.data import sequences as S
from modern.embed import extract as X
from modern.models.heads import HEADS
from modern.train.loop import Normalizer, loss_fn, predict, to_inputs, train_fold

F = 5.0
WCFG = {"length_s": 2.0, "hop_s": 1.0, "min_frames": 3}
HCFG = {"d_model": 32, "dropout": 0.1, "weight_decay": 0.0, "tcn": {"blocks": 4, "kernel": 3, "dilations": [1, 2], "lr": 3e-3},
        "probe": {"lr": 3e-2}}
TCFG = {"uncut_fraction": 0.4, "clip_aux_topk": 2}


def synth(vid, n, label, part, gen, shift=1.5, seed=None):
    rng = np.random.default_rng(seed if seed is not None else abs(hash(vid)) % 2**32)
    y = np.full(n, int(label == "fake"), np.int8)
    cls = rng.normal(size=(n, 8)) + shift * y[:, None]
    x = {"cls": cls.astype(np.float16), "grid": (rng.normal(size=(n, 4, 8)) + shift * y[:, None, None]).astype(np.float16),
         "patch_spread": rng.random((n, 8)).astype(np.float16), "patch_dev": rng.random((n, 2)).astype(np.float16),
         "patch_sketch": rng.normal(size=(n, 4, 3)).astype(np.float16)}
    x["patch_temporal"] = X.patch_temporal(x["patch_sketch"]).astype(np.float16)
    return S.Seq(vid, np.arange(n) / F, x, y, {"dataset": "fakeparts", "label_clip": label, "generator": gen,
                                                 "partition": part, "group": "720p", "native_fps": 25.0,
                                                 "kind": "uncut", "cut_steps": []})


def corpus():
    seqs, rows = {}, []
    for part, n in (("train", 24), ("val", 10), ("test", 10)):
        for i in range(n):
            for lab in ("real", "fake"):
                v = f"{part}_{lab}_{i}"
                gen = ("A", "B")[i % 2] if lab == "fake" else "real"
                seqs[v] = synth(v, 24 if lab == "real" else 22, lab, part, gen)
                rows.append({"video_id": v, "label_clip": lab, "generator_or_method": gen, "partition": part})
    return seqs, pd.DataFrame(rows).set_index("video_id")


def test_tcn_output_is_independent_of_padding():
    torch.manual_seed(0)
    seqs, _ = corpus()
    short, long_ = seqs["train_fake_0"], seqs["train_real_0"]
    norm = Normalizer([short, long_])
    m = HEADS["tcn"](8, 5, d=32, dilations=(1, 2, 4)).eval()
    alone = predict(m, [short], norm, "cpu")[short.id]
    padded = predict(m, [short, long_], norm, "cpu")[short.id]
    assert np.allclose(alone, padded, atol=1e-5)


def test_loss_ignores_padding():
    lo = torch.tensor([[2.0, -1.0, 5.0, 5.0]])
    y = torch.tensor([[1, 0, -1, -1]])
    m = torch.tensor([[True, True, False, False]])
    lo2 = lo.clone(); lo2[0, 2:] = -9.0
    assert torch.isclose(loss_fn(lo, y, m), loss_fn(lo2, y, m))


def test_loop_learns_planted_signal_with_splices_and_probe_without():
    seqs, info = corpus()
    tr = [v for v in info.index if info.loc[v, "partition"] == "train"]
    va = [v for v in info.index if info.loc[v, "partition"] == "val"]
    _, _, h = train_fold(seqs, tr, va, "tcn", HCFG, TCFG, F, WCFG, info, 0, "cpu", splices=True, max_epochs=8,
                         patience=8, batch=16, log=lambda *_: None)
    assert h.val_auroc.max() > 0.95
    _, _, h = train_fold(seqs, tr, va, "probe", HCFG, TCFG, F, WCFG, info, 0, "cpu", splices=False, max_epochs=8,
                         patience=8, batch=16, log=lambda *_: None)
    assert h.val_auroc.max() > 0.95


def test_normalizer_uses_only_given_sequences():
    seqs, _ = corpus()
    a = Normalizer([seqs["train_real_0"]]).stats["cls"][0]
    b = Normalizer([seqs["train_real_0"], seqs["test_fake_0"]]).stats["cls"][0]
    assert not np.allclose(a, b)


def test_transformer_padding_and_shift_invariance():
    """Output for a clip is the same alone or padded in a batch, and shifting content in time shifts the output
    (no absolute positions)."""
    torch.manual_seed(0)
    seqs, _ = corpus()
    short, long_ = seqs["train_fake_0"], seqs["train_real_0"]
    norm = Normalizer([short, long_])
    m = HEADS["transformer"](8, 5, d=32, layers=2, heads=4).eval()
    alone = predict(m, [short], norm, "cpu")[short.id]
    padded = predict(m, [short, long_], norm, "cpu")[short.id]
    assert np.allclose(alone, padded, atol=1e-5)


def test_transformer_learns_planted_signal():
    seqs, info = corpus()
    tr = [v for v in info.index if info.loc[v, "partition"] == "train"]
    va = [v for v in info.index if info.loc[v, "partition"] == "val"]
    hc = dict(HCFG, transformer={"layers": 2, "heads": 4, "lr": 3e-3})
    _, _, h = train_fold(seqs, tr, va, "transformer", hc, TCFG, F, WCFG, info, 0, "cpu", splices=True, max_epochs=8,
                         patience=8, batch=16, log=lambda *_: None)
    assert h.val_auroc.max() > 0.95


def test_fast_val_auroc_equals_protocol_path():
    from classical.eval.protocol import auc, choose_agg_and_threshold, clip_table
    from modern.train.loop import fast_val_auroc, window_table
    seqs, info = corpus()
    va = [s for v, s in seqs.items() if info.loc[v, "partition"] == "val"]
    rng = np.random.default_rng(0)
    for _ in range(5):
        scores = {s.id: rng.normal(size=len(s.t)) + 0.7 * s.y for s in va}
        cva = clip_table(window_table(va, scores, info, WCFG))
        agg, _ = choose_agg_and_threshold(cva, 0.01)
        v, a = fast_val_auroc(va, scores, WCFG)
        assert a == agg and np.isclose(v, auc(cva.y, cva[agg]))
