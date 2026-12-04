import numpy as np
import pytest

from d3repro.eval.metrics import ap_auc, pair


def test_sign_convention():
    rng = np.random.default_rng(0)
    real = rng.normal(2.0, 0.5, 500)   # real: more volatile -> higher std
    fake = rng.normal(1.0, 0.5, 300)
    m = ap_auc(real, fake)
    assert m["auroc"] > 0.9 and m["ap_real_pos"] > 0.9 and m["ap_fake_pos"] > 0.8
    flipped = ap_auc(fake, real)       # swapping classes must invert
    assert flipped["auroc"] < 0.1


def test_real_positive_ap_inflated_by_prevalence():
    """Why Sora gets ~99.9 in the paper: 1000 positives vs 56 negatives."""
    rng = np.random.default_rng(1)
    m = ap_auc(rng.normal(0, 1, 1000), rng.normal(0, 1, 56))  # no signal at all
    assert m["auroc"] == pytest.approx(0.5, abs=0.1)
    assert m["ap_real_pos"] > 0.9


def test_pairing_protocols():
    reals = np.array([f"r{i:05d}" for i in range(10000)])
    fakes = np.array([f"f{i:04d}" for i in range(1400)])
    r, f = pair(reals, fakes, "paper")
    assert len(r) == 1000 and len(f) == 1000
    r2, _ = pair(reals, fakes[:56], "paper")
    assert (r == r2).all()                       # same reals for every generator
    r, f = pair(reals, fakes[:56], "balanced")
    assert len(r) == len(f) == 56
    r, f = pair(reals, fakes, "all")
    assert len(r) == 10000 and len(f) == 1400
    assert (pair(reals, fakes, "paper")[0] == pair(reals, fakes, "paper")[0]).all()
