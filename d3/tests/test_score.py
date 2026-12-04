import numpy as np
import pytest
import torch
import torch.nn.functional as F

from d3repro.d3.score import d3_score, first_order, first_order_score, second_order


def smooth_seq(T=16, D=32, seed=0):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=D), rng.normal(size=D)
    t = np.linspace(0, 1, T)[:, None]
    return a + t * b  # constant velocity -> F1 constant, F2 = 0


def jittery_seq(T=16, D=32, seed=0):
    rng = np.random.default_rng(seed)
    return smooth_seq(T, D, seed) + rng.normal(scale=0.5, size=(T, D))


def test_direction_jittery_scores_higher():
    for s in range(5):
        assert d3_score(jittery_seq(seed=s)) > d3_score(smooth_seq(seed=s))


def test_constant_velocity_scores_zero():
    assert d3_score(smooth_seq()) == pytest.approx(0.0, abs=1e-9)


def test_ddof_one():
    F0 = jittery_seq()
    f2 = second_order(F0)
    assert d3_score(F0) == pytest.approx(np.std(f2, ddof=1))
    assert d3_score(F0) != pytest.approx(np.std(f2, ddof=0))


def test_matches_repo_torch_implementation():
    """Repo (D3_model.py:72-80) omits Δt: our score must equal repo_std / Δt²."""
    F0 = jittery_seq(T=16, D=768)
    x = torch.tensor(F0)[None]
    for metric, dt in [("l2", 1 / 8), ("cos", 1 / 8)]:
        v1, v2 = x[:, :-1], x[:, 1:]
        d1 = F.cosine_similarity(v1, v2, dim=-1) if metric == "cos" else torch.norm(v1 - v2, p=2, dim=-1)
        repo = torch.std(d1[:, 1:] - d1[:, :-1], dim=1).item()
        assert d3_score(F0, dt=dt, metric=metric) == pytest.approx(repo / dt**2, rel=1e-9)
        assert d3_score(F0, dt=1.0, metric=metric) == pytest.approx(repo, rel=1e-9)


def test_lengths():
    F0 = jittery_seq(T=16)
    assert first_order(F0).shape == (15,)
    assert second_order(F0).shape == (14,)


def test_too_few_frames_raises():
    with pytest.raises(ValueError):
        d3_score(np.zeros((3, 8)))
    assert np.isfinite(d3_score(jittery_seq(T=4)))


def test_first_order_score_runs():
    assert first_order_score(jittery_seq()) > first_order_score(smooth_seq())
