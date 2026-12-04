"""Operating-point metrics added to classical.eval.protocol (modern M-1..M-3)."""
import numpy as np
import pandas as pd

from classical.eval.protocol import best_f1_threshold, operating_point_table, operating_points, threshold_metrics


def test_threshold_metrics_counts_and_balanced_precision():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    s = np.array([.9, .8, .2, .7, .1, .1, .1, .1, .1, .1])
    m = threshold_metrics(y, s, 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 6)
    assert np.isclose(m["precision"], 2 / 3) and np.isclose(m["recall"], 2 / 3) and np.isclose(m["f1"], 2 / 3)
    assert np.isclose(m["fpr"], 1 / 7) and np.isclose(m["prevalence"], .3)
    assert np.isclose(m["precision_balanced"], (2 / 3) / (2 / 3 + 1 / 7))


def test_best_f1_threshold_is_optimal_by_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(50):
        y = rng.integers(0, 2, 40)
        s = rng.normal(size=40) + y
        t = best_f1_threshold(y, s)
        f = threshold_metrics(y, s, t)["f1"]
        brute = max(threshold_metrics(y, s, x)["f1"] for x in np.concatenate([[s.min() - 1], s]))
        assert np.isclose(f, brute)


def test_operating_points_use_validation_only_and_table_shape():
    rng = np.random.default_rng(1)
    yv = np.r_[np.zeros(200), np.ones(50)].astype(int); sv = rng.normal(size=250) + 2 * yv
    th = operating_points(yv, sv)
    assert set(th) == {"fpr1_val", "fpr5_val", "bestf1_val"} and th["fpr1_val"] > th["fpr5_val"]
    assert np.isclose((sv[yv == 0] > th["fpr5_val"]).mean(), 0.05, atol=0.01)
    cva = pd.DataFrame({"y": yv, "mean": sv, "gen": np.where(yv, "g", "real")})
    yt = np.r_[np.zeros(100), np.ones(40)].astype(int)
    cte = pd.DataFrame({"y": yt, "mean": rng.normal(size=140) + 2 * yt, "gen": np.where(yt, "g", "real")})
    t = operating_point_table(cva, cte, "mean", fake_gen="g")
    assert len(t) == 3 and (t.level == "clip").all() and t.f1.between(0, 1).all()
