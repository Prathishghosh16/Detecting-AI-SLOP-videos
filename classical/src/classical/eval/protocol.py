"""Evaluation protocol shared by the classical and modern pipelines (moved unchanged from
scripts/run_experiments.py, decision MD-2, 2026-11-30). Model-agnostic: works on any window table with
columns video_id, label_clip, generator_or_method, partition, label and a window score column `s`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from classical.models.pipelines import clip_scores

CLIP_AGGS = ("mean", "max", "top2")


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else np.nan


def splits_for(d: pd.DataFrame, kind: str):
    """Yield (generator, train, val, test). standard: partitions. heldout: leave one generator/method out;
    test = ALL fakes of the held-out generator (every partition) + test reals."""
    reals, fakes = d[d.label_clip == "real"], d[d.label_clip == "fake"]
    if kind == "standard":
        yield "ALL", d[d.partition == "train"], d[d.partition == "val"], d[d.partition == "test"]
        return
    for g in sorted(fakes.generator_or_method.unique()):
        other = fakes[fakes.generator_or_method != g]
        yield (g,
               pd.concat([other[other.partition == "train"], reals[reals.partition == "train"]]),
               pd.concat([other[other.partition == "val"], reals[reals.partition == "val"]]),
               pd.concat([fakes[fakes.generator_or_method == g], reals[reals.partition == "test"]]))


def clip_table(win: pd.DataFrame) -> pd.DataFrame:
    """Per-clip mean / max / top-2 of window scores `s`, plus y (1 = fake) and generator."""
    info = win.groupby("video_id").agg(y=("label_clip", lambda x: int(x.iloc[0] == "fake")),
                                       gen=("generator_or_method", "first"))
    return clip_scores(win).join(info)


def choose_agg_and_threshold(cva: pd.DataFrame, alpha: float) -> tuple[str, float]:
    """Clip aggregation with the best VALIDATION AUROC; threshold = (1 - alpha) quantile of validation reals."""
    agg = max(CLIP_AGGS, key=lambda k: np.nan_to_num(auc(cva.y, cva[k]), nan=-1))
    return agg, float(np.quantile(cva.loc[cva.y == 0, agg], 1 - alpha))


def metrics(te, cte, agg, thr, fake_gen=None):
    """Clip-level metrics for the test reals vs the test fakes of `fake_gen` (or all fakes)."""
    sel = (cte.y == 0) | ((cte.y == 1) & ((cte.gen == fake_gen) if fake_gen else True))
    c = cte[sel]
    wsel = te.video_id.isin(c.index)
    return {"clip_agg": agg, "auroc": auc(c.y, c[agg]), "ap": float(average_precision_score(c.y, c[agg])),
            "recall_at_fpr": float((c.loc[c.y == 1, agg] > thr).mean()),
            "fpr_test": float((c.loc[c.y == 0, agg] > thr).mean()),
            "window_auroc": auc(te.loc[wsel, "label"].values, te.loc[wsel, "s"].values),
            "n_fake_clips": int(c.y.sum()), "n_real_clips": int((c.y == 0).sum()),
            "n_short_windows_test": int((~te.loc[wsel].has_second_order).sum())}


# ---------------------------------------------------------------- operating points (modern decision M-1/M-2/M-3)
# Added 2026-11-30 for both pipelines; metrics() above is unchanged. Thresholds are ALWAYS chosen on validation.
def best_f1_threshold(y, s) -> float:
    """Threshold t maximising F1 of the rule `s > t` on (validation) labels y; t = midpoint between sorted scores."""
    y, s = np.asarray(y, int), np.asarray(s, float)
    u = np.unique(s)
    cand = np.concatenate([[u[0] - 1e-9], (u[:-1] + u[1:]) / 2])
    order = np.argsort(-s)
    s_sorted, y_sorted = s[order], y[order]
    best, best_t = -1.0, float(cand[0])
    P = y.sum()
    for t in cand:
        k = np.searchsorted(-s_sorted, -t, side="left")        # number of scores > t
        tp = y_sorted[:k].sum()
        f1 = 2 * tp / (k + P) if (k + P) else 0.0
        if f1 > best + 1e-12:
            best, best_t = f1, float(t)
    return best_t


def operating_points(y_val, s_val, alphas=(0.01, 0.05)) -> dict[str, float]:
    """M-1: thresholds at alpha false alarms on validation reals, plus best F1 on validation."""
    y_val, s_val = np.asarray(y_val, int), np.asarray(s_val, float)
    thr = {f"fpr{round(a * 100)}_val": float(np.quantile(s_val[y_val == 0], 1 - a)) for a in alphas}
    thr["bestf1_val"] = best_f1_threshold(y_val, s_val)
    return thr


def threshold_metrics(y, s, thr: float) -> dict:
    """Precision / recall / F1 / accuracy / false-alarm rate of `s > thr` on the actual mix (M-2 headline), plus the
    prevalence and the precision a 50:50 mix would give (tpr / (tpr + fpr))."""
    y, p = np.asarray(y, int), np.asarray(s, float) > thr
    tp, fp = int((p & (y == 1)).sum()), int((p & (y == 0)).sum())
    fn, tn = int((~p & (y == 1)).sum()), int((~p & (y == 0)).sum())
    rec = tp / (tp + fn) if tp + fn else np.nan
    fpr = fp / (fp + tn) if fp + tn else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan
    bal = rec / (rec + fpr) if (rec + fpr) else np.nan
    return {"precision": prec, "recall": rec, "f1": f1, "accuracy": (tp + tn) / len(y), "fpr": fpr,
            "prevalence": (tp + fn) / len(y), "precision_balanced": bal, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def operating_point_table(cva, cte, agg, wva=None, wte=None, fake_gen=None) -> pd.DataFrame:
    """One row per (level, operating point): clip level from clip tables (cva/cte, column `agg`), and window level
    from window tables (columns label, s) when given. Test = test reals + test fakes of fake_gen (or all)."""
    rows = []
    sel = (cte.y == 0) | ((cte.y == 1) & ((cte.gen == fake_gen) if fake_gen else True))
    c = cte[sel]
    for name, t in operating_points(cva.y, cva[agg]).items():
        rows.append({"level": "clip", "operating_point": name, "threshold": t, **threshold_metrics(c.y, c[agg], t)})
    if wva is not None and wte is not None:
        w = wte[wte.video_id.isin(c.index)]
        for name, t in operating_points(wva.label, wva.s).items():
            rows.append({"level": "window", "operating_point": name, "threshold": t,
                         **threshold_metrics(w.label, w.s, t)})
    return pd.DataFrame(rows)
