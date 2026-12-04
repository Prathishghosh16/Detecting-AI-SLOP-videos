#!/usr/bin/env python
"""T8: GNB / Mahalanobis / RF / RBF-SVM, standard and leave-one-generator-out, per dataset.

    python scripts/run_experiments.py --dataset fakeparts --splits standard heldout --methods gnb maha rf svm

For every (dataset, split, method[, held-out generator]):
  * full model (55 feats, windows with >= 5 frames) + reduced model (45 feats, all windows);
    test windows with < 5 frames are scored by the reduced model (D-H)
  * clip score = mean / max / top-2 mean of window scores — chosen on VALIDATION (AUROC)
  * threshold = (1 - alpha) quantile of validation REAL clip scores; recall at that threshold on test
Rows are appended to results/models/clip_metrics.csv (resumable: finished configs are skipped).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import classical
from classical.config import config_hash, load_config
from classical.eval.protocol import choose_agg_and_threshold, clip_table, metrics, splits_for
from classical.models.pipelines import feature_sets, fit_model, score, training_sample

ROOT = classical.PROJECT_ROOT
OUT = ROOT / "results" / "models"


def run_one(method, tr, va, te, cfg, fs, reduced_only=False):
    seed, alpha = cfg["seed"], cfg["threshold"]["alpha"]
    samp = training_sample(tr, cfg["windows"]["max_windows_per_video"], seed)
    models, params = {}, {}
    for name, cols in (({"reduced": fs["reduced"]}) if reduced_only else fs).items():
        s = samp if name == "reduced" else samp[samp.has_second_order]
        models[name], params[name] = fit_model(method, s[cols].values.astype(float), s.label.values,
                                               s.w.values, s.split_group.values, seed=seed)
    # reduced model reuses no separate grid? (it has its own; fine — both tuned on training groups only)

    def score_windows(df):
        out = pd.Series(index=df.index, dtype=float)
        full = df.has_second_order & (not reduced_only)
        if full.any():
            out[full] = score(models["full"], df.loc[full, fs["full"]].values.astype(float))
        if (~full).any():
            out[~full] = score(models["reduced"], df.loc[~full, fs["reduced"]].values.astype(float))
        return out

    va = va.assign(s=score_windows(va))
    te = te.assign(s=score_windows(te))
    cva, cte = clip_table(va), clip_table(te)
    agg, thr = choose_agg_and_threshold(cva, alpha)
    return te, cte, agg, thr, params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["fakeparts", "genvideo"])
    ap.add_argument("--splits", nargs="+", default=["standard", "heldout"])
    ap.add_argument("--methods", nargs="+", default=["gnb", "maha", "rf", "svm"])
    ap.add_argument("--reduced-only", action="store_true",
                    help="score EVERY window with the reduced (45-feature) model; method name gets '_red'")
    ap.add_argument("--generators", nargs="*", help="restrict held-out folds to these generators")
    ap.add_argument("--save-scores", action="store_true", help="write per-clip test scores to results/models/scores/")
    ap.add_argument("--metrics-file", default="clip_metrics.csv", help="metrics CSV name under results/models/")
    a = ap.parse_args()
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / a.metrics_file
    done = set()
    if path.exists():
        prev = pd.read_csv(path)
        done = set(zip(prev.dataset, prev.split, prev.method, prev.generator))

    w = pd.read_parquet(ROOT / "data/features/windows_main.parquet")
    d = w[(w.role == "main") & (w.dataset == a.dataset)].reset_index(drop=True)
    fs = feature_sets(d.columns)
    for split in a.splits:
        for method in a.methods:
            mname = method + ("_red" if a.reduced_only else "")
            for g, tr, va, te in splits_for(d, split):
                if split == "heldout" and a.generators and g not in a.generators:
                    continue
                if (a.dataset, split, mname, g) in done:
                    continue
                t0 = time.time()
                tes, cte, agg, thr, params = run_one(method, tr, va, te, cfg, fs, a.reduced_only)
                if a.save_scores:
                    sd = OUT / "scores"
                    sd.mkdir(exist_ok=True)
                    safe = g.replace("/", "__")
                    cte.assign(score=cte[agg], threshold=thr, agg=agg).reset_index().to_parquet(
                        sd / f"{a.dataset}_{split}_{mname}_{safe}.parquet", index=False)
                gens = ["ALL"] + sorted(cte.loc[cte.y == 1, "gen"].unique()) if split == "standard" else [g]
                rows = []
                for gg in gens:
                    r = metrics(tes, cte, agg, thr, None if gg == "ALL" else gg)
                    rows.append({"dataset": a.dataset, "split": split, "method": mname, "generator": gg, **r,
                                 "params": json.dumps({k: {kk: str(vv) for kk, vv in v.items()}
                                                       for k, v in params.items()}),
                                 "seconds": round(time.time() - t0, 1), "config_hash": config_hash(cfg)})
                pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
                r = rows[0]
                print(f"{a.dataset:9s} {split:8s} {mname:8s} {g:32s} AUROC {r['auroc']:.3f} "
                      f"recall@1%FPR {r['recall_at_fpr']:.3f} ({r['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
