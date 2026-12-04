#!/usr/bin/env python
"""MD-3 (modern step): re-run classical held-out models saving VALIDATION and TEST window + clip scores, so that
(1) precision / recall / F1 at all three validation-chosen operating points (modern M-1) and (2) paired comparisons
and late fusion with the modern heads are possible. Training, scoring, aggregation and threshold are exactly
scripts/run_experiments.py:run_one (same functions); only more outputs are written.

    python scripts/rescore_md3.py --dataset fakeparts --methods svm svm43 [rf]

Outputs per (dataset, method, held-out generator) in results/models/md3/<dataset>/<method>/<generator>/:
  windows_val.parquet, windows_test.parquet, clips_val.parquet, clips_test.parquet, metrics.json,
  operating_points.csv. Resumable (finished folds skipped).
`svm43` = the leak-free set of T9 (55 features minus |frame-drop effect| >= LEAK_THRESHOLD), same SVM training.
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

import classical
from classical.config import config_hash, load_config
from classical.eval.protocol import choose_agg_and_threshold, clip_table, metrics, operating_point_table, splits_for
from classical.models.pipelines import feature_sets, fit_model, score, training_sample

ROOT = classical.PROJECT_ROOT
OUT = ROOT / "results" / "models" / "md3"
KEEP = ["video_id", "window_start_in_video", "label", "label_clip", "generator_or_method", "partition", "s",
        "has_second_order"]


def leak_free(fs: dict) -> dict:
    thr = None
    for line in (ROOT / "scripts" / "run_t9.py").read_text().splitlines():
        if line.startswith("LEAK_THRESHOLD"):
            thr = float(line.split("=")[1].split("#")[0])
    s = pd.read_csv(ROOT / "results/controls/framedrop_feature_shift.csv").set_index("feature").effect_size.abs()
    drop = {c for c in fs["full"] if s.get(c, 0.0) >= thr}
    return {k: [c for c in v if c not in drop] for k, v in fs.items()}, sorted(drop), thr


def run(method, tr, va, te, cfg, fs):
    seed, alpha = cfg["seed"], cfg["threshold"]["alpha"]
    samp = training_sample(tr, cfg["windows"]["max_windows_per_video"], seed)
    models, params = {}, {}
    base = "svm" if method == "svm43" else method
    for name, cols in fs.items():
        s = samp if name == "reduced" else samp[samp.has_second_order]
        models[name], params[name] = fit_model(base, s[cols].values.astype(float), s.label.values, s.w.values,
                                               s.split_group.values, seed=seed)

    def score_windows(df):
        out = pd.Series(index=df.index, dtype=float)
        full = df.has_second_order
        if full.any():
            out[full] = score(models["full"], df.loc[full, fs["full"]].values.astype(float))
        if (~full).any():
            out[~full] = score(models["reduced"], df.loc[~full, fs["reduced"]].values.astype(float))
        return out

    va, te = va.assign(s=score_windows(va)), te.assign(s=score_windows(te))
    cva, cte = clip_table(va), clip_table(te)
    agg, thr = choose_agg_and_threshold(cva, alpha)
    return va, te, cva, cte, agg, thr, params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["fakeparts", "genvideo"])
    ap.add_argument("--methods", nargs="+", default=["svm", "svm43"])
    a = ap.parse_args()
    cfg = load_config()
    w = pd.read_parquet(ROOT / "data/features/windows_main.parquet")
    d = w[(w.role == "main") & (w.dataset == a.dataset)].reset_index(drop=True)
    fs55 = feature_sets(d.columns)
    fs43, dropped, lt = leak_free(fs55)
    print(f"svm43 drops {len(dropped)} features (|effect| >= {lt}): {dropped}; full {len(fs43['full'])}, "
          f"reduced {len(fs43['reduced'])}", flush=True)
    for method in a.methods:
        fs = fs43 if method == "svm43" else fs55
        for g, tr, va, te in splits_for(d, "heldout"):
            od = OUT / a.dataset / method / g.replace("/", "__")
            if (od / "metrics.json").exists():
                continue
            od.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            va_, te_, cva, cte, agg, thr, params = run(method, tr, va, te, cfg, fs)
            m = metrics(te_, cte, agg, thr, g)
            ops = operating_point_table(cva, cte, agg, va_, te_, g)
            va_[KEEP].to_parquet(od / "windows_val.parquet")
            te_[KEEP].to_parquet(od / "windows_test.parquet")
            cva.to_parquet(od / "clips_val.parquet")
            cte.to_parquet(od / "clips_test.parquet")
            ops.to_csv(od / "operating_points.csv", index=False)
            (od / "metrics.json").write_text(json.dumps({**m, "threshold": thr, "method": method, "fold": g,
                                                         "n_features_full": len(fs["full"]),
                                                         "params": {k: {kk: str(vv) for kk, vv in v.items()} for k, v in params.items()},
                                                         "seconds": round(time.time() - t0, 1),
                                                         "config_hash": config_hash(cfg)}, indent=1))
            print(f"{a.dataset} {method:6s} {g:32s} AUROC {m['auroc']:.3f} recall@1% {m['recall_at_fpr']:.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
