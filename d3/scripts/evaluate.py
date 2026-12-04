#!/usr/bin/env python
"""Score cached features, write metrics CSVs, a comparison table and a distribution plot.

    python scripts/evaluate.py --features results/dryrun/features/xclip-b16 --out results/dryrun
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3repro.eval.evaluate import PAPER_AP, load_features, metrics_table, score_all  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--features", required=True)
p.add_argument("--manifest", default=str(ROOT / "data/manifest.csv"))
p.add_argument("--out", required=True)
a = p.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

feats, meta = load_features(a.features)
man = pd.read_csv(a.manifest)
scores = score_all(feats)
df = man.merge(meta, on="id", how="inner").merge(scores, on="id", how="inner")
df.to_csv(out / "scores.csv", index=False)

fails = Path(a.features).glob("shard_*_parts/failures.jsonl")
fail_df = pd.concat([pd.read_json(f, lines=True) for f in fails if f.stat().st_size], ignore_index=True) \
    if any(f.stat().st_size for f in Path(a.features).glob("shard_*_parts/failures.jsonl")) else pd.DataFrame()
if len(fail_df):
    fail_df = fail_df.merge(man[["id", "generator"]], on="id", how="left")
    fail_df.to_csv(out / "failures.csv", index=False)

m = metrics_table(df)
m.to_csv(out / "metrics.csv", index=False)

# ---- summary tables -------------------------------------------------------------------
print("\n== Data used ==")
used = df.groupby("generator").agg(n=("id", "size"), T16=("T", lambda s: int((s == 16).sum())),
                                   fps_med=("fps", "median"), dur_med=("duration", "median"),
                                   ident_pairs_med=("n_identical_pairs", "median"), std_mean=("d3_l2", "mean"))
if len(fail_df):
    used["failed"] = fail_df.groupby("generator").size()
used = used.fillna(0)
print(used.round(2).to_string())
used.to_csv(out / "data_used.csv")

paper = m[(m.protocol == "paper") & (m.score == "d3_l2")].set_index("generator")
cmp_ = pd.DataFrame({"paper_AP": pd.Series(PAPER_AP), "ours_AP": paper.ap_real_pos * 100,
                     "ours_AUROC": paper.auroc * 100, "n_real": paper.n_real, "n_fake": paper.n_fake})
cmp_["diff"] = cmp_.ours_AP - cmp_.paper_AP
cmp_.loc["mean"] = cmp_[["paper_AP", "ours_AP", "ours_AUROC", "diff"]].mean()
print("\n== D3 (XCLIP-B/16, L2) vs paper Table 1 — paper protocol, AP real-positive % ==")
print(cmp_.round(2).to_string())
cmp_.to_csv(out / "d3_vs_paper.csv")

piv = m.pivot_table(index="score", columns="protocol", values=["ap_real_pos", "ap_fake_pos", "auroc"],
                    aggfunc="mean") * 100
piv = piv.reindex(["d3_l2", "d3_cos", "fo_l2", "fo_cos",
                   "meta_neg_fps", "meta_duration", "meta_neg_pixels"])
print("\n== Mean over generators (%), all scores × protocols ==")
print(piv.round(2).to_string())
piv.to_csv(out / "summary_by_score.csv")

# ---- distribution plot: real vs each generator, small multiples ------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REAL, FAKE, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
gens = sorted(df.loc[df.label == "fake", "generator"].unique())
logs = np.log10(df["d3_l2"].clip(lower=1e-6))
bins = np.linspace(np.percentile(logs, 0.5), np.percentile(logs, 99.5), 40)
fig, axes = plt.subplots(2, 5, figsize=(15, 5.6), sharex=True, constrained_layout=True)
fig.patch.set_facecolor("#fcfcfb")
real_log = logs[df.label == "real"]
for ax, gen in zip(axes.flat, gens):
    ax.set_facecolor("#fcfcfb")
    ax.hist(real_log, bins=bins, density=True, color=REAL, alpha=0.55, label="Real (MSR-VTT)")
    ax.hist(logs[df.generator == gen], bins=bins, density=True, color=FAKE, alpha=0.55, label="Generated")
    auc = paper.loc[gen, "auroc"] * 100 if gen in paper.index else np.nan
    ax.set_title(f"{gen}  (n={int((df.generator == gen).sum())}, AUROC {auc:.1f})", fontsize=10, color=INK)
    ax.tick_params(colors=MUTED, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#d0cfca")
    ax.set_yticks([])
for ax in axes[1]:
    ax.set_xlabel("log10 D3 score (std of 2nd-order L2 feature)", fontsize=9, color=MUTED)
axes.flat[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.suptitle("D3 score distributions: real vs each generator (higher = predicted real)", fontsize=12, color=INK)
fig.savefig(out / "score_distributions.png", dpi=130)
print("\nwrote", out)
