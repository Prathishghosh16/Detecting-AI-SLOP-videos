#!/usr/bin/env python
"""Progress + results so far of the held-out runs (reads results/models/clip_metrics.csv)."""
import time

import pandas as pd

import classical

ROOT = classical.PROJECT_ROOT
m = pd.read_csv(ROOT / "results/models/clip_metrics.csv")
h = m[m.split == "heldout"]
total = {"fakeparts": 22, "genvideo": 10}   # FakeParts: 25 groups - 2 real - Cosmos (test only)
print("now:", time.strftime("%H:%M"))
for ds in ("fakeparts", "genvideo"):
    d = h[h.dataset == ds]
    done = d.groupby("method").generator.nunique().to_dict()
    print(f"\n[{ds}] folds done per method (of {total[ds]}): {done}")
    if d.empty:
        continue
    piv = d.pivot_table(index="generator", columns="method", values="auroc")
    mb = pd.read_csv(ROOT / "results/controls/metadata_baseline.csv")
    mb = mb[(mb.split == "heldout") & (mb.dataset == ds)].groupby("generator").auroc.max().rename("metadata")
    piv = piv.join(mb, how="left")
    print(piv.round(3).to_string())
    print("mean so far:", piv.mean().round(3).to_dict())
