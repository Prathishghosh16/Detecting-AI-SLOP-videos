#!/usr/bin/env python
"""Progress of the full extraction: done / failed by dataset × class, failure reasons, rate, ETA."""
import json
import re
import time
from pathlib import Path

import pandas as pd

import classical

ROOT = classical.PROJECT_ROOT
man = pd.read_csv(ROOT / "data/manifest.csv", low_memory=False)
sel = man[man.selected].set_index("video_id")
for variant in ("main", "cross3"):
    d = ROOT / "data/primitives" / variant
    if not d.exists():
        print(f"[{variant}] not started")
        continue
    target = sel if variant == "main" else sel[sel.dataset == "fakeparts"]
    done = {f.stem.replace("__", "/") for f in d.glob("*.npz") if not f.name.endswith(".tmp.npz")}
    fails = [json.loads(l) for l in (d / "failures.jsonl").read_text().splitlines()] \
        if (d / "failures.jsonl").exists() else []
    fdf = pd.DataFrame(fails)
    t = target.assign(status="todo")
    t.loc[t.index.isin(done), "status"] = "ok"
    if len(fdf):
        t.loc[t.index.isin(fdf.video_id), "status"] = "failed"
    tab = t.groupby(["dataset", "label_clip", "status"]).size().unstack(fill_value=0)
    print(f"\n[{variant}] {int((t.status != 'todo').sum())}/{len(t)} processed")
    print(tab.to_string())
    if len(fdf):
        fdf["reason"] = fdf.error.str.extract(r":\s*([a-z_]+)")[0].fillna(fdf.error.str.split(":").str[0])
        fdf = fdf.join(target[["generator_or_method"]], on="video_id")
        print("failures:", fdf.groupby(["reason", "generator_or_method"]).size().to_dict())
    logs = sorted(d.glob("run_shard*.log"))
    if logs:
        last = [l for l in logs[-1].read_text().splitlines() if "vid/s" in l]
        if last:
            m = re.search(r"(\d+)/(\d+).*?([\d.]+) vid/s", last[-1])
            if m:
                n, tot, rate = int(m.group(1)), int(m.group(2)), float(m.group(3))
                print(f"rate {rate:.2f} vid/s, ETA {(tot - n) / max(rate, 1e-6) / 60:.0f} min | last: {last[-1][:19]}")
print("\nnow:", time.strftime("%H:%M:%S"))
