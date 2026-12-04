#!/usr/bin/env python
"""Pick a fixed-seed subset of the manifest under a byte budget (for dry runs).

    python scripts/make_subset.py --reals 500 --per-gen 100 --cap Sora=20 --budget-gb 2 --out data/dryrun_ids.txt
"""
import argparse
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--manifest", default="data/manifest.csv")
p.add_argument("--reals", type=int, default=500)
p.add_argument("--per-gen", type=int, default=100)
p.add_argument("--cap", nargs="*", default=[], help="per-generator overrides, e.g. Sora=20")
p.add_argument("--budget-gb", type=float, default=2.0)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--out", default="data/dryrun_ids.txt")
a = p.parse_args()

df = pd.read_csv(a.manifest)
caps = {k: int(v) for k, v in (c.split("=") for c in a.cap)}
parts = []
for gen, g in df.groupby("generator", sort=True):
    n = a.reals if gen == "MSRVTT" else caps.get(gen, a.per_gen)
    parts.append(g.sample(n=min(n, len(g)), random_state=a.seed))
sub = pd.concat(parts).sort_values("id")
gb = sub.zip_bytes.sum() / 1e9
print(sub.groupby("generator").agg(n=("id", "size"), MB=("zip_bytes", lambda s: round(s.sum() / 1e6)))
      .to_string())
print(f"total {len(sub)} videos, {gb:.2f} GB")
if gb > a.budget_gb:
    raise SystemExit(f"over budget ({gb:.2f} > {a.budget_gb} GB)")
sub["id"].to_csv(a.out, index=False, header=False)
print("wrote", a.out)
