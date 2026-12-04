#!/usr/bin/env python
"""T3 dry-run checks -> modern/results/t3/: accounting, timestamp parity with classical, field sanity, disk,
MPS-vs-CPU parity, a tiny sanity probe, TCN head timing, contact sheet of std/qeq squares."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import modern                                    # noqa: F401
import numpy as np
import pandas as pd
import torch

import classical
from modern.embed import extract as X

ROOT = Path(__file__).resolve().parents[2]
EMB = ROOT / "modern/data/embeddings/dryrun"
OUT = ROOT / "modern/results/t3"
PRIM = ROOT / "classical/data/primitives/main"
ids = (OUT / "dryrun_ids.txt").read_text().split()
man = pd.read_parquet(ROOT / "classical/data/manifest.parquet").set_index("video_id").loc[ids]
rep = {}


def load(enc, var):
    d = {}
    for p in sorted((EMB / enc.replace("/", "__") / var).glob("*.npz")):
        d |= X.read_shard(p)
    return d


encs = sorted(p.name for p in EMB.iterdir() if p.is_dir() and not p.name.startswith("_"))
E = {(e, v): load(e, v) for e in encs for v in X.VARIANTS}
main = E[("facebook__dinov2-small", "std")]
fails = [json.loads(l) for l in (EMB / "failures.jsonl").read_text().splitlines()] if (EMB / "failures.jsonl").exists() else []

# 1. accounting
rep["accounting"] = {f"{e}/{v}": len(d) for (e, v), d in E.items()} | {"failed": len(fails), "ids": len(ids),
                     "missing": sorted(set(ids) - set(main) - {f["video_id"] for f in fails})}
# 2. timestamp parity with classical primitives (same sampling call)
par = []
for v in main:
    p = PRIM / f"{v.replace('/', '__')}.npz"
    if p.exists():
        tc = np.load(p)["t"]
        par.append({"video_id": v, "n_modern": len(main[v]["t"]), "n_classical": len(tc),
                    "identical": len(tc) == len(main[v]["t"]) and np.array_equal(tc, main[v]["t"])})
par = pd.DataFrame(par)
par.to_csv(OUT / "timestamp_parity.csv", index=False)
rep["timestamp_parity"] = {"compared": len(par), "identical": int(par.identical.sum())}
# 3. field sanity + per-encoder same timestamps
san = []
for (e, v), d in E.items():
    for vid, c in d.items():
        n = len(c["t"])
        assert np.array_equal(c["t"], main[vid]["t"])
        san.append({"enc": e, "var": v, "video_id": vid, "n": n,
                    "nonfinite_except_pt0": int(sum((~np.isfinite(c[k])).sum() for k in X.FIELDS if k != "patch_temporal")
                                                + (~np.isfinite(c["patch_temporal"][1:])).sum()),
                    "cls_norm": float(np.linalg.norm(c["cls"].astype(np.float32), axis=1).mean()),
                    "pt_mean": float(np.nanmean(c["patch_temporal"][:, 1].astype(np.float32))) if n > 1 else np.nan})
san = pd.DataFrame(san)
rep["nonfinite_values"] = int(san.nonfinite_except_pt0.sum())
rep["frames"] = {"total": int(san[(san.enc == "facebook__dinov2-small") & (san["var"] == "std")].n.sum())}
for e in encs:
    for v in X.VARIANTS:
        f = sorted((EMB / e / v).glob("*.npz"))
        nf = int(san[(san.enc == e) & (san["var"] == v)].n.sum())
        rep[f"disk_{e}_{v}"] = {"MB": round(sum(p.stat().st_size for p in f) / 1e6, 2),
                                "KB_per_frame": round(sum(p.stat().st_size for p in f) / 1e3 / nf, 2)}
def short_side(v):
    m = json.loads(str(np.load(PRIM / f"{v.replace('/', '__')}.npz")["meta"]))
    return min(m["width"], m["height"])


# std vs qeq similarity per dataset (how much qeq changes the embedding)
sim = []
for e in encs:
    for vid in main:
        a = E[(e, "std")][vid]["cls"].astype(np.float32); b = E[(e, "qeq")][vid]["cls"].astype(np.float32)
        cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
        sim.append({"enc": e, "dataset": man.loc[vid, "dataset"], "label": man.loc[vid, "label_clip"],
                    "short_side": short_side(vid), "cos_std_qeq": float(cos.mean())})
sim = pd.DataFrame(sim)
sim.to_csv(OUT / "std_vs_qeq_cosine.csv", index=False)
rep["std_vs_qeq_cosine"] = {"/".join(k): v for k, v in sim.groupby(["enc", "dataset", "label"]).cos_std_qeq.mean().round(3).items()}
rep["std_vs_qeq_cosine_vs_short_side_spearman"] = sim.groupby("enc").apply(
    lambda x: round(x.cos_std_qeq.corr(x.short_side, method="spearman"), 3)).to_dict()

# 4. MPS vs CPU parity (same random frames)
from modern.embed.encoders import FrozenEncoder
x = np.random.default_rng(0).integers(0, 256, (8, 224, 224, 3), dtype=np.uint8)
if torch.backends.mps.is_available():
    for e in encs:
        mid = e.replace("__", "/")
        a = X.embed_frames(FrozenEncoder(mid, "cpu"), x, 4)
        b = X.embed_frames(FrozenEncoder(mid, "mps"), x, 4)
        rep[f"mps_vs_cpu_{e}"] = {k: float(np.nanmax(np.abs(a[k] - b[k]) / (np.nanmax(np.abs(a[k])) + 1e-9)))
                                  for k in X.FIELDS}

# 5. sanity probe: clip-mean CLS, logistic regression, 5-fold CV AUROC per dataset (tiny n: plumbing check only)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
pr = {}
for (e, v), d in E.items():
    for ds in ("fakeparts", "genvideo"):
        vids = [i for i in d if man.loc[i, "dataset"] == ds]
        Xm = np.stack([d[i]["cls"].astype(np.float32).mean(0) for i in vids])
        y = np.array([man.loc[i, "label_clip"] == "fake" for i in vids], int)
        pr[f"{e}/{v}/{ds}"] = round(float(cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
                                                          Xm, y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                                                          scoring="roc_auc").mean()), 3)
rep["sanity_probe_auroc_5fold_n50"] = pr

# 6. TCN head timing at full-data scale (1,800 train videos x 20 steps, input = CLS + 16 grid tokens)
class TCN(torch.nn.Module):
    def __init__(self, d_in=384, d=128):
        super().__init__()
        self.tok = torch.nn.Linear(d_in, d)                          # shared per-token projection (M4)
        self.blocks = torch.nn.ModuleList([torch.nn.Conv1d(d, d, 3, padding=k, dilation=k) for k in (1, 2, 4, 8)])
        self.out = torch.nn.Linear(d, 1)

    def forward(self, x):                                           # x [B, T, 17, d_in]
        h = self.tok(x).mean(2).transpose(1, 2)
        for b in self.blocks:
            h = h + torch.relu(b(h))
        return self.out(h.transpose(1, 2)).squeeze(-1)

tim = {}
for dev in ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []):
    torch.manual_seed(0)
    m = TCN().to(dev); opt = torch.optim.AdamW(m.parameters(), 3e-4)
    xb = torch.randn(64, 20, 17, 384, device=dev); yb = torch.randint(0, 2, (64, 20), device=dev).float()
    for _ in range(3):
        torch.nn.functional.binary_cross_entropy_with_logits(m(xb), yb).backward(); opt.step(); opt.zero_grad()
    if dev == "mps": torch.mps.synchronize()
    t0 = time.time(); nb = 1800 // 64 + 1
    for _ in range(nb):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(m(xb), yb); loss.backward(); opt.step(); opt.zero_grad()
    if dev == "mps": torch.mps.synchronize()
    tim[dev] = {"s_per_epoch_1800_videos": round(time.time() - t0, 2), "params": sum(p.numel() for p in m.parameters())}
rep["tcn_timing"] = tim

# 7. timing of the extraction itself
t = pd.read_csv(EMB / "timing_dry.csv")
rep["extraction_timing"] = {"videos": len(t), "frames": int(t.n_frames.sum()), "fetch_s_mean": round(t.fetch_s.mean(), 2),
                            "decode_s_mean": round(t.decode_s.mean(), 2), "embed_s_mean_all_encoders_variants": round(t.embed_s.mean(), 2),
                            "embed_frames_per_s": round(t.n_frames.sum() / t.embed_s.sum(), 1), "MB_downloaded": round(t.file_bytes.sum() / 1e6, 1)}
(OUT / "dryrun_report.json").write_text(json.dumps(rep, indent=1, default=str))
print(json.dumps(rep, indent=1, default=str))
