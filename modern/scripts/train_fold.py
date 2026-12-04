#!/usr/bin/env python
"""Train + evaluate one head on held-out folds (T7+).

    python modern/scripts/train_fold.py --emb DIR --dataset fakeparts --head tcn [--split heldout|standard]
        [--folds g1 g2 ...] [--seeds 0 1 2] [--variant std] [--encoder facebook/dinov2-small] [--out DIR]
        [--max-epochs 40] [--no-splices]

Per (fold, seed) writes <out>/<dataset>/<encoder>/<variant>/<head>/<fold>/seed<k>/:
  history.csv, metrics.json (protocol metrics + threshold + config hashes), windows.parquet, clips.parquet,
  operating_points.csv (precision / recall / F1 / accuracy / FPR at 1 % FPR, 5 % FPR and best-F1 thresholds, all from validation)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import modern                                    # noqa: F401  (HF_HOME before transformers)
import numpy as np
import pandas as pd
import torch

from classical.config import config_hash as c_hash, load_config as load_classical
from classical.eval.protocol import splits_for
from modern.config import config_hash, load_config
from modern.data import sequences as S
from modern.train.loop import evaluate_fold, train_fold

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--dataset", choices=["fakeparts", "genvideo"], required=True)
    ap.add_argument("--head", default="tcn")
    ap.add_argument("--split", default="heldout", choices=["heldout", "standard"])
    ap.add_argument("--folds", nargs="*")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--variant", default="std")
    ap.add_argument("--encoder", default="facebook/dinov2-small")
    ap.add_argument("--out", default=str(ROOT / "modern/results/runs"))
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)                 # user 2026-11-30 (was 8)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--no-splices", action="store_true")
    ap.add_argument("--fusion", choices=["none", "early"], default="none", help="early = Rung 3 (classical 43 features)")
    a = ap.parse_args()

    mcfg, ccfg = load_config(), load_classical()
    f_star = ccfg["sampling"]["f_star"][a.dataset]
    wcfg = {**ccfg["windows"], "min_frames": ccfg["sampling"]["min_frames"]}
    alpha = ccfg["threshold"]["alpha"]                                    # 1 % FPR on validation reals (classical D8)
    info = pd.read_parquet(ROOT / "modern/data/clip_info.parquet").set_index("video_id")
    ids = info[(info.dataset == a.dataset) & (info.role == "main")].index
    cache = ROOT / "modern/data/cache" / f"{a.encoder.replace('/', '__')}_{a.variant}_{a.dataset}_sketch.npy"
    emb = S.load_embeddings(Path(a.emb), a.encoder, a.variant, ids=ids, sketch_cache=cache)
    d = info[(info.dataset == a.dataset) & (info.role == "main") & info.index.isin(list(emb))].reset_index()
    if "native_index" not in next(iter(emb.values())):                   # shards older than native_index
        prim = ROOT / "classical/data/primitives/main"
        ni = {v: np.load(prim / f"{v.replace('/', '__')}.npz")["native_index"] for v in d.video_id}
    else:
        ni = None
    seqs = S.build_sequences({v: emb[v] for v in d.video_id}, info, ni)
    head_name = a.head
    if a.fusion == "early":                                             # Rung 3: classical window features per step
        from modern.data.classical_feats import leak_free_columns, step_features
        cols = leak_free_columns()
        W = pd.read_parquet(ROOT / "classical/data/features/windows_main.parquet",
                            columns=["video_id", "window_idx", "role"] + cols)
        W = W[W.role == "main"]
        cf = step_features(W[W.video_id.isin(list(seqs))], {v: emb[v]["t"] for v in seqs}, cols,
                           ccfg["windows"]["length_s"], ccfg["windows"]["hop_s"], ccfg["sampling"]["min_frames"])
        for v, s_ in seqs.items():
            s_.x["classical"] = cf[v]
        head_name = f"{a.head}_cf"
        print(f"early fusion: {len(cols)} classical features attached to {len(cf)} clips")
    # FakeParts: training splices (MD-7) unless --no-splices; GenVideo: none (§15 M2, training.genvideo_splices)
    splices = not a.no_splices and (a.dataset == "fakeparts" or mcfg["training"]["genvideo_splices"] != "none")
    hashes = {"modern_config": config_hash(mcfg), "classical_config": c_hash(ccfg)}
    for g, tr, va, te in splits_for(d, a.split):
        if a.folds and g not in a.folds:
            continue
        for seed in a.seeds:
            od = Path(a.out) / a.dataset / a.encoder.replace("/", "__") / a.variant / head_name / g.replace("/", "__") / f"seed{seed}"
            if (od / "metrics.json").exists():
                print("done:", od)
                continue
            od.mkdir(parents=True, exist_ok=True)
            print(f"== {a.dataset} {a.head} fold {g} seed {seed}: train {len(tr)} val {len(va)} test {len(te)}")
            model, norm, hist = train_fold(seqs, tr.video_id, va.video_id, a.head, mcfg["heads"], mcfg["training"],
                                           f_star, wcfg, info, seed, a.device, splices=splices,
                                           max_epochs=a.max_epochs, patience=a.patience)
            m, (wva, cva, wte, cte), _, thr, ops = evaluate_fold(model, norm, seqs, va.video_id, te.video_id, info, wcfg, a.device, alpha, g)
            hist.to_csv(od / "history.csv", index=False)
            wte.to_parquet(od / "windows.parquet")
            cte.to_parquet(od / "clips.parquet")
            wva.to_parquet(od / "windows_val.parquet")                  # for late fusion (fit on validation only)
            cva.to_parquet(od / "clips_val.parquet")
            ops.to_csv(od / "operating_points.csv", index=False)
            torch.save({"head": a.head, "fusion": a.fusion, "init": model.init_kwargs, "state": {k: v.cpu() for k, v in model.state_dict().items()},
                        "norm": norm.stats, "thr_win": m["thr_win"], "encoder": a.encoder, "variant": a.variant,
                        "dataset": a.dataset, "fold": g, "seed": seed}, od / "model.pt")
            (od / "metrics.json").write_text(json.dumps({**m, "threshold": thr, "fold": g, "seed": seed, "head": head_name,
                                                         "best_epoch": int(hist.val_auroc.idxmax()), **hashes}, indent=1))
            print("  ->", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()})


if __name__ == "__main__":
    main()
