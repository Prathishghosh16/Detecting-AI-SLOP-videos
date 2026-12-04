#!/usr/bin/env python
"""Localisation on the 500 FakeParts splices (S1-S4) and the 600 Cosmos clips, T11 protocol, with frame P/R/F1.

    python modern/scripts/localise.py classical                          # saved 55-feature SVM (T10 model)
    python modern/scripts/localise.py modern --run DIR --emb DIR          # a modern model saved by train_fold.py
                                                                          #   (standard FakeParts split)
Writes <out>/localisation_metrics.csv and choices.json (out = classical/results/t11_prf or the run dir).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import modern                                    # noqa: F401
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
C_ROOT = ROOT / "classical"


def gt_splice(vid):
    rec = json.loads((C_ROOT / "data/splices" / f"{vid}.json").read_text())
    return rec, [list(x) for x in rec["fake_intervals_s"]], sorted({round(s["out_start_s"], 4) for s in rec["segments"]} - {0.0})


def classical_clips():
    import joblib
    from classical.models.pipelines import score
    b = joblib.load(C_ROOT / "data/models/svm55_fakeparts.joblib")
    M, FS = b["models"], b["features"]

    def wscore(df):
        s = pd.Series(np.nan, index=df.index)
        full = df.has_second_order.values
        if full.any():
            s[full] = score(M["full"], df.loc[full, FS["full"]].values.astype(float))
        if (~full).any():
            s[~full] = score(M["reduced"], df.loc[~full, FS["reduced"]].values.astype(float))
        return s
    clips = []
    spl = pd.read_parquet(C_ROOT / "data/features/windows_splices.parquet")
    spl = spl.assign(s=wscore(spl))
    for vid, d in spl.groupby("video_id"):
        rec, gt, bounds = gt_splice(vid)
        d = d.sort_values("window_idx")
        clips.append({"id": vid, "type": rec["type"], "partition": rec["partition"], "duration": rec["duration_s"],
                      "starts": d.window_start_in_video.values, "scores": d.s.values, "gt": gt, "bounds": bounds})
    cos = pd.read_parquet(C_ROOT / "data/features/windows_main.parquet")
    cos = cos[cos.role.isin(["cosmos_val", "cosmos_test"])]
    cos = cos.assign(s=wscore(cos))
    for vid, d in cos.groupby("video_id"):
        d = d.sort_values("window_idx")
        bnd, dur = 40 / float(d.native_fps.iloc[0]), float(d.duration_s.iloc[0])
        clips.append({"id": vid, "type": "Cosmos", "partition": d.partition.iloc[0], "duration": dur,
                      "starts": d.window_start_in_video.values, "scores": d.s.values, "gt": [[bnd, dur]], "bounds": [bnd]})
    return pd.DataFrame(clips), float(b["thr_win"])


def modern_clips(run: Path, emb_root: Path):
    import torch
    from classical.config import load_config as load_classical
    from modern.data import sequences as S
    from modern.data.eval_splices import assemble, load_recipes
    from modern.models.heads import HEADS
    from modern.train.loop import Normalizer, predict
    ck = torch.load(run / "model.pt", weights_only=False)
    ccfg = load_classical()
    wl, hop, mf = ccfg["windows"]["length_s"], ccfg["windows"]["hop_s"], ccfg["sampling"]["min_frames"]
    info = pd.read_parquet(ROOT / "modern/data/clip_info.parquet").set_index("video_id")
    recs = load_recipes(C_ROOT / "data/splices")
    part_ids = {s["video_id"] for r in recs for s in r["segments"]}
    cos_ids = set(info[info.role.isin(["cosmos_val", "cosmos_test"])].index)
    emb = S.load_embeddings(emb_root, ck["encoder"], ck["variant"], ids=part_ids | cos_ids,
                            sketch_cache=ROOT / "modern/data/cache" / f"{ck['encoder'].replace('/', '__')}_{ck['variant']}_loc_sketch.npy")
    model = HEADS[ck["head"]](**ck["init"])
    model.load_state_dict(ck["state"])
    norm = Normalizer.__new__(Normalizer)
    norm.stats = ck["norm"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device)
    ok = [r for r in recs if all(sg["video_id"] in emb for sg in r["segments"])]
    print(f"splices with all parts embedded: {len(ok)}/{len(recs)}; Cosmos clips: {len(cos_ids & set(emb))}/{len(cos_ids)}")
    recs = ok
    seqs = [assemble(r, emb) for r in recs]
    for v in sorted(cos_ids & set(emb)):
        c = emb[v]
        seqs.append(S.Seq(v, c["t"], {k: c[k] for k in c if k not in ("t", "native_index")}, np.zeros(len(c["t"]), np.int8),
                          {"kind": "Cosmos", "partition": info.loc[v, "partition"]}))
    if ck.get("fusion") == "early":                                    # Rung 3: attach the classical 43 features
        from modern.data.classical_feats import leak_free_columns, step_features
        cols = leak_free_columns()                                       # real windows of the spliced / Cosmos video
        W = pd.concat([pd.read_parquet(C_ROOT / "data/features/windows_splices.parquet", columns=["video_id", "window_idx"] + cols),
                       pd.read_parquet(C_ROOT / "data/features/windows_main.parquet", columns=["video_id", "window_idx", "role"] + cols)
                       .query("role in ['cosmos_val', 'cosmos_test']").drop(columns="role")])
        bad = 0
        for s in seqs:
            try:
                s.x["classical"] = step_features(W[W.video_id == s.id], {s.id: s.t}, cols, wl, hop, mf)[s.id]
            except ValueError:                                           # window grid differs: leave missing (as dropout)
                s.x["classical"] = np.full((len(s.t), len(cols)), np.nan, np.float32)
                bad += 1
        print(f"early fusion: classical features attached; {bad}/{len(seqs)} clips with a different window grid -> missing")
    scores = predict(model, seqs, norm, device)
    clips, rec_by = [], {r["splice_id"]: r for r in recs}
    for s in seqs:
        w = S.steps_to_windows(s.t, scores[s.id], wl, hop, mf)
        if s.id in rec_by:
            rec, gt, bounds = gt_splice(s.id)
            clips.append({"id": s.id, "type": rec["type"], "partition": rec["partition"], "duration": rec["duration_s"],
                          "starts": w.window_start.values, "scores": w.score.values, "gt": gt, "bounds": bounds})
        else:
            r = info.loc[s.id]
            bnd, dur = 40 / float(r.native_fps), float(r.duration_s)
            clips.append({"id": s.id, "type": "Cosmos", "partition": r.partition.replace("cosmos_", ""), "duration": dur,
                          "starts": w.window_start.values, "scores": w.score.values, "gt": [[bnd, dur]], "bounds": [bnd]})
    return pd.DataFrame(clips), float(ck["thr_win"])


def save_predictions(C, choice, out, label):
    """Per test clip: true fake intervals and the PREDICTED fake intervals (seconds) for every method / threshold,
    plus example timelines (one clip per type, threshold method, tuned tau)."""
    from modern.eval.localise import run
    rows = []
    test = C[C.partition == "test"]
    for _, c in test.iterrows():
        r = {"clip": c["id"], "type": c["type"], "duration_s": round(float(c["duration"]), 2),
             "true_fake_s": json.dumps([[round(a, 2), round(b, 2)] for a, b in c["gt"]]),
             "cuts_s": json.dumps([round(b, 2) for b in c["bounds"]])}
        for m, d in choice.items():
            for v, (tau, k) in d.items():
                _, pred, conf = run(c, m, tau, k)
                r[f"pred_{m}_{v}"] = json.dumps([[round(a, 2), round(b, 2)] for a, b, _ in conf])
        rows.append(r)
    pd.DataFrame(rows).to_csv(out / "predicted_intervals.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from classical.models.localize import threshold_localise, timeline
    tau_t, k_t = choice["threshold"]["tuned"]
    types = [t for t in ("S1", "S2", "S3", "S4", "Cosmos") if t in set(test.type)]
    fig, axes = plt.subplots(len(types), 1, figsize=(9, 2.0 * len(types)), constrained_layout=True)
    for ax, typ in zip(np.atleast_1d(axes), types):
        c = test[test.type == typ].sort_values("id").iloc[0]
        t, sc = timeline(c["starts"], c["scores"], c["duration"])
        pred, sm = threshold_localise(t, sc, tau_t, smooth_s=k_t)
        for a_, b_ in c["gt"]:
            ax.axvspan(a_, b_, color="#d2512b", alpha=0.18, lw=0, label="true fake")
        for a_, b_ in pred:
            ax.axvspan(a_, b_, ymin=0, ymax=0.08, color="#2b5fd9", alpha=0.9, lw=0, label="predicted fake")
        for b_ in c["bounds"]:
            ax.axvline(b_, color="#555", lw=0.8, ls=":", label="cut / boundary")
        ax.plot(t, sm, color="#2b5fd9", lw=1.5, label="window score (smoothed)")
        ax.axhline(tau_t, color="#555", lw=1, ls="--", label="threshold (tuned on val)")
        ax.set_title(f"{label} — {typ}: {c['id']}", fontsize=9, loc="left")
        ax.set_xlim(0, c["duration"])
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    u = dict(zip(l, h))
    np.atleast_1d(axes)[0].legend(u.values(), u.keys(), fontsize=7, ncol=3, frameon=False, loc="upper left")
    fig.savefig(out / "timelines.png", dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pipeline", choices=["classical", "modern"])
    ap.add_argument("--run")
    ap.add_argument("--emb")
    a = ap.parse_args()
    from modern.eval.localise import localisation_table
    if a.pipeline == "classical":
        C, tau = classical_clips()
        out = C_ROOT / "results/t11_prf"
    else:
        C, tau = modern_clips(Path(a.run), Path(a.emb))
        out = Path(a.run)
    if C.empty or not {"val", "test"} <= set(C.partition):
        raise SystemExit(f"not enough clips to localise (have {len(C)}); are the splice parts / Cosmos clips embedded?")
    out.mkdir(parents=True, exist_ok=True)
    R, choice = localisation_table(C, tau)
    R.to_csv(out / "localisation_metrics.csv", index=False)
    save_predictions(C, choice, out, a.pipeline)
    (out / "choices.json").write_text(json.dumps(choice, indent=1, default=float))
    cols = ["frame_precision", "frame_recall", "frame_f1", "frame_f1_no_boundary", "mean_iou", "seg_ap@0.5", "time_flagged", "n_clips"]
    for (m, v), d in R.groupby(["method", "tau"], sort=False):
        print(f"\n== {a.pipeline}: {m}, tau {v} = {d.tau_value.iloc[0]:.3f}, knob {d.knob.iloc[0]} ==")
        print(d.set_index("type")[cols].round(3).to_string())


if __name__ == "__main__":
    main()
