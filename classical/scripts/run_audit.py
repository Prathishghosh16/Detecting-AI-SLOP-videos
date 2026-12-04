#!/usr/bin/env python
"""T1 audit over ONE unified sample of GenVideo + FakeParts.

    python scripts/run_audit.py --plan-only   # build the sample, print sizes, download nothing
    python scripts/run_audit.py               # fetch -> ffprobe + decode stats + thumbnail -> delete

Outputs (single dataset, `dataset` column distinguishes sources):
  data/audit/sample.csv            the sampled videos with labels (before probing)
  data/audit/probe.jsonl           one line per probed video (append-only, resumable)
  data/audit/audit_manifest.parquet/.csv   sample ⨝ probe results
  data/audit/thumbs/<video_id>.jpg 96x96 middle-frame thumbnails (derived, small)
"""
from __future__ import annotations

import argparse
import json
import re
import logging
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import classical
from classical.config import config_hash, load_config
from classical.data.audit import decode_stats, ffprobe
from classical.data.download import FakePartsHub, GenVideoZip, check_disk, free_gb

ROOT = classical.PROJECT_ROOT
OUT = ROOT / "data" / "audit"
D3_FILELIST = ROOT.parent / "d3" / "data" / "modelscope_filelist.json"
# metadata.jsonl is stale at the pinned revision for 5 methods (old names/paths); the per-method
# manifests match the repo tree and cover all 85,115 videos, so they are the source of truth.
FP_MANIFESTS = ROOT / "data" / "fakeparts_meta" / "manifests"
log = logging.getLogger("audit")

VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".gif")
SHARED_GENS = ["Crafter", "Gen2", "HotShot", "Lavie", "ModelScope", "MoonValley", "MorphStudio", "Show_1"]


def safe_id(vid: str) -> str:
    return vid.replace("/", "__").replace(":", "__")


# ----------------------------------------------------------------------------- sampling
def genvideo_sample(cfg, rng, n_real, n_fake, n_shared) -> pd.DataFrame:
    files = json.loads(D3_FILELIST.read_text())["files"]
    rows = []
    for f in files:
        p = f["name"].split("/")
        if p[0] != "GenVideo-Val" or not f["name"].lower().endswith(VIDEO_EXTS):
            continue
        real = p[1] == "Real"
        gen = "MSRVTT" if real else p[2]
        stem = Path(p[-1]).stem
        m_ = re.search(r"(\d+)$", stem)          # trailing number only ("gen2_243" -> 243)
        digits = m_.group(1) if m_ else ""
        rows.append({"video_id": f"genvideo/{gen}/{stem}", "dataset": "genvideo",
                     "label_clip": "real" if real else "fake", "kind": "real" if real else "fake_full",
                     "generator_or_method": gen, "task": "real" if real else "t2v",
                     "source_file": f["name"], "file_bytes_listed": f["size"],
                     "prompt_idx": int(digits) if digits and gen != "WildScrape" else None})
    df = pd.DataFrame(rows).sort_values("video_id").reset_index(drop=True)
    # shared indices (present in all 8 generators with a common numbering) for the prompt-id check
    shared = sorted(rng.choice(np.arange(1, 627), size=n_shared, replace=False).tolist())
    picks = []
    for gen, g in df.groupby("generator_or_method", sort=True):
        if gen == "MSRVTT":
            sh = g[g.prompt_idx.isin(shared)]
            rest = g.drop(sh.index).sample(n_real - len(sh), random_state=cfg["seed"])
            part = pd.concat([sh.assign(sample_reason="shared_idx"), rest.assign(sample_reason="random")])
        elif gen in SHARED_GENS:
            sh = g[g.prompt_idx.isin(shared)]
            rest = g.drop(sh.index).sample(min(n_fake - len(sh), len(g) - len(sh)), random_state=cfg["seed"])
            part = pd.concat([sh.assign(sample_reason="shared_idx"), rest.assign(sample_reason="random")])
        else:
            part = g.sample(min(n_fake, len(g)), random_state=cfg["seed"]).assign(sample_reason="random")
        picks.append(part)
    return pd.concat(picks)


def fakeparts_sample(cfg, n_real, n_fake) -> pd.DataFrame:
    m = pd.concat([pd.read_json(f, lines=True) for f in sorted(FP_MANIFESTS.glob("*.jsonl"))],
                  ignore_index=True)

    def kind(r):
        if r.label == "real":
            return "real"
        if r.task in ("t2v", "it2v"):
            return "fake_full"
        if r.task == "extrapolation":
            return "fake_partial_natural"
        return "fake_edit"

    m["kind"] = m.apply(kind, axis=1)
    picks = []
    for (task, method), g in m.groupby(["task", "method"], sort=True):
        n = n_real if task == "real" else n_fake
        picks.append(g.sort_values("sample_id").sample(min(n, len(g)), random_state=cfg["seed"]))
    s = pd.concat(picks)
    return pd.DataFrame({
        "video_id": "fakeparts/" + s.sample_id.str.replace(":", "/", regex=False),
        "dataset": "fakeparts", "label_clip": s.label, "kind": s.kind,
        "generator_or_method": s.task + "/" + s.method, "task": s.task, "source_file": s.file_name,
        "file_bytes_listed": np.nan, "prompt_idx": None, "sample_reason": "random",
        "meta_fps": s.fps, "meta_duration_s": s.duration_seconds, "meta_frame_count": s.frame_count,
        "real_frames": s.real_frames.map(json.dumps), "fake_frames": s.fake_frames.map(json.dumps),
        "source_video": s.source_video, "pairing_status": s.pairing_status,
    })


def fill_fakeparts_sizes(df, repo_id, revision):
    from huggingface_hub import HfApi
    api = HfApi()
    paths = df.loc[df.dataset == "fakeparts", "source_file"].tolist()
    sizes = {}
    for i in range(0, len(paths), 200):
        for info in api.get_paths_info(repo_id, paths[i:i + 200], repo_type="dataset", revision=revision):
            sizes[info.path] = getattr(info, "size", None)
    mask = df.dataset == "fakeparts"
    df.loc[mask, "file_bytes_listed"] = df.loc[mask, "source_file"].map(sizes)
    return df


# ----------------------------------------------------------------------------- probing
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--n-real", type=int, default=200)
    ap.add_argument("--n-fake", type=int, default=30)
    ap.add_argument("--n-shared", type=int, default=15)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "thumbs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(OUT / "run.log")])
    cfg = load_config()
    chash = config_hash(cfg)
    fp = cfg["datasets"]["fakeparts"]

    sample_csv = OUT / "sample.csv"
    if sample_csv.exists():
        sample = pd.read_csv(sample_csv)
        log.info("reusing %s (%d videos)", sample_csv, len(sample))
    else:
        rng = np.random.default_rng(cfg["seed"])
        sample = pd.concat([genvideo_sample(cfg, rng, a.n_real, a.n_fake, a.n_shared),
                            fakeparts_sample(cfg, a.n_real, a.n_fake)], ignore_index=True)
        sample = fill_fakeparts_sizes(sample, fp["repo_id"], fp["revision"])
        sample = sample.sort_values("video_id").reset_index(drop=True)
        sample["config_hash"] = chash
        sample.to_csv(sample_csv, index=False, lineterminator="\n")
    summ = sample.groupby(["dataset", "label_clip"]).agg(n=("video_id", "size"),
                                                         GB=("file_bytes_listed", lambda s: s.sum() / 1e9))
    log.info("sample:\n%s\ntotal %d videos, %.2f GB to stream (each deleted after probing)",
             summ.round(2).to_string(), len(sample), sample.file_bytes_listed.sum() / 1e9)
    if a.plan_only:
        return

    probe_path = OUT / "probe.jsonl"
    done = set()
    if probe_path.exists():
        done = {json.loads(l)["video_id"] for l in probe_path.read_text().splitlines() if l.strip()}
    todo = sample[~sample.video_id.isin(done)]
    log.info("%d done, %d todo, free disk %.1f GB", len(done), len(todo), free_gb(OUT))

    scratch = OUT / "_scratch"
    shutil.rmtree(scratch, ignore_errors=True)   # leftovers from a crash: raw videos only
    scratch.mkdir()
    gv = threading.local()
    fph = FakePartsHub(fp["repo_id"], fp["revision"])
    lock = threading.Lock()

    def work(r) -> dict:
        res = {"video_id": r.video_id, "probe_ok": False, "config_hash": chash}
        d = Path(tempfile.mkdtemp(dir=scratch))
        t0 = time.time()
        try:
            check_disk(d, cfg)
            if r.dataset == "genvideo":
                if not hasattr(gv, "z"):
                    gv.z = GenVideoZip(cfg["datasets"]["genvideo"]["url"])
                path = gv.z.fetch(r.source_file, d)
            else:
                path = fph.fetch(r.source_file, d)
            res["fetch_s"] = round(time.time() - t0, 2)
            res.update(ffprobe(path))
            res.update(decode_stats(path, max_seconds=cfg["sampling"]["max_seconds"],
                                    thumb_out=OUT / "thumbs" / f"{safe_id(r.video_id)}.jpg",
                                    duration_hint=res.get("duration_s")))
            res["probe_ok"] = True
        except Exception as e:
            res["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        finally:
            shutil.rmtree(d, ignore_errors=True)        # the raw video never outlives this call
        return res

    n_ok = n_fail = 0
    t_start = time.time()
    with ThreadPoolExecutor(a.workers) as pool, open(probe_path, "a") as fh:
        futs = [pool.submit(work, r) for r in todo.itertuples()]
        for i, f in enumerate(as_completed(futs), 1):
            res = f.result()
            with lock:
                fh.write(json.dumps(res) + "\n")
                fh.flush()
            n_ok += res["probe_ok"]
            n_fail += not res["probe_ok"]
            if i % 50 == 0 or i == len(futs):
                log.info("%d/%d (ok %d, fail %d) %.2f vid/s, free %.1f GB", i, len(futs), n_ok, n_fail,
                         i / (time.time() - t_start), free_gb(OUT))
    scratch.rmdir()

    probe = pd.read_json(probe_path, lines=True).drop_duplicates("video_id", keep="last")
    man = sample.merge(probe.drop(columns=["config_hash"]), on="video_id", how="left")
    man.to_parquet(OUT / "audit_manifest.parquet", index=False)
    man.to_csv(OUT / "audit_manifest.csv", index=False, lineterminator="\n")
    log.info("wrote audit_manifest: %d rows, %d probed ok", len(man), int(man.probe_ok.fillna(False).sum()))


if __name__ == "__main__":
    main()
