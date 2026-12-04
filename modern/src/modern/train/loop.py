"""Training / evaluation loop for one held-out fold (spec §6.2, §6.5, §8).

* Folds come from classical.eval.protocol.splits_for (MD-2): train = other generators' train fakes + train reals,
  val = other generators' val fakes + val reals, test = all fakes of g + test reals.
* Standardisation statistics are fitted on the TRAIN fold's uncut clips only.
* Loss: per-step BCE (mean over a sequence's steps, so every video counts equally) + clip-level BCE on the mean of
  the top-k step logits (spec §6.2, k = training.clip_aux_topk).
* Early stopping on validation clip AUROC (aggregation chosen as in the protocol); best epoch restored.
* Evaluation: full-length inference (M7), step scores -> classical window grid (mean, spec §8) -> the classical
  protocol's clip_table / choose_agg_and_threshold / metrics, unchanged.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from classical.eval.protocol import choose_agg_and_threshold, clip_table, metrics, operating_point_table
from modern.data import sequences as S
from modern.models.heads import HEADS

EXTRA = ("patch_spread", "patch_dev", "patch_temporal")
FIELDS_IN = ("cls", "grid") + EXTRA
P_DROP_CLASSICAL = 0.2                                                    # Rung 3 feature dropout


def seed_all(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


class Normalizer:
    """Per-dimension mean/std from training steps; log1p for the non-negative statistics; NaN -> 0 after scaling."""
    def __init__(self, seqs: list[S.Seq]):
        def cat(k):
            return np.concatenate([self._raw(s.x[k], k) for s in seqs]).reshape(-1, *seqs[0].x[k].shape[1:])
        self.stats = {}
        self.keys = ("cls", "grid") + EXTRA + (("classical",) if "classical" in seqs[0].x else ())
        for k in self.keys:
            a = cat(k).astype(np.float64)
            self.stats[k] = (np.nanmean(a, 0).astype(np.float32), (np.nanstd(a, 0) + 1e-6).astype(np.float32))

    @staticmethod
    def _raw(a, k):
        a = a.astype(np.float32)
        return np.log1p(np.maximum(a, 0)) if k in ("patch_dev", "patch_temporal") else a

    def __call__(self, batch: dict) -> dict:
        out = {}
        for k in getattr(self, "keys", tuple(self.stats)):
            mu, sd = self.stats[k]
            out[k] = np.nan_to_num((self._raw(batch[k], k) - mu) / sd, nan=0.0)
        return out


def to_inputs(col: dict, norm: Normalizer, device, rng=None, p_drop_classical: float = 0.0):
    z = norm(col)
    tokens = np.concatenate([z["cls"][:, :, None], z["grid"]], 2)
    if "classical" in z and rng is not None and p_drop_classical > 0:      # feature dropout (Rung 3, training only)
        z["classical"] = z["classical"] * (rng.random(len(z["classical"])) >= p_drop_classical)[:, None, None]
    extra = np.concatenate([z[k] for k in EXTRA + (("classical",) if "classical" in z else ())], -1)
    m = torch.from_numpy(col["mask"]).to(device)
    return torch.from_numpy(tokens).to(device), torch.from_numpy(extra).to(device), m


def loss_fn(logits, y, mask, topk: int = 2, w_clip: float = 1.0):
    y, mask = y.float(), mask.float()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, y.clamp(min=0), reduction="none")
    step = ((bce * mask).sum(1) / mask.sum(1)).mean()
    neg = torch.finfo(logits.dtype).min
    k = min(topk, logits.shape[1])
    clip_logit = torch.where(mask.bool(), logits, torch.full_like(logits, neg)).topk(k, 1).values
    clip_logit = clip_logit.masked_fill(clip_logit == neg, 0).mean(1)
    clip_y = ((y * mask).amax(1) > 0).float()
    return step + w_clip * torch.nn.functional.binary_cross_entropy_with_logits(clip_logit, clip_y)


@torch.inference_mode()
def predict(model, seqs: list[S.Seq], norm, device, batch: int = 64) -> dict[str, np.ndarray]:
    model.eval()
    out = {}
    for i in range(0, len(seqs), batch):
        b = seqs[i:i + batch]
        col = S.collate(b, fields=FIELDS_IN + (("classical",) if "classical" in b[0].x else ()))
        lo = model(*to_inputs(col, norm, device)).float().cpu().numpy()
        for j, s in enumerate(b):
            out[s.id] = lo[j, :len(s.t)]
    return out


def window_table(seqs: list[S.Seq], scores: dict, info: pd.DataFrame | None, wcfg: dict) -> pd.DataFrame:
    rows = []
    for s in seqs:
        w = S.steps_to_windows(s.t, scores[s.id], wcfg["length_s"], wcfg["hop_s"], wcfg["min_frames"])
        if w.empty:
            continue
        lab = [float(np.mean(s.y[idx]) >= 0.5) for _, idx in S.window_bounds(s.t, wcfg["length_s"], wcfg["hop_s"], wcfg["min_frames"])]
        w = w.assign(video_id=s.id, label=np.array(lab, int), s=w.score, has_second_order=True)
        if info is not None and s.id in info.index:
            r = info.loc[s.id]
            w = w.assign(label_clip=r.label_clip, generator_or_method=r.generator_or_method, partition=r.partition)
        else:
            w = w.assign(label_clip=s.meta.get("label_clip"), generator_or_method=s.meta.get("kind"),
                         partition=s.meta.get("partition"))
        rows.append(w)
    return pd.concat(rows, ignore_index=True)


def fast_val_auroc(seqs: list[S.Seq], scores: dict, wcfg: dict) -> tuple[float, str]:
    """Same result as clip_table(window_table(...)) + choose_agg_and_threshold + auc, without per-clip pandas:
    window score = mean of its steps (classical grid), clip score = mean / max / top-2 of windows, best validation
    AUROC among them (ties -> first of mean, max, top2, as max() in the protocol)."""
    from classical.eval.protocol import CLIP_AGGS, auc
    rows, ys = {k: [] for k in CLIP_AGGS}, []
    for s in seqs:
        b = S.window_bounds(s.t, wcfg["length_s"], wcfg["hop_s"], wcfg["min_frames"])
        if not b:
            continue
        w = np.array([scores[s.id][idx].mean() for _, idx in b])
        ws = np.sort(w)[::-1]
        rows["mean"].append(w.mean()); rows["max"].append(ws[0]); rows["top2"].append(ws[:2].mean())
        ys.append(int(s.meta["label_clip"] == "fake"))
    res = {k: auc(ys, rows[k]) for k in CLIP_AGGS}
    agg = max(CLIP_AGGS, key=lambda k: np.nan_to_num(res[k], nan=-1))
    return res[agg], agg


def train_fold(seqs: dict[str, S.Seq], tr_ids, va_ids, head: str, hcfg: dict, tcfg: dict, f_star: float,
               wcfg: dict, info: pd.DataFrame, seed: int, device: str, splices: bool = True,
               max_epochs: int = 40, patience: int = 8, batch: int = 32, log=print):
    seed_all(seed)
    rng = np.random.default_rng(seed)
    tr = [seqs[v] for v in tr_ids if v in seqs]
    va = [seqs[v] for v in va_ids if v in seqs]
    norm = Normalizer(tr)
    unc = {lab: [s for s in tr if s.meta["label_clip"] == lab] for lab in ("real", "fake")}
    pool = S.SplicePool(seqs, [s.id for s in tr], f_star) if splices else None
    d_in = tr[0].x["cls"].shape[1]
    n_tok = 1 + tr[0].x["grid"].shape[1]
    hp = dict(hcfg.get(head, {}))
    lr = hp.pop("lr", 1e-3)
    init = dict(d_in=d_in, n_tok=n_tok, d=hcfg["d_model"], dropout=hcfg["dropout"],
                n_classical=tr[0].x["classical"].shape[1] if "classical" in tr[0].x else 0, **hp)
    model = HEADS[head](**init).to(device)
    model.init_kwargs = init
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=hcfg["weight_decay"])
    steps_per_epoch = max(1, math.ceil(len(tr) / batch))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max_epochs * steps_per_epoch)
    best, best_state, bad, hist = -1.0, None, 0, []
    for ep in range(max_epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for it in range(steps_per_epoch):
            b = S.sample_batch(unc, pool, batch, rng, f_star, tcfg["uncut_fraction"], tag=f"s{seed}e{ep}b{it}")
            col = S.collate(b, fields=FIELDS_IN + (("classical",) if "classical" in b[0].x else ()))
            tok, ext, m = to_inputs(col, norm, device, rng, P_DROP_CLASSICAL)
            loss = loss_fn(model(tok, ext, m), torch.from_numpy(col["y"]).to(device), m, tcfg["clip_aux_topk"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        v, agg = fast_val_auroc(va, predict(model, va, norm, device), wcfg)   # == protocol path, no pandas
        hist.append({"epoch": ep, "loss": tot / steps_per_epoch, "val_auroc": v, "val_agg": agg, "s": time.time() - t0})
        log(f"  epoch {ep:2d} loss {tot / steps_per_epoch:.4f} val AUROC {v:.4f} ({agg}) {time.time() - t0:.1f}s")
        if np.nan_to_num(v, nan=-1) > best + 1e-4:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, norm, pd.DataFrame(hist)


def evaluate_fold(model, norm, seqs, va_ids, te_ids, info, wcfg, device, alpha: float, gen: str | None):
    va = [seqs[v] for v in va_ids if v in seqs]
    te = [seqs[v] for v in te_ids if v in seqs]
    wva = window_table(va, predict(model, va, norm, device), info, wcfg)
    wte = window_table(te, predict(model, te, norm, device), info, wcfg)
    cva = clip_table(wva)
    agg, thr = choose_agg_and_threshold(cva, alpha)
    cte = clip_table(wte)
    g = None if gen in (None, "ALL") else gen
    ops = operating_point_table(cva, cte, agg, wva, wte, g)              # M-1: P/R/F1 at 1 %, 5 % FPR, best F1 (val)
    thr_win = float(np.quantile(wva.loc[wva.label_clip == "real", "s"], 1 - alpha))   # for localisation (T11 rule)
    return {**metrics(wte, cte, agg, thr, g), "thr_win": thr_win, "agg": agg}, (wva, cva, wte, cte), cte, thr, ops
