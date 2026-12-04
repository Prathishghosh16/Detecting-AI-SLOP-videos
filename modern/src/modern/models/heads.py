"""Temporal heads (spec §6.1): Rung 0 per-step linear probe, Rung 1 TCN. All output one logit per step.

Input per step (after train-fold standardisation, see train.loop.Normalizer):
  tokens  [B, T, 1 + g*g, D]   CLS + grid cells
  extra   [B, T, D + 5]        patch_spread, patch_dev (2), patch_temporal (3)
Token handling (M4): one shared projection per token, then mean + max over tokens, plus a learned cell embedding so
the head knows which cell a token came from.
"""
from __future__ import annotations

import torch
from torch import nn


class StepEncoder(nn.Module):
    def __init__(self, d_in: int, n_tok: int, d: int = 128, dropout: float = 0.2, n_classical: int = 0):
        super().__init__()
        self.tok = nn.Linear(d_in, d)
        self.cell = nn.Parameter(torch.zeros(n_tok, d))
        self.pool = nn.Linear(2 * d, d)
        self.extra = nn.Linear(d_in + 5 + n_classical, d)        # + classical window features (Rung 3)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, tokens, extra):
        h = torch.relu(self.tok(tokens) + self.cell)                          # [B, T, K, d]
        h = self.pool(torch.cat([h.mean(2), h.amax(2)], -1)) + self.extra(extra)
        return self.drop(self.norm(h))                                      # [B, T, d]


class LinearProbe(nn.Module):
    """Rung 0: logistic regression per step on [CLS, mean of grid cells, extra] — no temporal context."""
    def __init__(self, d_in: int, n_tok: int, n_classical: int = 0, **_):
        super().__init__()
        self.lin = nn.Linear(3 * d_in + 5 + n_classical, 1)

    def forward(self, tokens, extra, mask=None):
        x = torch.cat([tokens[:, :, 0], tokens[:, :, 1:].mean(2), extra], -1)
        return self.lin(x).squeeze(-1)


class TCN(nn.Module):
    """Rung 1: residual dilated 1-D convolutions over steps (non-causal: localisation may use both sides)."""
    def __init__(self, d_in: int, n_tok: int, d: int = 128, kernel: int = 3, dilations=(1, 2, 4, 8),
                 dropout: float = 0.2, n_classical: int = 0, **_):
        super().__init__()
        self.enc = StepEncoder(d_in, n_tok, d, dropout, n_classical)
        self.convs = nn.ModuleList([nn.Conv1d(d, d, kernel, dilation=k, padding=k * (kernel - 1) // 2) for k in dilations])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in dilations])
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(d, 1)

    def forward(self, tokens, extra, mask=None):
        h = self.enc(tokens, extra)
        m = mask.unsqueeze(-1).float() if mask is not None else 1.0
        for conv, norm in zip(self.convs, self.norms):
            h = h * m                                                        # padding never leaks into real steps
            h = norm(h + self.drop(torch.nn.functional.gelu(conv(h.transpose(1, 2)).transpose(1, 2))))
        return self.out(h).squeeze(-1)


class RelAttnLayer(nn.Module):
    """Pre-norm transformer layer whose attention is biased by -slope_h * |i - j| (symmetric ALiBi): only distances
    between steps matter, never absolute positions (M7)."""
    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(dropout)
        self.register_buffer("slopes", torch.tensor([2.0 ** (-8.0 * (i + 1) / heads) for i in range(heads)]))

    def forward(self, h, mask):
        B, T, d = h.shape
        q, k, v = self.qkv(self.n1(h)).view(B, T, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        pos = torch.arange(T, device=h.device, dtype=h.dtype)
        bias = -self.slopes.view(1, -1, 1, 1) * (pos.view(1, 1, -1, 1) - pos.view(1, 1, 1, -1)).abs()
        if mask is not None:
            bias = bias.masked_fill(~mask.view(B, 1, 1, T), float("-inf"))
        a = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias,
                                                             dropout_p=self.drop.p if self.training else 0.0)
        h = h + self.drop(self.o(a.transpose(1, 2).reshape(B, T, d)))
        return h + self.drop(self.ff(self.n2(h)))


class Transformer(nn.Module):
    """Rung 2: StepEncoder -> relative-position transformer layers -> per-step logit."""
    def __init__(self, d_in: int, n_tok: int, d: int = 128, layers: int = 2, heads: int = 4, dropout: float = 0.2,
                 n_classical: int = 0, **_):
        super().__init__()
        self.enc = StepEncoder(d_in, n_tok, d, dropout, n_classical)
        self.layers = nn.ModuleList([RelAttnLayer(d, heads, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, 1)

    def forward(self, tokens, extra, mask=None):
        h = self.enc(tokens, extra)
        for layer in self.layers:
            h = layer(h, mask)
        return self.out(self.norm(h)).squeeze(-1)


HEADS = {"probe": LinearProbe, "tcn": TCN, "transformer": Transformer}
