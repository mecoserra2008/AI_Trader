"""MODX stage-3 sequence architectures (registered H-MODX-71..74, research/hypotheses_pending/MODX_S3.yaml).

Every network maps x (B, W, C) -> (B, H) with H = 3 (Student-t head: mu, raw sigma, raw nu) or 1 (Huber mu / focal
logit). All are small (< 50k parameters) and CPU-friendly.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class LastRNN(nn.Module):
    def __init__(self, C, H, kind="lstm", hidden=32, dropout=0.1):
        super().__init__()
        self.rnn = (nn.LSTM if kind == "lstm" else nn.GRU)(C, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, H)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(self.drop(out[:, -1]))


class TCN(nn.Module):
    """Causal residual dilated conv blocks; dilations 1, 2, 4, ... until the receptive field >= W."""

    def __init__(self, C, H, W, ch=16, k=3, dropout=0.1):
        super().__init__()
        n, rf = 0, 1
        while rf < W:
            rf += (k - 1) * 2 ** n
            n += 1
        self.inp = nn.Conv1d(C, ch, 1)
        self.blocks = nn.ModuleList()
        self.pads = []
        for i in range(n):
            d = 2 ** i
            self.blocks.append(nn.Conv1d(ch, ch, k, dilation=d))
            self.pads.append((k - 1) * d)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(ch, H)
        self.n_blocks = n

    def forward(self, x):
        h = self.inp(x.transpose(1, 2))
        for conv, p in zip(self.blocks, self.pads):
            h = h + torch.relu(conv(nn.functional.pad(h, (p, 0))))
        return self.head(self.drop(h[:, :, -1]))


class EncLayer(nn.Module):
    """Post-norm transformer encoder layer (as nn.TransformerEncoderLayer, ReLU FF) using
    F.scaled_dot_product_attention, which has a memory-efficient CPU kernel (W 336 fits the RAM cap)."""

    def __init__(self, d, heads, ff, dropout):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.p = dropout

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).reshape(B, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = nn.functional.scaled_dot_product_attention(q, k, v)          # no attention dropout: keeps the fused CPU kernel
        x = self.n1(x + self.drop(self.o(a.transpose(1, 2).reshape(B, T, d))))
        return self.n2(x + self.drop(self.ff(x)))


class TRF(nn.Module):
    def __init__(self, C, H, W, d=16, heads=2, layers=2, ff=32, dropout=0.1):
        super().__init__()
        self.emb = nn.Linear(C, d)
        self.pos = nn.Parameter(torch.zeros(1, W, d))
        nn.init.normal_(self.pos, std=0.02)
        self.enc = nn.Sequential(*[EncLayer(d, heads, ff, dropout) for _ in range(layers)])
        self.head = nn.Linear(d, H)

    def forward(self, x):
        h = self.enc(self.emb(x) + self.pos[:, -x.shape[1]:])
        return self.head(h[:, -1])


class DLinear(nn.Module):
    def __init__(self, C, H, W):
        super().__init__()
        k = max(3, W // 4)
        k += 1 - k % 2
        self.k = k
        self.lt = nn.Linear(W, 1)
        self.ls = nn.Linear(W, 1)
        self.mix = nn.Linear(C, H)

    def forward(self, x):
        xt = x.transpose(1, 2)                                     # (B, C, W)
        pad = self.k // 2
        tr = nn.functional.avg_pool1d(nn.functional.pad(xt, (pad, pad), mode="replicate"), self.k, stride=1)
        out = self.lt(tr).squeeze(-1) + self.ls(xt - tr).squeeze(-1)  # (B, C)
        return self.mix(out)


class NLinear(nn.Module):
    def __init__(self, C, H, W):
        super().__init__()
        self.lin = nn.Linear(W, 1)
        self.mix = nn.Linear(2 * C, H)

    def forward(self, x):
        last = x[:, -1:, :]
        out = self.lin((x - last).transpose(1, 2)).squeeze(-1)    # (B, C)
        return self.mix(torch.cat([out, last.squeeze(1)], 1))


class PatchTST(nn.Module):
    def __init__(self, C, H, W, patch=8, stride=4, d=16, heads=2, dropout=0.1):
        super().__init__()
        self.patch, self.stride = patch, stride
        self.n = (max(W, patch) - patch) // stride + 1
        self.emb = nn.Linear(patch, d)
        self.pos = nn.Parameter(torch.zeros(1, self.n, d))
        nn.init.normal_(self.pos, std=0.02)
        self.enc = nn.Sequential(EncLayer(d, heads, 2 * d, dropout))
        self.flat = nn.Linear(self.n * d, 8)
        self.head = nn.Linear(8 * C, H)
        self.C = C

    def forward(self, x):
        B, W, C = x.shape
        xt = x.transpose(1, 2).reshape(B * C, W)
        if W < self.patch:
            xt = nn.functional.pad(xt, (self.patch - W, 0))
        p = xt.unfold(1, self.patch, self.stride)[:, : self.n]    # (B*C, n, patch)
        h = self.enc(self.emb(p) + self.pos)
        z = torch.relu(self.flat(h.reshape(B * C, -1))).reshape(B, C * 8)
        return self.head(z)


class NBeats(nn.Module):
    def __init__(self, C, H, W, width=64, blocks=2):
        super().__init__()
        n = W * C
        self.blocks = nn.ModuleList([nn.Sequential(nn.Linear(n, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU()) for _ in range(blocks)])
        self.back = nn.ModuleList([nn.Linear(width, n) for _ in range(blocks)])
        self.fore = nn.ModuleList([nn.Linear(width, H) for _ in range(blocks)])

    def forward(self, x):
        r = x.reshape(x.shape[0], -1)
        out = 0
        for b, bk, fc in zip(self.blocks, self.back, self.fore):
            h = b(r)
            r = r - bk(h)
            out = out + fc(h)
        return out


def make(arch: str, C: int, H: int, W: int) -> nn.Module:
    if arch == "LSTM":
        return LastRNN(C, H, "lstm")
    if arch == "GRU":
        return LastRNN(C, H, "gru")
    if arch == "TCN":
        return TCN(C, H, W)
    if arch == "TRF":
        return TRF(C, H, W)
    if arch == "DLINEAR":
        return DLinear(C, H, W)
    if arch == "NLINEAR":
        return NLinear(C, H, W)
    if arch == "PATCHTST":
        return PatchTST(C, H, W)
    if arch == "NBEATS":
        return NBeats(C, H, W)
    raise KeyError(arch)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


# ---------------------------------------------------------------------------------------------------- losses
def t_nll(out, y):
    mu = out[:, 0]
    sig = nn.functional.softplus(out[:, 1]) + 1e-3
    nu = 2.1 + nn.functional.softplus(out[:, 2])
    x = (y - mu) / sig
    ll = (torch.lgamma((nu + 1) / 2) - torch.lgamma(nu / 2) - 0.5 * torch.log(nu * math.pi) - torch.log(sig)
          - (nu + 1) / 2 * torch.log1p(x * x / nu))
    return -ll.mean()


def huber(out, y, delta=1.345):
    return nn.functional.huber_loss(out[:, 0], y, delta=delta)


def focal(out, y, gamma=2.0):
    s = (y > 0).float()
    logit = out[:, 0]
    p = torch.sigmoid(logit)
    bce = nn.functional.binary_cross_entropy_with_logits(logit, s, reduction="none")
    pt = torch.where(s > 0.5, p, 1 - p)
    return ((1 - pt) ** gamma * bce).mean()


LOSSES = {"tnll": (t_nll, 3), "huber": (huber, 1), "focal": (focal, 1)}
