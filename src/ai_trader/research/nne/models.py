"""NNE architectures (pure PyTorch, CPU, no custom kernels). Every model maps a batch dict to a dict:

    batch: x (n, F) standardised row features [always]; seq (n, L, Fs) past window of per-hour features [sequence models];
           fut (n, 24, Fs) future window [JEPA pre-training only, inside training folds]; ext (n, E) or (n, Te, E) external
           embedding (pre-trained "brain B"); reg (n, R) regime gate inputs (v0 cell one-hot, vol state, weekend).
    out:   q (n, 3, 7) non-crossing quantiles of z_1, z_4, z_24 [quantile models]; z (n, d) latent; aux (scalar) auxiliary
           loss (KL, VICReg, load balance); q_members (n, k, 3, 7) for ensembles.

The quantile head is NNX's (q50 + softplus increments; nnx.raw_from_quantiles inverse; bias at the training quantiles).
"""

from __future__ import annotations

import math

import numpy as np

from ai_trader.ml import nnx as nx

NH, NQ = nx.NH, nx.NQ


def _t():
    return nx._torch()


torch = _t()
nn = torch.nn
F = torch.nn.functional


def q_from_raw(o):
    sp = F.softplus
    q50 = o[..., 3]
    q75 = q50 + sp(o[..., 4])
    q90 = q75 + sp(o[..., 5])
    q95 = q90 + sp(o[..., 6])
    q25 = q50 - sp(o[..., 2])
    q10 = q25 - sp(o[..., 1])
    q05 = q10 - sp(o[..., 0])
    return torch.stack([q05, q10, q25, q50, q75, q90, q95], dim=-1)


def head_bias_from(Y: np.ndarray) -> np.ndarray:
    """Raw head bias (21,) that reproduces the unconditional training quantiles of Y (n, 3)."""
    b = np.zeros((NH, NQ))
    for k in range(NH):
        y = Y[:, k][np.isfinite(Y[:, k])]
        qs = np.quantile(y, nx.TAUS) if len(y) else np.linspace(-1.6, 1.6, NQ)
        b[k] = nx.raw_from_quantiles(qs[None, :])[0]
    return b.reshape(-1)


class QHead(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.lin = nn.Linear(d, NH * NQ)
        with torch.no_grad():
            self.lin.weight.mul_(0.1)

    def raw(self, h):
        return self.lin(h).view(-1, NH, NQ)

    def forward(self, h):
        return q_from_raw(self.raw(h))

    def init_bias(self, Y: np.ndarray) -> None:
        with torch.no_grad():
            self.lin.bias.copy_(torch.as_tensor(head_bias_from(Y), dtype=torch.float32))


def mlp(dims: list[int], act=nn.ReLU, last_act: bool = True) -> nn.Sequential:
    layers: list = []
    for i, (a, b) in enumerate(zip(dims[:-1], dims[1:], strict=True)):
        layers.append(nn.Linear(a, b))
        if last_act or i < len(dims) - 2:
            layers.append(act())
    return nn.Sequential(*layers)


# ------------------------------------------------------------------ row models


class MLPQ(nn.Module):
    """NNX-Q: per-row MLP (ReLU) -> 21 quantile outputs. `trunk` returns the last hidden layer (the latent)."""

    def __init__(self, n_in: int, hidden=(64, 32)) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(a, b) for a, b in zip([n_in, *hidden][:-1], hidden, strict=True)])
        self.head = QHead(hidden[-1])
        self.d = hidden[-1]

    def hidden_acts(self, x, ablate: dict | None = None) -> list:
        acts, h = [], x
        for k, lin in enumerate(self.layers):
            h = torch.relu(lin(h))
            if ablate and k in ablate:
                idx, val = ablate[k]
                h = h.clone()
                h[:, idx] = val
            acts.append(h)
        return acts

    def trunk(self, x, ablate=None):
        return self.hidden_acts(x, ablate)[-1]

    def forward(self, b: dict, ablate=None) -> dict:
        z = self.trunk(b["x"], ablate)
        return {"q": self.head(z), "z": z}


class LinQ(nn.Module):
    """Linear quantile model on the same inputs (B2): sorted within each horizon."""

    def __init__(self, n_in: int) -> None:
        super().__init__()
        self.head = nn.Linear(n_in, NH * NQ)
        with torch.no_grad():
            self.head.weight.mul_(0.1)

    def init_bias(self, Y: np.ndarray) -> None:
        b = np.stack([np.quantile(Y[:, k][np.isfinite(Y[:, k])], nx.TAUS) for k in range(NH)])
        with torch.no_grad():
            self.head.bias.copy_(torch.as_tensor(b.reshape(-1), dtype=torch.float32))

    def forward(self, b: dict) -> dict:
        return {"q": torch.sort(self.head(b["x"]).view(-1, NH, NQ), dim=-1).values}


class VIBQ(nn.Module):
    """Variational information bottleneck (Alemi et al. 2017): encoder -> N(mu, diag sigma^2) latent of size d_z -> head.
    aux = beta * mean KL(q(z|x) || N(0, I)); the mean of q is used at evaluation."""

    def __init__(self, n_in: int, hidden=(64, 32), d_z: int = 16, beta: float = 1e-3) -> None:
        super().__init__()
        self.enc = mlp([n_in, *hidden])
        self.mu = nn.Linear(hidden[-1], d_z)
        self.logvar = nn.Linear(hidden[-1], d_z)
        with torch.no_grad():
            self.logvar.bias.fill_(-4.0)
        self.head = QHead(d_z)
        self.beta, self.d = beta, d_z

    def forward(self, b: dict) -> dict:
        h = self.enc(b["x"])
        mu, lv = self.mu(h), self.logvar(h).clamp(-10, 6)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if self.training else mu
        kl = 0.5 * (mu.pow(2) + lv.exp() - 1 - lv).sum(1).mean()
        return {"q": self.head(z), "z": mu, "aux": self.beta * kl, "kl": kl.detach()}


class BELinear(nn.Module):
    """BatchEnsemble linear layer (Wen et al. 2020; TabM, Gorishniy et al. 2024): shared W, per-member rank-1 adapters."""

    def __init__(self, a: int, b: int, k: int) -> None:
        super().__init__()
        self.W = nn.Linear(a, b, bias=False)
        self.r = nn.Parameter(1 + 0.1 * torch.randn(k, a).sign() * torch.rand(k, a))
        self.s = nn.Parameter(1 + 0.1 * torch.randn(k, b).sign() * torch.rand(k, b))
        self.bias = nn.Parameter(torch.zeros(k, b))

    def forward(self, x):  # (n, k, a)
        return self.W(x * self.r) * self.s + self.bias


class TabMQ(nn.Module):
    """TabM-mini: k implicit MLP members sharing weights (BatchEnsemble), one quantile head per member; each member is
    trained on its own pinball loss; the prediction is the member mean of the quantiles (non-crossing preserved)."""

    def __init__(self, n_in: int, hidden=(64, 32), k: int = 16) -> None:
        super().__init__()
        self.k = k
        dims = [n_in, *hidden]
        self.layers = nn.ModuleList([BELinear(a, b, k) for a, b in zip(dims[:-1], dims[1:], strict=True)])
        self.heads = nn.Parameter(0.1 * torch.randn(k, hidden[-1], NH * NQ) / math.sqrt(hidden[-1]))
        self.hbias = nn.Parameter(torch.zeros(k, NH * NQ))
        self.d = hidden[-1]

    def init_bias(self, Y: np.ndarray) -> None:
        with torch.no_grad():
            self.hbias.copy_(torch.as_tensor(head_bias_from(Y), dtype=torch.float32).expand(self.k, -1))

    def forward(self, b: dict) -> dict:
        h = b["x"].unsqueeze(1).expand(-1, self.k, -1)
        for lin in self.layers:
            h = torch.relu(lin(h))
        raw = torch.einsum("nkd,kdo->nko", h, self.heads) + self.hbias
        qm = q_from_raw(raw.view(-1, self.k, NH, NQ))
        return {"q": qm.mean(1), "q_members": qm, "z": h.mean(1)}


# ------------------------------------------------------------------ sequence encoders (n, L, Fs) -> (n, d)


class LinSeq(nn.Module):
    """DLinear / SparseTSF-style: one shared linear map over time per channel (channel-independent), then a projection."""

    def __init__(self, L: int, Fs: int, d: int = 32, p: int = 4) -> None:
        super().__init__()
        self.time = nn.Linear(L, p)
        self.proj = nn.Linear(Fs * p, d)
        self.d = d

    def forward(self, s):
        return torch.relu(self.proj(self.time(s.transpose(1, 2)).flatten(1)))

    def tokens(self, s):
        return self.time(s.transpose(1, 2))


class MixerBlock(nn.Module):
    def __init__(self, L: int, Fs: int, ff: int) -> None:
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(Fs), nn.LayerNorm(Fs)
        self.tmix = nn.Sequential(nn.Linear(L, L), nn.ReLU())
        self.fmix = nn.Sequential(nn.Linear(Fs, ff), nn.ReLU(), nn.Linear(ff, Fs))

    def forward(self, s):
        s = s + self.tmix(self.n1(s).transpose(1, 2)).transpose(1, 2)
        return s + self.fmix(self.n2(s))


class TSMixer(nn.Module):
    """TSMixer (Chen et al. 2023): alternating time-mixing and feature-mixing MLPs with residuals; last step + mean pool."""

    def __init__(self, L: int, Fs: int, d: int = 32, blocks: int = 2, ff: int = 32) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([MixerBlock(L, Fs, ff) for _ in range(blocks)])
        self.out = nn.Linear(2 * Fs, d)
        self.d = d

    def tokens(self, s):
        for blk in self.blocks:
            s = blk(s)
        return s

    def forward(self, s):
        s = self.tokens(s)
        return torch.relu(self.out(torch.cat([s[:, -1], s.mean(1)], 1)))


class PatchTSTLite(nn.Module):
    """PatchTST-style (Nie et al. 2023) with channel-mixing patches: non-overlapping patches of P hours x Fs features ->
    tokens of width d_model, learned positions, a small Transformer encoder, last token. Length-agnostic up to max_len."""

    def __init__(self, Fs: int, d: int = 32, P: int = 8, layers: int = 2, heads: int = 4, max_len: int = 512) -> None:
        super().__init__()
        self.P = P
        self.embed = nn.Linear(P * Fs, d)
        self.pos = nn.Parameter(0.02 * torch.randn(max_len // P + 1, d))
        enc = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.d = d

    def tokens(self, s):
        n, L, Fs = s.shape
        pad = (-L) % self.P
        if pad:
            s = torch.cat([torch.zeros(n, pad, Fs, dtype=s.dtype), s], 1)
        tok = self.embed(s.reshape(n, -1, self.P * Fs))
        return self.enc(tok + self.pos[: tok.shape[1]])

    def forward(self, s):
        return self.tokens(s)[:, -1]


class MambaBlock(nn.Module):
    """Selective state-space block (Mamba, Gu & Dao 2023), pure PyTorch with a sequential scan (CPU, small L):
    in-proj -> causal depthwise conv -> SiLU -> selective SSM (input-dependent delta, B, C; diagonal A < 0) -> gate -> out."""

    def __init__(self, d: int, d_state: int = 8, expand: int = 1, conv: int = 4) -> None:
        super().__init__()
        di = expand * d
        self.di, self.ds = di, d_state
        self.inp = nn.Linear(d, 2 * di)
        self.conv = nn.Conv1d(di, di, conv, groups=di, padding=conv - 1)
        self.xproj = nn.Linear(di, 1 + 2 * d_state)  # delta (rank 1), B, C
        self.dt = nn.Linear(1, di)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)).repeat(di, 1))
        self.D = nn.Parameter(torch.ones(di))
        self.out = nn.Linear(di, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, u):  # (n, L, d)
        n, L, _ = u.shape
        xz = self.inp(self.norm(u))
        x, zg = xz.chunk(2, -1)
        x = F.silu(self.conv(x.transpose(1, 2))[..., :L].transpose(1, 2))
        p = self.xproj(x)
        delta = F.softplus(self.dt(p[..., :1]))  # (n, L, di)
        Bm, Cm = p[..., 1:1 + self.ds], p[..., 1 + self.ds:]
        A = -torch.exp(self.A_log)  # (di, ds)
        h = torch.zeros(n, self.di, self.ds, dtype=u.dtype)
        ys = []
        for t in range(L):
            dA = torch.exp(delta[:, t, :, None] * A)
            h = dA * h + delta[:, t, :, None] * Bm[:, t, None, :] * x[:, t, :, None]
            ys.append((h * Cm[:, t, None, :]).sum(-1))
        y = torch.stack(ys, 1) + x * self.D
        return u + self.out(y * F.silu(zg))


class MambaLite(nn.Module):
    def __init__(self, Fs: int, d: int = 32, layers: int = 2, d_state: int = 8) -> None:
        super().__init__()
        self.inp = nn.Linear(Fs, d)
        self.blocks = nn.ModuleList([MambaBlock(d, d_state) for _ in range(layers)])
        self.d = d

    def tokens(self, s):
        h = self.inp(s)
        for blk in self.blocks:
            if self.training and torch.is_grad_enabled():
                # recompute the sequential scan in backward instead of storing L per-step states (1 GB job cap)
                h = torch.utils.checkpoint.checkpoint(blk, h, use_reentrant=False)
            else:
                h = blk(h)
        return h

    def forward(self, s):
        return self.tokens(s)[:, -1]


class CfCLite(nn.Module):
    """Closed-form continuous-time cell (CfC, Hasani et al. 2022), unit time steps:
    h' = sigma(-f t) * g + (1 - sigma(-f t)) * k, with f, g, k heads on a shared backbone of [x_t, h]."""

    def __init__(self, Fs: int, d: int = 32, backbone: int = 64) -> None:
        super().__init__()
        self.bb = nn.Sequential(nn.Linear(Fs + d, backbone), nn.SiLU())
        self.f, self.g, self.k = nn.Linear(backbone, d), nn.Linear(backbone, d), nn.Linear(backbone, d)
        self.d = d

    def tokens(self, s):
        n, L, _ = s.shape
        h = torch.zeros(n, self.d, dtype=s.dtype)
        out = []
        for t in range(L):
            z = self.bb(torch.cat([s[:, t], h], 1))
            gate = torch.sigmoid(-self.f(z))
            h = gate * torch.tanh(self.g(z)) + (1 - gate) * torch.tanh(self.k(z))
            out.append(h)
        return torch.stack(out, 1)

    def forward(self, s):
        return self.tokens(s)[:, -1]


SEQ_ENCODERS = {"linseq": LinSeq, "tsmixer": TSMixer, "patchtst": PatchTSTLite, "mamba": MambaLite, "cfc": CfCLite}


def make_seq_encoder(name: str, L: int, Fs: int, d: int = 32, **kw) -> nn.Module:
    if name in ("linseq", "tsmixer"):
        return SEQ_ENCODERS[name](L, Fs, d, **kw)
    return SEQ_ENCODERS[name](Fs, d, **kw)


class SeqResidualQ(nn.Module):
    """Row trunk (NNX-Q MLP) + sequence branch whose latent adds an increment to the raw head outputs; the increment layer
    starts at zero, so the model starts exactly at the row model (residual design, linear-first)."""

    def __init__(self, n_in: int, encoder: nn.Module, hidden=(64, 32)) -> None:
        super().__init__()
        self.row = MLPQ(n_in, hidden)
        self.enc = encoder
        self.inc = nn.Linear(encoder.d + hidden[-1], NH * NQ)
        with torch.no_grad():
            self.inc.weight.zero_()
            self.inc.bias.zero_()

    def forward(self, b: dict) -> dict:
        zr = self.row.trunk(b["x"])
        zs = self.enc(b["seq"])
        raw = self.row.head.raw(zr) + self.inc(torch.cat([zs, zr], 1)).view(-1, NH, NQ)
        return {"q": q_from_raw(raw), "z": torch.cat([zr, zs], 1)}


# ------------------------------------------------------------------ two brains: fusion, routing


class GatedFusion(nn.Module):
    """Brain A = NNX-Q trunk latent h_a (d_a); brain B = external embedding e (E) projected to d_a.
    h = h_a + g * W e,  g = sigmoid(G [h_a, W e] + b_g), b_g = -4 at init so the fused model starts at brain A.
    `freeze_a` keeps brain A's weights fixed (pure add-on test)."""

    def __init__(self, base: MLPQ, ext_dim: int, freeze_a: bool = True) -> None:
        super().__init__()
        self.base = base
        self.proj = nn.Linear(ext_dim, base.d)
        self.gate = nn.Linear(2 * base.d, base.d)
        with torch.no_grad():
            self.proj.weight.zero_()  # exact start at brain A; Adam moves it at the usual step size
            self.proj.bias.zero_()
            self.gate.weight.zero_()
            self.gate.bias.fill_(-4.0)
        if freeze_a:
            for p in self.base.parameters():
                p.requires_grad_(False)

    def forward(self, b: dict) -> dict:
        ha = self.base.trunk(b["x"])
        hb = self.proj(b["ext"])
        g = torch.sigmoid(self.gate(torch.cat([ha, hb], 1)))
        h = ha + g * hb
        return {"q": self.base.head(h), "z": h, "gate": g.detach()}


class CrossAttnFusion(nn.Module):
    """Brain A's latent queries brain B's token sequence (n, Te, E) with one cross-attention layer; the attended vector is
    added through a zero-initialised output projection (starts at brain A)."""

    def __init__(self, base: MLPQ, ext_dim: int, heads: int = 4, freeze_a: bool = True) -> None:
        super().__init__()
        self.base = base
        d = base.d
        self.kv = nn.Linear(ext_dim, d)
        self.att = nn.MultiheadAttention(d, heads, batch_first=True)
        self.out = nn.Linear(d, d)
        with torch.no_grad():
            self.out.weight.zero_()
            self.out.bias.zero_()
        if freeze_a:
            for p in self.base.parameters():
                p.requires_grad_(False)

    def forward(self, b: dict) -> dict:
        ha = self.base.trunk(b["x"])
        ext = b["ext"] if b["ext"].dim() == 3 else b["ext"].unsqueeze(1)
        kv = self.kv(ext)
        a, w = self.att(ha.unsqueeze(1), kv, kv, need_weights=True)
        h = ha + self.out(a.squeeze(1))
        return {"q": self.base.head(h), "z": h, "attn": w.detach()}


class RegimeMoE(nn.Module):
    """Mixture of K quantile experts over a shared latent; the router sees ONLY the regime inputs (v0 cell, vol state,
    weekend), following RG-ResMoE's finding that regime information helps through the gate, not as inputs.
    raw = sum_k w_k(reg) raw_k(h); aux = lb * K * sum_k mean(w_k)^2 (load balance, minimal at uniform usage)."""

    def __init__(self, trunk: nn.Module, d: int, reg_dim: int, K: int = 4, lb: float = 1e-2, ext_dim: int = 0) -> None:
        super().__init__()
        self.trunk, self.K, self.lb = trunk, K, lb
        self.experts = nn.Parameter(0.1 * torch.randn(K, d + ext_dim, NH * NQ) / math.sqrt(d + ext_dim))
        self.ebias = nn.Parameter(torch.zeros(K, NH * NQ))
        self.router = nn.Linear(reg_dim, K)
        self.ext_dim = ext_dim

    def init_bias(self, Y: np.ndarray) -> None:
        with torch.no_grad():
            self.ebias.copy_(torch.as_tensor(head_bias_from(Y), dtype=torch.float32).expand(self.K, -1))

    def forward(self, b: dict) -> dict:
        h = self.trunk(b["x"]) if not hasattr(self.trunk, "trunk") else self.trunk.trunk(b["x"])
        if self.ext_dim:
            h = torch.cat([h, b["ext"]], 1)
        w = torch.softmax(self.router(b["reg"]), -1)  # (n, K)
        raw_k = torch.einsum("nd,kdo->nko", h, self.experts) + self.ebias
        raw = (w.unsqueeze(-1) * raw_k).sum(1).view(-1, NH, NQ)
        usage = w.mean(0)
        return {"q": q_from_raw(raw), "z": h, "aux": self.lb * self.K * (usage ** 2).sum(), "route": w.detach()}


# ------------------------------------------------------------------ JEPA


def vicreg_terms(z, eps: float = 1e-4) -> tuple:
    """VICReg (Bardes et al. 2022) variance (hinge at sd 1) and covariance (off-diagonal squares / d) terms."""
    z = z - z.mean(0)
    sd = torch.sqrt(z.var(0) + eps)
    var = F.relu(1 - sd).mean()
    n, d = z.shape
    cov = (z.T @ z) / max(n - 1, 1)
    off = cov - torch.diag(torch.diag(cov))
    return var, off.pow(2).sum() / d


class JEPA(nn.Module):
    """Joint-embedding predictive architecture for markets (I-JEPA / V-JEPA pattern, Assran 2023, Bardes 2024).

    context encoder f_theta on the past window seq (n, L, Fs) -> s (n, d); target encoder f_xi = EMA(f_theta) on the future
    window fut[:, :h] for h in (1, 4, 24) -> t_h (stop-gradient); predictor g(s, e_h) -> t_h_hat. Loss = sum_h smooth-L1
    (t_h_hat, t_h) + lam_v * (var(s) + var(t_hat)) + lam_c * (cov(s) + cov(t_hat)) (VICReg anti-collapse). The encoder must be
    length-agnostic (patchtst, mamba, cfc). After pre-training the context latent s is frozen and read by probe heads."""

    def __init__(self, encoder: nn.Module, d_pred: int = 64, horizons=(1, 4, 24), lam_v: float = 1.0, lam_c: float = 0.04,
                 momentum: float = 0.996) -> None:
        super().__init__()
        import copy

        self.ctx = encoder
        self.tgt = copy.deepcopy(encoder)
        for p in self.tgt.parameters():
            p.requires_grad_(False)
        d = encoder.d
        self.h = tuple(horizons)
        self.hemb = nn.Embedding(len(self.h), d)
        self.pred = nn.Sequential(nn.Linear(2 * d, d_pred), nn.GELU(), nn.Linear(d_pred, d))
        self.lam_v, self.lam_c, self.m = lam_v, lam_c, momentum
        self.d = d

    @torch.no_grad()
    def ema_update(self, m: float | None = None) -> None:
        m = self.m if m is None else m
        for pt, pc in zip(self.tgt.parameters(), self.ctx.parameters(), strict=True):
            pt.mul_(m).add_(pc.detach(), alpha=1 - m)

    def encode(self, seq):
        return self.ctx(seq)

    def forward(self, b: dict) -> dict:
        s = self.ctx(b["seq"])
        loss, preds = 0.0, []
        for i, h in enumerate(self.h):
            with torch.no_grad():
                t = self.tgt(b["fut"][:, :h])
            e = self.hemb(torch.full((s.shape[0],), i, dtype=torch.long))
            p = self.pred(torch.cat([s, e], 1))
            loss = loss + F.smooth_l1_loss(p, t)
            preds.append(p)
        vs, cs = vicreg_terms(s)
        vp, cp = vicreg_terms(torch.cat(preds, 0))
        aux = self.lam_v * (vs + vp) + self.lam_c * (cs + cp)
        return {"z": s, "loss": loss + aux, "aux": aux.detach(), "pred_loss": loss.detach() if torch.is_tensor(loss) else loss}


class ProbeQ(nn.Module):
    """Linear quantile probe on a frozen latent (optionally concatenated with the row features)."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.head = QHead(d)

    def forward(self, b: dict) -> dict:
        return {"q": self.head(b["lat"])}


# ------------------------------------------------------------------ stitching, grafting, distillation


def stitch_init(acts_a: np.ndarray, acts_b: np.ndarray, ridge: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares affine map A -> B (Bansal et al. 2021 stitching layer initialisation): returns (W (d_b, d_a), b)."""
    Xa = np.c_[acts_a, np.ones(len(acts_a))]
    G = Xa.T @ Xa + ridge * np.eye(Xa.shape[1])
    Wb = np.linalg.solve(G, Xa.T @ acts_b)
    return Wb[:-1].T, Wb[-1]


class Stitched(nn.Module):
    """Model A's trunk up to its last hidden layer -> affine stitch -> model B's head (both frozen; only the stitch trains).
    The stitching penalty QS(stitched) - QS(B) measures whether A's representation contains what B's head reads."""

    def __init__(self, a: MLPQ, b: MLPQ, W: np.ndarray | None = None, bias: np.ndarray | None = None) -> None:
        super().__init__()
        self.a, self.b = a, b
        self.st = nn.Linear(a.d, b.d)
        if W is not None:
            with torch.no_grad():
                self.st.weight.copy_(torch.as_tensor(W, dtype=torch.float32))
                self.st.bias.copy_(torch.as_tensor(bias, dtype=torch.float32))
        for p in list(a.parameters()) + list(b.parameters()):
            p.requires_grad_(False)

    def forward(self, bt: dict) -> dict:
        h = torch.relu(self.st(self.a.trunk(bt["x"])))
        return {"q": self.b.head(h), "z": h}


def graft_units(recipient: MLPQ, donor: MLPQ, units: list[int]) -> MLPQ:
    """New MLPQ = recipient with len(units) extra FIRST-layer units copied from the donor (input weights and biases; both
    models must share inputs and standardisation). The extra units' outgoing weights start at zero, so the grafted model
    starts exactly at the recipient. Only first-layer units can be grafted without the donor's earlier layers."""
    import copy

    hid = [lay.out_features for lay in recipient.layers]
    n_in = recipient.layers[0].in_features
    k = len(units)
    out = MLPQ(n_in, (hid[0] + k, *hid[1:]))
    with torch.no_grad():
        out.layers[0].weight[: hid[0]] = recipient.layers[0].weight
        out.layers[0].bias[: hid[0]] = recipient.layers[0].bias
        out.layers[0].weight[hid[0]:] = donor.layers[0].weight[units]
        out.layers[0].bias[hid[0]:] = donor.layers[0].bias[units]
        if len(hid) > 1:
            out.layers[1].weight.zero_()
            out.layers[1].weight[:, : hid[0]] = recipient.layers[1].weight
            out.layers[1].bias.copy_(recipient.layers[1].bias)
            for j in range(2, len(hid)):
                out.layers[j].load_state_dict(recipient.layers[j].state_dict())
            out.head.load_state_dict(copy.deepcopy(recipient.head.state_dict()))
        else:
            out.head.lin.weight.zero_()
            out.head.lin.weight[:, : hid[0]] = recipient.head.lin.weight
            out.head.lin.bias.copy_(recipient.head.lin.bias)
    return out


def distill_loss(q_student, q_teacher, y, taus_t, alpha: float = 0.5):
    """alpha * pinball(y) + (1 - alpha) * mean |q_student - q_teacher| (L1 between quantile functions ~ Wasserstein-1)."""
    return alpha * nx.pinball_t(y, q_student, taus_t) + (1 - alpha) * (q_student - q_teacher).abs().mean()


def n_params(m: nn.Module, trainable: bool = False) -> int:
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad or not trainable))
