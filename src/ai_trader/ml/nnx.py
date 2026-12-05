"""NNX networks and scores (program NNX, H-NNX-1..20; design research/reports/nnx_design_2026-12-04.md).

Networks (torch, CPU, deterministic per seed):
  QNet     x -> Linear-ReLU stack -> 21 raw outputs = 3 horizons x 7 non-crossing quantiles (pnn head construction:
           q50 = o3, increments softplus). Head bias starts at the training sample's unconditional quantiles.
  LinQ     x -> Linear -> 21 outputs, sorted within each horizon (linear quantile model, B2).
  ResHead  residual head for the order-flow tiers: input [base quantiles (standardised), tier features] -> Linear(32) -
           ReLU - Linear(21) increments added to the raw outputs that reproduce the base quantiles; last layer starts at 0,
           so the head starts exactly at the base model.
Training: AdamW, mean pinball over the valid (horizon, tau) targets (NaN targets masked), batch 512, early stopping on
a validation block (patience 10, max 200 epochs), best iterate kept.
Scores: QS = mean over taus of 2 x pinball; Student-t quantiles / CDF / exact CRPS; fair ensemble CRPS (Ferro 2014);
CDF from quantiles (linear interpolation, linear tails, clipped); Newey-West tests on daily series; Holm.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np

TAUS = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
NQ = 7
NH = 3
TORCH_THREADS = 2
CFG = {"lr": 1e-3, "weight_decay": 1e-4, "batch": 512, "max_epochs": 200, "patience": 10, "hidden": (64, 32)}


def _torch():
    import torch

    torch.set_num_threads(TORCH_THREADS)
    return torch


def softplus_inv(v):
    v = np.maximum(np.asarray(v, dtype=float), 1e-6)
    return np.where(v > 20, v, np.log(np.expm1(v)))


def raw_from_quantiles(q: np.ndarray) -> np.ndarray:
    """Inverse of the non-crossing head: (..., 7) quantiles -> (..., 7) raw outputs."""
    d = np.maximum(np.diff(q, axis=-1), 1e-6)
    o = np.empty_like(q)
    o[..., 3] = q[..., 3]
    o[..., 4], o[..., 5], o[..., 6] = softplus_inv(d[..., 3]), softplus_inv(d[..., 4]), softplus_inv(d[..., 5])
    o[..., 2], o[..., 1], o[..., 0] = softplus_inv(d[..., 2]), softplus_inv(d[..., 1]), softplus_inv(d[..., 0])
    return o


def _classes():
    torch = _torch()
    nn, F = torch.nn, torch.nn.functional

    def q_from_raw(o):  # (n, 3, 7)
        sp = F.softplus
        q50 = o[..., 3]
        q75 = q50 + sp(o[..., 4])
        q90 = q75 + sp(o[..., 5])
        q95 = q90 + sp(o[..., 6])
        q25 = q50 - sp(o[..., 2])
        q10 = q25 - sp(o[..., 1])
        q05 = q10 - sp(o[..., 0])
        return torch.stack([q05, q10, q25, q50, q75, q90, q95], dim=-1)

    class QNet(nn.Module):
        def __init__(self, n_in: int, hidden=(64, 32)) -> None:
            super().__init__()
            self.n_in, self.hidden = n_in, tuple(hidden)
            dims = [n_in, *hidden]
            self.layers = nn.ModuleList([nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:], strict=True)])
            self.head = nn.Linear(dims[-1], NH * NQ)
            with torch.no_grad():
                self.head.weight.mul_(0.1)

        def hidden_acts(self, x, ablate: dict | None = None):
            """List of post-ReLU activations per layer; `ablate` = {layer: (unit index array, value array)}."""
            acts = []
            h = x
            for k, lin in enumerate(self.layers):
                h = torch.relu(lin(h))
                if ablate and k in ablate:
                    idx, val = ablate[k]
                    h = h.clone()
                    h[:, idx] = val
                acts.append(h)
            return acts

        def head_from(self, h):
            return q_from_raw(self.head(h).view(-1, NH, NQ))

        def forward(self, x, ablate: dict | None = None):
            return self.head_from(self.hidden_acts(x, ablate)[-1])

    class LinQ(nn.Module):
        def __init__(self, n_in: int) -> None:
            super().__init__()
            self.n_in = n_in
            self.head = nn.Linear(n_in, NH * NQ)
            with torch.no_grad():
                self.head.weight.mul_(0.1)

        def forward(self, x, ablate=None):
            return torch.sort(self.head(x).view(-1, NH, NQ), dim=-1).values

    class ResHead(nn.Module):
        def __init__(self, n_in: int, width: int = 32) -> None:
            super().__init__()
            self.n_in = n_in
            self.l1 = nn.Linear(n_in, width)
            self.l2 = nn.Linear(width, NH * NQ)
            with torch.no_grad():
                self.l2.weight.zero_()
                self.l2.bias.zero_()

        def forward(self, x, raw0):
            return q_from_raw(raw0 + self.l2(torch.relu(self.l1(x))).view(-1, NH, NQ))

    return QNet, LinQ, ResHead, q_from_raw


_C = None


def classes():
    global _C
    if _C is None:
        _C = _classes()
    return _C


def init_qnet_bias(model, Y: np.ndarray) -> None:
    torch = _torch()
    b = np.zeros((NH, NQ))
    for k in range(NH):
        y = Y[:, k][np.isfinite(Y[:, k])]
        qs = np.quantile(y, TAUS) if len(y) else np.linspace(-1.6, 1.6, NQ)
        b[k] = raw_from_quantiles(qs[None, :])[0]
    with torch.no_grad():
        model.head.bias.copy_(torch.as_tensor(b.reshape(-1), dtype=model.head.bias.dtype))


def pinball_t(y, q, taus_t):
    """y (n, 3) with NaN masked; q (n, 3, 7). Mean pinball over valid (row, horizon) x taus, horizons weighted equally."""
    torch = _torch()
    m = torch.isfinite(y)
    yy = torch.where(m, y, torch.zeros_like(y))
    e = yy[..., None] - q
    pl_ = torch.maximum(taus_t * e, (taus_t - 1) * e).mean(-1)  # (n, 3)
    pl_ = pl_ * m
    cnt = m.sum(0).clamp(min=1)
    return (pl_.sum(0) / cnt).mean()


@dataclass
class Fit:
    kind: str
    state: dict
    meta: dict
    best_val: float
    epochs: int


def make(kind: str, meta: dict):
    QNet, LinQ, ResHead, _ = classes()
    if kind == "qnet":
        return QNet(meta["n_in"], meta["hidden"])
    if kind == "linq":
        return LinQ(meta["n_in"])
    return ResHead(meta["n_in"], meta.get("width", 32))


def train(kind: str, meta: dict, Xf, Yf, Xv, Yv, *, seed: int, cfg: dict | None = None, Rf=None, Rv=None) -> Fit:
    """Rf / Rv: raw base outputs (n, 3, 7) for the residual head."""
    torch = _torch()
    c = {**CFG, **(cfg or {})}
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = make(kind, meta)
    if kind == "qnet":
        init_qnet_bias(model, Yf)
    elif kind == "linq":
        b = np.zeros((NH, NQ))
        for k in range(NH):
            y = Yf[:, k][np.isfinite(Yf[:, k])]
            b[k] = np.quantile(y, TAUS)
        with torch.no_grad():
            model.head.bias.copy_(torch.as_tensor(b.reshape(-1), dtype=torch.float32))
    taus_t = torch.as_tensor(np.asarray(TAUS, dtype=np.float32))
    T = lambda a: None if a is None else torch.as_tensor(np.asarray(a, dtype=np.float32))  # noqa: E731
    xf, yf, xv, yv, rf, rv = T(Xf), T(Yf), T(Xv), T(Yv), T(Rf), T(Rv)
    fwd = (lambda m, x, r: m(x, r)) if kind == "res" else (lambda m, x, r: m(x))
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])

    def vloss() -> float:
        model.eval()
        with torch.no_grad():
            out = []
            for i in range(0, xv.shape[0], 65536):
                out.append(fwd(model, xv[i:i + 65536], None if rv is None else rv[i:i + 65536]))
            return float(pinball_t(yv, torch.cat(out), taus_t))

    best, best_state, best_ep, bad = vloss(), copy.deepcopy(model.state_dict()), 0, 0
    n = xf.shape[0]
    for ep in range(1, c["max_epochs"] + 1):
        model.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, c["batch"]):
            idx = perm[i:i + c["batch"]]
            opt.zero_grad()
            loss = pinball_t(yf[idx], fwd(model, xf[idx], None if rf is None else rf[idx]), taus_t)
            loss.backward()
            opt.step()
        v = vloss()
        if v < best - 1e-7:
            best, best_state, best_ep, bad = v, copy.deepcopy(model.state_dict()), ep, 0
        else:
            bad += 1
            if bad >= c["patience"]:
                break
    return Fit(kind, {k: v.clone() for k, v in best_state.items()}, meta, best, best_ep)


def model_of(fit: Fit):
    m = make(fit.kind, fit.meta)
    m.load_state_dict(fit.state)
    m.eval()
    return m


def predict(fit: Fit, X: np.ndarray, R: np.ndarray | None = None, ablate: dict | None = None, chunk: int = 65536) -> np.ndarray:
    torch = _torch()
    m = model_of(fit)
    out = []
    with torch.no_grad():
        for i in range(0, len(X), chunk):
            x = torch.as_tensor(np.asarray(X[i:i + chunk], dtype=np.float32))
            if fit.kind == "res":
                out.append(m(x, torch.as_tensor(np.asarray(R[i:i + chunk], dtype=np.float32))).numpy())
            else:
                out.append(m(x, ablate).numpy() if fit.kind == "qnet" else m(x).numpy())
    return np.concatenate(out).astype(np.float64) if out else np.zeros((0, NH, NQ))


# ------------------------------------------------------------------ scores


def qs(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Per-row quantile score 2 x mean pinball over TAUS. y (n,), q (n, 7)."""
    t = np.asarray(TAUS)[None, :]
    e = y[:, None] - q
    return 2 * np.mean(np.maximum(t * e, (t - 1) * e), axis=1)


def cdf_from_q(q: np.ndarray, x) -> np.ndarray:
    """F(x) from quantiles q (n, 7) at TAUS: linear interpolation, linear tails, clipped [0.01, 0.99]."""
    t = np.asarray(TAUS)
    x = np.broadcast_to(np.asarray(x, dtype=float), (q.shape[0],))
    out = np.empty(q.shape[0])
    for i in range(q.shape[0]):
        qi = q[i]
        if x[i] <= qi[0]:
            sl = (t[1] - t[0]) / max(qi[1] - qi[0], 1e-9)
            out[i] = t[0] - sl * (qi[0] - x[i])
        elif x[i] >= qi[-1]:
            sl = (t[-1] - t[-2]) / max(qi[-1] - qi[-2], 1e-9)
            out[i] = t[-1] + sl * (x[i] - qi[-1])
        else:
            out[i] = np.interp(x[i], qi, t)
    return np.clip(out, 0.01, 0.99)


def cdf_from_q_vec(q: np.ndarray, x) -> np.ndarray:
    """Vectorised F(x) from quantiles q (n, 7); x scalar or (n,). Linear interpolation, linear tails, clip [0.01, 0.99]."""
    t = np.asarray(TAUS)
    n = q.shape[0]
    x = np.broadcast_to(np.asarray(x, dtype=float), (n,))
    k = (q < x[:, None]).sum(1)
    out = np.empty(n)
    lo = k == 0
    hi = k == NQ
    mid = ~lo & ~hi
    sl0 = (t[1] - t[0]) / np.maximum(q[:, 1] - q[:, 0], 1e-9)
    out[lo] = t[0] - sl0[lo] * (q[lo, 0] - x[lo])
    sl1 = (t[-1] - t[-2]) / np.maximum(q[:, -1] - q[:, -2], 1e-9)
    out[hi] = t[-1] + sl1[hi] * (x[hi] - q[hi, -1])
    km = k[mid]
    rows = np.nonzero(mid)[0]
    ql, qh = q[rows, km - 1], q[rows, km]
    w = (x[mid] - ql) / np.maximum(qh - ql, 1e-12)
    out[mid] = t[km - 1] + w * (t[km] - t[km - 1])
    return np.clip(out, 0.01, 0.99)


def t_quantiles(nu: float, scale: np.ndarray, loc: np.ndarray | float = 0.0) -> np.ndarray:
    from scipy.stats import t as st

    z = st.ppf(np.asarray(TAUS), nu)
    return np.asarray(loc)[..., None] + np.asarray(scale)[..., None] * z


def t_cdf(x, nu, scale, loc=0.0):
    from scipy.stats import t as st

    return st.cdf((np.asarray(x) - loc) / scale, nu)


def t_crps(y, nu: float, scale, loc=0.0) -> np.ndarray:
    """Exact CRPS of a location-scale Student-t (nu > 1)."""
    from scipy.special import beta
    from scipy.stats import t as st

    z = (np.asarray(y, dtype=float) - loc) / scale
    F, f = st.cdf(z, nu), st.pdf(z, nu)
    c = 2 * np.sqrt(nu) * beta(0.5, nu - 0.5) / ((nu - 1) * beta(0.5, nu / 2) ** 2)
    return scale * (z * (2 * F - 1) + 2 * f * (nu + z * z) / (nu - 1) - c)


def fair_crps(ens: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fair ensemble CRPS (Ferro 2014). ens (n, m), y (n,)."""
    m = ens.shape[1]
    a = np.mean(np.abs(ens - y[:, None]), axis=1)
    s = np.sort(ens, axis=1)
    i = np.arange(1, m + 1)
    # sum_{j,k} |x_j - x_k| = 2 sum_i (2i - m - 1) x_(i)
    pair = 2 * np.sum((2 * i - m - 1)[None, :] * s, axis=1)
    return a - pair / (2 * m * (m - 1))


def fit_t(u: np.ndarray, nu_floor: float = 3.0, seed: int = 0, nmax: int = 200_000) -> tuple[float, float]:
    """MLE (nu, scale) of a zero-location Student-t; nu floored at nu_floor (scale refit at the floor)."""
    from scipy.stats import t as st

    u = u[np.isfinite(u)]
    if len(u) > nmax:
        u = np.random.default_rng(seed).choice(u, nmax, replace=False)
    nu, _, sc = st.fit(u, floc=0)
    if nu < nu_floor:
        nu = nu_floor
        _, _, sc = st.fit(u, f0=nu_floor, floc=0)
    return float(nu), float(sc)


class Iso:
    """Isotonic calibration map (sklearn), stored as knots for np.interp."""

    def __init__(self, p: np.ndarray, y: np.ndarray) -> None:
        from sklearn.isotonic import IsotonicRegression

        ok = np.isfinite(p) & np.isfinite(y)
        ir = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p[ok], y[ok])
        self.x = np.asarray(ir.X_thresholds_, dtype=float)
        self.y = np.asarray(ir.y_thresholds_, dtype=float)

    def __call__(self, p: np.ndarray) -> np.ndarray:
        return np.clip(np.interp(p, self.x, self.y), 0.005, 0.995)


def per_day(x: np.ndarray, day: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean of finite x per day (sorted unique days)."""
    ok = np.isfinite(x)
    d, inv = np.unique(day[ok], return_inverse=True)
    s = np.bincount(inv, weights=x[ok])
    n = np.bincount(inv)
    return d, s / n


def nw(daily: np.ndarray, lag: int = 5) -> dict:
    """Mean, NW se, t, one-sided p (mean > 0 = 'p_gt', mean < 0 = 'p_lt')."""
    from scipy.stats import norm

    x = np.asarray(daily, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return {"mean": float(np.mean(x)) if n else float("nan"), "se": float("nan"), "t": float("nan"), "n": n,
                "p_gt": float("nan"), "p_lt": float("nan")}
    m = x.mean()
    e = x - m
    v = e @ e / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    se = math.sqrt(max(v, 1e-300) / n)
    t = m / se
    return {"mean": float(m), "se": float(se), "t": float(t), "n": n, "p_gt": float(norm.sf(t)), "p_lt": float(norm.cdf(t)),
            "ci95": [float(m - 1.96 * se), float(m + 1.96 * se)]}


def holm(ps: dict) -> dict:
    """Holm-adjusted p-values for a dict id -> p (NaN kept NaN, not counted)."""
    items = sorted([(p, k) for k, p in ps.items() if p is not None and np.isfinite(p)])
    m = len(items)
    out = {k: float("nan") for k in ps}
    run = 0.0
    for i, (p, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def stationary_bootstrap_p(daily: np.ndarray, B: int = 2000, block: float = 10.0, seed: int = 20261204) -> float:
    """One-sided p of mean > 0 by a stationary bootstrap of the centred series (check only)."""
    x = np.asarray(daily, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return float("nan")
    rng = np.random.default_rng(seed)
    m0 = x.mean()
    xc = x - m0
    p = 1.0 / block
    cnt = 0
    for _ in range(B):
        idx = np.empty(n, dtype=int)
        idx[0] = rng.integers(n)
        jumps = rng.random(n) < p
        starts = rng.integers(n, size=n)
        for i in range(1, n):
            idx[i] = starts[i] if jumps[i] else (idx[i - 1] + 1) % n
        cnt += xc[idx].mean() >= m0
    return (cnt + 1) / (B + 1)
