"""FPT ladder steps S0, S1, S1b and S2 (H-FPT-1..6): stage A (purged CV on llm_in_sample) and stage B (one clean_holdout
read per claim), exactly as registered in research/hypotheses_pending/FPT.yaml.

    G="python scripts/ops/governor.py run --mb 1200 --slots light --threads 2 --name fpt --"
    $G uv run python -m ai_trader.research.fpt.s12 data          # in-sample arrays -> data/research/fpt/cache/data_is.npz
    $G uv run python -m ai_trader.research.fpt.s12 base          # stage A: ANALYTIC-N / T, GLM-L, GLM-H (resumable per fold)
    $G uv run python -m ai_trader.research.fpt.s12 net <cfg>     # stage A: one S2 config (resumable per fold x seed)
    $G uv run python -m ai_trader.research.fpt.s12 testA         # stage-A statistics, Holm, deflation, llm_in_sample rows
    $G uv run python -m ai_trader.research.fpt.s12 stageB        # holdout labels, frozen refits, one read, LORD++, rows
    $G uv run python -m ai_trader.research.fpt.s12 outputs       # plot-ready tables in data/research/fpt/out/

Rows. Every in-sample origin is scored; models are FITTED on a deterministic 1/3 subsample of each fold's fit rows (seed
20261112, the NNE convention) and their inner validation rows. TLS (touch log score) per row = mean over the 30 touch
targets with a known label of the Bernoulli log loss; statistics are per-UTC-day means of row differences, Newey-West lag 5.

S2 network. NNX-Q-style ReLU MLP trunk (60 inputs -> w1 -> w2), heads:
  hazard  fpt.hazard monotone head on both sides, intervals 1,2,4,8,12,24 h; the 30 targets are P_side(k sig_h / sig_1, t=h)
  free    30 independent sigmoids (H-FPT-6 control)
  aux     NNX's 7-quantile head on z_h = r_h / (sqrt(h) s) at 1/4/24 h (q50 + softplus increments), loss weight 0.5
Hazard loss 'nll' = interval-censored first-passage likelihood of the 15 barrier distances per side over the full 24 h path;
'bern' = Bernoulli loss on the 30 touch targets. AdamW (lr 1e-3, weight decay 1e-2), batch 1024, early stopping on the inner
block's TLS (patience 2, at most 8 epochs). Iterative magnitude pruning with rewinding (H-NNE-2 schedule): round 0 dense;
each round prunes 30 % of the surviving trunk weights by global magnitude (heads and biases never pruned), rewinds every
parameter to its value after 200 optimiser steps of round 0, and retrains with the mask enforced after every step. Round 5
(83.2 % sparse) is the only round >= 80 %, so it is the S2 model; whether it is within 0.1 % of dense on the inner block is
reported. Three seeds (0, 1, 2), probabilities averaged.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy import optimize, special, stats

from ai_trader.research.fpt import analytic as A
from ai_trader.research.fpt import common as C
from ai_trader.research.fpt import targets as TG

PAIRS = [(k, h) for h in C.H_HOURS for k in C.K]  # 15, target_names order without the side
GRID = np.array(C.GRID_H)
DT = np.diff(np.concatenate([[0], GRID])).astype(np.float32)
HIDX = {1: 0, 4: 2, 24: 5}
TAUS = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
SUB_SEED = 20261112
SEEDS = (0, 1, 2)
L2_GRID = (1e-4, 1e-3, 1e-2)
NET_CFGS = {
    "s2_w64_nll": {"w": (64, 32), "loss": "nll", "head": "hazard", "aux": True},
    "s2_w64_bern": {"w": (64, 32), "loss": "bern", "head": "hazard", "aux": True},
    "s2_w128_nll": {"w": (128, 64), "loss": "nll", "head": "hazard", "aux": True},
    "s2_w128_bern": {"w": (128, 64), "loss": "bern", "head": "hazard", "aux": True},
}
# target c -> (side, pair, interval index of its window)
_C_SIDE = np.array([c % 2 for c in range(30)])
_C_PAIR = np.array([(c // 10) * 5 + (c % 10) // 2 for c in range(30)])
_C_J = np.array([HIDX[C.H_HOURS[c // 10]] for c in range(30)])


def cache(*parts) -> Path:
    p = C.sub("cache").joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ------------------------------------------------------------------ data


def _symbol_arrays(df: pl.DataFrame, P: dict) -> dict:
    sig = TG.sig_cols(df)
    U, D = TG.paths(df)
    Y = TG.touch_matrix(df, U, D, sig)
    s1 = sig[1]
    Dn = np.stack([k * sig[h] / s1 for k, h in PAIRS], 1).astype(np.float32)
    E = np.full((len(df), 2, len(PAIRS)), -1, dtype=np.int8)
    for i, (k, h) in enumerate(PAIRS):
        b = k * sig[h]
        for side, (Pth, up) in enumerate(((U, True), (D, False))):
            f = TG.first_hour(Pth, b, up)
            e = np.searchsorted(GRID, np.clip(f, 1, 24), side="left")
            e = np.where(f == 25, len(GRID), e)
            E[:, side, i] = np.where(f < 0, -1, e)
    X, names = TG.design(df, P)
    s = df["s"].to_numpy().astype(np.float64)
    return {"ts": df["ts"].to_numpy(), "sym": df["sym"].to_numpy(), "X": X.astype(np.float16), "Y": Y.astype(np.float16),
            "E": E, "Dn": Dn,
            "zq": np.stack([df[f"r{h}"].to_numpy() / (np.sqrt(h) * s) for h in C.H_HOURS], 1).astype(np.float32),
            "zt": np.stack([df[f"r{h}"].to_numpy() / sig[h] for h in C.H_HOURS], 1).astype(np.float32),
            "vprof": TG.baseline_var_profile(df).astype(np.float32),
            "v0vol": X[:, names.index("v0_vol")].astype(np.float32), "cell": df["cell"].to_numpy().astype(np.int8),
            "_names": names}


def build_data(seg: str = "is") -> dict:
    """Arrays for every label row of a segment (built symbol by symbol, memory-capped), sorted by (ts, sym). X and Y are
    float16 (X is float16 in the NNE panel already; Y is 0 / 1 / NaN)."""
    p = cache() / f"data_{seg}.npz"
    if p.is_file():
        d = np.load(p, allow_pickle=False)
        return {k: d[k] for k in d.files}
    import pyarrow.parquet as pq

    folder = "labels_h" if seg == "is" else "labels_ho"
    if seg == "is":
        P = C.load_panel_is(("ts", "symbols", "X", "M", "sector", "features"))
    else:
        P = C.load_panel_holdout(("ts", "symbols", "X", "M", "sector", "features"))
    files = sorted(C.sub(folder).glob("*.parquet"))
    sizes = [pq.ParquetFile(f).metadata.num_rows for f in files]
    N = int(sum(sizes))
    out: dict = {}
    names = None
    a = 0
    for f, nf in zip(files, sizes):
        arr = _symbol_arrays(pl.read_parquet(f), P)
        names = arr.pop("_names")
        for k, v in arr.items():
            if k not in out:
                out[k] = np.empty((N, *v.shape[1:]), dtype=v.dtype)
            out[k][a:a + nf] = v
        a += nf
        del arr
    del P
    order = np.lexsort((out["sym"], out["ts"]))
    for k in list(out):
        out[k] = out[k][order]
    out["names"] = np.array(names)
    np.savez(p, **out)
    return out


def subsample(n: int) -> np.ndarray:
    return np.random.default_rng(SUB_SEED).random(n) < 1 / 3


def folds(ts):
    from ai_trader.research.nne.validity import blocked_kfold, inner_val

    out = []
    for f in blocked_kfold(ts, k=5):
        fit, val = inner_val(ts, f.train, f.test_lo)
        out.append((f.k, fit, val, f.test))
    return out


def stageB_split(ts):
    """All in-sample rows train; the inner block = the last 15 % of in-sample days (purged), as registered."""
    from ai_trader.research.nne.validity import inner_val

    return inner_val(ts, np.ones(len(ts), dtype=bool), C.CUT)


def tls_rows(P: np.ndarray, Y: np.ndarray) -> np.ndarray:
    out = np.empty(len(P), dtype=np.float32)
    for a in range(0, len(P), 100_000):
        y = Y[a:a + 100_000]
        ok = np.isfinite(y)
        ll = C.logloss(P[a:a + 100_000], np.nan_to_num(y))
        out[a:a + 100_000] = np.where(ok, ll, 0).sum(1) / np.maximum(ok.sum(1), 1)
    return out


def standardise_stats(X, rows):
    idx = np.flatnonzero(rows)
    s1 = np.zeros(X.shape[1])
    s2 = np.zeros(X.shape[1])
    cnt = np.zeros(X.shape[1])
    for a in range(0, len(idx), 100_000):
        x = X[idx[a:a + 100_000]].astype(np.float64)
        ok = np.isfinite(x)
        x = np.where(ok, x, 0.0)
        s1 += x.sum(0)
        s2 += (x * x).sum(0)
        cnt += ok.sum(0)
    mu = s1 / np.maximum(cnt, 1)
    sd = np.sqrt(np.maximum(s2 / np.maximum(cnt, 1) - mu * mu, 0.0))
    return mu, np.where(sd > 1e-8, sd, 1.0)


def apply_std(X, st, idx=None):
    """Standardise in float32 (memory), NaN -> 0, clip +-6."""
    Z = (X if idx is None else X[idx]).astype(np.float32)
    Z -= st[0].astype(np.float32)
    Z /= st[1].astype(np.float32)
    np.nan_to_num(Z, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(Z, -6, 6, out=Z)


# ------------------------------------------------------------------ analytic and GLM models


def fit_at(d, fit) -> dict:
    return {h: A.fit_t(d["zt"][fit, i]) for i, h in enumerate(C.H_HOURS)}


def pred_const(pvec, n) -> np.ndarray:
    return np.broadcast_to(np.asarray(pvec, dtype=np.float32), (n, 30)).copy()


def p_an() -> np.ndarray:
    return np.array([A.p_touch_bm(k) for (k, h) in PAIRS for _ in C.SIDES], dtype=np.float64)


def p_at(tf) -> np.ndarray:
    return np.array([A.p_touch_t(k, tf[h]["nu"], tf[h]["c"]) for (k, h) in PAIRS for _ in C.SIDES], dtype=np.float64)


def _logit_fit(X, y, off, l2):
    """L2 logistic with a scalar offset; X float32 (memory), parameters float64 for L-BFGS."""
    n, p = X.shape
    y = np.asarray(y, dtype=np.float32)

    def f(th):
        w = th[:p].astype(np.float32)
        z = (X @ w).astype(np.float64) + off + th[p]
        g = (special.expit(z) - y).astype(np.float32)
        gw = (X.T @ g).astype(np.float64) / n
        return (np.logaddexp(0, z) - y * z).mean() + 0.5 * l2 * th[:p] @ th[:p], np.concatenate([gw + l2 * th[:p], [float(g.mean())]])

    return optimize.minimize(f, np.zeros(p + 1), jac=True, method="L-BFGS-B", options={"maxiter": 200}).x


def fit_glm_l(d, fit, val, tf) -> dict:
    st = standardise_stats(d["X"], fit)
    off = special.logit(np.clip(p_at(tf), 1e-6, 1 - 1e-6))
    fi, vi = np.flatnonzero(fit), np.flatnonzero(val)
    Xa = apply_std(d["X"], st, np.concatenate([fi, vi]))  # float32, fit rows first
    nf = len(fi)
    Ya = np.concatenate([d["Y"][fi], d["Y"][vi]]).astype(np.float32)
    th, l2s = [], []
    for c in range(30):
        ok = np.isfinite(Ya[:, c])
        okf = ok.copy()
        okf[nf:] = False
        okv = ok.copy()
        okv[:nf] = False
        Xf, yf = Xa[okf], Ya[okf, c]
        best, bl = None, np.inf
        for l2 in L2_GRID:
            t = _logit_fit(Xf, yf, off[c], l2)
            pv = special.expit(off[c] + (Xa[okv] @ t[:-1].astype(np.float32)).astype(np.float64) + t[-1])
            ll = C.logloss(pv, Ya[okv, c]).mean()
            if ll < bl:
                best, bl = l2, ll
        del Xf
        th.append(_logit_fit(Xa[ok], Ya[ok, c], off[c], best))
        l2s.append(best)
    return {"st": st, "off": off, "th": np.array(th), "l2": l2s}


def pred_glm_l(m, d, idx) -> np.ndarray:
    out = []
    for a in range(0, len(idx), 50_000):
        Xs = apply_std(d["X"], m["st"], idx[a:a + 50_000]).astype(np.float64)  # 50k x 59 float64 = 24 MB
        out.append(special.expit(m["off"][None, :] + Xs @ m["th"][:, :-1].T + m["th"][:, -1][None, :]).astype(np.float32))
    return np.concatenate(out)


def fit_glm_h(d, fit, val, epochs: int = 20, patience: int = 3, seed: int = 0) -> dict:
    import torch

    from ai_trader.research.fpt.glm import glm_h_model

    torch.manual_seed(seed)
    st = standardise_stats(d["X"], fit)
    nu = A.fit_t(d["zt"][fit, 1])["nu"]
    m = glm_h_model(d["X"].shape[1], nu)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    fi, vi = np.flatnonzero(fit), np.flatnonzero(val)
    rng = np.random.default_rng(seed)
    Xv = torch.tensor(apply_std(d["X"], st, vi))

    def batch_loss(idx, Xb, train):
        y = torch.tensor(d["Y"][idx].reshape(len(idx), 3, 5, 2))
        p = m(Xb, torch.tensor(d["vprof"][idx]), torch.tensor(d["Dn"][idx].reshape(len(idx), 3, 5)))
        ok = torch.isfinite(y)
        yy = torch.where(ok, y, torch.zeros_like(y))
        ll = -(yy * torch.log(p) + (1 - yy) * torch.log(1 - p))
        loss = (ll * ok).sum() / ok.sum().clamp_min(1)
        return loss + (1e-4 * (m.lin.weight ** 2).sum() if train else 0)

    best, best_state, bad = np.inf, None, 0
    for _ep in range(epochs):
        rng.shuffle(fi)
        m.train()
        for a in range(0, len(fi), 4096):
            i = fi[a:a + 4096]
            opt.zero_grad()
            batch_loss(i, torch.tensor(apply_std(d["X"], st, i)), True).backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            vl = float(np.mean([batch_loss(vi[a:a + 5000], Xv[a:a + 5000], False).item() for a in range(0, len(vi), 5000)]))
        if vl < best - 1e-6:
            best, best_state, bad = vl, {k: v.clone() for k, v in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(best_state)
    del Xv
    return {"st": st, "m": m, "nu": nu, "epochs": _ep + 1}


def pred_glm_h(mm, d, idx) -> np.ndarray:
    import torch

    out = []
    with torch.no_grad():
        for a in range(0, len(idx), 4000):
            i = idx[a:a + 4000]
            p = mm["m"](torch.tensor(apply_std(d["X"], mm["st"], i)), torch.tensor(d["vprof"][i]),
                        torch.tensor(d["Dn"][i].reshape(len(i), 3, 5)))
            out.append(p.numpy().reshape(len(i), 30).astype(np.float32))
    return np.concatenate(out)


# ------------------------------------------------------------------ S2 network


def net_class():
    import torch
    from torch import nn

    from ai_trader.research.fpt.hazard import torch_head

    Head = torch_head()

    class FPTNet(nn.Module):
        def __init__(self, n_in, cfg):
            super().__init__()
            w1, w2 = cfg["w"]
            self.l1, self.l2 = nn.Linear(n_in, w1), nn.Linear(w1, w2)
            self.cfg = cfg
            if cfg["head"] == "hazard":
                self.haz = Head(w2, DT)
            else:
                self.free = nn.Linear(w2, 30)
            if cfg["aux"]:
                self.q = nn.Linear(w2, 3 * len(TAUS))
            self.register_buffer("c_side", torch.tensor(_C_SIDE))
            self.register_buffer("c_pair", torch.tensor(_C_PAIR))
            self.register_buffer("c_j", torch.tensor(_C_J))

        def trunk(self, x):
            return torch.relu(self.l2(torch.relu(self.l1(x))))

        def quantiles(self, h):
            r = self.q(h).view(-1, 3, len(TAUS))
            mid = r[..., 3:4]
            up = torch.cumsum(torch.nn.functional.softplus(r[..., 4:]), -1)
            dn = torch.flip(torch.cumsum(torch.nn.functional.softplus(torch.flip(r[..., :3], [-1])), -1), [-1])
            return torch.cat([mid - dn, mid, mid + up], -1)

        def forward(self, x, dn):
            """-> dict: p30 (B, 30) touch probabilities; Lam (B, 2, 15, 6) for the hazard head; q (B, 3, 7) if aux."""
            h = self.trunk(x)
            out = {}
            if self.cfg["head"] == "hazard":
                d = dn[:, None, :].expand(-1, 2, -1)
                Lam = self.haz.cum_hazard(h, d)
                P = 1 - torch.exp(-Lam)
                out["Lam"] = Lam
                out["p30"] = P[:, self.c_side, self.c_pair, self.c_j].clamp(1e-6, 1 - 1e-6)
            else:
                out["p30"] = torch.sigmoid(self.free(h)).clamp(1e-6, 1 - 1e-6)
            if self.cfg["aux"]:
                out["q"] = self.quantiles(h)
            return out

    return FPTNet


def _net_loss(net, out, y, e, zq):
    import torch

    from ai_trader.research.fpt.hazard import interval_nll_torch

    cfg = net.cfg
    if cfg["head"] == "hazard" and cfg["loss"] == "nll":
        ok = e >= 0
        nll = interval_nll_torch(out["Lam"], e.long().clamp_min(0), len(GRID))
        loss = (nll * ok).sum() / ok.sum().clamp_min(1)
    else:
        p = out["p30"]
        ok = torch.isfinite(y)
        yy = torch.where(ok, y, torch.zeros_like(y))
        ll = -(yy * torch.log(p) + (1 - yy) * torch.log(1 - p))
        loss = (ll * ok).sum() / ok.sum().clamp_min(1)
    if cfg["aux"]:
        q = out["q"]
        tau = torch.tensor(TAUS, dtype=q.dtype)
        okq = torch.isfinite(zq)
        z = torch.where(okq, zq, torch.zeros_like(zq)).clamp(-30, 30)[..., None]
        u = z - q
        pin = torch.maximum(tau * u, (tau - 1) * u)
        loss = loss + 0.5 * (pin * okq[..., None]).sum() / (okq.sum().clamp_min(1) * len(TAUS))
    return loss


def _trunk_params(net):
    return {"l1.weight": net.l1.weight, "l2.weight": net.l2.weight}


def net_predict(net, d, st, idx) -> np.ndarray:
    import torch

    net.eval()
    out = []
    with torch.no_grad():
        for a in range(0, len(idx), 20000):
            i = idx[a:a + 20000]
            o = net(torch.tensor(apply_std(d["X"], st, i)), torch.tensor(d["Dn"][i]))
            out.append(o["p30"].numpy().astype(np.float32))
    return np.concatenate(out)


def train_imp(d, fit, val, cfg, seed, st, rounds: int = 5, frac: float = 0.3, rewind_step: int = 200, max_epochs: int = 8,
              patience: int = 2, batch: int = 1024, test_fn=None) -> dict:
    """IMP with rewinding. Returns the round-5 state, the masks and the pruning path (sparsity, inner-block TLS, epochs, and
    the per-round test TLS when test_fn is given (descriptive only; round 5 is fixed by the registration))."""
    import torch

    torch.manual_seed(seed)
    torch.set_num_threads(2)
    Net = net_class()
    net = Net(d["X"].shape[1], cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    fi, vi = np.flatnonzero(fit), np.flatnonzero(val)
    rng = np.random.default_rng(seed)
    masks = {k: torch.ones_like(v) for k, v in _trunk_params(net).items()}
    rewind = None
    step = 0
    path = []
    Yv = d["Y"][vi]

    def val_tls():
        return float(tls_rows(net_predict(net, d, st, vi), Yv).mean())

    states = {}
    for r in range(rounds + 1):
        if r > 0:
            # prune frac of the surviving trunk weights (global magnitude) from the previous round's trained weights
            net.load_state_dict(states[r - 1])
            tp = _trunk_params(net)
            alive = torch.cat([tp[k].detach().abs()[masks[k] > 0] for k in tp])
            thr = torch.quantile(alive, frac)
            masks = {k: ((tp[k].detach().abs() > thr) & (masks[k] > 0)).float() for k in tp}
            net.load_state_dict(rewind)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
            with torch.no_grad():
                for k, v in _trunk_params(net).items():
                    v.mul_(masks[k])
        best, best_state, bad, ep_used = np.inf, None, 0, 0
        for ep in range(max_epochs):
            net.train()
            rng.shuffle(fi)
            for a in range(0, len(fi), batch):
                i = fi[a:a + batch]
                x = torch.tensor(apply_std(d["X"], st, i))
                out = net(x, torch.tensor(d["Dn"][i]))
                loss = _net_loss(net, out, torch.tensor(d["Y"][i]), torch.tensor(d["E"][i]), torch.tensor(d["zq"][i]))
                opt.zero_grad()
                loss.backward()
                opt.step()
                if r > 0:
                    with torch.no_grad():
                        for k, v in _trunk_params(net).items():
                            v.mul_(masks[k])
                step += 1
                if r == 0 and step == rewind_step:
                    rewind = {k: v.clone() for k, v in net.state_dict().items()}
            vl = val_tls()
            ep_used = ep + 1
            if vl < best - 1e-6:
                best, best_state, bad = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= patience:
                    break
        if rewind is None:  # fewer than rewind_step steps in round 0 (tiny pilots)
            rewind = {k: v.clone() for k, v in net.state_dict().items()}
        states[r] = best_state
        net.load_state_dict(best_state)
        alive_n = sum(float(m.sum()) for m in masks.values())
        tot = sum(m.numel() for m in masks.values())
        rec = {"round": r, "sparsity": 1 - alive_n / tot, "val_tls": best, "epochs": ep_used}
        if test_fn is not None:
            rec["test_tls"] = test_fn(net)
        path.append(rec)
    net.load_state_dict(states[rounds])
    return {"net": net, "path": path, "masks": masks, "within_0.1pct_of_dense": bool(path[-1]["val_tls"] <= 1.001 * path[0]["val_tls"])}


# ------------------------------------------------------------------ stage A drivers (resumable)


def stageA_base() -> None:
    d = build_data("is")
    n = len(d["ts"])
    sub = subsample(n)
    for k, fit, val, test in folds(d["ts"]):
        fit_s, val_s, ti = fit & sub, val & sub, np.flatnonzero(test)
        for key in ("an", "at", "glm_l", "glm_h"):
            p = cache("stageA", key) / f"fold{k}.npy"
            if p.is_file():
                continue
            t0 = time.time()
            tf = fit_at(d, fit_s)
            if key == "an":
                P = pred_const(p_an(), len(ti))
                info = {}
            elif key == "at":
                P = pred_const(p_at(tf), len(ti))
                info = {"tfit": tf}
            elif key == "glm_l":
                m = fit_glm_l(d, fit_s, val_s, tf)
                P = pred_glm_l(m, d, ti)
                info = {"l2": m["l2"]}
            else:
                m = fit_glm_h(d, fit_s, val_s)
                P = pred_glm_h(m, d, ti)
                info = {"nu": m["nu"], "epochs": m["epochs"]}
            np.save(p, P.astype(np.float32))
            C.write_json(p.with_suffix(".json"), {"fold": k, "sec": round(time.time() - t0, 1), **info})
            print(key, "fold", k, round(time.time() - t0, 1), "s", flush=True)


def stageA_net(name: str, cfg: dict | None = None, reverse: bool = False) -> None:
    """One S2 config over folds x seeds; resumable; `reverse` walks folds and seeds backwards so a second worker can share
    a config (a fresh per-unit lock file keeps two workers off the same unit)."""
    cfg = cfg or NET_CFGS[name]
    d = build_data("is")
    n = len(d["ts"])
    sub = subsample(n)
    fl = folds(d["ts"])
    for k, fit, val, test in (fl[::-1] if reverse else fl):
        fit_s, val_s, ti = fit & sub, val & sub, np.flatnonzero(test)
        st = None
        Yt = d["Y"][ti]
        for seed in (SEEDS[::-1] if reverse else SEEDS):
            p = cache("stageA", name) / f"fold{k}_seed{seed}.npy"
            lk = p.with_suffix(".lock")
            if p.is_file() or (lk.is_file() and time.time() - lk.stat().st_mtime < 3 * 3600):
                continue
            lk.write_text(C.utc_now(), encoding="utf-8")
            st = st or standardise_stats(d["X"], fit_s)
            t0 = time.time()
            r = train_imp(d, fit_s, val_s, cfg, seed, st, test_fn=lambda net: float(tls_rows(net_predict(net, d, st, ti), Yt).mean()))
            P = net_predict(r["net"], d, st, ti)
            np.save(p, P.astype(np.float32))
            if k == 4 and seed == 0:
                import torch

                torch.save({"state": r["net"].state_dict(), "cfg": cfg, "mu": st[0], "sd": st[1]}, cache("stageA", name) / "fold4_seed0.pt")
            C.write_json(p.with_suffix(".json"), {"fold": k, "seed": seed, "sec": round(time.time() - t0, 1), "path": r["path"],
                                                  "within_0.1pct_of_dense": r["within_0.1pct_of_dense"]})
            lk.unlink(missing_ok=True)
            print(name, "fold", k, "seed", seed, round(time.time() - t0, 1), "s", flush=True)


def oof(key: str, n: int, folds_list, seeds: bool = False) -> np.ndarray | None:
    """Out-of-fold predictions (seed-averaged). After compaction (`compact`) they live in oof.npy as float16."""
    f16 = cache("stageA", key) / "oof.npy"
    if f16.is_file():
        return np.load(f16).astype(np.float32)
    P = np.full((n, 30), np.nan, dtype=np.float32)
    for k, _fit, _val, test in folds_list:
        ti = np.flatnonzero(test)
        if seeds:
            fs = [cache("stageA", key) / f"fold{k}_seed{s}.npy" for s in SEEDS]
            if not all(f.is_file() for f in fs):
                return None
            P[ti] = np.mean([np.load(f) for f in fs], axis=0)
        else:
            f = cache("stageA", key) / f"fold{k}.npy"
            if not f.is_file():
                return None
            P[ti] = np.load(f)
    return P


# ------------------------------------------------------------------ statistics


def paired(diff_rows, ts, alternative: str = "less") -> dict:
    r = C.nw_mean(C.daily_mean(diff_rows, ts))
    t = r["t"]
    r["p"] = float(stats.norm.cdf(t)) if alternative == "less" else float(stats.norm.sf(t))
    r["p_contra"] = float(stats.norm.sf(t)) if alternative == "less" else float(stats.norm.cdf(t))
    return r


def holm(ps: list[float]) -> list[float]:
    m = len(ps)
    order = np.argsort(ps)
    adj = np.zeros(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj.tolist()


def violations(P: np.ndarray) -> float:
    """Share of rows where a touch probability rises with k (fixed side and window)."""
    Q = P.reshape(len(P), 3, 5, 2)
    return float((np.diff(Q, axis=2) > 1e-6).any(axis=(1, 2, 3)).mean())


def _trial_t(rows_t: list[float]) -> list[float]:
    return [float(x) for x in rows_t if np.isfinite(x)]


def logged_trials() -> list[dict]:
    from ai_trader.research.fpt.glm import trials_path

    p = trials_path()
    if not p.is_file():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip() and json.loads(x).get("kind") == "trial"]


def log_trial_once(key: str, row: dict) -> None:
    from ai_trader.research.fpt.glm import log_trial

    if any(r.get("key") == key for r in logged_trials()):
        return
    log_trial({"kind": "trial", "key": key, **row})


def deflate(t_improve: float) -> dict:
    from ai_trader.research.nne.validity import deflated_t

    ts = [r["t_improve"] for r in logged_trials() if np.isfinite(r.get("t_improve", np.nan))]
    return deflated_t(t_improve, ts)


def test_stageA() -> dict:
    """Stage-A statistics for every hypothesis whose models are complete; writes out/s12_stageA.json."""
    d = build_data("is")
    ts, Y, n = d["ts"], d["Y"], len(d["ts"])
    fl = folds(ts)
    tls, viol, rel = {}, {}, {}
    for key in ("an", "at", "glm_l", "glm_h"):
        P = oof(key, n, fl)
        if P is not None:
            tls[key] = tls_rows(P, Y)
            viol[key] = violations(P)
            np.save(cache("stageA", key) / "tls.npy", tls[key])
    for key in [*NET_CFGS, "s2_touchonly", "s2_free"]:
        P = oof(key, n, fl, seeds=True)
        if P is not None:
            tls[key] = tls_rows(P, Y)
            viol[key] = violations(P)
            np.save(cache("stageA", key) / "tls.npy", tls[key])
    del rel
    out_p = C.sub("out") / "s12_stageA.json"
    res = json.loads(out_p.read_text(encoding="utf-8")) if out_p.is_file() else {"tests": {}}
    res.update({"updated": C.utc_now(), "mean_tls": {k: float(v.mean()) for k, v in tls.items()}, "violations": viol})
    T = res["tests"]
    # --- fpt_base (computed once; later runs keep the frozen numbers)
    if {"an", "at", "glm_l", "glm_h"} <= set(tls) and "H-FPT-1" not in T:
        h1 = paired(tls["at"] - tls["an"], ts)
        h2 = paired(tls["glm_l"] - tls["at"], ts)
        h3 = paired(tls["glm_h"] - 1.0025 * tls["glm_l"], ts)
        h3c = paired(tls["glm_h"] - 1.0025 * tls["glm_l"], ts, "greater")
        log_trial_once("at", {"hyp": "H-FPT-1", "model": "ANALYTIC-T", "t_improve": -h1["t"]})
        log_trial_once("glm_l", {"hyp": "H-FPT-2", "model": "GLM-L", "t_improve": -h2["t"]})
        log_trial_once("glm_h", {"hyp": "H-FPT-3", "model": "GLM-H", "t_improve": -h3["t"]})
        ps = [h1["p"], h2["p"], h3["p"]]
        hp = holm(ps)
        hc = holm([h1["p_contra"], h2["p_contra"], h3c["p"]])
        for i, (hid, r) in enumerate((("H-FPT-1", h1), ("H-FPT-2", h2), ("H-FPT-3", h3))):
            dfl = deflate(-r["t"])
            T[hid] = {"stat": r, "holm_p": hp[i], "holm_p_contra": hc[i], "deflated": dfl,
                      "pass": bool(hp[i] < 0.05 and dfl["p_deflated"] < 0.05)}
        T["H-FPT-3"]["glm_l_violation_rate"] = viol["glm_l"]
    # --- fpt_net
    base_ok = all(h in T for h in ("H-FPT-1", "H-FPT-2", "H-FPT-3"))
    if base_ok and all(k in tls for k in NET_CFGS) and "S2_chosen" not in res:
        cand = {"at": "H-FPT-1", "glm_l": "H-FPT-2", "glm_h": "H-FPT-3"}
        passed = [k for k, h in cand.items() if T[h]["pass"]]
        res["previous_step_for_S2"] = min(passed, key=lambda k: float(tls[k].mean())) if passed else "glm_l"
        for name in NET_CFGS:
            log_trial_once(name, {"hyp": "H-FPT-4", "model": name, "t_improve": -paired(tls[name] - tls["glm_l"], ts)["t"]})
        res["S2_chosen"] = min(NET_CFGS, key=lambda k: float(tls[k].mean()))
    if "S2_chosen" in res and "H-FPT-4" not in T and {"s2_touchonly", "s2_free"} <= set(tls):
        prev, best = res["previous_step_for_S2"], res["S2_chosen"]
        a = paired(tls[best] - tls[prev], ts)
        b = paired(tls[best] - tls["glm_l"], ts)
        iut = max(a["p"], b["p"])
        h4 = {"vs_prev": a, "vs_glm_l": b, "p": iut, "p_contra": a["p_contra"], "chosen": best, "prev": prev,
              "grid_mean_tls": {k: float(tls[k].mean()) for k in NET_CFGS}}
        T["H-FPT-4"] = h4
        if {"s2_touchonly", "s2_free"} <= set(tls):
            log_trial_once("s2_touchonly", {"hyp": "H-FPT-5", "model": "s2_touchonly", "t_improve": paired(tls["s2_touchonly"] - tls[best], ts)["t"]})
            log_trial_once("s2_free", {"hyp": "H-FPT-6", "model": "s2_free", "t_improve": -paired(tls[best] - 1.001 * tls["s2_free"], ts)["t"]})
            h5 = paired(tls[best] - tls["s2_touchonly"], ts)
            h6 = paired(tls[best] - 1.001 * tls["s2_free"], ts)
            h6c = paired(tls[best] - 1.001 * tls["s2_free"], ts, "greater")
            T["H-FPT-5"] = {"stat": h5, "p": h5["p"], "p_contra": h5["p_contra"]}
            T["H-FPT-6"] = {"stat": h6, "p": h6["p"], "p_contra": h6c["p"], "free_violation_rate": viol["s2_free"],
                            "hazard_violation_rate": viol[best]}
            ps = [h4["p"], h5["p"], h6["p"]]
            hp = holm(ps)
            hc = holm([h4["p_contra"], h5["p_contra"], h6["p_contra"]])
            for i, hid in enumerate(("H-FPT-4", "H-FPT-5", "H-FPT-6")):
                t_imp = -max(h4["vs_prev"]["t"], h4["vs_glm_l"]["t"]) if hid == "H-FPT-4" else -T[hid]["stat"]["t"]
                dfl = deflate(t_imp)
                T[hid].update({"holm_p": hp[i], "holm_p_contra": hc[i], "deflated": dfl,
                               "pass": bool(hp[i] < 0.05 and dfl["p_deflated"] < 0.05)})
    C.write_json(C.sub("out") / "s12_stageA.json", res)
    return res


# ------------------------------------------------------------------ stage B (one read)


def stageB_fit_predict(key: str, cfg: dict | None, dis: dict, dho: dict) -> np.ndarray:
    p = cache("stageB") / f"{key}.npy"
    if p.is_file():
        return np.load(p)
    ts = dis["ts"]
    fit, val = stageB_split(ts)
    sub = subsample(len(ts))
    fit_s, val_s = fit & sub, val & sub
    nh = len(dho["ts"])
    allh = np.arange(nh)
    tf = fit_at(dis, fit_s)
    if key == "an":
        P = pred_const(p_an(), nh)
    elif key == "at":
        P = pred_const(p_at(tf), nh)
    elif key == "glm_l":
        P = pred_glm_l(fit_glm_l(dis, fit_s, val_s, tf), dho, allh)
    elif key == "glm_h":
        P = pred_glm_h(fit_glm_h(dis, fit_s, val_s), dho, allh)
    else:
        st = standardise_stats(dis["X"], fit_s)
        Ps = []
        for seed in SEEDS:
            ps = cache("stageB") / f"{key}_seed{seed}.npy"
            if ps.is_file():
                Ps.append(np.load(ps))
                continue
            r = train_imp(dis, fit_s, val_s, cfg, seed, st)
            pr = net_predict(r["net"], dho, st, allh)
            np.save(ps, pr)
            C.write_json(ps.with_suffix(".json"), {"path": r["path"], "within_0.1pct_of_dense": r["within_0.1pct_of_dense"]})
            if seed == 0:
                import torch

                torch.save({"state": r["net"].state_dict(), "cfg": cfg, "mu": st[0], "sd": st[1]}, cache("stageB") / f"{key}_seed0.pt")
            Ps.append(pr)
        P = np.mean(Ps, axis=0).astype(np.float32)
    np.save(p, P.astype(np.float32))
    return P


def stageB() -> dict:
    """One clean_holdout read per stage-A-passing claim; LORD++ in registration order; Holm in family; result rows."""
    from ai_trader.research import hypotheses as HY
    from ai_trader.research.nne.validity import FDRStream

    A_ = json.loads((C.sub("out") / "s12_stageA.json").read_text(encoding="utf-8"))
    T = A_["tests"]
    need_base = any(T[h]["pass"] for h in ("H-FPT-1", "H-FPT-2", "H-FPT-3"))
    need_net = any(T[h]["pass"] for h in ("H-FPT-4", "H-FPT-5", "H-FPT-6"))
    out_p = C.sub("out") / "s12_stageB.json"
    res = json.loads(out_p.read_text(encoding="utf-8")) if out_p.is_file() else {"tests": {}}
    keys = set()
    # only the models a stage-A-passing claim needs are refitted and scored (fixed after the 13:08 run, which also
    # scored GLM-H for the failed H-FPT-3; see the diary)
    base_need = {"H-FPT-1": {"an", "at"}, "H-FPT-2": {"at", "glm_l"}, "H-FPT-3": {"glm_l", "glm_h"}}
    for h, ks in base_need.items():
        if T[h]["pass"]:
            keys |= ks
    best = A_.get("S2_chosen")
    prev = A_.get("previous_step_for_S2", "glm_l")
    if need_net:
        keys |= {best, prev, "glm_l"}
        if T["H-FPT-5"]["pass"]:
            keys.add("s2_touchonly")
        if T["H-FPT-6"]["pass"]:
            keys.add("s2_free")
    P = {}
    if keys:
        from ai_trader.research.fpt.labels import build_holdout

        if not any(C.sub("labels_ho").glob("*.parquet")):
            build_holdout("FPT S1-S2 stage B: confirm reads for stage-A-passing H-FPT-1..6")
        dho = build_data("ho")
        dis = build_data("is")
        for k in sorted(keys):
            cfg = None
            if k.startswith("s2_"):
                cfg = dict(NET_CFGS[best])
                if k == "s2_touchonly":
                    cfg["aux"] = False
                elif k == "s2_free":
                    cfg["head"] = "free"
            P[k] = stageB_fit_predict(k, cfg, dis, dho)
            print("stage B", k, flush=True)
        tsh, Yh = dho["ts"], dho["Y"]
        tl = {k: tls_rows(v, Yh) for k, v in P.items()}
        for k, v in tl.items():
            np.save(cache("stageB") / f"{k}_tls.npy", v)
        res["n_rows"], res["n_days"] = int(len(tsh)), int(len(np.unique(tsh // C.DAY)))
        res["mean_tls"] = {k: float(v.mean()) for k, v in tl.items()}
    # confirm p-values (p = 1 where stage A failed; holdout not read for that claim)
    conf = {}
    if T["H-FPT-1"]["pass"]:
        conf["H-FPT-1"] = (paired(tl["at"] - tl["an"], tsh), None)
    if T["H-FPT-2"]["pass"]:
        conf["H-FPT-2"] = (paired(tl["glm_l"] - tl["at"], tsh), None)
    if T["H-FPT-3"]["pass"]:
        conf["H-FPT-3"] = (paired(tl["glm_h"] - 1.0025 * tl["glm_l"], tsh), paired(tl["glm_h"] - 1.0025 * tl["glm_l"], tsh, "greater"))
    if need_net:
        a = paired(tl[best] - tl[prev], tsh)
        b = paired(tl[best] - tl["glm_l"], tsh)
        conf["H-FPT-4"] = ({"vs_prev": a, "vs_glm_l": b, "p": max(a["p"], b["p"]), "p_contra": a["p_contra"]}, None)
        if "s2_touchonly" in tl:
            conf["H-FPT-5"] = (paired(tl[best] - tl["s2_touchonly"], tsh), None)
        if "s2_free" in tl:
            conf["H-FPT-6"] = (paired(tl[best] - 1.001 * tl["s2_free"], tsh), paired(tl[best] - 1.001 * tl["s2_free"], tsh, "greater"))
    stream = FDRStream(C.sub("sealed") / "fdr_stream.jsonl")
    if not stream._rows():
        stream.register([f"H-FPT-{i}" for i in range(1, 16)], generation=1)
    fams = {"fpt_base": ("H-FPT-1", "H-FPT-2", "H-FPT-3"), "fpt_net": ("H-FPT-4", "H-FPT-5", "H-FPT-6")}
    for fam, hids in fams.items():
        if not all(h in T and "pass" in T[h] for h in hids):
            continue
        if all(h in res["tests"] for h in hids):
            continue
        ps, pcs = [], []
        for h in hids:
            if h in conf and T[h]["pass"]:
                st_, stc = conf[h]
                ps.append(float(st_["p"]))
                pcs.append(float(stc["p"] if stc is not None else st_["p_contra"]))
            else:
                ps.append(1.0)
                pcs.append(1.0)
        hp, hc = holm(ps), holm(pcs)
        for i, h in enumerate(hids):
            nxt = stream.next_untested()
            if nxt != h:
                raise RuntimeError(f"LORD++ order: next is {nxt}, not {h}")
            ev = stream.test(h, ps[i])
            ins_side = T[h]["stat"]["mean"] < 0 if "stat" in T[h] else (T[h]["vs_prev"]["mean"] < 0 and T[h]["vs_glm_l"]["mean"] < 0)
            if h in conf and T[h]["pass"]:
                verdict = "supports" if (ev["reject"] and hp[i] < 0.05 and ins_side) else ("contradicts" if hc[i] < 0.05 else "inconclusive")
            else:
                verdict = "inconclusive"
            res["tests"][h] = {"read": bool(h in conf and T[h]["pass"]), "confirm": conf.get(h, (None,))[0], "p": ps[i],
                               "holm_p": hp[i], "holm_p_contra": hc[i], "lord_pp_alpha_t": ev["alpha_t"],
                               "lord_pp_reject": ev["reject"], "verdict": verdict}
    C.write_json(out_p, res)
    _ = HY
    return res


# ------------------------------------------------------------------ result rows


def record_rows(segment: str) -> None:
    from ai_trader.research import hypotheses as HY

    data = "FPT hourly-tier labels (Bybit last 1h bars) on NNE's in-sample panel (universe L, 23 perps, snapshot 2026-12-04 22:40); src/ai_trader/research/fpt/s12.py"
    done = {(r["id"], r["segment"]) for r in HY.results() if r["id"].startswith("H-FPT-")}
    if segment == "llm_in_sample":
        T = json.loads((C.sub("out") / "s12_stageA.json").read_text(encoding="utf-8"))["tests"]
        for h, t in T.items():
            if (h, segment) in done or "pass" not in t:
                continue
            v = "supports" if t["pass"] else ("contradicts" if t["holm_p_contra"] < 0.05 else "inconclusive")
            HY.record(h, segment, v, t, note="FPT stage A: purged blocked 5-fold CV on llm_in_sample (t + 24 h <= 2026-07-01), "
                      "identical rows, daily paired TLS difference, NW lag 5, one-sided; Holm in family; deflation over FPT trials",
                      data=data)
    else:
        B = json.loads((C.sub("out") / "s12_stageB.json").read_text(encoding="utf-8"))["tests"]
        for h, t in B.items():
            if (h, segment) in done:
                continue
            note = ("FPT stage B: frozen in-sample refit, one clean_holdout read (origins 2026-07-01 .. 2026-12-04 21:00, labels "
                    "closed by 2026-12-05 21:00); LORD++ (FPT stream) and Holm in family") if t["read"] else \
                   "FPT: stage A did not pass, so clean_holdout was not read (registered rule); enters LORD++ with p = 1"
            HY.record(h, segment, t["verdict"], t, note=note, data=data)


def compact() -> None:
    """Disk: keep seed-averaged out-of-fold predictions as float16 oof.npy for GLM-L, GLM-H, the chosen S2 config and the two
    ablations; for the analytic models and the non-chosen S2 configs keep only tls.npy, the fold jsons and fold-4 models.
    Run only after the stage-A statistics are frozen (s12_stageA.json)."""
    d = build_data("is")
    n = len(d["ts"])
    fl = folds(d["ts"])
    A_ = json.loads((C.sub("out") / "s12_stageA.json").read_text(encoding="utf-8"))
    keep = {"glm_l", "glm_h", A_["S2_chosen"], "s2_touchonly", "s2_free"}
    for key in ("an", "at", "glm_l", "glm_h", *NET_CFGS, "s2_touchonly", "s2_free"):
        dr = cache("stageA", key)
        seeds = key.startswith("s2_")
        if key in keep and not (dr / "oof.npy").is_file():
            P = oof(key, n, fl, seeds=seeds)
            if P is None:
                continue
            np.save(dr / "oof.npy", P.astype(np.float16))
        if (dr / "tls.npy").is_file() and ((dr / "oof.npy").is_file() or key not in keep):
            for f in dr.glob("fold*.npy"):
                f.unlink()
    print("compacted", flush=True)


# ------------------------------------------------------------------ plot-ready outputs (small)


def _reliability(P, Y, model, segment, nb=10) -> list[dict]:
    rows = []
    for hi, h in enumerate(C.H_HOURS):
        for ki, k in enumerate(C.K):
            cs = [(hi * 5 + ki) * 2, (hi * 5 + ki) * 2 + 1]
            p = P[:, cs].astype(np.float64).ravel()
            y = Y[:, cs].astype(np.float64).ravel()
            ok = np.isfinite(y) & np.isfinite(p)
            p, y = p[ok], y[ok]
            qs = np.unique(np.quantile(p, np.linspace(0, 1, nb + 1)))
            b = np.clip(np.searchsorted(qs, p, side="right") - 1, 0, max(len(qs) - 2, 0))
            for j in np.unique(b):
                m = b == j
                rows.append({"segment": segment, "model": model, "k": k, "h": h, "bin": int(j), "mean_pred": float(p[m].mean()),
                             "rate": float(y[m].mean()), "n": int(m.sum())})
    return rows


def _gains(tl: dict, ref: str, d: dict, segment: str) -> list[dict]:
    rows = []
    hour = (d["ts"] // C.HOUR) % 24
    vv = np.where(np.isfinite(d["v0vol"]), d["v0vol"], -1).astype(int)
    for model, v in tl.items():
        if model == ref:
            continue
        for gname, g in (("v0_vol", vv), ("hour_utc", hour)):
            for lv in np.unique(g):
                m = g == lv
                if lv < 0 or m.sum() < 100:
                    continue
                a, b = float(v[m].mean()), float(tl[ref][m].mean())
                st = C.nw_mean(C.daily_mean(v[m] - tl[ref][m], d["ts"][m]))
                rows.append({"segment": segment, "model": model, "ref": ref, "group": gname, "level": int(lv), "n": int(m.sum()),
                             "tls_model": a, "tls_ref": b, "gain_pct": 100 * (b - a) / b, "t_daily": st["t"]})
    return rows


def outputs() -> None:
    import torch

    out = C.sub("out")
    A_ = json.loads((out / "s12_stageA.json").read_text(encoding="utf-8"))
    best = A_.get("S2_chosen")
    d = build_data("is")
    n = len(d["ts"])
    fl = folds(d["ts"])
    keys = [("an", False), ("at", False), ("glm_l", False), ("glm_h", False)] + ([(best, True)] if best else [])
    rel, tl = [], {}
    for key, sd in keys:
        P = oof(key, n, fl, seeds=sd)
        if P is None:
            continue
        rel += _reliability(P, d["Y"], key, "llm_in_sample_cv")
        tl[key] = np.load(cache("stageA", key) / "tls.npy")
        del P
    gains = _gains(tl, "at", d, "llm_in_sample_cv")
    hb = cache("stageB")
    if (C.sub("cache") / "data_ho.npz").is_file():
        dho = build_data("ho")
        tlh = {}
        read = json.loads((out / "s12_stageB.json").read_text(encoding="utf-8"))["tests"]
        need = {"H-FPT-1": ("an", "at"), "H-FPT-2": ("at", "glm_l"), "H-FPT-3": ("glm_l", "glm_h")}
        allowed = {k for h, ks in need.items() if read.get(h, {}).get("read") for k in ks}
        for key, _sd in keys:
            f = hb / f"{key}.npy"
            if f.is_file() and key in allowed:
                P = np.load(f)
                rel += _reliability(P, dho["Y"], key, "clean_holdout")
                tlh[key] = tls_rows(P, dho["Y"])
        if "at" in tlh:
            gains += _gains(tlh, "at", dho, "clean_holdout")
    pl.DataFrame(rel).write_parquet(out / "s12_reliability.parquet")
    pl.DataFrame(gains).write_parquet(out / "s12_gain_by_group.parquet")
    # pruning path of every S2 config / fold / seed
    pr = []
    for name in [*NET_CFGS, "s2_touchonly", "s2_free"]:
        for f in sorted(cache("stageA", name).glob("fold*_seed*.json")):
            j = json.loads(f.read_text(encoding="utf-8"))
            for r in j["path"]:
                pr.append({"model": name, "fold": j["fold"], "seed": j["seed"], **r})
    if pr:
        pl.DataFrame(pr).write_parquet(out / "s2_pruning_path.parquet")
    # hazard surfaces for three example origins of fold 4 (calm, high vol, R9), chosen config, seed 0, round 5
    surf = []
    for mname in ([best, best.replace("bern", "nll")] if best else []):
        ck = cache("stageA", mname) / "fold4_seed0.pt"
        if not ck.is_file():
            continue
        blob = torch.load(ck, weights_only=False)
        net = net_class()(d["X"].shape[1], blob["cfg"])
        net.load_state_dict(blob["state"])
        net.eval()
        st = (blob["mu"], blob["sd"])
        test = fl[4][3]
        ti = np.flatnonzero(test)
        mid = ti[len(ti) // 2:]
        picks = {"calm (v0 vol low)": mid[d["v0vol"][mid] == 0][:1],
                 "high vol (not R9)": mid[(d["v0vol"][mid] == 2) & (d["cell"][mid] != 9)][:1],
                 "R9 liquidation cell": mid[d["cell"][mid] == 9][:1]}
        dg = np.round(np.arange(0.0, 6.01, 0.1), 2).astype(np.float32)
        tf = fit_at(d, fl[4][1] & subsample(n))
        for lab, idx in picks.items():
            if not len(idx):
                continue
            i = int(idx[0])
            x = torch.tensor(apply_std(d["X"], st, np.array([i])))
            with torch.no_grad():
                h = net.trunk(x)
                Lam = net.haz.cum_hazard(h, torch.tensor(dg)[None, None, :].expand(1, 2, -1))
                Pz = (1 - torch.exp(-Lam))[0].numpy()  # (2, L, J)
            vp = d["vprof"][i]
            for s_i, side in enumerate(C.SIDES):
                for li, dv in enumerate(dg):
                    for j, t in enumerate(GRID):
                        hh = 1 if t <= 1 else (4 if t <= 4 else 24)
                        pt = float(A.p_touch_t(dv / np.sqrt(vp[j]), tf[hh]["nu"], tf[hh]["c"])) if dv > 0 else 1.0
                        surf.append({"model": mname, "origin": lab, "ts": int(d["ts"][i]), "sym": int(d["sym"][i]), "side": side, "d_sig1": float(dv),
                                     "t_hours": int(t), "p_s2": float(Pz[s_i, li, j]), "p_analytic_t": pt})
    if surf:
        pl.DataFrame(surf).write_parquet(out / "s2_hazard_surface.parquet")
    print("outputs written", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "data":
        build_data("is")
    elif cmd == "base":
        stageA_base()
    elif cmd == "net":
        name = sys.argv[2]
        if name == "s2_touchonly" or name == "s2_free":
            best = json.loads((C.sub("out") / "s12_stageA.json").read_text(encoding="utf-8"))["S2_chosen"]
            cfg = dict(NET_CFGS[best])
            if name == "s2_touchonly":
                cfg["aux"] = False
            else:
                cfg["head"] = "free"
            stageA_net(name, cfg, reverse="rev" in sys.argv[3:])
        else:
            stageA_net(name, reverse="rev" in sys.argv[3:])
    elif cmd == "testA":
        print(json.dumps(test_stageA(), indent=1, default=C._js)[:6000])
    elif cmd == "recordA":
        record_rows("llm_in_sample")
    elif cmd == "stageB":
        print(json.dumps(stageB(), indent=1, default=C._js)[:6000])
    elif cmd == "recordB":
        record_rows("clean_holdout")
    elif cmd == "outputs":
        outputs()
    elif cmd == "compact":
        compact()
    _ = pl
