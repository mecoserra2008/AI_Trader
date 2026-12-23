"""MODX stage 3b (registered b64359c, research/hypotheses_pending/MODX_S3B.yaml): robustness of the NLinear-t density
result and the predictions used by the decision tests.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.modx.stage3b nn <fold> <ARCH> <W> <scaling> <h> <max_ep> <patience> [save]
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.modx.stage3b lint <fold> <W> <scaling> <h>

Outputs data/research/modx/stage3b/<fold>/<cell>.parquet with per-seed predictive parameters (m, s, nu) in z units.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import polars as pl
from scipy import optimize, special, stats

from ai_trader.research.modx import data as D
from ai_trader.research.modx import harness as H
from ai_trader.research.modx import stage1 as S1
from ai_trader.research.modx import stage3 as S3

OUT = D.OUT / "stage3b"
MODELS = D.ROOT / "data" / "models" / "modx"
GROUP = "crypto_4h"
BAR = 4 * 3_600_000
SEEDS = (1, 2, 3)


def panel(h: int) -> dict:
    """Stage-3 panel with the horizon-h target z_h = (ln c_{t+h} - ln c_t) / (sigma_{t+1|t} sqrt h), label at t+h."""
    P = S3.panel(GROUP)
    if h == 1:
        return P
    y = np.full(len(P["y"]), np.nan, dtype=np.float32)
    lab = np.full(len(P["y"]), np.iinfo(np.int64).max, dtype=np.int64)
    for s in D.CRYPTO:
        d = D.load(s, "4h")
        lc = np.log(d["close"].to_numpy())
        sn = d["sigma_next"].to_numpy()
        cms = d["close_ms"].to_numpy()
        T = len(lc)
        zh = np.full(T, np.nan)
        zh[: T - h] = (lc[h:] - lc[: T - h]) / (sn[: T - h] * math.sqrt(h))
        lb = np.r_[cms[h:], np.full(h, np.iinfo(np.int64).max)]
        idx = np.flatnonzero(P["sym"] == s)
        y[idx] = zh
        lab[idx] = lb
    P = dict(P, y=y, lab=lab)
    P["warm"] = P["warm"] & np.isfinite(y)
    return P


def fold_rows(P: dict, fold: str, W: int, h: int) -> dict:
    R = S3.fold_rows(P, GROUP, fold, W)
    if h > 1:                                     # purge h bars + 1 embargo before the validation block
        lab = P["lab"]
        thr = np.quantile(lab[R["train"]], 0.85)
        R["core"] = R["train"][lab[R["train"]] < thr - (h + 1) * BAR]
    return R


# ====================================================================================================== networks
def train_nn(arch, W, scaling, seed, P, R, Xs, max_ep, patience, save_path=None) -> dict:
    import torch

    from ai_trader.research.modx import stage3_nets as N

    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", 2)))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = N.make(arch, Xs.shape[1], 3, W)
    opt = torch.optim.Adam(net.parameters(), lr=S3.LR, weight_decay=S3.WD)
    micro = 64 if (arch in ("TRF", "LSTM", "GRU") and W >= 336) else S3.BATCH
    revin = scaling == "revin"
    y = P["y"]

    def evaluate(rows):
        net.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, len(rows), micro):
                outs.append(net(torch.from_numpy(S3.gather(Xs, rows[i:i + micro], W, revin))).numpy())
        return np.concatenate(outs)

    best, best_ep, best_state, bad, hist = np.inf, 0, None, 0, []
    for ep in range(1, max_ep + 1):
        net.train()
        samp = rng.permutation(rng.choice(R["core"], size=min(S3.EPOCH_N, len(R["core"])), replace=False))
        acc = max(1, S3.BATCH // micro)
        opt.zero_grad()
        for k, i in enumerate(range(0, len(samp), micro)):
            b = samp[i:i + micro]
            l = N.t_nll(net(torch.from_numpy(S3.gather(Xs, b, W, revin))), torch.from_numpy(y[b])) / acc
            l.backward()
            if (k + 1) % acc == 0:
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
                opt.zero_grad()
        v = float(N.t_nll(torch.from_numpy(evaluate(R["val"])), torch.from_numpy(y[R["val"]])).item())
        hist.append(v)
        if v < best - 1e-6:
            best, best_ep, bad = v, ep, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    if save_path is not None:
        torch.save(best_state, save_path)
    return {"val": evaluate(R["val"]), "test": evaluate(R["test"]), "best_epoch": best_ep, "epochs": len(hist), "val_hist": hist,
            "n_params": N.n_params(net)}


def t_params(o: np.ndarray):
    return o[:, 0], np.logaddexp(0.0, o[:, 1]) + 1e-3, 2.1 + np.logaddexp(0.0, o[:, 2])


def write_cell(name: str, fold: str, P: dict, R: dict, params: list, pv_list: list, logs: list, extra: dict | None = None) -> None:
    """params: per seed (m, s, nu) on the test rows; pv_list: per seed validation (m, s, nu) for Platt."""
    from sklearn.linear_model import LogisticRegression

    te = R["test"]
    yt = P["y"][te].astype(float)
    yv = P["y"][R["val"]].astype(float)
    K = len(params)
    M = H.Mixture(np.full((len(te), K), 1.0 / K), np.column_stack([p[0] for p in params]), np.column_stack([p[1] for p in params]),
                  np.column_stack([p[2] for p in params]))
    Mv = H.Mixture(np.full((len(yv), K), 1.0 / K), np.column_stack([p[0] for p in pv_list]), np.column_stack([p[1] for p in pv_list]),
                   np.column_stack([p[2] for p in pv_list]))
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    platt = LogisticRegression(C=1e4).fit(lg(Mv.p_up())[:, None], (yv > 0).astype(int))
    cols = {"sym": P["sym"][te], "row": P["row"][te].astype(np.int64), "label_ms": P["lab"][te],
            "segment": np.where(P["lab"][te] < H.CUTOFF_MS, "llm_in_sample", "clean_holdout"), "y": yt,
            "ls": M.logpdf(yt), "pit": M.cdf(yt), "pup": platt.predict_proba(lg(M.p_up())[:, None])[:, 1], "sd": np.sqrt(M.var())}
    for k, (m, s, nu) in enumerate(params):
        cols[f"m{k + 1}"], cols[f"s{k + 1}"], cols[f"nu{k + 1}"] = m, s, nu
    (OUT / fold).mkdir(parents=True, exist_ok=True)
    pl.DataFrame(cols).write_parquet(OUT / fold / f"{name}.parquet")
    (OUT / fold / f"{name}.json").write_text(json.dumps({"cell": name, "fold": fold, "n_train": int(len(R["train"])), "n_val": int(len(R["val"])),
                                                         "n_test": int(len(te)), "fits": logs, **(extra or {})}, indent=1, default=float), encoding="utf-8")
    print(f"{fold} {name} done", flush=True)


def run_nn(fold: str, arch: str, W: int, scaling: str, h: int, max_ep: int, patience: int, save: bool = False) -> None:
    name = f"{arch}-{W}-{scaling}-tnll-h{h}-e{max_ep}"
    if (OUT / fold / f"{name}.parquet").exists():
        return
    P = panel(h)
    R = fold_rows(P, fold, W, h)
    Xs = S3.scaler(P, R["train"], scaling)(P["X"])
    params, pvs, logs = [], [], []
    if save:
        MODELS.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        t0 = time.time()
        sp = MODELS / f"{name}-{fold}-s{seed}.pt" if save else None
        r = train_nn(arch, W, scaling, seed, P, R, Xs, max_ep, patience, sp)
        params.append(t_params(r["test"]))
        pvs.append(t_params(r["val"]))
        logs.append({"seed": seed, "best_epoch": r["best_epoch"], "epochs": r["epochs"], "val_hist": r["val_hist"], "n_params": r["n_params"],
                     "secs": round(time.time() - t0, 1)})
        print(f"  {fold} {name} seed {seed}: best {r['best_epoch']}/{r['epochs']} {time.time() - t0:.0f}s", flush=True)
    extra = {}
    if save:                                       # scaler statistics for the forward logger (gz only)
        Xtr = P["X"][R["train"]]
        extra["scaler"] = {"kind": scaling, "mu": np.nanmean(Xtr, 0).tolist(), "sd": (np.nanstd(Xtr, 0) + 1e-8).tolist()}
    write_cell(name, fold, P, R, params, pvs, logs, extra)


# ====================================================================================================== linear Student-t
def lint_fit(X: np.ndarray, y: np.ndarray, lam: float, theta0: np.ndarray | None = None):
    n, k = X.shape

    def f(th):
        a, b, c = th[:k], th[k:2 * k], th[2 * k]
        mu, ls = X @ a, np.clip(X @ b, -8, 8)
        sig = np.exp(ls)
        nu = 2.1 + np.logaddexp(0.0, c)
        x = (y - mu) / sig
        q = 1 + x * x / nu
        ll = special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * math.log(nu * math.pi) - ls - (nu + 1) / 2 * np.log(q)
        dmu = (nu + 1) * x / (sig * nu * q)
        dls = -1 + (nu + 1) * x * x / (nu * q)
        dnu = 0.5 * (special.digamma((nu + 1) / 2) - special.digamma(nu / 2) - 1 / nu - np.log(q) + (nu + 1) * x * x / (nu * nu * q))
        pen = lam * (np.sum(a[1:] ** 2) + np.sum(b[1:] ** 2))
        ga = -(X.T @ dmu) / n + 2 * lam * np.r_[0, a[1:]]
        gb = -(X.T @ dls) / n + 2 * lam * np.r_[0, b[1:]]
        gc = -np.sum(dnu) / n * special.expit(c)
        return -ll.mean() + pen, np.r_[ga, gb, gc]

    if theta0 is None:
        theta0 = np.zeros(2 * k + 1)
        theta0[0] = float(np.mean(y))
        theta0[k] = math.log(float(np.std(y)) + 1e-6)
        theta0[2 * k] = 1.0
    r = optimize.minimize(f, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 2000})
    return r.x, bool(r.success), int(r.nit)


def lint_predict(th: np.ndarray, X: np.ndarray):
    k = X.shape[1]
    return X @ th[:k], np.exp(np.clip(X @ th[k:2 * k], -8, 8)), np.full(len(X), 2.1 + float(np.logaddexp(0.0, th[2 * k])))


def run_lint(fold: str, W: int, scaling: str, h: int) -> None:
    name = f"LINT-{W}-{scaling}-h{h}"
    if (OUT / fold / f"{name}.parquet").exists():
        return
    P = panel(h)
    R = fold_rows(P, fold, W, h)
    Xs = S3.scaler(P, R["train"], scaling)(P["X"])
    rng = np.random.default_rng(11)
    core = rng.choice(R["core"], size=min(30_000 if W < 336 else 20_000, len(R["core"])), replace=False)   # RAM cap at W 336
    flat = lambda rows: np.c_[np.ones(len(rows), np.float32), S3.gather(Xs, rows, W, scaling == "revin").reshape(len(rows), -1)].astype(np.float64)
    Xc, yc = flat(core), P["y"][core].astype(float)
    Xv, yv = flat(R["val"]), P["y"][R["val"]].astype(float)
    best, th0, logs = None, None, []
    for lam in (1e-1, 1e-2, 1e-3, 1e-4):                     # strongest first, warm-starting the next
        t0 = time.time()
        th, ok, nit = lint_fit(Xc, yc, lam, th0)
        th0 = th
        m, s, nu = lint_predict(th, Xv)
        vll = float(np.mean(stats.t.logpdf((yv - m) / s, nu) - np.log(s)))
        logs.append({"lambda": lam, "val_ll": vll, "converged": ok, "iters": nit, "nu": float(nu[0]), "secs": round(time.time() - t0, 1)})
        print(f"  {fold} {name} lambda {lam}: val ll {vll:.5f} ({nit} it)", flush=True)
        if best is None or vll > best[0]:
            best = (vll, lam, th)
    del Xc
    th = best[2]
    pt = []
    for i in range(0, len(R["test"]), 4000):
        pt.append(lint_predict(th, flat(R["test"][i:i + 4000])))
    params = (np.concatenate([p[0] for p in pt]), np.concatenate([p[1] for p in pt]), np.concatenate([p[2] for p in pt]))
    write_cell(name, fold, P, R, [params], [lint_predict(th, Xv)], logs, {"lambda": best[1]})


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "nn":
        run_nn(a[1], a[2], int(a[3]), a[4], int(a[5]), int(a[6]), int(a[7]), save=len(a) > 8 and a[8] == "save")
    elif a[0] == "lint":
        run_lint(a[1], int(a[2]), a[3], int(a[4]))
