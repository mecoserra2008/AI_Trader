"""MODX stage 3: sequence models (registered 24fd338, research/hypotheses_pending/MODX_S3.yaml).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.modx.stage3 cfg <group> <fold> <cfg_id>
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.modx.stage3 ridge <group> <fold> <W> <scaling>

One process per (group, fold, config) trains the 3 seeds and writes predictions on the fold's test rows.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import sys
import time
from datetime import UTC, datetime

import numpy as np
import polars as pl
from scipy import special, stats

from ai_trader.research.modx import data as D
from ai_trader.research.modx import harness as H
from ai_trader.research.modx import stage1 as S

OUT = D.OUT / "stage3"
CONFIGS = [  # (architecture, window, scaling, loss) - the registered seeded draw
    ("LSTM", 24, "revin", "huber"), ("LSTM", 96, "rg", "huber"), ("LSTM", 336, "rg", "tnll"),
    ("GRU", 24, "gz", "focal"), ("GRU", 96, "rg", "huber"), ("GRU", 336, "gz", "tnll"),
    ("TCN", 24, "gz", "huber"), ("TCN", 96, "gz", "focal"), ("TCN", 336, "gz", "huber"),
    ("TRF", 24, "gz", "focal"), ("TRF", 96, "gz", "focal"), ("TRF", 336, "revin", "huber"),
    ("DLINEAR", 24, "revin", "focal"), ("DLINEAR", 96, "gz", "focal"), ("DLINEAR", 336, "rg", "focal"),
    ("NLINEAR", 24, "gz", "huber"), ("NLINEAR", 96, "gz", "tnll"), ("NLINEAR", 336, "revin", "tnll"),
    ("PATCHTST", 24, "revin", "tnll"), ("PATCHTST", 96, "rg", "focal"), ("PATCHTST", 336, "gz", "focal"),
    ("NBEATS", 24, "gz", "huber"), ("NBEATS", 96, "revin", "tnll"), ("NBEATS", 336, "rg", "focal"),
]
SEEDS = (1, 2, 3)
GROUPS = {"crypto_4h": (D.CRYPTO, "4h"), "tradfi_1d": (D.TRADFI, "1d")}
F1 = {"crypto_4h": (datetime(2025, 1, 1, tzinfo=UTC), H.CUTOFF), "tradfi_1d": (datetime(2018, 1, 1, tzinfo=UTC), H.CUTOFF)}
BAR_MS = {"4h": 4 * 3_600_000, "1d": 86_400_000}
EPOCH_N, MAX_EP, PATIENCE, BATCH, LR, WD = 12_000, 15, 3, 256, 1e-3, 1e-4


def cfg_id(c) -> str:
    return f"{c[0]}-{c[1]}-{c[2]}-{c[3]}"


# ====================================================================================================== data
def panel(group: str) -> dict:
    syms, fq = GROUPS[group]
    X, y, lab, sym, row, start, warm = [], [], [], [], [], [], []
    off = 0
    for s in syms:
        d = D.load(s, fq)
        z = d["z"].to_numpy()
        sp = np.r_[np.nan, d["sigma_next"].to_numpy()[:-1]]       # sigma_{t|t-1}
        g = np.clip(np.log(d["gk"].to_numpy() / sp**2), -10, 10)
        lvr = np.log(d["sigma_next"].to_numpy() / S.ewma_sigma(d["ret"].to_numpy(), 0.99))
        ch = np.column_stack([z, g, d["s_zoo"].to_numpy(), lvr]).astype(np.float32)
        T = len(z)
        yz = (d["fwd_ret"].to_numpy() / d["sigma_next"].to_numpy()).astype(np.float32)
        cms = d["close_ms"].to_numpy()
        X.append(ch)
        y.append(yz)
        lab.append(np.r_[cms[1:], np.iinfo(np.int64).max])
        sym += [s] * T
        row.append(np.arange(T))
        start.append(np.full(T, off))
        warm.append(np.isfinite(ch).all(1) & np.isfinite(yz))
        off += T
    return {"X": np.vstack(X), "y": np.concatenate(y), "lab": np.concatenate(lab), "sym": np.array(sym), "row": np.concatenate(row),
            "start": np.concatenate(start), "warm": np.concatenate(warm), "fq": fq}


def fold_rows(P: dict, group: str, fold: str, W: int) -> dict:
    n = len(P["y"])
    idx = np.arange(n)
    first = idx - W + 1
    ok = P["warm"] & (first >= P["start"])
    ok[ok] &= P["warm"][first[ok]]                                 # the whole window inside the warm span
    t0, t1 = F1[group]
    lo_ms, cut = int(t0.timestamp() * 1000), H.CUTOFF_MS
    lab = P["lab"]
    if fold == "F1":
        tr, te = ok & (lab < lo_ms), ok & (lab >= lo_ms) & (lab < cut)
    else:
        tr, te = ok & (lab < cut), ok & (lab >= cut) & (lab < np.iinfo(np.int64).max)
    tri = idx[tr]
    thr = np.quantile(lab[tri], 0.85)
    gap = 2 * BAR_MS[P["fq"]]
    core = tri[lab[tri] < thr - gap]
    val = tri[lab[tri] >= thr]
    return {"train": tri, "core": core, "val": val, "test": idx[te]}


def scaler(P: dict, rows: np.ndarray, kind: str):
    Xtr = P["X"][rows]
    if kind == "gz":
        mu, sd = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0) + 1e-8
        return lambda A: ((A - mu) / sd).astype(np.float32)
    if kind == "rg":
        srt = [np.sort(Xtr[:, j][np.isfinite(Xtr[:, j])]) for j in range(Xtr.shape[1])]

        def f(A):
            out = np.empty_like(A, dtype=np.float32)
            for j, s in enumerate(srt):
                u = (np.searchsorted(s, A[:, j], side="right") + 0.5) / (len(s) + 1.0)
                out[:, j] = stats.norm.ppf(np.clip(u, 1e-4, 1 - 1e-4))
            return out
        return f
    return lambda A: A.astype(np.float32)                          # revin: per-window inside gather


def gather(Xs: np.ndarray, idx: np.ndarray, W: int, revin: bool) -> np.ndarray:
    win = Xs[idx[:, None] + np.arange(-W + 1, 1)[None, :]]         # (B, W, C)
    if revin:
        m = win.mean(1, keepdims=True)
        s = win.std(1, keepdims=True) + 1e-5
        win = (win - m) / s
    return np.nan_to_num(win, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


# ====================================================================================================== training
def train_one(arch, W, scaling, loss, seed, P, R, Xs) -> dict:
    import torch

    from ai_trader.research.modx import stage3_nets as N

    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", 2)))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    lossf, Hd = N.LOSSES[loss]
    net = N.make(arch, Xs.shape[1], Hd, W)
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
    micro = 64 if (arch in ("TRF", "LSTM", "GRU") and W >= 336) else BATCH     # gradient accumulation to 256 (RAM cap)
    revin = scaling == "revin"
    y = P["y"]

    def batches(rows, shuffle):
        rows = rng.permutation(rows) if shuffle else rows
        for i in range(0, len(rows), micro):
            yield rows[i:i + micro]

    def evaluate(rows):
        net.eval()
        outs = []
        with torch.no_grad():
            for b in batches(rows, False):
                outs.append(net(torch.from_numpy(gather(Xs, b, W, revin))).numpy())
        return np.concatenate(outs)

    def vloss(rows):
        o = torch.from_numpy(evaluate(rows))
        return float(lossf(o, torch.from_numpy(y[rows])).item())

    best, best_ep, best_state, bad, hist = np.inf, 0, None, 0, []
    core = R["core"]
    for ep in range(1, MAX_EP + 1):
        net.train()
        samp = rng.choice(core, size=min(EPOCH_N, len(core)), replace=False)
        acc = max(1, BATCH // micro)
        opt.zero_grad()
        for k, b in enumerate(batches(samp, True)):
            out = net(torch.from_numpy(gather(Xs, b, W, revin)))
            l = lossf(out, torch.from_numpy(y[b])) / acc
            l.backward()
            if (k + 1) % acc == 0:
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
                opt.zero_grad()
        v = vloss(R["val"])
        hist.append(v)
        if v < best - 1e-6:
            best, best_ep, bad = v, ep, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    net.load_state_dict(best_state)
    ov, ot = evaluate(R["val"]), evaluate(R["test"])
    return {"val_out": ov, "test_out": ot, "best_epoch": best_ep, "epochs": len(hist), "val_hist": hist, "n_params": N.n_params(net)}


def heads(loss: str, ov, ot, yv):
    """-> (test density (m, s, nu) arrays or None, test P(up) Platt-calibrated on validation)."""
    from sklearn.linear_model import LogisticRegression

    if loss == "tnll":
        f = lambda o: (o[:, 0], np.logaddexp(0.0, o[:, 1]) + 1e-3, 2.1 + np.logaddexp(0.0, o[:, 2]))
        mv, sv, nv = f(ov)
        mt, st_, nt = f(ot)
        pv, pt = 1 - stats.t.cdf(-mv / sv, nv), 1 - stats.t.cdf(-mt / st_, nt)
        dens = (mt, st_, nt)
    elif loss == "huber":
        res = yv - ov[:, 0]
        nu, _, sc = stats.t.fit(res, floc=0)
        nu = max(nu, 3.0)
        pv, pt = 1 - stats.t.cdf(-ov[:, 0] / sc, nu), 1 - stats.t.cdf(-ot[:, 0] / sc, nu)
        dens = (ot[:, 0], np.full(len(ot), sc), np.full(len(ot), nu))
    else:
        pv, pt = special.expit(ov[:, 0]), special.expit(ot[:, 0])
        dens = None
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    lr = LogisticRegression(C=1e4).fit(lg(pv)[:, None], (yv > 0).astype(int))
    return dens, lr.predict_proba(lg(pt)[:, None])[:, 1]


def run_cfg(group: str, fold: str, cid: str) -> None:
    c = next(x for x in CONFIGS if cfg_id(x) == cid)
    arch, W, scaling, loss = c
    out_p = OUT / group / fold / f"{cid}.parquet"
    if out_p.exists() or (group == "tradfi_1d" and loss == "focal"):
        return
    out_p.parent.mkdir(parents=True, exist_ok=True)
    P = panel(group)
    R = fold_rows(P, group, fold, W)
    Xs = scaler(P, R["train"], scaling)(P["X"])
    yv, yt = P["y"][R["val"]], P["y"][R["test"]]
    logs, dens, pups = [], [], []
    for seed in SEEDS:
        t0 = time.time()
        r = train_one(arch, W, scaling, loss, seed, P, R, Xs)
        d, p = heads(loss, r["val_out"], r["test_out"], yv)
        dens.append(d)
        pups.append(p)
        logs.append({"seed": seed, "best_epoch": r["best_epoch"], "epochs": r["epochs"], "val_hist": r["val_hist"],
                     "n_params": r["n_params"], "secs": round(time.time() - t0, 1)})
        print(f"  {group} {fold} {cid} seed {seed}: best epoch {r['best_epoch']}/{r['epochs']} {time.time() - t0:.0f}s", flush=True)
    te = R["test"]
    cols = {"sym": P["sym"][te], "row": P["row"][te].astype(np.int64), "label_ms": P["lab"][te],
            "segment": np.where(P["lab"][te] < H.CUTOFF_MS, "llm_in_sample", "clean_holdout"), "y": yt.astype(np.float64),
            "pup": np.mean(pups, 0)}
    for k, p in enumerate(pups):
        cols[f"pup_s{k + 1}"] = p
    if dens[0] is not None:
        M = H.Mixture(np.full((len(te), 3), 1 / 3), np.column_stack([d[0] for d in dens]), np.column_stack([d[1] for d in dens]),
                      np.column_stack([d[2] for d in dens]))
        cols["ls"] = M.logpdf(yt.astype(float))
        cols["pit"] = M.cdf(yt.astype(float))
        for k, d in enumerate(dens):
            cols[f"ls_s{k + 1}"] = stats.t.logpdf((yt - d[0]) / d[1], d[2]) - np.log(d[1])
    pl.DataFrame(cols).write_parquet(out_p)
    (out_p.with_suffix(".json")).write_text(json.dumps({"cfg": cid, "group": group, "fold": fold, "n_train": int(len(R["train"])),
                                                        "n_core": int(len(R["core"])), "n_val": int(len(R["val"])), "n_test": int(len(te)),
                                                        "fits": logs}, indent=1), encoding="utf-8")
    print(f"{group} {fold} {cid} done", flush=True)


# ====================================================================================================== ridge baselines
def run_ridge(group: str, fold: str, W: int, scaling: str) -> None:
    from sklearn.linear_model import LogisticRegression, Ridge

    out_p = OUT / group / fold / f"RIDGE-{W}-{scaling}.parquet"
    if out_p.exists():
        return
    out_p.parent.mkdir(parents=True, exist_ok=True)
    P = panel(group)
    R = fold_rows(P, group, fold, W)
    Xs = scaler(P, R["train"], scaling)(P["X"])
    rng = np.random.default_rng(7)
    core = rng.choice(R["core"], size=min(20_000, len(R["core"])), replace=False)
    Xc = gather(Xs, core, W, scaling == "revin").reshape(len(core), -1)
    yc = P["y"][core].astype(float)
    Xv = gather(Xs, R["val"], W, scaling == "revin").reshape(len(R["val"]), -1)
    yv = P["y"][R["val"]].astype(float)
    best = None
    for a in (1.0, 10.0, 100.0, 1000.0, 10000.0):
        m = Ridge(alpha=a).fit(Xc, yc)
        e = float(np.mean((yv - m.predict(Xv)) ** 2))
        best = (e, a, m) if best is None or e < best[0] else best
    mm = best[2]
    res = yc - mm.predict(Xc)
    best_v = None
    for a in (10.0, 100.0, 1000.0, 10000.0):
        v = Ridge(alpha=a).fit(Xc, np.log(res**2 + 1e-6))
        rv = yv - mm.predict(Xv)
        fv = np.exp(v.predict(Xv))
        e = float(np.mean(np.log(fv) + rv**2 / fv))
        best_v = (e, a, v) if best_v is None or e < best_v[0] else best_v
    vm = best_v[2]
    fc = np.exp(vm.predict(Xc))
    cfac = float(np.mean(res**2) / np.mean(fc))
    u = res / np.sqrt(cfac * fc)
    nu = max(float(stats.t.fit(u, floc=0)[0]), 3.0)
    lg = LogisticRegression(C=1.0, max_iter=500).fit(Xc, (yc > 0).astype(int))
    from sklearn.linear_model import LogisticRegression as LR2

    pv = lg.predict_proba(Xv)[:, 1]
    lgt = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    platt = LR2(C=1e4).fit(lgt(pv)[:, None], (yv > 0).astype(int))
    te = R["test"]
    ls, pit, pup = [], [], []
    for i in range(0, len(te), 4000):
        b = te[i:i + 4000]
        Xt = gather(Xs, b, W, scaling == "revin").reshape(len(b), -1)
        m = mm.predict(Xt)
        var = cfac * np.exp(vm.predict(Xt))
        sc = np.sqrt(var * (nu - 2) / nu)
        yt = P["y"][b].astype(float)
        ls.append(stats.t.logpdf((yt - m) / sc, nu) - np.log(sc))
        pit.append(stats.t.cdf((yt - m) / sc, nu))
        pup.append(platt.predict_proba(lgt(lg.predict_proba(Xt)[:, 1])[:, None])[:, 1])
    pl.DataFrame({"sym": P["sym"][te], "row": P["row"][te].astype(np.int64), "label_ms": P["lab"][te],
                  "segment": np.where(P["lab"][te] < H.CUTOFF_MS, "llm_in_sample", "clean_holdout"), "y": P["y"][te].astype(np.float64),
                  "ls": np.concatenate(ls), "pit": np.concatenate(pit), "pup": np.concatenate(pup)}).write_parquet(out_p)
    print(f"{group} {fold} RIDGE-{W}-{scaling} done (alpha mean {best[1]}, var {best_v[1]}, nu {nu:.2f})", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "cfg":
        run_cfg(a[1], a[2], a[3])
    elif a[0] == "ridge":
        run_ridge(a[1], a[2], int(a[3]), a[4])
