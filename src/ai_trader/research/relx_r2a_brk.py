"""RELX-R2a H-RELX-17: Donchian-20 breakouts on 4h / 1d universe-C bars with four common filters (volume, volatility
contraction, ADX, OI confirmation) as splits of the same events; date-clustered bootstrap and Romano-Wolf StepM.
Registered c2fbbe6.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.relx_r2a_brk
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from ai_trader.research import relx_r2a_data as R
from ai_trader.research.relx_r2a_acf import save

K = {"4h": 6, "1d": 5}
FILTERS = ("d1_volume", "d2_contraction", "d3_adx", "d4_oi")


def wilder(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    fin = np.flatnonzero(np.isfinite(x))
    if len(fin) <= n:
        return out
    s = fin[0]
    out[s + n - 1] = np.nanmean(x[s:s + n])
    for i in range(s + n, len(x)):
        xi = x[i] if np.isfinite(x[i]) else out[i - 1]
        out[i] = (out[i - 1] * (n - 1) + xi) / n
    return out


def adx(h, lo, c, n=14):
    up = np.r_[np.nan, np.diff(h)]
    dn = np.r_[np.nan, -np.diff(lo)]
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    pc = np.r_[np.nan, c[:-1]]
    tr = np.nanmax(np.column_stack([h - lo, np.abs(h - pc), np.abs(lo - pc)]), 1)
    atr = wilder(tr, n)
    pdi = 100 * wilder(pdm, n) / atr
    mdi = 100 * wilder(mdm, n) / atr
    dx = 100 * np.abs(pdi - mdi) / np.where(pdi + mdi > 0, pdi + mdi, np.nan)
    return wilder(dx, n), atr


def roll_max(a, w):
    from numpy.lib.stride_tricks import sliding_window_view as sw

    out = np.full(len(a), np.nan)
    if len(a) > w:
        out[w:] = np.max(sw(np.nan_to_num(a, nan=-np.inf), w), 1)[:-1]      # max of a[t-w .. t-1]
    return out


def roll_min(a, w):
    from numpy.lib.stride_tricks import sliding_window_view as sw

    out = np.full(len(a), np.nan)
    if len(a) > w:
        out[w:] = np.min(sw(np.nan_to_num(a, nan=np.inf), w), 1)[:-1]
    return out


def back_stats(a: np.ndarray, w: int):
    """mean / sd of a[t-w .. t-1]."""
    fin = np.isfinite(a)
    c = np.r_[0.0, np.cumsum(np.where(fin, a, 0))]
    c2 = np.r_[0.0, np.cumsum(np.where(fin, a * a, 0))]
    cn = np.r_[0, np.cumsum(fin)]
    i = np.arange(len(a))
    lo = np.maximum(0, i - w)
    n = cn[i] - cn[lo]
    mu = (c[i] - c[lo]) / np.maximum(n, 1)
    var = (c2[i] - c2[lo]) / np.maximum(n, 1) - mu * mu
    ok = n >= int(0.8 * w)
    return np.where(ok, mu, np.nan), np.where(ok, np.sqrt(np.maximum(var, 1e-12)), np.nan)


def events(tf: str) -> pl.DataFrame:
    step = R.TF_MS[tf]
    k = K[tf]
    slots = 42 if tf == "4h" else 7
    out = []
    for s, g in R.iter_syms(tf, ["sym", "ts", "open", "high", "low", "close", "turnover", "member", "r", "sig"]):
        g = g.sort("ts")
        ts0 = g["ts"].to_numpy().astype(np.int64)
        i = (ts0 - ts0[0]) // step
        n = int(i[-1]) + 1

        def grid(c, fill=np.nan, dt=float):
            o = np.full(n, fill, dtype=dt)
            o[i] = g[c].to_numpy()
            return o

        h, lo, c, tv, r, sig = (grid(x) for x in ("high", "low", "close", "turnover", "r", "sig"))
        mem = grid("member", False, bool)
        ts = ts0[0] + np.arange(n) * step
        if n < 150:
            continue
        hh, ll = roll_max(h, 20), roll_min(lo, 20)
        up = c > hh
        dn = c < ll
        inside = ~(up | dn) & np.isfinite(hh)
        prev5 = np.zeros(n, bool)
        prev5[5:] = np.all(np.lib.stride_tricks.sliding_window_view(inside, 5)[:-1], 1)
        # filters
        lt = np.log(np.where(tv > 0, tv, np.nan))
        slot = ((ts // step) % slots) if tf == "4h" else (((ts // R.DAY) + 3) % 7)
        adj = np.full(n, np.nan)
        per = int(90 * R.DAY // step)
        for sl in range(slots):
            ix = np.flatnonzero(slot == sl)
            v = lt[ix]
            fin = np.isfinite(v)
            cs = np.r_[0.0, np.cumsum(np.where(fin, v, 0))]
            cn = np.r_[0, np.cumsum(fin)]
            m = per // slots
            j = np.arange(len(ix))
            lo_ = np.maximum(0, j - m)
            mu = (cs[j] - cs[lo_]) / np.maximum(cn[j] - cn[lo_], 1)
            adj[ix] = np.where(cn[j] - cn[lo_] >= max(3, m // 2), v - mu, np.nan)
        mu50, sd50 = back_stats(adj, 50)
        volz = (adj - mu50) / sd50
        ad, atr14 = adx(h, lo, c, 14)
        pc = np.r_[np.nan, c[:-1]]
        tr = np.nanmax(np.column_stack([h - lo, np.abs(h - pc), np.abs(lo - pc)]), 1)
        ratio = wilder(tr, 20) / wilder(tr, 100)
        rk = R.trailing_rank(ratio, int(365 * R.DAY // step), 50)
        cts = ts + step
        of = R.oi_features(s, cts)
        dl = of["dloi"] if tf == "4h" else of["dloi24"]
        dlr = R.trailing_rank(dl, per, 20)
        # outcomes
        fwd = np.full(n, np.nan)
        cr = np.r_[0.0, np.cumsum(np.nan_to_num(r))]
        fin = np.r_[0, np.cumsum(np.isfinite(r))]
        idx = np.arange(n - k)
        full = (fin[idx + k + 1] - fin[idx + 1]) == k
        fwd[: n - k] = np.where(full, cr[idx + k + 1] - cr[idx + 1], np.nan)
        for side, ev in ((1, up), (-1, dn)):
            e = np.flatnonzero(ev & prev5 & mem & np.isfinite(sig) & np.isfinite(fwd))
            if len(e) == 0:
                continue
            cont = np.zeros(len(e))
            for q, t in enumerate(e):
                sg = sig[t]
                for j in range(1, k + 1):
                    if side == 1:
                        fav, adv = math.log(h[t + j] / c[t]), math.log(c[t] / lo[t + j])
                    else:
                        fav, adv = math.log(c[t] / lo[t + j]), math.log(h[t + j] / c[t])
                    if adv >= sg:
                        break
                    if fav >= sg:
                        cont[q] = 1
                        break
            ttm1 = np.maximum(e - 1, 0)
            out.append(pl.DataFrame({
                "sym": s, "ts": ts[e], "side": side, "y": side * fwd[e] / (sig[e] * math.sqrt(k)), "cont": cont,
                "d1_volume": volz[e] > 1.5, "d2_contraction": rk[ttm1] <= 1 / 3, "d3_adx": ad[ttm1] > 25,
                "d4_oi": (dl[e] > 0) & (dlr[e] > 0.5),
                "d1_ok": np.isfinite(volz[e]), "d2_ok": np.isfinite(rk[ttm1]), "d3_ok": np.isfinite(ad[ttm1]), "d4_ok": np.isfinite(dl[e]) & np.isfinite(dlr[e])}))
    return pl.concat(out)


def run(B: int = 999) -> dict:
    rng = np.random.default_rng(20261221)
    out = {"id": "H-RELX-17", "cells": [], "tables": {}}
    cells = []
    for tf in ("4h", "1d"):
        E = events(tf)
        E = E.with_columns((pl.col("ts") // R.DAY).alias("day"), pl.Series("seg", R.segment(E["ts"].to_numpy())))
        out["tables"][f"events_{tf}"] = {f"{sd}_{sg}": int(E.filter((pl.col("side") == sd) & (pl.col("seg") == sg)).height)
                                         for sd in (1, -1) for sg in (0, 1)}
        for side in (1, -1):
            for fi, fn in enumerate(FILTERS):
                cells.append((tf, side, fn, E.filter((pl.col("side") == side) & pl.col(f"d{fi + 1}_ok"))))
    # bootstrap per segment: day-clustered resampling within each cell (independent draws per cell share the same day
    # multiset where possible: resample the union of event days once per replication)
    res = {}
    for sg, segn in enumerate(("IS", "HO")):
        alld = np.unique(np.concatenate([c[3].filter(pl.col("seg") == sg)["day"].to_numpy() for c in cells]))
        obs = np.zeros((len(cells), 2))
        boot = np.zeros((B, len(cells), 2))
        info = []
        cntall = np.stack([np.bincount(rng.integers(0, len(alld), len(alld)), minlength=len(alld)) for _ in range(B)]).astype(float)
        for ci, (tf, side, fn, E) in enumerate(cells):
            e = E.filter(pl.col("seg") == sg)
            f = e[fn].to_numpy().astype(bool)
            y, ct, day = e["y"].to_numpy(), e["cont"].to_numpy(), e["day"].to_numpy()
            if f.sum() < 5:
                obs[ci] = np.nan
                boot[:, ci] = np.nan
                info.append({"n_all": len(e), "n_f": int(f.sum())})
                continue
            obs[ci] = [y[f].mean() - y.mean(), ct[f].mean() - ct.mean()]
            ud, inv = np.unique(day, return_inverse=True)
            sy = np.bincount(inv, y)
            sc = np.bincount(inv, ct)
            na = np.bincount(inv)
            fy = np.bincount(inv, y * f)
            fc = np.bincount(inv, ct * f)
            nf = np.bincount(inv, f.astype(float))
            cnt = cntall[:, np.searchsorted(alld, ud)]
            NA, NF = cnt @ na, cnt @ nf
            with np.errstate(invalid="ignore", divide="ignore"):
                b0 = np.where(NF > 0, cnt @ fy / NF - cnt @ sy / NA, np.nan)
                b1 = np.where(NF > 0, cnt @ fc / NF - cnt @ sc / NA, np.nan)
            boot[:, ci, 0], boot[:, ci, 1] = b0, b1
            info.append({"n_all": len(e), "n_f": int(f.sum()), "mean_all": float(y.mean()), "mean_f": float(y[f].mean()),
                         "cont_all": float(ct.mean()), "cont_f": float(ct[f].mean())})
        res[segn] = (obs, boot, info)
    # StepM (IS) per metric over the 16 cells; HO one-sided bootstrap p per cell and metric
    obs, boot, info = res["IS"]
    se = np.nanstd(boot, 0)
    tstat = obs / se
    adj = np.full(obs.shape, np.nan)
    adj_opp = np.full(obs.shape, np.nan)
    for m in range(2):
        for sign, store in ((1, adj), (-1, adj_opp)):
            t = sign * tstat[:, m]
            tb = sign * (boot[:, :, m] - obs[None, :, m]) / se[None, :, m]
            order = [j for j in np.argsort(-t) if np.isfinite(t[j])]
            run_p = 0.0
            remaining = list(order)
            for j in order:
                mx = np.nanmax(tb[:, remaining], 1)
                p = (1 + np.sum(mx >= t[j])) / (len(mx) + 1)
                run_p = max(run_p, p)
                store[j, m] = run_p
                remaining.remove(j)
    oh, bh, ih = res["HO"]
    p_ho = np.full(oh.shape, np.nan)
    p_ho_opp = np.full(oh.shape, np.nan)
    for ci in range(len(cells)):
        for m in range(2):
            b = bh[:, ci, m]
            b = b[np.isfinite(b)]
            if len(b) and np.isfinite(oh[ci, m]):
                p_ho[ci, m] = (1 + np.sum(b - oh[ci, m] >= oh[ci, m])) / (len(b) + 1)
                p_ho_opp[ci, m] = (1 + np.sum(b - oh[ci, m] <= oh[ci, m])) / (len(b) + 1)
    for ci, (tf, side, fn, _) in enumerate(cells):
        cell = {"cell": f"{fn}_{tf}_{'long' if side == 1 else 'short'}", "filter": fn, "sign": 1, "claim": True, "rule": "stepm",
                "IS": {"est": float(obs[ci, 0]), "est_cont": float(obs[ci, 1]), "t_mean": float(tstat[ci, 0]), "t_cont": float(tstat[ci, 1]),
                       "p_stepm_mean": float(adj[ci, 0]), "p_stepm_cont": float(adj[ci, 1]),
                       "p": float(np.nanmax(adj[ci])), "p_opp": float(np.nanmin(adj_opp[ci])), **info[ci]},
                "HO": {"est": float(oh[ci, 0]), "est_cont": float(oh[ci, 1]), "p_mean": float(p_ho[ci, 0]), "p_cont": float(p_ho[ci, 1]),
                       "p": float(np.nanmax(p_ho[ci])), "p_opp": float(np.nanmin(p_ho_opp[ci])), **ih[ci]}}
        out["cells"].append(cell)
    save("H-RELX-17", out)
    return out


if __name__ == "__main__":
    run()
