"""DCX baseline: long-only cross-sectional momentum among trend-intact names, per tier x timeframe (H-DCX-11 / 12).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.dcx_xs run --set T1 --tf 1m 5m 15m 1h 4h   -> data/research/dcx/xs/<set>_<tf>.npz

Registered rules: every 25 bars (UTC epoch grid), among the tier's eligible names (24h turnover >= $300k, tier on the
signal day) with close > EMA50 and EMA20 > EMA50 ("trend intact"), long the top k by trailing L-bar log return,
L {25, 100} x k {1, 3, 5} (k < tier size; T1 k = 1), held 25 bars. Signal at the grid bar's close, fill at the next bar's
open, exit at the open 25 bars later; a name kept from one period to the next pays no exit/entry cost in between. Costs per
side as the DC engine (taker 5.5 bp + ALTWK half-spread + impact + 2 bp), funding at each settlement crossed. R-units =
net log return / (1.5 sigma_hat sqrt(25)) (the DC engine's delta_L scale). Reference book (not selected): equal-weight long
of all eligible tier names, same grid. Output: daily stats [variant, tier cell, segment, day, NS] in the atx-dcx layout.
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import polars as pl
from scipy.signal import lfilter

from ai_trader.research import altwk_data as A
from ai_trader.research import dcx_eval as E
from ai_trader.research import dcx_study as S

XS = S.OUT / "xs"
HOLD = 25
VARIANTS = [(L, k) for L in (25, 100) for k in (1, 3, 5)]
CELL_CODES = {"T1": [1], "T2": [2], "T3": [3], "T4": [4], "T5": [5, 6], "T5i": [6]}
TAKER, SLIP, QUSD = 5.5e-4, 2.0e-4, 300.0


def bars(tf: str, sym: str) -> pl.DataFrame | None:
    sp = S.src_for(tf, sym)
    if sp is None:
        return None
    src, p = sp
    d = pl.read_parquet(p).sort("ts")
    sm, tm = E.BAR_MS[src], E.BAR_MS[tf]
    if tm == sm:
        return d
    f = tm // sm
    g = d.with_columns((pl.col("ts") // tm * tm).alias("b")).group_by("b").agg(
        pl.len().alias("n"), pl.col("open").first(), pl.col("high").max(), pl.col("low").min(), pl.col("close").last(),
        pl.col("volume").sum(), pl.col("turnover").sum()).filter(pl.col("n") == f).sort("b")
    return g.rename({"b": "ts"}).drop("n")


def ema(x: np.ndarray, span: int) -> np.ndarray:
    a = 2.0 / (span + 1.0)
    y, _ = lfilter([a], [1, -(1 - a)], x, zi=[(1 - a) * x[0]])
    return y


def features(tf: str, sym: str, tier_row: np.ndarray, fund: pl.DataFrame | None) -> dict | None:
    d = bars(tf, sym)
    if d is None or d.height < 200:
        return None
    bm = E.BAR_MS[tf]
    ts = d["ts"].to_numpy()
    o, c, turn = d["open"].to_numpy(), d["close"].to_numpy(), d["turnover"].to_numpy()
    x = np.log(c)
    r = np.r_[0.0, np.diff(x)]
    r2 = r ** 2
    r2[0] = r2[1] if len(r2) > 1 and r2[1] > 0 else 1e-6
    var, _ = lfilter([0.03], [1, -0.97], r2, zi=[0.97 * r2[0]])
    sig = np.sqrt(var)
    e20, e50 = ema(c, 20), ema(c, 50)
    bpd = 86_400_000 / bm
    cs = np.cumsum(turn)
    w = int(round(bpd))
    t24 = cs - np.r_[np.zeros(w), cs[:-w]] if len(cs) > w else cs
    t24 = np.maximum(t24, 1.0)
    hs = 0.5 * np.exp(6.21 - 0.309 * np.log(t24)) * 1e-4
    cost = TAKER + hs + sig * math.sqrt(bpd) * np.sqrt(QUSD / t24) + SLIP
    grid = HOLD * bm
    sig_i = np.flatnonzero(((ts + bm) % grid == 0))
    pos = {int(t): i for i, t in enumerate(ts)}
    rows = []
    fts = fund["ts"].to_numpy() if fund is not None and fund.height else np.zeros(0, np.int64)
    frt = fund["rate"].to_numpy() if fund is not None and fund.height else np.zeros(0)
    fcs = np.r_[0.0, np.cumsum(frt)]
    for i in sig_i:
        tau = int(ts[i] + bm)
        if tau < S.START_MS or i < 100:
            continue
        j = pos.get(tau)
        if j is None:
            continue
        k = pos.get(tau + grid)
        if k is not None:
            xp, xts = o[k], tau + grid
        else:
            last = len(ts) - 1
            if ts[last] < tau:
                continue
            xp, xts = c[last], int(ts[last] + bm)
        day = (tau - 1 - S.DAY0_MS) // S.DAY
        tier = int(tier_row[day]) if 0 <= day < len(tier_row) else 0
        fsum = fcs[np.searchsorted(fts, xts, "right")] - fcs[np.searchsorted(fts, tau, "right")]
        rows.append((tau, xts, tier, x[i] - x[i - 25], x[i] - x[i - 100], c[i] > e50[i] and e20[i] > e50[i], t24[i], cost[i],
                     cost[min(k if k is not None else len(ts) - 1, len(ts) - 1) - 1] if k is not None else cost[-1],
                     math.log(xp / o[j]), fsum, 1.5 * sig[i] * 5.0))
    if not rows:
        return None
    a = np.array(rows, dtype=np.float64)
    return {"tau": a[:, 0].astype(np.int64), "xts": a[:, 1].astype(np.int64), "tier": a[:, 2].astype(np.int8), "r25": a[:, 3],
            "r100": a[:, 4], "ok": a[:, 5] > 0, "t24": a[:, 6], "ce": a[:, 7], "cx": a[:, 8], "g": a[:, 9], "f": a[:, 10], "dref": a[:, 11]}


def run(set_: str, tf: str) -> dict:
    z = np.load(S.OUT / "tiers.npz")
    codes, names = z["codes"], list(z["symbols"])
    pick = [s for s in names if (s in S.T1) == (set_ == "T1")]
    grid = HOLD * E.BAR_MS[tf]
    taus = np.arange((S.START_MS + grid - 1) // grid * grid, S.END_MS + 1, grid, dtype=np.int64)   # the global UTC epoch grid
    nT = len(taus)
    syms = []
    cols = ("r25", "r100", "t24", "ce", "cx", "g", "f", "dref")
    P = {k: np.full((nT, len(pick)), np.nan, dtype=np.float32) for k in cols}
    P["tier"] = np.zeros((nT, len(pick)), dtype=np.int8)
    P["ok"] = np.zeros((nT, len(pick)), dtype=bool)
    P["xts"] = np.zeros((nT, len(pick)), dtype=np.int64)
    for s in pick:
        fp = A.RAW / "funding" / f"{s}.parquet"
        f = features(tf, s, codes[names.index(s)], pl.read_parquet(fp) if fp.exists() else None)
        if f is None:
            continue
        j = len(syms)
        syms.append(s)
        rows = np.searchsorted(taus, f["tau"])
        ok = (rows < nT) & (taus[np.minimum(rows, nT - 1)] == f["tau"])
        for k in P:
            P[k][rows[ok], j] = f[k][ok]
    nS = len(syms)
    for k in P:
        P[k] = P[k][:, :nS]
    cells = ["T1"] if set_ == "T1" else ["T2", "T3", "T4", "T5", "T5i"]
    vlist = [v for v in VARIANTS if set_ != "T1" or v[1] == 1] + [("EW", 0)]
    out = np.zeros((len(vlist), len(cells), 2, S.N_DAYS, E.NS))
    for ci, cell in enumerate(cells):
        elig = np.isin(P["tier"], CELL_CODES[cell]) & (P["t24"] >= 300_000) & np.isfinite(P["g"])
        for vi, (L, k) in enumerate(vlist):
            held = np.zeros((nT, nS), dtype=bool)
            if L == "EW":
                held = elig.copy()
            else:
                sc = np.where(elig & P["ok"], P[f"r{L}"], -np.inf)
                for t in range(nT):
                    cand = np.flatnonzero(np.isfinite(sc[t]))
                    if len(cand):
                        top = cand[np.argsort(-sc[t, cand], kind="stable")[:k]]
                        held[t, top] = True
            prev = np.vstack([np.zeros((1, nS), bool), held[:-1]])
            nxt = np.vstack([held[1:], np.zeros((1, nS), bool)])
            TT, JJ = np.nonzero(held)
            for c0 in range(0, len(TT), 400_000):          # chunked: the equal-weight 5m book holds ~3M name-periods
                tt, jj = TT[c0:c0 + 400_000], JJ[c0:c0 + 400_000]
                ce = np.where(prev[tt, jj], 0.0, P["ce"][tt, jj])
                cx = np.where(nxt[tt, jj], 0.0, P["cx"][tt, jj])
                g, fu, dr = P["g"][tt, jj], P["f"][tt, jj], P["dref"][tt, jj]
                g, fu, dr = g.astype(np.float64), fu.astype(np.float64), dr.astype(np.float64)
                ce, cx = ce.astype(np.float64), cx.astype(np.float64)
                net = g - ce - cx - fu
                R = net / dr
                R2 = (g - 2 * (ce + cx) - fu) / dr
                seg = (taus[tt] >= S.CUTOFF_MS).astype(int)
                day = np.clip((P["xts"][tt, jj] - S.DAY0_MS) // S.DAY, 0, S.N_DAYS - 1)
                v = np.stack([np.ones_like(R), R, R ** 2, R ** 3, R ** 4, (R > 0) * 1.0, np.where(R > 0, R, 0), np.where(R <= 0, R, 0), g / dr,
                              (ce + cx) / dr, fu / dr, R2, np.full_like(R, HOLD), net, g, np.zeros_like(R), np.zeros_like(R), np.zeros_like(R)], 1)
                np.add.at(out[vi, ci], (seg, day), v)
    XS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(XS / f"{set_}_{tf}.npz", daily=out, cells=np.array(cells), variants=np.array([f"L{L}_k{k}" for L, k in vlist]))
    print(f"xs {set_} {tf}: {nS} symbols, {nT} rebalances")
    return {"cells": cells, "variants": vlist}


def cell_arrays(set_: str, tf: str, cell: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    z = np.load(XS / f"{set_}_{tf}.npz")
    ci = list(z["cells"]).index(cell)
    x = z["daily"][:, ci]                              # [variant, seg, day, NS]
    ins = x[:, 0, E.START_D:E.CUT_D].copy()
    ins[:, -1] += x[:, 0, E.CUT_D:].sum(1)
    ho = x[:, 1, E.CUT_D:E.END_D + 1]
    return ins, ho, list(z["variants"])


def evaluate(set_: str, tf: str) -> dict:
    cells = ["T1"] if set_ == "T1" else ["T2", "T3", "T4", "T5", "T5i"]
    D = E.load(set_, tf)
    e = E.embargo_days(D)
    res = {}
    for cell in cells:
        ins, ho, vn = cell_arrays(set_, tf, cell)
        r0 = E.RISK / E.SLOTS[cell]
        ids = [i for i, v in enumerate(vn) if not v.startswith("LEW")]
        f = E.family_cv(ins, ho, ids, r0, tf, max(e, 2))
        f["variants"] = vn
        ew = vn.index([v for v in vn if v.startswith("LEW")][0])
        f["ew"] = E.fixed_book(ins, ho, ew, r0, tf)
        res[cell] = f
    out = E.EVAL / f"xs_{set_}_{tf}.json"
    out.write_text(json.dumps(res, default=float), encoding="utf-8")
    for cell, f in res.items():
        print(f"XS {set_} {tf} {cell}: K5 {f['schemes']['K5']['sharpe']:+.2f} CPCV {f['schemes']['CPCV']['median']:+.2f} "
              f"HO {f['final_ho']['sharpe']:+.2f} ({vn[f['final_book']]}) EW IS {f['ew']['is']['sharpe']:+.2f} HO {f['ew']['ho']['sharpe']:+.2f}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "eval"])
    ap.add_argument("--set", default="T1")
    ap.add_argument("--tf", nargs="+", default=list(S.TFS))
    a = ap.parse_args()
    for tf in a.tf:
        if a.set == "ALT" and tf == "1m":
            continue
        if a.cmd == "run":
            run(a.set, tf)
        else:
            evaluate(a.set, tf)


if __name__ == "__main__":
    main()
