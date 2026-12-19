"""DCXT momentum baseline: DCX's long-only XS momentum among trend-intact names on TradFi perps (Part A) and its one-name
form on CFDs (Part B: long when close > EMA50 and EMA20 > EMA50 at the 25-bar grid, held 25 bars).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.dcxt_xs perps --var S24 SESS --tf 1m 5m 15m 1h 4h
    ... single --prefix B_NAS100_C6 --tf 5m ...        (reads the run manifest for bars, costs and the day grid)

Same rules as dcx_xs (registered in DCX.yaml / DCXT.yaml): every 25 bars on the UTC epoch grid, signal at the grid bar's
close, fill at the next bar's open, exit at the open 25 bars later (a name kept pays no exit / entry cost in between),
L {25, 100} x k {1, 3, 5} with k < tier size, R-units = net log return / (1.5 sigma_hat sqrt(25)). Costs: TradFi perps =
taker 2.75 bp + the TradFi spread model + impact + 2 bp, funding charged; CFDs = the real first-quote half-spread of the
fill bar + 0.5 bp + commission (C6) + swap per night held.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import polars as pl
from scipy.signal import lfilter

from ai_trader.research import dcx_eval as E
from ai_trader.research import dcxt_data as D
from ai_trader.research import dcxt_eval as V
from ai_trader.research import dcxt_study as St

XS = D.OUT / "xs"
HOLD = 25
VARIANTS = [(L, k) for L in (25, 100) for k in (1, 3, 5)]
TIER_SIZE = {1: 5, 2: 10, 3: 25, 4: 1000}


def ema(x: np.ndarray, span: int) -> np.ndarray:
    a = 2.0 / (span + 1.0)
    y, _ = lfilter([a], [1, -(1 - a)], x, zi=[(1 - a) * x[0]])
    return y


def bars(path: str, src: str, tf: str) -> pl.DataFrame:
    d = pl.read_parquet(path).sort("ts")
    sm, tm = E.BAR_MS[src], E.BAR_MS[tf]
    if sm == tm:
        return d
    f = tm // sm
    g = d.with_columns((pl.col("ts") // tm * tm).alias("b")).group_by("b").agg(
        pl.len().alias("n"), pl.col("open").first(), pl.col("high").max(), pl.col("low").min(), pl.col("close").last(),
        pl.col("volume").sum(), pl.col("turnover").sum()).filter(pl.col("n") == f).sort("b")
    return g.rename({"b": "ts"}).drop("n")


def features(d: pl.DataFrame, tf: str, man: dict, cost: dict, fund: pl.DataFrame | None, tier_row: np.ndarray) -> dict | None:
    if d.height < 200:
        return None
    bm = E.BAR_MS[tf]
    ts = d["ts"].to_numpy()
    o, c = d["open"].to_numpy(), d["close"].to_numpy()
    turn = d["turnover"].to_numpy()
    x = np.log(c)
    r = np.r_[0.0, np.diff(x)]
    r2 = r ** 2
    r2[0] = r2[1] if len(r2) > 1 and r2[1] > 0 else 1e-6
    var, _ = lfilter([0.03], [1, -0.97], r2, zi=[0.97 * r2[0]])
    sig = np.sqrt(var)
    e20, e50 = ema(c, 20), ema(c, 50)
    bpd = 86_400_000 / bm
    if "hs_fill" in d.columns:            # CFD: realised fill cost at bar j's open, per side
        comm = d["comm"].to_numpy() if "comm" in d.columns else np.zeros(len(ts))
        fillc = d["hs_fill"].to_numpy() + comm + cost["slip"]
        t24 = np.full(len(ts), 1e12)
    else:
        cs = np.cumsum(turn)
        w = int(round(bpd))
        t24 = np.maximum(cs - np.r_[np.zeros(w), cs[:-w]] if len(cs) > w else cs, 1.0)
        hs = 0.5 * np.exp(cost["hs_a"] + cost["hs_b"] * np.log(t24)) * 1e-4
        pc = cost["taker"] + hs + sig * math.sqrt(bpd) * np.sqrt(cost.get("q_usd", 300.0) / t24) + cost["slip"]
        fillc = np.r_[pc[0], pc[:-1]]      # DCX convention: the signal bar's predicted cost, paid at the next open
    grid = HOLD * bm
    sig_i = np.flatnonzero((ts + bm) % grid == 0)
    pos = {int(t): i for i, t in enumerate(ts)}
    fts = fund["ts"].to_numpy() if fund is not None and fund.height else np.zeros(0, np.int64)
    frt = fund["rate"].to_numpy() if fund is not None and fund.height else np.zeros(0)
    fcs = np.r_[0.0, np.cumsum(frt)]
    rows = []
    d0 = man["day0_ms"]
    for i in sig_i:
        tau = int(ts[i] + bm)
        if tau < man["start_ms"] or i < 100:
            continue
        j = pos.get(tau)
        if j is None:
            continue
        # exit at the open of the first bar at or after tau + grid (with session gaps: the next session's first bar)
        k = int(np.searchsorted(ts, tau + grid))
        if k < len(ts):
            xp, xts, cx = o[k], int(ts[k]), fillc[k]
        else:
            last = len(ts) - 1
            if ts[last] < tau:
                continue
            xp, xts, cx = c[last], int(ts[last] + bm), fillc[last]
        day = (tau - 1 - d0) // D.DAY
        tier = int(tier_row[day]) if 0 <= day < len(tier_row) else 0
        fsum = fcs[np.searchsorted(fts, xts, "right")] - fcs[np.searchsorted(fts, tau, "right")]
        rows.append((tau, xts, tier, x[i] - x[i - 25], x[i] - x[i - 100], c[i] > e50[i] and e20[i] > e50[i], t24[i], fillc[j], cx,
                     math.log(xp / o[j]), fsum, 1.5 * sig[i] * 5.0))
    if not rows:
        return None
    a = np.array(rows, dtype=np.float64)
    f = a[:, 10]          # long-only: signed funding is paid when positive; a CFD swap file is a cost either way
    return {"tau": a[:, 0].astype(np.int64), "xts": a[:, 1].astype(np.int64), "tier": a[:, 2].astype(np.int8), "r25": a[:, 3], "r100": a[:, 4],
            "ok": a[:, 5] > 0, "t24": a[:, 6], "ce": a[:, 7], "cx": a[:, 8], "g": a[:, 9], "f": f, "dref": a[:, 11]}


def build(man: dict, tiers: np.ndarray, cells: dict[str, list[int]], min_turn: float) -> tuple[np.ndarray, list[str], list]:
    tf = man["tf"]
    grid = HOLD * E.BAR_MS[tf]
    end = man.get("split", {}).get("end_ms") or D.HI_MS
    taus = np.arange((man["start_ms"] + grid - 1) // grid * grid, end + 1, grid, dtype=np.int64)
    nT = len(taus)
    cols = ("r25", "r100", "t24", "ce", "cx", "g", "f", "dref")
    feats = []
    for si, s in enumerate(man["symbols"]):
        fp = Path(s["funding"])
        f = features(bars(s["path"], man["src"], tf), tf, man, man["cost"], pl.read_parquet(fp) if fp.exists() else None, tiers[si])
        if f is not None:
            feats.append(f)
    nS = len(feats)
    P = {k: np.full((nT, nS), np.nan) for k in cols}
    P["tier"] = np.zeros((nT, nS), dtype=np.int8)
    P["ok"] = np.zeros((nT, nS), dtype=bool)
    P["xts"] = np.zeros((nT, nS), dtype=np.int64)
    for j, f in enumerate(feats):
        rows = np.searchsorted(taus, f["tau"])
        ok = (rows < nT) & (taus[np.minimum(rows, nT - 1)] == f["tau"])
        for k in P:
            P[k][rows[ok], j] = f[k][ok]
    n_days = man["n_days"]
    vlist = VARIANTS + [("EW", 0)]
    out = np.zeros((len(vlist), len(cells), 2, n_days, E.NS))
    for ci, (cell, codes) in enumerate(cells.items()):
        elig = np.isin(P["tier"], codes) & (P["t24"] >= min_turn) & np.isfinite(P["g"])
        size = TIER_SIZE.get(codes[0], 1000) if len(cells) > 1 or cell != "SYM" else 1
        for vi, (L, k) in enumerate(vlist):
            if L != "EW" and k >= max(size, 2) and not (size == 1 and k == 1):
                continue
            if L == "EW":
                held = elig.copy()
            else:
                held = np.zeros((nT, nS), dtype=bool)
                sc = np.where(elig & P["ok"], P[f"r{L}"], -np.inf)
                for t in range(nT):
                    cand = np.flatnonzero(np.isfinite(sc[t]))
                    if len(cand):
                        held[t, cand[np.argsort(-sc[t, cand], kind="stable")[:k]]] = True
            prev = np.vstack([np.zeros((1, nS), bool), held[:-1]])
            nxt = np.vstack([held[1:], np.zeros((1, nS), bool)])
            tt, jj = np.nonzero(held)
            if not len(tt):
                continue
            ce = np.where(prev[tt, jj], 0.0, P["ce"][tt, jj])
            cx = np.where(nxt[tt, jj], 0.0, P["cx"][tt, jj])
            g, fu, dr = P["g"][tt, jj], P["f"][tt, jj], P["dref"][tt, jj]
            net = g - ce - cx - fu
            R = net / dr
            R2 = (g - 2 * (ce + cx) - fu) / dr
            seg = (taus[tt] >= man["cutoff_ms"]).astype(int)
            day = np.clip((P["xts"][tt, jj] - man["day0_ms"]) // D.DAY, 0, n_days - 1)
            v = np.stack([np.ones_like(R), R, R ** 2, R ** 3, R ** 4, (R > 0) * 1.0, np.where(R > 0, R, 0), np.where(R <= 0, R, 0), g / dr,
                          (ce + cx) / dr, fu / dr, R2, np.full_like(R, HOLD), net, g, np.zeros_like(R), np.zeros_like(R), np.zeros_like(R)], 1)
            np.add.at(out[vi, ci], (seg, day), v)
    return out, [f"L{L}_k{k}" for L, k in vlist], list(cells)


def evaluate(stem: Path, cells: dict[str, list[int]], slots: dict[str, float], min_turn: float) -> dict:
    Dd = V.load(stem)
    man = Dd["man"]
    daily, vn, cn = build(man, Dd["tiers"], cells, min_turn)
    sd, cd, ed = V.day_index(man)
    e = max(E.embargo_days(Dd), 2)
    res = {}
    with V.patched(man["cutoff_ms"]):
        for ci, cell in enumerate(cn):
            x = daily[:, ci]
            ids = [i for i, v in enumerate(vn) if not v.startswith("LEW") and x[i, :, :, 0].sum() > 0]
            if not ids:
                continue
            r0 = E.RISK / slots[cell]
            ew = vn.index("LEW_k0")
            ins = x[:, 0, sd:cd].copy()
            ins[:, -1] += x[:, 0, cd:].sum(1)
            ho = x[:, 1, cd:ed + 1]
            n_is = V.is_days_with_member(Dd, cells[cell][0]) if cell != "SYM" else int((cd - sd))
            r = {"variants": vn, "ids": ids, "with_is": n_is >= V.MIN_IS_DAYS}
            if r["with_is"]:
                r.update(E.family_cv(ins, ho, ids, r0, man["tf"], e))
                r["ew"] = E.fixed_book(ins, ho, ew, r0, man["tf"])
            xx = x.sum(1)
            split = sd + int(0.75 * (ed - sd + 1))
            a, b = xx[:, sd:split], xx[:, split:ed + 1]
            r["late25"] = E.family_cv(a, b, ids, r0, man["tf"], e)
            r["late25_ew"] = E.fixed_book(a, b, ew, r0, man["tf"])
            res[cell] = r
    XS.mkdir(parents=True, exist_ok=True)
    (XS / f"{stem.name}.json").write_text(json.dumps(res, default=float), encoding="utf-8")
    for cell, r in res.items():
        p = f"K5 {r['schemes']['K5']['sharpe']:+.2f} CPCV {r['schemes']['CPCV']['median']:+.2f} HO {r['final_ho']['sharpe']:+.2f}" if r["with_is"] else "holdout-only"
        print(f"XS {stem.name} {cell}: {p} | late25 HO {r['late25']['final_ho']['sharpe']:+.2f}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["perps", "single"])
    ap.add_argument("--var", nargs="+", default=["S24", "SESS"])
    ap.add_argument("--prefix", nargs="+", default=[])
    ap.add_argument("--tf", nargs="+", default=["1m", "5m", "15m", "1h", "4h"])
    a = ap.parse_args()
    if a.cmd == "perps":
        summ = json.loads((D.OUT / "tiers_summary.json").read_text(encoding="utf-8"))
        slots = {"TT1": 5, "TT2": 10, "TT3": 25, "TT4": max(summ["median_count"]["TT4"], 1.0)}
        for v in a.var:
            for tf in a.tf:
                stem = V.RUNS / f"A_{v}_{tf}"
                if Path(f"{stem}.json").exists():
                    cells = {"TT1": [1]} if tf == "1m" else {"TT1": [1], "TT2": [2], "TT3": [3], "TT4": [4]}
                    evaluate(stem, cells, slots, 300_000.0)
    else:
        for p in a.prefix:
            for tf in a.tf:
                stem = V.RUNS / f"{p}_{tf}"
                if Path(f"{stem}.json").exists():
                    evaluate(stem, {"SYM": [1]}, {"SYM": 1.0}, 0.0)


if __name__ == "__main__":
    main()
