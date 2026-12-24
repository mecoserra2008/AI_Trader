"""GEOM H-GEOM-1 (structure persistence), H-GEOM-2 (contraction frequency), H-GEOM-3 (asymmetric contractions) on the DC
pivot stream of H-GT1..3: Bybit 4h, universe L, close-based directional change with delta_t = K * sigma_{t-1}
(ai_trader.features.dc_pivots). Registered in research/hypotheses_pending/GEOM.yaml before any statistic.

    PY=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --name geom -- .venv/Scripts/python.exe"
    $PY -m ai_trader.research.geom.structure bars          # cache the 4h closes (lake read, as_of 2026-12-24)
    $PY -m ai_trader.research.geom.structure real          # statistics on the real data (IS and HO) + N0 tables
    $PY -m ai_trader.research.geom.structure surr N2a 0 200   # surrogate draws [a, b) of one type (resumable chunks)
    $PY -m ai_trader.research.geom.structure verdicts      # empirical p-values, verdict rows -> results/structure_verdicts.json

Surrogates (spec section 5.3): log close increments kept or reflected with an i.i.d. +-1 sign per bar (N2a) or per UTC day
(N2b); the DC engine only reads closes, so OHLC reflection reduces to the close path. sigma, pivots and events are rebuilt.
"""

from __future__ import annotations

import math
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.geom import common as G

UNIVERSE = (
    "BTCUSDT ETHUSDT SOLUSDT XRPUSDT DOGEUSDT ADAUSDT LINKUSDT LTCUSDT BCHUSDT AVAXUSDT DOTUSDT BNBUSDT "
    "TRXUSDT NEARUSDT ATOMUSDT ETCUSDT FILUSDT UNIUSDT AAVEUSDT XLMUSDT SUIUSDT ENAUSDT HYPEUSDT"
).split()  # = ai_trader.research.geo_study.UNIVERSE (checked in tests)
AS_OF = datetime(2026, 12, 24, tzinfo=UTC)
K_STRUCT = (3.0, 4.0, 6.0)          # primary 3 (~2 ATR)
RMIN = (2, 1, 3)                    # comparisons: 2 = intact over 3 legs (primary), 1 = 2 legs, 3 = 4 legs
K_CONTR = (1.5, 1.0, 2.0)           # primary 1.5 (~1 ATR)
NLEG = (4, 3, 5)                    # primary 4 legs
TOL = (0.1, 0.05, 0.2)              # slope tolerance, primary 0.1
HBRK = (30, 20, 60)                 # break horizon in 4h bars, primary 30
Z60 = 360                           # 60 days of 4h bars
SEED = 20261224
SEGS = ("is", "ho")


# ============================================================================================================ data
def cache_bars() -> None:
    from ai_trader.research.frame import market_frame

    parts = []
    for i, s in enumerate(UNIVERSE):
        f = market_frame(s, "4h", AS_OF, funding=False, oi=False)
        f = f.select(pl.col("event_ts").dt.epoch("us").alias("ts"), pl.col("close_ts").dt.epoch("us").alias("cts"), "close")
        f = f.filter(pl.col("cts") <= int(AS_OF.timestamp() * 1e6)).with_columns(pl.lit(i, dtype=pl.Int8).alias("sym"))
        parts.append(f)
        print(s, f.height, flush=True)
    pl.concat(parts).write_parquet(G.out_dir() / "bars4h.parquet")


def load_bars() -> list[dict]:
    d = pl.read_parquet(G.out_dir() / "bars4h.parquet")
    out = []
    for i in range(len(UNIVERSE)):
        s = d.filter(pl.col("sym") == i).sort("ts")
        out.append({"close": s["close"].to_numpy().astype(float), "cts": s["cts"].to_numpy(), "ts": s["ts"].to_numpy()})
    return out


# ============================================================================================================ engine
def indicator_sigma(close: np.ndarray, vol_hl: float = 60, warm: int = 60) -> np.ndarray:
    """Same recursion as dc_pivots.indicator_sigma (EWMA std of close changes, price points); NaN while not ready."""
    n = len(close)
    alpha = 1.0 - 0.5 ** (1.0 / vol_hl)
    sig = np.full(n, np.nan)
    mean = var = 0.0
    started = False
    c = close.tolist()
    for t in range(1, n):
        chg = c[t] - c[t - 1]
        if not math.isfinite(chg):
            sig[t] = math.sqrt(var) if started else np.nan
            continue
        if not started:
            mean, var, started = chg, 0.0, True
        else:
            dev = chg - mean
            mean += alpha * dev
            var = (1.0 - alpha) * (var + alpha * dev * dev)
        sig[t] = math.sqrt(var)
    ready = (np.arange(n) > warm) & np.isfinite(sig) & (sig > 0)
    return np.where(ready, sig, np.nan)


def pivots(close: np.ndarray, sig_prev: np.ndarray, k: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pivot part of dc_pivots.dc_engine (identical rules): (price, type +1 high / -1 low, pivot_bar, confirm_bar)."""
    p_all = close.tolist()
    d_all = (k * sig_prev).tolist()
    pr, ty, pb, cb = [], [], [], []
    m = 0
    ext = hiR = loR = 0.0
    extB = hiB = loB = -1
    first = True
    for t in range(len(p_all)):
        p, d = p_all[t], d_all[t]
        if not (math.isfinite(p) and math.isfinite(d) and d > 0):
            continue
        piv = None
        if first:
            ext = hiR = loR = p
            extB = hiB = loB = t
            first = False
        if m == 0:
            if p > hiR:
                hiR, hiB = p, t
            if p < loR:
                loR, loB = p, t
            if p - loR >= d:
                piv = (loR, -1, loB)
                m, ext, extB = 1, p, t
            elif hiR - p >= d:
                piv = (hiR, 1, hiB)
                m, ext, extB = -1, p, t
        elif m == 1:
            if ext - p >= d:
                piv = (ext, 1, extB)
                m, ext, extB = -1, p, t
            elif p > ext:
                ext, extB = p, t
        else:
            if p - ext >= d:
                piv = (ext, -1, extB)
                m, ext, extB = 1, p, t
            elif p < ext:
                ext, extB = p, t
        if piv is not None:
            pr.append(piv[0])
            ty.append(piv[1])
            pb.append(piv[2])
            cb.append(t)
    return np.array(pr, float), np.array(ty, np.int8), np.array(pb, np.int64), np.array(cb, np.int64)


# ============================================================================================================ H-GEOM-1
def run_lengths(price: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """u_j = sign(p_j - p_{j-2}) (higher / lower than the previous same-type pivot) and the consistent run length r_j."""
    n = len(price)
    u = np.zeros(n, np.int8)
    if n >= 3:
        u[2:] = np.sign(price[2:] - price[:-2]).astype(np.int8)
    r = np.zeros(n, np.int32)
    for j in range(2, n):
        if u[j] == 0:
            r[j] = 0
        elif u[j] == u[j - 1] and r[j - 1] > 0:
            r[j] = r[j - 1] + 1
        else:
            r[j] = 1
    return u, r


def struct_events(price: np.ndarray, rmin: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Events at pivots j with r_j >= rmin and a confirmed next pivot: (j, r_j, y = 1[u_{j+1} == u_j])."""
    u, r = run_lengths(price)
    j = np.nonzero(r[:-1] >= rmin)[0] if len(r) > 1 else np.array([], np.int64)
    y = (u[j + 1] == u[j]).astype(np.int8)
    return j, r[j], y


RCAP = 10


def n0_table(n_legs: int = 2_000_000, seed: int = SEED) -> np.ndarray:
    """Exact-run continuation rates under exchangeable i.i.d. legs, from the identical event code (r capped at RCAP)."""
    rng = np.random.default_rng([seed, 999])
    legs = rng.random(n_legs)
    s = np.where(np.arange(n_legs) % 2 == 0, 1.0, -1.0)
    price = np.cumsum(s * legs)
    j, r, y = struct_events(price, 1)
    rc = np.minimum(r, RCAP)
    p0 = np.full(RCAP + 1, np.nan)
    for k in range(1, RCAP + 1):
        m = rc == k
        if m.sum():
            p0[k] = y[m].mean()
    return p0


# ============================================================================================================ H-GEOM-2 / 3
def contraction(price: np.ndarray, nleg: int) -> np.ndarray:
    """c[j] = 1 if the nleg legs ending at pivot j have strictly decreasing |log| amplitude (j >= nleg), else 0; -1 if n/a."""
    n = len(price)
    a = np.full(n, np.nan)
    if n >= 2:
        a[1:] = np.abs(np.diff(np.log(price)))
    c = np.full(n, -1, np.int8)
    for j in range(nleg, n):
        w = a[j - nleg + 1: j + 1]
        c[j] = 1 if np.all(np.diff(w) < 0) else 0
    return c


def contraction_norm(price: np.ndarray, delta_rel: np.ndarray, nleg: int) -> np.ndarray:
    """Same as `contraction` on amplitude / delta (delta_rel = K sigma / close at each pivot's confirmation)."""
    n = len(price)
    a = np.full(n, np.nan)
    if n >= 2:
        a[1:] = np.abs(np.diff(np.log(price))) / delta_rel[1:]
    c = np.full(n, -1, np.int8)
    for j in range(nleg, n):
        w = a[j - nleg + 1: j + 1]
        c[j] = 1 if np.all(np.diff(w) < 0) else 0
    return c


def patterns(close, sig, price, typ, pb, cb, cflag, nleg, tols, hbrks):
    """Ascending / descending classification of contraction windows and the first break. Returns a list of dicts."""
    lc = np.log(close)
    n = len(close)
    out = []
    for j in np.nonzero(cflag == 1)[0]:
        idx = list(range(j - nleg, j + 1))
        hs = [i for i in idx if typ[i] == 1][-2:]
        ls = [i for i in idx if typ[i] == -1][-2:]
        if len(hs) < 2 or len(ls) < 2:
            continue
        t0 = int(cb[j])
        s_ln = sig[t0] / close[t0] if np.isfinite(sig[t0]) else np.nan
        if not np.isfinite(s_ln) or s_ln <= 0:
            continue
        ha, hb = hs
        la, lb = ls
        dU = max(int(pb[hb] - pb[ha]), 1)
        dD = max(int(pb[lb] - pb[la]), 1)
        bU = (math.log(price[hb]) - math.log(price[ha])) / (s_ln * math.sqrt(dU))
        bD = (math.log(price[lb]) - math.log(price[la])) / (s_ln * math.sqrt(dD))
        slU = (math.log(price[hb]) - math.log(price[ha])) / dU
        slD = (math.log(price[lb]) - math.log(price[la])) / dD
        z60 = (lc[t0] - lc[t0 - Z60]) / (s_ln * math.sqrt(Z60)) if t0 >= Z60 else np.nan
        row = {"j": int(j), "t0": t0, "bU": bU, "bD": bD, "z60": z60}
        hmax = max(hbrks)
        brk_t, brk_d = -1, 0
        for t in range(t0 + 1, min(t0 + hmax, n - 1) + 1):
            up = math.log(price[hb]) + slU * (t - pb[hb])
            dn = math.log(price[lb]) + slD * (t - pb[lb])
            if up < dn:
                brk_t, brk_d = t, 9  # apex passed
                break
            if lc[t] > up:
                brk_t, brk_d = t, 1
                break
            if lc[t] < dn:
                brk_t, brk_d = t, -1
                break
        row["brk_t"], row["brk_d"] = brk_t, brk_d
        row["right_censored"] = int(brk_t < 0 and t0 + hmax > n - 1)
        for tol in tols:
            asc = abs(bU) < tol and bD > tol
            desc = bU < -tol and abs(bD) < tol
            row[f"asym_{tol}"] = 1 if asc else (-1 if desc else 0)
        out.append(row)
    return out


# ============================================================================================================ per path
def run_path(close: np.ndarray, cts: np.ndarray) -> dict:
    """All event tables for one symbol path (real or surrogate)."""
    sig = indicator_sigma(close)
    sig_prev = np.r_[np.nan, sig[:-1]]
    seg_bar = (cts >= G.CUT_US).astype(np.int8)  # 1 = holdout
    day_bar = (cts // G.DAY_US).astype(np.int64)
    R: dict = {}
    for k in K_STRUCT:
        price, typ, pb, cb = pivots(close, sig_prev, k)
        for rmin in RMIN:
            j, r, y = struct_events(price, rmin)
            R[("S", k, rmin)] = {"r": r, "y": y, "seg": seg_bar[cb[j]], "day": day_bar[cb[j]]}
    for k in K_CONTR:
        price, typ, pb, cb = pivots(close, sig_prev, k)
        if len(price) == 0:
            continue
        drel = k * sig_prev[cb] / close[cb]
        for nl in NLEG:
            c = contraction(price, nl)
            ok = c >= 0
            R[("C", k, nl)] = {"c": c[ok], "seg": seg_bar[cb[ok]], "day": day_bar[cb[ok]]}
            if k == K_CONTR[0] and nl == NLEG[0]:
                cn = contraction_norm(price, drel, nl)
                okn = cn >= 0
                R[("CN", k, nl)] = {"c": cn[okn], "seg": seg_bar[cb[okn]], "day": day_bar[cb[okn]]}
                pats = patterns(close, sig, price, typ, pb, cb, c, nl, TOL, HBRK)
                for p in pats:
                    p["seg"] = int(seg_bar[p["t0"]])
                    p["day"] = int(day_bar[p["t0"]])
                    p["brk_seg"] = int(seg_bar[p["brk_t"]]) if p["brk_t"] >= 0 else -1
                R[("P", k, nl)] = pats
    return R


def surrogate_close(close: np.ndarray, cts: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
    lr = np.diff(np.log(close))
    if mode == "N2a":
        eps = rng.choice([-1.0, 1.0], size=len(lr))
    else:
        day = (cts[1:] // G.DAY_US)
        _, inv = np.unique(day, return_inverse=True)
        eps = rng.choice([-1.0, 1.0], size=inv.max() + 1)[inv]
    return close[0] * np.exp(np.r_[0.0, np.cumsum(eps * lr)])


# ============================================================================================================ statistics
def stats_all(paths: list[dict], p0: np.ndarray, full: bool = False) -> dict:
    """Pooled statistics per (variant, segment) over the per-symbol event tables."""
    out: dict = {}
    keys = paths[0].keys()
    for key in keys:
        if key[0] in ("S", "C", "CN"):
            for si, sg in enumerate(SEGS):
                if key[0] == "S":
                    r = np.concatenate([P[key]["r"][P[key]["seg"] == si] for P in paths if key in P])
                    y = np.concatenate([P[key]["y"][P[key]["seg"] == si] for P in paths if key in P])
                    e = y - p0[np.minimum(r, RCAP)]
                    rec = {"n": int(len(y)), "rate": float(y.mean()) if len(y) else None, "p0": float(p0[np.minimum(r, RCAP)].mean()) if len(y) else None,
                           "T": float(e.mean()) if len(y) else None}
                    if full:
                        day = np.concatenate([P[key]["day"][P[key]["seg"] == si] for P in paths if key in P])
                        rec["n0_test"] = G.clustered_mean(e, day)
                        rec["by_r"] = {int(k): {"n": int((np.minimum(r, RCAP) == k).sum()), "rate": float(y[np.minimum(r, RCAP) == k].mean()),
                                                "p0": float(p0[k])} for k in np.unique(np.minimum(r, RCAP))}
                else:
                    c = np.concatenate([P[key]["c"][P[key]["seg"] == si] for P in paths if key in P])
                    nl = key[2]
                    f0 = 1.0 / math.factorial(nl)
                    rec = {"n": int(len(c)), "f": float(c.mean()) if len(c) else None, "f0": f0, "T": float(c.mean() - f0) if len(c) else None}
                    if full:
                        rec["block_bootstrap"] = block_boot([P[key]["c"][P[key]["seg"] == si] for P in paths if key in P], f0)
                out[f"{key[0]}|{key[1]}|{key[2]}|{sg}"] = rec
        elif key[0] == "P":
            pats = [p for P in paths if key in P for p in P[key]]
            for si, sg in enumerate(SEGS):
                for tol in TOL:
                    for hb in HBRK:
                        if (tol != TOL[0] and hb != HBRK[0]):
                            continue
                        rows = [p for p in pats if p["seg"] == si and p[f"asym_{tol}"] != 0 and np.isfinite(p["z60"])]
                        brk = [p for p in rows if p["brk_d"] in (1, -1) and p["brk_t"] - p["t0"] <= hb]
                        rec = {"n_asym": len(rows), "n_break": len(brk)}
                        if len(brk) >= 10:
                            y = np.array([1.0 if p["brk_d"] == 1 else 0.0 for p in brk])
                            a = np.array([p[f"asym_{tol}"] for p in brk], float)
                            tr = np.sign(np.array([p["z60"] for p in brk]))
                            day = np.array([p["day"] for p in brk])
                            X = np.c_[np.ones(len(y)), a, tr]
                            try:
                                fit = G.logit_cluster(X, y, day)
                                rec["beta_asym"] = float(fit["beta"][1])
                                rec["se_asym"] = float(fit["se"][1])
                                rec["z_asym"] = float(fit["z"][1])
                                rec["beta_trend"] = float(fit["beta"][2])
                            except np.linalg.LinAlgError:
                                rec["beta_asym"] = None
                            rec["match_rate"] = float(np.mean((y * 2 - 1) == a))
                            rec["trend_match_rate"] = float(np.mean((y * 2 - 1) == tr))
                            rec["n_asc"] = int((a == 1).sum())
                            rec["up_rate_asc"] = float(y[a == 1].mean()) if (a == 1).any() else None
                            rec["up_rate_desc"] = float(y[a == -1].mean()) if (a == -1).any() else None
                        if full:
                            allp = [p for p in pats if p["seg"] == si]
                            rec["n_contractions"] = len(allp)
                            rec["n_sym_or_wedge"] = sum(1 for p in allp if p[f"asym_{tol}"] == 0)
                            rec["n_censored_or_apex"] = sum(1 for p in rows if p["brk_d"] not in (1, -1) or p["brk_t"] - p["t0"] > hb)
                        out[f"P|{key[1]}|{key[2]}|tol{tol}|h{hb}|{sg}"] = rec
    return out


def block_boot(series: list[np.ndarray], f0: float, block: int = 50, reps: int = 1000, seed: int = SEED) -> dict:
    """Circular moving-block bootstrap of the pooled contraction share (blocks within symbol)."""
    rng = np.random.default_rng([seed, 7])
    series = [s.astype(float) for s in series if len(s)]
    tot = sum(len(s) for s in series)
    if tot == 0:
        return {}
    obs = sum(s.sum() for s in series) / tot
    bs = []
    for _ in range(reps):
        acc = 0.0
        for s in series:
            n = len(s)
            nb = int(math.ceil(n / block))
            st = rng.integers(0, n, nb)
            idx = (st[:, None] + np.arange(block)[None, :]).ravel()[:n] % n
            acc += s[idx].sum()
        bs.append(acc / tot)
    se = float(np.std(bs, ddof=1))
    z = (obs - f0) / se if se > 0 else float("nan")
    from scipy import stats

    return {"se": se, "z": z, "p_gt": float(stats.norm.sf(z)), "p_lt": float(stats.norm.cdf(z))}


# ============================================================================================================ drivers
def real() -> None:
    bars = load_bars()
    p0 = n0_table()
    paths = [run_path(b["close"], b["cts"]) for b in bars]
    S = stats_all(paths, p0, full=True)
    G.dump("structure_real.json", {"p0": p0, "stats": S, "n_symbols": len(bars),
                                   "bars": {UNIVERSE[i]: int(len(b["close"])) for i, b in enumerate(bars)}})
    print("real done", flush=True)


def surr(mode: str, a: int, b: int) -> None:
    bars = load_bars()
    p0 = n0_table()
    od = G.out_dir("surr", mode)
    for s in range(a, b):
        f = od / f"draw_{s:04d}.json"
        if f.exists():
            continue
        paths = []
        for i, bb in enumerate(bars):
            rng = np.random.default_rng([SEED, i, s, 1 if mode == "N2a" else 2])
            paths.append(run_path(surrogate_close(bb["close"], bb["cts"], mode, rng), bb["cts"]))
        S = stats_all(paths, p0, full=False)
        f.write_text(__import__("json").dumps(S, default=G._j), encoding="utf-8")
        print(mode, s, flush=True)


def verdicts() -> dict:
    import json

    R = json.loads((G.out_dir("results") / "structure_real.json").read_text(encoding="utf-8"))["stats"]
    null = {}
    for mode in ("N2a", "N2b"):
        draws = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(G.out_dir("surr", mode).glob("draw_*.json"))]
        null[mode] = draws
    out = {"n_draws": {m: len(v) for m, v in null.items()}, "cells": {}}
    for key, rec in R.items():
        stat = "beta_asym" if key.startswith("P|") else "T"
        obs = rec.get(stat)
        cell = {"obs": obs, **{k: v for k, v in rec.items() if k not in ("by_r",)}}
        for mode, draws in null.items():
            vals = np.array([d.get(key, {}).get(stat) if d.get(key, {}).get(stat) is not None else np.nan for d in draws], float)
            if obs is None:
                continue
            cell[mode] = {"p_gt": G.emp_p(obs, vals, True), "p_lt": G.emp_p(obs, vals, False),
                          "null_mean": float(np.nanmean(vals)) if np.isfinite(vals).any() else None,
                          "null_p5": float(np.nanpercentile(vals, 5)) if np.isfinite(vals).any() else None,
                          "null_p95": float(np.nanpercentile(vals, 95)) if np.isfinite(vals).any() else None,
                          "null_sd": float(np.nanstd(vals, ddof=1)) if np.isfinite(vals).sum() > 1 else None, "n": int(np.isfinite(vals).sum())}
        out["cells"][key] = cell
    prim = {"H-GEOM-1": "S|3.0|2", "H-GEOM-2": "C|1.5|4", "H-GEOM-3": "P|1.5|4|tol0.1|h30"}
    out["primary"] = {}
    for hid, base in prim.items():
        v = {}
        for sg in SEGS:
            c = out["cells"].get(f"{base}|{sg}", {})
            n2a = c.get("N2a", {})
            if hid == "H-GEOM-3":
                pg, pl_ = None, None
                if c.get("z_asym") is not None and np.isfinite(c["z_asym"]):
                    from scipy import stats

                    pg, pl_ = float(stats.norm.sf(c["z_asym"])), float(stats.norm.cdf(c["z_asym"]))
                v[sg] = {"p_gt": pg, "p_lt": pl_, "verdict": G.rel_is(pg, pl_), "N2a_p_gt": n2a.get("p_gt")}
            else:
                v[sg] = {"p_gt": n2a.get("p_gt"), "p_lt": n2a.get("p_lt"), "verdict": G.rel_is(n2a.get("p_gt"), n2a.get("p_lt"))}
        out["primary"][hid] = v
    G.dump("structure_verdicts.json", out)
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "bars":
        cache_bars()
    elif cmd == "real":
        real()
    elif cmd == "surr":
        surr(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif cmd == "verdicts":
        v = verdicts()
        print(__import__("json").dumps(v["primary"], indent=1, default=G._j))
