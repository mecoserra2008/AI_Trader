"""MEC-WICK-XR: do last-price stop crossings revert more than a simulated martingale (frozen at the premise commit)?

Units. Every hourly origin o (top of the hour) with a house sigma_1h: sigma = robust_bc (research.frame.add_robust_vol
without a symbol, sigma_rbc_next) of the lake's Bybit BTCUSDT last-price 1h bar closing at o, built by deskxr.data's
market_frame code path (price sanity, 14-day listing burn-in, enrich_bars); E = that bar's close. Two synthetic stops per
origin: long at E exp(-k sigma), short at E exp(+k sigma), k = 4 (arm 2.5). Path = the 288 5m bars opening in
[o, o + 24 h) (lake Bybit BTCUSDT last-price 5m bars); a unit needs every bar from o to o + 24 h + 30 min present. First
crossing = the first path bar j (0-based) whose low <= long stop (high >= short stop). Outcome (registered) = the close of
bar j + 3 on the safe side (long: close > stop; short: close < stop), i.e. 15 minutes after the crossing bar closes; arms:
j + 1 (5 min), j + 6 (30 min); j + 0 (the crossing bar's own close, descriptive). Cluster = the UTC day of the crossing bar.

Martingale null (PS-1(d), the registered benchmark). A continuous Brownian log-price path with the real 5m vol path:
bar t's variance = the centred 13-bar mean of the Parkinson variance ln(H / L)^2 / (4 ln 2) of the real bars (floored at
the 1st percentile of positive values); close increment ~ N(0, var_t); open = previous close; high / low = the EXACT
Brownian-bridge maximum / minimum given open and close (H = (O + C + sqrt((C - O)^2 - 2 var ln U1)) / 2, L likewise with an
independent U2: each marginal is the continuous extreme; a long unit reads only lows and a short unit only highs). The
premise replaced a first null of 60 discrete Gaussian sub-steps per bar, whose share depended on the sub-step count
(0.484 at 60 vs 0.489-0.499 at 120: sampled extremes miss the continuous extreme and overshoot), before registration.
The same origins, the same real sigma_1h, the same k, detection and outcome are applied to the simulated path (E = the
simulated close at o). share_null = the mean safe share over N_NULL independent paths.

excess = share_real - share_null; one-sided 95 % bounds from a day-cluster bootstrap of share_real (B 2,000) minus
share_null, with the null's Monte Carlo error (sd across paths / sqrt(N_NULL)) drawn into each bootstrap draw. Rule per era:
supports iff excess > 0.05 and lb95 > 0.02; contradicts iff ub95 < 0.02.
"""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view as swv

from ai_trader.research.redata import common as C


# ============================================================================ data
def lake_bars(symbol: str, freq: str, venue: str, as_of: datetime = C.AS_OF) -> pl.DataFrame:
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '500MB'")
    lk.con.execute("SET threads = 1")
    b = lk.read_asof("bars", as_of, symbols=[symbol], filters={"venue": venue, "price_type": "last", "freq": freq},
                     columns=["event_ts", "close_ts", "known_ts", "open", "high", "low", "close"])
    return b.sort("event_ts")


def sigma_1h(symbol: str, venue: str, as_of: datetime = C.AS_OF) -> pl.DataFrame:
    """(o = close_ts ms, E = close, sigma = sigma_rbc_next) of the 1h frame built on the lake bars (deskxr's code path)."""
    from ai_trader.research.deskxr import data as DX

    b = lake_bars(symbol, "1h", venue, as_of).select("event_ts", "close_ts", "open", "high", "low", "close")
    f = DX.frame_from_bars(b, True)
    return f.select(pl.col("close_ts").dt.epoch("ms").alias("o"), pl.col("close").alias("E"), pl.col("sigma_rbc_next").alias("sigma"))


def grid(bars: pl.DataFrame, step: int) -> dict:
    """Dense grid of the intrabar bars keyed by open time: O / H / L / Cl arrays (NaN where a bar is missing)."""
    t = bars["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    t0 = int(t.min())
    n = int((t.max() - t0) // step) + 1
    idx = (t - t0) // step
    a = {"t0": t0, "step": step, "n": n}
    for k, c in (("O", "open"), ("H", "high"), ("L", "low"), ("Cl", "close")):
        x = np.full(n, np.nan)
        x[idx] = bars[c].to_numpy().astype(float)
        a[k] = x
    return a


def local_var(H: np.ndarray, L: np.ndarray, half: int = C.VOL_HALF) -> np.ndarray:
    """Centred (2 half + 1)-bar mean of the Parkinson variance, floored at the 1st percentile of positive values."""
    with np.errstate(invalid="ignore", divide="ignore"):
        pk = np.log(H / L) ** 2 / (4 * math.log(2))
    ok = np.isfinite(pk)
    x = np.where(ok, pk, 0.0)
    w = 2 * half + 1
    cs = np.r_[0.0, np.cumsum(x)]
    cn = np.r_[0, np.cumsum(ok.astype(np.int64))]
    n = len(x)
    lo = np.clip(np.arange(n) - half, 0, n)
    hi = np.clip(np.arange(n) + half + 1, 0, n)
    m = (cs[hi] - cs[lo]) / np.maximum(cn[hi] - cn[lo], 1)
    pos = pk[ok & (pk > 0)]
    floor = float(np.quantile(pos, 0.01)) if len(pos) else 1e-12
    v = np.maximum(m, floor)
    v[~ok] = np.nan
    _ = w
    return v


# ============================================================================ units
def origins(g: dict, sig: pl.DataFrame, hz_bars: int, extra: int) -> dict:
    """Origins o on the grid (bar i opens at o) with finite sigma and E and a complete path window [i, i + hz + extra)."""
    o = sig["o"].to_numpy().astype(np.int64)
    E = sig["E"].to_numpy().astype(float)
    s = sig["sigma"].to_numpy().astype(float)
    i = (o - g["t0"]) // g["step"]
    ok = ((o - g["t0"]) % g["step"] == 0) & (i >= 1) & (i + hz_bars + extra <= g["n"]) & np.isfinite(E) & np.isfinite(s) & (s > 0)
    o, E, s, i = o[ok], E[ok], s[ok], i[ok]
    pres = np.isfinite(g["H"]) & np.isfinite(g["L"]) & np.isfinite(g["Cl"])
    cp = np.r_[0, np.cumsum(pres.astype(np.int64))]
    full = (cp[i + hz_bars + extra] - cp[i]) == hz_bars + extra
    return {"o": o[full], "E": E[full], "sigma": s[full], "i": i[full].astype(np.int64)}


def crossings(H: np.ndarray, L: np.ndarray, Cl: np.ndarray, org: dict, logE: np.ndarray, k: float, hz_bars: int,
              outs=(0, 1, C.WICK_OUT, 6), chunk: int = 4000) -> dict:
    """First crossing per (origin, side) and the safe flags at the outcome offsets; prices in LOG units (H, L, Cl, logE)."""
    i, s = org["i"], org["sigma"]
    rows = {"o": [], "side": [], "j": [], "tc": []}
    safe = {h: [] for h in outs}
    WL, WH = swv(L, hz_bars), swv(H, hz_bars)
    for a in range(0, len(i), chunk):
        ii, ss, ee = i[a:a + chunk], s[a:a + chunk], logE[a:a + chunk]
        for side in (1, -1):
            lev = ee - side * k * ss
            W = WL[ii] if side == 1 else WH[ii]
            hit = (W <= lev[:, None]) if side == 1 else (W >= lev[:, None])
            has = hit.any(1)
            j = hit.argmax(1)
            m = np.flatnonzero(has)
            jj = j[m]
            bar = ii[m] + jj
            rows["o"].append(org["o"][a:a + chunk][m])
            rows["side"].append(np.full(len(m), side, np.int8))
            rows["j"].append(jj.astype(np.int16))
            rows["tc"].append(bar)
            for h in outs:
                c = Cl[bar + h]
                safe[h].append((c > lev[m]) if side == 1 else (c < lev[m]))
    out = {k2: np.concatenate(v) if v else np.array([]) for k2, v in rows.items()}
    for h in outs:
        out[f"safe{h}"] = np.concatenate(safe[h]) if safe[h] else np.array([], bool)
    return out


def era_mask(o: np.ndarray, era: str, hz_ms: int, extra_ms: int, eras=None) -> np.ndarray:
    lo, hi = (eras or C.WICK_ERAS)[era]
    return (o >= lo) & (o < hi) & (o + hz_ms + extra_ms <= hi)


# ============================================================================ martingale null
def sim_bridge(var: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(H, L, Cl) log-price arrays of a continuous Brownian martingale with bar variance var: Gaussian close increments and
    the exact Brownian-bridge high / low given open and close (independent uniforms; each marginal exact). NaN bars stay NaN
    and add no increment."""
    v = np.where(np.isfinite(var), var, 0.0)
    inc = rng.standard_normal(len(v)) * np.sqrt(v)
    close = np.cumsum(inc)
    opn = close - inc
    u1 = 1.0 - rng.random(len(v))
    u2 = 1.0 - rng.random(len(v))
    H = 0.5 * (opn + close + np.sqrt(inc * inc - 2.0 * v * np.log(u1)))
    L = 0.5 * (opn + close - np.sqrt(inc * inc - 2.0 * v * np.log(u2)))
    Cl = close.copy()
    bad = ~np.isfinite(var)
    H[bad] = L[bad] = Cl[bad] = np.nan
    return H, L, Cl


def sim_path(var: np.ndarray, rng: np.random.Generator, M: int, chunk: int = 40_000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(H, L, Cl) log-price arrays of a Gaussian martingale with bar variance var and M discrete sub-steps per bar (NaN bars
    stay NaN and add no increment). M <= 0: the exact Brownian-bridge path (sim_bridge), the registered null."""
    if M <= 0:
        return sim_bridge(var, rng)
    n = len(var)
    sd = np.sqrt(np.where(np.isfinite(var), var, 0.0) / M).astype(np.float32)
    inc = np.empty(n)
    hi = np.empty(n)
    lo = np.empty(n)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        Z = rng.standard_normal((b - a, M), dtype=np.float32) * sd[a:b, None]
        P = np.cumsum(Z, axis=1, dtype=np.float32)
        inc[a:b] = P[:, -1]
        hi[a:b] = np.maximum(P.max(1), 0.0)
        lo[a:b] = np.minimum(P.min(1), 0.0)
    close = np.cumsum(inc)
    opn = close - inc
    H, L, Cl = opn + hi, opn + lo, close
    bad = ~np.isfinite(var)
    H[bad] = L[bad] = Cl[bad] = np.nan
    return H, L, Cl


def null_shares(g: dict, org: dict, k: float, hz_bars: int, n_draw: int, seed: int, M: int, era_fn, outs=(0, 1, C.WICK_OUT, 6),
                keep_units: int = 0) -> dict:
    """Per draw and era: the safe shares at every outcome offset on a simulated martingale with the real vol path.
    era_fn(o) -> dict era -> mask. keep_units > 0 also returns the unit arrays of the first keep_units draws (PS-1(d))."""
    var = local_var(g["H"], g["L"])
    var[~(np.isfinite(g["H"]) & np.isfinite(g["L"]) & np.isfinite(g["Cl"]))] = np.nan
    rng = np.random.default_rng(seed)
    res, units = [], []
    for d in range(n_draw):
        H, L, Cl = sim_path(var, rng, M)
        logE = Cl[org["i"] - 1]
        u = crossings(H, L, Cl, org, logE, k, hz_bars, outs)
        em = era_fn(u["o"])
        res.append({e: {"n": int(m.sum()), **{f"p{h}": float(u[f"safe{h}"][m].mean()) if m.any() else None for h in outs}}
                    for e, m in em.items()})
        if d < keep_units:
            units.append(u)
        C.log(f"null draw {d + 1}/{n_draw}")
    return {"draws": res, "units": units}


def summarise_null(draws: list[dict], era: str, h: int) -> dict:
    p = np.array([d[era][f"p{h}"] for d in draws if d[era][f"p{h}"] is not None], float)
    return {"mean": float(p.mean()) if len(p) else None, "sd": float(p.std(ddof=1)) if len(p) > 1 else None, "n_draws": int(len(p)),
            "mc_se": float(p.std(ddof=1) / math.sqrt(len(p))) if len(p) > 1 else None,
            "n_units_mean": float(np.mean([d[era]["n"] for d in draws]))}


# ============================================================================ statistic
def excess_test(safe: np.ndarray, day: np.ndarray, null_mean: float, null_mc_se: float, B: int = C.B_BOOT, seed: int = C.SEED,
                inject: tuple[float, int] | None = None) -> dict:
    """excess = mean(safe) - null_mean with day-cluster bootstrap bounds (null MC error drawn into each draw) and the rule.
    inject = (q, seed): PS-1(d) power: on a random q share of days every unsafe unit is set safe."""
    y = np.asarray(safe, float)
    if inject is not None:
        q, s2 = inject
        dd = np.unique(day)
        pick = set(dd[np.random.default_rng(s2).random(len(dd)) < q].tolist())
        y = np.where(np.isin(day, list(pick)), 1.0, y)
    n = len(y)
    if n < 30 or null_mean is None:
        return {"n": int(n), "verdict": "inconclusive", "why": "fewer than 30 units"}
    p = float(y.mean())
    boot = C.cluster_share_boot(y, day, B, seed)
    rng = np.random.default_rng(seed + 1)
    ex = boot - (null_mean + rng.standard_normal(B) * (null_mc_se or 0.0))
    exc = p - null_mean
    lb, ub = float(np.nanquantile(ex, 0.05)), float(np.nanquantile(ex, 0.95))
    se = C.cluster_share_se(y, day)
    se_tot = math.sqrt(se ** 2 + (null_mc_se or 0.0) ** 2)
    p_boot = float((1 + np.sum(ex <= C.WICK_BAR)) / (1 + np.sum(np.isfinite(ex))))      # P-value of excess > 0.05 (bootstrap)
    z = (exc - C.WICK_BAR) / se_tot if se_tot > 0 else float("nan")
    return {"n": int(n), "days": int(len(np.unique(day))), "share": p, "null": null_mean, "null_mc_se": null_mc_se, "excess": exc,
            "lb95": lb, "ub95": ub, "se_cluster": se, "p_boot": p_boot, "p_analytic": C.norm_sf(z) if np.isfinite(z) else None,
            "verdict": C.wick_rule(exc, lb, ub)}


def unit_day(tc_bar: np.ndarray, g: dict) -> np.ndarray:
    return (g["t0"] + np.asarray(tc_bar, np.int64) * g["step"]) // C.DAY
