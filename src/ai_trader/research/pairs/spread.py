"""PAIRS spreads and statistics: aligned two-leg panels, log / LETF implied-index spreads, and the mechanism battery.

House rule: every spread is a log ratio, s = log(m P_A / P_B) (m a constant multiplier, e.g. 10 ADRs per share), or the
LETF hedge variant s = log I_A - log I_B with the chained implied index
    I_X(t) = I_X(c) * (1 + (P_X(t) / P_X(c) - 1) / k_X),  c = the last US regular-session close strictly before t
(bar ending 16:00 New York, 13:00 on early-close days). The cash funds rebalance at that close, so between two closes the
leveraged relation is exact for the cash ETFs; any perp deviation from it is basis that the next session re-anchors.
All rolling quantities use data up to and including bar t.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd

from ai_trader.research import econ_gate as G
from ai_trader.research.pairs import data as D
from ai_trader.research.pairs.universe import Pair

NY = "America/New_York"
# NYSE full-day holidays and 13:00 early closes, 2025-2027 (published calendars; known in advance, not look-ahead)
HOLIDAYS = {pd.Timestamp(x).date() for x in (
    "2025-01-01", "2025-01-09", "2025-01-20", "2025-02-17", "2025-04-18", "2025-05-26", "2025-06-19", "2025-07-04", "2025-09-01",
    "2025-11-27", "2025-12-25", "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03",
    "2026-09-07", "2026-11-26", "2026-12-25", "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31")}
EARLY = {pd.Timestamp(x).date() for x in ("2025-07-03", "2025-11-28", "2025-12-24", "2026-11-27", "2026-12-24")}
TF_MIN = {"5m": 5, "1h": 60}


def is_trading_day(d) -> bool:
    return d.weekday() < 5 and d not in HOLIDAYS


def session_flags(idx: pd.DatetimeIndex, tf_min: int) -> pd.DataFrame:
    """Per bar: NY date, in_session (bar inside 09:30..close), is_close (the bar that ends at the session close),
    is_preopen (the bar that ends at 09:30)."""
    et = idx.tz_convert(NY)
    day = np.array(et.date)
    m = et.hour * 60 + et.minute
    uniq = {d: (is_trading_day(d), 780 if d in EARLY else 960) for d in set(day)}
    td = np.array([uniq[d][0] for d in day], bool)
    close_min = np.array([uniq[d][1] for d in day])
    ins = td & (m >= 570) & (m + tf_min <= close_min)
    isc = td & (m + tf_min == close_min)
    pre = td & (m + tf_min == 570)
    return pd.DataFrame({"day": day, "in_session": ins, "is_close": isc, "is_preopen": pre}, index=idx)


def implied_log_index(p: np.ndarray, is_close: np.ndarray, k: float) -> np.ndarray:
    """log I(t) of the chained implied index of a fund with daily leverage k (see module doc). Anchor = first bar."""
    p = np.asarray(p, float)
    n = len(p)
    out = np.full(n, np.nan)
    ref_p = p[0]
    ref_li = 0.0
    for i in range(n):
        x = 1.0 + (p[i] / ref_p - 1.0) / k
        out[i] = ref_li + (math.log(x) if x > 0 else np.nan)
        if is_close[i]:
            ref_li, ref_p = out[i], p[i]
    return out


def gearing(p: np.ndarray, is_close: np.ndarray, k: float) -> np.ndarray:
    """Current index elasticity of a daily-reset fund since its last reset: k_eff = k x / (P / P_ref) with
    x = 1 + (P / P_ref - 1) / k the implied index ratio (= k at the reset; drifts after large intraday moves, e.g. a 3x
    fund after a +6 % index move has k_eff 3 x 1.06 / 1.18 = 2.7). Uses the reference close strictly before each bar."""
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ref = p[0]
    for i in range(len(p)):
        r = p[i] / ref
        x = 1.0 + (r - 1.0) / k
        out[i] = k * x / r if r > 0 else np.nan
        if is_close[i]:
            ref = p[i]
    return out


def geared_hedge(p: pd.DataFrame, pr: Pair) -> np.ndarray:
    """Per-bar dollar hedge of leg B per $1 of A that is index-neutral at that bar: -k_eff,A / k_eff,B (LETF pairs);
    -1 for log pairs."""
    if pr.kind != "letf":
        return np.full(len(p), -1.0)
    ic = p.is_close.to_numpy()
    return -gearing(p.a_c.to_numpy(), ic, pr.k_a) / gearing(p.b_c.to_numpy(), ic, pr.k_b)


def panel(pr: Pair, tf: str | None = None, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Bar-aligned panel for a pair: a_c, b_c (closes, forward-filled), a_o, b_o (opens), fund_a, fund_b (funding settled
    at the bar's close), a_v, b_v (turnover), s (the spread), session flags. Index = bar open time (UTC)."""
    tf = tf or pr.tf
    step = pd.Timedelta(minutes=TF_MIN[tf])
    A, B = D.bars(pr.a, tf, prefer_5m=(tf == "1h" and pr.full)), D.bars(pr.b, tf, prefer_5m=(tf == "1h" and pr.full))
    lo, hi = max(A.index.min(), B.index.min()), min(A.index.max(), B.index.max())
    if start:
        lo = max(lo, pd.Timestamp(start, tz="UTC"))
    if end:
        hi = min(hi, pd.Timestamp(end, tz="UTC") - step)
    idx = pd.date_range(lo, hi, freq=step, tz="UTC")
    out = pd.DataFrame(index=idx)
    for k, f in (("a", A), ("b", B)):
        f = f.reindex(idx)
        out[f"{k}_c"] = f.close.ffill()
        out[f"{k}_o"] = f.open.fillna(out[f"{k}_c"].shift(1)).fillna(out[f"{k}_c"])
        out[f"{k}_v"] = f.turnover.fillna(0.0) if "turnover" in f else 0.0
        out[f"{k}_live"] = f.close.notna()
    for k, sym in (("a", pr.a), ("b", pr.b)):
        vals = np.zeros(len(idx))
        fr = D.funding_rates(sym)
        if len(fr):
            pos = idx.get_indexer(pd.DatetimeIndex(fr.event_ts) - step)
            ok = pos >= 0
            np.add.at(vals, pos[ok], fr.rate.to_numpy()[ok])
        out[f"fund_{k}"] = vals
    fl = session_flags(idx, TF_MIN[tf])
    out = out.join(fl)
    out["s"] = spread(out, pr)
    return out


def spread(p: pd.DataFrame, pr: Pair) -> np.ndarray:
    if pr.kind == "letf":
        ic = p.is_close.to_numpy()
        return implied_log_index(p.a_c.to_numpy(), ic, pr.k_a) - implied_log_index(p.b_c.to_numpy(), ic, pr.k_b)
    return np.log(pr.mult_a * p.a_c.to_numpy()) - np.log(p.b_c.to_numpy())


# ------------------------------------------------------------------------------------------------------------ statistics
def ou(s: np.ndarray) -> dict:
    s = np.asarray(s, float)
    s = s[np.isfinite(s)]
    if len(s) < 30:
        return {"n": len(s), "phi": float("nan"), "half_life": float("nan")}
    a, b = s[:-1], s[1:]
    X = np.column_stack([np.ones(len(a)), a])
    c, phi = np.linalg.lstsq(X, b, rcond=None)[0]
    hl = -math.log(2) / math.log(phi) if 0 < phi < 1 else (float("inf") if phi >= 1 else 0.5)
    return {"n": int(len(s)), "phi": float(phi), "half_life": float(hl), "mu": float(c / (1 - phi)) if phi != 1 else float("nan")}


def ou_ci(s: np.ndarray, n_boot: int = 300, seed: int = 20261208) -> dict:
    """OU half-life (bars) with a moving-block bootstrap 90 % CI over (s_{t-1}, s_t) pairs (block = max(24, 3 x HL))."""
    s = np.asarray(s, float)
    s = s[np.isfinite(s)]
    base = ou(s)
    hl = base["half_life"]
    if not np.isfinite(hl) or len(s) < 100:
        base.update(ci90=[float("nan"), float("nan")])
        return base
    a, b = s[:-1], s[1:]
    n = len(a)
    blk = int(min(max(24, 3 * hl), n // 5))
    rng = np.random.default_rng(seed)
    hls = []
    nb = max(n // blk, 1)
    for _ in range(n_boot):
        st = rng.integers(0, n - blk + 1, nb)
        ix = (st[:, None] + np.arange(blk)[None, :]).ravel()
        X = np.column_stack([np.ones(len(ix)), a[ix]])
        phi = np.linalg.lstsq(X, b[ix], rcond=None)[0][1]
        hls.append(-math.log(2) / math.log(phi) if 0 < phi < 1 else (np.inf if phi >= 1 else 0.5))
    hls = np.array(hls)
    base.update(ci90=[float(np.quantile(hls, 0.05)), float(np.quantile(hls, 0.95))], block=blk, share_unit_root=float(np.mean(~np.isfinite(hls))))
    return base


def engle_granger(y: np.ndarray, x: np.ndarray) -> dict:
    from statsmodels.tsa.stattools import coint

    ok = np.isfinite(y) & np.isfinite(x)
    if ok.sum() < 50:
        return {"n": int(ok.sum()), "p": float("nan")}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t, p, _ = coint(y[ok], x[ok], autolag="AIC")
    b = np.polyfit(x[ok], y[ok], 1)
    return {"n": int(ok.sum()), "t": float(t), "p": float(p), "beta": float(b[0]), "alpha": float(b[1])}


def johansen(Y: np.ndarray, k_ar_diff: int = 1) -> dict:
    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    Y = Y[np.all(np.isfinite(Y), axis=1)]
    if len(Y) < 50:
        return {"n": len(Y)}
    r = coint_johansen(Y, det_order=0, k_ar_diff=k_ar_diff)
    rank = 0
    for i in range(len(r.lr1)):
        if r.lr1[i] > r.cvt[i, 1]:
            rank += 1
        else:
            break
    return {"n": int(len(Y)), "trace": [float(v) for v in r.lr1], "trace_crit95": [float(v) for v in r.cvt[:, 1]],
            "rank_trace_95": rank, "evec0": [float(v) for v in r.evec[:, 0]]}


def zero_crossings_per_day(dev: np.ndarray, bars_per_day: int) -> float:
    d = np.asarray(dev, float)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return float("nan")
    sg = np.sign(d)
    sg = sg[sg != 0]
    return float(np.sum(sg[1:] != sg[:-1]) / (len(d) / bars_per_day))


def battery(p: pd.DataFrame, pr: Pair, tf: str, L: int, a: str | None = None, b: str | None = None) -> dict:
    """The mechanism battery on the spread over [a, b): stationarity (1h-sampled level), cointegration of the legs' log
    levels (Engle-Granger, Johansen), OU half-life with CI (base tf and 1h), mean breaks (Bai-Perron on daily means), CUSUM,
    deviation-from-rolling-mean distribution and zero crossings, perp volume and funding difference."""
    q = p
    if a or b:
        m = np.ones(len(p), bool)
        if a:
            m &= p.index >= pd.Timestamp(a, tz="UTC")
        if b:
            m &= p.index < pd.Timestamp(b, tz="UTC")
        q = p[m]
    out: dict = {"start": str(q.index.min()), "end": str(q.index.max()), "bars": int(len(q))}
    if len(q) < 200:
        out["skip"] = "too short"
        return out
    bpd = 288 if tf == "5m" else 24
    h1 = q.s.resample("1h").last().dropna() if tf == "5m" else q.s.dropna()
    out["stationarity_1h"] = G.adf_kpss(h1.to_numpy())
    dly = q.s.resample("1D").mean().dropna()
    out["stationarity_daily"] = G.adf_kpss(dly.to_numpy()) if len(dly) >= 30 else {"n": len(dly), "verdict": "insufficient"}
    la = np.log(q.a_c.resample("1h").last() if tf == "5m" else q.a_c).to_numpy()
    lb = np.log(q.b_c.resample("1h").last() if tf == "5m" else q.b_c).to_numpy()
    if pr.kind == "letf":   # cointegration of the implied-index levels (the hedge variant), not of the raw fund prices
        ic = q.is_close.to_numpy()
        ia = implied_log_index(q.a_c.to_numpy(), ic, pr.k_a)
        ib = implied_log_index(q.b_c.to_numpy(), ic, pr.k_b)
        la = pd.Series(ia, q.index).resample("1h").last().to_numpy() if tf == "5m" else ia
        lb = pd.Series(ib, q.index).resample("1h").last().to_numpy() if tf == "5m" else ib
    out["engle_granger_1h"] = engle_granger(la, lb)
    out["johansen_1h"] = johansen(np.column_stack([la, lb]))
    out["ou_base"] = ou_ci(q.s.to_numpy(), n_boot=200)
    out["ou_base"]["unit"] = tf
    out["ou_1h"] = ou_ci(h1.to_numpy(), n_boot=300)
    out["ou_1h"]["unit"] = "1h"
    if len(dly) >= 20:
        bp = G.bai_perron(dly.to_numpy(), np.ones((len(dly), 1)), max_breaks=3)
        mm = bp.get("m", {})
        out["bai_perron_daily"] = {"bic_m": bp.get("bic_m"), "UDmax": bp.get("UDmax"), "UDmax_significant": bp.get("UDmax_significant"),
                                   "breaks": {m: [str(dly.index[min(i, len(dly) - 1)].date()) for i in v.get("breaks", [])] for m, v in mm.items()},
                                   "supF": {m: v.get("supF") for m, v in mm.items()},
                                   "note": "daily means; sup-F is oversized under serial correlation: descriptive"}
        out["cusum_daily"] = G.cusum_tests(dly.to_numpy(), np.ones((len(dly), 1)))
    dev = (q.s - q.s.rolling(L, min_periods=int(0.8 * L)).mean()).to_numpy() * 1e4
    d = dev[np.isfinite(dev)]
    out["dev_bp"] = {"L": L, "sd": float(np.std(d)), "abs_q50": float(np.quantile(np.abs(d), 0.5)), "abs_q90": float(np.quantile(np.abs(d), 0.9)),
                     "abs_q99": float(np.quantile(np.abs(d), 0.99)), "abs_max": float(np.max(np.abs(d))),
                     "kurtosis": float(pd.Series(d).kurt())}
    out["crossings_per_day"] = zero_crossings_per_day(dev, bpd)
    out["level"] = {"s_mean": float(q.s.mean()), "s_sd": float(q.s.std()), "s_last": float(q.s.iloc[-1]),
                    "s_q05": float(q.s.quantile(0.05)), "s_q95": float(q.s.quantile(0.95))}
    days = max((q.index.max() - q.index.min()) / pd.Timedelta("1D"), 1)
    out["turnover_usd_day"] = {"a": float(q.a_v.sum() / days), "b": float(q.b_v.sum() / days)}
    fa, fb = q.fund_a.sum() / days * 365 * 1e4, q.fund_b.sum() / days * 365 * 1e4
    out["funding_bp_year"] = {"a": float(fa), "b": float(fb), "long_spread_carry": float(-(fa + pr.hedge * fb))}
    return out
