"""FUTPANEL data: the declared spread list (D-FUTRV-LIST), spread frames from trendsr.data.roll_frame('cal') legs, the
V11 panel (fastv11.precompute on TRENDSR's 46 markets) and per-market daily OHLC with the V11 engine's vol estimate.

Spread construction (registered):
  legs       trendsr.data.roll_frame(code, 'cal') on its own sessions; YM (not a V11 market) is injected into an in-memory
             copy of UNIVERSE exactly as ideation13.dchecks._leg_frames / v11u.common.panel_frames do.
  index      intersection of the legs' sessions.
  LA, LB     roll-adjusted log indices: cumulative sum of log(1 + r_cc) on the leg's own sessions (roll gaps removed),
             read at the spread's sessions. CRUSH numerator: cumulative log of the value-weighted daily return of
             0.022 ZM + 0.11 ZL (weights from the previous session's raw closes).
  beta_t     1, except the curve spreads ZT_ZN and ZN_ZB: trailing OLS beta of dLA on dLB over 252 sessions (>= 126),
             through session t (the hedge set at close t).
  x_raw      the economic log ratio of raw front-month closes: ln(w_A P_A) - beta_t ln(P_B) (CRUSH: ln(0.022 ZM + 0.11 ZL)
             - ln(ZS / 100)). Primary level for OSA-FUTRV-AR and MON-FUTRV.
  x_adj      the roll-adjusted spread index: cumulative sum of dLA_s - beta_{s-1} dLB_s (level arm; trait level).
  y_t(h)     tradable h-session change: (LA_{t+h} - LA_t) - beta_t (LB_{t+h} - LB_t) (a window crossing a roll is adjusted
             by the detected gap, through r_cc).
  roll       either leg has an accepted roll on the session (origins on such sessions are excluded).
"""

from __future__ import annotations

import contextlib
import warnings

import numpy as np
import pandas as pd

YM = ("YM=F", "Equity", "F", "USD", 5, 1.0, "HMUZ", 15)

# id, identity, numerator (code, weight), denominator code, hedge ('fixed' | 'beta')
SPREADS: list[tuple] = [
    ("RB_CL", "gasoline crack RB x 42 / CL", ("RB", 42.0), "CL", "fixed"),
    ("HO_CL", "heating-oil crack HO x 42 / CL", ("HO", 42.0), "CL", "fixed"),
    ("CRUSH", "soybean board crush (ZM x 0.022 + ZL x 0.11) / ZS", ("ZM+ZL", None), "ZS", "fixed"),
    ("GC_SI", "gold / silver", ("GC", 1.0), "SI", "fixed"),
    ("GC_PL", "gold / platinum", ("GC", 1.0), "PL", "fixed"),
    ("PL_PA", "platinum / palladium", ("PL", 1.0), "PA", "fixed"),
    ("HG_GC", "copper / gold", ("HG", 1.0), "GC", "fixed"),
    ("ZC_ZW", "corn / wheat", ("ZC", 1.0), "ZW", "fixed"),
    ("GF_LE", "feeder / live cattle", ("GF", 1.0), "LE", "fixed"),
    ("ZT_ZN", "2y / 10y curve (trailing-beta weighted)", ("ZT", 1.0), "ZN", "beta"),
    ("ZN_ZB", "10y / 30y curve (trailing-beta weighted)", ("ZN", 1.0), "ZB", "beta"),
    ("ES_NQ", "equity size / style", ("ES", 1.0), "NQ", "fixed"),
    ("ES_RTY", "large / small cap", ("ES", 1.0), "RTY", "fixed"),
    ("ES_YM", "S&P / Dow", ("ES", 1.0), "YM", "fixed"),
    ("6E_6S", "EUR / CHF", ("6E", 1.0), "6S", "fixed"),
    ("6A_6N", "AUD / NZD", ("6A", 1.0), "6N", "fixed"),
    ("6E_6B", "EUR / GBP", ("6E", 1.0), "6B", "fixed"),
    ("6A_6C", "AUD / CAD", ("6A", 1.0), "6C", "fixed"),
    ("NG_CL", "gas / oil", ("NG", 1.0), "CL", "fixed"),
]
SIDS = [s[0] for s in SPREADS]
CRUSH_W = {"ZM": 0.022, "ZL": 0.11}


def legs_of(sid: str) -> list[str]:
    s = next(x for x in SPREADS if x[0] == sid)
    return (["ZM", "ZL"] if s[2][0] == "ZM+ZL" else [s[2][0]]) + [s[3]]


def all_leg_codes() -> list[str]:
    return sorted({c for s in SIDS for c in legs_of(s)})


@contextlib.contextmanager
def source_ctx(source: str = "frozen"):
    """Point trendsr.data at the forward producer's merged cache first (source='forward'; as trendsr.forward._use_forward_raw
    / trendhs.panel.inputs) and inject YM into UNIVERSE in memory; both are restored on exit."""
    from ai_trader.research.trendsr import data as D
    from ai_trader.research.trendsr import forward as FW

    orig = D.raw_path
    had = "YM" in D.UNIVERSE
    if source == "forward":
        def raw_path(tk: str):
            p = FW.FRAW / D._fname(tk)
            return p if p.exists() else orig(tk)

        D.raw_path = raw_path
    if not had:
        D.UNIVERSE["YM"] = YM
    try:
        yield D
    finally:
        D.raw_path = orig
        if not had:
            D.UNIVERSE.pop("YM", None)


def leg_frames(codes, source: str = "frozen") -> dict:
    with source_ctx(source) as D, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {c: D.roll_frame(c, mode="cal") for c in codes}


def leg_index(f: pd.DataFrame) -> pd.Series:
    """Roll-adjusted log index on the leg's own sessions (0 at its first session)."""
    r = np.log1p(f["r_cc"].astype(float).clip(lower=-0.95))
    return r.cumsum()


def rolling_beta(da: np.ndarray, db: np.ndarray, win: int, mn: int) -> np.ndarray:
    a = pd.Series(da)
    b = pd.Series(db)
    cov = a.rolling(win, min_periods=mn).cov(b)
    var = b.rolling(win, min_periods=mn).var()
    return (cov / var.where(var > 0)).to_numpy()


def spread_frame(sid: str, fr: dict) -> pd.DataFrame:
    from . import common as C

    s = next(x for x in SPREADS if x[0] == sid)
    legs = legs_of(sid)
    idx = None
    for lg in legs:
        ix = fr[lg].index
        idx = ix if idx is None else idx.intersection(ix)
    idx = idx.sort_values()
    LI = {lg: leg_index(fr[lg]).reindex(idx) for lg in legs}
    PR = {lg: fr[lg]["close"].astype(float).reindex(idx) for lg in legs}
    roll = np.zeros(len(idx), bool)
    for lg in legs:
        roll |= fr[lg]["roll"].reindex(idx).fillna(False).to_numpy(bool)
    if s[2][0] == "ZM+ZL":
        N = CRUSH_W["ZM"] * PR["ZM"] + CRUSH_W["ZL"] * PR["ZL"]
        wM = (CRUSH_W["ZM"] * PR["ZM"] / N).shift(1)
        wL = (CRUSH_W["ZL"] * PR["ZL"] / N).shift(1)
        rM, rL = np.expm1(LI["ZM"].diff()), np.expm1(LI["ZL"].diff())
        rN = (wM * rM + wL * rL).fillna(0.0)
        LA = np.log1p(rN.clip(lower=-0.95)).cumsum()
        xA = np.log(N)
        B = s[3]
        xB = np.log(PR[B] / 100.0)
    else:
        A, w = s[2]
        B = s[3]
        LA = LI[A]
        xA = np.log(w * PR[A])
        xB = np.log(PR[B])
    LB = LI[B]
    dA, dB = LA.diff().to_numpy(), LB.diff().to_numpy()
    if s[4] == "beta":
        beta = rolling_beta(dA, dB, C.BETA_WIN, C.BETA_MIN)
    else:
        beta = np.ones(len(idx))
    bprev = np.r_[np.nan, beta[:-1]]
    dS = dA - bprev * dB
    dS[0] = 0.0
    x_adj = np.cumsum(np.where(np.isfinite(dS), dS, 0.0))      # before a curve beta exists the index is flat (unused)
    out = pd.DataFrame({"LA": LA.to_numpy(), "LB": LB.to_numpy(), "beta": beta, "x_raw": xA.to_numpy() - beta * xB.to_numpy(),
                        "x_adj": x_adj, "dS": dS, "roll": roll}, index=idx)
    return out


def target(S: pd.DataFrame, h: int) -> np.ndarray:
    """y_t(h) by position (NaN where t + h is beyond the data)."""
    LA, LB, b = S["LA"].to_numpy(), S["LB"].to_numpy(), S["beta"].to_numpy()
    n = len(S)
    y = np.full(n, np.nan)
    if n > h:
        y[:-h] = (LA[h:] - LA[:-h]) - b[:-h] * (LB[h:] - LB[:-h])
    return y


def spreads(source: str = "frozen") -> tuple[dict, dict]:
    fr = leg_frames(all_leg_codes(), source)
    return {sid: spread_frame(sid, fr) for sid in SIDS}, fr


def union_calendar(fr: dict) -> pd.DatetimeIndex:
    idx = None
    for f in fr.values():
        idx = f.index if idx is None else idx.union(f.index)
    return idx.sort_values()


def origin_dates(cal: pd.DatetimeIndex, lo: str, hi: str | None = None, step: int = 20) -> pd.DatetimeIndex:
    """Global origin grid: every `step`-th session of the union calendar from the first session >= lo (<= hi)."""
    c = cal[cal >= pd.Timestamp(lo)]
    if hi is not None:
        c = c[c <= pd.Timestamp(hi)]
    return c[::step]


# ============================================================================ V11 panel (46 markets)
def v11_inputs(source: str = "frozen"):
    from ai_trader.research.trendhs import panel as TP

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return TP.inputs(source)


def v11_pre(source: str = "frozen"):
    """(pre, frames, meta): fastv11.precompute of the official V11 sleeve config on TRENDSR's 46 markets."""
    from ai_trader.research.trendsr import engine as E
    from ai_trader.research.v11u import fastv11 as F

    fr, meta, fx, rf = v11_inputs(source)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pre = F.precompute(fr, meta, fx, rf, E.Cfg(sleeves=("trend",)))
    return pre, fr, meta


# ============================================================================ OHLC panel (OSA-FUTVOL-RANGE)
def ohlc_frame(code: str, source: str = "frozen") -> pd.DataFrame:
    """Per market on its own sessions: raw O/H/L/C, the roll-cleaned close-to-close log return r, the roll-cleaned
    overnight log gap g (0 on roll days; bad opens flagged), the V11 engine's daily vol estimate as a relative sd
    (instrument_signals daily_vol_abs / close), and flags (roll, bad bar)."""
    from ai_trader.research.trendsr import engine as E

    with source_ctx(source) as D, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tk = D.UNIVERSE[code][0]
        f = D.roll_frame(code, mode="cal")
        raw = D.load_px(tk)
        sig = E.instrument_signals(f, E.Cfg(sleeves=("trend",)))
    raw = raw.reindex(f.index)
    o, h, lo, c = (raw[k].astype(float) for k in ("open", "high", "low", "close"))
    tol = 1e-9
    bad_o = ~np.isfinite(o) | (o <= 0) | (o == c)
    incons = (h < np.maximum(o, c) * (1 - tol)) | (lo > np.minimum(o, c) * (1 + tol))
    hl = (h == lo) | ~np.isfinite(h) | ~np.isfinite(lo) | (lo <= 0)
    rep = (h == h.shift(1)) & (lo == lo.shift(1))
    bad = (bad_o | incons | hl | rep).to_numpy(bool)
    r = np.log1p(f["r_cc"].astype(float).clip(lower=-0.95)).to_numpy()
    g = np.log1p(f["r_gap"].astype(float).clip(lower=-0.95)).to_numpy()
    out = pd.DataFrame({"open": o.to_numpy(), "high": h.to_numpy(), "low": lo.to_numpy(), "close": c.to_numpy(), "r": r, "g": g,
                        "v11_sd": (sig["daily_vol_abs"] / f["close"]).to_numpy(), "roll": f["roll"].to_numpy(bool), "bad": bad}, index=f.index)
    out.iloc[0, out.columns.get_loc("r")] = np.nan
    return out


def ohlc_rule(code: str, source: str = "frozen") -> dict:
    """D-FUT-OHLC's pre-set drop rule (IS inconsistent > 1 % or degenerate (h = l or repeated range) > 5 %), recomputed."""
    with source_ctx(source) as D:
        d = D.load_px(D.UNIVERSE[code][0])
    d = d[d.index >= pd.Timestamp("2005-01-04")]
    o, h, lo, c = (d[x].astype(float) for x in ("open", "high", "low", "close"))
    tol = 1e-9
    incons = (h < np.maximum(o, c) * (1 - tol)) | (lo > np.minimum(o, c) * (1 + tol))
    hl = h == lo
    rep = (h == h.shift(1)) & (lo == lo.shift(1))
    m = d.index <= pd.Timestamp("2026-06-30")
    n = int(m.sum())
    inc = float(incons[m].mean()) if n else None
    deg = float((hl | rep)[m].mean()) if n else 1.0
    return {"sessions_IS": n, "inconsistent_IS": inc, "degenerate_IS": deg, "drop": bool(n == 0 or inc > 0.01 or deg > 0.05)}


def range_proxies(F: pd.DataFrame) -> dict:
    """Daily variance proxies: CC = r^2; GK, PK (Parkinson), RS (Rogers-Satchell), each = overnight g^2 + the intraday
    estimator on the bar's O/H/L/C; bad bars fall back to r^2."""
    o, h, lo, c, r, g, bad = (F[k].to_numpy() for k in ("open", "high", "low", "close", "r", "g", "bad"))
    with np.errstate(invalid="ignore", divide="ignore"):
        hl = np.log(h / lo)
        co = np.log(c / o)
        hc, ho, lc, lo_ = np.log(h / c), np.log(h / o), np.log(lo / c), np.log(lo / o)
    g2 = np.where(np.isfinite(g), g * g, 0.0)
    cc = r * r
    gk = g2 + 0.5 * hl ** 2 - (2 * np.log(2) - 1) * co ** 2
    pk = g2 + hl ** 2 / (4 * np.log(2))
    rs = g2 + hc * ho + lc * lo_
    out = {"CC": cc}
    for k, v in (("GK", gk), ("PK", pk), ("RS", rs)):
        v = np.where(bad | ~np.isfinite(v) | (v < 0), cc, v)
        out[k] = v
    return out
