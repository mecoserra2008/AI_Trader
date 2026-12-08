"""TSX2: does the IPO-day ratio work as an anchor for s = log(P_SPCX / P_TSLA)? Six angles, EXPLORATORY ONLY.

    PYTHONIOENCODING=utf-8 uv run python -W ignore -m ai_trader.research.tsx.anchor run   # writes data/research/tsx/out2/

The user (2026-12-08): "use log(P_SPCX / P_TSLA) on the IPO day as the base ratio and trade reversion to it". Every number
this module computes is on 2026-06-15 .. 2026-12-07, which was already seen in the TSX / TSX2 exploration, so it is labelled
EXPLORATORY and is design data, never evidence. Evidence comes only from the forward scorer (tsx/forward2.py, from
2026-12-08 00:00 UTC, family TSX2). Primaries were fixed in the diary before any number here was computed (2026-12-08).

Angles
  1 fixed anchors   cash IPO close, first-day typical price (VWAP proxy: Yahoo has no intraday bars for 06-12), first-week
                    mean of the cash close ratio, the perp's first 24 h. Enter at |s - A| >= k, exit at A; also with a time
                    stop and a stop-loss. Full P&L path, drawdown, time in trade, adverse excursion, "never came back".
  2 resetting       EWMA anchor (half-life grid), re-anchor at online Bai-Perron breaks (re-estimated every US close on the
                    data up to that close only) and at Page-CUSUM alarms; the TSX rolling z-score at 1h for comparison.
  3 momentum        TSMOM on the log ratio (sign of the L-day change, L = 1..20 trading days) and "away from the anchor".
  4 fundamental     market-cap and float-adjusted market-cap ratios (share counts and the SPCX lockup schedule, public
                    sources) and the merger-implied expected spread.
  5 diagnostics     ADF / KPSS, ADF without a constant on s - A (reversion to that particular level), Lo-MacKinlay variance
                    ratios, AR(1) / OU half-lives with confidence intervals, a driftless random-walk first-passage benchmark.
  6 limits          leg sizing at $2 worst case with gap risk, funding on both legs, slots.

Execution and costs as tsx.book (signal at the close of bar t, fill at the open of bar t + 1, entries pegged maker 3.3 bp a
leg, exits taker 7.5 bp a leg, funding at actual rates). Dollar P&L uses simple returns and is labelled as such.
"""

from __future__ import annotations

import json
import math
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from ai_trader.research import econ_gate as G
from ai_trader.research.tsx import book as B
from ai_trader.research.tsx import data as D
from ai_trader.research.tsx import spread as S

WARM = "2026-06-15"
TRADE_FROM = "2026-06-19"     # every anchor is known by then (the first-week anchor closes 06-18 20:00 UTC)
EXPL_END = "2026-12-08"       # exploratory data end (exclusive); forward evidence starts here
OUT = D.BASE / "out2"
COST = dict(c_in=3.3, c_out=7.5)
DECISION_HOUR_UTC = 20        # the 1h bar opening 20:00 UTC (closing 21:00 UTC, after the cash close all year)
BIG = 99.0

# ---- angle 1 grid (declared before running; primary fixed in the diary 2026-12-08)
ANCHORS = ("cash_close", "cash_vwap_proxy", "first_week", "perp_24h")
K_GRID = (0.05, 0.10, 0.20, 0.30)
EXITS = {"pure": dict(stop=None, hold=None), "time30d": dict(stop=None, hold=30 * 24), "stop15": dict(stop=0.15, hold=None)}
PRIMARY_1 = ("cash_close", 0.10, "pure")
# ---- angle 2 grid
EWMA_HL_D = (5, 10, 20, 40)
EWMA_Z = (1.5, 2.0)
PRIMARY_2 = ("ewma", 20, 2.0)
BP_K = (0.05, 0.10)
CUSUM_H = (4.0, 8.0)
CUSUM_K = (0.05, 0.10)
ROLL_L = (120, 480)
# ---- angle 3 grid
TSMOM_L = (1, 2, 3, 5, 10, 15, 20)
PRIMARY_3 = 5

# ---- angle 4: public share counts (research/reports/tsx2_2026-12-08.md, Sources)
SPCX_SHARES = 13.58e9          # Tokenomist SPCX page (13.08 B at the IPO pricing per Stocktwits / NPR)
TSLA_SHARES = 3.952757946e9    # Tesla Q3 2026 10-Q cover page, as of 2026-10-15
# cumulative SPCX free float (approximate): IPO 638.89 M shares, then the staggered lockup releases (TSX report timeline;
# Tokenomist dates the 1.30 B post-Q3 release 10-22). Musk's 6.07 B stay locked until 2027-06.
SPCX_FLOAT_STEPS = [("2026-06-12", 638.89e6), ("2026-08-06", 911.5e6), ("2026-08-20", 319e6), ("2026-09-09", 319e6),
                    ("2026-09-10", 59e6), ("2026-09-24", 328e6), ("2026-10-09", 328e6), ("2026-10-22", 1300e6),
                    ("2026-10-24", 328e6), ("2026-12-08 21:00", 797.6e6)]
PREMIUMS = (0.20, 0.25, 0.30)


def _c(o):
    if isinstance(o, dict):
        return {str(k): _c(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_c(v) for v in o]
    if isinstance(o, float | np.floating):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.integer | np.bool_):
        return o.item()
    if isinstance(o, pd.Timestamp):
        return str(o)
    return o


# ================================================================================================== anchors
def cash_daily() -> pd.DataFrame:
    s, t = D.cash("SPCX", "1d"), D.cash("TSLA", "1d")
    j = s[["high", "low", "close"]].join(t[["high", "low", "close"]], rsuffix="_t", how="inner")
    j["lr"] = np.log(j.close / j.close_t)
    j.index = j.index.tz_convert(S.NY).date
    return j


def anchors(p1h: pd.DataFrame) -> dict:
    """Each anchor's value and the UTC time from which it is known (no trade uses an anchor before that time)."""
    c = cash_daily()
    d0 = c.index[0]                                 # 2026-06-12, the IPO day
    tp_s = (c.high.iloc[0] + c.low.iloc[0] + c.close.iloc[0]) / 3
    tp_t = (c.high_t.iloc[0] + c.low_t.iloc[0] + c.close_t.iloc[0]) / 3
    first5 = c.lr.iloc[:5]
    p24 = p1h.spread.iloc[:24]
    close_utc = lambda d: pd.Timestamp(d).tz_localize(S.NY) + pd.Timedelta("16h")  # noqa: E731
    return {
        "cash_close": {"value": float(c.lr.iloc[0]), "known": str(close_utc(d0).tz_convert("UTC")),
                       "what": f"cash close {d0}: SPCX {c.close.iloc[0]:.2f} / TSLA {c.close_t.iloc[0]:.2f}"},
        "cash_vwap_proxy": {"value": float(math.log(tp_s / tp_t)), "known": str(close_utc(d0).tz_convert("UTC")),
                            "what": f"first-day typical price (H+L+C)/3: SPCX {tp_s:.2f} / TSLA {tp_t:.2f} (no intraday cash bars for 06-12)"},
        "first_week": {"value": float(first5.mean()), "known": str(close_utc(first5.index[-1]).tz_convert("UTC")),
                       "what": f"mean cash close log ratio {first5.index[0]} .. {first5.index[-1]} (5 sessions)"},
        "perp_24h": {"value": float(p24.mean()), "known": str(p24.index[-1] + pd.Timedelta("1h")),
                     "what": f"mean 1h perp log spread {p24.index[0]} .. {p24.index[-1] + pd.Timedelta('1h')}"},
    }


def decision_rows(p: pd.DataFrame) -> np.ndarray:
    """Rows of the 1h panel that are the daily decision bar (opens 20:00 UTC) on a US trading day."""
    days = S.trading_days()
    d = np.array(p.index.date)
    return np.where((p.index.hour == DECISION_HOUR_UTC) & np.isin(d, np.array(sorted(days), dtype=object)))[0]


def daily_close(p: pd.DataFrame) -> pd.Series:
    r = decision_rows(p)
    return pd.Series(p.spread.to_numpy()[r], index=p.index[r] + pd.Timedelta("1h"))   # indexed by the close time


# ================================================================================================== books
def position_book(p: pd.DataFrame, target: np.ndarray, c_in: float = 3.3, c_out: float = 7.5) -> tuple[np.ndarray, np.ndarray]:
    """Always-on position path: target[t] in {-1, 0, +1} is decided at the close of bar t and filled at the open of bar
    t + 1 (+1 = long SPCX $1 / short TSLA $1, share counts fixed at each change). Returns (per-bar net P&L in bp of one
    leg's notional, position held over each bar). Closing a unit costs c_out per leg on the current notional, opening one
    c_in per leg; funding at every settlement (a long leg pays a positive rate)."""
    n = len(p)
    so, to = p.s_o.to_numpy(), p.t_o.to_numpy()
    fs, ft = p.fund_s.to_numpy(), p.fund_t.to_numpy()
    tg = np.nan_to_num(np.asarray(target, float))
    pnl, held = np.zeros(n), np.zeros(n)
    pos, ns, nt = 0.0, 0.0, 0.0
    for j in range(1, n - 1):
        want = tg[j - 1]
        if want != pos:
            if pos != 0:
                pnl[j] -= c_out * (ns * so[j] + nt * to[j])
            if want != 0:
                ns, nt = 1.0 / so[j], 1.0 / to[j]
                pnl[j] -= c_in * 2
            pos = want
        held[j] = pos
        if pos != 0:
            pnl[j] += pos * (ns * (so[j + 1] - so[j]) - nt * (to[j + 1] - to[j])) * 1e4
            pnl[j] += -pos * (ns * so[j + 1] * fs[j] - nt * to[j + 1] * ft[j]) * 1e4
    return pnl, held


def _pos_from_trades(tr: pd.DataFrame, idx: pd.DatetimeIndex) -> np.ndarray:
    held = np.zeros(len(idx))
    for _, r in tr.iterrows():
        a, b = idx.get_loc(r.entry_ts), idx.get_loc(r.exit_ts)
        held[a:b] = r.side
    return held


def book_report(p: pd.DataFrame, tr: pd.DataFrame, pnl: np.ndarray, held: np.ndarray, a: str = TRADE_FROM,
                b: str = EXPL_END, dev: np.ndarray | None = None) -> dict:
    """P&L path statistics over [a, b): totals, drawdown, time in trade, per-trade adverse excursion."""
    m = np.asarray((p.index >= pd.Timestamp(a, tz="UTC")) & (p.index < pd.Timestamp(b, tz="UTC")))
    x = pnl[m]
    cum = np.cumsum(x)
    dd = cum - np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    out = {"net_bp": float(x.sum()), "max_dd_bp": float(dd.min()) if len(dd) else 0.0,
           "time_in_trade": float((held[m] != 0).mean()), "hours": int(m.sum())}
    if tr is not None and len(tr):
        t = tr[(tr.entry_ts >= pd.Timestamp(a, tz="UTC")) & (tr.entry_ts < pd.Timestamp(b, tz="UTC"))].copy()
        if len(t):
            mae, mae_dev = [], []
            for _, r in t.iterrows():
                i0, i1 = p.index.get_loc(r.entry_ts), p.index.get_loc(r.exit_ts)
                seg = np.cumsum(pnl[i0:i1 + 1])
                mae.append(float(seg.min()))
                if dev is not None:
                    dv = dev[i0:i1 + 1]
                    mae_dev.append(float(np.nanmax(-r.side * (dv - dev[i0]))) if np.isfinite(dv).any() else np.nan)
            t["mae_bp"] = mae
            end = pd.Timestamp(b, tz="UTC")
            out.update(trades=len(t), net_bp_per_trade=float(t.net_bp.mean()), gross_bp=float(t.gross_bp.sum()),
                       cost_bp=float(t.cost_bp.sum()), funding_bp=float(t.funding_bp.sum()), hit=float((t.net_bp > 0).mean()),
                       worst_trade_bp=float(t.net_bp.min()), worst_mae_bp=float(min(mae)),
                       mean_days=float(t.bars.mean() / 24), max_days=float(t.bars.max() / 24),
                       reasons=t.reason.value_counts().to_dict(),
                       open_at_end=bool((t.exit_ts >= end - pd.Timedelta("1h")).any() or (t.reason == "end").any()))
            if dev is not None:
                out["worst_adverse_log_move"] = float(np.nanmax(mae_dev))
        else:
            out["trades"] = 0
    return out


def daily_stream(pnl: np.ndarray, idx: pd.DatetimeIndex, a: str = TRADE_FROM, b: str = EXPL_END) -> pd.Series:
    d = pd.Series(pnl, index=idx).resample("1D").sum()
    return d[(d.index >= pd.Timestamp(a, tz="UTC")) & (d.index < pd.Timestamp(b, tz="UTC"))]


def anchor_book(p: pd.DataFrame, A: float, known: str, k: float, exit_: str, entry_session_only: bool = True):
    dev = p.spread.to_numpy() - A
    dev = np.where(p.index >= pd.Timestamp(known), dev, np.nan)
    e = EXITS[exit_]
    spec = B.BookSpec(z_in=k, z_out=0.0, z_stop=(k + e["stop"]) if e["stop"] else BIG, max_hold=e["hold"] or 10**9,
                      entry_session_only=entry_session_only, **COST)
    gate = np.asarray(p.index >= pd.Timestamp(TRADE_FROM, tz="UTC"))
    tr, pnl = run_rearm(p, dev, spec, gate)
    return tr, pnl, dev


def run_rearm(p: pd.DataFrame, dev: np.ndarray, spec: B.BookSpec, gate: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """tsx.book.run with re-arming: after a stop-loss or time-stop exit no new entry is taken until |dev| has come back
    inside z_in (otherwise a stopped trade is re-opened at the next bar and the stop only adds costs)."""
    z = np.array(dev, float)
    seen: set = set()
    while True:
        tr, pnl = B.run(p, z, spec, gate=gate)
        new = [r for r in tr.itertuples() if r.reason in ("stop", "time") and r.exit_ts not in seen] if len(tr) else []
        if not new:
            return tr, pnl
        r = new[0]
        seen.add(r.exit_ts)
        i = p.index.get_loc(r.exit_ts)
        inside = np.where(np.abs(dev[i:]) < spec.z_in)[0]
        z[i: i + inside[0] if len(inside) else len(z)] = np.nan


# ================================================================================================== angle 2 anchors
def ewma_z(s: pd.Series, hl_h: int) -> tuple[np.ndarray, np.ndarray]:
    m = s.ewm(halflife=hl_h, min_periods=hl_h).mean()
    d = s - m
    v = (d ** 2).ewm(halflife=hl_h, min_periods=hl_h).mean()
    return (d / np.sqrt(v.where(v > 0))).to_numpy(), m.to_numpy()


def bp_anchor_daily(dc: pd.Series, min_n: int = 30, max_breaks: int = 3) -> pd.DataFrame:
    """Online Bai-Perron: at every US close i (n >= min_n) the mean-shift model is re-estimated on closes 0..i ONLY (BIC
    picks 0..max_breaks breaks); the anchor is the mean since the last break. Point in time: row i uses rows <= i."""
    y = dc.to_numpy()
    rows = []
    for i in range(len(y)):
        if i + 1 < min_n:
            rows.append((np.nan, None, 0))
            continue
        r = G.bai_perron(y[: i + 1], np.ones((i + 1, 1)), max_breaks=max_breaks)
        m = r.get("bic_m", 0) if "m" in r else 0
        last = r["m"][m]["breaks"][-1] if m else 0
        rows.append((float(y[last: i + 1].mean()), str(dc.index[last]), m))
    return pd.DataFrame(rows, index=dc.index, columns=["anchor", "last_break", "m"])


def cusum_anchor_daily(dc: pd.Series, h: float, k: float = 0.5, burn: int = 5, sd_w: int = 20) -> pd.DataFrame:
    """Re-anchor at Page-CUSUM alarms. Within a regime the anchor is the mean of the closes since the regime started; each
    new close is standardised against the anchor before it, z = (y_i - mean_{<i}) / max(sd of the regime levels, sd of
    the last sd_w daily changes x sqrt(regime length)). An alarm starts a new regime at that close; the first `burn`
    closes of a regime have no anchor (no trading)."""
    y = dc.to_numpy()
    dy = pd.Series(y).diff().rolling(sd_w, min_periods=5).std().to_numpy()
    start, sp, sm = 0, 0.0, 0.0
    rows = []
    for i in range(len(y)):
        n_prev = i - start
        if n_prev < burn:
            rows.append((np.nan, False, start))
            continue
        prev = y[start:i]
        sd_lvl = prev.std(ddof=1)
        sd_rw = (dy[i] if np.isfinite(dy[i]) else 0.04) * math.sqrt(max(n_prev, 1)) / 2
        z = (y[i] - prev.mean()) / max(sd_lvl, sd_rw, 1e-4)
        sp, sm = max(0.0, sp + z - k), max(0.0, sm - z - k)
        if max(sp, sm) > h:
            start, sp, sm = i, 0.0, 0.0
            rows.append((np.nan, True, start))
            continue
        rows.append((float(y[start: i + 1].mean()), False, start))
    return pd.DataFrame(rows, index=dc.index, columns=["anchor", "alarm", "regime_start"])


def to_hourly(daily: pd.Series, idx: pd.DatetimeIndex) -> np.ndarray:
    """A value known at a daily close time c applies to bars opening at or after c."""
    return daily.reindex(idx.union(daily.index)).ffill().reindex(idx).to_numpy()


# ================================================================================================== angle 3
def tsmom_target(p: pd.DataFrame, L: int) -> np.ndarray:
    r = decision_rows(p)
    sp = p.spread.to_numpy()
    tg = np.full(len(p), np.nan)
    for i in range(L, len(r)):
        tg[r[i]] = np.sign(sp[r[i]] - sp[r[i - L]])
    tg = pd.Series(tg).ffill().fillna(0.0).to_numpy().copy()
    tg[np.asarray(p.index < pd.Timestamp(TRADE_FROM, tz="UTC") - pd.Timedelta("1h"))] = 0.0
    return tg


# ================================================================================================== angle 5
def variance_ratio(x: np.ndarray, q: int) -> dict:
    """Lo-MacKinlay (1988) variance ratio of the increments x (overlapping q-sums) with the heteroskedasticity-robust z*."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    mu = x.mean()
    e = x - mu
    s1 = (e @ e) / (n - 1)
    cs = np.concatenate([[0.0], np.cumsum(x)])
    sq = cs[q:] - cs[:-q] - q * mu
    m = q * (n - q + 1) * (1 - q / n)
    sqv = (sq @ sq) / m
    vr = sqv / s1
    theta = 0.0
    den = (e @ e) ** 2
    for j in range(1, q):
        delta = n * float((e[j:] ** 2) @ (e[:-j] ** 2)) / den
        theta += (2 * (q - j) / q) ** 2 * delta
    z = (vr - 1) / math.sqrt(theta / n) if theta > 0 else float("nan")   # Var(VR) ~ theta / n
    return {"q": q, "n": n, "vr": float(vr), "z_robust": float(z), "p_two_sided": float(2 * (1 - stats.norm.cdf(abs(z))))}


def ar1_half_life(y: np.ndarray, const: bool = True, hac: int = 5) -> dict:
    """AR(1) y_t = c + phi y_{t-1} + e (const) or y_t = phi y_{t-1} + e (reversion toward 0, i.e. toward the anchor).
    Newey-West se of phi; half-life ln 2 / -ln phi (in rows) with the CI from the phi interval (an upper phi >= 1 gives an
    infinite bound); Kendall's small-sample bias correction phi + (1 + 3 phi) / n reported."""
    import statsmodels.api as sm

    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    a, b = y[:-1], y[1:]
    X = sm.add_constant(a) if const else a[:, None]
    r = sm.OLS(b, X).fit(cov_type="HAC", cov_kwds={"maxlags": hac})
    phi, se = float(r.params[-1]), float(r.bse[-1])

    def hl(f: float) -> float:
        return float("inf") if f >= 1 else (math.log(2) / -math.log(f) if f > 0 else 0.0)

    n = len(b)
    phi_bc = phi + (1 + 3 * phi) / n if const else phi
    lo, hi = phi - 1.96 * se, phi + 1.96 * se
    return {"n": n, "const": const, "phi": phi, "se_hac": se, "phi_bias_corrected": phi_bc, "half_life": hl(phi),
            "half_life_bias_corrected": hl(phi_bc), "half_life_ci95": [hl(lo), hl(hi)],
            "mu": float(r.params[0] / (1 - phi)) if const and phi != 1 else 0.0}


def adf_level(d: np.ndarray, regression: str) -> dict:
    from statsmodels.tsa.stattools import adfuller

    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = adfuller(d, regression=regression, autolag="AIC")
    return {"regression": regression, "stat": float(a[0]), "p": float(a[1]), "lags": int(a[2]), "n": int(a[3])}


def rw_first_passage(k: float, sigma: float, T: int, cost_bp: float, n_sim: int = 20000, seed: int = 20261208) -> dict:
    """Driftless Gaussian random walk of the deviation (daily sd sigma) started at -k: a long-spread trade that exits at the
    anchor (0) or is forced out after T days. Returns P(return within T), gross / net mean P&L (log units ~ dollar bp / 1e4),
    the adverse excursion distribution; with the reflection-principle value P = 2 (1 - Phi(k / (sigma sqrt T)))."""
    rng = np.random.default_rng(seed)
    steps = rng.normal(0, sigma, (n_sim, T))
    path = -k + np.cumsum(steps, axis=1)
    hit = path >= 0
    first = np.where(hit.any(1), hit.argmax(1), T - 1)
    # exit at the first daily close at or beyond the anchor (the overshoot is kept), else at T: by optional stopping the
    # expected gross of ANY exit rule on a driftless walk is 0; the rule only reshapes it into many small wins / few big losses
    exit_v = np.where(hit.any(1), path[np.arange(n_sim), first], path[:, -1])
    gross = exit_v + k
    mae = np.array([path[i, : first[i] + 1].min() for i in range(n_sim)]) + k
    return {"k": k, "sigma_daily": sigma, "T_days": T, "p_return_sim": float(hit.any(1).mean()),
            "p_return_reflection": float(2 * (1 - stats.norm.cdf(k / (sigma * math.sqrt(T))))),
            "gross_mean_bp": float(gross.mean() * 1e4), "net_mean_bp": float(gross.mean() * 1e4 - cost_bp),
            "median_days_when_returned": float(np.median(first[hit.any(1)] + 1)) if hit.any() else None,
            "loss_when_not_returned_bp": float(gross[~hit.any(1)].mean() * 1e4) if (~hit.any(1)).any() else None,
            "mae_p50_bp": float(np.quantile(mae, 0.5) * 1e4), "mae_p05_bp": float(np.quantile(mae, 0.05) * 1e4),
            "mae_p01_bp": float(np.quantile(mae, 0.01) * 1e4)}


def grid_bootstrap_phi(y: np.ndarray, const: bool = True, n_sim: int = 999, seed: int = 20261208) -> dict:
    """Hansen (1999) grid-bootstrap 95 % interval for the AR(1) coefficient, valid near a unit root (the normal interval is
    not): for each phi0 on a grid, simulate the AR(1) with resampled residuals and keep phi0 if the observed t(phi0) lies
    inside the simulated 2.5 / 97.5 % quantiles of t. Half-life interval from the phi interval (phi >= 1 -> infinite)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    n = len(y) - 1

    def fit(Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:   # Y: (S, n + 1) -> phi, se (OLS) per row
        a, b = Y[:, :-1], Y[:, 1:]
        if const:
            a = a - a.mean(1, keepdims=True)
            b = b - b.mean(1, keepdims=True)
        phi = (a * b).sum(1) / (a * a).sum(1)
        e = b - phi[:, None] * a
        se = np.sqrt((e * e).sum(1) / (n - 1 - const) / (a * a).sum(1))
        return phi, se

    phi_o, se_o = fit(y[None])
    a = y[:-1] - (y[:-1].mean() if const else 0)
    b = y[1:] - (y[1:].mean() if const else 0)
    res = b - phi_o[0] * a
    res = res - res.mean()
    keep = []
    for phi0 in np.round(np.arange(0.60, 1.0201, 0.005), 3):
        E = rng.choice(res, (n_sim, n))
        Y = np.zeros((n_sim, n + 1))
        Y[:, 0] = y[0] - (y.mean() if const else 0)
        for t in range(n):
            Y[:, t + 1] = phi0 * Y[:, t] + E[:, t]
        ph, se = fit(Y)
        tt = (ph - phi0) / se
        t_obs = (phi_o[0] - phi0) / se_o[0]
        if np.quantile(tt, 0.025) <= t_obs <= np.quantile(tt, 0.975):
            keep.append(float(phi0))

    def hl(f: float) -> float:
        return float("inf") if f >= 1 else (math.log(2) / -math.log(f) if f > 0 else 0.0)

    if not keep:
        return {"phi": float(phi_o[0]), "phi_ci95": None}
    return {"phi": float(phi_o[0]), "phi_ci95": [min(keep), max(keep)], "half_life_ci95": [hl(min(keep)), hl(max(keep))],
            "contains_unit_root": bool(max(keep) >= 1.0), "grid": "0.600 .. 1.020 step 0.005", "n_sim": n_sim}


def rw_null_slope(dc: np.ndarray, h: int, A: float | None, slope_obs: float, n_sim: int = 4000, seed: int = 20261208) -> dict:
    """Monte Carlo null for the predictive regression s_{t+h} - s_t = a + b (s_t - A) (A None: with a constant, which is
    the same slope for every fixed anchor) or = b (s_t - A) (no constant: reversion to A itself): driftless Gaussian random
    walks with the sample's daily sd and the sample's start, same length. p = P(b_sim <= b_obs) (one-sided, reversion)."""
    rng = np.random.default_rng(seed)
    dc = np.asarray(dc, float)
    n = len(dc)
    sig = float(np.std(np.diff(dc), ddof=1))
    Y = dc[0] + np.concatenate([np.zeros((n_sim, 1)), np.cumsum(rng.normal(0, sig, (n_sim, n - 1)), 1)], 1)
    x = Y[:, :-h] - (A if A is not None else 0.0)
    yv = Y[:, h:] - Y[:, :-h]
    if A is None:
        xc = x - x.mean(1, keepdims=True)
        b = (xc * (yv - yv.mean(1, keepdims=True))).sum(1) / (xc * xc).sum(1)
    else:
        b = (x * yv).sum(1) / (x * x).sum(1)
    return {"h": h, "anchor": A, "slope_obs": slope_obs, "p_rw_null": float((1 + (b <= slope_obs).sum()) / (1 + n_sim)),
            "slope_null_p05": float(np.quantile(b, 0.05)), "slope_null_median": float(np.median(b)), "sigma_daily": sig, "n": n}


# ================================================================================================== angle 4
def float_series(idx: pd.DatetimeIndex) -> np.ndarray:
    """Cumulative SPCX free float known at each time (a dated release counts from that day's 09:30 New York open; a
    release with a clock time is in UTC)."""
    when = [pd.Timestamp(d, tz="UTC") if " " in d else (pd.Timestamp(d).tz_localize(S.NY) + pd.Timedelta("9h30min")).tz_convert("UTC")
            for d, _ in SPCX_FLOAT_STEPS]
    ts = pd.Series([v for _, v in SPCX_FLOAT_STEPS], index=pd.DatetimeIndex(when))
    cum = ts.cumsum()
    return cum.reindex(idx.union(cum.index)).ffill().reindex(idx).to_numpy()


# ================================================================================================== cards
def strat_card(name: str, hid: str, stream: pd.Series, variants: pd.DataFrame, mechanism: str, n_trials: int) -> dict:
    spec = G.GateSpec(name=name, hypothesis=hid, family="TSX2_exploratory", mechanism=mechanism, expected_sign=1,
                      n_trials=n_trials, notes={"label": "EXPLORATORY: 2026-06-19 .. 2026-12-07 was seen in TSX / TSX2 exploration"})
    return G.strategy_gate(stream.to_numpy(), spec, dates=list(stream.index), variants=variants.to_numpy(), periods=365)


def pred_card(name: str, y: np.ndarray, x: np.ndarray, dates: list, horizon: int, mechanism: str, fname: str) -> dict:
    spec = G.GateSpec(name=name, hypothesis="TSX2-explore", family="TSX2_exploratory", horizon=horizon, step=1, expected_sign=-1,
                      mechanism=mechanism, n_boot=999, n_placebo=499,
                      notes={"label": "EXPLORATORY: 2026-06-19 .. 2026-12-07 was seen in TSX / TSX2 exploration"})
    return G.predictive_gate(y, x[:, None], spec, [fname], dates=dates)


# ================================================================================================== run
def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cards").mkdir(exist_ok=True)
    p = S.panel("1h", WARM, EXPL_END, with_index=False)
    idx = p.index
    sp = p.spread.to_numpy()
    out: dict = {"label": "EXPLORATORY (2026-06-15 .. 2026-12-07, seen in TSX / TSX2 exploration; design data, not evidence)",
                 "trade_window": [TRADE_FROM, EXPL_END], "costs_bp_per_leg": COST}
    A = anchors(p)
    out["anchors"] = A
    out["spread_last_expl"] = {"ts": str(idx[-1]), "spread": float(sp[-1]), "ratio_spcx_per_tsla": float(math.exp(-sp[-1]))}
    dc = daily_close(p)
    dc = dc[dc.index < pd.Timestamp(EXPL_END, tz="UTC")]
    sig_d = float(dc.diff().std())
    out["daily_close_sd"] = sig_d

    # ------------------------------------------------------------------------------------------ angle 1
    a1, V1, trades1 = {}, {}, {}
    for an in ANCHORS:
        for k in K_GRID:
            for ex in EXITS:
                tr, pnl, dev = anchor_book(p, A[an]["value"], A[an]["known"], k, ex)
                held = _pos_from_trades(tr, idx) if len(tr) else np.zeros(len(idx))
                key = f"{an}|k{k}|{ex}"
                a1[key] = book_report(p, tr, pnl, held, dev=dev)
                V1[key] = daily_stream(pnl, idx)
                trades1[key] = tr
    V1 = pd.DataFrame(V1).fillna(0.0)
    k1 = "{}|k{}|{}".format(*PRIMARY_1)
    # the "never came back" description per anchor: crossings, last crossing, deviation path, share of hours within bands
    nb = {}
    m_tr = np.asarray(idx >= pd.Timestamp(TRADE_FROM, tz="UTC"))
    for an in ANCHORS:
        d = sp - A[an]["value"]
        sg = np.sign(d)
        cross = np.where((sg[1:] != sg[:-1]) & (sg[1:] != 0))[0] + 1
        dm = pd.Series(d, index=idx).resample("MS").mean()
        nb[an] = {"anchor": A[an]["value"], "crossings_all": int(len(cross)),
                  "crossings_after_trade_from": int((idx[cross] >= pd.Timestamp(TRADE_FROM, tz="UTC")).sum()),
                  "last_crossing": str(idx[cross[-1]]) if len(cross) else None,
                  "share_hours_below": float((d[m_tr] < 0).mean()),
                  "within_5pct": float((np.abs(d[m_tr]) <= 0.05).mean()), "within_10pct": float((np.abs(d[m_tr]) <= 0.10).mean()),
                  "within_20pct": float((np.abs(d[m_tr]) <= 0.20).mean()), "dev_last": float(d[-1]),
                  "dev_min": float(d[m_tr].min()), "dev_max": float(d[m_tr].max()),
                  "monthly_mean_dev": {str(k.date())[:7]: float(v) for k, v in dm.items()}}
    out["angle1"] = {"grid": a1, "primary": k1, "never_came_back": nb,
                     "primary_trades": trades1[k1].astype({"entry_ts": str, "exit_ts": str}).to_dict("records")}
    cum = V1[k1].cumsum()
    out["angle1"]["primary_path_weekly_bp"] = {str(k.date()): float(v) for k, v in cum.resample("W-FRI").last().items()}
    # random-walk benchmark for the anchor rule (angle 1 / 5)
    T = int(len(dc))
    out["rw_benchmark"] = {f"k{k}": rw_first_passage(k, sig_d, T, 21.6) for k in K_GRID}
    mech1 = ("User's idea: the IPO-day relative price is a fair value both legs return to. No identified arbitrage forces it "
             "(no exchange ratio, no dual listing, no creation / redemption); the only candidate force, the merger, ended 12-07.")
    c1 = strat_card("TSX2_A1_ipo_anchor_primary", "TSX2-A1", V1[k1], V1, mech1, V1.shape[1])

    # ------------------------------------------------------------------------------------------ angle 2
    a2, V2 = {}, {}
    s_ser = p.spread
    for hl in EWMA_HL_D:
        z, _ = ewma_z(s_ser, hl * 24)
        for zi in EWMA_Z:
            spec = B.BookSpec(z_in=zi, z_out=0.0, z_stop=zi + 2.5, max_hold=2 * hl * 24, **COST)
            tr, pnl = B.run(p, z, spec, gate=np.asarray(idx >= pd.Timestamp(TRADE_FROM, tz="UTC")))
            key = f"ewma|hl{hl}d|z{zi}"
            a2[key] = book_report(p, tr, pnl, _pos_from_trades(tr, idx) if len(tr) else np.zeros(len(idx)))
            V2[key] = daily_stream(pnl, idx)
    bpd = bp_anchor_daily(dc)
    bp_h = to_hourly(bpd.anchor, idx)
    lb = bpd.last_break.where(bpd.last_break.notna(), "none")
    changed = pd.Series((lb != lb.shift(1)).astype(float).to_numpy(), index=bpd.index)
    ch_h = changed.reindex(idx.union(changed.index)).reindex(idx)   # 1 at the first bar opening at the change close
    block = np.zeros(len(idx), bool)
    for i in np.where(ch_h.fillna(0).to_numpy() > 0)[0]:
        block[i: i + 24] = True
    gate_bp = np.isfinite(bp_h) & ~block & np.asarray(idx >= pd.Timestamp(TRADE_FROM, tz="UTC"))
    for k in BP_K:
        dev = sp - bp_h
        spec = B.BookSpec(z_in=k, z_out=0.0, z_stop=BIG, max_hold=10**9, **COST)
        tr, pnl = B.run(p, dev, spec, gate=gate_bp)
        key = f"bai_perron|k{k}"
        a2[key] = book_report(p, tr, pnl, _pos_from_trades(tr, idx) if len(tr) else np.zeros(len(idx)), dev=dev)
        V2[key] = daily_stream(pnl, idx)
    cus = {}
    for h in CUSUM_H:
        cd = cusum_anchor_daily(dc, h)
        cus[h] = cd
        ah = to_hourly(cd.anchor, idx)
        g = np.isfinite(ah) & np.asarray(idx >= pd.Timestamp(TRADE_FROM, tz="UTC"))
        for k in CUSUM_K:
            dev = sp - ah
            spec = B.BookSpec(z_in=k, z_out=0.0, z_stop=BIG, max_hold=10**9, **COST)
            tr, pnl = B.run(p, dev, spec, gate=g)
            key = f"cusum|h{h}|k{k}"
            a2[key] = book_report(p, tr, pnl, _pos_from_trades(tr, idx) if len(tr) else np.zeros(len(idx)), dev=dev)
            V2[key] = daily_stream(pnl, idx)
    for L in ROLL_L:
        z = B.zscore(sp, L)
        spec = B.BookSpec(z_in=2.0, z_out=0.0, z_stop=4.5, max_hold=L, **COST)
        tr, pnl = B.run(p, z, spec, gate=np.asarray(idx >= pd.Timestamp(TRADE_FROM, tz="UTC")))
        key = f"rolling_z|L{L}h|z2.0"
        a2[key] = book_report(p, tr, pnl, _pos_from_trades(tr, idx) if len(tr) else np.zeros(len(idx)))
        V2[key] = daily_stream(pnl, idx)
    V2 = pd.DataFrame(V2).fillna(0.0)
    k2 = "ewma|hl{}d|z{}".format(PRIMARY_2[1], PRIMARY_2[2])
    out["angle2"] = {"grid": a2, "primary": k2,
                     "bai_perron_online": {"anchor_changes": int(changed.sum()), "last": bpd.iloc[-1].to_dict(),
                                           "breaks_seen": sorted(set(bpd.last_break.dropna()))},
                     "cusum_alarms": {str(h): [str(t) for t in cus[h].index[cus[h].alarm]] for h in CUSUM_H}}
    mech2 = ("A slow-moving anchor absorbs permanent shifts in relative valuation (index entry, lockups, deal regime) and fades "
             "only transient flow around it; pairs traders supply that liquidity.")
    c2 = strat_card("TSX2_A2_ewma_anchor_primary", "TSX2-A2", V2[k2], V2, mech2, V2.shape[1])

    # ------------------------------------------------------------------------------------------ angle 3
    a3, V3 = {}, {}
    for L in TSMOM_L:
        pnl, held = position_book(p, tsmom_target(p, L), **COST)
        key = f"tsmom|L{L}"
        a3[key] = book_report(p, None, pnl, held)
        a3[key]["flips"] = int((np.diff(held[m_tr]) != 0).sum())
        V3[key] = daily_stream(pnl, idx)
    # away from the cash anchor: long the spread when it is above the anchor, short when below (the mirror of angle 1)
    tg = np.sign(sp - A["cash_close"]["value"])
    tg[~m_tr] = 0.0
    pnl, held = position_book(p, tg, **COST)
    a3["away_from_cash_anchor"] = {**book_report(p, None, pnl, held), "flips": int((np.diff(held[m_tr]) != 0).sum())}
    V3["away_from_cash_anchor"] = daily_stream(pnl, idx)
    V3 = pd.DataFrame(V3).fillna(0.0)
    k3 = f"tsmom|L{PRIMARY_3}"
    out["angle3"] = {"grid": a3, "primary": k3}
    mech3 = ("Relative-value news (lockup supply, deal odds, fundamentals) diffuses slowly into the ratio of two retail-heavy "
             "Musk names; trend followers earn the drift while it lasts.")
    c3 = strat_card("TSX2_A3_spread_tsmom_primary", "TSX2-A3", V3[k3], V3, mech3, V3.shape[1])

    # ------------------------------------------------------------------------------------------ angle 4
    fl = float_series(idx)
    lmc = sp + math.log(SPCX_SHARES / TSLA_SHARES)
    lfl = sp + np.log(fl / (0.85 * TSLA_SHARES))        # TSLA free float ~85 % of shares (insiders ~15 %), constant
    fl_d = float_series(dc.index)
    lfl_d = dc.to_numpy() + np.log(fl_d / (0.85 * TSLA_SHARES))
    a0_fl = A["cash_close"]["value"] + math.log(SPCX_FLOAT_STEPS[0][1] / (0.85 * TSLA_SHARES))
    out["angle4"] = {
        "shares": {"SPCX_total": SPCX_SHARES, "TSLA_total": TSLA_SHARES, "SPCX_float_now": float(fl[-1]),
                   "SPCX_float_after_12_08": float(sum(v for _, v in SPCX_FLOAT_STEPS)), "SPCX_float_ipo": SPCX_FLOAT_STEPS[0][1]},
        "mc_ratio_ipo_close": float(math.exp(A["cash_close"]["value"] + math.log(SPCX_SHARES / TSLA_SHARES))),
        "mc_ratio_now": float(math.exp(lmc[-1])),
        "float_mc_ratio_ipo": float(math.exp(a0_fl)), "float_mc_ratio_now": float(math.exp(lfl[-1])),
        "float_mc_ratio_after_12_08_at_today_prices": float(math.exp(sp[-1] + math.log(sum(v for _, v in SPCX_FLOAT_STEPS) / (0.85 * TSLA_SHARES)))),
        "merger_expected_shift_by_revival_q": {f"q{q}": {str(pi): -q * math.log(1 + pi) for pi in PREMIUMS} for q in (0.05, 0.10, 0.20)},
        "float_adjusted_dev_stationarity": G.adf_kpss(lfl_d - a0_fl),
    }
    # predictive cards on the US-close series: next-5-close change of s on the deviation (expected sign -1)
    H = 5
    y5 = np.full(len(dc), np.nan)
    y5[:-H] = dc.to_numpy()[H:] - dc.to_numpy()[:-H]
    dates = [str(d) for d in dc.index]
    keep = np.asarray(dc.index >= pd.Timestamp(TRADE_FROM, tz="UTC"))
    mech4 = ("Float supply: as lockups release SPCX shares, the investable (float) market cap ratio rises; if index and active "
             "holders target float-cap weights, a float-cap ratio above its IPO level should be sold back down.")
    c4 = pred_card("TSX2_A4_float_cap_dev_predicts", y5[keep], (lfl_d - a0_fl)[keep], [d for d, k_ in zip(dates, keep, strict=True) if k_],
                   H, mech4, "float_cap_dev")

    # ------------------------------------------------------------------------------------------ angle 5
    a5: dict = {"level_tests_spread_daily": G.adf_kpss(dc.to_numpy()),
                "level_tests_spread_hourly": G.adf_kpss(sp[m_tr]),
                "note": "ADF / KPSS with a constant are invariant to a fixed anchor: s - A has the same tests as s for every fixed A.",
                "variance_ratio_daily": [variance_ratio(np.diff(dc.to_numpy()), q) for q in (2, 5, 10, 20)],
                "variance_ratio_hourly": [variance_ratio(np.diff(sp[m_tr]), q) for q in (6, 24, 120, 480)],
                "ar1_estimated_mean_daily": ar1_half_life(dc.to_numpy(), const=True),
                "per_anchor": {}}
    for an in ANCHORS:
        d = dc.to_numpy() - A[an]["value"]
        a5["per_anchor"][an] = {"adf_no_constant_daily": adf_level(d, "n"), "adf_no_constant_hourly": adf_level(sp[m_tr] - A[an]["value"], "n"),
                                "ar1_toward_anchor_daily": ar1_half_life(d, const=False)}
    for hl in EWMA_HL_D:
        _, m_ = ewma_z(s_ser, hl * 24)
        dd = pd.Series(sp - m_, index=idx)
        de = dd.reindex(dc.index - pd.Timedelta("1h")).to_numpy()
        a5[f"ewma_dev_hl{hl}d"] = {"adf_kpss_daily": G.adf_kpss(de), "ar1_daily": ar1_half_life(de, const=True),
                                   "note": "stationary by construction (a high-pass filter of a random walk); says nothing about profit"}
    mech5 = "The IPO-day relative price is an equilibrium the ratio is pulled back to (the user's claim)."
    x5 = (dc.to_numpy() - A["cash_close"]["value"])
    c5 = pred_card("TSX2_A5_ipo_dev_predicts_5d", y5[keep], x5[keep], [d for d, k_ in zip(dates, keep, strict=True) if k_], H, mech5,
                   "dev_cash_ipo")
    y20 = np.full(len(dc), np.nan)
    y20[:-20] = dc.to_numpy()[20:] - dc.to_numpy()[:-20]
    c5b = pred_card("TSX2_A5_ipo_dev_predicts_20d", y20[keep], x5[keep], [d for d, k_ in zip(dates, keep, strict=True) if k_], 20, mech5,
                    "dev_cash_ipo")
    # unit-root-robust half-life intervals and random-walk nulls for the predictive slopes
    a5["ar1_estimated_mean_daily"]["grid_bootstrap"] = grid_bootstrap_phi(dc.to_numpy()[keep], const=True)
    dk = dc.to_numpy()[keep]
    for an in ANCHORS:
        a5["per_anchor"][an]["ar1_toward_anchor_daily"]["grid_bootstrap"] = grid_bootstrap_phi(dk - A[an]["value"], const=False)
    rw = {}
    for h_ in (5, 20):
        x_ = dk[:-h_]
        y_ = dk[h_:] - dk[:-h_]
        xc = x_ - x_.mean()
        b_c = float((xc * (y_ - y_.mean())).sum() / (xc * xc).sum())
        rw[f"h{h_}_with_constant_any_fixed_anchor"] = rw_null_slope(dk, h_, None, b_c)
        for an in ANCHORS:
            xa = x_ - A[an]["value"]
            rw[f"h{h_}_no_constant_{an}"] = rw_null_slope(dk, h_, A[an]["value"], float((xa * y_).sum() / (xa * xa).sum()))
    a5["predictive_slope_rw_null"] = rw
    out["angle5"] = a5

    # ------------------------------------------------------------------------------------------ angle 6
    p1 = {k: D.perp(k, "1m") for k in ("SPCX", "TSLA")}
    gaps = {}
    for k, f in p1.items():
        f = f[f.index < pd.Timestamp(EXPL_END, tz="UTC")]
        r = np.log(f.close).diff()
        gaps[k] = {"worst_1m_down": float(r.min()), "worst_1m_up": float(r.max()), "at_down": str(r.idxmin()), "at_up": str(r.idxmax())}
    # leg adverse moves during the primary anchor trades (long the spread = long SPCX, short TSLA)
    leg_adv = []
    for _, r in trades1[k1].iterrows():
        seg = p.loc[r.entry_ts: r.exit_ts]
        s0, t0 = float(seg.s_o.iloc[0]), float(seg.t_o.iloc[0])
        if r.side > 0:
            leg_adv.append({"spcx_long_worst": float(seg.s_c.min() / s0 - 1), "tsla_short_worst": float(-(seg.t_c.max() / t0 - 1))})
        else:
            leg_adv.append({"spcx_short_worst": float(-(seg.s_c.max() / s0 - 1)), "tsla_long_worst": float(seg.t_c.min() / t0 - 1)})
    gap = 0.12
    pr = a1[k1]
    worst_pair = abs(pr.get("worst_mae_bp", 0.0)) / 1e4
    st = a1["cash_close|k0.1|stop15"]
    sizing = {"gap_assumed": gap, "bybit_min_leg_usd": 5.0,
              "no_stop": {"worst_pair_mae_frac": worst_pair, "leg_usd_for_2usd_pair_worst": 2 / (worst_pair + gap) if worst_pair else None,
                          "note": "no stop means no defined worst case: the exploratory MAE is a lower bound on the true tail"},
              "stop15": {"stop_log": 0.15, "worst_pair_frac": math.exp(0.15) - 1 + gap, "leg_usd_for_2usd_pair_worst": 2 / (math.exp(0.15) - 1 + gap),
                         "stop_trade_stats": {k: st.get(k) for k in ("trades", "net_bp", "hit", "worst_trade_bp", "time_in_trade")}},
              "per_leg_2usd_at_12pct_gap_plus_15pct_leg_stop": 2 / (0.12 + 0.15)}
    fs_, ft_ = p.fund_s.to_numpy()[m_tr], p.fund_t.to_numpy()[m_tr]
    days = m_tr.sum() / 24
    out["angle6"] = {"gaps_1m": gaps, "primary_leg_adverse": leg_adv, "sizing": sizing,
                     "funding": {"spcx_mean_bp_per_settlement": float(fs_[fs_ != 0].mean() * 1e4),
                                 "tsla_mean_bp_per_settlement": float(ft_[ft_ != 0].mean() * 1e4),
                                 "spcx_settlements": int((fs_ != 0).sum()), "tsla_settlements": int((ft_ != 0).sum()),
                                 "long_spread_net_bp_per_day": float(-(fs_.sum() - ft_.sum()) * 1e4 / days),
                                 "primary_funding_bp_total": pr.get("funding_bp")},
                     "slots": {"pair_uses": 2, "of": 3, "primary_time_in_trade": pr.get("time_in_trade"),
                               "primary_slot_days": pr.get("time_in_trade", 0) * days * 2}}

    # ------------------------------------------------------------------------------------------ cards
    cards = {"A1": c1, "A2": c2, "A3": c3, "A4": c4, "A5_5d": c5, "A5_20d": c5b}
    own = {k: dict(c.get("multiple_testing", {})) for k, c in cards.items()}
    G.finalize_family(cards)
    for k, c in cards.items():
        for kk in ("dsr", "pbo"):
            if kk in own[k]:
                c["multiple_testing"][kk] = own[k][kk]
        c["label"] = "EXPLORATORY"
        G.write_card(c, OUT / "cards" / f"{k}_exploratory.json")
    out["cards"] = {k: {"verdict": c.get("verdict"), "checks": c.get("checks"), "summary": G.summary_line(c),
                        "estimate": c.get("inference", {}).get("beta"), "p": c.get("inference", {}).get("p_inference"),
                        "sharpe_ann": c.get("inference", {}).get("sharpe_ann"),
                        "dsr": (c.get("multiple_testing", {}).get("dsr") or {}).get("dsr"),
                        "pbo": (c.get("multiple_testing", {}).get("pbo") or {}).get("pbo"),
                        "p_holm": c.get("multiple_testing", {}).get("p_holm")} for k, c in cards.items()}

    # ------------------------------------------------------------------------------------------ chart-ready table
    dcn = pd.Series(dc.to_numpy(), index=dc.index.normalize())
    wk = pd.DataFrame({"spread": dcn}).resample("W-FRI").last()
    for an in ANCHORS:
        wk[f"dev_{an}"] = wk.spread - A[an]["value"]
    _, m20 = ewma_z(s_ser, 20 * 24)
    wk["ewma20d"] = pd.Series(m20, index=idx + pd.Timedelta("1h")).reindex(wk.index, method="ffill")
    wk["float_cap_ratio"] = np.exp(wk.spread + np.log(float_series(wk.index + pd.Timedelta("21h")) / (0.85 * TSLA_SHARES)))
    wk["primary_cum_bp"] = cum.resample("W-FRI").last().reindex(wk.index, method="ffill").to_numpy() if len(cum) else np.nan
    wk.to_csv(OUT / "weekly_spread_vs_anchors.csv")
    out["weekly_table"] = {str(k.date()): {c: float(v) for c, v in r.items()} for k, r in wk.iterrows()}
    pd.DataFrame({"spread": sp, **{f"dev_{an}": sp - A[an]["value"] for an in ANCHORS}}, index=idx).to_parquet(OUT / "hourly_spread_vs_anchors.parquet")
    res = _c(out)
    (OUT / "anchor.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        r = run()
        for k, v in r["cards"].items():
            print(k, v["summary"])
        print(json.dumps({k: r[k] for k in ("anchors", "spread_last_expl")}, indent=1))
