"""OPTX core: Deribit contract rules (minimum sizes, strike grid, ticks), standard margin, the SVI smile, multi-leg hedge,
book statistics. Registered definitions: research/hypotheses.yaml block OPTX + its 2026-12-21 operational clarifications
(commit 3c12936). Research / paper only: options are not authorised live.

Fees are VOLX's (volx_core.option_fee / delivery_fee): min(0.03 % x S, 12.5 % x price) per leg per side; delivery
min(0.015 % x S_T, 12.5 % x value) for ITM legs at expiry.

Deribit standard (non-portfolio) margin, per SHORT leg, in USD (linear USDC copy of the Deribit rules, read 2026-12-21):
  call  IM = max(0.15 - OTM / S, 0.10) x S + mark,       OTM = max(K - S, 0);    MM = 0.075 x S + mark
  put   IM = max((0.15 - OTM / S) x S, 0.10 x K) + mark, OTM = max(S - K, 0);    MM = 0.075 x min(S, K) + mark
  long options: premium only. No straddle offset (sum of legs). Bybit perp hedge: IM 10 % (10x), MM 0.5 % of notional.
"""

from __future__ import annotations

import math

import numpy as np

from ai_trader.research.volx_core import delivery_fee, option_fee  # noqa: F401  (re-exported: the registered fees)

MIN_SIZE = {"BTC": 0.1, "ETH": 1.0}
HEDGE_STEP = {"BTC": 0.001, "ETH": 0.01}
TAKER_HEDGE = (5.5 + 2.0) / 1e4
MAKER_HEDGE = 2.0 / 1e4
PERP_IM, PERP_MM = 0.10, 0.005
H_MS, DAY_MS = 3_600_000, 86_400_000
YEAR = 365.0
HALF_MNY_MAX, HALF_DTE_MAX = 0.10, 30.0


# ====================================================================== Black-76 (r = 0)
def ncdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def npdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


def b76(F: float, K: float, s: float, T: float, cp: str) -> float:
    """Black-76 price of a call ('C') or put ('P'); intrinsic at T <= 0."""
    if T <= 0 or s <= 0:
        return max(F - K, 0.0) if cp == "C" else max(K - F, 0.0)
    v = s * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * v * v) / v
    c = F * ncdf(d1) - K * ncdf(d1 - v)
    return c if cp == "C" else c - (F - K)


def b76_delta(F: float, K: float, s: float, T: float, cp: str) -> float:
    if T <= 0 or s <= 0:
        return (1.0 if F > K else 0.0) if cp == "C" else (-1.0 if F < K else 0.0)
    v = s * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * v * v) / v
    return ncdf(d1) if cp == "C" else ncdf(d1) - 1.0


def b76_vega(F: float, K: float, s: float, T: float) -> float:
    if T <= 0 or s <= 0:
        return 0.0
    v = s * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * v * v) / v
    return F * npdf(d1) * math.sqrt(T)


def strike_from_delta(F: float, s: float, T: float, delta: float, cp: str) -> float:
    """Strike with Black-76 forward delta `delta` (call > 0, put < 0) at vol s."""
    d1 = _ninv(delta if cp == "C" else delta + 1.0)
    return F * math.exp(-d1 * s * math.sqrt(T) + 0.5 * s * s * T)


def _ninv(p: float) -> float:
    from statistics import NormalDist

    return NormalDist().inv_cdf(min(max(p, 1e-12), 1 - 1e-12))


# ====================================================================== contract rules
def strike_step(coin: str, S: float) -> float:
    if coin == "BTC":
        return 1000.0 if S >= 40_000 else (500.0 if S >= 10_000 else 250.0)
    return 50.0 if S >= 2000 else (25.0 if S >= 1000 else 10.0)


def listed_strike(coin: str, S: float, target: float) -> float:
    st = strike_step(coin, S)
    return max(st, round(target / st) * st)


def tick_coin(price_coin: float) -> float:
    return 0.0005 if price_coin >= 0.005 else 0.0001


def round_px(usd: float, S: float, side: str) -> float:
    """Execution price in USD rounded to the coin tick: sells ('sell') down, buys ('buy') up; floor at one tick for buys."""
    pc = max(usd, 0.0) / S
    t = tick_coin(pc)
    q = math.floor(pc / t + 1e-9) * t if side == "sell" else math.ceil(pc / t - 1e-9) * t
    if side == "buy":
        q = max(q, t)
    return q * S


def contracts(budget_units: float, coin: str) -> float:
    """Floor a quantity (in coin units of underlying) to the Deribit minimum size."""
    m = MIN_SIZE[coin]
    return math.floor(budget_units / m + 1e-9) * m


def hedge_round(x: float, coin: str) -> float:
    st = HEDGE_STEP[coin]
    return round(x / st) * st


# ====================================================================== margin
def im_short(cp: str, S: float, K: float, mark: float) -> float:
    """Deribit standard initial margin of ONE short option (1 coin of underlying), USD."""
    if cp == "C":
        otm = max(K - S, 0.0)
        return max(0.15 - otm / S, 0.10) * S + mark
    otm = max(S - K, 0.0)
    return max((0.15 - otm / S) * S, 0.10 * K) + mark


def mm_short(cp: str, S: float, K: float, mark: float) -> float:
    if cp == "C":
        return 0.075 * S + mark
    return 0.075 * min(S, K) + mark


def perp_im(notional: float) -> float:
    return PERP_IM * abs(notional)


# ====================================================================== smile
TENORS = (7.0, 30.0, 90.0)


def smile_points(fit: dict, t_days: float) -> tuple[float, float, float]:
    """(p25, atm, c25) vols at tenor t_days: each point interpolated linearly in total variance between 7 / 30 / 90 d,
    flat vol outside. fit keys atm_7, rr25_7, bf25_7, ... (decimals)."""
    pts = []
    for T in TENORS:
        a, rr, bf = fit[f"atm_{int(T)}"], fit[f"rr25_{int(T)}"], fit[f"bf25_{int(T)}"]
        pts.append((a + bf - rr / 2, a, a + bf + rr / 2))
    pts = np.asarray(pts)
    t = min(max(t_days, TENORS[0]), TENORS[-1])
    j = 0 if t <= TENORS[1] else 1
    t0, t1 = TENORS[j], TENORS[j + 1]
    w = (t - t0) / (t1 - t0)
    tv = (1 - w) * pts[j] ** 2 * t0 + w * pts[j + 1] ** 2 * t1
    v = np.sqrt(np.maximum(tv / t, 1e-8))
    return float(v[0]), float(v[1]), float(v[2])


def smile_iv(fit: dict, F: float, K: float, t_days: float) -> float:
    """IV at strike K: quadratic in x = ln(K/F)/sqrt(tau) through (x_p25, p25), (0, atm), (x_c25, c25); flat beyond."""
    p25, atm, c25 = smile_points(fit, t_days)
    T = max(t_days, 1.0 / 24) / YEAR
    Ta = max(t_days, TENORS[0]) / YEAR          # wing anchors at the interpolation tenor (7d shape below 7 d, in x-space)
    xp = math.log(strike_from_delta(1.0, p25, Ta, -0.25, "P")) / math.sqrt(Ta)
    xc = math.log(strike_from_delta(1.0, c25, Ta, 0.25, "C")) / math.sqrt(Ta)
    x = min(max(math.log(K / F) / math.sqrt(T), xp), xc)
    # Lagrange through the three points
    L0 = (x - 0) * (x - xc) / ((xp - 0) * (xp - xc))
    L1 = (x - xp) * (x - xc) / ((0 - xp) * (0 - xc))
    L2 = (x - xp) * (x - 0) / ((xc - xp) * (xc - 0))
    return max(float(p25 * L0 + atm * L1 + c25 * L2), 0.05)


def half_from_model(beta: list[float], mid_usd: float, S: float, K: float, dte: float, iv: float) -> float:
    """VOLX half-spread model: share of mid = exp(b0 + b1 |ln K/S| + b2 ln dte + b3 ln iv), floored at half a tick.
    Inputs are clamped to the model's fit domain (|ln K/S| <= 0.10, 1 <= dte <= 30; volx_data.fit_half_model): outside it
    the exponential extrapolates to half-spreads above the mid (diary mistake 2026-12-21)."""
    mny = min(abs(math.log(K / S)), HALF_MNY_MAX)
    dte = min(max(dte, 1.0), HALF_DTE_MAX)
    share = math.exp(beta[0] + beta[1] * mny + beta[2] * math.log(dte) + beta[3] * math.log(max(iv, 0.05)))
    return max(share * mid_usd, 0.5 * tick_coin(mid_usd / S) * S)


# ====================================================================== multi-leg hedge
def hedge_legs(S: np.ndarray, legs: list[dict], t_days: float, every_h: int, coin: str, cost: float = TAKER_HEDGE) -> dict:
    """Delta hedge of a set of option legs held from S[0] to S[-1] (hourly). legs: {K, iv, cp, q} with q signed (short < 0,
    coin units). Perp position = -portfolio delta (Black-76 at each leg's entry IV), reset every `every_h` hours, unwound at
    the end. Returns pos[k] (held over hour k), cum_pnl[k], cum_cost[k] (k = 0..nh)."""
    nh = len(S) - 1
    pos = np.zeros(nh)
    cum_pnl = np.zeros(nh + 1)
    cum_cost = np.zeros(nh + 1)
    h, pnl, c = 0.0, 0.0, 0.0
    for k in range(nh):
        if k % every_h == 0:
            tau = (t_days * 24 - k) / 24 / YEAR
            dlt = sum(lg["q"] * b76_delta(S[k], lg["K"], lg["iv"], tau, lg["cp"]) for lg in legs)
            target = hedge_round(-dlt, coin)
            c += cost * S[k] * abs(target - h)
            h = target
        cum_cost[k] = c
        pos[k] = h
        pnl += h * (S[k + 1] - S[k])
        cum_pnl[k + 1] = pnl
    c += cost * S[-1] * abs(h)
    cum_cost[nh] = c
    return {"pos": pos, "cum_pnl": cum_pnl, "cum_cost": cum_cost}


def funding_cum(pos: np.ndarray, S: np.ndarray, t0: int, f_ms: np.ndarray, f_rate: np.ndarray) -> np.ndarray:
    """Cumulative funding PAID by the hedge (long pays a positive rate) up to each hour k (settlements in (t0, t0 + k h])."""
    nh = len(pos)
    pay = np.zeros(nh + 1)
    lo, hi = np.searchsorted(f_ms, [t0 + 1, t0 + nh * H_MS + 1])
    for tm, rt in zip(f_ms[lo:hi], f_rate[lo:hi], strict=True):
        j = int((tm - t0) // H_MS)
        k = max(min(j - (1 if (tm - t0) % H_MS == 0 else 0), nh - 1), 0)
        pay[min(j, nh)] += pos[k] * S[min(k + 1, nh)] * rt
    return np.cumsum(pay)


# ====================================================================== statistics
def cvar(x: np.ndarray, q: float) -> float:
    x = np.sort(np.asarray(x, float)[np.isfinite(np.asarray(x, float))])
    if len(x) == 0:
        return float("nan")
    k = max(1, int(math.ceil((1 - q) * len(x))))
    return float(x[:k].mean())


def max_drawdown(eq: np.ndarray) -> tuple[float, int, int | None]:
    """Max drawdown of an equity path (P&L in % of capital, cumulative, additive): (mdd <= 0, peak index, days to recover
    from the trough back to the peak level, None if never)."""
    eq = np.asarray(eq, float)
    if len(eq) == 0:
        return float("nan"), 0, None
    peak = np.maximum.accumulate(np.r_[0.0, eq])[1:]
    dd = eq - peak
    t = int(np.argmin(dd))
    mdd = float(dd[t])
    p = int(np.argmax(eq[: t + 1])) if t > 0 else 0
    lvl = peak[t]
    rec = np.flatnonzero(eq[t:] >= lvl)
    return mdd, p, (int(rec[0]) if len(rec) else None)


def sharpe_w(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    sd = np.std(x, ddof=1) if len(x) > 2 else 0.0
    return float(np.mean(x) / sd * math.sqrt(52)) if sd > 0 else float("nan")


def p_one(t: float) -> float:
    return float(1 - ncdf(t)) if np.isfinite(t) else float("nan")
