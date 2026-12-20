"""VOLX core: Deribit fees, the scheduled perp delta hedge and the delta-hedged straddle P&L (registered definitions).

  option fee per leg      min(0.03 % x underlying, 12.5 % x option price)       (both legs, no combo discount)
  delivery fee per leg    min(0.015 % x underlying, 12.5 % x option value)      (in-the-money leg at expiry, dailies too)
  hedge                   perp position = -delta of the straddle (Black-76 at the entry IV), reset every `every_h` hours
                          from entry (no band), unwound at expiry; taker 5.5 bp + 2 bp per unit traded; funding paid on
                          the held position at each settlement (long pays a positive rate)
  settlement              S_T = perp 1h open at the expiry 08:00
P&L in USD per straddle on one coin; callers divide by S0 for % of notional.
"""

from __future__ import annotations

import math

import numpy as np

from ai_trader.research.vols_study import b76

OPT_FEE, OPT_CAP = 0.0003, 0.125
DELIV_FEE, DELIV_CAP = 0.00015, 0.125
HEDGE_COST = (5.5 + 2.0) / 1e4
H_MS = 3_600_000


def option_fee(S: float, price: float) -> float:
    """Deribit trade fee of one option leg: 0.03 % of the underlying, capped at 12.5 % of the option price."""
    return min(OPT_FEE * S, OPT_CAP * max(price, 0.0))


def delivery_fee(S_T: float, value: float) -> float:
    """Deribit delivery fee of one leg at expiry: 0.015 % of the underlying, capped at 12.5 % of the option value (0 if OTM)."""
    return min(DELIV_FEE * S_T, DELIV_CAP * value) if value > 0 else 0.0


def hedge_path(S: np.ndarray, K: float, sig: float, t_days: float, every_h: int) -> dict:
    """Hedge of ONE LONG straddle on the hourly perp opens S[0..nh] (S[nh] = expiry). Returns per-hour arrays:
    pos[k] = perp position held over hour k, cum_pnl[k] / cum_cost[k] = hedge P&L / costs accrued up to time k (k = 0..nh).
    A short straddle's hedge is the mirror image (P&L x -1, same costs)."""
    nh = len(S) - 1
    pos = np.zeros(nh)
    cum_pnl = np.zeros(nh + 1)
    cum_cost = np.zeros(nh + 1)
    h, pnl, cost = 0.0, 0.0, 0.0
    for k in range(nh):
        if k % every_h == 0:
            tau = (t_days * 24 - k) / 24 / 365
            _, _, dc = b76(S[k], K, sig, tau)
            target = -(2 * dc - 1)                    # long straddle delta 2N(d1) - 1: hedge short that
            cost += HEDGE_COST * S[k] * abs(target - h)
            h = target
        cum_cost[k] = cost
        pos[k] = h
        pnl += h * (S[k + 1] - S[k])
        cum_pnl[k + 1] = pnl
    cost += HEDGE_COST * S[-1] * abs(h)
    cum_cost[nh] = cost
    return {"pos": pos, "cum_pnl": cum_pnl, "cum_cost": cum_cost}


def funding_path(pos: np.ndarray, S: np.ndarray, t0: int, f_ms: np.ndarray, f_rate: np.ndarray) -> np.ndarray:
    """Cumulative funding paid by the LONG-straddle hedge up to each hour k (settlements in (t0, t1])."""
    nh = len(pos)
    cum = np.zeros(nh + 1)
    sel = (f_ms > t0) & (f_ms <= t0 + nh * H_MS)
    pay = np.zeros(nh + 1)
    for tm, rt in zip(f_ms[sel], f_rate[sel], strict=True):
        j = int((tm - t0) // H_MS)                   # settlement time index (hours since entry)
        k = max(min(j - (1 if (tm - t0) % H_MS == 0 else 0), nh - 1), 0)   # position held through the settlement
        pay[min(j, nh)] += pos[k] * S[min(k + 1, nh)] * rt
    cum[:] = np.cumsum(pay)
    return cum


def straddle_pnl(e: dict, S: np.ndarray, t0: int, f_ms: np.ndarray, f_rate: np.ndarray, t_days: float, every_h: int) -> dict:
    """Net P&L (USD) of a long and a short delta-hedged straddle from the entry dict e (S0, K, iv, mid_C/P, half_C/P), plus
    the daily (24h-step) marked path of each (Black-76 at the entry IV + hedge to date; the last point = the true net)."""
    K, S0, iv = e["K"], e["S0"], e["iv"]
    hp = hedge_path(S, K, iv, t_days, every_h)
    fp = funding_path(hp["pos"], S, t0, f_ms, f_rate)
    ST = float(S[-1])
    payC, payP = max(ST - K, 0.0), max(K - ST, 0.0)
    deliv = delivery_fee(ST, payC) + delivery_fee(ST, payP)
    ask = {cp: e[f"mid_{cp}"] + e[f"half_{cp}"] for cp in "CP"}
    bid = {cp: max(e[f"mid_{cp}"] - e[f"half_{cp}"], 0.0) for cp in "CP"}
    fee_l = option_fee(S0, ask["C"]) + option_fee(S0, ask["P"])
    fee_s = option_fee(S0, bid["C"]) + option_fee(S0, bid["P"])
    mid = e["mid_C"] + e["mid_P"]
    nh = len(S) - 1
    h_pnl, h_cost, h_fund = hp["cum_pnl"][nh], hp["cum_cost"][nh], fp[nh]
    long_net = (payC + payP) - (ask["C"] + ask["P"]) - fee_l - deliv + h_pnl - h_cost - h_fund
    short_net = (bid["C"] + bid["P"]) - (payC + payP) - fee_s - deliv - h_pnl - h_cost + h_fund
    # daily marks at 24h steps (k = 24, 48, ..., < nh), then the settlement
    marks_l, marks_s = [], []
    for k in range(24, nh, 24):
        c, p, _ = b76(float(S[k]), K, iv, (nh - k) / 24 / 365)
        v = c + p
        marks_l.append((v - mid) - (ask["C"] + ask["P"] - mid) - fee_l + hp["cum_pnl"][k] - hp["cum_cost"][k] - fp[k])
        marks_s.append((mid - v) - (mid - bid["C"] - bid["P"]) - fee_s - hp["cum_pnl"][k] - hp["cum_cost"][k] + fp[k])
    marks_l.append(long_net)
    marks_s.append(short_net)
    return {"long": float(long_net), "short": float(short_net), "S_T": ST, "payoff": payC + payP, "deliv": deliv,
            "fee_long": fee_l, "fee_short": fee_s, "hedge_pnl_long": float(h_pnl), "hedge_cost": float(h_cost),
            "funding_long": float(h_fund), "marks_long": marks_l, "marks_short": marks_s,
            "max_abs_move": float(np.max(np.abs(np.log(S / S[0]))))}


def perp_path(ms: np.ndarray, op: np.ndarray, t0: int, t_days: float) -> np.ndarray | None:
    """Hourly perp opens from t0 to t0 + T (inclusive) on a complete 1h grid, else None."""
    nh = int(round(t_days * 24))
    j0 = int(np.searchsorted(ms, t0))
    j1 = j0 + nh
    if j1 >= len(ms) or ms[j0] != t0 or ms[j1] != t0 + nh * H_MS:
        return None
    return op[j0 : j1 + 1].astype(float)


def gap_loss_pct(S0: float, iv: float, tau_days: float, gap: float, iv_mult: float) -> float:
    """Short ATM straddle (delta-neutral at entry) hit by an instantaneous gap with IV x iv_mult: loss in % of notional."""
    c0, p0, _ = b76(S0, S0, iv, tau_days / 365)
    S1 = S0 * (1 + gap)
    c1, p1, _ = b76(S1, S0, iv * iv_mult, tau_days / 365)
    return ((c1 + p1) - (c0 + p0)) / S0 * 100


def cvar(x: np.ndarray, q: float) -> float:
    """Mean of the worst (1 - q) share of x (x = P&L; a loss is negative)."""
    x = np.sort(np.asarray(x, float)[np.isfinite(x)])
    if len(x) == 0:
        return float("nan")
    k = max(1, int(math.ceil((1 - q) * len(x))))
    return float(x[:k].mean())
