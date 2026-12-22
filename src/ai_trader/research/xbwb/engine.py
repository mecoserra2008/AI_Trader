"""XBWB simulation engine (registered design: research/hypotheses_pending/XBWB.yaml, commit 1124aba).

An arm supplies, per decision index k (daily): date, ms, spot S, the candidate entry expiry, smile(k, expiry) -> (smile, F)
or None, intraday points between k-1 and k, half-spread and fee models. The engine runs one variant and returns the daily
equity path (compounded), trades and risk diagnostics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ai_trader.research.xbwb import surface as S

STRUCT = {
    "bwb": ([-0.30, -0.20, -0.05], [1.0, -2.0, 1.0], "zero"),
    "backspread": ([-0.30, -0.10], [-1.0, 2.0], "zero"),
    "ratio": ([-0.30, -0.10], [1.0, -2.0], "half"),         # sized on the loss at S_T = 0.5 F (registered)
}


@dataclass(frozen=True)
class Var:
    name: str
    struct: str = "bwb"
    sched: str = "E1"            # E1 | E2 | E3
    fill: float = 1.0            # 1 natural, 0.5 half-improve, 0 mid
    check: str = "default"       # default | alt
    tpstop: bool = True          # False: hold to max hold only
    budget: float = 0.10         # max expiry loss per position, share of equity (E1 10 %, E2 1 %, E3 5 %)


def default_budget(sched: str) -> float:
    return {"E1": 0.10, "E2": 0.01, "E3": 0.05}[sched]


@dataclass
class Pos:
    k0: int
    date0: object
    expiry: object
    K: np.ndarray
    cp: np.ndarray
    q: np.ndarray
    C0: float                    # executed net credit (USD, total; < 0 = debit)
    maxloss: float
    sm: dict
    F: float
    S: float
    T: float
    pv: float = 0.0
    extra: dict = field(default_factory=dict)


# ====================================================================== helpers
def legs_value(K, cp, q, F, T, sm):
    mid, vol = S.price(sm, F, K, T, cp)
    return float(np.sum(q * mid)), mid, vol


def expiry_payoff_min(K, cp, q, F, credit, floor_at: str) -> float:
    """Minimum of expiry payoff + credit over S_T (piecewise linear): evaluated at 0 (or 0.5 F) and at every strike."""
    pts = [0.5 * F if floor_at == "half" else 0.0] + [float(k) for k in K] + [10 * F]
    vals = []
    for st in pts:
        pay = np.sum(q * np.where(cp > 0, np.maximum(st - K, 0), np.maximum(K - st, 0)))
        vals.append(pay + credit)
    return float(min(vals))


def exec_value(arm, K, cp, q, mid, vol, F, T, f_fill: float, Spot: float) -> tuple[float, float]:
    """(executable value of CLOSING-side or OPENING-side trades, fees). Returns the signed cash of trading the legs `q`
    (buy q > 0 pays mid + f h, sell q < 0 receives mid - f h): cash = -sum q (mid + sign(q) f h), and total fees."""
    d = S.b76_delta(F, K, vol, T, cp)
    h = arm.half(mid, np.abs(d), Spot)
    px = mid + np.sign(q) * f_fill * h
    cash = -float(np.sum(q * px))
    fees = float(np.sum(np.abs(q) * arm.fee(mid, Spot)))
    return cash, fees


# ====================================================================== simulation
def simulate(arm, v: Var, *, equity0: float = 1_000_000.0, keep_trades: bool = True, stress: bool = False) -> dict:
    deltas, mult, floor_at = STRUCT[v.struct]
    deltas = np.asarray(deltas)
    mult = np.asarray(mult)
    n = arm.n
    cash = equity0
    open_: list[Pos] = []
    eq = np.full(n, np.nan)
    n_open = np.zeros(n, int)
    trades = []
    margin = np.zeros(n)
    stress_loss = {g: np.full(n, np.nan) for g in (-0.10, -0.20, -0.30)}
    last_exit_k = -10**9
    skipped = {"credit": 0, "size": 0, "smile": 0}
    capacity = []

    def close(p: Pos, F, T, sm, Spot, k, reason, when):
        nonlocal cash
        pvm, mid, vol = legs_value(p.K, p.cp, p.q, F, T, sm)
        c, fee = exec_value(arm, p.K, p.cp, -p.q, mid, vol, F, T, v.fill, Spot)
        cash += c - fee
        if keep_trades:
            trades.append({"k0": p.k0, "date0": p.date0, "k1": k, "date1": arm.dates[k], "when": when, "reason": reason,
                           "expiry": p.expiry, "C0": p.C0, "maxloss": p.maxloss, "close_cash": c, "fee_out": fee,
                           "pnl": p.C0 + c - fee - p.extra.get("fee_in", 0.0), "K": p.K.tolist(), "units": float(abs(p.q[0] / mult[0])),
                           "S0": p.S, "S1": Spot, **{kk: vv for kk, vv in p.extra.items() if kk != "fee_in"}})

    for k in range(n):
        Spot = arm.spot[k]
        # ---------------- intraday checks (k-1 -> k), on the previous smile, sticky moneyness
        if k > 0 and v.tpstop and open_:
            pts = arm.intraday(k, v.check)
            still = []
            for p in open_:
                done = False
                for (s_h, dt_years, tag) in pts:
                    F_h = p.F * s_h / p.S
                    T_h = max(p.T - dt_years, 1e-4)
                    pv, _, _ = legs_value(p.K, p.cp, p.q, F_h, T_h, p.sm)
                    prof = p.C0 + pv
                    if prof <= -p.C0 or prof >= 0.30 * p.C0:
                        close(p, F_h, T_h, p.sm, s_h, k, "stop" if prof <= -p.C0 else "tp", tag)
                        last_exit_k = k
                        done = True
                        break
                if not done:
                    still.append(p)
            open_ = still
        # ---------------- decision time k: re-mark, TP / stop, max hold
        still = []
        for p in open_:
            got = arm.smile(k, p.expiry)
            if got is not None:
                sm, F = got
            else:
                sm, F = p.sm, p.F * Spot / p.S
            T = arm.T_to(k, p.expiry)
            pv, mid, vol = legs_value(p.K, p.cp, p.q, F, T, sm)
            prof = p.C0 + pv
            held = arm.held(p.k0, k)
            reason = None
            if v.tpstop and prof <= -p.C0:
                reason = "stop"
            elif v.tpstop and prof >= 0.30 * p.C0:
                reason = "tp"
            elif held >= 10:
                reason = "time"
            if reason:
                close(p, F, T, sm, Spot, k, reason, "decision")
                last_exit_k = k
                continue
            p.sm, p.F, p.S, p.T, p.pv = sm, F, Spot, T, pv
            still.append(p)
        open_ = still
        # ---------------- entries
        equity_now = cash + sum(p.pv for p in open_)
        want = False
        if v.sched == "E1":
            want = (not open_) and (k > last_exit_k or last_exit_k < 0) and arm.after_exit_ok(last_exit_k, k)
        elif v.sched == "E2":
            want = True
        elif v.sched == "E3":
            want = arm.is_weekly(k)
        if want:
            e = arm.entry_expiry(k)
            got = arm.smile(k, e) if e is not None else None
            if got is None:
                skipped["smile"] += 1
            else:
                sm, F = got
                T = arm.T_to(k, e)
                K = np.array([arm.round_strike(F, S.strike_for_delta(sm, F, d)) for d in deltas])
                if np.any(~np.isfinite(K)) or len(set(K.tolist())) < len(K):
                    skipped["smile"] += 1
                else:
                    cp = -np.ones(len(K))
                    _, mid, vol = legs_value(K, cp, mult, F, T, sm)
                    mid_credit = -float(np.sum(mult * mid))
                    if v.struct == "bwb" and mid_credit <= 0:
                        skipped["credit"] += 1
                    else:
                        c1, _ = exec_value(arm, K, cp, mult, mid, vol, F, T, v.fill, Spot)
                        if v.struct == "bwb" and c1 <= 0:          # executed credit <= 0: TP / stop undefined (disclosed)
                            skipped["credit"] += 1
                            c1 = None
                    if v.struct == "bwb" and (mid_credit <= 0 or c1 is None):
                        pass
                    else:
                            ml = -expiry_payoff_min(K, cp, mult, F, c1, floor_at)
                            ml = max(ml, 0.01 * F)          # guard: 1 % of F per unit (disclosed)
                            units = arm.round_units(v.budget * equity_now / ml)
                            if units <= 0:
                                skipped["size"] += 1
                            else:
                                q = mult * units
                                c, fee = exec_value(arm, K, cp, q, mid, vol, F, T, v.fill, Spot)
                                cash += c - fee
                                pv = float(np.sum(q * mid))
                                p = Pos(k, arm.dates[k], e, K, cp, q, c, ml * units, sm, F, Spot, T, pv,
                                        extra={"fee_in": fee, "mid_credit": mid_credit * units, "iv": vol.tolist(), "dte": arm.dte(k, e)})
                                cap = arm.capacity(k, e, K, np.abs(q))
                                if cap is not None:
                                    capacity.append(cap)
                                open_.append(p)
        # ---------------- book
        pv_tot = sum(p.pv for p in open_)
        eq[k] = cash + pv_tot
        n_open[k] = len(open_)
        if open_:
            margin[k] = sum(arm.margin(p, Spot) for p in open_) / max(eq[k], 1.0)
            if stress:
                for g, m in ((-0.10, 1.5), (-0.20, 2.0), (-0.30, 2.5)):
                    dv = 0.0
                    for p in open_:
                        Fs = p.F * (1 + g)
                        mid0, vol0 = S.price(p.sm, p.F, p.K, p.T, p.cp)
                        k_ = np.log(p.K / p.F)
                        s1 = S.iv(p.sm, k_) * m
                        mid1 = S.b76(Fs, p.K, s1, p.T, p.cp)
                        dv += float(np.sum(p.q * (mid1 - mid0)))
                    stress_loss[g][k] = dv / max(eq[k], 1.0)
    return {"eq": eq, "n_open": n_open, "trades": trades, "margin": margin, "stress": stress_loss, "skipped": skipped,
            "capacity": capacity}
