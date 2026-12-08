"""CARRY simulator: a book of spot-hedged short-perp carry positions with real costs (CARRY block of
research/hypotheses.yaml). Deterministic; shared by the study and the forward paper runner.

Per position (slot capital K, leverage L): spot q = N / S, N = K / (1 + 1/L); perp short q with isolated margin M = q P / L.
  perp equity  E(P) = M - q (P - P_e)          (funding received is added to M at its settlement)
  value        q S + E(P)                      (book value = cash + sum over positions)
Hour loop (row h = the 1h bar opening at t0 + h, closing at c = t0 + (h + 1) h):
  1. liquidation: E at the bar's HIGH < mmr q HIGH -> perp closed at P_liq = (M + q P_e) / (q (1 + mmr)); the maintenance
     equity left is lost; spot sold at the close with costs; the name is flat.
  2. funding: a settlement at c pays q x P_close(h) x rate to a position opened before c.
  3. decisions taken at a settlement at the bar's OPEN (t0 + h) execute at its close: exits first, then entries by score.
  4. hedge drift: perp leverage q P / E outside [L / 2, 2 L] -> resize both legs to leverage L at the close (value kept).
  5. mark the book at the close; daily P&L = value at 00:00 close - value at the previous 00:00 close.
Costs per leg are fractions of the traded notional: fee + tier half-spread / slip + IX volume-law impact at the reference
capital. Components are accumulated per day: funding, price (spot + perp legs = basis P&L), costs (entry / exit),
rebalance costs, liquidation losses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ai_trader.research.carry.data import DAY_MS, H_MS, Panel
from ai_trader.research.carry.models import Gate, Series

SPOT_FEE, PERP_TAKER, PERP_MAKER = 10e-4, 5.5e-4, 3.3e-4   # maker: pegged 2.0 + 1.3 bp (H-EXE1)
SPOT_TIERS = ((50e6, 1e-4), (5e6, 3e-4), (1e6, 8e-4))        # (min daily turnover, half-spread + slip)
PERP_TIERS = ((100e6, 2e-4), (20e6, 6e-4), (0.0, 16e-4))
MIN_SPOT_TURN, MIN_PERP_TURN = 1e6, 5e6
IMPACT_AV = 0.378        # IX H-IX-22 volume law: slip_bps = aV x sigma_bps x sqrt(Q / V) (daily form)
REF_CAPITAL = 10_000.0
MMR = 0.01
FRESH_H = 3
SPOT_SEASON_D = 30
BURN_D, BURN_NEW_D, BURN_NEW_YEAR_MS = 14, 30, 1672531200000  # settings.research burn-in (new listings from 2023)


@dataclass
class Config:
    slots: int = 8
    lev: float = 2.0
    perp_maker: bool = False
    ref_capital: float = REF_CAPITAL
    rebalance: bool = True
    costs: bool = True


@dataclass
class Pos:
    j: int
    q: float
    p_e: float
    m: float
    slot: float
    t_in: int
    funding: float = 0.0
    costs: float = 0.0


@dataclass
class Result:
    days: np.ndarray            # day index (ms // DAY_MS) of each P&L day
    net: np.ndarray             # daily net P&L per unit of capital
    funding: np.ndarray
    price: np.ndarray
    costs: np.ndarray
    rebal: np.ndarray
    liq: np.ndarray
    W: np.ndarray               # (days, K) spot notional per unit capital at the day's start
    n_held: np.ndarray
    info: dict = field(default_factory=dict)


# ---------------------------------------------------------------------- liquidity, costs, eligibility (point in time)


@dataclass
class Liquidity:
    d0: int                     # first day index
    spot_med: np.ndarray        # (D, K) trailing 30-day median daily turnover, known at the start of day d (days < d)
    perp_med: np.ndarray
    sig_d: np.ndarray           # (D, K) trailing 30-day sd of daily perp log returns (fraction)


def liquidity(P: Panel) -> Liquidity:
    T, K = P.perp_c.shape
    d0 = P.t0 // DAY_MS
    hrs = (P.t0 // H_MS + np.arange(T)) % 24
    first = int(np.argmax(hrs == 0))
    D = (T - first) // 24
    if D <= 0:
        z = np.full((0, K), np.nan)
        return Liquidity(d0 + 1, z, z, z)
    sl = slice(first, first + 24 * D)
    st = P.spot_turn[sl].reshape(D, 24, K).sum(axis=1)
    pt = P.perp_turn[sl].reshape(D, 24, K).sum(axis=1)
    lc = np.log(P.perp_c[sl].reshape(D, 24, K)[:, -1, :])
    r = np.vstack([np.full((1, K), np.nan), np.diff(lc, axis=0)])
    sm, pm, sg = (np.full((D, K), np.nan) for _ in range(3))
    for d in range(30, D):
        sm[d] = np.median(st[d - 30: d], axis=0)
        pm[d] = np.median(pt[d - 30: d], axis=0)
        w = r[d - 30: d]
        sg[d] = np.nanstd(w, axis=0, ddof=1)
    return Liquidity(int(d0 + (first > 0)), sm, pm, sg)


def _tier(v: float, tiers: tuple) -> float:
    for lo, c in tiers:
        if v >= lo:
            return c
    return tiers[-1][1]


def leg_costs(L: Liquidity, j: int, ms: int, notional_frac: float, cfg: Config) -> tuple[float, float] | None:
    """(spot, perp) cost fractions of traded notional at time ms for a leg of `notional_frac` x capital."""
    d = int(ms // DAY_MS - L.d0)
    if d < 0 or d >= L.spot_med.shape[0]:
        return None
    sv, pv, sg = L.spot_med[d, j], L.perp_med[d, j], L.sig_d[d, j]
    if not (np.isfinite(sv) and np.isfinite(pv)) or sv <= 0 or pv <= 0:
        return None
    if not cfg.costs:
        return 0.0, 0.0
    q_usd = notional_frac * cfg.ref_capital
    sgb = sg if np.isfinite(sg) else 0.05
    imp_s = IMPACT_AV * sgb * math.sqrt(q_usd / sv)
    imp_p = IMPACT_AV * sgb * math.sqrt(q_usd / pv)
    c_s = SPOT_FEE + _tier(sv, SPOT_TIERS) + imp_s
    c_p = (PERP_MAKER if cfg.perp_maker else PERP_TAKER + _tier(pv, PERP_TIERS)) + imp_p
    return c_s, c_p


def eligible(P: Panel, L: Liquidity, j: int, ms: int) -> bool:
    s = P.syms[j]
    if s not in P.spot_first or s not in P.perp_first:
        return False
    if ms < P.spot_first[s] + SPOT_SEASON_D * DAY_MS:
        return False
    burn = BURN_NEW_D if P.perp_first[s] >= BURN_NEW_YEAR_MS else BURN_D
    if ms < P.perp_first[s] + burn * DAY_MS:
        return False
    d = int(ms // DAY_MS - L.d0)
    if d < 0 or d >= L.spot_med.shape[0]:
        return False
    return bool(L.spot_med[d, j] >= MIN_SPOT_TURN and L.perp_med[d, j] >= MIN_PERP_TURN)


def round_trip(P: Panel, L: Liquidity, ser: dict[str, Series], cfg: Config) -> dict[str, np.ndarray]:
    """c_rt at each settlement: 2 x (spot + perp leg cost) for one slot (NaN when the name has no liquidity history)."""
    nf = 1.0 / cfg.slots / (1 + 1 / cfg.lev)
    out = {}
    for s, S in ser.items():
        j = P.syms.index(s)
        c = np.full(len(S.ts), np.nan)
        for i, t in enumerate(S.ts):
            lc = leg_costs(L, j, int(t), nf, cfg)
            if lc is not None:
                c[i] = 2 * (lc[0] + lc[1])
        out[s] = c
    return out


# ---------------------------------------------------------------------- the simulator


def simulate(P: Panel, ser: dict[str, Series], gate: Gate, cfg: Config | None = None, L: Liquidity | None = None,
             t_from: int | None = None, t_to: int | None = None, trace: list | None = None) -> Result:
    """Run the book over rows [t_from, t_to) (default: the whole panel). `trace` (a list) receives one dict per event:
    enter / exit / funding / rebalance / liquidation, with the time (ms), the name and the amounts (forward runner)."""
    cfg = cfg or Config()
    L = L or liquidity(P)
    T, K = P.perp_c.shape
    jx = {s: P.syms.index(s) for s in ser}
    # settlement events by close time (funding) and by decision execution row
    fund_at: dict[int, list[tuple[int, float]]] = {}
    dec_at: dict[int, list[tuple[int, int]]] = {}   # row -> [(j, settlement index)]
    for s, S in ser.items():
        j = jx[s]
        rows_close = (S.ts - P.t0) // H_MS - 1     # the bar closing at ts
        rows_dec = (S.ts - P.t0) // H_MS           # the bar opening at ts (executes at its close)
        for i in range(len(S.ts)):
            if 0 <= rows_close[i] < T:
                fund_at.setdefault(int(rows_close[i]), []).append((j, float(S.rate[i])))
            if 0 <= rows_dec[i] < T:
                dec_at.setdefault(int(rows_dec[i]), []).append((j, i))
    sym_of = {jx[s]: s for s in ser}
    h0 = 0 if t_from is None else max(0, (t_from - P.t0) // H_MS)
    h1 = T if t_to is None else min(T, (t_to - P.t0) // H_MS)
    slot = 1.0 / cfg.slots
    lev = cfg.lev
    pos: dict[int, Pos] = {}
    cash = 1.0
    comp = {k: 0.0 for k in ("funding", "price", "costs", "rebal", "liq")}
    days, vals, comps, Ws, nh = [], [], [], [], []
    info = {"entries": 0, "exits": 0, "rebalances": 0, "liquidations": 0, "episodes": [], "hours_held": 0, "turnover": 0.0}
    last_val = 1.0

    def value(h: int) -> float:
        v = cash
        for p in pos.values():
            S_, P_ = P.spot_c[h, p.j], P.perp_c[h, p.j]
            v += p.q * S_ + p.m - p.q * (P_ - p.p_e)
        return v

    def close_pos(h: int, j: int, reason: str) -> None:
        nonlocal cash
        p = pos.pop(j)
        S_, P_ = P.spot_c[h, j], P.perp_c[h, j]
        ms = P.ms_of(h + 1)
        lc = leg_costs(L, j, ms, p.q * S_, cfg) or (SPOT_FEE + 8e-4, PERP_TAKER + 16e-4)
        e = p.m - p.q * (P_ - p.p_e)
        c = p.q * S_ * lc[0] + p.q * P_ * lc[1]
        cash += p.q * S_ + e - c
        comp["costs"] += c
        p.costs += c
        info["exits"] += 1
        info["turnover"] += 2 * p.q * S_
        info["episodes"].append({"sym": sym_of[j], "t_in": p.t_in, "t_out": ms, "funding": p.funding, "costs": p.costs, "reason": reason})
        if trace is not None:
            trace.append({"ev": "exit", "ms": ms, "sym": sym_of[j], "q": p.q, "spot": S_, "perp": P_, "cost": c, "reason": reason})

    for h in range(h0, h1):
        c_ms = P.ms_of(h + 1)
        pv_before = {j: (P.spot_c[h - 1, j] if h > 0 else np.nan, P.perp_c[h - 1, j] if h > 0 else np.nan) for j in pos}
        # 1. liquidation on the perp high
        for j in list(pos):
            p = pos[j]
            H_ = P.perp_h[h, j]
            if np.isfinite(H_) and p.m - p.q * (H_ - p.p_e) < MMR * p.q * H_:
                p_liq = (p.m + p.q * p.p_e) / (p.q * (1 + MMR))
                S_ = P.spot_c[h, j]
                lc = leg_costs(L, j, c_ms, p.q * S_, cfg) or (SPOT_FEE + 8e-4, PERP_TAKER)
                lost = MMR * p.q * p_liq
                c = p.q * S_ * lc[0]
                # price P&L of this hour up to the liquidation, the lost maintenance equity, the spot exit
                s0, p0 = pv_before.get(j, (np.nan, np.nan))
                if np.isfinite(s0):
                    comp["price"] += p.q * (S_ - s0) - p.q * (p_liq - p0)
                cash += p.q * S_ + 0.0 - c   # perp account ends at 0 (equity at p_liq = maintenance, lost)
                comp["liq"] += lost
                comp["costs"] += c
                comp["price"] -= 0.0
                info["liquidations"] += 1
                info["episodes"].append({"sym": sym_of[j], "t_in": p.t_in, "t_out": c_ms, "funding": p.funding, "costs": p.costs + c, "reason": "liquidation"})
                if trace is not None:
                    trace.append({"ev": "liquidation", "ms": c_ms, "sym": sym_of[j], "q": p.q, "p_liq": p_liq, "lost": lost, "cost": c})
                pos.pop(j)
                pv_before.pop(j, None)
        # price P&L of the surviving positions over this hour (marking)
        for j, p in pos.items():
            s0, p0 = pv_before[j]
            if np.isfinite(s0) and np.isfinite(p0):
                comp["price"] += p.q * (P.spot_c[h, j] - s0) - p.q * (P.perp_c[h, j] - p0)
        # 2. funding settled at this close
        for j, r in fund_at.get(h, ()):
            p = pos.get(j)
            if p is not None and p.t_in < c_ms:
                f = p.q * P.perp_c[h, j] * r
                p.m += f
                p.funding += f
                comp["funding"] += f
                if trace is not None:
                    trace.append({"ev": "funding", "ms": c_ms, "sym": sym_of[j], "q": p.q, "perp": float(P.perp_c[h, j]), "rate": r, "amount": f})
        # 3. decisions at settlements at this bar's open, executed at its close
        evs = dec_at.get(h, ())
        if evs:
            for j, i in evs:
                if j in pos and gate.exit[sym_of[j]][i]:
                    close_pos(h, j, "gate")
            cands = []
            for j, i in evs:
                s = sym_of[j]
                if j in pos or not gate.entry[s][i]:
                    continue
                if P.spot_age[h, j] > 0 or P.perp_age[h, j] > 0:
                    continue
                if not eligible(P, L, j, P.ms_of(h)):
                    continue
                cands.append((float(gate.score[s][i]), j))
            free = cfg.slots - len(pos)
            for _, j in sorted(cands, reverse=True)[: max(free, 0)]:
                S_, P_ = P.spot_c[h, j], P.perp_c[h, j]
                N = slot / (1 + 1 / lev)
                q = N / S_
                lc = leg_costs(L, j, c_ms, N, cfg)
                if lc is None:
                    continue
                m0 = q * P_ / lev
                c = q * S_ * lc[0] + q * P_ * lc[1]
                cash -= q * S_ + m0 + c
                comp["costs"] += c
                pos[j] = Pos(j, q, P_, m0, slot, c_ms, costs=c)
                if trace is not None:
                    trace.append({"ev": "enter", "ms": c_ms, "sym": sym_of[j], "q": q, "spot": S_, "perp": P_, "cost": c,
                                  "c_spot": lc[0], "c_perp": lc[1]})
                info["entries"] += 1
                info["turnover"] += 2 * N
        # 4. hedge drift
        if cfg.rebalance:
            for j, p in list(pos.items()):
                S_, P_ = P.spot_c[h, j], P.perp_c[h, j]
                e = p.m - p.q * (P_ - p.p_e)
                levx = p.q * P_ / e if e > 0 else np.inf
                if levx > 2 * lev or levx < lev / 2:
                    V = p.q * S_ + e
                    q2 = V / (S_ + P_ / lev)
                    dq = abs(q2 - p.q)
                    lc = leg_costs(L, j, c_ms, dq * S_, cfg) or (SPOT_FEE + 8e-4, PERP_TAKER + 16e-4)
                    c = dq * S_ * lc[0] + dq * P_ * lc[1]
                    p.q, p.p_e, p.m = q2, P_, q2 * P_ / lev
                    cash -= c
                    comp["rebal"] += c
                    p.costs += c
                    info["rebalances"] += 1
                    if trace is not None:
                        trace.append({"ev": "rebalance", "ms": c_ms, "sym": sym_of[j], "q": q2, "dq": dq, "cost": c})
                    info["turnover"] += 2 * dq * S_
        info["hours_held"] += len(pos)
        # 5. daily mark at the 00:00 close
        if c_ms % DAY_MS == 0:
            v = value(h)
            days.append(c_ms // DAY_MS - 1)   # the P&L day that just ended
            vals.append(v - last_val)
            last_val = v
            comps.append(dict(comp))
            for k in comp:
                comp[k] = 0.0
            w = np.zeros(K)
            for j, p in pos.items():
                w[j] = p.q * P.spot_c[h, j]
            Ws.append(w)
            nh.append(len(pos))
    days_a = np.array(days, dtype=np.int64)
    W = np.vstack(Ws) if Ws else np.zeros((0, K))
    # W[d] = notional held at the START of day d = the snapshot taken at the previous day's close
    W = np.vstack([np.zeros((1, K)), W[:-1]]) if len(W) else W
    nh_a = np.r_[0, np.array(nh[:-1], dtype=np.int64)] if nh else np.zeros(0, dtype=np.int64)
    res = Result(days_a, np.array(vals), *(np.array([c[k] for c in comps]) for k in ("funding", "price", "costs", "rebal", "liq")),
                 W=W, n_held=nh_a, info=info)
    res.info["open_at_end"] = {sym_of[j]: {"q": p.q, "t_in": p.t_in, "funding": p.funding} for j, p in pos.items()}
    return res


def unit_returns(P: Panel, ser: dict[str, Series], days: np.ndarray) -> np.ndarray:
    """(D, K) gross daily return of one unit of hedged pair (long spot / short perp, notional 1): funding settled that day +
    the log change of spot minus the log change of perp over the day. For the econ-gate placebos."""
    T, K = P.perp_c.shape
    out = np.zeros((len(days), K))
    di = {int(d): i for i, d in enumerate(days)}
    for j in range(K):
        rows_end = ((days + 1) * DAY_MS - P.t0) // H_MS - 1
        rows_beg = (days * DAY_MS - P.t0) // H_MS - 1
        ok = (rows_beg >= 0) & (rows_end < T)
        s1, s0 = P.spot_c[np.clip(rows_end, 0, T - 1), j], P.spot_c[np.clip(rows_beg, 0, T - 1), j]
        p1, p0 = P.perp_c[np.clip(rows_end, 0, T - 1), j], P.perp_c[np.clip(rows_beg, 0, T - 1), j]
        r = np.log(s1 / s0) - np.log(p1 / p0)
        out[:, j] = np.where(ok & np.isfinite(r), r, 0.0)
    for s, S in ser.items():
        j = P.syms.index(s)
        d = (S.ts - 1) // DAY_MS   # a settlement at 00:00 belongs to the day that just ended
        for dd, r in zip(d, S.rate, strict=True):
            i = di.get(int(dd))
            if i is not None:
                out[i, j] += r
    return out
