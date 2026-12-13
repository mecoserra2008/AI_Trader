"""WKMMR rule R on the frozen WKMM bar fill model (block WKMMR in research/hypotheses.yaml; EXPLORATORY).

Rule R: sell only above P_ref (the perp price at the underlying's Friday close), buy only below it, on a fixed ladder
    S_k = P_ref exp(+k D sigma) (ceil to tick),  B_k = P_ref exp(-k D sigma) (floor to tick),  k = 1..L,
with m fills allowed per level. With inventory x (lots) the resting ask sits at level k_a = max(1, ceil((max(-x,0)+1)/m))
(if k_a <= L) at max(S_k_a, close + 1 tick), the resting bid at k_b = max(1, ceil((max(x,0)+1)/m)) at min(B_k_b,
close - 1 tick). Everything else is wkmm_replay.simulate: quotes for t+1 from the close of t, trade-through by one tick,
one lot per side per minute, caps 3 lots / symbol and 200 USD book gross (adds checked on the pre-minute gross), maker
fee, inventory crossed at T_e at the close -/+ (half spread + taker) (E1). E2 re-prices the same final inventory at a
later close (`p_e2`, per book; NaN = E1) with the same crossing cost; quoting is identical up to T_e.

Gates: ro_bid / ro_ask [T, N] bool = that side may only reduce inventory at decision minute t (as wkmm_replay's reduce
gate and wkmmf_sim's side gates).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ai_trader.research.wkmm_replay import GROSS_CAP, MARK_H, MAX_LOTS, Book


@dataclass(frozen=True)
class Cfg:
    D: float          # level spacing in 1 m sigma_W units
    L: int            # levels per side
    m: int            # fills allowed per level

    @property
    def name(self) -> str:
        return f"R_D{self.D:g}_L{self.L}_m{self.m}"


CONFIGS = [Cfg(D, L, m) for D in (4.0, 8.0, 16.0, 32.0) for (L, m) in ((1, 1), (1, 3), (3, 1))]


def ladder(bk: Book, cfg: Cfg) -> tuple[np.ndarray, np.ndarray]:
    """(S, B) [N, L] sell / buy level prices on the quote tick."""
    k = np.arange(1, cfg.L + 1)[None, :]
    off = k * cfg.D * bk.sig[:, None]
    tick = bk.tick[:, None]
    S = np.ceil(bk.p_ref[:, None] * np.exp(off) / tick - 1e-9) * tick
    B = np.floor(bk.p_ref[:, None] * np.exp(-off) / tick + 1e-9) * tick
    return S, B


def level_index(x: np.ndarray, m: int, side: int) -> np.ndarray:
    """1-based ladder level of the next order: side +1 = bid (uses longs), -1 = ask (uses shorts)."""
    held = np.maximum(side * x, 0)
    return np.maximum(1, np.ceil((held + 1) / m)).astype(int)


def simulate(bk: Book, cfg: Cfg, ro_bid: np.ndarray | None = None, ro_ask: np.ndarray | None = None,
             p_e2: np.ndarray | None = None, keep_path: bool = False) -> dict:
    T, N = bk.C.shape
    S, B = ladder(bk, cfg)
    x = np.zeros(N)
    cash = np.zeros(N)
    fees = np.zeros(N)
    eq_path = np.zeros(T)
    fills = []
    path = np.zeros((T, N), np.int8) if keep_path else None
    rows = np.arange(N)
    for t in range(T - 1):
        c = bk.C[t]
        ka = level_index(x, cfg.m, -1)
        kb = level_index(x, cfg.m, +1)
        ok_a = ka <= cfg.L
        ok_b = kb <= cfg.L
        ask = np.where(ok_a, S[rows, np.minimum(ka, cfg.L) - 1], np.inf)
        bid = np.where(ok_b, B[rows, np.minimum(kb, cfg.L) - 1], 0.0)
        ask = np.maximum(ask, c + bk.tick)
        bid = np.minimum(bid, c - bk.tick)
        gross = float(np.sum(np.abs(x) * bk.lot * c))
        can_buy = ok_b & (x < MAX_LOTS) & ((x < 0) | (gross + bk.lot * c <= GROSS_CAP))
        can_sell = ok_a & (x > -MAX_LOTS) & ((x > 0) | (gross + bk.lot * c <= GROSS_CAP))
        if ro_bid is not None:
            can_buy &= ~ro_bid[t] | (x < 0)
        if ro_ask is not None:
            can_sell &= ~ro_ask[t] | (x > 0)
        lo, hi = bk.L[t + 1], bk.H[t + 1]
        thr = bk.tick * (1 - 1e-6)
        fb = can_buy & (lo <= bid - thr) & (bid > 0)
        fs = can_sell & (hi >= ask + thr)
        for j in np.nonzero(fb)[0]:
            x[j] += 1
            cash[j] -= bid[j] * bk.lot[j]
            fees[j] += bid[j] * bk.lot[j] * bk.maker[j]
            fills.append((t + 1, j, 1, bid[j]))
        for j in np.nonzero(fs)[0]:
            x[j] -= 1
            cash[j] += ask[j] * bk.lot[j]
            fees[j] += ask[j] * bk.lot[j] * bk.maker[j]
            fills.append((t + 1, j, -1, ask[j]))
        eq_path[t + 1] = float(np.sum(cash - fees + x * bk.lot * bk.C[t + 1]))
        if keep_path:
            path[t + 1] = x
    cT = bk.C[-1]
    cost = bk.half_spread + bk.taker
    exit_px = cT * (1 - np.sign(x) * cost)
    net = cash - fees + x * bk.lot * exit_px
    exit_cost = np.abs(x) * bk.lot * cT * cost
    if p_e2 is not None:
        p2 = np.where(np.isfinite(p_e2), p_e2, cT)
        net2 = cash - fees + x * bk.lot * p2 * (1 - np.sign(x) * cost)
        e2_used = np.isfinite(p_e2) & (x != 0)
    else:
        net2, e2_used = net.copy(), np.zeros(N, bool)
    eq_path[-1] = float(np.sum(net))
    mk = {h: np.zeros(N) for h in MARK_H}
    nf, nb, ns = np.zeros(N), np.zeros(N), np.zeros(N)
    log = []
    for (m_, j, side, px) in fills:
        nf[j] += 1
        if side > 0:
            nb[j] += 1
        else:
            ns[j] += 1
        mks = []
        for h in MARK_H:
            v = side * (bk.C[min(m_ + h, T - 1), j] / px - 1) * 1e4
            mk[h][j] += v
            mks.append(v)
        log.append((m_, j, side, px, *mks))
    peak = np.maximum.accumulate(eq_path)
    out = {"net": net, "net_e2": net2, "e2_used": e2_used, "fees": fees, "exit_cost": exit_cost, "fills": nf, "buys": nb,
           "sells": ns, "mk": mk, "inv_final": x.copy(), "eq_path": eq_path, "dd": float(np.min(eq_path - peak)),
           "fill_log": log, "S": S, "B": B}
    if keep_path:
        out["path"] = path
    return out
