"""WKMMX simulator: book D with a shifted quote centre (fair value, Fourier skew) and optional per-side gates.

Identical to wkmmf_sim.simulate_mm (itself an exact copy of wkmm_replay.simulate for the mid-centred books) except that the
centre at decision minute t is log(close_t) + shift[t] instead of log(close_t). shift = None or 0 reproduces simulate_mm
exactly (tests/test_wkmmx.py). Shifts are in log units; NaN shifts are treated as 0 (no information -> own mid).
Fill model, post-only clamp, caps, fees and the crossing at T_e are the frozen WKMM ones.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ai_trader.research import wkmm_study as ws
from ai_trader.research import wkmmf_sim as sim
from ai_trader.research.wkmm_replay import GROSS_CAP, MAX_LOTS, SKEW, Book


def simulate_center(bk: Book, k_bid, k_ask, shift: np.ndarray | None = None, skew: float = SKEW,
                    gate_bid: np.ndarray | None = None, gate_ask: np.ndarray | None = None) -> dict:
    T, N = bk.C.shape
    x = np.zeros(N)
    cash, fees = np.zeros(N), np.zeros(N)
    eq_path = np.zeros(T)
    fills: list[tuple] = []
    kb = np.broadcast_to(np.asarray(k_bid, float), (N,)) if np.ndim(k_bid) else np.full(N, float(k_bid))
    ka = np.broadcast_to(np.asarray(k_ask, float), (N,)) if np.ndim(k_ask) else np.full(N, float(k_ask))
    sh = None if shift is None else np.nan_to_num(np.asarray(shift, float), nan=0.0, posinf=0.0, neginf=0.0)
    for t in range(T - 1):
        c = bk.C[t]
        center = np.log(c) - skew * x * bk.sig
        if sh is not None:
            center = center + sh[t]
        bid = np.floor(np.exp(center - kb * bk.sig) / bk.tick) * bk.tick
        ask = np.ceil(np.exp(center + ka * bk.sig) / bk.tick) * bk.tick
        bid = np.minimum(bid, c - bk.tick)
        ask = np.maximum(ask, c + bk.tick)
        gross = float(np.sum(np.abs(x) * bk.lot * c))
        can_buy = (x < MAX_LOTS) & ((x < 0) | (gross + bk.lot * c <= GROSS_CAP))
        can_sell = (x > -MAX_LOTS) & ((x > 0) | (gross + bk.lot * c <= GROSS_CAP))
        if gate_bid is not None:
            can_buy &= ~gate_bid[t] | (x < 0)
        if gate_ask is not None:
            can_sell &= ~gate_ask[t] | (x > 0)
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
    return sim._result(bk, x, cash, fees, eq_path, fills)


def rows(bk: Book, r: dict, fri, strat: str, extra: dict | None = None) -> list[dict]:
    out = sim.rows_from(bk, r, fri, ws.segment(fri), strat)
    if extra:
        for o in out:
            o.update(extra)
    return out


def fills(bk: Book, r: dict, fri, strat: str) -> pd.DataFrame:
    f = sim.fills_frame(bk, r, fri, strat)
    if len(f):
        f["segment"] = ws.segment(fri)
    return f


def sub_book(bk: Book, keep: list[str]) -> Book | None:
    """The same weekend book restricted to `keep` (order of bk.syms)."""
    jj = [j for j, s in enumerate(bk.syms) if s in set(keep)]
    if not jj:
        return None
    return Book([bk.syms[j] for j in jj], bk.t, bk.O[:, jj], bk.H[:, jj], bk.L[:, jj], bk.C[:, jj], bk.sig[jj],
                bk.p_ref[jj], bk.lot[jj], bk.tick[jj], bk.half_spread[jj], bk.maker[jj], bk.taker[jj],
                [bk.aclass[j] for j in jj], d_t1=bk.d_t1[jj] if len(bk.d_t1) else bk.d_t1, t1_idx=bk.t1_idx)
