"""WKMMF simulators: grid books and a side-gated copy of the WKMM quoting book, on the frozen WKMM fill model.

Fill model (identical to wkmm_replay, block WKMM): 1 m last-price bars inside W_q (Fri 20:00 ET .. Sun 17:00 ET); orders
for minute t+1 are set from the close of minute t; a resting buy at b fills iff low_{t+1} <= b - 1 tick, a sell at a iff
high_{t+1} >= a + 1 tick (trade-through), at the order price, one minimum lot per order; post-only (bid <= close - 1 tick,
ask >= close + 1 tick); caps 3 lots per symbol and 200 USD gross for the whole book (checked with the pre-minute gross, as
in wkmm_replay); maker fee 0 (gold tokens 2 bp); inventory left at T_e crossed at the T_e close +- (half the snapshot
spread + taker fee).

Grid (block WKMMF): levels L(i) around an anchor A, i in Z, one lot per level.
    geometric  L(i) = A (1 + s)^i          arithmetic  L(i) = A (1 + i s)
    spacing s  = fixed bp / 1e4  or  k * sigma_W (sd of 1 m W_q log returns over the previous <= 4 weekends, as WKMM)
Classic neutral-grid state machine: with inventory x lots the resting buys sit at L(-x-1), L(-x-2), ... and the resting
sells at L(-x+1), L(-x+2), ... (each filled buy at L(i) is paired with a sell one level up and vice versa), up to the caps.
Several levels can fill in one minute (they are separate resting orders); orders created by a fill rest from the next
minute. Levels at or through the market are clamped to the touch (post-only), and only one clamped order rests per side.
    anchor  pref : A = P_ref (perp close at the underlying's Friday close) for the whole weekend
            roll : every R = 60 minutes the ladder is re-anchored so that L(-x) = current close (inventory kept)
    risk    none     : hard caps only
            recentre : when |x| = 3 lots and the close is at or beyond L(-/+4) (one level past the last fill), the
                       inventory is crossed (half spread + taker) and the ladder re-anchored flat at the close
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ai_trader.research.wkmm_replay import GROSS_CAP, MARK_H, MAX_LOTS, SKEW, Book

ROLL_MIN = 60


@dataclass(frozen=True)
class Grid:
    name: str
    shape: str = "geom"        # geom | arith
    spacing: str = "sigma"     # sigma | bp
    size: float = 8.0          # k (sigma units of the 1 m sigma_W) or bp
    anchor: str = "pref"       # pref | roll
    risk: str = "none"         # none | recentre


def grid_forms() -> list[Grid]:
    """The 48 registered grid configurations (16 forms x 3 spacings)."""
    out = []
    for shape in ("arith", "geom"):
        for spacing, sizes in (("bp", (10.0, 25.0, 50.0)), ("sigma", (3.0, 8.0, 16.0))):
            for anchor in ("pref", "roll"):
                for risk in ("none", "recentre"):
                    for sz in sizes:
                        nm = f"G_{shape}_{spacing}{sz:g}_{anchor}_{risk}"
                        out.append(Grid(nm, shape, spacing, sz, anchor, risk))
    return out


def form_of(g: Grid) -> str:
    return f"{g.shape}|{g.spacing}|{g.anchor}|{g.risk}"


def _level(A: np.ndarray, s: np.ndarray, i: np.ndarray, shape: str) -> np.ndarray:
    if shape == "geom":
        return A * np.power(1.0 + s, i)
    return A * (1.0 + i * s)


def _anchor_for(c: np.ndarray, s: np.ndarray, x: np.ndarray, shape: str) -> np.ndarray:
    """Anchor A such that L(-x) = c."""
    if shape == "geom":
        return c * np.power(1.0 + s, x)
    return c / np.maximum(1.0 - x * s, 1e-6)


def _result(bk: Book, x, cash, fees, eq_path, fills, extra: dict | None = None) -> dict:
    T, N = bk.C.shape
    cT = bk.C[-1]
    exit_px = cT * (1 - np.sign(x) * (bk.half_spread + bk.taker))
    exit_cost = np.abs(x) * bk.lot * cT * (bk.half_spread + bk.taker)
    net = cash - fees + x * bk.lot * exit_px
    eq_path[-1] = float(np.sum(net))
    mk = {h: np.zeros(N) for h in MARK_H}
    nf, nb, ns = np.zeros(N), np.zeros(N), np.zeros(N)
    log = []
    for (m, j, side, px) in fills:
        nf[j] += 1
        if side > 0:
            nb[j] += 1
        else:
            ns[j] += 1
        mks = []
        for h in MARK_H:
            v = side * (bk.C[min(m + h, T - 1), j] / px - 1) * 1e4
            mk[h][j] += v
            mks.append(v)
        log.append((m, j, side, px, *mks))
    peak = np.maximum.accumulate(eq_path)
    out = {"net": net, "fees": fees, "exit_cost": exit_cost, "fills": nf, "buys": nb, "sells": ns, "mk": mk,
           "inv_final": x.copy(), "eq_path": eq_path, "dd": float(np.min(eq_path - peak)), "fill_log": log,
           "path_var": float(np.var(np.diff(eq_path)) * (T - 1))}
    if extra:
        out.update(extra)
    return out


def simulate_grid(bk: Book, g: Grid, gate_bid: np.ndarray | None = None, gate_ask: np.ndarray | None = None) -> dict:
    """Grid replay on one weekend book. gate_* [T, N] bool: True = that side may only reduce inventory at minute t."""
    T, N = bk.C.shape
    s = (np.full(N, g.size / 1e4) if g.spacing == "bp" else g.size * bk.sig).astype(float)
    x = np.zeros(N)
    cash, fees = np.zeros(N), np.zeros(N)
    eq_path = np.zeros(T)
    fills: list[tuple] = []
    n_rec = np.zeros(N)
    rec_cost = np.zeros(N)
    A = (bk.p_ref.astype(float).copy() if g.anchor == "pref" else bk.C[0].astype(float).copy())
    A = np.where(np.isfinite(A) & (A > 0), A, bk.C[0])
    K = 2 * MAX_LOTS
    ks = np.arange(1, K + 1)[:, None]                       # [K, 1]
    for t in range(T - 1):
        c = bk.C[t]
        if g.anchor == "roll" and t % ROLL_MIN == 0 and t > 0:
            A = _anchor_for(c, s, x, g.shape)
        if g.risk == "recentre":
            lo_brk = (x >= MAX_LOTS) & (c <= _level(A, s, -(x + 1), g.shape))
            hi_brk = (x <= -MAX_LOTS) & (c >= _level(A, s, -(x - 1), g.shape))
            brk = lo_brk | hi_brk
            if brk.any():
                for j in np.nonzero(brk)[0]:
                    px = c[j] * (1 - np.sign(x[j]) * (bk.half_spread[j] + bk.taker[j]))
                    cost = abs(x[j]) * bk.lot[j] * c[j] * (bk.half_spread[j] + bk.taker[j])
                    cash[j] += x[j] * bk.lot[j] * px
                    rec_cost[j] += cost
                    n_rec[j] += 1
                    x[j] = 0.0
                    A[j] = c[j]
        # ladder for this minute
        bid_raw = np.floor(_level(A, s, -(x + ks), g.shape) / bk.tick) * bk.tick       # [K, N], decreasing in k
        ask_raw = np.ceil(_level(A, s, -(x - ks), g.shape) / bk.tick) * bk.tick        # increasing in k
        bid = np.minimum(bid_raw, c - bk.tick)
        ask = np.maximum(ask_raw, c + bk.tick)
        bid_ok = (ks == 1) | (bid_raw < c - bk.tick)
        ask_ok = (ks == 1) | (ask_raw > c + bk.tick)
        bid_ok &= (x + ks <= MAX_LOTS) & (bid > 0)
        ask_ok &= (x - ks >= -MAX_LOTS)
        gross = float(np.sum(np.abs(x) * bk.lot * c))
        room = np.floor(np.maximum(GROSS_CAP - gross, 0.0) / (bk.lot * c))              # new gross lots allowed
        bid_ok &= (x + ks <= 0) | (ks - np.maximum(-x, 0) <= room)                       # reducing lots are free
        ask_ok &= (x - ks >= 0) | (ks - np.maximum(x, 0) <= room)
        if gate_bid is not None:
            bid_ok &= ~gate_bid[t] | (x + ks <= 0)
        if gate_ask is not None:
            ask_ok &= ~gate_ask[t] | (x - ks >= 0)
        lo, hi = bk.L[t + 1], bk.H[t + 1]
        thr = bk.tick * (1 - 1e-6)
        fb = bid_ok & (lo <= bid - thr)
        fa = ask_ok & (hi >= ask + thr)
        fb = np.cumprod(fb, axis=0).astype(bool)                                          # contiguous from the touch
        fa = np.cumprod(fa, axis=0).astype(bool)
        nb = fb.sum(0)
        na = fa.sum(0)
        if nb.any() or na.any():
            for j in np.nonzero(nb)[0]:
                for k in range(nb[j]):
                    px = bid[k, j]
                    cash[j] -= px * bk.lot[j]
                    fees[j] += px * bk.lot[j] * bk.maker[j]
                    fills.append((t + 1, j, 1, px))
            for j in np.nonzero(na)[0]:
                for k in range(na[j]):
                    px = ask[k, j]
                    cash[j] += px * bk.lot[j]
                    fees[j] += px * bk.lot[j] * bk.maker[j]
                    fills.append((t + 1, j, -1, px))
            x = x + nb - na
        eq_path[t + 1] = float(np.sum(cash - fees + x * bk.lot * bk.C[t + 1]))
    return _result(bk, x, cash, fees, eq_path, fills, {"n_recentre": n_rec, "recentre_cost": rec_cost})


def simulate_mm(bk: Book, k_bid, k_ask, skew: float = SKEW, gate_bid: np.ndarray | None = None,
                gate_ask: np.ndarray | None = None) -> dict:
    """Copy of wkmm_replay.simulate for the mid-centred books (B1, D) with per-side gates (True = reduce-only on that
    side). With no gates it reproduces wkmm_replay.simulate exactly (tests/test_wkmmf.py)."""
    T, N = bk.C.shape
    x = np.zeros(N)
    cash, fees = np.zeros(N), np.zeros(N)
    eq_path = np.zeros(T)
    fills: list[tuple] = []
    kb = np.broadcast_to(np.asarray(k_bid, float), (N,)) if np.ndim(k_bid) else np.full(N, float(k_bid))
    ka = np.broadcast_to(np.asarray(k_ask, float), (N,)) if np.ndim(k_ask) else np.full(N, float(k_ask))
    for t in range(T - 1):
        c = bk.C[t]
        center = np.log(c) - skew * x * bk.sig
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
    return _result(bk, x, cash, fees, eq_path, fills)


def rows_from(bk: Book, r: dict, fri, segment: str, strat: str) -> list[dict]:
    out = []
    for j, s in enumerate(bk.syms):
        out.append({"fri": fri, "segment": segment, "strat": strat, "symbol": s, "aclass": bk.aclass[j],
                    "net": float(r["net"][j]), "fees": float(r["fees"][j]), "exit_cost": float(r["exit_cost"][j]),
                    "fills": float(r["fills"][j]), "buys": float(r["buys"][j]), "sells": float(r["sells"][j]),
                    "inv_final": float(r["inv_final"][j]), "lot_usd": float(bk.lot[j] * bk.C[-1, j]),
                    **{f"mk{h}": float(r["mk"][h][j]) for h in MARK_H},
                    "n_recentre": float(r.get("n_recentre", np.zeros(len(bk.syms)))[j]),
                    "w_dd": r["dd"], "w_path_var": r["path_var"]})
    return out


def fills_frame(bk: Book, r: dict, fri, strat: str):
    import pandas as pd
    if not r["fill_log"]:
        return pd.DataFrame()
    a = np.array([(m, j, sd, px, *mk) for (m, j, sd, px, *mk) in r["fill_log"]], dtype=float)
    df = pd.DataFrame(a, columns=["m", "j", "side", "px", *[f"mk{h}" for h in MARK_H]])
    df["m"] = df.m.astype(int)
    df["j"] = df.j.astype(int)
    df["symbol"] = [bk.syms[j] for j in df.j]
    df["aclass"] = [bk.aclass[j] for j in df.j]
    df["fri"] = fri
    df["strat"] = strat
    df["lot_usd"] = bk.lot[df.j.values] * df.px.values
    return df
