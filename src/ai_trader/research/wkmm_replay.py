"""WKMM phase B: replay of weekend quoting on Bybit TradFi perps (H-WKMM-8..12).

    uv run python -m ai_trader.research.wkmm_replay calibrate   -> data/research/wkmm/calib.json (llm_in_sample only)
    uv run python -m ai_trader.research.wkmm_replay run         -> data/research/wkmm/replay.parquet, phaseB.json

Fill model (frozen in the WKMM block header): quotes for minute t+1 come from the close of minute t; a bid fills iff
low_{t+1} <= bid - 1 tick, an ask iff high_{t+1} >= ask + 1 tick, at the quote, one minimum lot, one fill per side per
minute. Quotes are post-only: bid <= close - 1 tick, ask >= close + 1 tick. Cap 3 lots per symbol, 200 USD gross.
Inventory left at T_e is crossed at the T_e close +- (half the snapshot spread + taker fee).
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research import wkmm_study as ws

OUT = ws.OUT
MAX_LOTS = 3
GROSS_CAP = 200.0
MAKER = {"tradfi": 0.0, "gold": 2.0e-4}
TAKER = {"tradfi": 2.75e-4, "gold": 5.5e-4}
K_GRID = (1.0, 2.0, 3.0)
D_GRID = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
GAMMA_GRID = (1.0, 2.0, 4.0, 8.0)
SKEW = 0.5               # sigma per lot of own inventory (B1, B2, D, G)
TAU_CAP = 240
DRIFT_CAP = 360
MARK_H = (1, 5, 15, 60)


def mm_universe(panel: pd.DataFrame) -> list[str]:
    u = ws.universe()
    u = u[u.analysis & (u.spread_bp_now <= 10.0)]
    p = ws.eligible(panel)
    n = p.groupby("symbol").fri.nunique()
    return sorted(s for s in u.symbol if n.get(s, 0) >= 6 and "SPY" not in s)


def lot_info() -> pd.DataFrame:
    u = ws.universe().set_index("symbol")
    px = u.lastPrice
    step = u.qty_step
    q = np.maximum(u.min_qty, np.ceil((u.min_notional / px) / step - 1e-9) * step)
    fee = np.where(u.symbolType == "gold_token", "gold", "tradfi")
    return pd.DataFrame({"lot": q, "tick": u.tick, "half_spread": u.spread_bp_now / 2e4, "fee": fee, "aclass": u.aclass})


@dataclass
class Book:
    syms: list[str]
    t: pd.DatetimeIndex
    O: np.ndarray
    H: np.ndarray
    L: np.ndarray
    C: np.ndarray
    sig: np.ndarray          # per-minute sigma_W per symbol (log)
    p_ref: np.ndarray
    lot: np.ndarray
    tick: np.ndarray
    half_spread: np.ndarray
    maker: np.ndarray
    taker: np.ndarray
    aclass: list[str]
    d_t1: np.ndarray = field(default_factory=lambda: np.zeros(0))
    t1_idx: int = 0


def build_book(fri: date, syms: list[str], panel: pd.DataFrame, li: pd.DataFrame) -> Book | None:
    p = ws.eligible(panel)
    p = p[(p.fri == fri) & p.symbol.isin(syms)].set_index("symbol")
    if not len(p):
        return None
    tt = ws.weekend_times(fri, "us_stock")
    gr = ws.load_grid(fri)
    if gr is None:
        return None
    idx = pd.date_range(tt["ws"], tt["te"] - pd.Timedelta(minutes=1), freq="1min")
    col = {x: j for j, x in enumerate(gr["syms"])}
    keep = [x for x in p.index if x in col]
    if not keep:
        return None
    jj = [col[x] for x in keep]
    O, H, L, C = (gr[k][:, jj] for k in ("O", "H", "L", "C"))
    pk = p.loc[keep]
    lk = li.loc[keep]
    fee = lk.fee.values
    t1 = int(np.searchsorted(idx, tt["t1"]))
    return Book(keep, idx, O, H, L, C, pk.sig_w.values, pk.p_ref.values,
                lk.lot.values.astype(float), lk.tick.values.astype(float), lk.half_spread.values.astype(float),
                np.array([MAKER[f] for f in fee]), np.array([TAKER[f] for f in fee]), list(lk.aclass.values),
                d_t1=np.log(pk.p_t1.values / pk.p_ref.values), t1_idx=t1)


@dataclass
class Strat:
    name: str
    center: str = "mid"              # mid | pref
    k_bid: np.ndarray | float = 2.0  # depth in sigma units
    k_ask: np.ndarray | float = 2.0
    skew: float = SKEW               # own-inventory skew, sigma per lot
    gamma: float = 0.0               # portfolio layer (covariance reservation)
    drift_mu: float = 0.0            # per-minute drift (log) applied on event weekends from t1
    event: bool = False
    through: bool = True             # False = fill on a touch (optimistic bound, sensitivity only)
    gate: np.ndarray | None = None   # [T, N] bool: True = Hurst gate on at decision minute t (block WKMM_d)
    gate_mode: str = "reduce"        # reduce: only the inventory-reducing side; pause: no quotes


def simulate(bk: Book, st: Strat, cov: np.ndarray | None = None) -> dict:
    T, N = bk.C.shape
    x = np.zeros(N)                  # inventory in lots
    cash = np.zeros(N)
    fees = np.zeros(N)
    eq_path = np.zeros(T)
    fills = []                       # (minute, j, side, price)
    kb = np.broadcast_to(np.asarray(st.k_bid, float), (N,)) if np.ndim(st.k_bid) else np.full(N, st.k_bid)
    ka = np.broadcast_to(np.asarray(st.k_ask, float), (N,)) if np.ndim(st.k_ask) else np.full(N, st.k_ask)
    lot_usd_px = bk.lot
    drift_dir = np.sign(bk.d_t1) if st.event and st.drift_mu > 0 else np.zeros(N)
    for t in range(T - 1):
        c = bk.C[t]
        logc = np.log(c)
        center = logc if st.center == "mid" else np.log(bk.p_ref)
        center = center - st.skew * x * bk.sig
        if st.gamma > 0 and cov is not None:
            tau = min(T - 1 - t, TAU_CAP)
            usd = x * bk.lot * c
            center = center - st.gamma * tau * (cov @ usd)
        if st.drift_mu > 0 and t >= bk.t1_idx:
            center = center + drift_dir * st.drift_mu * min(T - 1 - t, DRIFT_CAP)
        bid = np.floor(np.exp(center - kb * bk.sig) / bk.tick) * bk.tick
        ask = np.ceil(np.exp(center + ka * bk.sig) / bk.tick) * bk.tick
        bid = np.minimum(bid, c - bk.tick)
        ask = np.maximum(ask, c + bk.tick)
        gross = float(np.sum(np.abs(x) * bk.lot * c))
        can_buy = (x < MAX_LOTS) & ((x < 0) | (gross + bk.lot * c <= GROSS_CAP))
        can_sell = (x > -MAX_LOTS) & ((x > 0) | (gross + bk.lot * c <= GROSS_CAP))
        if st.gate is not None:
            g = st.gate[t]
            if st.gate_mode == "pause":
                can_buy = can_buy & ~g
                can_sell = can_sell & ~g
            else:
                can_buy = can_buy & (~g | (x < 0))
                can_sell = can_sell & (~g | (x > 0))
        lo, hi = bk.L[t + 1], bk.H[t + 1]
        thr = bk.tick * (1 - 1e-6) if st.through else -bk.tick * 1e-6
        fb = can_buy & (lo <= bid - thr) & (bid > 0)   # trade-through by one tick (float-safe); touch if not st.through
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
    cT = bk.C[-1]
    exit_px = cT * (1 - np.sign(x) * (bk.half_spread + bk.taker))
    exit_cost = np.abs(x) * bk.lot * cT * (bk.half_spread + bk.taker)
    net = cash - fees + x * bk.lot * exit_px
    eq_path[-1] = float(np.sum(net))
    # markouts (bp of fill price, signed in the fill's favour) and decomposition
    mk = {h: np.zeros(N) for h in MARK_H}
    mkn = np.zeros(N)
    nb, ns = np.zeros(N), np.zeros(N)
    log = []
    for (m, j, side, px) in fills:
        log.append((m, j, side, float(side * (bk.C[min(m + 15, T - 1), j] / px - 1) * 1e4)))
        mkn[j] += 1
        if side > 0:
            nb[j] += 1
        else:
            ns[j] += 1
        for h in MARK_H:
            mm = min(m + h, T - 1)
            mk[h][j] += side * (bk.C[mm, j] / px - 1) * 1e4
    inv_final = x.copy()
    peak = np.maximum.accumulate(eq_path)
    return {"net": net, "fees": fees, "exit_cost": exit_cost, "fills": mkn, "buys": nb, "sells": ns,
            "mk": {h: mk[h] for h in MARK_H}, "inv_final": inv_final, "eq_path": eq_path,
            "dd": float(np.min(eq_path - peak)), "fill_log": log, "path_var": float(np.var(np.diff(eq_path)) * (T - 1))}


def cov_for(fri: date, syms: list[str], panel: pd.DataFrame, nprev: int = 4, shrink: float = 0.3) -> np.ndarray:
    """Per-minute covariance of 1 m W_q log returns over the previous `nprev` weekends (shrunk 30 % to the diagonal)."""
    frs = sorted(f for f in panel.fri.unique() if f < fri)[-nprev:]
    rets = []
    for f in frs:
        gr = ws.load_grid(f)
        if gr is None:
            continue
        col = {x: j for j, x in enumerate(gr["syms"])}
        cols = {s_: np.diff(np.log(gr["C"][:, col[s_]])) for s_ in syms if s_ in col}
        if cols:
            rets.append(pd.DataFrame(cols))
    if not rets:
        return np.zeros((len(syms), len(syms)))
    R = pd.concat(rets, ignore_index=True).reindex(columns=syms)
    S = R.cov(min_periods=500).fillna(0).values
    d = np.diag(np.diag(S))
    return (1 - shrink) * S + shrink * d


def calibrate(panel: pd.DataFrame, syms: list[str]) -> dict:
    """llm_in_sample only: fill probability and 15 m markout by depth (sigma units), class and side; delta* per cell."""
    li = lot_info()
    p = ws.eligible(panel)
    frs = sorted(f for f in p[p.segment == "llm_in_sample"].fri.unique())
    acc: dict = {}
    for fri in frs:
        bk = build_book(fri, syms, panel, li)
        if bk is None:
            continue
        T, N = bk.C.shape
        for j in range(N):
            ac = bk.aclass[j]
            c = bk.C[:, j]
            s = bk.sig[j]
            tick = bk.tick[j]
            for d in D_GRID:
                bid = np.floor(c[:-1] * np.exp(-d * s) / tick) * tick
                bid = np.minimum(bid, c[:-1] - tick)
                ask = np.ceil(c[:-1] * np.exp(d * s) / tick) * tick
                ask = np.maximum(ask, c[:-1] + tick)
                fb = bk.L[1:, j] <= bid - tick * (1 - 1e-6)
                fa = bk.H[1:, j] >= ask + tick * (1 - 1e-6)
                fut = np.r_[c[16:], np.repeat(c[-1], 15)][: T - 1]
                for side, f, px in (("bid", fb, bid), ("ask", fa, ask)):
                    sg = 1 if side == "bid" else -1
                    key = (ac, side, d)
                    a = acc.setdefault(key, [0, 0, 0.0])
                    a[0] += len(f)
                    a[1] += int(f.sum())
                    a[2] += float(np.sum(sg * np.log(fut[f] / px[f]))) if f.any() else 0.0
    rows = []
    for (ac, side, d), (n, nf, m) in acc.items():
        pf = nf / n if n else np.nan
        mo = m / nf if nf else np.nan
        rows.append({"aclass": ac, "side": side, "depth": d, "p_fill": pf, "markout15_bp": mo * 1e4 if nf else np.nan,
                     "ev_bp_per_min": pf * mo * 1e4 if nf else np.nan, "n_fills": nf})
    df = pd.DataFrame(rows)
    best = {}
    for (ac, side), g in df.groupby(["aclass", "side"]):
        g = g.dropna(subset=["ev_bp_per_min"])
        if len(g):
            best[f"{ac}|{side}"] = float(g.loc[g.ev_bp_per_min.idxmax(), "depth"])
    # power-law exponent of the fill probability in depth (descriptive)
    pl = {}
    for (ac, side), g in df.groupby(["aclass", "side"]):
        g = g[g.p_fill > 0]
        if len(g) >= 3:
            b = np.polyfit(np.log(g.depth), np.log(g.p_fill), 1)
            e = np.polyfit(g.depth, np.log(g.p_fill), 1)
            rl = np.corrcoef(np.log(g.depth), np.log(g.p_fill))[0, 1] ** 2
            re = np.corrcoef(g.depth, np.log(g.p_fill))[0, 1] ** 2
            pl[f"{ac}|{side}"] = {"powerlaw_exp": float(b[0]), "r2_powerlaw": float(rl), "exp_rate": float(e[0]), "r2_exponential": float(re)}
    return {"table": df.to_dict("records"), "delta_star": best, "fill_model": pl, "weekends": [str(f) for f in frs]}


def strat_set(calib: dict, k: float, aclasses: list[str], gamma: float = 0.0, mu: float = 0.0, event: bool = False) -> dict[str, Strat]:
    ds = calib.get("delta_star", {})
    kb = np.array([ds.get(f"{a}|bid", 2.0) for a in aclasses])
    ka = np.array([ds.get(f"{a}|ask", 2.0) for a in aclasses])
    return {"B1": Strat("B1", "mid", k, k), "B2": Strat("B2", "pref", k, k), "D": Strat("D", "mid", kb, ka),
            "P": Strat("P", "mid", kb, ka, skew=0.0, gamma=gamma), "G": Strat("G", "mid", kb, ka, drift_mu=mu, event=event)}


def run_weekend(fri: date, syms: list[str], panel: pd.DataFrame, li: pd.DataFrame, calib: dict, k: float, gamma: float,
                mu: float, event: bool, only: tuple[str, ...] | None = None, extra: dict[str, Strat] | None = None) -> list[dict]:
    bk = build_book(fri, syms, panel, li)
    if bk is None:
        return []
    S = strat_set(calib, k, bk.aclass, gamma, mu, event)
    if extra:
        S.update(extra)
    cov = None
    rows = []
    for name, st in S.items():
        if only and name not in only:
            continue
        if st.gamma > 0 and cov is None:
            cov = cov_for(fri, bk.syms, panel)
        r = simulate(bk, st, cov)
        for j, s in enumerate(bk.syms):
            rows.append({"fri": fri, "segment": ws.segment(fri), "strat": name, "symbol": s, "aclass": bk.aclass[j],
                         "net": float(r["net"][j]), "fees": float(r["fees"][j]), "exit_cost": float(r["exit_cost"][j]),
                         "fills": float(r["fills"][j]), "buys": float(r["buys"][j]), "sells": float(r["sells"][j]),
                         "inv_final": float(r["inv_final"][j]), "lot_usd": float(bk.lot[j] * bk.C[-1, j]),
                         **{f"mk{h}": float(r["mk"][h][j]) for h in MARK_H},
                         "w_dd": r["dd"], "w_path_var": r["path_var"], "event": event})
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibrate", "run"])
    a = ap.parse_args(argv)
    panel = pd.read_parquet(OUT / "panel.parquet")
    panel["fri"] = pd.to_datetime(panel.fri).dt.date
    panel = ws.with_sd_sigma(panel)      # block WKMM_b: sd-based sigma_W (decided before any replay run)
    syms = mm_universe(panel)
    if a.cmd == "calibrate":
        cal = calibrate(panel, syms)
        cal["mm_universe"] = syms
        (OUT / "calib.json").write_text(json.dumps(cal, indent=1, default=str), encoding="utf-8")
        print(json.dumps({"delta_star": cal["delta_star"], "fill_model": cal["fill_model"]}, indent=1))
        return 0
    cal = json.loads((OUT / "calib.json").read_text(encoding="utf-8"))
    ev = ws.event_flags(panel).set_index("fri")
    li = lot_info()
    p = ws.eligible(panel)
    frs = sorted(p.fri.unique())
    ins = [f for f in frs if f < ws.CUTOFF]
    # 1) choose k (B1) and gamma (P) on llm_in_sample
    sel = {}
    rows = []
    for k in K_GRID:
        for fri in ins:
            rows += [dict(r, k=k) for r in run_weekend(fri, syms, panel, li, cal, k, 0.0, 0.0, False, only=("B1",))]
    df = pd.DataFrame(rows)
    sel["k_scores"] = df.groupby("k").net.mean().to_dict()
    k_star = float(df.groupby("k").net.mean().idxmax())
    rows = []
    for g in GAMMA_GRID:
        for fri in ins:
            rr = run_weekend(fri, syms, panel, li, cal, k_star, g, 0.0, False, only=("P",))
            rows += [dict(r, gamma=g) for r in rr]
    dg = pd.DataFrame(rows)
    wk = dg.groupby(["gamma", "fri"]).agg(net=("net", "sum"), pv=("w_path_var", "first"))
    wk["U"] = wk.net - 0.5 * wk.pv
    sel["gamma_scores"] = wk.groupby("gamma").U.mean().to_dict()
    g_star = float(wk.groupby("gamma").U.mean().idxmax())
    # drift mu from in-sample event weekends (H-WKMM-5 continuation, per minute, S symbols); 0 if <= 0
    pin = p[(p.segment == "llm_in_sample") & p.symbol.isin(ws.SENSITIVE)].merge(ev.reset_index()[["fri", "event"]], on="fri")
    e = pin[pin.event]
    contm = (np.sign(e.d_t1) * (e.d_te - e.d_t1) / (e.min_te - e.min_t1)).mean() if len(e) else 0.0
    mu = float(contm) if np.isfinite(contm) and contm > 0 else 0.0
    sel.update({"k_star": k_star, "gamma_star": g_star, "mu_per_min": mu})
    # 2) all weekends, all strategies with the frozen choices
    rows = []
    for fri in frs:
        evf = bool(ev.event.get(fri, False))
        rows += run_weekend(fri, syms, panel, li, cal, k_star, g_star, mu, evf)
    rep = pd.DataFrame(rows)
    rep.to_parquet(OUT / "replay.parquet", index=False)
    (OUT / "selection.json").write_text(json.dumps(sel, indent=1, default=str), encoding="utf-8")
    print(json.dumps(sel, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
