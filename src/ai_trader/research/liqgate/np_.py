"""H-REP-WS05-10-NP (primary) and H-REP-WS05-10-NP-BTC: does a coin's own R-FLOW-2 liquidation cluster raise its own 5m jump
hazard in (0, 60] min after the episode, on the coins outside the D3 gate's 23-coin pool?

Per symbol (flow_1m, the gate's 5m jump definition, data.jump_bins):
  episodes  cluster minutes (data.clusters, R-FLOW-2 on covered minutes) merged within 10 min; event = the last minute e.
  window    5m bins whose open minute lies in [e + 1, e + 60]; only valid bins (finite LM z, finite f and sigma) count.
  baseline  WS05's matched cell (ws05_tails.stage_liq): per symbol AND part, terciles of log f (hour-of-day factor) and log
            sigma (spot bipower) over the part's valid bins; cell rate = (sum y + 0.5) / (n + 1) over valid bins outside every
            [episode start, end + 240 min]. -BTC arm: cells further split by BTC's proxy state (elevated / not; data.btc_proxy_state),
            bins without a valid BTC state dropped from that arm.
  obs / exp sum y / sum cell rate over the event's window bins; RR = sum obs / sum exp over events (event-weighted pool).
With outcome=False, y is never read: exp is replaced by sum mu (the gate's M4b baseline) and obs is not computed (power).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ai_trader.live import gates as G

from . import common as C
from . import data as D


def _cells(lf: np.ndarray, ls: np.ndarray, valid: np.ndarray) -> np.ndarray:
    qf = np.quantile(lf[valid], [1 / 3, 2 / 3])
    qs = np.quantile(ls[valid], [1 / 3, 2 / 3])
    return np.searchsorted(qf, lf) * 3 + np.searchsorted(qs, ls)


def symbol_events(sym: str, cl_min: np.ndarray, btc: pl.DataFrame | None, outcome: bool = True) -> tuple[pl.DataFrame, dict]:
    fm = D.flow_minutes(sym)
    info = {"symbol": sym, "flow_minutes": int(fm.height)}
    if fm.height < 288 * 5:
        return pl.DataFrame(), info | {"skip": "too little flow"}
    b = D.jump_bins(fm["minute"].to_numpy(), fm["close"].to_numpy(), sym)
    if btc is not None:
        b = b.join(btc, on="bin_ms", how="left").with_columns(pl.col("btc_ok").fill_null(False), pl.col("btc_el").fill_null(False))
    bm = b["bin_ms"].to_numpy().astype(np.int64)
    bmin = bm // C.MIN
    y = b["y"].to_numpy() if outcome else np.zeros(len(b))
    lf, ls, mu = b["lf"].to_numpy(), b["ls"].to_numpy(), b["mu"].to_numpy()
    valid = b["z_ok"].to_numpy() & np.isfinite(lf) & np.isfinite(ls) & np.isfinite(mu) & (mu > 0)
    eps = D.episodes(cl_min)
    excl = np.zeros(len(b), bool)
    for a, e in eps:
        excl |= (bmin >= a) & (bmin <= e + C.EXCL_MIN)
    part = C.part_of(bm)
    base = np.full(len(b), np.nan)
    base_btc = np.full(len(b), np.nan)
    btc_ok = b["btc_ok"].to_numpy() if btc is not None else np.zeros(len(b), bool)
    btc_el = b["btc_el"].to_numpy() if btc is not None else np.zeros(len(b), bool)
    for p in C.PARTS:
        inp = part == p
        v = valid & inp
        if v.sum() < 288:
            continue
        cell = _cells(lf, ls, v)
        if outcome:
            for k in range(9):
                m = v & (cell == k) & ~excl
                base[inp & (cell == k)] = (y[m].sum() + 0.5) / (m.sum() + 1)
            vb = v & btc_ok
            if vb.sum() >= 288:
                for k in range(9):
                    for e_ in (False, True):
                        sel = (cell == k) & (btc_el == e_)
                        m = vb & sel & ~excl
                        base_btc[inp & sel & btc_ok] = (y[m].sum() + 0.5) / (m.sum() + 1)
    rows = []
    for a, e in eps:
        tpart = C.part_of(np.array([e * C.MIN]))[0]
        if not tpart:
            continue
        w = (bmin >= e + 1 + C.WIN[0]) & (bmin <= e + C.WIN[1]) & valid
        wb = w & btc_ok
        wbv = wb & np.isfinite(base_btc)
        wv = w & np.isfinite(base)
        rows.append({"symbol": sym, "part": tpart, "start_min": a, "end_min": e, "day": (e * C.MIN) // C.DAY, "n_min": e - a + 1,
                     "n_bins": int(w.sum()), "mu_sum": float(mu[w].sum()),
                     "obs": float(y[wv].sum()) if outcome else None, "exp": float(base[wv].sum()) if outcome else None,
                     "n_bins_btc": int(wb.sum()), "mu_sum_btc": float(mu[wb].sum()),
                     "obs_btc": float(y[wbv].sum()) if outcome else None, "exp_btc": float(base_btc[wbv].sum()) if outcome else None,
                     "btc_el_share": float(btc_el[wb].mean()) if wb.sum() else None})
    info |= {"valid_bins": int(valid.sum()), "episodes": len(eps), "valid_bins_by_part": {p: int((valid & (part == p)).sum()) for p in C.PARTS},
             "turnover": float(fm["notional"].mean())}
    return pl.DataFrame(rows) if rows else pl.DataFrame(), info


def all_events(symbols: list[str], outcome: bool = True, with_btc: bool = True) -> tuple[pl.DataFrame, list[dict]]:
    cl = D.clusters()
    btc = D.btc_proxy_state() if with_btc else None
    ev, infos = [], []
    for i, s in enumerate(symbols):
        cm = cl.filter(pl.col("symbol") == s)["minute"].to_numpy()
        if len(cm) == 0:
            infos.append({"symbol": s, "episodes": 0})
            continue
        e, info = symbol_events(s, cm, btc, outcome)
        infos.append(info)
        if e.height:
            ev.append(e)
        if i % 20 == 0:
            C.log("np events", i, s, e.height)
    return (pl.concat(ev, how="vertical_relaxed") if ev else pl.DataFrame()), infos


def non_pool(symbols: list[str]) -> list[str]:
    return [s for s in symbols if s not in G.POOL]


def eligible(ev: pl.DataFrame, part: str, col_bins: str = "n_bins") -> pl.DataFrame:
    """Events of symbols with >= MIN_EPISODES events (with >= 1 valid window bin) in the part."""
    q = ev.filter((pl.col("part") == part) & (pl.col(col_bins) > 0))
    ok = q.group_by("symbol").len().filter(pl.col("len") >= C.MIN_EPISODES)["symbol"]
    return q.filter(pl.col("symbol").is_in(ok))


def rr_stats(q: pl.DataFrame, obs: str = "obs", exp: str = "exp", contra: float = C.NP_CONTRA_MARGIN) -> dict:
    """RR = sum obs / sum exp; UTC-day cluster bootstrap (5th / 95th percentiles), p = P*(RR <= 1); delta-method companion."""
    if q.height == 0 or q[exp].sum() <= 0:
        return {"rr": None, "pass": False, "fail": False, "p": 1.0, "events": 0}
    d = q.group_by("day").agg(pl.col(obs).sum().alias("a"), pl.col(exp).sum().alias("b")).sort("day")
    a, b = d["a"].to_numpy().astype(float), d["b"].to_numpy().astype(float)
    rr = float(a.sum() / b.sum())
    dr = C.boot_ratio_days(a, b)
    lb, ub = C.q05_q95(dr)
    an = C.delta_ratio(a, b, 1.0)
    per = (q.group_by("symbol").agg(pl.col(obs).sum().alias("o"), pl.col(exp).sum().alias("x"), pl.len().alias("n")))
    eq = float(np.mean(np.where(per["x"].to_numpy() > 0, per["o"].to_numpy() / per["x"].to_numpy(), np.nan)))
    return {"rr": rr, "lb95": lb, "ub95": ub, "p": C.p_le(dr, 1.0), "p_lt_contra": C.p_ge(dr, contra), "analytic": an,
            "events": int(q.height), "symbols": int(q["symbol"].n_unique()), "days": int(len(d)), "obs": float(a.sum()), "exp": float(b.sum()),
            "coin_equal_weight_rr": eq, "pass": bool(lb is not None and lb > 1.0), "fail": bool(ub is not None and ub < contra)}
