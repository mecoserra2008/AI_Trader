"""REP-WS05-10-TF: does a TradFi perp's own R-FLOW-2 liquidation cluster raise its own 5m jump hazard over the next hour?

FROZEN CODE (LIQGATE, src/ai_trader/research/liqgate/, frozen at a85cc69): its derived files (flow1m_slim, liq_prints,
clusters: 11-08 .. 12-28, AS_OF 2026-12-29 00:00 UTC), its episode / window / matched-cell event code (np_.symbol_events)
and its pooled ratio with the UTC-day cluster bootstrap and delta-method companion (np_.rr_stats). Parts are LIQGATE's:
A = 2026-11-08 .. 11-30, B = 2026-12-01 .. 12-28.

Two arms, both registered:
  frozen     np_.symbol_events(outcome=True, btc=None) on the TradFi symbols: WS05's matched cell = terciles of log f (the
             intraday periodicity factor) x log sigma (spot bipower) per symbol and part, cell rate (sum y + 0.5) / (n + 1).
  session    the same events and windows; the cells are further split by the bin's US session class (us_cash, extended,
             closed = closed weekday + weekend; tfrisk's 2026 NYSE tables), because TradFi jumps and TradFi liquidations
             both cluster at the opens. With 27 cells per symbol-part the WS05 pseudo-count (+0.5) would swamp small cells
             (LIQGATE's post hoc), so the cell rate is (sum y + r_sp) / (n + 1), r_sp = the symbol-part's own jump rate
             over its valid non-excluded bins (the pseudo-count of LIQGATE's corrected later read -BTC2-L).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from . import common as C

SESS_CODE = {"us_cash": 0, "extended": 1, "closed_weekday": 2, "weekend": 2}


def tf_cluster_symbols() -> list[str]:
    from ai_trader.research.liqgate import data as LD

    cl = set(LD.clusters()["symbol"].unique().to_list())
    return [s for s in C.TF_ALL if s in cl]


def frozen_events(symbols: list[str], outcome: bool = True) -> tuple[pl.DataFrame, list[dict]]:
    from ai_trader.research.liqgate import np_ as LN

    return LN.all_events(symbols, outcome=outcome, with_btc=False)


def sess_code(bin_ms: np.ndarray) -> np.ndarray:
    lab = C.session_of(np.asarray(bin_ms, np.int64))
    return np.array([SESS_CODE[x] for x in lab], dtype=np.int64) if len(lab) else np.zeros(0, np.int64)


def symbol_events_session(sym: str, cl_min: np.ndarray, outcome: bool = True) -> pl.DataFrame:
    """np_.symbol_events with session-split cells and the symbol-part-centred pseudo-count (see module docstring)."""
    from ai_trader.research.liqgate import common as LC
    from ai_trader.research.liqgate import data as LD
    from ai_trader.research.liqgate import np_ as LN

    fm = LD.flow_minutes(sym)
    if fm.height < 288 * 5:
        return pl.DataFrame()
    b = LD.jump_bins(fm["minute"].to_numpy(), fm["close"].to_numpy(), sym)
    bm = b["bin_ms"].to_numpy().astype(np.int64)
    bmin = bm // LC.MIN
    y = b["y"].to_numpy() if outcome else np.zeros(len(b))
    lf, ls, mu = b["lf"].to_numpy(), b["ls"].to_numpy(), b["mu"].to_numpy()
    valid = b["z_ok"].to_numpy() & np.isfinite(lf) & np.isfinite(ls) & np.isfinite(mu) & (mu > 0)
    sc = sess_code(bm)
    eps = LD.episodes(cl_min)
    excl = np.zeros(len(b), bool)
    for a, e in eps:
        excl |= (bmin >= a) & (bmin <= e + LC.EXCL_MIN)
    part = LC.part_of(bm)
    base = np.full(len(b), np.nan)
    ncell = np.full(len(b), np.nan)
    for p in LC.PARTS:
        inp = part == p
        v = valid & inp
        if v.sum() < 288:
            continue
        cell = LN._cells(lf, ls, v) * 3 + sc
        m0 = v & ~excl
        r_sp = y[m0].sum() / max(m0.sum(), 1)
        for k in range(27):
            m = v & (cell == k) & ~excl
            base[inp & (cell == k)] = (y[m].sum() + r_sp) / (m.sum() + 1)
            ncell[inp & (cell == k)] = m.sum()
    rows = []
    for a, e in eps:
        tp = LC.part_of(np.array([e * LC.MIN]))[0]
        if not tp:
            continue
        w = (bmin >= e + 1 + LC.WIN[0]) & (bmin <= e + LC.WIN[1]) & valid
        wv = w & np.isfinite(base)
        rows.append({"symbol": sym, "part": tp, "start_min": a, "end_min": e, "day": (e * LC.MIN) // LC.DAY, "n_bins": int(w.sum()),
                     "mu_sum": float(mu[w].sum()), "obs": float(y[wv].sum()) if outcome else None,
                     "exp": float(base[wv].sum()) if outcome else None,
                     "min_cell_n": float(np.nanmin(ncell[wv])) if wv.any() else None,
                     "cash_share": float((sc[w] == 0).mean()) if w.any() else None})
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def session_events(symbols: list[str], outcome: bool = True) -> pl.DataFrame:
    from ai_trader.research.liqgate import data as LD

    cl = LD.clusters()
    ev = []
    for s in symbols:
        cm = cl.filter(pl.col("symbol") == s)["minute"].to_numpy()
        if len(cm) == 0:
            continue
        e = symbol_events_session(s, cm, outcome)
        if e.height:
            ev.append(e)
    return pl.concat(ev, how="vertical_relaxed") if ev else pl.DataFrame()


def part_rule(fz: dict, ss: dict, gate_ok: bool) -> tuple[bool, bool]:
    """A part passes iff the gate holds and both arms have lb95 > 1 with bootstrap p < 0.05; it fails iff the gate holds
    and either arm has ub95 < 1.25 (any excess immaterial: LIQGATE's NP contradiction margin)."""
    if not gate_ok:
        return False, False
    ok = all(r.get("lb95") is not None and r["lb95"] > 1.0 and r.get("p", 1.0) < 0.05 for r in (fz, ss))
    bad = any(r.get("ub95") is not None and r["ub95"] < 1.25 for r in (fz, ss))
    return bool(ok), bool(bad and not ok)
