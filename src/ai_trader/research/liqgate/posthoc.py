"""POST HOC diagnostics (written after the registered results were seen; descriptive, never a verdict).

1. Small-cell pseudo-count in the matched baseline. The registered cell rate is (sum y + 0.5) / (n + 1) (WS05). WS05's
   cells held thousands of 1m bins; LIQGATE's 5m cells per coin and part hold far fewer, and the -NP-BTC arm splits each
   coin-part into 18 cells. Then 0.5 / (n + 1) can exceed the true jump rate (about 0.002-0.005 per 5m bin) and inflate
   the baseline. Diagnostic: the same events with the pseudo-count centred on the coin-part's own rate,
   (sum y + r_cp) / (n + 1), r_cp = the coin-part's jump rate over its valid non-excluded bins; plus the cell sizes.
2. Nothing else is re-specified.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.liqgate.posthoc
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ai_trader.live import gates as G

from . import common as C
from . import data as D
from . import np_


def symbol_events_alt(sym: str, cl_min: np.ndarray, btc: pl.DataFrame) -> pl.DataFrame:
    fm = D.flow_minutes(sym)
    if fm.height < 288 * 5:
        return pl.DataFrame()
    b = D.jump_bins(fm["minute"].to_numpy(), fm["close"].to_numpy(), sym).join(btc, on="bin_ms", how="left").with_columns(
        pl.col("btc_ok").fill_null(False), pl.col("btc_el").fill_null(False))
    bm = b["bin_ms"].to_numpy().astype(np.int64)
    bmin = bm // C.MIN
    y, lf, ls, mu = b["y"].to_numpy(), b["lf"].to_numpy(), b["ls"].to_numpy(), b["mu"].to_numpy()
    valid = b["z_ok"].to_numpy() & np.isfinite(lf) & np.isfinite(ls) & np.isfinite(mu) & (mu > 0)
    eps = D.episodes(cl_min)
    excl = np.zeros(len(b), bool)
    for a, e in eps:
        excl |= (bmin >= a) & (bmin <= e + C.EXCL_MIN)
    part = C.part_of(bm)
    btc_ok, btc_el = b["btc_ok"].to_numpy(), b["btc_el"].to_numpy()
    base, base_b, n_c, n_cb = (np.full(len(b), np.nan) for _ in range(4))
    for p in C.PARTS:
        inp = part == p
        v = valid & inp
        if v.sum() < 288:
            continue
        cell = np_._cells(lf, ls, v)
        m0 = v & ~excl
        r_cp = y[m0].sum() / max(m0.sum(), 1)
        for k in range(9):
            m = v & (cell == k) & ~excl
            base[inp & (cell == k)] = (y[m].sum() + r_cp) / (m.sum() + 1)
            n_c[inp & (cell == k)] = m.sum()
            for e_ in (False, True):
                sel = (cell == k) & (btc_el == e_)
                mm = v & btc_ok & sel & ~excl
                base_b[inp & sel & btc_ok] = (y[mm].sum() + r_cp) / (mm.sum() + 1)
                n_cb[inp & sel & btc_ok] = mm.sum()
    rows = []
    for a, e in eps:
        tp = C.part_of(np.array([e * C.MIN]))[0]
        if not tp:
            continue
        w = (bmin >= e + 1) & (bmin <= e + 60) & valid
        wb = w & btc_ok & np.isfinite(base_b)
        wv = w & np.isfinite(base)
        rows.append({"symbol": sym, "part": tp, "day": (e * C.MIN) // C.DAY, "n_bins": int(w.sum()), "n_bins_btc": int(wb.sum()),
                     "obs": float(y[wv].sum()), "exp": float(base[wv].sum()), "obs_btc": float(y[wb].sum()), "exp_btc": float(base_b[wb].sum()),
                     "min_cell_n": float(np.nanmin(n_c[wv])) if wv.any() else None, "min_cell_n_btc": float(np.nanmin(n_cb[wb])) if wb.any() else None,
                     "med_cell_n_btc": float(np.nanmedian(n_cb[wb])) if wb.any() else None})
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def run() -> dict:
    cl = D.clusters()
    btc = D.btc_proxy_state()
    syms = [s for s in sorted(cl["symbol"].unique().to_list()) if s not in G.POOL]
    ev = []
    for s in syms:
        e = symbol_events_alt(s, cl.filter(pl.col("symbol") == s)["minute"].to_numpy(), btc)
        if e.height:
            ev.append(e)
    ev = pl.concat(ev, how="vertical_relaxed")
    res = {"note": "POST HOC: pseudo-count centred on the coin-part rate; descriptive only"}
    for p in C.PARTS:
        q = np_.eligible(ev, p)
        qb = np_.eligible(ev, p, "n_bins_btc")
        res[p] = {"primary_alt": np_.rr_stats(q), "btc_alt": np_.rr_stats(qb, "obs_btc", "exp_btc"),
                  "btc_cell_n_median_of_window_minimum": float(qb["min_cell_n_btc"].median()),
                  "btc_cell_n_median": float(qb["med_cell_n_btc"].median()),
                  "share_events_btc_min_cell_lt_50": float((qb["min_cell_n_btc"] < 50).mean()),
                  "primary_cell_n_median_of_window_minimum": float(q["min_cell_n"].median())}
        C.log(p, {k: res[p][k].get("rr") if isinstance(res[p][k], dict) else res[p][k] for k in res[p]})
    C.save("posthoc_cells.json", res)
    return res


if __name__ == "__main__":
    run()
