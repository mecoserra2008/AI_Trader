"""MEC-MAE-MARK: the WS16 spec A / spec B trend trades' maximum adverse excursion on the price that triggers the stop.

Trades: trend_sleeves.stream (the live unconstrained stream of both sleeves, walk from WALK_START, no peg check) on the 23
crypto markk coins (= universe L), entries strictly after START, closed by AS_OF_MAE; one row per distinct
(symbol, side, entry_ms, exit_ms) (a trade both sleeves take counts once). Winners: net R > 0 (trend_sleeves.net_r, peg).
MAE over the trade's whole hours [entry_ms, exit_ms): last = 1 - min(lake 1h last low) / E (long) or max high / E - 1
(short), as log excursions ln(E / min low) / ln(max high / E), floored at 0; mark = the same on 1m mark klines (markk) for
the test, or lake 1h mark bars for the October pilot (an hour bar's extreme equals its minutes' extreme). Both are divided
by the stop distance |ln(stop / E)| (stop units). Ratio = MAE_mark / MAE_last on winners with MAE_last >= FLOOR_R.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import polars as pl

from ai_trader.research.markstop import common as C

START = C.utc(2026, 11, 1)
AS_OF_MAE = C.utc(2026, 12, 29, 11, 0)
FLOOR_R = 0.05
THR = 0.95


def trades(as_of: datetime, start: datetime) -> pl.DataFrame:
    from ai_trader.agent import trend_sleeves as TS

    out = TS.stream(as_of, symbols=tuple(C.crypto()), peg=None, start=start)
    rows = []
    for sleeve, v in out.items():
        for t in v["closed"]:
            rows.append({"sleeve": sleeve, "symbol": t["symbol"], "side": int(t["side"]), "entry_ms": int(t["entry_ms"]),
                         "exit_ms": int(t["exit_ms"]), "entry": float(t["entry"]), "stop": float(t["stop"]), "exit": float(t["exit"]),
                         "why": t["why"], "R": float(t["R"])})
    df = pl.DataFrame(rows)
    errs = {k: v["errors"] for k, v in out.items() if v["errors"]}
    d = (df.sort("sleeve").group_by(["symbol", "side", "entry_ms", "exit_ms"], maintain_order=True)
         .agg(pl.col("sleeve").str.join("+"), pl.col("entry").first(), pl.col("stop").first(), pl.col("exit").first(),
              pl.col("why").first(), pl.col("R").first()))
    return d.sort("entry_ms", "symbol"), {"rows": df.height, "distinct": d.height, "errors": errs}


def _ext(ts: np.ndarray, lo: np.ndarray, hi: np.ndarray, a: int, b: int) -> tuple[float, float, int]:
    i, j = np.searchsorted(ts, a), np.searchsorted(ts, b)
    if j <= i:
        return float("nan"), float("nan"), 0
    return float(np.nanmin(lo[i:j])), float(np.nanmax(hi[i:j])), int(j - i)


def mae_table(tr: pl.DataFrame, last_bars: pl.DataFrame, mark_src: str, mark_bars: pl.DataFrame | None = None) -> pl.DataFrame:
    """Per trade: MAE_last and MAE_mark in stop units, with bar coverage counts (mark_src 'markk' or 'lake1h')."""
    rows = []
    for (sym,), g in tr.group_by(["symbol"]):
        lb = last_bars.filter(pl.col("symbol") == sym).sort("event_ts")
        lts = lb["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
        llo, lhi = lb["low"].to_numpy().astype(float), lb["high"].to_numpy().astype(float)
        if mark_src == "markk":
            mk = pl.read_parquet(C.MARKK / f"{sym}.parquet").sort("ts")
            mts = mk["ts"].to_numpy().astype(np.int64)
            mlo, mhi, unit = mk["low"].to_numpy().astype(float), mk["high"].to_numpy().astype(float), C.MIN
        else:
            mb = mark_bars.filter(pl.col("symbol") == sym).sort("event_ts")
            mts = mb["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
            mlo, mhi, unit = mb["low"].to_numpy().astype(float), mb["high"].to_numpy().astype(float), C.H1
        for r in g.iter_rows(named=True):
            a, b = r["entry_ms"], r["exit_ms"]
            l_lo, l_hi, nl = _ext(lts, llo, lhi, a, b)
            m_lo, m_hi, nm = _ext(mts, mlo, mhi, a, b)
            E, sd = r["entry"], r["side"]
            dist = abs(np.log(r["stop"] / E))
            if sd > 0:
                ml_, mm_ = max(0.0, np.log(E / l_lo)), max(0.0, np.log(E / m_lo))
            else:
                ml_, mm_ = max(0.0, np.log(l_hi / E)), max(0.0, np.log(m_hi / E))
            rows.append({**r, "mae_last": ml_ / dist, "mae_mark": mm_ / dist, "n_last_bars": nl, "n_mark_bars": nm,
                         "need_last": int((b - a) // C.H1), "need_mark": int((b - a) // unit)})
    return pl.DataFrame(rows).sort("entry_ms", "symbol")


def eligible(m: pl.DataFrame) -> pl.DataFrame:
    """Winners with complete bars and MAE_last >= FLOOR_R (near-zero denominators excluded, PS-1 d)."""
    return m.filter((pl.col("R") > 0) & (pl.col("n_last_bars") == pl.col("need_last")) & (pl.col("n_mark_bars") == pl.col("need_mark"))
                    & (pl.col("mae_last") >= FLOOR_R)).with_columns((pl.col("mae_mark") / pl.col("mae_last")).alias("ratio"))


def median_test(ratio: np.ndarray, t_ms: np.ndarray, thr: float = THR, B: int = C.B_BOOT, seed: int = C.SEED) -> dict:
    """Median ratio vs thr (H1 median < thr): entry-day cluster bootstrap of the median (registered); analytic companion =
    the share of ratios below thr vs 1/2 with a CR1 day-cluster SE (one-sided z)."""
    x = np.asarray(ratio, float)
    if len(x) < 20:
        return {"n": int(len(x)), "data_short": True}
    g = C.cluster_ids(t_ms)
    ug, inv = np.unique(g, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    xs = x[order]
    st = np.r_[0, np.cumsum(np.bincount(inv, minlength=len(ug)))]
    rng = np.random.default_rng(seed)
    d = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, len(ug), len(ug))
        d[b] = np.median(np.concatenate([xs[st[k]:st[k + 1]] for k in pick]))
    below = (x < thr).astype(float)
    cr = C.cr1_mean(below, g)
    z = (cr["mean"] - 0.5) / cr["se"] if cr["se"] and cr["se"] > 0 else float("nan")
    return {"n": int(len(x)), "days": int(len(ug)), "median": float(np.median(x)), "thr": thr, "lo5": float(np.quantile(d, 0.05)),
            "hi95": float(np.quantile(d, 0.95)), "se_boot": float(np.std(d, ddof=1)), "p_reg": C.p_lt(d, thr), "p_opp": C.p_gt(d, thr),
            "share_below": cr["mean"], "se_share_cr1": cr["se"], "p_analytic": C.norm_sf(z) if np.isfinite(z) else None,
            "p_analytic_opp": C.norm_sf(-z) if np.isfinite(z) else None, "median_log_ratio": float(np.median(np.log(np.maximum(x, 1e-9))))}
