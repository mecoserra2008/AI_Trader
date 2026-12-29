"""V1CCOST data access: lake funding settlements and settlement prices for the WS16 stream trades, the per-trade
settlement windows (counts only) and, for erfund, the per-trade funding paid. Point in time at common.AS_OF.

Settlement price P_s: the close of the Bybit MARK 1h bar that closes exactly at s where one exists (the lake holds mark
1h bars from 2026-10-01 / 11-04), else the close of the LAST 1h bar closing exactly at s, else the latest last 1h close
before s ('fallback'), else the entry price ('entry'). The source is counted per settlement.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ai_trader.research.v1ccost import common as C

_LAKE = None


def lake():
    """One Lake per process with DuckDB capped at 450 MB (the governor slot is 800 MB; D-GOV-2)."""
    global _LAKE
    if _LAKE is None:
        from ai_trader.storage.lake import Lake

        _LAKE = Lake()
        try:
            _LAKE.con.execute("SET memory_limit = '450MB'")
            _LAKE.con.execute("SET threads = 1")
        except Exception:  # noqa: BLE001, S110 - a lake without a DuckDB connection attribute keeps its defaults
            pass
    return _LAKE


def funding_table(symbols, as_of=C.AS_OF) -> pl.DataFrame:
    f = lake().read_asof("funding", as_of, symbols=list(symbols), filters={"venue": "bybit"}, columns=["symbol", "event_ts", "rate", "known_ts"])
    return f.with_columns(pl.col("event_ts").dt.epoch("ms").alias("t")).sort(["symbol", "t"])


def bars_1h(symbols, price_type: str, as_of=C.AS_OF, start=None) -> pl.DataFrame:
    b = lake().read_asof("bars", as_of, symbols=list(symbols), start=start, filters={"venue": "bybit", "price_type": price_type, "freq": "1h"},
                         columns=["symbol", "event_ts", "close"])
    return b.with_columns((pl.col("event_ts").dt.epoch("ms") + C.H1).alias("tc")).sort(["symbol", "tc"])


class SymbolFunding:
    """One symbol's settlements (sorted) with their price and price source."""

    def __init__(self, f: pl.DataFrame, mark: pl.DataFrame, last: pl.DataFrame):
        self.t = f["t"].to_numpy().astype(np.int64)
        self.rate = f["rate"].to_numpy().astype(float)
        px = np.full(len(self.t), np.nan)
        src = np.full(len(self.t), "none", dtype=object)
        if mark.height:
            pm, em = C.price_at(self.t, mark["tc"].to_numpy().astype(np.int64), mark["close"].to_numpy().astype(float))
            px[em] = pm[em]
            src[em] = "mark"
        if last.height:
            pl_, el = C.price_at(self.t, last["tc"].to_numpy().astype(np.int64), last["close"].to_numpy().astype(float))
            m = (src == "none") & el
            px[m] = pl_[m]
            src[m] = "last"
            m = (src == "none") & np.isfinite(pl_)
            px[m] = pl_[m]
            src[m] = "fallback"
        self.px, self.src = px, src
        d = np.diff(self.t)
        self.interval_h = np.r_[np.nan, d / C.H1] if len(self.t) else np.zeros(0)


def load_symbols(symbols, as_of=C.AS_OF) -> dict[str, SymbolFunding]:
    """Read one symbol at a time (the all-history 1h last bars of 23 symbols in one DuckDB query exceed the slot)."""
    out = {}
    for s in symbols:
        out[s] = SymbolFunding(funding_table([s], as_of), bars_1h([s], "mark", as_of), bars_1h([s], "last", as_of))
    return out


def windows(trades: pl.DataFrame, by: dict[str, SymbolFunding]) -> pl.DataFrame:
    """Counts per trade (no funding amount): settlements in (entry, window_end], their price sources and intervals, whether a
    settlement sits exactly at the entry or at a stop exit's recorded exit_ms (excluded by the window rule)."""
    rows = []
    for r in trades.iter_rows(named=True):
        sf = by[r["symbol"]]
        end = C.window_end(r["exit_ms"], r["why"])
        a, b = C.settle_slice(sf.t, r["entry_ms"], end)
        src = sf.src[a:b]
        iv = sf.interval_h[a:b]
        rows.append({"n_settle": b - a, "n_mark": int((src == "mark").sum()), "n_last": int((src == "last").sum()), "n_fallback": int((src == "fallback").sum()),
                     "n_entry_px": int((src == "none").sum()), "n_iv8": int((iv == 8).sum()), "n_iv_lt8": int((iv < 8).sum()),
                     "settle_at_entry": bool(np.any(sf.t == r["entry_ms"])),
                     "stop_settle_at_exit": bool(r["why"] == "stop" and np.any(sf.t == r["exit_ms"]))})
    return pl.DataFrame(rows)


def funding_per_trade(trades: pl.DataFrame, by: dict[str, SymbolFunding], c_rt: float = C.C_RT) -> pl.DataFrame:
    """The AUD-ER-FUND statistic per trade: F (share of entry notional paid) and F_R (in R, net_r's denominator). A
    settlement without any price uses the entry price (counted as n_entry_px)."""
    F, FR, FRE = [], [], []
    for r in trades.iter_rows(named=True):
        sf = by[r["symbol"]]
        a, b = C.settle_slice(sf.t, r["entry_ms"], C.window_end(r["exit_ms"], r["why"]))
        px = np.where(np.isfinite(sf.px[a:b]), sf.px[a:b], r["entry"])
        F.append(C.funding_cost_frac(r["side"], sf.rate[a:b], px, r["entry"]))
        FR.append(C.funding_r(r["side"], r["entry"], r["stop"], sf.rate[a:b], px, c_rt))
        FRE.append(C.funding_r(r["side"], r["entry"], r["stop"], sf.rate[a:b], np.full(b - a, r["entry"]), c_rt))
    # F_R_entrypx (reported arm): the same settlements priced at the entry (a constant-notional per-trade term, as H-WS10-4)
    return trades.with_columns(pl.Series("F", F, dtype=pl.Float64), pl.Series("F_R", FR, dtype=pl.Float64), pl.Series("F_R_entrypx", FRE, dtype=pl.Float64))
