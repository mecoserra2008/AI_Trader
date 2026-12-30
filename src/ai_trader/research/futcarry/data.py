"""FUTCARRY data: the CME continuous daily rows with QA flags, Bybit BTCUSDT closes at exact minutes, Bybit / Deribit funding, and
the daily observation panel of MEC-CMEPERP-CARRY (read only; nothing downloaded, nothing written outside data/research/futcarry).

Observation on CME trade date d: t_d = the settle minute (D-CME-ROLL's identified CT minute) on d; F_d = the yfinance close of
row d (the continuous front month); P_d = the Bybit BTCUSDT LAST close of the bar closing exactly at t_d (1h bars when the minute
is on the hour; 5m bars otherwise and in the minute search); x_d = ln(F_d / P_d).
"""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

from . import common as C


# ============================================================================ CME rows
def cme(path=None) -> pl.DataFrame:
    """Continuous BTC=F rows (date, OHLC, volume) with QA flags; duplicate dates keep the last row."""
    p = C.check_read(path or C.BTC_F)
    d = pl.read_parquet(p, columns=["date", "open", "high", "low", "close", "volume"])
    d = d.with_columns(pl.col("date").dt.date()).unique("date", keep="last").sort("date")
    d = d.with_columns(
        (pl.col("volume").fill_null(0) <= 0).alias("q_zero_vol"),
        ((pl.col("close") > pl.col("high") * (1 + 1e-9)) | (pl.col("close") < pl.col("low") * (1 - 1e-9))).alias("q_close_outside"),
        ((pl.col("close") == pl.col("close").shift(1)) & (pl.col("volume") == pl.col("volume").shift(1))).fill_null(False).alias("q_repeat"),
        (pl.col("volume") == pl.col("volume").shift(1)).fill_null(False).alias("q_same_volume"),
    )
    return d


def raw_rows(path=None) -> int:
    return pl.read_parquet(C.check_read(path or C.BTC_F), columns=["date"]).height


# ============================================================================ lake readers
def _lake():
    from ai_trader.research import port_study as PS
    from ai_trader.storage.lake import Lake

    PS._cap_duckdb()
    return Lake()


def perp_bars(freq: str, lk=None) -> tuple[np.ndarray, np.ndarray]:
    """(close ms, close) of Bybit BTCUSDT LAST bars of freq ('1h' / '5m'), one row per open (last kept), as of AS_OF."""
    lk = lk or _lake()
    step = C.H1 if freq == "1h" else C.M5
    b = lk.bars(C.PERP, freq, C.AS_OF)
    b = b.filter(pl.col("known_ts") <= C.AS_OF) if "known_ts" in b.columns else b
    b = b.select(pl.col("event_ts").dt.epoch("ms").alias("ts"), pl.col("close").cast(pl.Float64)).unique("ts", keep="last").sort("ts")
    return b["ts"].to_numpy().astype(np.int64) + step, b["close"].to_numpy()


def at_times(ce: np.ndarray, px: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Close of the bar closing exactly at each t (NaN if none)."""
    i = np.searchsorted(ce, t)
    ok = np.zeros(len(t), bool)
    if len(ce):
        ic = np.minimum(i, len(ce) - 1)
        ok = (i < len(ce)) & (ce[ic] == t)
    out = np.full(len(t), np.nan)
    out[ok] = px[i[ok]]
    return out


def funding_bybit(lk=None) -> tuple[np.ndarray, np.ndarray]:
    lk = lk or _lake()
    f = lk.read_asof("funding", C.AS_OF, symbols=[C.PERP], filters={"venue": "bybit"})
    f = f.filter(pl.col("known_ts") <= C.AS_OF).select("event_ts", "rate").unique("event_ts", keep="last").sort("event_ts")
    return f["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64), f["rate"].cast(pl.Float64).to_numpy()


def funding_bybit_raw_rows(lk=None) -> int:
    """Rows of the Bybit BTCUSDT funding table before de-duplication (the ideation pilot's count basis)."""
    lk = lk or _lake()
    import duckdb

    g = lk._glob("funding")
    con = duckdb.connect()
    try:
        return int(con.execute(f"select count(*) from read_parquet('{g}', hive_partitioning=true, union_by_name=true) "
                               f"where symbol = '{C.PERP}' and venue = 'bybit'").fetchone()[0])
    finally:
        con.close()


def funding_deribit(lk=None) -> tuple[np.ndarray, np.ndarray]:
    """Deribit BTC-PERPETUAL hourly funding prints (dbtfund.data.funding_1h, frozen) as settlements at event_ts + 1 h."""
    from ai_trader.research.dbtfund import data as DD

    t, v = DD.funding_1h("BTC", as_of=C.AS_OF, lk=lk)
    return t + C.H1, v


# ============================================================================ the observation panel
def panel(hm: tuple[int, int] = (15, 0), freq: str = "1h", cme_df: pl.DataFrame | None = None, bars=None, roll_rule=None,
          drop_ltd: bool = True, drop_last: bool = True, drop_close_outside: bool = False) -> pl.DataFrame:
    """One row per CME trade date: t (settle minute), F, P, x = ln(F / P), the contract id under roll_rule (a function date ->
    expiry date; default: the first last trading day on or after d, i.e. the row on the last trading day belongs to the
    expiring contract), tau to that expiry (16:00 London), the QA flags and a validity flag. Registered (D-CME-ROLL): a row is
    valid iff P is finite, volume > 0, it is not a repeat row, |x| <= 10 %, it is not a CME last trading day (drop_ltd: that
    row's close is the expiring contract's final settlement at 16:00 London, not a 15:00 CT price) and it is not the file's last
    row (drop_last: an intraday snapshot when the file was fetched before the settlement). Rows whose close lies outside
    [low, high] are kept (their high / low are wrong, the close tracks the perp; drop_close_outside is an arm)."""
    from datetime import datetime, time

    d = cme_df if cme_df is not None else cme()
    ce, px = bars if bars is not None else perp_bars(freq)
    dates = d["date"].to_list()
    t = np.array([C.settle_ms(x, hm) for x in dates], dtype=np.int64)
    P = at_times(ce, px, t)
    F = d["close"].to_numpy().astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.log(F / P)
    rule = roll_rule or (lambda z: C.front_expiry(z, strict=False))
    E = [rule(z) for z in dates]
    te = np.array([int(datetime.combine(e, time(16), C.LON).timestamp() * 1000) for e in E], dtype=np.int64)
    out = d.with_columns(pl.Series("t", t), pl.Series("P", P), pl.Series("x", x), pl.Series("E", E),
                         pl.Series("tau", (te - t) / C.DAY))
    ltds = {C.cme_ltd(y, m) for y in range(2017, 2029) for m in range(1, 13)}
    q_ltd = np.array([z in ltds for z in dates])
    q_last = np.zeros(len(dates), bool)
    q_last[-1] = True
    valid = (np.isfinite(P) & ~out["q_zero_vol"].to_numpy() & ~out["q_repeat"].to_numpy()
             & np.isfinite(x) & (np.abs(np.nan_to_num(x, nan=9.0)) <= C.BAD))
    if drop_ltd:
        valid &= ~q_ltd
    if drop_last:
        valid &= ~q_last
    if drop_close_outside:
        valid &= ~out["q_close_outside"].to_numpy()
    return out.with_columns(pl.Series("valid", valid), pl.Series("q_ltd", q_ltd), pl.Series("q_last", q_last),
                            pl.col("date").cast(pl.Utf8).alias("ds"))


def contract_id(E: list[date]) -> np.ndarray:
    return np.array([e.year * 100 + e.month for e in E], dtype=np.int64)
