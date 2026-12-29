"""TFRISK panels (frozen at the premise commit). Read-only: lake bars / flow_1m / liquidations, data/live/gates_cache.

Data cut: bars and minutes with event_ts < 2026-12-29 00:00 UTC, known at 2026-12-29 01:00 UTC."""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from . import common as C
from .dchecks import burn_days_for, house_sigma_series, lake_bars

END = C.ms(2026, 12, 29)
READ_AS_OF = C.ms(2026, 12, 29, 1)
IS = (C.ms(2026, 3, 9), C.ms(2026, 7, 1))
HO = (C.ms(2026, 7, 1), END)
# AUD-CORR-TF / AUD-D3-TFPX parts (clean holdout only)
CORR_A = (C.ms(2026, 7, 1), C.ms(2026, 11, 1))
CORR_B = (C.ms(2026, 11, 1), END)
D3_A = (C.ms(2026, 11, 7), C.ms(2026, 12, 1))
D3_B = (C.ms(2026, 12, 1), END)
# fixed lists (IDEATION-10 + settings.yaml:172-178's crypto-equity comment, named before any outcome)
CRYPTO_LINKED = ("MSTRUSDT", "MARAUSDT", "IRENUSDT", "CRCLUSDT", "COINUSDT", "HOODUSDT")       # the spec's list in the lake (RIOT absent)
CRYPTO_LINKED_EXTRA = ("IBITUSDT", "CORZUSDT")                                                # settings.yaml comment; D3 crypto arm only
CORR_CONTROL = ("QQQUSDT", "IWMUSDT", "SMHUSDT", "XAUUSDT", "XAGUSDT")
COMMODITY = ("XAUUSDT", "XAGUSDT", "CLUSDT", "BZUSDT")
LM_THR = 4.3046                                       # gates.LM_THR_5M (lm_threshold(288), alpha 1 % per day)


def bar_session(open_ms: np.ndarray) -> np.ndarray:
    """Session of a 1h bar = session_of(bar midpoint)."""
    return C.session_of(np.asarray(open_ms, np.int64) + 30 * C.MIN)


# ====================================================================================================== AUD-SIG-TFSESS
def tfsess_symbol(sym: str) -> pl.DataFrame:
    """Per 1h LAST bar of `sym` (event_ts < END): r = ln(C / O), sigma = the house 1h stop sigma known at the bar's open
    (robust_bc sig_next of the previous surviving bar, after market_frame's sanity filter and listing burn-in), session."""
    b = lake_bars([sym], "1h", READ_AS_OF).filter(pl.col("event_ts") < C.dt(END)).sort("event_ts")
    if b.height == 0:
        return pl.DataFrame()
    hs = house_sigma_series(b, burn_days_for(b["event_ts"].min().year))
    if hs.height < 2:
        return pl.DataFrame()
    t = hs["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    o, c = hs["open"].to_numpy().astype(float), hs["close"].to_numpy().astype(float)
    sig = np.r_[np.nan, hs["sig_next"].to_numpy().astype(float)[:-1]]
    r = np.log(c / o)
    return pl.DataFrame({"symbol": [sym] * len(t), "ts": t, "r": r, "sig": sig, "session": bar_session(t).astype(str),
                         "day": t // C.DAY})


# ========================================================================================================= AUD-CORR-TF
def corr_symbol(sym: str, btc: pl.DataFrame, origins: np.ndarray) -> pl.DataFrame:
    """rho_live / rho_cash at each daily origin (bars known at the origin: open + 1 h + 2 s <= origin is implied by
    open < origin - 1 h for closed bars; the live cache uses the in-progress bar too, the lake twin uses closed bars)."""
    from .stats import corr_pair

    a = lake_bars([sym], "1h", READ_AS_OF).filter(pl.col("event_ts") < C.dt(END)).select(
        pl.col("event_ts").dt.epoch("ms").alias("ts"), pl.col("close").alias("ca"))
    j = a.join(btc, on="ts").sort("ts")
    ts, ca, cb = j["ts"].to_numpy().astype(np.int64), j["ca"].to_numpy().astype(float), j["cb"].to_numpy().astype(float)
    cash = bar_session(ts) == "us_cash"
    rows = []
    for o in origins:
        # closed bars only: open < origin - 1 h (the bar ending at the origin is known 2 s after it)
        rl, rc, n, nc = corr_pair(ts, ca, cb, cash, int(o) - C.H1, 720 * C.H1)
        rows.append({"symbol": sym, "origin": int(o), "rho_live": rl, "rho_cash": rc, "n": n, "n_cash": nc})
    return pl.DataFrame(rows, schema={"symbol": pl.Utf8, "origin": pl.Int64, "rho_live": pl.Float64, "rho_cash": pl.Float64, "n": pl.Int64, "n_cash": pl.Int64})


def btc_closes() -> pl.DataFrame:
    return lake_bars(["BTCUSDT"], "1h", READ_AS_OF).filter(pl.col("event_ts") < C.dt(END)).select(
        pl.col("event_ts").dt.epoch("ms").alias("ts"), pl.col("close").alias("cb"))


# ========================================================================================================= AUD-D3-TFPX
def flow_minutes(symbols: list[str], lo: int = D3_A[0], hi: int = END) -> pl.DataFrame:
    """flow_1m linear rows of `symbols`, minutes in [lo, hi): minute, close (the collector's last price), valid iff
    book_cov >= 0.85 and close > 0 (the gate's n3 >= 17 of 20 candles, on the book-coverage field flow_1m carries)."""
    con = C.duck("300MB")
    parts = []
    d = lo
    while d < hi:
        day = C.dt(d).strftime("%Y-%m-%d")
        p = C.LAKE / "flow_1m" / "venue=bybit" / "category=linear" / f"date={day}"
        if p.is_dir():
            x = con.execute(f"SELECT symbol, (epoch(event_ts) // 60)::BIGINT AS minute, arg_max(close, known_ts) AS close, "
                            f"arg_max(book_cov, known_ts) AS book_cov FROM read_parquet('{C.q(p)}/*.parquet') "
                            f"WHERE symbol IN (SELECT unnest(?)) AND known_ts <= to_timestamp(?/1000.0) GROUP BY 1, 2",
                            [list(symbols), READ_AS_OF]).fetchnumpy()
            parts.append(pl.DataFrame({k: x[k] for k in ("symbol", "minute", "close", "book_cov")}))
        d += C.DAY
    if not parts:
        return pl.DataFrame()
    m = pl.concat(parts).with_columns(pl.col("symbol").cast(pl.Utf8), pl.col("close").cast(pl.Float64), pl.col("book_cov").cast(pl.Float64))
    return m.with_columns(((pl.col("book_cov") >= 0.85) & (pl.col("close") > 0)).alias("valid")).sort("symbol", "minute")


def session_hour_factor(ts: np.ndarray, r: np.ndarray, shrink: float = 3.0) -> np.ndarray:
    """Per 5m bar: sd factor of its (session class x UTC hour) cell from PAST days only (mean |r| in the cell over the
    previous days relative to the mean |r| over the same days, shrunk to 1 with `shrink` pseudo-days, normalised so the
    mean f^2 over past bars is 1 per day). Cells: 4 session classes x 24 UTC hours."""
    ses = C.session_of(ts + 2 * C.MIN)
    sid = np.searchsorted(np.array(["closed_weekday", "extended", "us_cash", "weekend"]), ses)
    cell = sid * 24 + (ts // C.H1) % 24
    day = ts // C.DAY
    a = np.abs(r)
    ok = np.isfinite(a)
    days = np.unique(day)
    f = np.ones(len(ts))
    S = np.zeros(96)
    N = np.zeros(96)
    tot_s = tot_n = 0.0
    for dd in days:
        idx = np.where(day == dd)[0]
        if tot_n > 0:
            mean_all = tot_s / tot_n
            m = np.where(N > 0, S / np.maximum(N, 1), mean_all)
            w = N / (N + shrink * 288 / 96)
            ratio = (w * m + (1 - w) * mean_all) / mean_all if mean_all > 0 else np.ones(96)
            f[idx] = ratio[cell[idx]]
        okd = idx[ok[idx]]
        np.add.at(S, cell[okd], a[okd])
        np.add.at(N, cell[okd], 1.0)
        tot_s += float(a[okd].sum())
        tot_n += float(len(okd))
    return f


def tradfi_jumps(m1: pl.DataFrame, sym: str) -> pl.DataFrame:
    """5m Lee-Mykland jumps of one TradFi perp: 5m grid of minute closes (a 5m return needs five valid 1m returns, as
    gates.five_minute), x = r / f (session_hour_factor), spot bipower over the previous 288 bars (min share 0.3, the
    flow-series convention), jump iff |x / sigma_bv| > 4.3046."""
    from ai_trader.live import gates as G
    from ai_trader.research.ws05_tails import spot_bv

    d = m1.filter(pl.col("symbol") == sym).sort("minute")
    if d.height < 288 * 5:
        return pl.DataFrame()
    mn = d["minute"].to_numpy().astype(np.int64)
    n3 = np.where(d["valid"].to_numpy(), 20, 0)
    bt, r5 = G.five_minute(mn, d["close"].to_numpy().astype(float), n3, int(mn.max()))
    f = session_hour_factor(bt, r5)
    x = r5 / f
    sig = spot_bv(x, 288, 0.3)
    z = x / sig
    return pl.DataFrame({"symbol": [sym] * len(bt), "bin_ms": bt.astype(np.int64), "r5": r5, "z": z,
                         "ok": np.isfinite(z), "y": np.isfinite(z) & (np.abs(z) > LM_THR)})


def btc_state(lo: int = D3_A[0], hi: int = END) -> pl.DataFrame:
    """BTC's live D3 state per 5m bin (gates.replay through GATEAUD's panel on the gate's own 1m cache and lake
    liquidations): bin_ms, ratio, elevated, ok."""
    from ai_trader.research.gateaud import d3 as GD

    m1 = GD.read_cache(lo - 95 * C.DAY, hi).filter(pl.col("symbol") == "BTCUSDT")
    liq, info = GD.read_liq(lo - 2 * C.DAY, hi, ["BTCUSDT"])
    p = GD.panel(m1, liq, GD.releases_ms(), ["BTCUSDT"])
    p = p.filter((pl.col("bin_ms") >= lo) & (pl.col("bin_ms") < hi))
    return p.select("bin_ms", "ratio", "elevated", "ok").with_columns(pl.col("elevated").fill_null(False))


def cell_how(bin_ms: np.ndarray) -> np.ndarray:
    """(session class x UTC hour of day) cell id of a 5m bin (session of the bin's midpoint). The ideation's hour of
    week is coarsened to hour of day within session class (which already separates weekday / weekend) because a part
    holds only 3-4 weeks: hour-of-week cells would hold 3-4 hours of bins each per symbol."""
    ses = C.session_of(bin_ms + 150_000)
    sid = np.searchsorted(np.array(["closed_weekday", "extended", "us_cash", "weekend"]), ses)
    hod = (bin_ms // C.H1) % 24
    return (sid * 24 + hod).astype(np.int64)


def sym_code(s: np.ndarray) -> np.ndarray:
    _, inv = np.unique(s, return_inverse=True)
    return inv.astype(np.int64)


def math_ok(x) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)
