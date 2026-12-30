"""CRYEQ data (frozen at the premise commit). Read-only inputs; see common.py.

Daily (MEC-CRYEQ-STRESS):
  BTC   cotx/raw BTC-USD: UTC-day closes (yfinance; the day d row closes at 00:00 UTC of d + 1, about 4 h after the 16:00 ET
        close in EDT and 5 h in EST: the disclosed proxy for BTC's US-session day). r_B(d) = ln(C_d / C_{d-1}) when d - 1 is
        the previous calendar day's row, else NaN. sd_B(d) = sd (ddof 1) of r_B over d-60 .. d-1 (>= 50 finite).
        stress(d) = r_B(d) < -k sd_B(d), k = 1.5 (arm 2.0).
  ETF   tflong.data.used(rows(sym)) (dividend-adjusted OHLC, NYSE days, holes / bad / stale opens out): r_Q = g + oc = ln(C_d / C_p),
        sigma_Q(d) = sd (ddof 1) of r_Q over the 60 used rows before d (all 60 required). down = r_Q <= -sigma_Q, up = r_Q >= sigma_Q.
  Pairs: every used ETF row d (an NYSE day) with finite sigma_Q, r_B, sd_B; BTC weekend days never pair (no ETF row).
Hourly (MEC-TFPERP-WKBTC): the lake's Bybit LAST 1h closes as of common.AS_OF on an hourly grid; r = ln(c_t / c_{t-1}) on
  consecutive grid hours where both closes exist; zero-volume bars flagged (their return is kept: a stale perp price is part
  of what a weekend position holds).
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import polars as pl

from . import common as C


# ============================================================================ daily
def btc_daily(k: float = C.K_STRESS) -> pl.DataFrame:
    """ds, r_b, sd_b, stress (bool) for every BTC-USD calendar day."""
    d = pl.read_parquet(C.check_read(C.COTX / "BTC-USD.parquet")).select(pl.col("date").dt.strftime("%Y-%m-%d").alias("ds"), pl.col("close").cast(pl.Float64))
    d = d.filter(pl.col("close").is_finite() & (pl.col("close") > 0)).unique("ds", keep="last").sort("ds")
    return crypto_frame(d["ds"].to_list(), d["close"].to_numpy(), k)


def crypto_frame(ds: list[str], close: np.ndarray | None, k: float, r: np.ndarray | None = None) -> pl.DataFrame:
    """From daily closes (or given daily log returns r): r_b on consecutive calendar days, trailing sd, stress flag."""
    n = len(ds)
    dd = np.array([date.fromisoformat(x).toordinal() for x in ds])
    ok = np.r_[False, np.diff(dd) == 1]                 # the previous row is the previous calendar day
    if r is None:
        rr = np.full(n, np.nan)
        idx = np.nonzero(ok)[0]
        rr[idx] = np.log(close[idx] / close[idx - 1])
    else:
        rr = np.asarray(r, float).copy()
        rr[~ok] = np.nan                                # a given return after a missing day spans more than one day
    # trailing sd over the previous W_BTC calendar days (by date, not by row)
    sd = np.full(n, np.nan)
    pos = {int(o): i for i, o in enumerate(dd)}
    for i in range(n):
        lo = dd[i] - C.W_BTC
        idx = [pos[o] for o in range(lo, dd[i]) if o in pos]
        v = rr[idx] if idx else np.array([])
        v = v[np.isfinite(v)]
        if len(v) >= C.W_BTC_MIN:
            sd[i] = float(np.std(v, ddof=1))
    stress = np.isfinite(rr) & np.isfinite(sd) & (rr < -k * sd)
    return pl.DataFrame({"ds": ds, "r_b": rr, "sd_b": sd, "stress": stress})


def eth_daily(k: float = C.K_STRESS) -> pl.DataFrame:
    """BOOKXR's ETH spot UTC-day log returns (arm); its last row (2026-07-31, -0.75: a partial day) and later rows dropped."""
    e = pl.read_parquet(C.check_read(C.ETH_DAILY))
    idx = next(c for c in e.columns if c != "r")
    e = e.select(pl.col(idx).dt.strftime("%Y-%m-%d").alias("ds"), pl.col("r").cast(pl.Float64)).filter(pl.col("ds") < "2026-07-31").sort("ds")
    return crypto_frame(e["ds"].to_list(), None, k, r=e["r"].to_numpy())


def etf_daily(sym: str) -> pl.DataFrame:
    """ds, r_q, sig_q, kind for the ETF's used rows (tflong.data)."""
    from ai_trader.research.tflong import data as TD

    if sym.upper() in C.EXCLUDED:
        raise ValueError(f"{sym} is excluded")
    u = TD.used(TD.rows(sym))
    r = (u["g"] + u["oc"]).to_numpy().astype(float)
    sig = np.full(len(r), np.nan)
    for i in range(C.W_Q, len(r)):
        sig[i] = float(np.std(r[i - C.W_Q:i], ddof=1))
    return pl.DataFrame({"ds": u["ds"].to_list(), "r_q": r, "sig_q": sig, "kind": u["kind"].to_list()})


def pairs(etf: str = C.ETF_PRIMARY, k: float = C.K_STRESS, crypto: str = "BTC") -> pl.DataFrame:
    """One row per usable NYSE day: ds, era, r_b, sd_b, stress, r_q, sig_q, z, down, up."""
    q = etf_daily(etf)
    b = btc_daily(k) if crypto == "BTC" else eth_daily(k)
    j = q.join(b, on="ds", how="inner").filter(pl.col("sig_q").is_finite() & (pl.col("sig_q") > 0) & pl.col("r_b").is_finite() & pl.col("sd_b").is_finite())
    j = j.with_columns((pl.col("r_q") / pl.col("sig_q")).alias("z"))
    j = j.with_columns((pl.col("z") <= -1.0).alias("down"), (pl.col("z") >= 1.0).alias("up"),
                       pl.col("ds").map_elements(C.era_of, return_dtype=pl.Utf8).alias("era"))
    return j.sort("ds")


# ============================================================================ hourly (lake)
def lake_1h(symbols: list[str], start: datetime, as_of: datetime = C.AS_OF) -> pl.DataFrame:
    """symbol, ts (ms, bar open), close, volume: the lake's Bybit LAST 1h bars known at as_of (latest revision)."""
    from ai_trader.storage.lake import Lake

    bad = [s for s in symbols if s in C.EXCLUDED]
    if bad:
        raise ValueError(f"excluded: {bad}")
    b = Lake().read_asof("bars", as_of, symbols=symbols, start=start, filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                         columns=["symbol", "event_ts", "close", "volume"])
    b = b.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ts")).filter(pl.col("close") > 0)
    return b.select("symbol", "ts", pl.col("close").cast(pl.Float64), pl.col("volume").cast(pl.Float64)).unique(["symbol", "ts"], keep="last").sort("symbol", "ts")


def hourly_returns(b: pl.DataFrame, sym: str, t0: int, t1: int) -> dict:
    """Hourly grid [t0, t1): ts, r (NaN unless both grid closes exist), zero_vol flag of the bar that ends the return."""
    x = b.filter((pl.col("symbol") == sym) & (pl.col("ts") >= t0 - C.H1) & (pl.col("ts") < t1))
    ts = np.arange(t0 - C.H1, t1, C.H1, dtype=np.int64)
    cl = np.full(len(ts), np.nan)
    vol = np.full(len(ts), np.nan)
    t = x["ts"].to_numpy().astype(np.int64)
    ok = (t - ts[0]) % C.H1 == 0
    ii = ((t[ok] - ts[0]) // C.H1).astype(np.int64)
    cl[ii] = x["close"].to_numpy()[ok]
    vol[ii] = x["volume"].to_numpy()[ok]
    r = np.full(len(ts), np.nan)
    r[1:] = np.log(cl[1:] / cl[:-1])
    return {"ts": ts[1:], "r": r[1:], "zero_vol": (vol[1:] == 0)}


def wk_panel(perp: str, b: pl.DataFrame, lo: str, hi: str) -> dict:
    """Aligned perp / BTC hourly returns with ET window labels and week keys, bars opening in ET dates [lo, hi)."""
    t0 = int(datetime.fromisoformat(lo).replace(tzinfo=C.NY).astimezone(UTC).timestamp() * 1000)
    t1 = int(datetime.fromisoformat(hi).replace(tzinfo=C.NY).astimezone(UTC).timestamp() * 1000)
    p = hourly_returns(b, perp, t0, t1)
    q = hourly_returns(b, C.BTC, t0, t1)
    m = np.isfinite(p["r"]) & np.isfinite(q["r"])
    ts = p["ts"][m]
    win = np.array([C.window_of(int(t)) for t in ts])
    wk = np.array([C.week_key(int(t)) for t in ts], np.int64)
    eds = np.array([C.et_parts(int(t))[0] for t in ts])
    return {"ts": ts, "y": p["r"][m], "x": q["r"][m], "win": win, "week": wk, "ds": eds, "zero_vol": p["zero_vol"][m]}


# ============================================================================ exact alignment (arm): BTC at 16:00 ET from the lake
def btc_1600et(start: datetime = datetime(2020, 3, 1, tzinfo=UTC)) -> dict:
    """ET date -> BTCUSDT close of the 1h bar that ends at 16:00 ET (opens 15:00 ET), lake Bybit LAST 1h as of AS_OF."""
    b = lake_1h([C.BTC], start)
    out = {}
    for t, c in zip(b["ts"].to_list(), b["close"].to_list(), strict=True):
        ds, h, _ = C.et_parts(int(t))
        if h == 15:
            out[ds] = float(c)
    return out


def pairs_exact(etf: str = C.ETF_PRIMARY, k: float = C.K_STRESS, px: dict | None = None) -> pl.DataFrame:
    """The 16:00 ET alignment arm from 2020-04: BTC's return over the ETF row's own interval (previous used row's 16:00 ET to d's
    16:00 ET); its sd = the trailing 60-calendar-day sd of BTC's 16:00-to-16:00 daily returns x sqrt(calendar days in the interval)."""
    px = px if px is not None else btc_1600et()
    days = sorted(px)
    cal = crypto_frame(days, np.array([px[d] for d in days]), k)
    sd_of = dict(zip(cal["ds"].to_list(), cal["sd_b"].to_list(), strict=True))
    q = etf_daily(etf).filter(pl.col("ds") >= "2020-04-01")
    ds = q["ds"].to_list()
    rb, sdb = np.full(len(ds), np.nan), np.full(len(ds), np.nan)
    for i in range(1, len(ds)):
        a, d = ds[i - 1], ds[i]
        if a in px and d in px and sd_of.get(d) is not None and np.isfinite(sd_of[d]):
            kk = (date.fromisoformat(d) - date.fromisoformat(a)).days
            rb[i] = np.log(px[d] / px[a])
            sdb[i] = sd_of[d] * np.sqrt(kk)
    j = q.with_columns(pl.Series("r_b", rb), pl.Series("sd_b", sdb)).filter(pl.col("sig_q").is_finite() & pl.col("r_b").is_finite() & pl.col("sd_b").is_finite())
    j = j.with_columns((pl.col("r_b") < -k * pl.col("sd_b")).alias("stress"), (pl.col("r_q") / pl.col("sig_q")).alias("z"))
    j = j.with_columns((pl.col("z") <= -1.0).alias("down"), (pl.col("z") >= 1.0).alias("up"),
                       pl.col("ds").map_elements(C.era_of, return_dtype=pl.Utf8).alias("era"))
    return j.sort("ds")


def perp_1600_pairs(perp: str, k: float = C.K_STRESS) -> pl.DataFrame:
    """HO arm: the stock perp's own 16:00 ET closes on NYSE days (lake 1h, bar opening 15:00 ET), r over the previous NYSE day's 16:00
    ET, sigma = sd of the previous 60 such returns (>= 40 required: the perps start 2026-05), paired with BTC-USD's UTC-day stress."""
    from ai_trader.research.tflong import common as TC

    b = lake_1h([perp], datetime(2026, 4, 1, tzinfo=UTC))
    px = {}
    for t, c in zip(b["ts"].to_list(), b["close"].to_list(), strict=True):
        ds, h, _ = C.et_parts(int(t))
        if h == 15 and TC.nyse_day(ds):
            px[ds] = float(c)
    ds = sorted(px)
    r = np.r_[np.nan, np.log(np.array([px[d] for d in ds[1:]]) / np.array([px[d] for d in ds[:-1]]))] if len(ds) > 1 else np.array([])
    sig = np.full(len(r), np.nan)
    for i in range(40, len(r)):
        v = r[max(1, i - 60):i]
        v = v[np.isfinite(v)]
        if len(v) >= 40:
            sig[i] = float(np.std(v, ddof=1))
    q = pl.DataFrame({"ds": ds, "r_q": r, "sig_q": sig})
    bt = btc_daily(k)
    j = q.join(bt, on="ds", how="inner").filter(pl.col("sig_q").is_finite() & pl.col("r_q").is_finite() & pl.col("sd_b").is_finite())
    j = j.with_columns((pl.col("r_q") / pl.col("sig_q")).alias("z"))
    j = j.with_columns((pl.col("z") <= -1.0).alias("down"), (pl.col("z") >= 1.0).alias("up"),
                       pl.col("ds").map_elements(C.era_of, return_dtype=pl.Utf8).alias("era"))
    return j.sort("ds")


def stress_days_by_era(k: float) -> dict:
    """Conditioner counts only: BTC stress days (all calendar days and NYSE-paired days) per era."""
    b = btc_daily(k).with_columns(pl.col("ds").map_elements(C.era_of, return_dtype=pl.Utf8).alias("era"))
    out = {}
    for e in ("E1", "E2", "E3", "GAP", "HO"):
        x = b.filter(pl.col("era") == e)
        out[e] = {"calendar_days": x.height, "stress_calendar": int(x["stress"].sum())}
    return out


def utc_ms(ds: str) -> int:
    return int(datetime.fromisoformat(ds).replace(tzinfo=UTC).timestamp() * 1000)


def et_ms(ds: str) -> int:
    return int(datetime.fromisoformat(ds).replace(tzinfo=C.NY).astimezone(UTC).timestamp() * 1000)


def days_between(a: str, b: str) -> int:
    return (date.fromisoformat(b) - date.fromisoformat(a)).days

