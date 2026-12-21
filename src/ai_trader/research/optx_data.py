"""OPTX data: the spliced hourly perp series, funding, daily SVI fits, BTC prints, the v0 cell / RV gate inputs and the TRX
trend signals on 4h / 1d bars (registered block OPTX + 2026-12-21 operational clarifications, commit 3c12936).

Point in time: every lake read is Lake.read_asof(..., AS_OF); an SVI fit is used at t only if known_ts <= t + 60 s; trend
signals are computed on the full history from closed bars and read at the last close before the decision.
Research / paper only. Never SPY / SPYUSDT.
"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "optx"
AS_OF = datetime(2026, 12, 21, 19, 0, tzinfo=UTC)
CUT = date(2026, 7, 1)
FIRST_FRI, LAST_FRI = date(2020, 1, 3), date(2026, 12, 11)
H_MS, DAY_MS = 3_600_000, 86_400_000
COINS = ("BTC", "ETH")
BYBIT = {"BTC": "BTCUSDT", "ETH": "ETHUSDT"}
DERIBIT = {"BTC": "BTC-PERPETUAL", "ETH": "ETH-PERPETUAL"}
SVI_SERIES = [f"iv_{m}_{t}" for t in (7, 30, 90) for m in ("atm", "rr25", "bf25")]


def segment(d: date) -> str:
    return "llm_in_sample" if d < CUT else "clean_holdout"


def ms_of(d: date, hour: int = 8) -> int:
    return int(datetime(d.year, d.month, d.day, hour, tzinfo=UTC).timestamp() * 1000)


def day_of(ms: int) -> date:
    return datetime.fromtimestamp(ms / 1000, UTC).date()


def fridays(start: date = FIRST_FRI, end: date = LAST_FRI) -> list[date]:
    d = start + timedelta(days=(4 - start.weekday()) % 7)
    out = []
    while d <= end:
        out.append(d)
        d += timedelta(days=7)
    return out


def lake():
    from ai_trader.storage.lake import Lake

    return Lake()


def _bars(L, sym: str, venue: str) -> pl.DataFrame:
    if sym.upper().startswith("SPY"):
        raise ValueError("SPY / SPYUSDT is never used")
    b = L.read_asof("bars", AS_OF, symbols=[sym], filters={"venue": venue, "price_type": "last", "freq": "1h"},
                    columns=["event_ts", "open", "high", "low", "close"])
    b = b.sort("event_ts").unique("event_ts", keep="last").sort("event_ts")
    return b.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ms")).drop("event_ts")


def perp_hourly(coin: str, L=None) -> pl.DataFrame:
    """Deribit perpetual 1h until the first Bybit 1h bar, Bybit after (registered splice). Columns ms, open, high, low,
    close, venue."""
    L = L or lake()
    by = _bars(L, BYBIT[coin], "bybit").with_columns(pl.lit("bybit").alias("venue"))
    de = _bars(L, DERIBIT[coin], "deribit").with_columns(pl.lit("deribit").alias("venue"))
    t_split = int(by["ms"].min())
    out = pl.concat([de.filter(pl.col("ms") < t_split), by]).sort("ms")
    return out


def funding(coin: str, t_split: int, L=None) -> tuple[np.ndarray, np.ndarray]:
    """Settlement times (ms) and rates: Deribit perp_funding_1h (paid at event_ts + 1 h) before the splice, Bybit after."""
    L = L or lake()
    a = L.read_asof("alt_series", AS_OF, symbols=[coin], filters={"source": "deribit"}, columns=["series_id", "event_ts", "value"])
    a = a.filter(pl.col("series_id") == "perp_funding_1h").with_columns((pl.col("event_ts").dt.epoch("ms") + H_MS).alias("ms"))
    a = a.filter(pl.col("ms") <= t_split).select("ms", pl.col("value").alias("rate"))
    f = L.read_asof("funding", AS_OF, symbols=[BYBIT[coin]], filters={"venue": "bybit"}, columns=["event_ts", "rate"])
    f = f.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ms")).filter(pl.col("ms") > t_split).select("ms", "rate")
    g = pl.concat([a, f]).sort("ms").unique("ms", keep="last").sort("ms").drop_nulls()
    return g["ms"].to_numpy().astype(np.int64), g["rate"].to_numpy().astype(float)


def svi_fits(coin: str, L=None) -> tuple[np.ndarray, list[dict]]:
    """Daily 08:00 fits: (known_ms sorted, fits) with keys atm_7, rr25_7, bf25_7, ... (decimals) and 'day'."""
    L = L or lake()
    a = L.read_asof("alt_series", AS_OF, symbols=[coin], filters={"source": "deribit_svi"},
                    columns=["series_id", "event_ts", "value", "known_ts"])
    a = a.filter(pl.col("series_id").is_in(SVI_SERIES)).with_columns(pl.col("known_ts").dt.epoch("ms").alias("kms"),
                                                                     pl.col("event_ts").dt.date().alias("day"))
    w = a.pivot(on="series_id", index=["day"], values="value", aggregate_function="last")
    k = a.group_by("day").agg(pl.col("kms").max())
    w = w.join(k, on="day").sort("kms").drop_nulls()
    fits = []
    for r in w.iter_rows(named=True):
        f = {s.replace("iv_", ""): float(r[s]) for s in SVI_SERIES}
        if all(np.isfinite(v) for v in f.values()) and min(f["atm_7"], f["atm_30"], f["atm_90"]) > 0.05:
            f["day"] = r["day"]
            f["kms"] = int(r["kms"])
            fits.append(f)
    return np.array([f["kms"] for f in fits], dtype=np.int64), fits


def fit_at(kms: np.ndarray, fits: list[dict], t_ms: int) -> dict | None:
    """Latest fit with known_ts <= t + 60 s; None if older than 3 days."""
    j = int(np.searchsorted(kms, t_ms + 60_000, side="right")) - 1
    if j < 0 or t_ms - kms[j] > 3 * DAY_MS:
        return None
    return fits[j]


# ====================================================================== BTC prints
def btc_print_entry(entry: date, expiry: date) -> dict | None:
    from ai_trader.research.volx_data import print_entry

    return print_entry(entry, expiry)


def btc_rows(entry: date, expiry: date) -> pl.DataFrame:
    from ai_trader.research.vols_study import option_rows

    return option_rows(entry, expiry)


def btc_leg_volume(entry: date, expiry: date, strike: float, cp: str) -> float:
    """Entry-day traded amount (BTC; hourly aggregates, block / combo prints excluded) of one instrument."""
    from ai_trader.research.vols_study import OPT

    f = OPT / f"btc_{entry:%Y-%m}.parquet"
    if not f.exists():
        return float("nan")
    d0 = datetime(entry.year, entry.month, entry.day, tzinfo=UTC)
    v = (pl.scan_parquet(f).filter((pl.col("expiry") == expiry) & (pl.col("strike") == strike) & (pl.col("cp") == cp)
                                   & (pl.col("hour") >= d0) & (pl.col("hour") < d0 + timedelta(days=1)))
         .select(pl.col("volume").sum()).collect().item())
    return float(v) if v is not None else 0.0


def btc_strike_prints(entry: date, expiry: date, strikes: dict[str, float]) -> dict | None:
    """Prints of given strikes (cp -> K) in the entry 08:00 hour (else 09:00), both legs required."""
    o = btc_rows(entry, expiry)
    if o.height == 0:
        return None
    o = o.with_columns(pl.col("hour").dt.hour().alias("hh"))
    for hh in (8, 9):
        oh = o.filter(pl.col("hh") == hh)
        legs = {}
        for cp, K in strikes.items():
            r = oh.filter((pl.col("strike") == K) & (pl.col("cp") == cp))
            if r.height == 0:
                break
            r = r.row(0, named=True)
            mark = r["last_mark"] * r["last_index"]
            tick = 0.0005 if r["last_mark"] >= 0.005 else 0.0001
            legs[cp] = {"mid": mark, "half": max((r["mad_mark"] or 0.0) * r["last_index"], 0.5 * tick * r["last_index"]),
                        "iv": (r["last_iv"] or float("nan")) / 100.0, "S0": r["last_index"], "hour": hh}
        if len(legs) == len(strikes) and all(np.isfinite(x["iv"]) and x["iv"] > 0 for x in legs.values()):
            return legs
    return None


# ====================================================================== gates and trend signals
def hourly_logret(h: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(ms of bar open, log close-to-close return of that bar) on a complete 1h grid (missing hours NaN)."""
    ms = h["ms"].to_numpy().astype(np.int64)
    c = h["close"].to_numpy().astype(float)
    grid = np.arange(ms[0], ms[-1] + H_MS, H_MS)
    cc = np.full(len(grid), np.nan)
    cc[((ms - ms[0]) // H_MS).astype(int)] = c
    r = np.r_[np.nan, np.diff(np.log(cc))]
    return grid, r


def rv24_at_0800(h: pl.DataFrame) -> dict[date, float]:
    """Annualised 24h RV: sum of squared 1h log returns of the 24 bars closing in (08:00 D-1, 08:00 D] (>= 20 present,
    rescaled)."""
    grid, r = hourly_logret(h)
    out = {}
    close_ms = grid + H_MS
    idx = np.flatnonzero((close_ms // H_MS) % 24 == 8)
    r2 = np.where(np.isfinite(r), r * r, np.nan)
    for i in idx:
        if i < 24:
            continue
        w = r2[i - 23: i + 1]
        n = np.isfinite(w).sum()
        if n >= 20:
            out[day_of(int(close_ms[i]))] = math.sqrt(np.nansum(w) * 24 / n * 365)
    return out


def rv_gate(rv: dict[date, float], d: date) -> bool | None:
    """True if RV(d) < 80th percentile of the trailing 90 daily values (d-90 .. d-1, >= 60 present)."""
    if d not in rv:
        return None
    hist = [rv[d - timedelta(days=k)] for k in range(1, 91) if (d - timedelta(days=k)) in rv]
    if len(hist) < 60:
        return None
    return bool(rv[d] < np.percentile(hist, 80))


def v0_cells_btc(h: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """regimes.label on the BTC hourly series (bar_hours 1): (bar close ms, cell)."""
    from ai_trader.research.frame import enrich_bars
    from ai_trader.research.regimes import label

    f = pl.DataFrame({"event_ts": pl.Series(h["ms"].to_numpy()).cast(pl.Datetime("ms")),
                      "close_ts": pl.Series(h["ms"].to_numpy() + H_MS).cast(pl.Datetime("ms")),
                      "close": h["close"].to_numpy().astype(float)})
    f = enrich_bars(f)
    lab = label(f, bar_hours=1.0)
    return (h["ms"].to_numpy() + H_MS).astype(np.int64), lab["cell"].to_numpy()


def cell_at(cms: np.ndarray, cells: np.ndarray, t_ms: int):
    j = int(np.searchsorted(cms, t_ms, side="right")) - 1
    return cells[j] if j >= 0 else None


def agg_bars(h: pl.DataFrame, tf: str) -> pl.DataFrame:
    """4h (UTC buckets) / 1d (00:00 UTC) OHLC from the hourly series; complete buckets only."""
    step = 4 * H_MS if tf == "4h" else DAY_MS
    need = step // H_MS
    g = (h.with_columns((pl.col("ms") // step * step).alias("ts")).group_by("ts")
         .agg(pl.col("open").sort_by("ms").first(), pl.col("high").max(), pl.col("low").min(), pl.col("close").sort_by("ms").last(),
              pl.len().alias("n"))
         .filter(pl.col("n") >= need).sort("ts"))
    return g.with_columns((pl.col("ts") + step).alias("cts"))


def trend_signals(h: pl.DataFrame, tf: str) -> dict:
    """TRX EW signal (trx_rules.signals 'ew') and TSMOM60 z per bar, keyed by bar close ms (known at the close)."""
    from ai_trader.research import trx_rules as RU

    b = agg_bars(h, tf)
    ts = b["ts"].to_numpy().astype(np.int64)
    o, hi, lo, c = (b[k].to_numpy().astype(float) for k in ("open", "high", "low", "close"))
    s = RU.signals(o, hi, lo, c)
    sig = RU.sigma_hat(ts, o, hi, lo, c)
    lc = np.log(c)
    z60 = np.r_[np.full(60, np.nan), lc[60:] - lc[:-60]] / (sig * np.sqrt(60))
    return {"ts": ts, "cts": b["cts"].to_numpy().astype(np.int64), "o": o, "c": c, "ew": s["ew"], "z": z60, "sig": sig}


def sig_at(tr: dict, t_ms: int, key: str = "ew") -> float:
    """Value at the last bar closed at or before t_ms."""
    j = int(np.searchsorted(tr["cts"], t_ms, side="right")) - 1
    return float(tr[key][j]) if j >= 0 else float("nan")
