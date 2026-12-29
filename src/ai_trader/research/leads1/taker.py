"""H-LEADS1-TK1L: later read of taker-flow continuation on Bybit's own flow (block LEADS1, registered 390f270).

TAKER(d) = sum buy_notional / sum (buy + sell notional) - 0.5 over the minutes of days d-7 .. d-1 (flow_1m, linear);
y(d) = [ln c(d+7) - ln c(d)] / (sigma sqrt 7), c(t) = the close of the last minute candle ending at or before t (within
10 minutes); sigma = sqrt EWMA (lambda 0.94, >= 20 returns) of squared daily log returns through d. Daily Spearman IC
(>= 20 eligible names), mean with a Newey-West SE (lag 14), normal p, one-sided H1 > 0. Decision days 2027-01-05 ..
2027-07-04; read on or after 2027-07-19 (read_later refuses earlier or with < 120 valid days).

Nothing here is computed on data before the read window: the module only builds daily aggregates (cached under
data/research/leads1/taker_daily/) and, at the read, the statistic. D-LEADS1-0 checks the day reader against
Lake.read_asof on existing partitions (values only, no statistic).
"""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats

from ai_trader.research.leads1 import common as L

DAYS = (date(2027, 1, 5), date(2027, 7, 4))
EXCLUDE = {"PAXGUSDT", "XAUTUSDT"}
MIN_COVER = 0.5
MIN_NOTIONAL = 5e6
MIN_NAMES = 20
MIN_DAYS = 120
NW_LAG = 14
LAM = 0.94
CLOSE_TOL_MS = 10 * 60_000
COLS = ["symbol", "event_ts", "close", "buy_notional", "sell_notional", "known_ts"]


def day_lake(day: date, category: str = "linear"):
    """A Lake whose read_asof scans one flow_1m day partition only (same per-key point-in-time pick)."""
    from ai_trader.storage.lake import Lake

    class _DayLake(Lake):
        def _glob(self, table: str) -> str:
            return (self.root / table / "venue=bybit" / f"category={category}" / f"date={day.isoformat()}").as_posix() + "/*.parquet"

        def has_data(self, table: str) -> bool:
            d = self.root / table / "venue=bybit" / f"category={category}" / f"date={day.isoformat()}"
            return d.is_dir() and any(d.glob("*.parquet"))

    return _DayLake()


def daily_agg(m: pl.DataFrame, day: date) -> pl.DataFrame:
    """Per symbol: minutes present, sum buy / sell notional, and the end-of-day close (last candle ending within 10
    minutes of the next 00:00)."""
    if m.height == 0:
        return pl.DataFrame(schema={"symbol": pl.Utf8, "day": pl.Date, "minutes": pl.Int64, "buy": pl.Float64, "sell": pl.Float64, "close": pl.Float64})
    end_ms = int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp() * 1000) + 86_400_000
    m = m.with_columns((pl.col("event_ts").dt.epoch("ms") + 60_000).alias("end_ms"))
    agg = m.group_by("symbol").agg(pl.len().alias("minutes"), pl.col("buy_notional").cast(pl.Float64).sum().alias("buy"),
                                   pl.col("sell_notional").cast(pl.Float64).sum().alias("sell"))
    last = (m.filter((pl.col("end_ms") <= end_ms) & (pl.col("end_ms") >= end_ms - CLOSE_TOL_MS) & pl.col("close").is_not_null())
             .sort("end_ms").group_by("symbol").agg(pl.col("close").last().cast(pl.Float64)))
    return agg.join(last, on="symbol", how="left").with_columns(pl.lit(day).alias("day"))


def build_day(day: date, as_of: datetime) -> pl.DataFrame:
    lk = day_lake(day)
    m = lk.read_asof("flow_1m", as_of, filters={"venue": "bybit", "category": "linear"}, columns=COLS)
    return daily_agg(m, day)


def crypto_symbols(as_of: datetime) -> set[str]:
    from ai_trader.storage.lake import Lake

    ins = Lake().read_asof("instruments", as_of, filters={"venue": "bybit"}, columns=["symbol", "category", "symbol_type", "event_ts", "known_ts"])
    ins = ins.filter(pl.col("category") == "linear").sort("event_ts").group_by("symbol").agg(pl.col("symbol_type").last())
    return {s for s, t in zip(ins["symbol"], ins["symbol_type"]) if (t is None or t == "") and s.endswith("USDT")} - EXCLUDE


def panel(daily: pd.DataFrame, crypto: dict[date, set[str]] | set[str]) -> pd.DataFrame:
    """Decision-day panel from daily aggregates (columns symbol, day, minutes, buy, sell, close). One row per (d, symbol)
    with TAKER, coverage, mean notional, y, MOM7, LOWVOL and eligibility."""
    w = {k: daily.pivot(index="day", columns="symbol", values=k) for k in ("minutes", "buy", "sell", "close")}
    days = pd.date_range(min(w["close"].index), max(w["close"].index), freq="D").date
    for k in w:
        w[k] = w[k].reindex(days)
    close = w["close"]
    lr = np.log(close).diff()
    v = lr.pow(2)
    ew = v.copy() * np.nan
    cnt = lr.notna().cumsum()
    state = pd.Series(np.nan, index=close.columns)
    for i, d in enumerate(days):
        x = v.loc[d]
        state = np.where(np.isnan(state), x, np.where(np.isnan(x), state, LAM * state + (1 - LAM) * x))
        state = pd.Series(state, index=close.columns)
        ew.loc[d] = state.where(cnt.loc[d] >= 20)
    rows = []
    for i in range(7, len(days) - 7):
        d = days[i]                       # decision at d 00:00: c(d) = close of day d-1, c(d+7) = close of day d+6
        prev = days[i - 7:i]
        bs, ss, mins = w["buy"].loc[prev].sum(min_count=1), w["sell"].loc[prev].sum(min_count=1), w["minutes"].loc[prev].sum(min_count=1)
        c0, c7, cm7 = close.loc[days[i - 1]], close.loc[days[i + 6]], close.loc[days[i - 8]] if i >= 8 else close.loc[days[i - 1]] * np.nan
        sig = np.sqrt(ew.loc[days[i - 1]])
        cs = crypto.get(d, set()) if isinstance(crypto, dict) else crypto
        f = pd.DataFrame({"symbol": close.columns, "taker": (bs / (bs + ss) - 0.5).to_numpy(), "cover": (mins / (7 * 1440)).to_numpy(),
                          "notional": ((bs + ss) / 7).to_numpy(), "y": (np.log(c7 / c0) / (sig * math.sqrt(7))).to_numpy(),
                          "mom7": np.log(c0 / cm7).to_numpy(), "lowvol": (-np.log(sig)).to_numpy()})
        f["day"] = d
        f["elig"] = (f["symbol"].isin(cs) & (f["cover"] >= MIN_COVER) & (f["notional"] >= MIN_NOTIONAL) & np.isfinite(f["y"])
                     & np.isfinite(f["taker"]))
        rows.append(f)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def nw_mean(x: np.ndarray, lag: int = NW_LAG) -> tuple[float, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    m = float(x.mean())
    e = x - m
    s = float(e @ e) / n
    for k in range(1, min(lag, n - 1) + 1):
        s += 2 * (1 - k / (lag + 1)) * float(e[k:] @ e[:-k]) / n
    return m, math.sqrt(max(s, 0) / n)


def ic_test(P: pd.DataFrame) -> dict:
    ics, ns = [], []
    for _d, g in P[P["elig"]].groupby("day"):
        if len(g) < MIN_NAMES:
            continue
        ics.append(stats.spearmanr(g["taker"], g["y"]).statistic)
        ns.append(len(g))
    ics = np.array(ics)
    if len(ics) < 3:
        return {"days": int(len(ics)), "mean_ic": None, "t": None, "p_gt": None, "p_lt": None}
    m, se = nw_mean(ics)
    t = m / se if se > 0 else float("nan")
    return {"days": int(len(ics)), "mean_ic": m, "se_nw": se, "t": t, "p_gt": float(stats.norm.sf(t)), "p_lt": float(stats.norm.cdf(t)),
            "median_names": float(np.median(ns))}


def fm_info(P: pd.DataFrame) -> dict:
    """Information: daily FM slope of y on rank-z(TAKER) with rank-z MOM7 and LOWVOL (as XSPIT, without S_IX)."""
    b = []
    for _d, g in P[P["elig"]].dropna(subset=["mom7", "lowvol"]).groupby("day"):
        if len(g) < MIN_NAMES:
            continue
        Z = np.column_stack([np.ones(len(g))] + [stats.zscore(g[c].rank().to_numpy()) for c in ("taker", "mom7", "lowvol")])
        y = g["y"].clip(g["y"].quantile(0.01), g["y"].quantile(0.99)).to_numpy()
        y = y - y.mean()
        b.append(np.linalg.lstsq(Z, y, rcond=None)[0][1])
    if len(b) < 3:
        return {"days": len(b)}
    m, se = nw_mean(np.array(b))
    return {"days": len(b), "mean_slope": m, "t": m / se if se > 0 else None}


def read_later(as_of: datetime | None = None, today: date | None = None) -> dict:
    """H-LEADS1-TK1L: one read on or after 2027-07-19."""
    L.refuse_before("H-LEADS1-TK1L", today)
    as_of = as_of or datetime.now(timezone.utc)
    first = DAYS[0] - timedelta(days=40)
    last = DAYS[1] + timedelta(days=7)
    parts = []
    d = first
    while d <= last:
        p = L.OUT / "taker_daily" / f"{d.isoformat()}.parquet"
        if p.exists():
            parts.append(pl.read_parquet(p))
        else:
            x = build_day(d, as_of)
            if x.height:
                x.write_parquet(L.guard(p))
                parts.append(x)
        d += timedelta(days=1)
    daily = pl.concat(parts).to_pandas()
    crypto = crypto_symbols(as_of)
    P = panel(daily, crypto)
    P = P[(P["day"] >= DAYS[0]) & (P["day"] <= DAYS[1])]
    r = ic_test(P)
    if r["days"] < MIN_DAYS:
        raise SystemExit(f"only {r['days']} valid decision days; the read needs {MIN_DAYS}")
    return {"id": "H-LEADS1-TK1L", "segment": "clean_holdout", "verdict": L.seg_verdict(r["mean_ic"], r["p_gt"], r["p_lt"], sign=1),
            "ic": r, "fm_info": fm_info(P)}


def pit_check(days: tuple[date, ...] = (date(2026, 12, 10), date(2026, 12, 20)), n: int = 12, seed: int = 20261229) -> dict:
    """D-LEADS1-0 (vi): the day reader's minute values equal the whole-table Lake.read_asof at a stamp after the minute."""
    import random

    from ai_trader.storage.lake import Lake

    rng = random.Random(seed)
    full = Lake()
    rows = []
    for day in days:
        stamp = datetime(day.year, day.month, day.day, tzinfo=timezone.utc) + timedelta(days=2)
        m = day_lake(day).read_asof("flow_1m", stamp, filters={"venue": "bybit", "category": "linear"}, columns=COLS)
        for i in rng.sample(range(m.height), n // len(days)):
            r = m.row(i, named=True)
            ev = r["event_ts"]
            x = full.read_asof("flow_1m", stamp, symbols=[r["symbol"]], start=ev, end=ev + timedelta(seconds=1),
                               filters={"venue": "bybit", "category": "linear"}, columns=COLS)
            ok = x.height == 1
            rows.append({"symbol": r["symbol"], "event_ts": str(ev), "buy": r["buy_notional"], "full_buy": x["buy_notional"][0] if ok else None,
                         "close": r["close"], "full_close": x["close"][0] if ok else None, "known_le_stamp": bool(r["known_ts"] <= stamp),
                         "equal": bool(ok and x["buy_notional"][0] == r["buy_notional"] and x["close"][0] == r["close"])})
    return {"rows": rows, "pass": all(r["equal"] and r["known_le_stamp"] for r in rows)}
