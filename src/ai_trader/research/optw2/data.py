"""OPTW2 inputs: perp hourly opens / funding / maker fill flags (OPTW1 Coin), hourly high-frequency realised variance from
Binance USD-M 1m klines, RVX 24h forecasts (hourly origins), Book v1b daily returns.

HF RV of hour k (start ms t): sum of squared 1m log close-to-close returns of the minutes closing in (t, t + 1 h] (the first
uses the previous minute's close); hours with < 50 minutes are rescaled by 60 / n; < 30 minutes -> NaN.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from ai_trader.research.optw2.surface import OUT, ROOT

H_MS, DAY_MS = 3_600_000, 86_400_000
KL = ROOT / "data" / "research" / "relx" / "binance_klines_1m"


def rv_hourly(coin: str) -> tuple[np.ndarray, np.ndarray]:
    f = OUT / f"rv1m_{coin}.parquet"
    if not f.exists():
        parts = []
        for p in sorted((KL / f"{coin}USDT").glob("*.parquet")):
            d = pl.read_parquet(p, columns=["ts", "px_exp", "close"])
            parts.append(d.with_columns((pl.col("close") * (10.0 ** -pl.col("px_exp").cast(pl.Float64))).alias("c")).select("ts", "c"))
        d = pl.concat(parts).sort("ts").unique("ts", keep="last").sort("ts")
        d = d.with_columns(pl.col("c").log().diff().alias("r"), (pl.col("ts").diff() == 60_000).alias("ok"))
        d = d.filter(pl.col("ok")).with_columns(((pl.col("ts") + 60_000 - 1) // H_MS * H_MS).alias("hr"))   # minute closing in (t, t+1h]
        g = d.group_by("hr").agg((pl.col("r") ** 2).sum().alias("rv"), pl.len().alias("n")).sort("hr")
        g = g.with_columns(pl.when(pl.col("n") >= 30).then(pl.col("rv") * pl.max_horizontal(pl.lit(1.0), 60.0 / pl.col("n").cast(pl.Float64)))
                           .otherwise(None).alias("rv"))
        g.select("hr", "rv", "n").write_parquet(f)
    g = pl.read_parquet(f)
    return g["hr"].to_numpy().astype(np.int64), g["rv"].fill_null(float("nan")).to_numpy().astype(float)


class RV:
    def __init__(self, coin: str):
        self.ms, self.rv = rv_hourly(coin)
        self._cs = np.r_[0.0, np.cumsum(np.where(np.isfinite(self.rv), self.rv, 0.0))]
        self._cn = np.r_[0, np.cumsum(np.isfinite(self.rv))]

    def path(self, t0: int, nh: int) -> np.ndarray:
        """RV of hours t0 .. t0 + (nh-1) h (NaN where missing)."""
        want = t0 + np.arange(nh, dtype=np.int64) * H_MS
        j = np.searchsorted(self.ms, want)
        j = np.minimum(j, len(self.ms) - 1)
        return np.where(self.ms[j] == want, self.rv[j], np.nan)

    def trailing_ann(self, t: int, days: int = 30) -> float:
        """Annualised trailing RV over the `days` x 24 hours before t (>= 80 % present, rescaled)."""
        a, b = np.searchsorted(self.ms, [t - days * DAY_MS, t])
        n = self._cn[b] - self._cn[a]
        if n < 0.8 * days * 24:
            return float("nan")
        return float((self._cs[b] - self._cs[a]) * (days * 24 / n) * 365.0 / days)


class Forecast:
    """F24_M2 / F24_M0 (24 h summed hourly RV forecasts, RVX pred_24) at hourly origins."""

    def __init__(self, coin: str):
        import pyarrow.parquet as pq

        t = pq.read_table(ROOT / "data" / "research" / "rvx" / "pred_24.parquet", columns=["sym", "origin", "m_M0", "s2_M0", "m_M2", "s2_M2"],
                          filters=[("sym", "=", f"{coin}USDT")])
        d = pl.from_arrow(t).sort("origin")
        self.o = d["origin"].to_numpy().astype(np.int64)
        self.m2 = np.exp(d["m_M2"].fill_null(float("nan")).to_numpy() + d["s2_M2"].fill_null(float("nan")).to_numpy() / 2)
        self.m0 = np.exp(d["m_M0"].fill_null(float("nan")).to_numpy() + d["s2_M0"].fill_null(float("nan")).to_numpy() / 2)

    def at(self, t: int, which: str = "M2") -> float:
        """Forecast made at origin == t (the decision hour); NaN if absent."""
        j = int(np.searchsorted(self.o, t))
        if j >= len(self.o) or self.o[j] != t:
            return float("nan")
        return float((self.m2 if which == "M2" else self.m0)[j])


def sigma_hat(fc: Forecast, rv: RV, t: int, which: str = "M2") -> float:
    """Registered forecast vol for 30-45 d: sqrt(1/2 x 365 x F24 + 1/2 x RV30)."""
    f = fc.at(t, which)
    r = rv.trailing_ann(t, 30)
    if not (np.isfinite(f) and np.isfinite(r)):
        return float("nan")
    return math.sqrt(0.5 * 365.0 * f + 0.5 * r)


def book_v1b() -> pl.DataFrame:
    import pandas as pd

    d = pd.read_parquet(ROOT / "data" / "research" / "bookv1" / "book_daily_v1b.parquet")
    return pl.DataFrame({"date": [x.date() for x in d.index], "v1b": d["book"].to_numpy()})
