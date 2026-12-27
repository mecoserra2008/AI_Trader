"""O6FOMC payer measurement (H-O6F-2, D-O6F-2b): aggressor-signed short-dated option vega before FOMC statements vs the
same clock windows on matched days, from the Deribit tick prints (block and combo prints excluded).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.o6fomc.payer
      -> data/research/o6fomc/payer.parquet  one row per (coin, event D, day m, window): imbalances and sums

Window PRE = [m-1 08:00, m + (statement time of D - D 00:00)); POST = [statement-equivalent, +24 h). Expiry filter
exp <= m+9 days 08:00. vega = Black-76 vega (USD per 1.00 vol per coin) at the print's IV, index (forward ~ index), strike, tau.
"""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import polars as pl

from ai_trader.research.o6fomc import events as EV

TICKS = EV.ROOT / "data" / "research" / "deribit_ticks"
TICK0 = date(2024, 11, 21)
LAST_TICK = date(2026, 12, 26)
YR_MS = 365.0 * EV.DAY_MS


def vega_bs(F: np.ndarray, K: np.ndarray, sig: np.ndarray, tau: np.ndarray) -> np.ndarray:
    sig = np.where(np.isfinite(sig) & (sig > 0), sig, np.nan)
    v = sig * np.sqrt(np.maximum(tau, 1e-9))
    d1 = (np.log(F / K) + 0.5 * v * v) / v
    return F * np.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi) * np.sqrt(np.maximum(tau, 1e-9))


def load(coin: str, d0: date, d1: date) -> pl.DataFrame:
    parts = []
    d = d0
    while d <= d1:
        f = TICKS / coin.lower() / f"{d:%Y-%m-%d}.parquet"
        if f.exists():
            parts.append(pl.read_parquet(f, columns=["ts", "exp_ms", "K", "cp", "price", "iv", "index", "side", "amount", "block", "combo"])
                         .filter(~pl.col("block") & ~pl.col("combo")).drop("block", "combo"))
        d += timedelta(days=1)
    return pl.concat(parts) if parts else pl.DataFrame()


def window_stats(t: pl.DataFrame, a: int, b: int, exp_max: int) -> dict:
    """Imbalances over prints with ts in [a, b) and exp_ms <= exp_max."""
    x = t.filter((pl.col("ts") >= a) & (pl.col("ts") < b) & (pl.col("exp_ms") <= exp_max))
    if x.height == 0:
        return {"n": 0}
    F = x["index"].to_numpy()
    K = x["K"].to_numpy()
    sig = x["iv"].to_numpy() / 100.0
    tau = (x["exp_ms"].to_numpy() - x["ts"].to_numpy()) / YR_MS
    vg = vega_bs(F, K, sig, tau) * x["amount"].to_numpy()
    s = x["side"].to_numpy().astype(float)
    ok = np.isfinite(vg)
    vg, s = np.where(ok, vg, 0.0), np.where(ok, s, 0.0)
    put = x["cp"].to_numpy() < 0
    amt = x["amount"].to_numpy()
    big = amt >= np.quantile(amt, 0.95)
    d1 = x["exp_ms"].to_numpy() <= a + 3 * EV.DAY_MS          # nearest expiries (D+1 for PRE windows starting D-1 08:00)
    tot = vg.sum()
    prem = (s * amt * x["price"].to_numpy() * F).sum()
    if tot <= 0:
        return {"n": x.height}
    return {"n": x.height, "vega_tot": float(tot), "I": float((s * vg).sum() / tot), "I_put": float((s * vg * put).sum() / tot),
            "I_call": float((s * vg * ~put).sum() / tot), "I_big": float((s * vg * big).sum() / tot),
            "I_small": float((s * vg * ~big).sum() / tot), "I_near": float((s * vg * d1).sum() / tot),
            "I_far": float((s * vg * ~d1).sum() / tot), "prem_usd": float(prem), "put_share": float((vg * put).sum() / tot)}


def build() -> pl.DataFrame:
    sched, every = EV.schedule()
    rows = []
    for coin in ("BTC", "ETH"):
        for D, stmt in sched:
            if not (TICK0 + timedelta(days=1) <= D <= LAST_TICK - timedelta(days=1)):
                continue
            off = stmt - EV.ms_of(D)                                   # statement time of day (ms)
            for m in [D] + EV.matched_days(D, every):
                if not (TICK0 + timedelta(days=1) <= m <= LAST_TICK - timedelta(days=1)):
                    continue
                t = load(coin, m - timedelta(days=1), m + timedelta(days=1))
                if t.height == 0:
                    continue
                for wname, a, b in (("pre", EV.ms_of(m - timedelta(days=1), 8), EV.ms_of(m) + off),
                                    ("post", EV.ms_of(m) + off, EV.ms_of(m) + off + EV.DAY_MS)):
                    exp_max = EV.ms_of(m + timedelta(days=9), 8)
                    rows.append({"coin": coin, "event": D, "day": m, "is_event": m == D, "window": wname, **window_stats(t, a, b, exp_max)})
                del t
    df = pl.DataFrame(rows, infer_schema_length=None)
    EV.OUT.mkdir(parents=True, exist_ok=True)
    df.write_parquet(EV.OUT / "payer.parquet")
    return df


if __name__ == "__main__":
    print(build().shape)
