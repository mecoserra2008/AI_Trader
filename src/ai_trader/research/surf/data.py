"""SURF data: daily 08:00 UTC origins with the SVI inputs, HAR regressors and the targets (point in time).

Prices: 1h last-trade closes of the Bybit USDT perpetual (BTCUSDT / ETHUSDT); hours before the first Bybit bar (BTC
2020-03-25, ETH 2021-03-15) use the Deribit perpetual (BTC-PERPETUAL / ETH-PERPETUAL) 1h closes. Hourly log returns are
computed within one venue (the splice hour takes the Deribit return) and r_t is the return of the bar closing at t.
Origin o = 08:00 UTC of day d. Predictors use returns closing at or before o and the deribit_svi rows with known_ts <= o +
60 s (the 08:00 fit of day d, whose prints are all before 08:00). Targets use returns closing in (o, o + h].
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl

H_MS = 3_600_000
D_MS = 86_400_000
AS_OF = datetime(2026, 12, 29, 6, tzinfo=UTC)
CUTOFF = datetime(2026, 7, 1, tzinfo=UTC)
FIT_END = datetime(2024, 1, 1, tzinfo=UTC)
ASSETS = {"BTC": ("BTCUSDT", "BTC-PERPETUAL"), "ETH": ("ETHUSDT", "ETH-PERPETUAL")}
SVI = ["iv_atm_7", "iv_rr25_7", "iv_bf25_7", "iv_atm_30", "iv_rr25_30", "iv_basis_ann_30", "iv_ts_slope_30_7"]


def _ms(s: pl.Series) -> np.ndarray:
    return s.dt.epoch("ms").to_numpy().astype(np.int64)


def hourly(lake, asset: str, as_of: datetime = AS_OF) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(grid of close times in ms, log close (spliced level), 1h log returns r[t] for the bar closing at grid[t])."""
    by, de = ASSETS[asset]
    b = lake.bars(by, "1h", as_of).sort("event_ts")
    d = lake.bars(de, "1h", as_of, venue="deribit").sort("event_ts")
    b = b.filter(pl.col("known_ts") <= as_of)
    d = d.filter(pl.col("known_ts") <= as_of)
    tb, cb = _ms(b["close_ts"]), np.log(b["close"].to_numpy())
    td, cd = _ms(d["close_ts"]), np.log(d["close"].to_numpy())
    t0, t1 = min(tb[0], td[0]), max(tb[-1], td[-1])
    grid = np.arange(t0, t1 + 1, H_MS, dtype=np.int64)

    def ret(ts, lc):
        lv = np.full(len(grid), np.nan)
        lv[((ts - t0) // H_MS).astype(int)] = lc
        # forward-fill over missing hours so a gap's move lands on the first hour after it (none found 2020-2026)
        idx = np.where(np.isfinite(lv), np.arange(len(lv)), -1)
        idx = np.maximum.accumulate(idx)
        ff = np.where(idx >= 0, lv[np.maximum(idx, 0)], np.nan)
        r = np.full(len(grid), np.nan)
        r[1:] = ff[1:] - ff[:-1]
        return r, ff

    rb, _ = ret(tb, cb)
    rd, _ = ret(td, cd)
    first_b = tb[0]
    r = np.where(grid > first_b, rb, rd)
    r[np.abs(r) > 0.5] = np.nan
    lvl = np.concatenate([[0.0], np.nancumsum(r[1:])])
    return grid, lvl, r


def svi_inputs(lake, asset: str, as_of: datetime = AS_OF) -> pl.DataFrame:
    d = lake.read_asof("alt_series", as_of, filters={"source": "deribit_svi", "entity": asset})
    d = d.filter(pl.col("series_id").is_in(SVI)).with_columns(pl.col("event_ts").dt.epoch("ms").alias("o"),
                                                             (pl.col("known_ts").dt.epoch("ms") - pl.col("event_ts").dt.epoch("ms")).alias("lag"))
    assert d["lag"].max() <= 60_000, "deribit_svi known_ts later than event + 60 s"
    return d.pivot(on="series_id", index="o", values="value", aggregate_function="first").sort("o")


def _win(x: np.ndarray, pos: np.ndarray, a: int, b: int, fn) -> np.ndarray:
    """fn over x[pos + a + 1 .. pos + b] (inclusive of b), NaN if any element missing or out of range."""
    out = np.full(len(pos), np.nan)
    for j, p in enumerate(pos):
        lo, hi = p + a + 1, p + b + 1
        if lo < 0 or hi > len(x):
            continue
        seg = x[lo:hi]
        if np.isfinite(seg).all():
            out[j] = fn(seg)
    return out


def origins(lake, asset: str, as_of: datetime = AS_OF) -> pl.DataFrame:
    grid, lvl, r = hourly(lake, asset, as_of)
    sv = svi_inputs(lake, asset, as_of)
    o = sv["o"].to_numpy().astype(np.int64)
    keep = (o >= grid[0]) & (o <= grid[-1])
    sv = sv.filter(pl.Series(keep))
    o = o[keep]
    pos = ((o - grid[0]) // H_MS).astype(int)           # r[pos] is the bar closing at o
    r2 = r ** 2
    neg2 = np.where(r < 0, r2, np.where(np.isfinite(r), 0.0, np.nan))
    pos2 = np.where(r > 0, r2, np.where(np.isfinite(r), 0.0, np.nan))
    cols = {"o": o}
    rvd = [_win(r2, pos, -24 * (k + 1), -24 * k, np.sum) for k in range(30)]   # daily RV of the k-th day back
    RV = np.vstack(rvd)
    cols["rv_d"] = RV[0]
    cols["rv_w"] = np.nanmean(RV[:7], axis=0) * np.where(np.isfinite(RV[:7]).all(axis=0), 1, np.nan)
    cols["rv_m"] = np.nanmean(RV, axis=0) * np.where(np.isfinite(RV).all(axis=0), 1, np.nan)
    for lab, x in (("rsn", neg2), ("rsp", pos2)):
        cols[f"{lab}_d"] = _win(x, pos, -24, 0, np.sum)
        cols[f"{lab}_w"] = _win(x, pos, -168, 0, np.sum) / 7
        cols[f"{lab}_m"] = _win(x, pos, -720, 0, np.sum) / 30
    cols["ret_d_past"] = _win(r, pos, -24, 0, np.sum)       # the 08:00 -> 08:00 return ending at o (GARCH input)
    for h, lab in ((24, "1d"), (168, "7d")):
        cols[f"r_{lab}"] = _win(r, pos, 0, h, np.sum)
        cols[f"rv_{lab}"] = _win(r2, pos, 0, h, np.sum)
        cols[f"rsn_{lab}"] = _win(neg2, pos, 0, h, np.sum)
        cols[f"rsp_{lab}"] = _win(pos2, pos, 0, h, np.sum)
        # running max / min of the log level relative to o, over hourly closes in (o, o + h]
        cols[f"max_{lab}"] = _win(r, pos, 0, h, lambda s: float(np.max(np.cumsum(s))))
        cols[f"min_{lab}"] = _win(r, pos, 0, h, lambda s: float(np.min(np.cumsum(s))))
    df = pl.DataFrame(cols).join(sv, on="o", how="left")
    return df.with_columns(pl.from_epoch("o", time_unit="ms").dt.replace_time_zone("UTC").alias("origin"), pl.lit(asset).alias("asset"))


def segment(o_ms: np.ndarray, h_days: int) -> np.ndarray:
    """'fit' (outcome ends <= 2024-01-01), 'is' (outcome ends <= 2026-07-01 00:00, purged at the cutoff), 'ho' (origin >=
    2026-07-01), '' otherwise (the purged week). 'fit' origins are also 'is'."""
    end = o_ms + h_days * D_MS
    cut = int(CUTOFF.timestamp() * 1000)
    fit = int(FIT_END.timestamp() * 1000)
    seg = np.full(len(o_ms), "", dtype=object)
    seg[end <= cut] = "is"
    seg[o_ms >= cut] = "ho"
    seg[(end <= fit)] = "fit"
    return seg
