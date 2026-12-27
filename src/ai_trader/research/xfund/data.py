"""XFUND data: point-in-time daily panels of both venues' perp prices and funding (read only; nothing downloaded).

Sources (block XFUND, research/hypotheses_pending/XFUND.yaml):
  L40   Bybit linear perp 1h last bars + Bybit funding from the lake (venue bybit), Binance USDM funding from
        data/research/relx/binance_funding and Binance USDM 1m klines from data/research/relx/binance_klines_1m.
  W180  Bybit 15m klines + funding from data/research/altwk/raw (incl. names later delisted), Binance as above.
Per day d (row d = state at 01:00 UTC of day d):
  PBY, PBN  closes at exactly 01:00 (Bybit bar closing at 01:00; Binance 1m kline opening 00:59), NaN if missing
  FBY, FBN  sum of rates settled in (01:00 d, 01:00 d+1]; nBY, nBN the number of settlements
  TURN      Bybit turnover of UTC day d (USD), for the liquidity tier
Hourly (L40 only): b = ln(P_BY / P_BN) at every common hourly close, for the cross-venue basis description.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import polars as pl

from ai_trader.research.payscan import common as C

ROOT = C.ROOT
OUT = ROOT / "data" / "research" / "xfund"
RELX = ROOT / "data" / "research" / "relx"
ALTWK = ROOT / "data" / "research" / "altwk" / "raw"
H, M, DAY = C.H, 60_000, C.DAY
AS_OF = datetime(2026, 12, 27, tzinfo=UTC)
FIRST_DAY = {"L40": date(2021, 1, 1), "W180": date(2024, 12, 1)}
LAST_DAY = date(2026, 11, 29)          # Binance funding ends 2026-11-30 20:00: the last complete (01:00, 01:00] window
L40 = ["1000BONKUSDT", "AAVEUSDT", "ADAUSDT", "ALGOUSDT", "APTUSDT", "ASTERUSDT", "AVAXUSDT", "BCHUSDT", "BNBUSDT", "BTCUSDT",
       "CRVUSDT", "DOGEUSDT", "DOTUSDT", "ENAUSDT", "ETHUSDT", "FILUSDT", "GALAUSDT", "GRAMUSDT", "HBARUSDT", "HYPEUSDT",
       "ICPUSDT", "JUPUSDT", "LDOUSDT", "LINKUSDT", "LTCUSDT", "MONUSDT", "NEARUSDT", "OPUSDT", "SEIUSDT", "SHIB1000USDT",
       "SOLUSDT", "STRKUSDT", "SUIUSDT", "TIAUSDT", "UNIUSDT", "VIRTUALUSDT", "WIFUSDT", "WLFIUSDT", "XLMUSDT", "XRPUSDT"]


def out(name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT / name


def w180() -> list[str]:
    return sorted(p.stem for p in (RELX / "binance_funding").glob("*.parquet") if (ALTWK / "funding" / p.name).is_file()
                  and (ALTWK / "k15" / p.name).is_file() and (RELX / "binance_klines_1m" / p.stem).is_dir())


# ====================================================================== raw loaders
def bn_hourly(sym: str) -> tuple[np.ndarray, np.ndarray]:
    """Binance USDM perp closes at every hour boundary: (close ms, price) from the 1m kline opening at minute 59."""
    ts_l, px_l = [], []
    for f in sorted((RELX / "binance_klines_1m" / sym).glob("*.parquet")):
        d = (pl.scan_parquet(f).select("ts", "px_exp", "close").filter((pl.col("ts") % H) == (H - M)).collect())
        ts_l.append(d["ts"].to_numpy().astype(np.int64) + M)
        px_l.append(d["close"].to_numpy().astype(float) * 10.0 ** (-d["px_exp"].cast(pl.Float64).to_numpy()))
    if not ts_l:
        return np.zeros(0, np.int64), np.zeros(0)
    ts, px = np.concatenate(ts_l), np.concatenate(px_l)
    o = np.argsort(ts, kind="stable")
    ts, px = ts[o], px[o]
    keep = np.r_[ts[1:] != ts[:-1], True]
    return ts[keep], px[keep]


def bn_funding(sym: str) -> tuple[np.ndarray, np.ndarray]:
    d = pl.read_parquet(RELX / "binance_funding" / f"{sym}.parquet", columns=["ts", "rate"]).unique("ts", keep="last").sort("ts")
    return d["ts"].to_numpy().astype(np.int64), d["rate"].to_numpy().astype(float)


def lake_bybit(syms: list[str]) -> tuple[dict, dict]:
    """Bybit linear 1h last bars {sym: (close ms, close, turnover)} and funding {sym: (ts ms, rate)} from the lake, as of AS_OF."""
    from ai_trader.research import port_study as PS
    from ai_trader.storage.lake import Lake

    PS._cap_duckdb()
    lake = Lake()
    bars, fund = {}, {}
    for s in syms:
        b = lake.bars(s, "1h", AS_OF).filter(pl.col("close_ts") <= AS_OF)
        b = b.select(pl.col("event_ts").dt.epoch("ms").alias("ts"), "close", "turnover").unique("ts", keep="last").sort("ts")
        bars[s] = (b["ts"].to_numpy().astype(np.int64) + H, b["close"].to_numpy().astype(float), b["turnover"].to_numpy().astype(float))
    f = lake.read_asof("funding", AS_OF, symbols=syms, filters={"venue": "bybit"}).select("symbol", "event_ts", "rate")
    for s in syms:
        g = f.filter(pl.col("symbol") == s).unique("event_ts", keep="last").sort("event_ts")
        fund[s] = (g["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64), g["rate"].cast(pl.Float64).to_numpy())
    return bars, fund


def altwk_bybit(sym: str) -> tuple[tuple, tuple]:
    """Bybit 15m klines (close ms, close, turnover) and funding (ts, rate) from data/research/altwk/raw."""
    k = pl.read_parquet(ALTWK / "k15" / f"{sym}.parquet", columns=["ts", "close", "turnover"]).unique("ts", keep="last").sort("ts")
    f = pl.read_parquet(ALTWK / "funding" / f"{sym}.parquet", columns=["ts", "rate"]).unique("ts", keep="last").sort("ts")
    return ((k["ts"].to_numpy().astype(np.int64) + 15 * M, k["close"].to_numpy().astype(float), k["turnover"].to_numpy().astype(float)),
            (f["ts"].to_numpy().astype(np.int64), f["rate"].to_numpy().astype(float)))


# ====================================================================== daily assembly (pure)
def at_times(ce: np.ndarray, px: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Close of the bar closing exactly at each t (NaN if none)."""
    i = np.searchsorted(ce, t)
    ok = (i < len(ce)) & (ce[np.minimum(i, max(len(ce) - 1, 0))] == t) if len(ce) else np.zeros(len(t), bool)
    out_ = np.full(len(t), np.nan)
    out_[ok] = px[i[ok]]
    return out_


def window_sum(ft: np.ndarray, fr: np.ndarray, t01: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sum and count of settlements in (t01[d], t01[d] + 1 day] for each d."""
    D = len(t01)
    S, N = np.zeros(D), np.zeros(D, np.int16)
    if len(ft):
        j = np.searchsorted(t01, ft, side="left") - 1          # t01[j] < ft <= t01[j+1]
        m = (j >= 0) & (j < D) & (ft <= t01[np.clip(j, 0, D - 1)] + DAY)
        np.add.at(S, j[m], fr[m])
        np.add.at(N, j[m], 1)
    return S, N


def daily_turnover(ce: np.ndarray, tv: np.ndarray, d0: int, D: int) -> np.ndarray:
    T = np.zeros(D)
    dd = ((ce - 1) // DAY - d0).astype(np.int64)                # bar belongs to the UTC day it closes in
    m = (dd >= 0) & (dd < D)
    np.add.at(T, dd[m], tv[m])
    return T


def build(universe: str) -> dict:
    syms = L40 if universe == "L40" else w180()
    d0 = (FIRST_DAY[universe] - C.EPOCH).days
    d1 = (LAST_DAY - C.EPOCH).days + 1                           # one extra day for the d+1 close
    days = np.arange(d0, d1 + 1)
    D, K = len(days), len(syms)
    t01 = days.astype(np.int64) * DAY + H
    A = {k: np.full((D, K), np.nan) for k in ("PBY", "PBN")}
    A.update({k: np.zeros((D, K)) for k in ("FBY", "FBN", "TURN")})
    A.update({k: np.zeros((D, K), np.int16) for k in ("nBY", "nBN")})
    hourly = {}
    if universe == "L40":
        bars, fund = lake_bybit(syms)
    for k, s in enumerate(syms):
        if universe == "L40":
            (ce, px, tv), (ft, fr) = bars[s], fund[s]
        else:
            (ce, px, tv), (ft, fr) = altwk_bybit(s)
        bt, bp = bn_hourly(s)
        A["PBY"][:, k] = at_times(ce, px, t01)
        A["PBN"][:, k] = at_times(bt, bp, t01)
        A["FBY"][:, k], A["nBY"][:, k] = window_sum(ft, fr, t01)
        A["FBN"][:, k], A["nBN"][:, k] = window_sum(*bn_funding(s), t01)
        A["TURN"][:, k] = daily_turnover(ce, tv, d0, D)
        if universe == "L40":
            hc = ce[(ce % H) == 0]
            hp = px[(ce % H) == 0]
            common, ia, ib = np.intersect1d(hc, bt, assume_unique=False, return_indices=True)
            hourly[s] = (common, np.log(hp[ia] / bp[ib]))
        print(universe, s, flush=True)
    res = {"syms": np.array(syms), "days": days, **A}
    np.savez_compressed(out(f"panel_{universe}.npz"), **res)
    if hourly:
        np.savez_compressed(out("basis_hourly_L40.npz"), **{f"t_{s}": v[0] for s, v in hourly.items()}, **{f"b_{s}": v[1] for s, v in hourly.items()})
    return res


def load(universe: str, rebuild: bool = False) -> dict:
    p = OUT / f"panel_{universe}.npz"
    if rebuild or not p.exists():
        return build(universe)
    z = np.load(p)
    return {k: z[k] for k in z.files}


def load_hourly() -> dict:
    z = np.load(OUT / "basis_hourly_L40.npz")
    return {k[2:]: (z[k], z["b_" + k[2:]]) for k in z.files if k.startswith("t_")}


if __name__ == "__main__":
    import sys

    for u in (sys.argv[1:] or ["L40", "W180"]):
        build(u)
