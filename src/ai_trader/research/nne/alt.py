"""H-NNE-17 alternative-data block from data already in the lake (no download), point in time at the open of hour t
(values with known_ts / effective_ts <= close of bar t-1 + 2 s, the panel's rule).

Inputs (18; the registration text says 19 but its own list has 18 series -- a counting error in the text, recorded in the
diary before any outcome; no input was added):
  dvol_btc_log, dvol_btc_chg24, dvol_eth_log, dvol_eth_chg24       Deribit DVOL (alt_series deribit dvol_close, hourly)
  dvol_own_log                                                      the token's own DVOL (ETH for ETH, else BTC)
  svi_atm7, svi_slope_30_7, svi_rr25_30                             Deribit SVI BTC (alt_series deribit_svi, daily 08:01)
  iv_minus_rv                                                       log((DVOL_own / 100)^2 / 8760) - lsig2 (per token)
  fng, fng_chg7                                                     Fear & Greed (alternative_me, daily)
  stable_chg7                                                       stablecoin total supply 7-day log change (defillama)
  vix, dgs2_chg1, dxy_chg5, hy_oas                                  FRED dailies (data/research/macro; first releases,
                                                                    effective_ts = obs + 1 day 00:00 UTC rule)
  ev_hours_log, ev_in_hour                                          log1p(hours to the next scheduled FOMC / CPI / NFP whose
                                                                    schedule is known at t), release inside hour t flag
Core (rows dropped when missing): every input except hy_oas (ICE HY OAS exists only from 2023-11 in our FRED copy; it is
kept as an optional input, missing -> 0 after standardisation, decided before any outcome).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ai_trader.research import nnx_data as NXD

NAMES = ("dvol_btc_log", "dvol_btc_chg24", "dvol_eth_log", "dvol_eth_chg24", "dvol_own_log", "svi_atm7", "svi_slope_30_7",
         "svi_rr25_30", "iv_minus_rv", "fng", "fng_chg7", "stable_chg7", "vix", "dgs2_chg1", "dxy_chg5", "hy_oas",
         "ev_hours_log", "ev_in_hour")
OPTIONAL = ("hy_oas",)
LAG_US = 2_000_000
HOUR = 3600 * 1_000_000


def _root():
    from ai_trader.core.config import load

    return load().root


def _us(s: pl.Series) -> np.ndarray:
    return s.dt.replace_time_zone(None).cast(pl.Datetime("us")).cast(pl.Int64).to_numpy()


def alt_series(source: str, series: str, entity: str) -> tuple[np.ndarray, np.ndarray]:
    """(known_us, value) sorted by known_ts."""
    d = pl.read_parquet(str(_root() / "data" / "lake" / "alt_series" / f"source={source}" / "**" / "*.parquet"),
                        hive_partitioning=False)
    d = d.filter((pl.col("series_id") == series) & (pl.col("entity") == entity)).sort("known_ts")
    return _us(d["known_ts"]), d["value"].to_numpy().astype(float)


def fred(sid: str, transform: str = "level", lag: int = 1) -> tuple[np.ndarray, np.ndarray]:
    d = pl.read_parquet(_root() / "data" / "research" / "macro" / f"{sid}.parquet").filter(pl.col("revision") == 0)
    d = d.sort("obs_date").drop_nulls("value")
    v = d["value"].to_numpy().astype(float)
    if transform == "diff":
        v = np.r_[np.full(lag, np.nan), v[lag:] - v[:-lag]]
    elif transform == "logdiff":
        v = np.r_[np.full(lag, np.nan), np.log(v[lag:] / v[:-lag])]
    k = _us(d["effective_ts"])
    o = np.argsort(k, kind="stable")
    return k[o], v[o]


def asof(grid_us: np.ndarray, known: np.ndarray, vals: np.ndarray) -> np.ndarray:
    return NXD._asof_on_grid(grid_us + LAG_US, known, vals)


def events_features(grid_us: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    e = pl.read_parquet(_root() / "data" / "research" / "news" / "events" / "events.parquet")
    e = e.filter(pl.col("kind").is_in(["fomc", "cpi", "nfp"])).sort("scheduled_ts")
    sch, kn = _us(e["scheduled_ts"]), _us(e["schedule_known_ts"])
    hours = np.full(len(grid_us), np.nan)
    flag = np.zeros(len(grid_us))
    j0 = np.searchsorted(sch, grid_us, side="left")
    for i, t in enumerate(grid_us):
        j = j0[i]
        while j < len(sch) and kn[j] > t:
            j += 1
        if j < len(sch):
            hours[i] = (sch[j] - t) / HOUR
            flag[i] = float(sch[j] < t + HOUR)
    return np.log1p(hours), flag


def grid_block(P: dict) -> tuple[np.ndarray, np.ndarray]:
    """(market-wide (T, 15) block in NAMES order without the per-token ones, per-token (T, N, 2): dvol_own_log, iv_minus_rv)."""
    g = np.asarray(P["ts"], dtype=np.int64)
    out = {}
    for ent in ("BTC", "ETH"):
        k, v = alt_series("deribit", "dvol_close", ent)
        lv = np.log(np.where(v > 0, v, np.nan))
        now = asof(g, k, lv)
        out[f"dvol_{ent.lower()}_log"] = now
        out[f"dvol_{ent.lower()}_chg24"] = now - asof(g - 24 * HOUR, k, lv)
    for sid, name in (("iv_atm_7", "svi_atm7"), ("iv_ts_slope_30_7", "svi_slope_30_7"), ("iv_rr25_30", "svi_rr25_30")):
        k, v = alt_series("deribit_svi", sid, "BTC")
        out[name] = asof(g, k, v)
    k, v = alt_series("alternative_me", "fear_greed", "crypto")
    out["fng"] = asof(g, k, v)
    out["fng_chg7"] = out["fng"] - asof(g - 7 * 24 * HOUR, k, v)
    k, v = alt_series("defillama", "stablecoins_total_usd", "all")
    lv = np.log(np.where(v > 0, v, np.nan))
    out["stable_chg7"] = asof(g, k, lv) - asof(g - 7 * 24 * HOUR, k, lv)
    out["vix"] = asof(g, *fred("VIXCLS"))
    out["dgs2_chg1"] = asof(g, *fred("DGS2", "diff", 1))
    out["dxy_chg5"] = asof(g, *fred("DTWEXBGS", "logdiff", 5))
    out["hy_oas"] = asof(g, *fred("BAMLH0A0HYM2"))
    out["ev_hours_log"], out["ev_in_hour"] = events_features(g)
    syms = P["symbols"].tolist()
    names = P["features"].tolist()
    lsig2 = P["X"][..., names.index("lsig2")].astype(float)
    own = np.stack([out["dvol_eth_log"] if s == "ETHUSDT" else out["dvol_btc_log"] for s in syms], 1)
    ivrv = np.log((np.exp(own) / 100) ** 2 / 8760) - lsig2
    mk = [n for n in NAMES if n not in ("dvol_own_log", "iv_minus_rv")]
    return np.stack([out[n] for n in mk], 1), np.stack([own, ivrv], -1)


def block_for_rows(P: dict, ti: np.ndarray, ni: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(rows x 18) in NAMES order and the core-complete mask."""
    G, Tok = grid_block(P)
    mk = [n for n in NAMES if n not in ("dvol_own_log", "iv_minus_rv")]
    A = np.empty((len(ti), len(NAMES)), dtype=np.float32)
    for j, n in enumerate(NAMES):
        if n == "dvol_own_log":
            A[:, j] = Tok[ti, ni, 0]
        elif n == "iv_minus_rv":
            A[:, j] = Tok[ti, ni, 1]
        else:
            A[:, j] = G[ti, mk.index(n)]
    core = [j for j, n in enumerate(NAMES) if n not in OPTIONAL]
    ok = np.all(np.isfinite(A[:, core]), axis=1)
    return A, ok
