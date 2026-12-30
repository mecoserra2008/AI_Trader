"""CRYUP data (frozen at the premise commit). CRYEQ's frozen loader (cryeq.data at 6155e74) supplies every daily frame;
this module only adds the up-stress flag on the same rows.

  BTC   cotx/raw BTC-USD UTC-day closes (disclosed proxy for BTC's US-session day, as CRYEQ); r_B(d) = ln(C_d / C_d-1) on
        consecutive calendar days; sd_B(d) = sd (ddof 1) of r_B over d-60 .. d-1 (>= 50 finite).
        up-stress(d) = r_B(d) > +k sd_B(d), k = 1.5 (arm 2.0); down-stress(d) = r_B(d) < -k sd_B(d) (CRYEQ's stress flag).
  ETF   tflong.data.used(rows(sym)) via cryeq.data.etf_daily: r_Q = ln(C_d / C_prev), sigma_Q = sd of the previous 60 used rows,
        z = r_Q / sigma_Q; up = z >= +1, down = z <= -1.
  Pairs every used ETF row d with finite sigma_Q, r_B, sd_B (BTC weekend days never pair).
Arms: ETH as the crypto leg from the lake's Binance ETHUSDT 1h (CRYEQ's post hoc redo, cryeq.record.eth_lake_pairs, f1d0736:
the 23:00 UTC bar's close as the UTC-day close; ends 2026-08-01); BTC at 16:00 ET from the lake's Bybit BTCUSDT 1h
(cryeq.data.pairs_exact, 2020-04 ..); the union arm (weekend / holiday up-stress carried to the next ETF row); the QQQUSDT perp's
own 16:00 ET closes in HO (cryeq.data.perp_1600_pairs).
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl

from ai_trader.research.cryeq import data as CD

from . import common as C


def with_flags(p: pl.DataFrame, k: float) -> pl.DataFrame:
    """Add ustress / dstress from r_b and sd_b (the parent's columns) at threshold k."""
    return p.with_columns((pl.col("r_b") > k * pl.col("sd_b")).alias("ustress"), (pl.col("r_b") < -k * pl.col("sd_b")).alias("dstress"))


def pairs(etf: str = "QQQ", k: float = C.K_UP) -> pl.DataFrame:
    if etf.upper() in C.EXCLUDED:
        raise ValueError(f"{etf} is excluded")
    return with_flags(CD.pairs(etf, k), k)


def pairs_eth(k: float = C.K_UP) -> pl.DataFrame:
    from ai_trader.research.cryeq import record as CR

    return with_flags(CR.eth_lake_pairs(k), k)


def pairs_exact(k: float = C.K_UP, px: dict | None = None) -> pl.DataFrame:
    return with_flags(CD.pairs_exact("QQQ", k, px), k)


def pairs_perp(perp: str = "QQQUSDT", k: float = C.K_UP) -> pl.DataFrame:
    return with_flags(CD.perp_1600_pairs(perp, k), k)


def pairs_union(etf: str = "QQQ", k: float = C.K_UP) -> pl.DataFrame:
    """An ETF row is an up-stress (down-stress) row if any BTC calendar day in (previous used row, d] is one."""
    q = CD.etf_daily(etf)
    b = CD.btc_daily(k)
    rb, sd = b["r_b"].to_numpy(), b["sd_b"].to_numpy()
    ok_b = np.isfinite(rb) & np.isfinite(sd)
    up_days = set(np.array(b["ds"].to_list())[ok_b & (rb > k * np.where(ok_b, sd, 0))].tolist())
    dn_days = set(np.array(b["ds"].to_list())[ok_b & (rb < -k * np.where(ok_b, sd, 0))].tolist())
    okd = set(b.filter(pl.col("sd_b").is_finite())["ds"].to_list())
    ds = q["ds"].to_list()
    us = np.zeros(len(ds), bool)
    dsf = np.zeros(len(ds), bool)
    ok = np.zeros(len(ds), bool)
    for i in range(1, len(ds)):
        a, d = date.fromisoformat(ds[i - 1]), date.fromisoformat(ds[i])
        span = [(a + timedelta(days=j)).isoformat() for j in range(1, (d - a).days + 1)]
        ok[i] = ds[i] in okd
        us[i] = any(x in up_days for x in span)
        dsf[i] = any(x in dn_days for x in span)
    j = q.with_columns(pl.Series("ustress", us), pl.Series("dstress", dsf), pl.Series("ok", ok)).filter(pl.col("ok") & pl.col("sig_q").is_finite())
    j = j.with_columns((pl.col("r_q") / pl.col("sig_q")).alias("z"))
    return j.with_columns((pl.col("z") <= -1.0).alias("down"), (pl.col("z") >= 1.0).alias("up"),
                          pl.col("ds").map_elements(C.era_of, return_dtype=pl.Utf8).alias("era")).sort("ds")
