"""XCOUP / CRYSTATE data (frozen at the premise commit).

Futures / ETF daily (cotx/raw; the ideation pilot's definition, reproduced exactly by the premise):
  rows sorted by date (one per date, positive finite closes), r_F = ln(C_t / C_{t-1}) over consecutive rows, sd_F(t) = sd (ddof 1)
  of r_F over the previous 60 rows (all 60 finite), z_F = r_F / sd_F. Flags: `stale` (close equals the previous row's close) and
  `after_stale` (the previous row is stale), for the stale-rows arm.
BTC: CRYEQ's frozen cryeq.data.btc_daily (BTC-USD UTC-day closes; r_B on consecutive calendar days; sd_B = sd of r_B over
  d-60 .. d-1, >= 50 finite) and z_B = r_B / sd_B. ETH arm: cryeq.data.eth_daily (BOOKXR's ETH spot, rows before 2026-07-31).
Design: one row per futures row d whose date is a crypto day with finite z_B and finite z_F (BTC-USD's UTC day d against the
  futures settlement day d: the disclosed clock proxy; 20 of 24 hours overlap). Eras by row date (cryeq.common.era_of).
  Premise amendment (before registration): proxy-confirmed roll days of the futures files (cotx_data roll_conf) are removed
  from the design (8 of ZT_F's 103 IS yield-up shock days were roll gaps); the pilot's design is an arm.
16:00 ET arm (2020-04 ..): BTC's log return between the 16:00 ET closes (lake Bybit BTCUSDT 1h, the bar opening 15:00 ET) of the
  previous futures row's date and the row's date; its sd = the trailing-60-calendar-day sd of daily 16:00-to-16:00 returns times
  sqrt(calendar days in the interval) (cryeq.data.pairs_exact's construction).
CRYSTATE: cryup.data.pairs('QQQ', 1.5) (CRYUP's frozen design) plus the state: the correlation of r_b and r_q over the previous 60
  paired rows (all 60 required), known before day d; high iff >= 0.2.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

from ai_trader.research.cryeq import data as CD

from . import common as C


def fut_frame(sym: str) -> pl.DataFrame:
    if sym.upper() in C.EXCLUDED:
        raise ValueError(f"{sym} is excluded")
    d = pl.read_parquet(C.COTX / f"{sym}.parquet").select(pl.col("date").dt.strftime("%Y-%m-%d").alias("ds"), pl.col("close").cast(pl.Float64))
    d = d.filter(pl.col("close").is_finite() & (pl.col("close") > 0)).unique("ds", keep="last").sort("ds")
    c = d["close"].to_numpy()
    r = np.r_[np.nan, np.log(c[1:] / c[:-1])]
    sd = np.full(len(r), np.nan)
    for i in range(C.W_F + 1, len(r)):
        v = r[i - C.W_F:i]
        if np.isfinite(v).all():
            sd[i] = float(np.std(v, ddof=1))
    stale = np.r_[False, c[1:] == c[:-1]]
    return pl.DataFrame({"ds": d["ds"].to_list(), "r_f": r, "sd_f": sd, "z_f": r / sd, "stale": stale, "after_stale": np.r_[False, stale[:-1]]})


def crypto_frame(crypto: str = "BTC") -> pl.DataFrame:
    b = CD.btc_daily(1.5) if crypto == "BTC" else CD.eth_daily(1.5)
    b = b.filter(pl.col("r_b").is_finite() & pl.col("sd_b").is_finite() & (pl.col("sd_b") > 0))
    return b.select("ds", "r_b", "sd_b", (pl.col("r_b") / pl.col("sd_b")).alias("zb"))


def roll_days(sym: str) -> set[str]:
    """Proxy-confirmed roll gaps of a futures file (cotx_data.clean_returns roll_conf via relfut.data.roll_dates; empty for the
    index and the ETFs)."""
    from ai_trader.research.relfut import data as RD

    return RD.roll_dates(sym)


def design(sym: str, crypto: str = "BTC", cf: pl.DataFrame | None = None, drop_rolls: bool = True) -> pl.DataFrame:
    """ds, era, z_f, zb, stale, after_stale for every futures row on a crypto day with finite inputs; proxy-confirmed roll days
    removed (neither shock nor ordinary days) unless drop_rolls is False (the pilot's design, an arm). z_f itself is the pilot's
    (the trailing sd keeps the roll-day returns)."""
    f = fut_frame(sym).filter(pl.col("z_f").is_finite())
    if drop_rolls:
        rd = roll_days(sym)
        if rd:
            f = f.filter(~pl.col("ds").is_in(sorted(rd)))
    b = cf if cf is not None else crypto_frame(crypto)
    j = f.join(b, on="ds", how="inner")
    j = j.with_columns(pl.col("ds").map_elements(C.era_of, return_dtype=pl.Utf8).alias("era"))
    return j.filter(pl.col("era").is_not_null()).sort("ds")


def design_1600(sym: str, px: dict, drop_rolls: bool = True) -> pl.DataFrame:
    """The 16:00 ET arm: zb = BTC's 16:00-to-16:00 log return over the futures row's interval / its scaled trailing sd."""
    days = sorted(px)
    cal = CD.crypto_frame(days, np.array([px[d] for d in days]), 1.5)
    sd_of = dict(zip(cal["ds"].to_list(), cal["sd_b"].to_list(), strict=True))
    f = fut_frame(sym).filter(pl.col("ds") >= "2020-04-01")
    ds = f["ds"].to_list()
    zb = np.full(len(ds), np.nan)
    for i in range(1, len(ds)):
        a, d = ds[i - 1], ds[i]
        s = sd_of.get(d)
        if a in px and d in px and s is not None and np.isfinite(s) and s > 0:
            k = (date.fromisoformat(d) - date.fromisoformat(a)).days
            zb[i] = np.log(px[d] / px[a]) / (s * np.sqrt(k))
    j = f.with_columns(pl.Series("zb", zb)).filter(pl.col("zb").is_finite() & pl.col("z_f").is_finite())
    if drop_rolls:
        rd = roll_days(sym)
        if rd:
            j = j.filter(~pl.col("ds").is_in(sorted(rd)))
    j = j.with_columns(pl.col("ds").map_elements(C.era_of, return_dtype=pl.Utf8).alias("era"))
    return j.filter(pl.col("era").is_not_null()).sort("ds")


def signed(z: np.ndarray, side: int, k: float = C.K_SHOCK) -> tuple[np.ndarray, np.ndarray]:
    """(s, excl): s = +1 on shock days for a one-sided id (side -1: z <= -k; +1: z >= +k), sign(z) on |z| >= k for side 0;
    excl = the opposite side's shock days for a one-sided id (never ordinary days), none for side 0."""
    z = np.asarray(z, float)
    if side == -1:
        return (z <= -k).astype(np.int64), z >= k
    if side == +1:
        return (z >= k).astype(np.int64), z <= -k
    s = np.where(z >= k, 1, np.where(z <= -k, -1, 0)).astype(np.int64)
    return s, np.zeros(len(z), bool)


# ============================================================================ CRYSTATE
def corr_prev(x: np.ndarray, y: np.ndarray, w: int = C.STATE_W) -> np.ndarray:
    """corr(x, y) over rows i-w .. i-1 (all w finite pairs required), NaN before."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    out = np.full(len(x), np.nan)
    for i in range(w, len(x)):
        a, b = x[i - w:i], y[i - w:i]
        if np.isfinite(a).all() and np.isfinite(b).all():
            out[i] = float(np.corrcoef(a, b)[0, 1])
    return out


def state_pairs(etf: str = "QQQ", w: int = C.STATE_W, cut: float = C.STATE_CUT) -> pl.DataFrame:
    from ai_trader.research.cryup import data as UD

    p = UD.pairs(etf, 1.5)
    c = corr_prev(p["r_b"].to_numpy(), p["r_q"].to_numpy(), w)
    return p.with_columns(pl.Series("corr", c), pl.Series("high", np.isfinite(c) & (c >= cut)), pl.Series("state_ok", np.isfinite(c)))
