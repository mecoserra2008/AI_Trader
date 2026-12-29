"""MEC-TFOPEN-SLIP: does a stock / ETF perp's stop slip more in the first 5 minutes of the US cash session?

FROZEN CODE (STOPTAPE, src/ai_trader/research/stoptape/, frozen at its registration): the event sample (MSTAPE per-event tape
aggregates joined to COSTAUD's decision class; the registered slip S = max(slip of the tier-notional VWAP from the first
through-print, beyond_300), in bp beyond the stop level, > 0 worse; exclusions: no through-print, S not finite) via
stoptape.data.raw_events / exclusions with `symbols` restricted to the TradFi perps (TradFi decisions live only in TradFi
symbols; the premise checks the counts equal STOPTAPE's), and STOPTAPE's TradFi arm (stoptape.run.tradfi) for the RB-1
reproduction.

TFREP statistic: R = p99(S | trigger in [09:30, 09:35) ET on an NYSE trading day) / p99(S | other us_cash triggers), stock
and ETF perps (COSTAUD's stype), both risk tiers pooled; UTC-day block bootstrap of R (B 2,000) for lb95 / ub95 / p =
P*(R <= 1); analytic companion: delta method on ln R from two day-clustered Woodruff quantile SEs (LIQCOST's STOPSLIP
companion). Second window (Holm arm): [04:00, 04:05) ET against the other extended-hours triggers.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from . import common as C

OPEN = (570, 575)                        # [09:30, 09:35) ET
PRE = (240, 245)                         # [04:00, 04:05) ET (extended-hours start)
PLACEBO = (720, 725)                     # [12:00, 12:05) ET: power pilot only (off target)
RATIO_MIN = 2.0                          # pre-stated point
CONTRA = 1.25                            # fails iff ub95 < 1.25 (any excess immaterial)
STYPES = ("stock", "ETF")


def tf_mstape_symbols() -> list[str]:
    """MSTAPE symbols whose instruments symbol_type is TradFi (stock, ETF, commodity, forex), SPYUSDT refused."""
    from ai_trader.research.stoptape import common as SC
    from ai_trader.research.tfrisk import common as T

    tf = set(T.tradfi_types())
    return sorted(p.stem for p in SC.MSTAPE.glob("*.parquet") if p.stem in tf and p.stem not in SC.REFUSED and p.stem not in C.EXCLUDED)


def tradfi_sample() -> tuple[pl.DataFrame, dict]:
    """STOPTAPE's TradFi sample (found, S finite), built from the TradFi symbols' MSTAPE files only."""
    from ai_trader.research.stoptape import data as SD

    saved = SD.symbols
    SD.symbols = tf_mstape_symbols
    try:
        _, tf, cnt = SD.exclusions(SD.raw_events())
    finally:
        SD.symbols = saved
    return tf, cnt


def label(tf: pl.DataFrame) -> pl.DataFrame:
    t = tf["t_trig"].to_numpy().astype(np.int64)
    sess = C.session_of(t)
    em = C.et_minutes(t)
    iso_week = np.array([C.dt(int(x)).isocalendar()[1] for x in (t // C.DAY) * C.DAY]) if len(t) else np.zeros(0, int)
    return tf.with_columns(pl.Series("session", sess.astype(str)), pl.Series("et_min", em), pl.Series("week_parity", iso_week % 2))


def window_mask(d: pl.DataFrame, win: tuple[int, int], session: str) -> np.ndarray:
    em, ss = d["et_min"].to_numpy(), d["session"].to_numpy()
    return (ss == session) & (em >= win[0]) & (em < win[1])


def ratio_cell(s: np.ndarray, inside: np.ndarray, days: np.ndarray, seed: int, ratio_min: float = RATIO_MIN, contra: float = CONTRA,
               min_in: int = 0, min_days: int = 0, B: int = C.N_BOOT) -> dict:
    from ai_trader.research.liqcost import common as LCc
    from ai_trader.research.liqcost.run import boot_ratio
    from ai_trader.research.stoptape import common as ST

    s, ins, dd = np.asarray(s, float), np.asarray(inside, bool), np.asarray(days)
    n_in, d_in = int(ins.sum()), int(len(np.unique(dd[ins]))) if ins.any() else 0
    r = {"n_in": n_in, "n_out": int((~ins).sum()), "days_in": d_in, "days": int(len(np.unique(dd))) if len(dd) else 0,
         "p99_in": LCc.q99(s[ins]), "p99_out": LCc.q99(s[~ins]), "ratio": LCc.ratio_q99(s, ins)}
    r["gate_ok"] = bool(n_in >= max(min_in, 20) and d_in >= max(min_days, 2) and (~ins).sum() >= 20)
    if not r["gate_ok"]:
        r.update({"pass": False, "fail": False, "p": 1.0, "p_contra": 1.0, "p_an": 1.0})
        return r
    dr = boot_ratio(s, ins, dd, B, seed)
    r["lb95"], r["ub95"] = LCc.q05_q95(dr)
    d = np.asarray(dr, float)
    d = d[np.isfinite(d)]
    r["boot_sd_ln"] = float(np.std(np.log(d[d > 0]), ddof=1)) if (d > 0).sum() > 1 else None
    r["p"] = LCc.p_gt(dr, 1.0)
    r["p_contra"] = LCc.p_lt(dr, contra)
    rr = r["ratio"]
    r["pass"] = bool(r["lb95"] is not None and r["lb95"] > 1.0 and rr is not None and np.isfinite(rr) and rr >= ratio_min and r["p"] < 0.05)
    r["fail"] = bool(r["ub95"] is not None and r["ub95"] < contra)
    wi, wo = ST.woodruff(s[ins], dd[ins]), ST.woodruff(s[~ins], dd[~ins])
    se_ln = (math.sqrt((wi["se_q"] / wi["point"]) ** 2 + (wo["se_q"] / wo["point"]) ** 2)
             if wi["point"] and wo["point"] and wi["se_q"] is not None and wo["se_q"] is not None else None)
    lnr = math.log(rr) if rr is not None and np.isfinite(rr) and rr > 0 else None
    r["analytic"] = {"woodruff_in": wi, "woodruff_out": wo, "ln_ratio": lnr, "se_ln": se_ln}
    r["p_an"] = LCc.norm_p_upper(lnr, se_ln, 0.0)
    r["share_in_gt"] = {str(b): float((s[ins] > b).mean()) for b in (25, 60)}
    r["share_out_gt"] = {str(b): float((s[~ins] > b).mean()) for b in (25, 60)}
    return r


def stock_etf(tf: pl.DataFrame) -> pl.DataFrame:
    return tf.filter(pl.col("stype").is_in(list(STYPES)))
