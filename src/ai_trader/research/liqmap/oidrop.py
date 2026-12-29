"""H-MEC-LQ-OIDROP: how much of an OI decrease is forced?

Units (frozen): 4h bars [t, t + 4 h) of the lake open_interest 4h symbols that have flow_1m, with OI(t + 4 h) < OI(t) (both
known at AS_OF), every one of the bar's 240 minutes covered for the symbol (COVERAGE RULE), and a lake 4h last-price bar.
Drop notional = (OI(t) - OI(t + 4 h)) x the bar's typical price (h + l + c) / 3. Forced = deduplicated liquidation USD of
the symbol, both sides, event_ts in [t, t + 4 h). Share = forced / drop notional (may exceed 1: gross prints against a net
OI change). Part = the bar's open month.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from . import common as C
from . import data as D

BARS = "oidrop_bars.parquet"
THR = 0.10


def build_bars(force: bool = False) -> pl.DataFrame:
    p = C.OUT / BARS
    if p.is_file() and not force:
        return pl.read_parquet(p)
    o = D.oi("4h", start_ms=C.LIQ_START - C.H4)
    fsyms = set(D.flow_symbols())
    syms = sorted(set(o["symbol"].unique().to_list()) & fsyms)
    b4 = D.bars("4h", syms, start_ms=C.LIQ_START)
    hours = D.covered_hours()
    rows = []
    for s in syms:
        os_ = o.filter(pl.col("symbol") == s).sort("t")
        om = dict(zip(os_["t"].to_list(), os_["oi"].to_list(), strict=True))
        fm = D.flow_minutes(s)
        cm = D.covered_minutes(fm, hours)
        cb = np.bincount(((cm * C.MIN - C.LIQ_START) // C.H4).astype(np.int64)[cm * C.MIN >= C.LIQ_START],
                         minlength=int((C.AS_OF - C.LIQ_START) // C.H4) + 1)
        n = fm["notional"].fill_null(0.0).to_numpy()
        turn = float(n.mean()) if len(n) else 0.0
        bs = b4.filter(pl.col("symbol") == s)
        for t, hi, lo, cl, op in zip(bs["t"].to_list(), bs["high"].to_list(), bs["low"].to_list(), bs["close"].to_list(),
                                     bs["open"].to_list(), strict=True):
            if t < C.LIQ_START or t + C.H4 > C.AS_OF:
                continue
            a, z = om.get(t), om.get(t + C.H4)
            if a is None or z is None:
                continue
            ncov = int(cb[(t - C.LIQ_START) // C.H4])
            rows.append({"symbol": s, "t": int(t), "oi0": a, "oi1": z, "tp": (hi + lo + cl) / 3, "ret": math.log(cl / op) if op and cl else None,
                         "ncov": ncov, "turnover": turn})
        C.log("oidrop bars", s, len(rows))
    df = pl.DataFrame(rows).with_columns(((pl.col("oi0") - pl.col("oi1")) * pl.col("tp")).alias("drop_usd"),
                                         (pl.col("t") // C.DAY).alias("day"))
    df = df.with_columns(pl.Series("part", C.part_of(df["t"].to_numpy(), C.MONTH_PARTS)))
    df.write_parquet(C.out(BARS))
    return df


def units(df: pl.DataFrame) -> pl.DataFrame:
    """The registered units: OI decreases with all 240 minutes covered, inside a part."""
    return df.filter((pl.col("oi1") < pl.col("oi0")) & (pl.col("ncov") >= 240) & (pl.col("part") != ""))


def attach_forced(u: pl.DataFrame, liq: pl.DataFrame | None = None) -> pl.DataFrame:
    liq = D.liq_prints() if liq is None else liq
    y = liq.with_columns((pl.col("ts") // C.H4 * C.H4).alias("t")).group_by(["symbol", "t"]).agg(pl.col("usd").sum().alias("forced"))
    return u.join(y, on=["symbol", "t"], how="left").with_columns(pl.col("forced").fill_null(0.0)).with_columns(
        (pl.col("forced") / pl.col("drop_usd")).alias("share"))


def oidrop_stats(share: np.ndarray, day: np.ndarray, forced: np.ndarray, drop: np.ndarray, thr: float = THR) -> dict:
    """Median share with the day bootstrap; pass iff ub95 < thr; fail iff lb95 > thr; p = share of draws >= thr. Analytic:
    sign test with the day design effect. Descriptive: ratio of sums."""
    s = np.asarray(share, float)
    n = len(s)
    if n < 10:
        return {"n": n, "median": None, "pass": False, "fail": False, "p": 1.0, "analytic": {"p": None}, "note": "fewer than 10 bars"}
    dr = C.boot_median(s, day)
    lb, ub = C.q05_q95(dr)
    rs = C.boot_ratio(forced, drop, day)
    return {"n": n, "days": int(len(np.unique(day))), "median": float(np.median(s)), "lb95": lb, "ub95": ub,
            "p": C.p_ge(dr, thr), "pass": bool(ub is not None and ub < thr), "fail": bool(lb is not None and lb > thr),
            "analytic": C.sign_test_de(s, day, thr), "share_zero": float(np.mean(s <= 0)),
            "ratio_of_sums": float(np.sum(forced) / max(np.sum(drop), 1e-9)), "ratio_of_sums_q05_q95": list(C.q05_q95(rs)),
            "q25_q75_q90": [float(np.quantile(s, q)) for q in (0.25, 0.75, 0.9)]}
