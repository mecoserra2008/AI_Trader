"""H-REP-FREAD-TFN (+ -24H arm): READAUD's H-AUD-FREAD on Bybit TradFi perp origins that READAUD's frozen origins file does not
hold. The ideation's REP-FREAD-TF was void by its own rule (READAUD's origins already held 1,965 TradFi origins, 289 of them
eligible extremes); this re-specification keeps only new (symbol, origin) pairs.

Read-outs and outcomes are READAUD's code, unchanged (readaud.fread: merged_series, origins, origin_features, eligible,
arm_values, test_median; the desk comparator xs.funding_stats / annualise reproduced in the premise):
  origin    a 00:00 UTC settlement of an xs-TradFi perp (desk/xs.py TRADFI_TYPES) with a full 90-day lake history,
            2026-07-01 <= t <= 2026-12-22 (the 7-day outcome must be on disk: lake funding to 2026-12-29), (symbol, t) not in
            data/research/readaud/fread_origins.parquet;
  extreme   the last print's 90-day mid-rank percentile >= 0.90 or <= 0.10, last != 0, no interval switch in [t - 7 d, t + 7 d],
            every expected settlement present (fread.eligible);
  y         ln(payer's realised funding over (t, t + 7 d] / (|last| x 168 / interval_h)); realised <= 0 -> -inf (fread.log_ratio);
            the -24H arm uses 24 h.
Clean holdout only, internal split by origin date (Part A < SPLIT <= Part B). Statistic per part: the median of y, ISO-week
cluster bootstrap (B 2,000, seed 20261229): p_reg = share of draws >= ln 0.8 (+1 smoothing), p_opp = share <= ln 0.8.
Analytic companion: the week sign test (weeks whose median y < ln 0.8, exact binomial, p = 0.5).
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from ai_trader.research.xvrep import common as C

TFN_LAST = C.ms(2026, 12, 22)          # last origin whose 7-day outcome is on disk (lake funding as of 2026-12-29 07:00 UTC)
SPLIT = C.ms(2026, 11, 1)              # registered internal split (premise counts: extreme origins per part)
THR = math.log(0.8)


def part_of(t_ms: np.ndarray) -> np.ndarray:
    t = np.asarray(t_ms, np.int64)
    return np.where(t < SPLIT, "A", "B").astype(object)


def week_sign(y: np.ndarray, g: np.ndarray, thr: float = THR) -> dict:
    """Weeks whose median y is below thr, against a fair coin (analytic companion; not floored like the bootstrap)."""
    if len(y) == 0:
        return {"weeks": 0, "below": 0, "p": None}
    ug = np.unique(g)
    med = np.array([np.median(y[g == w]) for w in ug])
    k, n = int(np.sum(med < thr)), int(len(ug))
    return {"weeks": n, "below": k, "p": C.binom_sf(k, n, 0.5), "p_opp": C.binom_sf(n - k, n, 0.5)}


def study() -> dict:
    from ai_trader.research.readaud import fread as F
    from ai_trader.research.xvrep import premise as P

    df = P.new_origins(counts_only=False)
    df.write_parquet(C.out("tfn_origins.parquet"))
    el = F.eligible(df)
    el = el.with_columns(pl.Series("part", part_of(el["t"].to_numpy())))
    res = {"counts": {"origins": df.height, "eligible": el.group_by("part").len().sort("part").to_dicts(), "symbols": el["symbol"].n_unique(),
                      "excluded_switch": int(df.filter((pl.col("switch") == 1) & ((pl.col("pct") >= F.DECILE_HI) | (pl.col("pct") <= F.DECILE_LO))).height),
                      "excluded_missing": int(df.filter((pl.col("n7_act") != pl.col("n7_exp")) & (pl.col("switch") == 0)
                                                        & ((pl.col("pct") >= F.DECILE_HI) | (pl.col("pct") <= F.DECILE_LO))).height)}}
    for arm in ("7D_LAST", "24H_LAST"):
        res[arm] = {}
        for p in ("A", "B"):
            y, g = F.arm_values(el.filter(pl.col("part") == p), arm)
            t = F.test_median(y, g)
            t["week_sign"] = week_sign(y, g)
            res[arm][p] = t
        res[arm]["by_decile"] = {}
        for p in ("A", "B"):
            for nm, cond in (("top", pl.col("pct") >= F.DECILE_HI), ("bottom", pl.col("pct") <= F.DECILE_LO)):
                y, _ = F.arm_values(el.filter((pl.col("part") == p) & cond), arm)
                res[arm]["by_decile"][f"{p}_{nm}"] = {"n": int(len(y)), "median": float(np.median(y)) if len(y) else None}
    # descriptive: payer received net funding over the 7 days; decay-adjusted cost (READAUD's fixed AR(1) 0.85 per 8 h)
    y7, _ = F.arm_values(el, "7D_LAST")
    yd, _ = F.arm_values(el, "7D_DECAY")
    res["desc"] = {"share_payer_received_7d": float(np.mean(~np.isfinite(y7))) if len(y7) else None,
                   "median_decay_ratio_7d": float(math.exp(np.median(yd))) if len(yd) and np.isfinite(np.median(yd)) else None,
                   "interval_mix": el.group_by("interval_h").len().sort("interval_h").to_dicts(),
                   "by_symbol_n": el.group_by("symbol").len().sort("len", descending=True).head(15).to_dicts()}
    C.save("res_fread_tfn.json", res)
    return res
