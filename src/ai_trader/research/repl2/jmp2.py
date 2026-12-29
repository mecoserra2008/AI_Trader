"""H-TRT-JMP2 (RISKTRT primary): is a non-pool coin's 5m jump rate relative to BTC a persistent trait?

Live comparator: src/ai_trader/live/gates.py:85-88 (POOL of 23; PROXY = BTCUSDT): every non-pool symbol gets BTC's
self-excitation and release terms.

Per coin c and 5m bin (Binance 1m klines after the filler rule, gates.five_minute grid, a minute valid when n_trades > 0):
y = Lee-Mykland 5m jump with the gate's conventions (ws05_tails.lm_detect on a series named '*_flow5m': hour-of-day factor
from the previous 90 days, bipower over the previous day at 30 % coverage, |z| > 4.3046). On the last day of a 90-day live
window this equals the gate's own y exactly (checked in D-REPL2-0), so one full-history pass per coin is used.
Common bins = bins valid for both c and BTC. Per UTC day: n_valid_c, n_common, J_c (c's jumps in common bins), J_b (BTC's
jumps in the same bins).

ratio_c(period) = sum J_c / sum J_b over the period's common bins. Eligibility in a segment: c's valid bins >= 0.5 x BTC's
valid bins in BOTH the predictor and the target period (and J_b > 0 in both).
Persistence: Spearman(ratio_P, ratio_T) over eligible coins; coin bootstrap (2,000): p10 = 10th percentile,
p_sp = (1 + #{draws <= 0.3}) / (B + 1). Top tercile = the ceil(n / 3) coins with the highest ratio_P;
R_top = sum J_c / sum J_b over them in the target period; UTC-day cluster bootstrap: lb95 / ub95 = 5th / 95th percentile,
p_top = (1 + #{draws <= 1.5}) / (B + 1).
Pass: rho >= 0.5 and p10 > 0.3 and lb95 > 1.5. Fail (contradicts): bootstrap 90th percentile of rho < 0.5, or ub95 < 1.5.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from ai_trader.live import gates as G

from . import common as C


def jumps(m1: pl.DataFrame, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(bin_ts, y, valid) on the full history (valid = finite LM z)."""
    from ai_trader.research.ws05_tails import Series, lm_detect

    from .d3bn import grid5

    bt, r5, _, _ = grid5(m1)
    s = lm_detect(Series(f"{name}_flow5m", bt, r5, 288))
    valid = np.isfinite(s.z)
    return bt, (s.jump & valid), valid


def daily(bt: np.ndarray, y: np.ndarray, v: np.ndarray, bbt: np.ndarray, by: np.ndarray, bv: np.ndarray, sym: str) -> pl.DataFrame:
    """Day table for one coin against BTC (both on the UTC 5m grid)."""
    t0 = int(bbt[0])
    i = (bt - t0) // C.B5
    keep = (i >= 0) & (i < len(bbt))
    i, y, v, bt = i[keep], y[keep], v[keep], bt[keep]
    bvv, byy = bv[i], by[i]
    com = v & bvv
    d = pl.DataFrame({"day": bt // C.DAY * C.DAY, "v": v, "com": com, "jc": y & com, "jb": byy & com})
    return (d.group_by("day").agg(pl.col("v").sum().alias("n_valid"), pl.col("com").sum().alias("n_common"),
                                  pl.col("jc").sum().alias("J_c"), pl.col("jb").sum().alias("J_b"))
            .with_columns(pl.lit(sym).alias("symbol")).sort("day"))


def btc_daily(bbt: np.ndarray, bv: np.ndarray) -> pl.DataFrame:
    return pl.DataFrame({"day": bbt // C.DAY * C.DAY, "v": bv}).group_by("day").agg(pl.col("v").sum().alias("n_valid_btc")).sort("day")


def eligibility(tab: pl.DataFrame, btc: pl.DataFrame, P: tuple[int, int], T: tuple[int, int], cover: float = C.JMP_MIN_COVER) -> pl.DataFrame:
    """Per coin: valid / common bins and jump sums in P and T, coverage ratios, eligible flag."""
    def per(lo, hi, tag):
        a = tab.filter((pl.col("day") >= lo) & (pl.col("day") < hi)).group_by("symbol").agg(
            pl.col("n_valid").sum().alias(f"nv_{tag}"), pl.col("n_common").sum().alias(f"nc_{tag}"),
            pl.col("J_c").sum().alias(f"Jc_{tag}"), pl.col("J_b").sum().alias(f"Jb_{tag}"))
        nb = int(btc.filter((pl.col("day") >= lo) & (pl.col("day") < hi))["n_valid_btc"].sum())
        return a.with_columns((pl.col(f"nv_{tag}") / max(nb, 1)).alias(f"cover_{tag}")), nb
    a, nbp = per(*P, "P")
    b, nbt = per(*T, "T")
    e = a.join(b, on="symbol", how="inner")
    return e.with_columns(((pl.col("cover_P") >= cover) & (pl.col("cover_T") >= cover) & (pl.col("Jb_P") > 0) & (pl.col("Jb_T") > 0)).alias("eligible"),
                          pl.lit(nbp).alias("btc_valid_P"), pl.lit(nbt).alias("btc_valid_T")).sort("symbol")


def seg_stats(tab: pl.DataFrame, btc: pl.DataFrame, P: tuple[int, int], T: tuple[int, int], *, n_boot: int = C.N_BOOT, seed: int = C.SEED) -> dict:
    e = eligibility(tab, btc, P, T)
    el = e.filter(pl.col("eligible")).with_columns((pl.col("Jc_P") / pl.col("Jb_P")).alias("ratio_P"), (pl.col("Jc_T") / pl.col("Jb_T")).alias("ratio_T"))
    n = el.height
    out: dict = {"P": P, "T": T, "candidates": int(e.height), "eligible": n}
    if n < 6:
        out.update({"rho": None, "pass": False, "fail": False, "p": 1.0})
        return out
    rp, rt = el["ratio_P"].to_numpy(), el["ratio_T"].to_numpy()
    rho = C.spearman(rp, rt)
    rng = np.random.default_rng(seed)
    draws = np.array([C.spearman(rp[k], rt[k]) for k in (rng.integers(0, n, n) for _ in range(n_boot))])
    draws = draws[np.isfinite(draws)]
    p10, p90 = float(np.quantile(draws, 0.10)), float(np.quantile(draws, 0.90))
    p_sp = float((1 + np.sum(draws <= C.JMP_RHO_LO)) / (len(draws) + 1))
    k = math.ceil(n / 3)
    top = el.sort("ratio_P", descending=True).head(k)["symbol"].to_list()
    terc = {}
    srt = el.sort("ratio_P", descending=True)["symbol"].to_list()
    for name, members in (("top", srt[:k]), ("middle", srt[k: n - k]), ("bottom", srt[n - k:])):
        g = el.filter(pl.col("symbol").is_in(members))
        terc[name] = {"coins": len(members), "ratio_P": float(g["Jc_P"].sum() / g["Jb_P"].sum()), "ratio_T": float(g["Jc_T"].sum() / g["Jb_T"].sum())}
    d = tab.filter(pl.col("symbol").is_in(top) & (pl.col("day") >= T[0]) & (pl.col("day") < T[1])).group_by("day").agg(
        pl.col("J_c").sum(), pl.col("J_b").sum()).sort("day")
    r_top = float(d["J_c"].sum() / d["J_b"].sum())
    bd = C.cluster_boot_ratio(d["J_c"].to_numpy(), d["J_b"].to_numpy(), d["day"].to_numpy(), n_boot=n_boot, seed=seed)
    bd = bd[np.isfinite(bd)]
    lb, ub = float(np.quantile(bd, 0.05)), float(np.quantile(bd, 0.95))
    p_top = float((1 + np.sum(bd <= C.JMP_TOP)) / (len(bd) + 1))
    ok = bool(rho >= C.JMP_RHO and p10 > C.JMP_RHO_LO and lb > C.JMP_TOP)
    fail = bool(p90 < C.JMP_RHO or ub < C.JMP_TOP)
    out.update({"rho": rho, "rho_p10": p10, "rho_p90": p90, "p_rho_le_0.3": p_sp, "top_k": k, "top": top, "R_top": r_top, "top_lb95": lb,
                "top_ub95": ub, "p_top_le_1.5": p_top, "terciles": terc, "pass": ok, "fail": fail, "p": max(p_sp, p_top),
                "p_opp": float(min((1 + np.sum(draws >= C.JMP_RHO)) / (len(draws) + 1), (1 + np.sum(bd >= C.JMP_TOP)) / (len(bd) + 1))),
                "median_ratio_P": float(np.median(rp)), "median_ratio_T": float(np.median(rt)), "days_T": int(d.height),
                "coins": el.select("symbol", "ratio_P", "ratio_T", "Jc_P", "Jb_P", "Jc_T", "Jb_T", "cover_P", "cover_T").to_dicts()})
    return out
