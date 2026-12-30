"""TRT-BASISCTR-TF (XVLEG): do TradFi perps keep a per-symbol mark / index basis centre?

Data: lake bars (Lake.read_asof at AS_OF), Bybit linear mark 1h and index 1h, for the TradFi perps (tfrisk.common.tradfi_types:
stock, ETF, commodity, forex; SPYUSDT excluded) that have index 1h bars (14). Hourly basis = 1e4 ln(mark close / index close)
on bars with the same event_ts (both closes finite and > 0). Part A = event_ts in [2026-11-05, 2026-12-02), Part B =
[2026-12-02, 2026-12-29); a symbol needs >= 100 hours in each part.

Statistic: Spearman of the per-symbol median basis in Part A and Part B (microrep.common.spearman_trait: 2,000 permutations of
the B ranks, Fisher z SE 1 / sqrt(n - 3), seed fixed in the code). Supports iff p_perm < 0.05, rho >= 0.5 and the Fisher 90 %
lower bound > 0.3; contradicts iff the Fisher one-sided p of rho < 0.3 is < 0.05; else inconclusive. Arms (same rule,
reported): hours in us_cash only, hours outside us_cash only (tfrisk.common.session_of at the bar's open), the mean as the
centre; descriptive: cross-symbol sd of the centre against the median within-symbol sd.
"""

from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import polars as pl

from ai_trader.research.xvleg import common as C


def symbols() -> list[str]:
    from ai_trader.research.tfrisk import common as TF

    tt = TF.tradfi_types(C.ms(C.AS_OF))
    return sorted(s for s in tt if s not in C.TF_EXCLUDED)


def hourly(syms: list[str] | None = None, lo: datetime = C.TF_A[0], hi: datetime = C.TF_B[1], as_of: datetime = C.AS_OF) -> pl.DataFrame:
    """symbol, ms (bar open), mark, index, basis_bp, session for every hour with both closes."""
    from ai_trader.research.tfrisk import common as TF
    from ai_trader.research.trendcost.data import lake

    syms = symbols() if syms is None else syms
    lk = lake()
    fr = {}
    for pt in ("mark", "index"):
        d = lk.read_asof("bars", as_of, symbols=syms, start=lo, end=hi, filters={"venue": "bybit", "price_type": pt, "freq": "1h"},
                         columns=["symbol", "event_ts", "close"])
        fr[pt] = d.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ms")).select("symbol", "ms", pl.col("close").cast(pl.Float64).alias(pt))
    J = fr["mark"].join(fr["index"], on=["symbol", "ms"], how="inner").filter(
        pl.col("mark").is_finite() & pl.col("index").is_finite() & (pl.col("mark") > 0) & (pl.col("index") > 0))
    J = J.with_columns((1e4 * (pl.col("mark") / pl.col("index")).log()).alias("basis_bp")).sort(["symbol", "ms"])
    return J.with_columns(pl.Series("session", TF.session_of(J["ms"].to_numpy())))


def part_frame(J: pl.DataFrame) -> pl.DataFrame:
    a0, a1, b0, b1 = (C.ms(x) for x in (*C.TF_A, *C.TF_B))
    return J.with_columns(pl.when((pl.col("ms") >= a0) & (pl.col("ms") < a1)).then(pl.lit("A"))
                          .when((pl.col("ms") >= b0) & (pl.col("ms") < b1)).then(pl.lit("B")).otherwise(None).alias("part")).filter(pl.col("part").is_not_null())


def trait(J: pl.DataFrame, stat: str = "median", seed: int = C.SEED + 3000) -> dict:
    from ai_trader.research.microrep.common import spearman_trait

    agg = pl.col("basis_bp").median() if stat == "median" else pl.col("basis_bp").mean()
    g = J.group_by(["symbol", "part"]).agg(agg.alias("c"), pl.len().alias("n"), pl.col("basis_bp").std().alias("sd"))
    A = g.filter(pl.col("part") == "A").select("symbol", pl.col("c").alias("cA"), pl.col("n").alias("nA"), pl.col("sd").alias("sdA"))
    B = g.filter(pl.col("part") == "B").select("symbol", pl.col("c").alias("cB"), pl.col("n").alias("nB"), pl.col("sd").alias("sdB"))
    T = A.join(B, on="symbol", how="inner").filter((pl.col("nA") >= C.TF_MIN_H) & (pl.col("nB") >= C.TF_MIN_H)).sort("symbol")
    r = spearman_trait(T["cA"].to_numpy(), T["cB"].to_numpy(), C.RHO_H0, seed=seed)
    if r.get("rho") is None:
        return r | {"pass": False, "contra": False, "n_symbols": T.height, "verdict": "inconclusive", "p_perm": None, "p_fisher": None}
    r["pass_rule"] = bool(r["p_perm"] < 0.05 and r["rho"] >= C.RHO_MAT and r["fisher_lo90"] > C.RHO_H0)
    r["contra_rule"] = bool(r["p_lt_rho_min_fisher"] < 0.05)
    r["pass"], r["contra"] = r["pass_rule"], r["contra_rule"]
    r["verdict"] = "supports" if r["pass"] else "contradicts" if r["contra"] else "inconclusive"
    r["n_symbols"] = T.height
    r["per_symbol"] = {s: {"A": a, "B": b, "nA": na, "nB": nb} for s, a, b, na, nb in zip(T["symbol"], T["cA"], T["cB"], T["nA"], T["nB"], strict=True)}
    r["cross_symbol_sd_A"] = float(np.std(T["cA"].to_numpy(), ddof=1)) if T.height > 1 else None
    r["median_within_sd_A"] = float(np.median(T["sdA"].to_numpy())) if T.height else None
    return r


def run() -> dict:
    C.gate()
    J = part_frame(hourly())
    J.write_parquet(C.guard(C.OUT / "tf_basis_hourly.parquet"))
    prim = trait(J)
    arms = {"us_cash_only": trait(J.filter(pl.col("session") == "us_cash"), seed=C.SEED + 3010),
            "outside_us_cash": trait(J.filter(pl.col("session") != "us_cash"), seed=C.SEED + 3020),
            "mean_centre": trait(J, stat="mean", seed=C.SEED + 3030)}
    out = {"verdict": prim["verdict"], "pass_": prim["pass"], "contra": prim["contra"], "decisive_p": prim["p_perm"],
           "decisive_p_analytic": prim["p_fisher"] if prim.get("p_fisher") is not None else None, "primary": prim, "arms": arms,
           "hours": {p: int(J.filter(pl.col("part") == p).height) for p in ("A", "B")}}
    # the analytic companion is the Fisher p of rho > 0.3 (the registered null), not of rho > 0
    from scipy.stats import norm

    if prim.get("rho") is not None:
        se = 1.0 / np.sqrt(max(prim["n"] - 3, 1))
        out["decisive_p_analytic"] = float(norm.sf((np.arctanh(min(prim["rho"], 0.999999)) - np.arctanh(C.RHO_H0)) / se))
    C.save("res_tfctr.json", out)
    return out


if __name__ == "__main__":
    r = run()
    print(json.dumps(C.jsonable({k: r["primary"].get(k) for k in ("rho", "p_perm", "fisher_lo90", "n", "verdict")} | {"arms": {a: r["arms"][a].get("rho") for a in r["arms"]}}), indent=1))
