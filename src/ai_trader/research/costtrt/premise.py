"""COSTTRT premise step D-COSTTRT-P (charter v3 PS-1; committed before the registration): comparators from live code, the
proxies inherited from COSTAUD, eligibility counts per trait, unit and part, metric sanity on synthetic extremes, and the
power of each persistence test from the counts. Counts and mechanics only: no per-unit cost, rank or correlation.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.costtrt.premise comparators|counts|sanity|power|all
"""

from __future__ import annotations

import json
import math
import re
import sys

import numpy as np
import polars as pl
import yaml

from ai_trader.research.costaud import common as CA
from ai_trader.research.costtrt import common as C


def _line(path, pattern: str) -> list[int]:
    txt = (C.ROOT / path).read_text(encoding="utf-8").splitlines()
    return [i + 1 for i, s in enumerate(txt) if re.search(pattern, s)]


# ====================================================================== (a) comparators
def comparators() -> dict:
    from ai_trader.agent import trend_sleeves as TS

    fees = yaml.safe_load((C.ROOT / "config" / "fees.yaml").read_text(encoding="utf-8"))
    risk = yaml.safe_load((C.ROOT / "config" / "risk.yaml").read_text(encoding="utf-8"))
    ls = risk["live_small"]
    checks = {
        "crypto_slippage_2.0": fees["classes"]["crypto"]["slippage_bps"] == 2.0,
        "tradfi_slippage_2.0": fees["classes"]["tradfi"]["slippage_bps"] == 2.0,
        "no_symbol_overrides": not fees.get("symbols"),
        "peg_slip_1.3": (ls["entry"]["slip_bps"], risk["paper_entry"]["slip_bps"]) == (1.3, 1.3),
        "peg_window_15": (ls["entry"]["window_min"], risk["paper_entry"]["window_min"], TS.PEG_WINDOW_MIN) == (15, 15, 15.0),
        "stop_slip_tiers_10_25_60": [t["stop_slip_bps"] for t in ls["tiers"]] == [10, 25, 60],
        "costaud_constants_unchanged": (CA.SLIP_BPS, CA.PEG_SLIP_BPS, CA.PEG_WINDOW_C, [t["stop_slip"] for t in CA.TIERS]) == (2.0, 1.3, 300, [10.0, 25.0, 60.0]),
    }
    lines = {
        "config/fees.yaml crypto slippage_bps": _line("config/fees.yaml", r"^\s+slippage_bps: 2\.0\s+# per market leg"),
        "config/fees.yaml tradfi slippage_bps": _line("config/fees.yaml", r"^\s+slippage_bps: 2\.0\s+# not yet measured"),
        "config/fees.yaml symbols": _line("config/fees.yaml", r"^symbols:"),
        "config/risk.yaml slip_bps": _line("config/risk.yaml", r"slip_bps: 1\.3"),
        "config/risk.yaml window_min": _line("config/risk.yaml", r"window_min: 15"),
        "config/risk.yaml tiers stop_slip_bps": _line("config/risk.yaml", r"stop_slip_bps: (10|25|60)\}"),
        "agent/trend_sleeves.py PEG_WINDOW_MIN": _line("src/ai_trader/agent/trend_sleeves.py", r"^PEG_WINDOW_MIN"),
        "crates/at-risk/src/fees.rs symbol override": _line("crates/at-risk/src/fees.rs", r"symbols"),
    }
    out = {"checks": checks, "pass": all(checks.values()), "lines": lines,
           "values": {"fees_classes": fees["classes"], "fees_symbols": fees.get("symbols"), "live_entry": ls["entry"],
                      "paper_entry": risk["paper_entry"], "tiers": ls["tiers"]}}
    C.save("premise_comparators.json", out)
    return out


# ====================================================================== (c) counts
def _counts(df: pl.DataFrame, unit: str, value: str, min_n: int, subparts: bool = True) -> dict:
    d = df.filter(pl.col(value).is_not_null() & pl.col(value).is_not_nan())
    d = d.with_columns(pl.Series("part", C.part_of(d["t"].to_numpy())), pl.Series("sub", C.subpart_of(d["t"].to_numpy())),
                       (pl.col("t") // C.MS_D).alias("day"))
    c = d.group_by(unit, "part").agg(pl.len().alias("n"))
    a = set(c.filter((pl.col("part") == "A") & (pl.col("n") >= min_n))[unit])
    b = set(c.filter((pl.col("part") == "B") & (pl.col("n") >= min_n))[unit])
    out = {"rows_A": int((d["part"] == "A").sum()), "rows_B": int((d["part"] == "B").sum()),
           "days_A": int(d.filter(pl.col("part") == "A")["day"].n_unique()), "days_B": int(d.filter(pl.col("part") == "B")["day"].n_unique()),
           "units_A": len(a), "units_B": len(b), "eligible": len(a & b), "min_n": min_n}
    if "tier" in d.columns:
        el = d.filter(pl.col(unit).is_in(sorted(a & b)))
        out["eligible_by_tier"] = {str(k): int(v) for k, v in el.group_by("tier").agg(pl.col(unit).n_unique()).sort("tier").iter_rows()}
    if subparts:
        cs = d.group_by(unit, "sub").agg(pl.len().alias("n"))
        b1 = set(cs.filter((pl.col("sub") == "B1") & (pl.col("n") >= min_n // 2))[unit])
        b2 = set(cs.filter((pl.col("sub") == "B2") & (pl.col("n") >= min_n // 2))[unit])
        out["eligible_B1_B2_half_min"] = len(b1 & b2)
    return out


def counts() -> dict:
    out = {}
    tk = pl.read_parquet(C.DATA / "taker.parquet")
    out["TAKSLIP"] = _counts(tk, "unit", "slip", C.MIN_TAKER)
    pg = pl.read_parquet(C.DATA / "peg.parquet")
    out["PEGCOST"] = _counts(pg, "unit", "cost", C.MIN_PEG)
    p4 = pl.read_parquet(C.DATA / "peg4h.parquet")
    out["PEGCOST_4h"] = _counts(p4, "symbol", "cost", C.MIN_PEG4H)
    tf = pl.read_parquet(C.DATA / "tf.parquet")
    out["TFSLIP"] = _counts(tf, "symbol", "slip", C.MIN_TF)
    tfb = tf.filter(pl.col("slip").is_not_nan() & (pl.Series(C.part_of(tf["t"].to_numpy())) == "B"))
    cs = tfb.group_by("symbol", "session").agg(pl.len().alias("n"))
    full = cs.filter(pl.col("n") >= C.MIN_TF_SESSION).group_by("symbol").agg(pl.len().alias("k")).filter(pl.col("k") == 4)
    out["TFSLIP"]["session_arm_symbols_B"] = full.height
    st = pl.read_parquet(C.DATA / "stop.parquet", columns=["unit", "tier", "t", "slip"])
    out["STOPSLIP"] = _counts(st, "unit", "slip", C.MIN_STOP)
    sm = pl.read_parquet(C.DATA / "stop_mid.parquet", columns=["unit", "tier", "t", "slip"])
    out["STOPSLIP_mid"] = _counts(sm, "unit", "slip", C.MIN_STOP)
    # PEGWIN: coins (symbol level) with >= MIN_PEGWIN tiered peg decisions per part in COSTAUD's 15-min peg (proxy of the
    # common sample, which needs the re-simulation; the final count is reported with the result)
    pgs = pg.with_columns(pl.col("unit").str.split("|").list.first().alias("coin"))
    out["PEGWIN_proxy"] = _counts(pgs, "coin", "cost", C.MIN_PEGWIN, subparts=False)
    C.save("premise_counts.json", out)
    return out


# ====================================================================== (d) metric sanity (synthetic extremes)
def sanity() -> dict:
    rng = np.random.default_rng(1)
    res = {}
    res["rho_constant_is_nan"] = bool(np.isnan(C.rank_rho(np.ones(20), rng.normal(size=20))))
    res["rho_ties_finite"] = bool(np.isfinite(C.rank_rho(np.r_[np.ones(10), np.zeros(10)], rng.normal(size=20))))
    res["rho_tiny_n_nan"] = bool(np.isnan(C.rank_rho([1, 2], [2, 1])))
    x = rng.normal(size=50)
    res["perfect_rank_rho_1"] = abs(C.rank_rho(x, np.exp(x)) - 1) < 1e-12
    d = C.unit_boot(x, x + rng.normal(scale=0.1, size=50), reps=500)
    res["boot_finite"] = bool(len(d) == 500)
    res["boot_empty_summary"] = C.boot_summary(np.array([]))["p_le_bar"] is None
    r = C.trait_rule(0.9, {"p_le_bar": 0.001, "p95": 0.95}, {"p_le_bar": 0.2, "p95": 0.95})
    res["rule_uses_max_p"] = r["verdict"] == "inconclusive" and r["p_decisive"] == 0.2
    r = C.trait_rule(float("nan"), {"p_le_bar": None, "p95": None}, None)
    res["rule_nan_inconclusive"] = r["verdict"] == "inconclusive"
    m = C.mae_arm(np.ones(10), np.ones(10), np.ones(10), reps=100)
    res["mae_zero_denominator_no_pass"] = (m["pass"] is False)
    m = C.mae_arm([], [], [], reps=10)
    res["mae_empty_no_pass"] = m["pass"] is False
    res["wq_zero_weights_nan"] = bool(np.isnan(C.weighted_quantile_sorted(np.arange(5.0), np.zeros(5), 0.95)))
    v = np.sort(rng.normal(size=1001))
    res["wq_unit_weights_eq_inverted_cdf"] = C.weighted_quantile_sorted(v, np.ones(1001), 0.95) == float(np.quantile(v, 0.95, method="inverted_cdf"))
    res["pass"] = all(bool(v) for v in res.values())
    C.save("premise_sanity.json", res)
    return res


# ====================================================================== (e) power from the counts (Fisher z, Bonett-Wright SE)
def power_rule(n: int, rho_true: float) -> float | None:
    """P(rho_hat >= 0.5 and lower 10 % bound > 0.3) for a Spearman on n units when the true rank correlation is rho_true;
    normal approximation on Fisher z with the Bonett-Wright SE sqrt((1 + r^2 / 2) / (n - 3))."""
    from scipy.stats import norm

    if n is None or n < 5:
        return None
    se = math.sqrt((1 + rho_true**2 / 2) / (n - 3))
    z_need = max(math.atanh(0.5), math.atanh(C.LOW_BAR) + norm.ppf(0.9) * se)
    return float(1 - norm.cdf((z_need - math.atanh(rho_true)) / se))


def power() -> dict:
    cnt = C.load("premise_counts.json")
    out = {}
    for k in ("TAKSLIP", "PEGCOST", "PEGCOST_4h", "TFSLIP", "STOPSLIP"):
        n = cnt[k]["eligible"]
        out[k] = {"n": n, **{f"rho_{r}": power_rule(n, r) for r in (0.6, 0.65, 0.7, 0.8)}}
    out["note"] = ("Power at the true rank correlation of the MEASURED per-unit statistic. Noisy unit statistics (p95 of stop "
                   "slips, thin Part A) attenuate the measured correlation below the latent trait's; that is not modelled. "
                   "H-TRT-PEGWIN: no outcome-free pilot of the paired difference exists; IDEATION-5's SE guess (0.08 bp) is used.")
    C.save("premise_power.json", out)
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    fns = {"comparators": comparators, "counts": counts, "sanity": sanity, "power": power}
    todo = list(fns) if what == "all" else [what]
    for k in todo:
        print(k, json.dumps(C.jsonable(fns[k]()), indent=1)[:4000])
    sys.exit(0)
