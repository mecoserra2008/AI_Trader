"""OPTMS statistics: H-OPTMS-1 / -5 / -7 tests, Holm, harsh readings, D-OPTMS-1 cost translation, H-OPTMS-2 (gated).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optms.stats   -> data/research/optms/results.json
Inputs: data/research/optms/{daily,liq,b7_decomp}.parquet and repro.json (written by prints / repro).
"""

from __future__ import annotations

import json
import math
from datetime import date, timedelta

import numpy as np
import polars as pl

from ai_trader.research.optms import common as C

SEGS = (("IS", "llm_in_sample"), ("HO", "clean_holdout"))
SEED = 20261229
B_BOOT = 2000


def load_daily() -> pl.DataFrame:
    return pl.read_parquet(C.OUT / "daily.parquet")


def series(D: pl.DataFrame, key: str, coin: str | None = None) -> pl.DataFrame:
    """Daily series of `key`: per coin, or BTC / ETH averaged over the coins present (NaN coin-days dropped)."""
    x = D.filter((pl.col("key") == key) & pl.col("value").is_not_nan())
    if coin is not None:
        x = x.filter(pl.col("coin") == coin)
    return x.group_by("day").agg(pl.col("value").mean().alias("v"), pl.col("n").sum().alias("n")).sort("day")


def seg_split(s: pl.DataFrame):
    return {sg: s.filter((pl.col("day") < C.CUT) == (sg == "IS")) for sg, _ in SEGS}


def test_series(s: pl.DataFrame, bar: float, lag: int = 5) -> dict:
    out = {}
    for sg, part in seg_split(s).items():
        r = C.nw_test(part["v"].to_numpy(), bar, lag)
        r["n_prints"] = int(part["n"].sum())
        r["first"], r["last"] = (str(part["day"].min()), str(part["day"].max())) if part.height else (None, None)
        out[sg] = r
    return out


def ar1(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(np.corrcoef(x[:-1], x[1:])[0, 1]) if len(x) > 10 else float("nan")


# ---------------------------------------------------------------- H-OPTMS-1
def optms1(D: pl.DataFrame) -> dict:
    R = {"primary": test_series(series(D, "p1|both|med_r"), C.BAR)}
    for coin in C.COINS:
        R[f"coin_{coin}"] = test_series(series(D, "p1|both|med_r", coin), C.BAR)
    arms = {"sell": "p1|sell|med_r", "buy": "p1|buy|med_r", "ratio_of_medians": "p1|both|ratio_of_medians", "d20-30": "arm|d20-30|both|med_r",
            "h07-09": "arm|h07-09|both|med_r", "s100-500k": "arm|s100-500k|both|med_r", "vs_volx": "p1|both|med_rv", "vs_blend": "p1|both|med_rb",
            "all_in_fees": "p1|both|med_r_all"}
    R["arms"] = {k: test_series(series(D, v), C.BAR) for k, v in arms.items()}
    R["arms_btc_sell"] = test_series(series(D, "p1|sell|med_r", "BTC"), C.BAR)
    # log version: mean of ln m over days with m > 0
    s = series(D, "p1|both|med_r")
    lg = s.filter(pl.col("v") > 0).with_columns(pl.col("v").log())
    R["log_version"] = {**test_series(lg, math.log(C.BAR)), "n_days_m_le_0": int((s["v"] <= 0).sum())}
    R["ar1_daily"] = {sg: ar1(p["v"].to_numpy()) for sg, p in seg_split(s).items()}
    R["levels"] = {}
    for coin in C.COINS:
        for k in ("med_e_pct", "med_q_pct", "med_e_vol"):
            ss = series(D, f"p1|both|{k}", coin)
            R["levels"][f"{coin}|{k}"] = {sg: float(p["v"].mean()) for sg, p in seg_split(ss).items()}
        for sd in ("sell", "buy"):
            ss = series(D, f"p1|{sd}|med_e_pct", coin)
            R["levels"][f"{coin}|{sd}|med_e_pct"] = {sg: float(p["v"].mean()) for sg, p in seg_split(ss).items()}
    return R


def buckets(D: pl.DataFrame) -> dict:
    out = {}
    b = D.filter(pl.col("key").str.starts_with("bk|") | pl.col("key").str.starts_with("bk2|"))
    b = b.with_columns(pl.when(pl.col("day") < C.CUT).then(pl.lit("IS")).otherwise(pl.lit("HO")).alias("seg"))
    g = (b.filter(pl.col("value").is_not_nan()).group_by("coin", "seg", "key")
         .agg(pl.col("value").mean().alias("mean_daily_median"), pl.len().alias("days"), pl.col("n").sum().alias("prints")))
    for r in g.iter_rows(named=True):
        out[f"{r['coin']}|{r['seg']}|{r['key']}"] = {"v": r["mean_daily_median"], "days": r["days"], "prints": r["prints"]}
    return out


def shares(D: pl.DataFrame) -> dict:
    c = D.filter(pl.col("key").str.starts_with("cnt|"))
    c = c.with_columns(pl.when(pl.col("day") < C.CUT).then(pl.lit("IS")).otherwise(pl.lit("HO")).alias("seg"))
    t = c.group_by("coin", "seg", "key").agg(pl.col("value").sum()).sort("coin", "seg", "key")
    out = {}
    for (coin, seg), g in t.group_by("coin", "seg"):
        d = dict(zip(g["key"].to_list(), g["value"].to_list(), strict=True))
        o = {"prints": d["cnt|n_all"], "notional_usd": d["cnt|N_all"]}
        for nm in ("block", "combo", "block_or_combo", "liq", "big", "jump", "screen"):
            o[f"share_prints_{nm}"] = d[f"cnt|n_{nm}"] / d["cnt|n_all"]
            o[f"share_notional_{nm}"] = d[f"cnt|N_{nm}"] / d["cnt|N_all"]
        out[f"{coin}|{seg}"] = o
    sep = D.filter(pl.col("key").str.starts_with("sep|") & pl.col("value").is_not_nan())
    sep = sep.with_columns(pl.when(pl.col("day") < C.CUT).then(pl.lit("IS")).otherwise(pl.lit("HO")).alias("seg"))
    for r in sep.group_by("coin", "seg", "key").agg(pl.col("value").mean(), pl.col("n").sum()).iter_rows(named=True):
        out[f"{r['coin']}|{r['seg']}|{r['key']}"] = {"mean_daily_median": r["value"], "prints": r["n"]}
    return out


# ---------------------------------------------------------------- H-OPTMS-7
def optms7(D: pl.DataFrame) -> dict:
    R = {"primary": test_series(series(D, "o7|put|all|mean_gap"), 0.5)}
    for coin in C.COINS:
        R[f"coin_{coin}"] = test_series(series(D, "o7|put|all|mean_gap", coin), 0.5)
    for k in ("o7|call|all|mean_gap", "o7|put|t2-10|mean_gap", "o7|put|t10-45|mean_gap", "o7|put|t>45|mean_gap", "o7|put|all|mean_gap_unclipped"):
        R[k] = test_series(series(D, k), 0.5)
    return R


# ---------------------------------------------------------------- H-OPTMS-5
def _rev(g: pl.DataFrame) -> float:
    den = g["c0"].sum()
    return float(g["num"].sum() / den) if den > 0 else float("nan")


def optms5() -> dict:
    L = pl.read_parquet(C.OUT / "liq.parquet")
    R = {"n_liq": L.height}
    m = L.filter(pl.col("e_liq").is_finite() & pl.col("e_match").is_finite() & (pl.col("n_match") >= 1)).with_columns(
        (pl.col("e_liq") - 2 * pl.col("e_match")).alias("D"))
    rv = L.filter(pl.col("e_liq").is_finite() & (pl.col("e_liq") > 0) & (pl.col("n_post") >= 1) & pl.col("iv1").is_finite()).with_columns(
        pl.col("e_liq").alias("c0"), (pl.col("side") * (pl.col("iv_liq") - pl.col("iv1"))).alias("num"))
    rng = np.random.default_rng(SEED)
    for sg, _ in SEGS:
        isd = (pl.col("day") < C.CUT) if sg == "IS" else (pl.col("day") >= C.CUT)
        mm, rr = m.filter(isd), rv.filter(isd)
        daily = mm.group_by("day").agg(pl.col("D").mean().alias("v"), pl.len().alias("n")).sort("day")
        t = C.nw_test(daily["v"].to_numpy(), 0.0, 5)
        days = rr["day"].unique().sort().to_list()
        by = {k[0]: g for k, g in rr.group_by("day")}
        sums = np.array([[by[d]["num"].sum(), by[d]["c0"].sum()] for d in days]) if days else np.zeros((0, 2))
        rev = _rev(rr)
        boots = []
        for _ in range(B_BOOT):
            idx = rng.integers(0, len(days), len(days))
            s = sums[idx].sum(0)
            boots.append(s[0] / s[1] if s[1] > 0 else np.nan)
        boots = np.array(boots)
        p_rev = float(np.mean(boots < 0.5)) if len(days) else float("nan")
        p_rev_up = float(np.mean(boots >= 0.5)) if len(days) else float("nan")
        ms = mm.filter(pl.col("e_match_size").is_finite())
        R[sg] = {"ratio_part": t, "n_matched": mm.height, "n_unmatched": int(L.filter(isd).height - mm.height),
                 "ratio_of_sums": float(mm["e_liq"].sum() / mm["e_match"].sum()) if mm.height else None,
                 "median_e_liq": float(mm["e_liq"].median()) if mm.height else None, "median_e_match": float(mm["e_match"].median()) if mm.height else None,
                 "median_D": float(mm["D"].median()) if mm.height else None,
                 "size_matched": {"n": ms.height, "ratio_of_sums": float(ms["e_liq"].sum() / ms["e_match_size"].sum()) if ms.height else None,
                                  "median_ratio_inputs": [float(ms["e_liq"].median()), float(ms["e_match_size"].median())] if ms.height else None},
                 "rev": rev, "rev_ci90": [float(np.nanquantile(boots, 0.05)), float(np.nanquantile(boots, 0.95))] if len(days) else None,
                 "n_rev": rr.height, "rev_days": len(days), "p_rev": p_rev, "p_rev_upper": p_rev_up,
                 "p_iut": float(max(t["p_gt"], p_rev)) if np.isfinite(t["p_gt"]) else float("nan"),
                 "per_coin": {c: {"n": mm.filter(pl.col("coin") == c).height, "mean_D": float(mm.filter(pl.col("coin") == c)["D"].mean())
                                  if mm.filter(pl.col("coin") == c).height else None, "rev": _rev(rr.filter(pl.col("coin") == c))} for c in C.COINS}}
    return R


def v5(seg: dict, p_used: float) -> str:
    t = seg["ratio_part"]
    if np.isfinite(t["mean"]) and t["mean"] > 0 and seg["rev"] >= 0.5 and p_used < 0.05:
        return "supports"
    if (np.isfinite(t["mean"]) and t["mean"] < 0 and t["p_lt"] < 0.05) or (seg["rev"] < 0.5 and seg["p_rev_upper"] < 0.05):
        return "contradicts"
    return "inconclusive"


# ---------------------------------------------------------------- D-OPTMS-1 and H-OPTMS-2
def tbill_at(day: date, tb: dict) -> float:
    k = (day - date(1970, 1, 1)).days
    """Last value <= day; flat-extended before the first key (PAYSCAN's convention, payscan.common.tbill_day)."""
    keys = [int(x) for x in tb if int(x) <= k]
    return float(tb[str(max(keys))]) if keys else float(tb[str(min(int(x) for x in tb))])


def cost_translation(o1: dict, D: pl.DataFrame, repro: dict) -> dict:
    dec = pl.read_parquet(C.OUT / "b7_decomp.parquet").drop_nulls("H_cal")
    btc_both = test_series(series(D, "p1|both|med_r", "BTC"), C.BAR)
    btc_sell = test_series(series(D, "p1|sell|med_r", "BTC"), C.BAR)
    tard = repro["d_tardis"]["BTC"]
    rec = [r for r in repro["e_recorder"]["rows"] if r["coin"] == "BTC" and r.get("n", 0) >= 5]
    rates = {"registered_both": {sg: btc_both[sg]["mean"] for sg, _ in SEGS}, "registered_sell": {sg: btc_sell[sg]["mean"] for sg, _ in SEGS},
             # sensitivity (post hoc, not registered; disclosed): real-quote bases from D-OPTMS-0 (d) / (e)
             "post_hoc_tardis_scheduled_seller": {sg: tard["cell_med_half_over_qhat"] for sg, _ in SEGS},
             "post_hoc_tardis_taker_vs_real_mid": {sg: tard["cell_med_half_over_qhat"] * tard["med_r_vs_mid0"] for sg, _ in SEGS},
             "post_hoc_recorder_dec2026": {sg: float(np.mean([r["med_half_over_qhat"] for r in rec])) if rec else None for sg, _ in SEGS}}
    out = {"rates": rates, "break_even_r_star": repro["a_payscan"]["r_star"]}
    for nm, rr in rates.items():
        o = {}
        for sg, _ in SEGS:
            for scope, d0 in (("all", date(2000, 1, 1)), ("from_2024-11-21", C.FIRST_DAY)):
                x = dec.filter((pl.col("entry") >= d0) & ((pl.col("entry") < C.CUT) == (sg == "IS")))
                if x.height == 0 or rr[sg] is None:
                    continue
                cost = x["C_ns"] + rr[sg] * x["H_cal"]
                o[f"{sg}|{scope}"] = {"n": x.height, "cost_eff_pct": float(cost.mean() * 100), "gross_pct": float(x["gross"].mean() * 100),
                                      "C_ns_pct": float(x["C_ns"].mean() * 100), "H_cal_pct": float(x["H_cal"].mean() * 100),
                                      "payscan_blend_pct": float((x["C_ns"] + 0.5 * (x["H_cal"] + x["H_volx"])).mean() * 100)}
        out[nm] = o
    return out


def optms2(D: pl.DataFrame, n_opt: int) -> dict:
    from ai_trader.research.vols_study import deflated_sharpe

    dec = pl.read_parquet(C.OUT / "b7_decomp.parquet").drop_nulls("H_cal").sort("entry")
    tb = json.loads((C.ROOT / "data" / "research" / "payscan" / "tbill.json").read_text())
    res = {}
    for side_key, key in (("sell", "p1|sell|med_r"), ("both", "p1|both|med_r")):
        s = series(D, key, "BTC")
        days, vals = s["day"].to_list(), s["v"].to_numpy()
        is_mean = float(np.mean(vals[np.array([d < C.CUT for d in days])]))
        rows = []
        for r in dec.iter_rows(named=True):
            E = r["entry"]
            prior = vals[np.array([d < E for d in days])] if days else np.array([])
            if E < date(2024, 12, 21) or len(prior) < 20:
                rwf, extrap = is_mean, True
            else:
                rwf, extrap = float(np.mean(prior)), False
            cash = tbill_at(E, tb) * 7 / 365 * r["im_entry"] / r["notional"]
            net = r["gross"] - r["C_ns"] - rwf * r["H_cal"] - cash
            rows.append({"entry": E, "net": net, "r_wf": rwf, "extrap": extrap, "cash": cash})
        f = pl.DataFrame(rows)
        o = {}
        for sg, _ in SEGS:
            x = f.filter((pl.col("entry") < C.CUT) == (sg == "IS"))
            t = C.nw_test(x["net"].to_numpy(), 0.0, 4)
            t["mean_pct"] = t["mean"] * 100
            t["share_extrapolated"] = float(x["extrap"].mean()) if x.height else None
            t["mean_cash_pct"] = float(x["cash"].mean() * 100) if x.height else None
            t["mean_r_wf"] = float(x["r_wf"].mean()) if x.height else None
            if sg == "IS":
                t["dsr"] = deflated_sharpe(x["net"].to_numpy(), n_opt, 0.025444442623533226, 52).get("dsr")
            o[sg] = t
            xm = x.filter(~pl.col("extrap"))
            o[f"{sg}_measured_only"] = {**C.nw_test(xm["net"].to_numpy(), 0.0, 4), "n_trades": xm.height}
        o["tier3a"] = bool(np.isfinite(o["IS"]["p_gt"]) and o["IS"]["p_gt"] < 0.15 and o["HO"]["mean"] > 0)
        res[side_key] = o
    return res


def run() -> dict:
    from ai_trader.research import ledger

    D = load_daily()
    repro = json.loads((C.OUT / "repro.json").read_text())
    n_opt, n_prog = ledger.n_trials("OPTIONS"), ledger.n_trials("PROGRAM")
    R = {"n_trials_OPTIONS": n_opt, "n_trials_PROGRAM": n_prog, "OPTMS-1": optms1(D), "OPTMS-7": optms7(D), "OPTMS-5": optms5(),
         "buckets": buckets(D), "shares": shares(D)}
    o1, o7, o5 = R["OPTMS-1"]["primary"], R["OPTMS-7"]["primary"], R["OPTMS-5"]
    p_is = {"H-OPTMS-1": o1["IS"]["p_lt"], "H-OPTMS-5": o5["IS"]["p_iut"], "H-OPTMS-7": o7["IS"]["p_gt"]}
    # gate for H-OPTMS-2: H-OPTMS-1 IS verdict with Holm over the three (and four if it opens: Holm can only rise, recomputed)
    h3 = C.holm(p_is)
    v1_is = C.seg_verdict(o1["IS"]["mean"], h3["H-OPTMS-1"], o1["IS"]["p_gt"], True, C.BAR)
    R["gate_OPTMS-2_open"] = v1_is == "supports"
    if R["gate_OPTMS-2_open"]:
        R["OPTMS-2"] = optms2(D, n_opt)
        p_is["H-OPTMS-2"] = R["OPTMS-2"]["sell"]["IS"]["p_gt"]
    holm_is = C.holm(p_is)
    p_ho = {"H-OPTMS-1": o1["HO"]["p_lt"], "H-OPTMS-5": o5["HO"]["p_iut"], "H-OPTMS-7": o7["HO"]["p_gt"]}
    if "OPTMS-2" in R:
        p_ho["H-OPTMS-2"] = R["OPTMS-2"]["sell"]["HO"]["p_gt"]
    holm_ho = C.holm(p_ho)
    V = {}
    V["H-OPTMS-1"] = {"IS": C.seg_verdict(o1["IS"]["mean"], holm_is["H-OPTMS-1"], o1["IS"]["p_gt"], True, C.BAR),
                      "HO": C.seg_verdict(o1["HO"]["mean"], o1["HO"]["p_lt"], o1["HO"]["p_gt"], True, C.BAR)}
    V["H-OPTMS-7"] = {"IS": C.seg_verdict(o7["IS"]["mean"], holm_is["H-OPTMS-7"], o7["IS"]["p_lt"], False, 0.5),
                      "HO": C.seg_verdict(o7["HO"]["mean"], o7["HO"]["p_gt"], o7["HO"]["p_lt"], False, 0.5)}
    V["H-OPTMS-5"] = {"IS": v5(o5["IS"], holm_is["H-OPTMS-5"]), "HO": v5(o5["HO"], o5["HO"]["p_iut"])}
    if "OPTMS-2" in R:
        o2 = R["OPTMS-2"]["sell"]
        V["H-OPTMS-2"] = {"IS": C.seg_verdict(o2["IS"]["mean"], holm_is["H-OPTMS-2"], o2["IS"]["p_lt"], False, 0.0),
                          "HO": C.seg_verdict(o2["HO"]["mean"], o2["HO"]["p_gt"], o2["HO"]["p_lt"], False, 0.0)}
    for k in V:
        V[k]["overall"] = C.overall(V[k]["IS"], V[k]["HO"])
    R["verdicts"] = V
    R["holm_is"], R["holm_ho"], R["p_is_raw"], R["p_ho_raw"] = holm_is, holm_ho, p_is, p_ho
    R["harsh"] = {k: {"sidak_options_is": C.sidak(p_is[k], n_opt), "sidak_program_is": C.sidak(p_is[k], n_prog),
                      "sidak_options_ho": C.sidak(p_ho[k], n_opt), "sidak_program_ho": C.sidak(p_ho[k], n_prog)} for k in p_is}
    R["flag_mark_vs_mid"] = repro["d_tardis"]["flag_mark_vs_mid_gt_0p3"]
    R["D-OPTMS-1"] = cost_translation(R["OPTMS-1"], D, repro)
    ct = R["D-OPTMS-1"]["registered_sell"]["IS|all"]
    R["reopen_condition_met"] = bool(V["H-OPTMS-1"]["IS"] == "supports" and ct["cost_eff_pct"] < 0.397)
    (C.OUT / "results.json").write_text(json.dumps(R, indent=1, default=str))
    return R


if __name__ == "__main__":
    r = run()
    print(json.dumps({"verdicts": r["verdicts"], "holm_is": r["holm_is"], "gate": r["gate_OPTMS-2_open"], "reopen": r["reopen_condition_met"],
                      "flag": r["flag_mark_vs_mid"]}, default=str))
    print(json.dumps(r["OPTMS-1"]["primary"], default=str))
