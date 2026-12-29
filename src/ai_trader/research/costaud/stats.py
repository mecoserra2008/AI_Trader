"""COSTAUD pass 3: the registered statistics (block COSTAUD) from data/research/costaud/meas/full/. Light.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.costaud.stats
"""

from __future__ import annotations

import json
import sys

import numpy as np
import polars as pl

from ai_trader.research.costaud import common as C
from ai_trader.research.costaud.premise import session_of

BASE = C.MEAS / "full"
MID, ILL = 1, 2


def _load(kind: str) -> pl.DataFrame:
    fs = sorted((BASE / kind).glob("*.parquet"))
    return pl.concat([pl.read_parquet(f) for f in fs], how="diagonal_relaxed")


def taker() -> pl.DataFrame:
    T = _load("taker")
    return T.with_columns(pl.Series("part", C.part_of(T["t"].to_numpy())), (pl.col("t") // C.MS_D).alias("day"),
                          ((pl.col("t") // C.MS_H) % 24).alias("hour"))


def _mean_test(y, day, sym, mu0) -> dict:
    return C.t_test(C.cluster2_mean(y, day, sym), mu0)


def _part_tests(df: pl.DataFrame, col: str, mu0: float, g1: str = "day", g2: str = "symbol") -> dict:
    out = {}
    for p in ("A", "B"):
        g = df.filter((pl.col("part") == p) & pl.col(col).is_not_nan() & pl.col(col).is_not_null())
        out[p] = _mean_test(g[col].to_numpy(), g[g1].to_numpy(), g[g2].to_numpy(), mu0) if g.height else {"n": 0, "p_gt": None, "p_lt": None}
    return out


def _tier_rule(per_tier: dict, holm_within: bool = True) -> dict:
    """At least one of the tiers: per tier the decisive p = max over parts of p_gt; Holm over the tiers; a tier supports iff
    its Holm-adjusted decisive p < 0.05 (both parts then pass); a tier contradicts iff any part has raw p_lt < 0.05.
    The id supports iff any tier supports; contradicts iff every tier contradicts; else inconclusive. Its decisive p (for
    the secondaries' Holm) is the smallest Holm-adjusted tier p."""
    dec = {k: (max(v["A"]["p_gt"], v["B"]["p_gt"]) if v["A"].get("p_gt") is not None and v["B"].get("p_gt") is not None else None)
           for k, v in per_tier.items()}
    adj = C.holm(dec) if holm_within else dec
    tv = {}
    for k, v in per_tier.items():
        pa = adj.get(k)
        contra = any((v[p].get("p_lt") is not None and v[p]["p_lt"] < 0.05) for p in ("A", "B"))
        tv[k] = "supports" if (pa is not None and pa < 0.05) else ("contradicts" if contra else "inconclusive")
        for p in ("A", "B"):
            v[p]["verdict"] = C.part_verdict(v[p].get("p_gt"), v[p].get("p_lt"))
    if any(x == "supports" for x in tv.values()):
        verdict = "supports"
    elif tv and all(x == "contradicts" for x in tv.values()):
        verdict = "contradicts"
    else:
        verdict = "inconclusive"
    ps = [x for x in adj.values() if x is not None]
    return {"decisive_raw": dec, "decisive_holm_within": adj, "tier_verdicts": tv, "verdict": verdict, "p_id": min(ps) if ps else None}


# ====================================================================== H-AUD-SLIPT (primary)
def slipt(T: pl.DataFrame) -> dict:
    cr = T.filter((pl.col("cls") == "crypto") & pl.col("slip").is_not_nan())
    per = {name: _part_tests(cr.filter(pl.col("tier") == code), "slip", C.SLIP_BPS) for name, code in (("mid", MID), ("illiquid", ILL))}
    rule = _tier_rule(per)
    desc = {}
    for code, name in enumerate(C.TIER_NAMES):
        g = cr.filter(pl.col("tier") == code)
        if g.height == 0:
            continue
        both = np.r_[g["slip_buy"].to_numpy(), g["slip_sell"].to_numpy()]
        desc[name] = {"n": g.height, "symbols": g["symbol"].n_unique(), "mean": float(g["slip"].mean()), "median": float(g["slip"].median()),
                      "hs_mean": float(g["hs_fill"].mean()), "walk_mean": float(g["walk_buy"].mean()),
                      "one_side_p90": float(np.nanquantile(both, 0.9)), "one_side_p99": float(np.nanquantile(both, 0.99)),
                      "share_span_lt25": float((g["span_fill"] < 25).mean()),
                      "by_part": {p: {"n": int(x.height), "mean": float(x["slip"].mean()), "symbols": int(x["symbol"].n_unique())}
                                  for p in ("A", "B") for x in [g.filter(pl.col("part") == p)] if x.height}}
        if name == "liquid":
            desc[name]["tests_vs_2bp"] = _part_tests(g, "slip", C.SLIP_BPS)
    hours = (cr.filter(pl.col("tier") >= 0).group_by("tier", "hour").agg(pl.len().alias("n"), pl.col("slip").mean().alias("mean"),
             pl.col("slip").quantile(0.9).alias("p90")).sort("tier", "hour"))
    nodup = cr.filter(~pl.Series(C.in_dup(cr["t"].to_numpy())))
    rob = {"without_dup_window": {name: _part_tests(nodup.filter(pl.col("tier") == code), "slip", C.SLIP_BPS) for name, code in (("mid", MID), ("illiquid", ILL))}}
    # equal weight per symbol-day (each symbol-day's mean), day-clustered
    sd = cr.filter(pl.col("tier").is_in([MID, ILL])).group_by("tier", "symbol", "day", "part").agg(pl.col("slip").mean())
    rob["symbol_day_means"] = {name: _part_tests(sd.filter(pl.col("tier") == code), "slip", C.SLIP_BPS) for name, code in (("mid", MID), ("illiquid", ILL))}
    # the per-symbol table (for symbol overrides)
    per_sym = (cr.filter(pl.col("tier") >= 0).group_by("symbol", "tier").agg(pl.len().alias("n"), pl.col("slip").mean().alias("mean"))
               .filter(pl.col("n") >= 200).sort("mean", descending=True))
    return {"tests": per, "rule": rule, "desc": desc, "hours": hours.to_dicts(), "robustness": rob, "per_symbol_top": per_sym.head(30).to_dicts(),
            "per_symbol_n": per_sym.height, "per_symbol_share_gt2": float((per_sym["mean"] > 2).mean()) if per_sym.height else None}


# ====================================================================== H-AUD-SLIPT-S (stop p99 vs the tier budget)
def _stops(kind: str, T: pl.DataFrame) -> pl.DataFrame:
    S = _load(kind).filter(pl.col("j") >= 0)
    S = S.join(T.select("symbol", "i", "tier", "cls"), on=["symbol", "i"], how="left")
    tms = C.ms(C.DAY0) + S["j"].to_numpy().astype(np.int64) * C.S3
    return S.with_columns(pl.Series("t_trig", tms), pl.Series("part", C.part_of(tms)), (pl.Series(tms) // C.MS_D).alias("day"))


def slipt_s(T: pl.DataFrame) -> dict:
    S = _stops("stop", T)
    cr = S.filter((pl.col("cls") == "crypto") & pl.col("slip").is_not_nan())
    per = {}
    for name, code in (("mid", MID), ("illiquid", ILL)):
        budget = C.TIERS[code]["stop_slip"]
        e = {}
        for p in ("A", "B"):
            g = cr.filter((pl.col("tier") == code) & (pl.col("part") == p))
            b = C.boot_quantile(g["slip"].to_numpy(), g["day"].to_numpy(), 0.99, reps=2000)
            pg, pl_ = C.boot_p(b.pop("draws"), budget)
            e[p] = {**b, "budget": budget, "p_gt": pg, "p_lt": pl_, "mean": float(g["slip"].mean()) if g.height else None,
                    "p90": float(g["slip"].quantile(0.9)) if g.height else None, "share_gt_budget": float((g["slip"] > budget).mean()) if g.height else None}
        per[name] = e
    rule = _tier_rule(per)
    desc = {}
    for code, name in enumerate(C.TIER_NAMES):
        g = cr.filter(pl.col("tier") == code)
        if g.height:
            desc[name] = {"n": g.height, "mean": float(g["slip"].mean()), "mean_vs_2bp": _part_tests(g, "slip", C.SLIP_BPS),
                          "p90": float(g["slip"].quantile(0.9)), "p99": float(g["slip"].quantile(0.99)), "p999": float(g["slip"].quantile(0.999)),
                          "by_k": g.group_by("k").agg(pl.len().alias("n"), pl.col("slip").mean().alias("mean"), pl.col("slip").quantile(0.99).alias("p99")).sort("k").to_dicts(),
                          "budget": C.TIERS[code]["stop_slip"], "share_gt_budget": float((g["slip"] > C.TIERS[code]["stop_slip"]).mean())}
    Sm = _stops("stop_mid", T)
    crm = Sm.filter((pl.col("cls") == "crypto") & pl.col("slip").is_not_nan())
    rob = {name: {"n": int(x.height), "mean": float(x["slip"].mean()), "p99": float(x["slip"].quantile(0.99))}
           for code, name in enumerate(C.TIER_NAMES) for x in [crm.filter(pl.col("tier") == code)] if x.height}
    allS = _load("stop")
    cens = {"sims": allS.height, "triggered": int((allS["j"] >= 0).sum())}
    hours = cr.with_columns(((pl.col("t_trig") // C.MS_H) % 24).alias("hour")).group_by("tier", "hour").agg(
        pl.len().alias("n"), pl.col("slip").mean().alias("mean"), pl.col("slip").quantile(0.99).alias("p99")).sort("tier", "hour")
    return {"tests": per, "rule": rule, "desc": desc, "mid_trigger_robustness": rob, "counts": cens, "hours": hours.to_dicts()}


# ====================================================================== H-AUD-SLIPT-P (pegged entry cost vs 1.3 bp)
def slipt_p(T: pl.DataFrame) -> dict:
    P = _load("peg").join(T.select("symbol", "i", "tier", "cls", "t", "part", "day"), on=["symbol", "i"], how="left")
    cr = P.filter((pl.col("cls") == "crypto") & pl.col("cost").is_not_nan())
    per = {name: _part_tests(cr.filter(pl.col("tier") == code), "cost", C.PEG_SLIP_BPS) for name, code in (("mid", MID), ("illiquid", ILL))}
    rule = _tier_rule(per)
    desc = {}
    for code, name in enumerate(C.TIER_NAMES):
        g = cr.filter(pl.col("tier") == code)
        if g.height:
            desc[name] = {"n": g.height, "mean_cost": float(g["cost"].mean()), "fill_15m": float(g["filled"].mean()),
                          "mean_slip_filled": float(g.filter(pl.col("filled"))["slip_fill"].mean()),
                          "mean_chase_unfilled": float(g.filter(~pl.col("filled"))["chase"].mean()) if (~g["filled"]).any() else None,
                          "p90_cost": float(g["cost"].quantile(0.9)), "p99_cost": float(g["cost"].quantile(0.99))}
            if name == "liquid":
                desc[name]["tests_vs_1.3"] = _part_tests(g, "cost", C.PEG_SLIP_BPS)
    return {"tests": per, "rule": rule, "desc": desc}


# ====================================================================== H-AUD-TFSLIP (TradFi off-hours taker slip vs 2 bp)
def tfslip(T: pl.DataFrame) -> dict:
    tf = T.filter((pl.col("cls") == "tradfi") & pl.col("slip").is_not_nan())
    tf = tf.with_columns(pl.Series("session", session_of(tf["t"].to_numpy())))
    # weekend id = the NY Friday that opened it (research.calendar), from the decision time
    from ai_trader.research.calendar import add_calendar

    cal = add_calendar(pl.DataFrame({"event_ts": pl.Series(tf["t"].to_numpy()).cast(pl.Datetime("ms", "UTC"))}))
    tf = tf.with_columns(pl.Series("weekend_id", cal["weekend_id"].fill_null("")))
    per = {}
    for arm in ("closed_weekday", "weekend"):
        g = tf.filter(pl.col("session") == arm)
        per[arm] = _part_tests(g, "slip", C.SLIP_BPS, g1="weekend_id" if arm == "weekend" else "day")
    rule = _tier_rule(per)
    desc = {}
    for s in ("us_cash", "extended", "closed_weekday", "weekend"):
        g = tf.filter(pl.col("session") == s)
        if g.height:
            both = np.r_[g["slip_buy"].to_numpy(), g["slip_sell"].to_numpy()]
            desc[s] = {"n": g.height, "symbols": g["symbol"].n_unique(), "mean": float(g["slip"].mean()), "median": float(g["slip"].median()),
                       "one_side_p99": float(np.nanquantile(both, 0.99)),
                       "by_part": {p: float(x["slip"].mean()) for p in ("A", "B") for x in [g.filter(pl.col("part") == p)] if x.height},
                       "tests_vs_2bp": _part_tests(g, "slip", C.SLIP_BPS, g1="weekend_id" if s == "weekend" else "day"),
                       "by_type": g.group_by("stype").agg(pl.len().alias("n"), pl.col("slip").mean().alias("mean")).sort("stype").to_dicts(),
                       "tier_eligible_mean": float(g.filter(pl.col("tier") >= 0)["slip"].mean()) if (g["tier"] >= 0).any() else None}
    hours = tf.group_by("hour").agg(pl.len().alias("n"), pl.col("slip").mean().alias("mean")).sort("hour")
    per_sym = tf.group_by("symbol", "session").agg(pl.len().alias("n"), pl.col("slip").mean().alias("mean")).sort("symbol", "session")
    S = _stops("stop", T).filter((pl.col("cls") == "tradfi") & pl.col("slip").is_not_nan())
    S = S.with_columns(pl.Series("session", session_of(S["t_trig"].to_numpy())))
    stop = {s: {"n": int(x.height), "mean": float(x["slip"].mean()), "p99": float(x["slip"].quantile(0.99)),
                "share_gt_25": float((x["slip"] > 25).mean()), "share_gt_60": float((x["slip"] > 60).mean())}
            for s in ("us_cash", "extended", "closed_weekday", "weekend") for x in [S.filter(pl.col("session") == s)] if x.height}
    return {"tests": per, "rule": rule, "desc": desc, "hours": hours.to_dicts(), "per_symbol_session": per_sym.to_dicts(), "stop_by_session": stop}


# ====================================================================== H-TRT-PEG (per-coin 15-min fill rate persistence)
def trtpeg() -> dict:
    P = _load("peg4h")
    P = P.with_columns(pl.Series("part", C.part_of(P["t"].to_numpy())))
    g = P.group_by("symbol", "part").agg(pl.len().alias("n"), pl.col("filled").mean().alias("fill"),
                                         pl.col("mark5").mean().alias("mark5"),
                                         pl.col("w").filter(pl.col("filled")).median().alias("w_med"))
    a = g.filter(pl.col("part") == "A").drop("part")
    b = g.filter(pl.col("part") == "B").drop("part")
    j = a.join(b, on="symbol", suffix="_B").filter((pl.col("n") >= 60) & (pl.col("n_B") >= 60))
    r = C.spearman_boot(j["fill"].to_numpy(), j["fill_B"].to_numpy())
    p_dec = r.get("p_le03")
    contra = (r.get("p95") is not None and r["p95"] < 0.3)
    desc = {"coins": j.height, "fill_A_mean": float(j["fill"].mean()), "fill_B_mean": float(j["fill_B"].mean()),
            "fill_A_min": float(j["fill"].min()), "fill_B_min": float(j["fill_B"].min()),
            "share_fill1_A": float((j["fill"] >= 0.999).mean()), "share_fill1_B": float((j["fill_B"] >= 0.999).mean()),
            "mark5_spearman": C.spearman_boot(j["mark5"].to_numpy(), j["mark5_B"].to_numpy(), reps=2000),
            "time_to_fill_spearman": C.spearman_boot(j["w_med"].to_numpy(), j["w_med_B"].to_numpy(), reps=2000),
            "lowest_fill_A": j.sort("fill").head(10).select("symbol", "fill", "fill_B").to_dicts()}
    return {"spearman": r, "p_dec": p_dec, "contradicts": contra, "desc": desc}


def run() -> dict:
    if not C.load("repro_all.json").get("pass"):
        raise RuntimeError("RB-1: D-COSTAUD-0 has not passed")
    T = taker()
    res = {"H-AUD-SLIPT": slipt(T), "H-AUD-SLIPT-S": slipt_s(T), "H-AUD-SLIPT-P": slipt_p(T), "H-AUD-TFSLIP": tfslip(T), "H-TRT-PEG": trtpeg()}
    # Holm over the four secondaries (decisive p per id)
    dec = {"H-AUD-SLIPT-S": res["H-AUD-SLIPT-S"]["rule"]["p_id"], "H-AUD-SLIPT-P": res["H-AUD-SLIPT-P"]["rule"]["p_id"],
           "H-AUD-TFSLIP": res["H-AUD-TFSLIP"]["rule"]["p_id"], "H-TRT-PEG": res["H-TRT-PEG"]["p_dec"]}
    res["holm_secondaries"] = {"decisive": dec, "adjusted": C.holm(dec)}
    C.save("stats_results.json", res)
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps(C.jsonable({k: (v.get("rule") if isinstance(v, dict) and "rule" in v else v) for k, v in r.items() if k != "H-TRT-PEG"}), indent=1)[:8000])
    print(json.dumps(C.jsonable(r["H-TRT-PEG"]["spearman"])))
    sys.exit(0)
