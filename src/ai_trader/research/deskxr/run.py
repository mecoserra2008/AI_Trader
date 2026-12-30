"""DESKXR registered statistics (frozen at the premise commit; refuses before the premise passed: RB-1).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name deskxr --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.deskxr.run [stopgap] [mrasig]

REP-MRASIG-BN. B = ln(sum y / n), y = RV24 / (24 sigma_1h^2), over the segment's (coin, hourly origin) pairs of the primary
Binance panel (data.bn_panel on data.bn_coins(primary=True)). Inference exactly as MRA-SIG-2 (modelrisk.sig.logmean_stat:
two-way bootstrap, 5-day moving blocks x coins iid, 2,000 draws, seed 20261229; CGM delta-method companion). d = +1 (the sign
of MRA-SIG-2's IS B, fixed). IS (origins 2021-01-01 .. 2026-06-30) passes iff d B >= 0.10 and p < 0.025, p = (1 + #{d B* <=
0.05}) / 2001; HO (2026-07-01 ..) passes iff d B >= 0.10 and p < 0.05. A segment fails iff its bootstrap 90 % interval lies
inside (-0.10, 0.10) or the sign is significantly reversed ((1 + #{d B* >= 0}) / 2001 < 0.05). Supports iff both segments
pass; contradicts iff either fails; else inconclusive. Arms (reported, own labels by the same rule, no verdict weight): the
filler coins kept; universe L coins only; 2021-22 alone; IS from 2021-07-01 (MRA-SIG-2's start); the Bybit lake coins through
the same builder (IS 2021-01 ..); the hour-of-day profile (modelrisk.sig.hod_stat with MRA-SIG-2-HOD's rule) on both venues.

AUD-STOPGAP-XR. Per era (entry 2021-22, 2023-24, 2025-01 .. 2026-06) on mid-tier WS16 stop exits: share = mean of 1{slip_bp >
35}, slip_bp = side x (stop - exit) / stop x 1e4 (a 1h-bar gap fill at the open; a fill at the stop is 0). Exit-week cluster
bootstrap (2,000; seed SEED + era index): lb90 = 5th percentile, ub95 = 97.5th percentile; p = (1 + #{share* <= 0.01}) / 2001.
An era passes iff share > 1 % and lb90 > 1 %; fails iff ub95 < 1 %. llm_in_sample supports iff all three eras pass;
contradicts iff any era fails; else inconclusive; decisive p = the largest era p. clean_holdout (entries 2026-07-01 ..): the
same era rule on its own row (premise power below 0.5; AUD-STOPGAP-XR-L reads 2027 H1). The id's overall verdict is the
llm_in_sample verdict (the registered claim is the three eras). Analytic companion: CR1 exit-week clustered share, t(G - 1).
Arms (reported): liquid at 10 bp and illiquid at 60 bp (same rule), mid at 25 / 45 / 60 bp, per spec, the bar-level slip
quantiles of the gap exits.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import polars as pl

from ai_trader.research.deskxr import common as C
from ai_trader.research.deskxr import data as D


# ============================================================================ REP-MRASIG-BN
def bias_rule(st: dict, seg: str, d: int = C.SIGN_D) -> dict:
    from ai_trader.research.modelrisk import common as MC

    B, draws = st["B"], st["boot"]
    x = d * draws
    p = MC.p_ge_boot(x, C.NULL_EDGE)
    z = (d * B - C.NULL_EDGE) / st["se_analytic"] if st["se_analytic"] > 0 else float("nan")
    p_an = C.norm_sf(z) if np.isfinite(z) else 1.0
    alpha = 0.025 if seg == "IS" else 0.05
    passed = bool(d * B >= C.BAR and p < alpha)
    equiv = bool(MC.p_le_boot(draws, C.BAR) < 0.05 and MC.p_ge_boot(draws, -C.BAR) < 0.05)
    wrong = bool(MC.p_le_boot(x, 0.0) < 0.05)
    return {"pass": passed, "fail": bool(equiv or wrong), "p": p, "p_analytic": p_an, "alpha": alpha, "equivalence": equiv, "wrong_sign": wrong}


def two_seg_verdict(r_is: dict, r_ho: dict) -> dict:
    v = {}
    for k, r in (("IS", r_is), ("HO", r_ho)):
        v[k] = "supports" if r["pass"] else ("contradicts" if r["fail"] else "inconclusive")
    overall = "supports" if v["IS"] == v["HO"] == "supports" else ("contradicts" if "contradicts" in v.values() else "inconclusive")
    return {"segments": v, "overall": overall}


def bias_block(df: pl.DataFrame, segs: dict) -> dict:
    from ai_trader.research.modelrisk import sig as S

    out = {}
    for k, (lo, hi) in segs.items():
        x = D.seg(df, lo, hi)
        if x.height == 0:
            out[k] = {"n": 0}
            continue
        st = S.logmean_stat(x, "y_rb")
        rule = bias_rule(st, "IS" if k != "HO" else "HO")
        out[k] = {kk: vv for kk, vv in st.items() if kk != "boot"} | rule
    return out


def mrasig() -> dict:
    from ai_trader.research.modelrisk import common as MC
    from ai_trader.research.modelrisk import sig as S

    pr = C.gate()
    segs = {"IS": C.MRASIG_IS, "HO": (C.CUT, None)}
    prim, qa = D.bn_panel(D.bn_coins(primary=True), keep_y=True)
    got = {"IS": D.seg(prim, *C.MRASIG_IS).height, "HO": D.seg(prim, C.CUT, None).height}
    want = {"IS": pr_counts(pr)["IS"]["origins"], "HO": pr_counts(pr)["HO"]["origins"]}
    if got != want:
        raise SystemExit(f"RB-1: origin counts {got} differ from the premise's {want}")
    res: dict = {"primary": bias_block(prim, segs)}
    res["verdict"] = two_seg_verdict(res["primary"]["IS"], res["primary"]["HO"])
    res["decisive_p"] = max(res["primary"][k]["p"] for k in segs)
    res["decisive_p_analytic"] = max(res["primary"][k]["p_analytic"] for k in segs)
    C.log("primary", res["verdict"], res["primary"]["IS"]["B"], res["primary"]["HO"]["B"])
    arms = {}
    fill, qa_f = D.bn_panel(list(C.FILLER_COINS), keep_y=True)
    arms["filler_coins_kept"] = bias_block(pl.concat([prim, fill]), segs)
    arms["filler_coins_kept"]["filler_origins"] = fill.height
    del fill
    arms["universe_L_on_binance"] = bias_block(prim.filter(pl.col("symbol").is_in(list(MC.UNIVERSE_L))), segs)
    arms["era_2021_22"] = bias_block(prim, {"IS": C.MRASIG_ARM_2122})
    arms["is_from_2021_07"] = bias_block(prim, {"IS": C.MRASIG_ARM_IS_PARENT})
    hod = {}
    for k, (lo, hi) in segs.items():
        st = S.hod_stat(D.seg(prim, lo, hi), "y_rb")
        hod[k] = st | S.hod_rule(st)
    arms["hod_binance"] = hod
    # median ln y and the y distribution (reported)
    for k, (lo, hi) in segs.items():
        y = D.seg(prim, lo, hi)["y_rb"].to_numpy()
        res["primary"][k]["y_quantiles"] = {q: float(np.quantile(y, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)}
    res["by_year"] = {}
    for yr in range(2021, 2027):
        x = prim.filter(pl.col("t").dt.year() == yr)
        Sx, Nx, _, _ = S.cells(x, "y_rb")
        an = S.analytic_logmean(Sx, Nx)
        res["by_year"][str(yr)] = {"B": an["B"], "se": an["se"], "n": int(Nx.sum())}
    del prim
    by = D.by_panel(MC.UNIVERSE_L, keep_y=True)
    arms["bybit_same_code"] = bias_block(by, segs)
    hb = {}
    for k, (lo, hi) in segs.items():
        st = S.hod_stat(D.seg(by, lo, hi), "y_rb")
        hb[k] = st | S.hod_rule(st)
    arms["hod_bybit_same_code"] = hb
    res["arms"] = arms
    res["qa"] = {"coins": len(qa), "origins_total": int(sum(q["origins"] for q in qa))}
    return res


def pr_counts(pr: dict) -> dict:
    return C.load("premise_b.json")["counts_primary"]


# ============================================================================ AUD-STOPGAP-XR
def era_block(s: pl.DataFrame, tier: str, thr: float, seed0: int) -> dict:
    out = {}
    for i, e in enumerate(("E2122", "E2324", "E2526", "HO")):
        x = s.filter((pl.col("tier") == tier) & (pl.col("era") == e))
        ee = (x["slip_bp"].to_numpy() > thr).astype(float)
        out[e] = C.share_rule(ee, x["xweek"].to_numpy(), seed=C.SEED + seed0 + i)
        g = x.filter(pl.col("gap"))
        out[e]["gap_exits"] = g.height
        out[e]["gap_slip_q"] = {q: float(np.quantile(g["slip_bp"].to_numpy(), q)) for q in (0.5, 0.9, 0.99)} if g.height else None
        out[e]["share_gt_thr_by_spec"] = {sp: float((x.filter(pl.col("spec") == sp)["slip_bp"].to_numpy() > thr).mean()) if x.filter(pl.col("spec") == sp).height else None
                                          for sp in ("A", "B")}
    eras = ("E2122", "E2324", "E2526")
    v = "supports" if all(out[e]["pass"] for e in eras) else ("contradicts" if any(out[e]["fail"] for e in eras) else "inconclusive")
    ho = "supports" if out["HO"]["pass"] else ("contradicts" if out["HO"]["fail"] else "inconclusive")
    return {"eras": out, "verdict_is": v, "verdict_ho": ho, "decisive_p": max(out[e]["p"] for e in eras),
            "decisive_p_analytic": max(out[e]["p_analytic"] for e in eras), "thr": thr, "tier": tier}


def stopgap() -> dict:
    pr = C.gate()
    if C.sha_file(C.ER_FUND) != pr["pins"]["data/research/v1ccost/er_fund.parquet"]:
        raise SystemExit("RB-1: er_fund.parquet changed since the premise")
    s = D.stop_rows()
    cnt = {t: {e: int(s.filter((pl.col("tier") == t) & (pl.col("era") == e)).height) for e in ("E2122", "E2324", "E2526", "HO")} for t in C.STOPGAP_COUNTS}
    if cnt != C.STOPGAP_COUNTS:
        raise SystemExit(f"RB-1: stop counts {cnt} differ")
    res = {"primary": era_block(s, "mid", C.TIER_THR["mid"], 0)}
    res["arms"] = {"liquid_10": era_block(s, "liquid", C.TIER_THR["liquid"], 10), "illiquid_60": era_block(s, "illiquid", C.TIER_THR["illiquid"], 20)}
    for j, thr in enumerate(C.MID_ARM_THR):
        res["arms"][f"mid_{int(thr)}"] = era_block(s, "mid", thr, 30 + 10 * j)
    res["arms"]["all_tiers_pooled_35"] = era_block(s.with_columns(pl.lit("all").alias("tier")), "all", 35.0, 70)
    return res


def main(which: list[str]) -> None:
    if "stopgap" in which:
        C.save("res_stopgap.json", stopgap())
    if "mrasig" in which:
        C.save("res_mrasig.json", mrasig())


if __name__ == "__main__":
    main(sys.argv[1:] or ["stopgap", "mrasig"])
    print(json.dumps({"done": sys.argv[1:] or ["stopgap", "mrasig"]}))
