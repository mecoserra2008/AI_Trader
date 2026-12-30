"""DBTFUND tests (block DBTFUND in research/hypotheses.yaml; frozen at the premise commit). RB-1: refuses to start unless
data/research/dbtfund/premise.json exists with every check passed.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name dbtfund --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.dbtfund.run [fcap fread]
"""

from __future__ import annotations

import gc
import sys

import numpy as np
import polars as pl

from . import common as C
from . import data as D


def _mx(*p):
    """Largest of the p-values; None when any is missing (a segment without a test cannot be decisive)."""
    return None if any(x is None for x in p) else max(p)


def _dm(d) -> dict:
    from ai_trader.research.life.common import dm

    return dm(np.asarray(d, float), C.DM_LAG)


def inputs_unchanged() -> dict:
    """The frozen input files written by the premise equal a fresh build from the lake on the same cut."""
    lk = D.lake()
    out = {}
    for ent in C.ENTS:
        t1, v1 = D.funding_1h(ent, lk=lk)
        T, F8, _ = C.build_f8(t1, v1, C.T_END)
        f = pl.read_parquet(D.IN_FUND / f"{ent}.parquet")
        out[ent] = bool(f.height == len(T) and np.array_equal(f["ts"].to_numpy(), T) and np.array_equal(f["rate"].to_numpy(), F8))
    if not all(out.values()):
        raise SystemExit(f"DBTFUND: premise inputs differ from the lake build on the registered cut: {out}")
    return out


# ======================================================================================================= REP-FCAP-DBT
def _seg_stats(od: pl.DataFrame, lab: str) -> tuple[dict, dict]:
    x = od.filter(pl.col("seg") == lab)
    return _dm(x["d"].to_numpy()), C.week_boot(x["d"].to_numpy(), x["t"].to_numpy(), seed=C.SEED + (0 if lab == "IS" else 1))


def fcap() -> dict:
    C.gate()
    res = {"inputs_unchanged": inputs_unchanged()}
    P = D.fcap_panel()
    P.write_parquet(C.guard(C.OUT / "fcap_panel.parquet"))
    w = D.fcap_walk(P)
    od = D.origin_d(P)
    parts = {}
    for s, lab in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        dm, wb = _seg_stats(od, lab)
        if not (abs(dm["t_hln"] - w[s]["dm"]["t_hln"]) <= 1e-9 * max(1, abs(w[s]["dm"]["t_hln"])) and dm["n"] == w[s]["dm"]["n"]):
            raise SystemExit(f"DBTFUND: origin_d DM differs from fcap2.walk's DM in {lab}")
        parts[lab] = C.fcap_part(w[s]["dm"], wb) | {"dm": w[s]["dm"], "boot": wb, "origins": w[s]["origins"], "coin_origins": w[s]["perp_origins"],
                                                     "brier_model": w[s]["brier_model"], "brier_markov": w[s]["brier_markov"],
                                                     "skill": 1 - w[s]["brier_model"] / w[s]["brier_markov"]}
    vi, vh, ov = C.std_verdict(parts["IS"]["pass"], parts["IS"]["contra"], parts["HO"]["pass"], parts["HO"]["contra"])
    res.update({"parts": parts, "segment_verdicts": {"llm_in_sample": vi, "clean_holdout": vh}, "verdict": ov,
                "decisive_p": _mx(parts["IS"]["decisive_p"], parts["HO"]["decisive_p"]),
                "decisive_p_analytic": _mx(parts["IS"]["p_dm"], parts["HO"]["p_dm"]), "decisive_p_boot": _mx(parts["IS"]["p_boot"], parts["HO"]["p_boot"])})
    arms = {"sides": {sd: {s: {k: w["sides"][sd][s][k] for k in ("n", "base_rate", "brier_model", "brier_markov", "skill", "auc_model", "auc_markov", "share_in_side_now")}
                           for s in ("llm_in_sample", "clean_holdout")} for sd in ("bottom", "top")},
            "coefs_last_refit": {sd: w["sides"][sd]["coefs"][-1] for sd in ("bottom", "top")}}
    # per coin (descriptive)
    ob = D.origin_d(P, by_sym=True)
    arms["per_coin"] = {}
    for e in C.ENTS:
        arms["per_coin"][e] = {}
        for lab in ("IS", "HO"):
            x = ob.filter((pl.col("sym") == e) & (pl.col("seg") == lab))
            arms["per_coin"][e][lab] = {"origins": x.height, "mean_d": float(x["d"].mean()), "skill": 1 - float(x["bm"].mean()) / float(x["bk"].mean()),
                                        "dm": _dm(x["d"].to_numpy()), "boot": C.week_boot(x["d"].to_numpy(), x["t"].to_numpy(), seed=C.SEED + 7)}
    # no pin rule: identical by construction (the rule marks nothing on Deribit)
    w2 = D.fcap_walk(P, pin_rule=False)
    arms["no_pin_rule_identical"] = all(abs(w2[s]["brier_model"] - w[s]["brier_model"]) < 1e-15 for s in ("llm_in_sample", "clean_holdout"))
    del ob, w2
    gc.collect()
    # price arm (descriptive): r24z and tsign from the Deribit perpetual 1h closes (bars end 2026-10-10)
    # (fixed after registration, before any output: the Deribit bars start 2020-01-01, so the 2020-01-01 refit had no
    # training rows and the arm crashed; the arm's refits and IS start move to 2020-07-01; descriptive arm only)
    Ppx = D.fcap_panel(by1h=D.IN_BARS_PX)
    px_refits = [r for r in C.REFITS if r >= C.ms(2020, 7, 1)]
    wp = D.fcap_walk(Ppx, refits=px_refits, is_win=(C.ms(2020, 7, 1), C.FCAP_IS[1]))
    arms["price_features_deribit_bars"] = {s: {"origins": wp[s]["origins"], "mean_d": wp[s]["dm"]["mean_d"], "p_dm": wp[s]["dm"]["p_gt"], "t_hln": wp[s]["dm"]["t_hln"],
                                               "skill": 1 - wp[s]["brier_model"] / wp[s]["brier_markov"], "last_origin": C.iso(Ppx["t"].max())}
                                           for s in ("llm_in_sample", "clean_holdout")}
    res["arms"] = arms
    res["rows"] = P.height
    res["pinned_share"] = float(P["pinned"].mean())
    od.write_parquet(C.guard(C.OUT / "fcap_origin_d.parquet"))
    C.save("res_fcap.json", res)
    C.log("REP-FCAP-DBT", ov, {k: (parts[k]["mean"], parts[k]["decisive_p"], parts[k]["skill"]) for k in parts})
    return res


# ======================================================================================================= REP-FREAD-DBT
def fread() -> dict:
    from ai_trader.research.readaud import fread as F

    C.gate()
    res = {"inputs_unchanged": inputs_unchanged()}
    series = {}
    for ent in C.ENTS:
        f = pl.read_parquet(D.IN_FUND / f"{ent}.parquet")
        series[ent] = (f["ts"].to_numpy().astype(np.int64), f["rate"].to_numpy().astype(float))
    df, cnt = D.fread_origins(series)
    df.write_parquet(C.guard(C.OUT / "fread_origins.parquet"))
    el = F.eligible(df)
    res["counts"] = cnt | {"eligible": el.group_by("seg").len().sort("seg").to_dicts(),
                           "excluded_switch_or_missing": int(df.filter(((pl.col("pct") >= F.DECILE_HI) | (pl.col("pct") <= F.DECILE_LO))
                                                                       & ((pl.col("switch") != 0) | (pl.col("n7_act") != pl.col("n7_exp")))).height),
                           "excluded_last_zero": int(df.filter(((pl.col("pct") >= F.DECILE_HI) | (pl.col("pct") <= F.DECILE_LO)) & (pl.col("last") == 0)).height)}
    parts, tests = {}, {}
    for sg in ("IS", "HO"):
        t = D.fread_test(el, "7D_LAST", sg)
        tests[sg] = t
        parts[sg] = C.fread_part(t)
    vi, vh, ov = C.std_verdict(parts["IS"]["pass"], parts["IS"]["contra"], parts["HO"]["pass"], parts["HO"]["contra"])
    res.update({"tests": tests, "parts": parts, "segment_verdicts": {"llm_in_sample": vi, "clean_holdout": vh}, "verdict": ov,
                "decisive_p": _mx(tests["IS"].get("p_reg"), tests["HO"].get("p_reg")),
                "decisive_p_analytic": _mx((tests["IS"].get("week_sign") or {}).get("p"), (tests["HO"].get("week_sign") or {}).get("p"))})
    arms = {"24H_LAST": {sg: D.fread_test(el, "24H_LAST", sg) for sg in ("IS", "HO")}}
    arms["per_coin"] = {e: {sg: D.fread_test(el.filter(pl.col("symbol") == e), "7D_LAST", sg) for sg in ("IS", "HO")} for e in C.ENTS}
    arms["by_decile"] = {}
    for sg in ("IS", "HO"):
        for nm, cond in (("top", pl.col("pct") >= F.DECILE_HI), ("bottom", pl.col("pct") <= F.DECILE_LO)):
            y, _g = F.arm_values(el.filter((pl.col("seg") == sg) & cond), "7D_LAST")
            fin = y[np.isfinite(y)]
            arms["by_decile"][f"{sg}_{nm}"] = {"n": int(len(y)), "median": float(np.median(y)) if len(y) else None,
                                               "share_payer_received": float(np.mean(~np.isfinite(y))) if len(y) else None, "n_finite": int(len(fin))}
    arms["median_abs_ann_pct_last"] = {sg: float(np.median(np.abs(el.filter(pl.col("seg") == sg)["last"].to_numpy()) * 3 * 365 * 100)) for sg in ("IS", "HO")}
    res["arms"] = arms
    C.save("res_fread.json", res)
    C.log("REP-FREAD-DBT", ov, {k: (parts[k]["median"], parts[k]["p_reg"], parts[k]["n"]) for k in parts})
    return res


if __name__ == "__main__":
    for p in sys.argv[1:] or ["fcap", "fread"]:
        {"fcap": fcap, "fread": fread}[p]()
        gc.collect()
