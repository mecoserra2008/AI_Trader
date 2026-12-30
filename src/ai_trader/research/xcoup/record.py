"""XCOUP record step (bookkeeping; the registered statistic is run.py's, frozen at the premise commit 3b6b9af).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.xcoup.record

Seven rows through ai_trader.research.hypotheses.record (origin's registry patched in memory; each line captured):
D-XCOUP-P pooled (descriptive), and llm_in_sample / clean_holdout for MEC-RATESHOCK-CRY, MEC-DXYSHOCK-CRY and MEC-GOLDSTRESS-CRY.
"""

from __future__ import annotations

from . import common as C

DATA = ("data/research/xcoup/res_x.json; data/research/xcoup/premise.json; data/research/xcoup/premise_[abcd].json; "
        "research/reports/xcoup_premise_2026-12-30.md; research/reports/xcoup_2026-12-30.md")
COMMITS = {"premise_commit": "3b6b9af", "registered_commit": "e20ba92", "ledger_commit": "071b974"}
KEEP = ("n_days", "n_shock", "episodes", "n_a", "n_b", "D", "lb90", "ub90", "lb90_day", "ub90_day", "null_n", "null_q05", "null_q50", "null_q95",
        "p_shift", "p_boot", "D_ordinary_same_direction", "tail_rate_shock_days", "tail_rate_ordinary_days", "pass", "contra")


def _cell(v: dict) -> dict:
    return {k: v[k] for k in KEEP if k in v}


def _txt(c: dict) -> str:
    return (f"{c['D']:+.3f} ({c['n_a']} / {c['n_b']} of {c['n_shock']}; 90 % [{c['lb90']:+.3f}, {c['ub90']:+.3f}]; q95 {c['null_q95']:.3f}; "
            f"{'passes' if c['pass'] else ('contradicted' if c['contra'] else 'fails')})")


NOTES = {
    "MEC-RATESHOCK-CRY": "BTC on ZT_F yield up-shock days (roll days removed): D = P(z <= -1) - P(z >= +1). The sign is opposite to the claim in every IS era "
                         "(BTC's large up days outnumber its large down days 16 to 10 pooled) but within the ordinary-day baseline (pooled null median -0.023): "
                         "no era contradicted. Arms: ZN_F pooled -0.068, TLT -0.008, the yield-down mirror -0.027 (E2 -0.200 contradicted), roll days kept -0.068, "
                         "ETH +0.042, BTC at 16:00 ET -0.040: no arm shows crypto falling with the front end.",
    "MEC-DXYSHOCK-CRY": "BTC on DX-Y dollar up-shock days: pooled IS +0.045 below its threshold 0.054 (p_shift 0.07); E2 2021-22 passes (+0.143, 11 / 4 of 49), "
                        "E1 -0.020 and E3 0.000 do not; HO passes (+0.300, 3 / 0 of 10) but needs IS support. Arms: UUP pooled +0.058 (E2 passes); the dollar-down "
                        "mirror -0.108 (BTC rises on dollar-down days; pooled ub90 -0.015); BTC at 16:00 ET pooled +0.135 passes (lb90 0.033): the alignment "
                        "matters (labelled arm, no verdict weight).",
    "MEC-GOLDSTRESS-CRY": "BTC on |GC_F z| >= 1.5 days: sign-matched minus opposite tail pooled IS +0.039 below its threshold 0.059 (p_shift 0.14); E1 +0.049, "
                          "E2 -0.015, E3 +0.068; HO +0.500 (11 / 1 of 20) passes but needs IS support. Arms: gold-up days only pooled +0.091 passes; gold-down days "
                          "-0.016; ETH pooled +0.059 passes; BTC at 16:00 ET pooled +0.124 passes; roll days kept identical.",
}


def main() -> list[dict]:
    pr = C.load("premise.json")
    pa, pc, pd = C.load("premise_a.json"), C.load("premise_c.json"), C.load("premise_d.json")
    r = C.load("res_x.json")
    vd = r["verdicts"]
    reg = C.origin_registry()
    base = {"charter": "v4", "programme": "XCOUP", **COMMITS}
    rows = [C.record("D-XCOUP-P", "pooled", "inconclusive", {
        **base, "result": "descriptive", "n_trials_counted": False, "checks_pass": sum(pr["checks"].values()), "checks": len(pr["checks"]),
        "pilot_counts": pa["pilot_counts"], "registered_counts_roll_days_removed": pa["registered_counts_roll_days_removed"],
        "roll_days_on_shock_days": pa["roll_days_on_shock_days"], "state_counts": pa["state_counts"],
        "thresholds_q95": pr["thresholds_q95"], "thresholds_q50": pr["thresholds_q50"], "state_threshold_q95": pr["state_threshold_q95"],
        "state_threshold_q50": pr["state_threshold_q50"], "synthetic": pc["synthetic"],
        "false_pass": {h: {e: {k: pc["ids"][h]["cells"][e].get(k) for k in ("false_pass_calibrated", "false_contra", "false_contra_ub_lt_0")}
                           for e in ("E1", "E2", "E3", "HO", "POOLED_IS")} for h in C.XIDS},
        "power_T0.3": {h: {k: v for k, v in pc["ids"][h]["power"].items() if k.startswith("T0.3_")} for h in C.XIDS},
        "state_false_pass": pd["false_pass"], "state_power": pd["power"],
        "amendments": ["proxy-confirmed roll days removed from the XCOUP designs (8 of ZT_F's 103 IS yield-up shock days)",
                       "contradiction iff ub90 < the shift null's median (BTC drift centres the no-link null below zero)",
                       "CRYSTATE: the parent's calibrated form (Delta > the ordinary-day state null q95) and stated era weights"],
        "disclosed": "run on 2026-12-30 instead of after 2027-01-01 02:00 (desk request)"},
        note="XCOUP + CRYSTATE premise outputs (commit 3b6b9af; 13 / 13 checks). RB-1 exact (nine pilot conditioner counts, the state counts, CRYUP's cells). "
             "Amendments before registration: roll days removed; contradiction measured against the null median; CRYSTATE's calibrated form.",
        programme="XCOUP", data=DATA, registry=reg)]
    n = {"FORECAST": vd["n_FORECAST"], "PROGRAM": vd["n_PROGRAM"]}
    for h in C.XIDS:
        x = r[h]
        cl = x["cells"]
        note = (f"Calibrated rule, pooled IS {_txt(cl['POOLED_IS'])}; E1 {_txt(cl['E1'])}; E2 {_txt(cl['E2'])}; E3 {_txt(cl['E3'])}; GAP {_txt(cl['GAP'])}; "
                f"HO {_txt(cl['HO'])}. " + NOTES[h])
        for seg, extra in (("llm_in_sample", {"pooled_IS": _cell(cl["POOLED_IS"]), "eras": {e: _cell(cl[e]) for e in C.IS_ERAS}, "reported_GAP": _cell(cl["GAP"])}),
                           ("clean_holdout", {"HO": _cell(cl["HO"])})):
            rows.append(C.record(h, seg, x["verdict"][seg], {
                **base, "kind": "mechanical", "prior": C.PRIOR[h], "family": "DESKAUD", "ledger_family": "FORECAST", "n_trials": n,
                "holm": vd["holm"][h], "sidak_FORECAST": vd["sidak_FORECAST"][h], "sidak_PROGRAM": vd["sidak_PROGRAM"][h], "p_id_pooled_p_shift": vd["p"][h],
                "segment_verdicts": x["verdict"], "thresholds_match": x["thresholds_match"],
                "premise_power_T0.3_D0.15": pc["ids"][h]["power"]["T0.3_D0.15"], "arms": x["arms"], "companion": x["companion"], **extra},
                note=note, programme="XCOUP", data=DATA, registry=reg))
    C.log("recorded", [(x["id"], x["segment"], x["verdict"]) for x in rows])
    return rows


if __name__ == "__main__":
    main()
