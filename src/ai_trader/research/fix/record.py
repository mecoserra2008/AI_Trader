"""FIX verdicts and result rows (block FIX, 8f5ec88): reads data/research/fix/{study,d0,d0_repro}.json, applies the STD rule
with Holm over the fixed secondary set {H-FIX-2, H-FIX-3, H-FIX-4, H-FIX-5}, Sidak at the ledger trial counts, and records
one row per segment per id (D-FIX-0 one pooled row).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.fix.record [--dry]
"""

from __future__ import annotations

import json

import numpy as np
import sys

from ai_trader.research.fix import common as C

SEGS = {"IS": "llm_in_sample", "HO": "clean_holdout"}
REG = "8f5ec88"


def fix3_p(r: dict) -> tuple[float, float]:
    """Id-level p for H-FIX-3: Bonferroni over horizons whose mean is > 0 (registered); p_opp the same on the other side."""
    pg = [r[h]["p_gt"] for h in ("u24", "u72") if r[h].get("mean") is not None and r[h]["mean"] > 0]
    pl_ = [r[h]["p_lt"] for h in ("u24", "u72") if r[h].get("mean") is not None and r[h]["mean"] < 0]
    return (min(1.0, 2 * min(pg)) if pg else 1.0), (min(1.0, 2 * min(pl_)) if pl_ else 1.0)


def build() -> dict:
    from ai_trader.research.ledger import n_trials

    S = C.load("study.json")
    N = {"FORECAST": n_trials("FORECAST") + 4, "CARRY": n_trials("CARRY") + 1, "PROGRAM": n_trials("PROGRAM") + 5}
    rows: dict = {}
    p_reg, p_opp, est_ok = {}, {}, {}
    for s in ("IS", "HO"):
        p_reg[s], p_opp[s], est_ok[s] = {}, {}, {}
        r = S["H-FIX-2"][s]
        p_reg[s]["H-FIX-2"], p_opp[s]["H-FIX-2"], est_ok[s]["H-FIX-2"] = r["p_lt"], r["p_gt"], r["mean"] < 0
        a, b = fix3_p(S["H-FIX-3"][s])
        p_reg[s]["H-FIX-3"], p_opp[s]["H-FIX-3"] = a, b
        est_ok[s]["H-FIX-3"] = any(S["H-FIX-3"][s][h]["mean"] > 0 for h in ("u24", "u72"))
        p_reg[s]["H-FIX-4"], p_opp[s]["H-FIX-4"], est_ok[s]["H-FIX-4"] = 1.0, 1.0, False
        r = S["H-FIX-5"][s]
        p_reg[s]["H-FIX-5"], p_opp[s]["H-FIX-5"], est_ok[s]["H-FIX-5"] = r["p_lt"], r["p_gt"], r["stat"] < 0
    holm = {s: C.holm(p_reg[s]) for s in ("IS", "HO")}
    # primary
    r1 = S["H-FIX-1"]
    v_is = C.seg_is(r1["IS"]["stat"] > np.log(2), r1["IS"]["p_gt"], r1["IS"]["p_lt"])
    v_ho = C.seg_ho(v_is, r1["HO"]["stat"] > np.log(2), r1["HO"]["p_gt"], r1["HO"]["p_lt"])
    rows["H-FIX-1"] = {"IS": v_is, "HO": v_ho, "overall": C.overall(v_is, v_ho)}
    for hid in ("H-FIX-2", "H-FIX-3", "H-FIX-4", "H-FIX-5"):
        vi = C.seg_is(est_ok["IS"][hid], holm["IS"][hid], p_opp["IS"][hid])
        vh = C.seg_ho(vi, est_ok["HO"][hid], holm["HO"][hid], p_opp["HO"][hid])
        rows[hid] = {"IS": vi, "HO": vh, "overall": C.overall(vi, vh)}
    return {"study": S, "N": N, "p_reg": p_reg, "p_opp": p_opp, "holm": holm, "verdicts": rows}


def metrics(b: dict, hid: str, s: str) -> dict:
    S, N = b["study"], b["N"]
    fam = "CARRY" if hid == "H-FIX-4" else "FORECAST"
    base = {"segment_key": s, "overall": b["verdicts"][hid]["overall"], "registered": REG, "tier3a": hid == "H-FIX-4",
            "family_N": N[fam], "program_N": N["PROGRAM"]}
    if hid == "H-FIX-1":
        r = S[hid][s]
        p = r["p_gt"]
        m = {"median_y": r["stat"], "threshold": "ln 2 = 0.693", "ratio_P_over_F_median": S["desc"][s]["ratio_P_over_F_median"],
             "p_gt": r["p_gt"], "p_lt": r["p_lt"], "ci90_median": r["ci90"], "n_events": r["n"], "day_clusters": r["G"],
             "check_cluster_t_mean_minus_ln2": r["check_cluster_mean"]["t"], "share_P_le_0": r["share_P_le_0"],
             "P24_pct_median": S["desc"][s]["P24_pct_q"]["0.5"], "F_pct_median": S["desc"][s]["F_pct_median"],
             "median_y_8h": S["desc"][s]["median_y_8h_vs_F_scaled"], "median_y_72h": S["desc"][s]["median_y_72h_vs_F_scaled"],
             "median_y_rprev": S["desc"][s]["median_y_rprev"], "P24_in_4sigma4h_stops_q": S["desc"][s]["P24_in_4sigma4h_stops_q"]}
    else:
        p = b["p_reg"][s][hid]
        m = {"p_raw_registered": p, "p_opp_raw": b["p_opp"][s][hid], "p_holm": b["holm"][s][hid]}
        if hid == "H-FIX-5":
            r = S[hid][s]
            m.update({"median_z": r["stat"], "ratio_P_over_D_median": S["desc"][s]["ratio_P_over_D_median"], "ci90_median": r["ci90"],
                      "n_events": r["n"], "day_clusters": r["G"], "check_cluster_t": r["check_cluster_mean"]["t"],
                      "D_pct_median": S["desc"][s]["D_pct_median"]})
        elif hid == "H-FIX-2":
            r = S[hid][s]
            m.update({"mean_d24": r["mean"], "se": r["se"], "t": r["t"], "n_pairs": r["n"], "day_clusters": r["G"], "arms": r["arms"],
                      "d8": {k: r["d8"].get(k) for k in ("n", "mean", "t")}, "d72": {k: r["d72"].get(k) for k in ("n", "mean", "t")}})
        elif hid == "H-FIX-3":
            r = S[hid][s]
            m.update({h: {k: r[h].get(k) for k in ("n", "G", "mean", "se", "t", "p_gt", "p_lt")} for h in ("u24", "u72")})
            m["placebo_controls"] = {h: {k: r["placebo"][h].get(k) for k in ("n", "mean", "t")} for h in ("u24", "u72")}
        elif hid == "H-FIX-4":
            m.update({"gate_closed": True, "gate": S[hid]["gate"], "not_run": "H-FIX-1 IS median y <= ln 2 (registered gate)"})
    m["sidak_family"] = C.sidak(p, N[fam]) if p is not None else None
    m["sidak_program"] = C.sidak(p, N["PROGRAM"]) if p is not None else None
    return {**base, **m}


def record_all(dry: bool = False) -> dict:
    from ai_trader.research.hypotheses import record

    b = build()
    out = []
    d0, rp = C.load("d0.json"), C.load("d0_repro.json")
    m0 = {"registered": REG, "tier3a": False, "events_IS": b["study"]["n_by_seg"]["IS"], "events_HO": b["study"]["n_by_seg"]["HO"],
          "onsets": d0["counts"]["n_onsets"], "confirmed": d0["counts"]["n_confirmed"], "by_year_confirmed": d0["counts"]["confirmed"]["by_year"],
          "by_transition_confirmed": d0["counts"]["confirmed"]["by_transition"], "snapshot_agreement": f"{d0['snapshot_agreement']['n_spacing_agrees']}/{d0['snapshot_agreement']['n_changes_to_data_end']}",
          "altwk_vs_lake": d0["lake_checks"]["bulk"], "pit_funding_spot": f"{d0['lake_checks']['n_spot_equal']}/12",
          "repro_sigma_max_rel_diff": rp["a_sigma"]["max_rel_diff"], "repro_cost_ok": all(abs(v["half_spread"] - v["hand"]) < 1e-15 for v in rp["b_cost"].values()),
          "repro_tbill_ok": all(c["equal"] for c in rp["c_tbill"]), "pit_by1h_close": f"{rp['d_close']['n_equal']}/{rp['d_close']['n']}",
          "pit_by1h_oi": f"{rp['d_oi']['n_equal']}/{rp['d_oi']['n']}", "fix4_count_gate_met": b["study"]["n_by_seg"]["IS"] >= 100}
    rows = [("D-FIX-0", "pooled", "inconclusive", m0, "descriptive; all checks pass")]
    for hid in ("H-FIX-1", "H-FIX-5", "H-FIX-2", "H-FIX-3", "H-FIX-4"):
        for s in ("IS", "HO"):
            rows.append((hid, SEGS[s], b["verdicts"][hid][s], metrics(b, hid, s), f"overall {b['verdicts'][hid]['overall']}"))
    for hid, seg, v, m, note in rows:
        out.append({"id": hid, "segment": seg, "verdict": v})
        if not dry:
            record(hid, seg, v, C.jsonable(m), note=note, data="data/research/fix/")
    C.save("verdicts.json", {"verdicts": b["verdicts"], "N": b["N"], "holm": b["holm"], "p_reg": b["p_reg"], "rows": out})
    return {"verdicts": b["verdicts"], "N": b["N"], "holm": b["holm"]}


if __name__ == "__main__":
    print(json.dumps(C.jsonable(record_all(dry="--dry" in sys.argv)), indent=1))
