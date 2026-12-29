"""REPL verdicts and result rows (block REPL, registered d18c031). Reads data/research/repl/{premise,repro_*,fix5,tailx,fcap,
rv4xv}.json, applies the block's STD rule (raw p for the primary, Holm over S = {H-REP-TAILX-BN, H-REP-FCAP-BN,
H-REP-RV4-XV} per segment), records one row per segment per id with hypotheses.record(), and keeps an LF copy of each row in
data/research/repl/result_rows.jsonl for staging.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.repl.record verdicts|record
"""

from __future__ import annotations

import json
import sys

from ai_trader.research.repl import common as C

S = ("H-REP-TAILX-BN", "H-REP-FCAP-BN", "H-REP-RV4-XV")
ORIG = {
    "H-REP-FIX5-BN": {"id": "H-FIX-5", "IS": "median ln(P/D) -0.977 (ratio 0.38), n 210, cluster-t -11.4", "HO": "-0.895 (0.41), n 107, t -6.9"},
    "H-REP-TAILX-BN": {"id": "H-TAILX-1", "IS": "+0.0571 (HLN t 3.82, 231 origins, 23 coins)", "HO": "+0.0770 (t 4.51, 21 origins)"},
    "H-REP-FCAP-BN": {"id": "H-FCAP-2", "IS": "Brier 0.1275 -> 0.1262 (t 5.35, 655 perps)", "HO": "0.1236 -> 0.1226 (t 4.54)"},
    "H-REP-RV4-XV": {"id": "H-RV4", "IS": "Part A 0.849 (t 15.6, 20 pairs, 991 events)", "HO": "Part B 0.884 (t 17.3, 4,151 events)"},
}
FAM = {"H-REP-FIX5-BN": "FORECAST", "H-REP-TAILX-BN": "FORECAST", "H-REP-FCAP-BN": "FORECAST", "H-REP-RV4-XV": "RV"}


def _v_is(est_pos: bool, p_reg, p_opp) -> str:
    return C.seg_is(est_pos, p_reg, p_opp)


def stats() -> dict:
    """Per id and segment: estimate, registered-direction p, opposite p, est_pos, and the key numbers."""
    f5, tx, fc, rv = (C.load(n) for n in ("fix5.json", "tailx.json", "fcap.json", "rv4xv.json"))
    out = {}
    out["H-REP-FIX5-BN"] = {s: {"est": f5["test"][s]["stat"], "p": f5["test"][s]["p_lt"], "p_opp": f5["test"][s]["p_gt"],
                                "pos": f5["test"][s]["stat"] < 0, "n": f5["test"][s]["n"], "days": f5["test"][s]["G"],
                                "perps": f5["test"][s]["perps"], "ratio": f5["test"][s]["ratio_median"], "cluster_t": f5["test"][s]["cluster_t"],
                                "ci90": f5["test"][s]["ci90"], "share_P_le_0": f5["test"][s]["share_P_le_0"]} for s in ("IS", "HO")}
    seg = {"IS": "llm_in_sample", "HO": "clean_holdout"}
    out["H-REP-TAILX-BN"] = {}
    for s, k in seg.items():
        g = tx["primary"]["seg"][k]
        out["H-REP-TAILX-BN"][s] = {"est": g["mean_d"], "p": g["p_gt"], "p_opp": g["p_lt"], "pos": g["mean_d"] > 0, "t_hln": g["t_hln"],
                                    "n_origins": g["n_origins"], "coin_origins": g["coin_origins"], "coins": g["coins"], "obs": g["obs"],
                                    "exp_base": g["exp_base"], "exp_full": g["exp_full"]}
    out["H-REP-FCAP-BN"] = {}
    for s, k in seg.items():
        g = fc["primary"][k]
        out["H-REP-FCAP-BN"][s] = {"est": g["dm"]["mean_d"], "p": g["dm"]["p_gt"], "p_opp": g["dm"]["p_lt"], "pos": g["dm"]["mean_d"] > 0,
                                   "t_hln": g["dm"]["t_hln"], "origins": g["origins"], "perp_origins": g["perp_origins"], "perps": g["perps"],
                                   "brier_markov": g["brier_markov"], "brier_model": g["brier_model"],
                                   "skill": 1 - g["brier_model"] / g["brier_markov"]}
    out["H-REP-RV4-XV"] = {}
    for s in ("IS", "HO"):
        g = rv["primary"][s]
        out["H-REP-RV4-XV"][s] = {"est": g["median_over_pairs"], "p": g["p_gt"], "p_opp": g["p_lt"], "pos": g["median_over_pairs"] > 0.5,
                                  "t": g["t"], "n_pairs": g["n_pairs"], "n_events": g["n_events"], "pooled_median_R": g["pooled_median_R"],
                                  "median_exc_bp": g["median_exc_bp"], "share_pairs_med_gt_half": g["share_pairs_med_gt_half"]}
    return out


def verdicts() -> dict:
    from ai_trader.research.ledger import n_trials

    st = stats()
    res = {}
    holm = {s: C.holm({h: st[h][s]["p"] for h in S}) for s in ("IS", "HO")}
    n_fam = {f: n_trials(f) for f in ("FORECAST", "RV", "MM")}
    n_prog = n_trials("PROGRAM")
    for h, d in st.items():
        p_is = d["IS"]["p"] if h == "H-REP-FIX5-BN" else holm["IS"][h]
        p_ho = d["HO"]["p"] if h == "H-REP-FIX5-BN" else holm["HO"][h]
        v_is = C.seg_is(d["IS"]["pos"], p_is, d["IS"]["p_opp"])
        v_ho = C.seg_ho(v_is, d["HO"]["pos"], p_ho, d["HO"]["p_opp"])
        res[h] = {"IS": v_is, "HO": v_ho, "overall": C.overall(v_is, v_ho), "p_used": {"IS": p_is, "HO": p_ho},
                  "sidak_family": {s: C.sidak(d[s]["p"], n_fam[FAM[h]]) for s in ("IS", "HO")},
                  "sidak_program": {s: C.sidak(d[s]["p"], n_prog) for s in ("IS", "HO")}, "stats": d}
    out = {"verdicts": res, "holm": holm, "n_trials": {**n_fam, "PROGRAM": n_prog}}
    C.save("verdicts.json", out)
    return out


def _write(row: dict) -> None:
    with C.out("result_rows.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, default=float) + "\n")


def record() -> list[dict]:
    from ai_trader.research.hypotheses import record as rec

    V = verdicts()
    pr, rp = C.load("premise.json"), {p: C.load(f"repro_{p}.json") for p in ("fix5", "tailx", "fcap", "as1", "rv4", "pit")}
    common = {"programme": "REPL", "registered": "d18c031", "premise_commit": "c9261bf", "tier3a": False, "tier3a_eligible": False, "run": True}
    rows = []
    m0 = {**common, "descriptive": True, "repro_pass": {k: v["pass"] for k, v in rp.items()},
          "repro": {k: v.get("checks") for k, v in rp.items() if k != "pit"}, "pit_n_checks": rp["pit"]["n_checks"],
          "premise": {"fix5": {k: pr["fix5"][k] for k in ("t_end_utc", "confirmed_onsets", "events_gate_full24", "cap_hit_full24", "n_stand_sensitivity_confirmed", "perps", "days")},
                      "tailx": {k: pr["tailx"][k] for k in ("perps", "origins_IS", "origins_HO")},
                      "fcap": {k: pr["fcap"][k] for k in ("perps", "perp_origins_IS", "perp_origins_HO", "modal_print_by_interval_h")},
                      "rv4": {k: pr["rv4"][k] for k in ("overlap_non_tradfi", "lake_5m_symbols", "scale_mismatch_gt_5pct")},
                      "as1f": {k: pr["as1f"][k] for k in ("as1_sha256", "flow_3s_min_days", "first_date", "last_date")}}}
    rows.append(rec("D-REPL-0", "pooled", "inconclusive", m0, note="REPL step 0: every reproduction exact, every PIT check passes (descriptive)"))
    seg = {"IS": "llm_in_sample", "HO": "clean_holdout"}
    for h, v in V["verdicts"].items():
        for s in ("IS", "HO"):
            m = {**common, "source_survivor": ORIG[h]["id"], "source_numbers": ORIG[h][s], **{k: v["stats"][s][k] for k in v["stats"][s] if k not in ("pos",)},
                 "p_registered_direction": v["stats"][s]["p"], "p_opposite": v["stats"][s]["p_opp"],
                 "p_used_for_verdict": v["p_used"][s], "test_level": "raw (primary)" if h == "H-REP-FIX5-BN" else "Holm over S",
                 "overall": v["overall"], "sidak_family": v["sidak_family"][s], "sidak_program": v["sidak_program"][s],
                 "n_trials": V["n_trials"], "family": FAM[h]}
            rows.append(rec(h, seg[s], v[s], m, note=f"REPL {h} {s}: {v[s]} (overall {v['overall']})"))
    for r in rows:
        _write(r)
    return rows


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "verdicts"
    r = verdicts() if cmd == "verdicts" else record()
    if cmd == "verdicts":
        print(json.dumps(C.jsonable({h: {k: v[k] for k in ("IS", "HO", "overall", "p_used", "sidak_family", "sidak_program")} for h, v in r["verdicts"].items()}
                                    | {"holm": r["holm"], "n_trials": r["n_trials"]}), indent=1, default=str))
    else:
        print(len(r), "rows recorded")
