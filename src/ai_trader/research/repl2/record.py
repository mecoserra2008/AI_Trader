"""REPL-2 verdicts and result rows. Reads data/research/repl2/{premise_*,res_d3,res_jmp}.json, applies the registered rules,
records one row per segment per id with hypotheses.record() (plus D-REPL2-0's descriptive row) and keeps an LF copy of each
row in data/research/repl2/result_rows.jsonl for staging.

Rules (research/hypotheses_pending/REPL2.yaml):
- H-REP-D3SE-BN (primary, raw): a segment passes iff lb95 > 1 and R_el >= THRESHOLD; fails iff ub95 < THRESHOLD.
- H-REP-D3SE-BN-CAL (secondary): passes iff the calibration's ub95 < 1; fails iff lb95 > 1.
- H-TRT-JMP2 (RISKTRT primary, raw): passes iff rho >= 0.5, rho's p10 > 0.3 and the top tercile's lb95 > 1.5; fails iff
  rho's p90 < 0.5 or the top tercile's ub95 < 1.5.
IS supports iff it passes; contradicts iff it fails. HO supports iff IS supports and HO passes; contradicts iff HO fails.
Overall supports iff both support; contradicts iff either contradicts. Holm over the three tests per segment and Sidak at
ledger.n_trials('FORECAST') / ('PROGRAM') are reported (harsh readings, not the verdict).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.repl2.record verdicts|record
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from ai_trader.research.repl2 import common as C

SEG = {"IS": "llm_in_sample", "HO": "clean_holdout"}
ORIG = {"H-REP-D3SE-BN": {"id": "H-AUD-D3", "numbers": "Bybit pool, post-fit: R_el A 3.74 [1.53, 6.03], B 2.00 [1.39, 2.60]; 15,281 / 20,295 elevated bins; 210 / 186 jumps; p 0.009 / 0.001"},
        "H-REP-D3SE-BN-CAL": {"id": "H-AUD-D3 (descriptive calibration)", "numbers": "sum y / sum lambda in elevated bins 0.73 (A) / 0.48 (B)"},
        "H-TRT-JMP2": {"id": "H-TRT-JMP (re-specified)", "numbers": "inconclusive: 1 eligible coin on about 10 days of flow"}}
FAM = {"H-REP-D3SE-BN": "jumps", "H-REP-D3SE-BN-CAL": "jumps", "H-TRT-JMP2": "TRAIT"}


def seg_verdicts(pass_is: bool, fail_is: bool, pass_ho: bool, fail_ho: bool) -> tuple[str, str, str]:
    v_is = "supports" if pass_is else "contradicts" if fail_is else "inconclusive"
    v_ho = "supports" if (v_is == "supports" and pass_ho) else "contradicts" if fail_ho else "inconclusive"
    return v_is, v_ho, C.overall(v_is, v_ho)


def verdicts() -> dict:
    from ai_trader.research.ledger import n_trials

    d3, jm = C.load("res_d3.json"), C.load("res_jmp.json")
    st = {"H-REP-D3SE-BN": {s: {"pass": d3[s]["pass"], "fail": d3[s]["fail_up"], "p": d3[s]["p_le1"]} for s in SEG},
          "H-REP-D3SE-BN-CAL": {s: {"pass": d3[s]["cal_pass"], "fail": d3[s]["cal_fail"], "p": d3[s]["p_cal_ge1"]} for s in SEG},
          "H-TRT-JMP2": {s: {"pass": jm[s]["pass"], "fail": jm[s]["fail"], "p": jm[s]["p"]} for s in SEG}}
    holm = {s: C.holm({h: st[h][s]["p"] for h in st}) for s in SEG}
    env = os.environ.get("REPL2_LEDGER_ROOT")            # a copy of origin's ledger files (the working tree's can be stale)
    root = Path(env) if env else None
    n_f, n_p = n_trials("FORECAST", root=root), n_trials("PROGRAM", root=root)
    out = {}
    for h, d in st.items():
        v_is, v_ho, ov = seg_verdicts(d["IS"]["pass"], d["IS"]["fail"], d["HO"]["pass"], d["HO"]["fail"])
        out[h] = {"IS": v_is, "HO": v_ho, "overall": ov, "p": {s: d[s]["p"] for s in SEG}, "holm3": {s: holm[s][h] for s in SEG},
                  "sidak_forecast": {s: C.sidak(d[s]["p"], n_f) for s in SEG}, "sidak_program": {s: C.sidak(d[s]["p"], n_p) for s in SEG}}
    res = {"verdicts": out, "n_trials": {"FORECAST": n_f, "PROGRAM": n_p}}
    C.save("verdicts.json", res)
    return res


def normal_p(d: dict, h: str) -> float:
    """Reading added after the results (the bootstrap floors p at 1 / 2001, which makes Sidak uninformative): one-sided
    normal p with SE ln = (ln ub95 - ln lb95) / 3.29 from the bootstrap percentiles; R_el against 1, C against 1."""
    from math import erfc, log, sqrt

    if h == "H-REP-D3SE-BN":
        est, lb, ub, z_sign = d["ratio_el"], d["lb95"], d["ub95"], 1.0
    else:
        est, lb, ub, z_sign = d["cal"], d["cal_lb95"], d["cal_ub95"], -1.0
    se = (log(ub) - log(lb)) / 3.29
    z = z_sign * log(est) / se
    return 0.5 * erfc(z / sqrt(2.0))


def _write(row: dict) -> None:
    with C.out("result_rows.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, default=float) + "\n")


def _strip(d: dict, drop=("per_symbol", "coins", "window", "P", "T")) -> dict:
    return {k: v for k, v in d.items() if k not in drop}


def record(registered: str, premise_commit: str) -> list[dict]:
    from ai_trader.research.hypotheses import record as rec

    V = verdicts()
    d3, jm = C.load("res_d3.json"), C.load("res_jmp.json")
    pr = {p: C.load(f"premise_{p}.json") for p in ("filler", "repro", "overlap", "counts", "jmpcount", "pit")}
    common = {"programme": "REPL-2", "registered": registered, "premise_commit": premise_commit, "tier3a": False, "tier3a_eligible": False,
              "run": True, "version": C.VERSION}
    rows = []
    m0 = {**common, "descriptive": True, "checks": {p: r["checks"] for p, r in pr.items()},
          "repro": {k: pr["repro"]["counts"][k] for k in ("journal_states", "h_aud_d3", "day_agg_vs_part_stats_max_abs_diff", "mirror_max_abs_diff",
                                                           "replay_bins_compared", "journal_liq0")},
          "filler": {k: pr["filler"]["counts"][k] for k in ("files", "rows", "filler_rows", "runs", "dead_tail_rows", "symbols_with_filler",
                                                             "pool_filler_rows", "sensitivity_run_rows")},
          "overlap": pr["overlap"]["counts"], "pit": {"bn1h_vs_klines": len(pr["pit"]["bn1h_vs_klines"]), **pr["pit"]["counts"]["releases"]}}
    rows.append(rec("D-REPL2-0", "pooled", "inconclusive", m0, note="REPL-2 step 0: every reproduction exact, every timing / consistency check passes (descriptive)"))
    for h, v in V["verdicts"].items():
        src = d3 if h.startswith("H-REP-D3SE") else jm
        for s in SEG:
            m = {**common, "source_survivor": ORIG[h]["id"], "source_numbers": ORIG[h]["numbers"], "family": FAM[h],
                 "p_registered_direction": v["p"][s], "holm3": v["holm3"][s], "sidak_forecast": v["sidak_forecast"][s],
                 "sidak_program": v["sidak_program"][s], "n_trials": V["n_trials"], "overall": v["overall"]}
            if h.startswith("H-REP-D3SE"):
                m["p_normal_approx_post_hoc"] = normal_p(src[s], h)
                m["sidak_program_normal_approx_post_hoc"] = C.sidak(m["p_normal_approx_post_hoc"], V["n_trials"]["PROGRAM"])
            if h == "H-REP-D3SE-BN":
                m.update({k: src[s][k] for k in ("ratio_el", "lb95", "ub95", "p_le1", "p_le_threshold", "jumps_el", "sum_mu_el", "elevated_bins",
                                                 "valid_bins", "days", "days_el", "ratio_non_el", "relative_risk", "by_component", "symbols")})
            elif h == "H-REP-D3SE-BN-CAL":
                m.update({k: src[s][k] for k in ("cal", "cal_lb95", "cal_ub95", "p_cal_ge1", "jumps_el", "sum_lam_el", "elevated_bins")})
            else:
                m.update({k: src[s].get(k) for k in ("eligible", "candidates", "rho", "rho_p10", "rho_p90", "p_rho_le_0.3", "top_k", "top", "R_top",
                                                     "top_lb95", "top_ub95", "p_top_le_1.5", "terciles", "median_ratio_P", "median_ratio_T", "days_T")})
            rows.append(rec(h, SEG[s], v[s], m, note=f"REPL-2 {h} {s}: {v[s]} (overall {v['overall']})"))
    for r in rows:
        _write(r)
    return rows


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "verdicts"
    if cmd == "verdicts":
        print(json.dumps(C.jsonable(verdicts()), indent=1, default=str))
    else:
        print(len(record(sys.argv[2], sys.argv[3])), "rows recorded")
