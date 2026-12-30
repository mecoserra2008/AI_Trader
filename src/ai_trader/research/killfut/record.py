"""Record KILLFUT's descriptive D-ids (one `pooled` row each, verdict `inconclusive` as the D-id placeholder; the outcome is
metrics.result = 'descriptive' plus the key numbers). Registration 7aadd27; family DESKAUD (no trial count, no DSR).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.killfut.record 7aadd27
"""

from __future__ import annotations

import sys

from . import common as C


def _fut_cells(P: dict, rules=("K1_as_coded", "ROLL_daily", "DD2B_trail3y", "CUSUM", "SPRT", "GS")) -> dict:
    return {r: {s: {k: v for k, v in P[s]["rules"][r].items()} for s in P} for r in rules if r in next(iter(P.values()))["rules"]}


def rows(reg: str) -> list[tuple[str, dict, str, str]]:
    out = []
    p = C.load("D-KILLFUT-P.json")
    out.append(("D-KILLFUT-P", {"rb_all_ok": p["rb_all_ok"], "rb": {k: {kk: v[kk] for kk in ("abs_diff_cap", "abs_diff_truth_q90", "truth_n_equal", "ok")} for k, v in p["rb"].items()},
                                "power": p["power"], "pins": p["pins"]},
                f"KILLFUT D-KILLFUT-P: RB-1 {p['rb_all_ok']} (D-STOPCAP-ORDER exit|0.25 rebuilt through the frozen later path); AUD-STOPCAP-F025-L power to support "
                f"{p['power']['by_offset']['gap+0.00|support_band0.25']['P_supports']:.3f} at gap 0 (median interval width {p['power']['interval_width']['p50']:.2f} sigma)",
                "data/research/killfut/D-KILLFUT-P.json"))
    f = C.load("D-KILL-FUT.json")
    P = f["primary"]
    s = P["+0.47"]["rules"]["SPRT"], P["-0.30"]["rules"]["SPRT"]
    out.append(("D-KILL-FUT", {"rb1": f["rb1_K1_FUT"], "unit": f["unit"], "calibration": f["calibration"], "dd_thresholds": f["dd_thresholds"], "primary": _fut_cells(P),
                               "eras": {e: {"calibration_own_era": v["calibration_own_era"]} for e, v in f["eras"].items()}},
                f"KILLFUT D-KILL-FUT: calibrated SPRT kills a 0.47 FUT sleeve {s[0]['P_kill_within_3y']:.3f} / a -0.30 sleeve {s[1]['P_kill_within_3y']:.3f} within 3 years "
                f"({s[1]['P_kill_within_1y']:.3f} within 1 y); rolling 252-day Sharpe < 0 kills a 0.47 sleeve {P['+0.47']['rules']['ROLL_daily']['P_kill_within_3y']:.3f} within 3 y; "
                f"K1 {P['-0.30']['rules']['K1_as_coded']['P_kill_within_5y']:.3f} at -0.30",
                "data/research/killfut/D-KILL-FUT.json"))
    b = C.load("D-KILL-BOOK.json")
    A = b["bases"]["LIQ6H_PITLIQ50_analog"]["alternatives"]["H1_zero"]
    out.append(("D-KILL-BOOK", {"rb1": b["rb1_K2"], "S_grid": b["S_grid"], "analog_H1_zero": {"calibration": A["calibration"], "oc": _fut_cells(A["oc"], ("ROLL_daily", "K2_FcP_18.11", "K2_Fc_15.17", "DD2B_trail3y", "CUSUM", "SPRT", "GS"))}},
                f"KILLFUT D-KILL-BOOK: on the v1c' analog, calibrated rules (10 % false kill within 2 y at S_d3) kill a zero-edge book "
                f"{A['oc']['zero']['rules']['SPRT']['P_kill_within_1y']:.3f} within 1 y and {A['oc']['zero']['rules']['SPRT']['P_kill_within_2y']:.3f} within 2 y (SPRT); "
                f"K2 18.11 % fires {A['oc']['zero']['rules']['K2_FcP_18.11']['P_kill_within_2y']:.3f} within 2 y at zero",
                "data/research/killfut/D-KILL-BOOK.json"))
    x = C.load("D-SPRT-XREG.json")
    out.append(("D-SPRT-XREG", {"rb1_ok": x["rb1_ok"], "sleeves": {k: {"c_own": v["c_own"], "c_killmon_full": v["c_killmon_full"], "cells": v["cells"], "drift": v["drift"]}
                                                                 for k, v in x["sleeves"].items()}},
                "KILLFUT D-SPRT-XREG: " + "; ".join(f"{k}: false kill at +0.10 cross-era {v['cells'][f'cal_B|read_A']['P_kill_m+0.10']:.3f} (B->A) / "
                                                  f"{v['cells'][f'cal_A|read_B']['P_kill_m+0.10']:.3f} (A->B)" for k, v in x["sleeves"].items()),
                "data/research/killfut/D-SPRT-XREG.json"))
    d = C.load("D-DDMETH.json")
    m = d["methods"]
    out.append(("D-DDMETH", {"rb1": d["rb1"], "pairs": d["pairs"], "families": d["families"], "garch_failures": d["garch_failures"],
                             "methods": {k: {"p90": v["levels"]["p90"]["family_weighted"], "p95": v["levels"]["p95"]["family_weighted"], "p99": v["levels"]["p99"]["family_weighted"],
                                             "p95_ci95": v["levels"]["p95"]["family_weighted_ci95"], "p95_era_2008_2016": v["levels"]["p95"]["era_2008_2016"]["family_weighted"],
                                             "p95_era_2017_2026": v["levels"]["p95"]["era_2017_2026"]["family_weighted"], "calibration_slope": v["calibration"]["slope"]}
                                         for k, v in m.items()}},
                "KILLFUT D-DDMETH: family-weighted exceedance of the p95 threshold (nominal 0.05): " + ", ".join(f"{k} {v['levels']['p95']['family_weighted']:.3f}" for k, v in m.items()),
                "data/research/killfut/D-DDMETH.json"))
    c = C.load("D-COSTOP-ERA.json")
    out.append(("D-COSTOP-ERA", {"rb1": c["rb1"], "venues": c["venues"]},
                "KILLFUT D-COSTOP-ERA: co-stop ratio by era " + "; ".join(f"{v}: " + ", ".join(f"{k} {r['co_stop_ratio']:.2f}" for k, r in t.items() if r.get("co_stop_ratio") is not None)
                                                                  for v, t in c["venues"].items()),
                "data/research/killfut/D-COSTOP-ERA.json"))
    return out


def run(reg: str) -> list[dict]:
    C.registry_patch()
    done = []
    for hid, metrics, note, data in rows(reg):
        m = {"registered": reg, "family": "DESKAUD", "result": "descriptive", "bug": False, "n_trials_counted": False, **metrics}
        done.append(C.record(hid, "pooled", "inconclusive", m, note=note, data=data))
        C.log(f"recorded {hid}: {note[:160]}")
    return done


if __name__ == "__main__":
    run(sys.argv[1])
