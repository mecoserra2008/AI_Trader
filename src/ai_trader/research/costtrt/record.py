"""COSTTRT: record the result rows (hypotheses.record; appended bytes captured for the AC-1 commit) from the saved outputs.
Refuses unless D-COSTTRT-0's core items passed (RB-1).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.costtrt.record
"""

from __future__ import annotations

import json

from ai_trader.research.costtrt import common as C


def _sidak(p, fam):
    from ai_trader.research import ledger as L

    nf, npg = L.n_trials(fam), L.n_trials("PROGRAM")
    return {"N_family": nf, "family": fam, "N_program": npg, "p_sidak_family": C.sidak(p, nf), "p_sidak_program": C.sidak(p, npg)}


def _trait_metrics(r: dict, extra: tuple = ()) -> dict:
    m = {k: r[k] for k in ("units", "rho", "unit_boot", "day_boot", "rule", "desc", "subpart_B1_B2") if k in r}
    for k in ("within_tier", "forecast_mae", "tier_ref", "units_by_tier") + extra:
        if k in r:
            m[k] = r[k]
    return m


def main() -> list[dict]:
    rep = C.load("repro_all.json")
    if not rep.get("pass_core"):
        raise RuntimeError("D-COSTTRT-0 core did not pass: no target rows")
    R = C.load("stats_results.json")
    sha = R["fit_sha256"]
    holm = R["holm_secondaries"]["adjusted"]
    V = R["verdicts"]
    rows = []
    d0 = {k: rep[k] for k in ("taker_tiers", "peg_tiers", "compact", "tf_sessions", "trt_peg", "pit", "pegwin_w300")}
    d0["premise"] = {k: C.load(f"premise_{k}.json") for k in ("comparators", "counts", "sanity", "power")}
    d0["premise"]["comparators"] = {k: d0["premise"]["comparators"][k] for k in ("checks", "pass", "lines")}
    rows.append(C.record("D-COSTTRT-0", "inconclusive", {"pass": bool(rep["pass_core"] and rep["pass_pegwin"]), "pass_core": rep["pass_core"],
                                                         "pass_pegwin": rep["pass_pegwin"], "items": d0, **_sidak(None, "OTHER")},
                         note="COSTTRT step 0: COSTAUD's taker / peg tier means, TradFi sessions, stop p99 and H-TRT-PEG rho reproduced exactly from its per-decision files; PIT; the window simulator equals COSTAUD's peg at 15 min. Descriptive."))
    t = R["TAKSLIP"]
    rows.append(C.record("H-TRT-TAKSLIP", V["H-TRT-TAKSLIP"], {**_trait_metrics(t), "fit_sha256": sha, **_sidak(t["rule"]["p_decisive"], "FORECAST")},
                         note="TRT-TAKSLIP primary: per symbol-tier mean taker slip, Spearman Part A (Nov) vs Part B (Dec), unit + day bootstraps."))
    p = R["PEGCOST"]
    rows.append(C.record("H-TRT-PEGCOST", V["H-TRT-PEGCOST"], {**_trait_metrics(p), "arm_4h": _trait_metrics(R["PEGCOST_4h"]), "p_holm_block": holm["H-TRT-PEGCOST"],
                                                               "fit_sha256": sha, **_sidak(p["rule"]["p_decisive"], "FORECAST")},
                         note="TRT-PEGCOST: per symbol-tier mean REPEG decision cost, Nov vs Dec; verdict after Holm over the four secondaries."))
    f = R["TFSLIP"]
    rows.append(C.record("H-TRT-TFSLIP", V["H-TRT-TFSLIP"], {**_trait_metrics(f, ("median_robustness", "session_arm")), "p_holm_block": holm["H-TRT-TFSLIP"],
                                                             "fit_sha256": sha, **_sidak(f["rule"]["p_decisive"], "FORECAST")},
                         note="TRT-TFSLIP: per TradFi symbol mean taker slip at USD 100, Nov vs Dec; verdict after Holm over the four secondaries."))
    s = R["STOPSLIP"]
    rows.append(C.record("H-TRT-STOPSLIP", V["H-TRT-STOPSLIP"], {**_trait_metrics(s), "stop_mid_robustness": _trait_metrics(R["STOPSLIP_mid"]),
                                                                 "p_holm_block": holm["H-TRT-STOPSLIP"], "fit_sha256": sha, **_sidak(s["rule"]["p_decisive"], "FORECAST")},
                         note="TRT-STOPSLIP: per symbol-tier p95 of stop slip (3 s method), Nov vs Dec; verdict after Holm over the four secondaries."))
    w = R["PEGWIN"]
    m = {**w, "p_holm_block": holm["H-TRT-PEGWIN"], "fit_sha256": sha, **_sidak(w.get("p_lt0"), "FORECAST")}
    if "not_run" in w:
        m["run"] = False
    rows.append(C.record("H-TRT-PEGWIN", V["H-TRT-PEGWIN"], m,
                         note="TRT-PEGWIN: per-coin window chosen on Nov (TW-1 edge rule) vs 15 min, Dec paired cost difference; verdict after Holm."))
    C.save("recorded.json", rows)
    return rows


if __name__ == "__main__":
    for r in main():
        print(r["id"], r["verdict"])
    print(json.dumps({"ok": True}))
