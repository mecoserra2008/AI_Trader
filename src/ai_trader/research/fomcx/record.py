"""FOMCX record step (bookkeeping only; the statistics are run.stats', frozen at the premise commit).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.fomcx.record

Writes 7 rows through ai_trader.research.hypotheses.record (origin's registry patched in memory; each written line captured for the
commit): D-FOMCX-P pooled (descriptive), and llm_in_sample / clean_holdout rows of REP-D2FOMC-ES, MEC-FOMCDAY-ETF and REP-IEV-CPI.
Adds one post hoc descriptive (labelled, no verdict weight): leave-one-event-out ranges of each primary estimate.
"""

from __future__ import annotations

import numpy as np

from . import common as C
from . import design as DE

DATA = "data/research/fomcx/res_fomcx.json; data/research/fomcx/premise.json; research/reports/fomcx_2026-12-30.md"


def loo_ratio(pairs: list[dict]) -> dict:
    evs = sorted({p["event"] for p in pairs})
    out = {}
    for e in evs:
        q = [p for p in pairs if p["event"] != e]
        out[e] = float(sum(p["S"] for p in q) / sum(np.mean(p["b"]) for p in q))
    return {"min": min(out.values()), "max": max(out.values()), "without_each": out}


def loo_mean(vals: dict) -> dict:
    out = {k: float(np.mean([v for j, v in vals.items() if j != k])) for k in vals} if len(vals) > 1 else {}
    return {"min": min(out.values()), "max": max(out.values()), "without_each": out} if out else {}


def post_hoc() -> dict:
    es = DE.es_pairs("primary")["pairs"]
    et = DE.etf_pairs()["pairs"]
    res = C.load("res_fomcx.json")
    return {"REP-D2FOMC-ES": {s: loo_ratio(DE.by_seg(es, s)) for s in ("IS", "HO")},
            "MEC-FOMCDAY-ETF": {e: loo_ratio(DE.by_seg(et, e)) for e in ("E1", "E2", "HO")},
            "REP-IEV-CPI": {e: loo_mean(res["REP-IEV-CPI"]["primary"][e]["events"]) for e in ("E1", "E2")}}


def _prim(r: dict) -> dict:
    keep = ("rr", "mean", "median", "sd", "n", "lb95", "ub95", "p", "p_cal", "pass", "fail", "boot_pass", "boot_fail", "events", "pairs", "thr", "t",
            "tloc", "share_pos", "glm", "se_ln_rr")
    return {k: r[k] for k in keep if k in r}


def main() -> list[dict]:
    pr = C.load("premise.json")
    res = C.load("res_fomcx.json")
    ph = post_hoc()
    C.save("post_hoc_loo.json", ph)
    reg = C.origin_registry()
    n = res["n_trials"]
    rows = []
    base = {"charter": "v4", "programme": C.PROGRAMME, "premise_commit": "361efa5", "registered_commit": "e70dcdb", "ledger_commit": "477871d",
            "rule": "calibrated design-null (pass above the segment null's q95 at the H0 boundary; contradict below its q05 at the H1 boundary)"}
    rows.append(C.record("D-FOMCX-P", "pooled", "inconclusive", {
        **base, "result": "descriptive", "bug": False, "n_trials_counted": False, "checks_pass": sum(pr["checks"].values()), "checks": len(pr["checks"]),
        "power": pr["power"], "thresholds": pr["thresholds"], "counts": pr["counts"],
        "rb1": {"AUD-D2-TAIL-FOMC": [13.858, 8.000], "H-O6F-1a": [0.49306, 0.55720], "d2gate_matching_releases": 222, "tfsessx_kept": [12442, 12442]},
        "text_correction": "the premise report and the registration comment state 15 IS events / 29 pairs for REP-D2FOMC-ES; the registered design (and every threshold and power figure) has 14 / 27: 2024-09-18 keeps only 3 baseline days with a trailing scale (diary mistake entry)"},
        note="FOMCX premise outputs (commit 361efa5; 48 / 48 checks). RB-1 exact (D2GATE FOMC tail, D2GATE matching, H-O6F-1a, O6F matched days, TFSESSX QA counts, TFLONG rows). PS-1(d) amendments before registration: vol-standardised day values, lev for CPI, calibrated design-null rule. Text correction: REP-D2FOMC-ES's registered design has 14 IS events / 27 pairs, not the 15 / 29 the premise report states.",
        data=DATA, registry=reg))
    specs = (("REP-D2FOMC-ES", ("IS",), "HO", "FORECAST", "replication"), ("MEC-FOMCDAY-ETF", ("E1", "E2"), "HO", "FORECAST", "mechanical"),
             ("REP-IEV-CPI", ("E1", "E2"), "HO", "OPTIONS", "replication"))
    notes = {
        "REP-D2FOMC-ES": lambda R: (f"Vol-standardised variance of the ES / NQ bars opening 14:00 and 15:00 ET on FOMC statement days vs D2GATE's 8 matched days: "
                                    f"IS RR {R['primary']['IS']['rr']:.2f} (14 statements, 27 pairs; pass threshold 2.694, p_cal {R['primary']['IS']['p_cal']:.1e}; "
                                    f"bootstrap {R['primary']['IS']['lb95']:.2f}-{R['primary']['IS']['ub95']:.2f}; GLM p {R['primary']['IS']['glm']['p_an']:.4f}); "
                                    f"HO RR {R['primary']['HO']['rr']:.2f} (4 statements; threshold 3.140; bootstrap {R['primary']['HO']['lb95']:.2f}-{R['primary']['HO']['ub95']:.2f}). "
                                    "Heavy event concentration (IS per-event ratios 0.01-108; 2024-12-18 alone 108x; LOO range in post_hoc_loo.json)."),
        "MEC-FOMCDAY-ETF": lambda R: (f"Vol-standardised open-to-close variance on FOMC days, IVV / QQQ / DIA / IWM vs the same weekday's previous 4 event-free weeks: "
                                      f"2017-21 {R['primary']['E1']['rr']:.2f} (39, threshold 1.879, p_cal {R['primary']['E1']['p_cal']:.2f}), "
                                      f"2022-25H1 {R['primary']['E2']['rr']:.2f} (28, threshold 2.461, p_cal {R['primary']['E2']['p_cal']:.3f}), "
                                      f"2025H2-26H1 {R['primary']['GAP']['rr']:.2f} (reported), HO {R['primary']['HO']['rr']:.2f} (4, threshold 2.828). Passes in 2022-25H1 only."),
        "REP-IEV-CPI": lambda R: (f"lev = ln w1(D) - mean ln w1(matched), BTC, O6F's day rows: 2022-23 mean {R['primary']['E1']['mean']:.3f} (8 CPI days, threshold 0.212, "
                                  f"p_cal {R['primary']['E1']['p_cal']:.1e}), 2024-26H1 {R['primary']['E2']['mean']:.3f} (14, threshold 0.168, p_cal {R['primary']['E2']['p_cal']:.1e}), "
                                  f"HO {R['primary']['HO']['mean']:.3f} (2 days, both negative; threshold 0.389 / -0.532). Arms: 2020-21 {R['arms']['BTC_2020_2021']['mean']:.3f}, "
                                  f"ETH 2024-26H1 {R['arms']['ETH']['E2']['mean']:.3f}."),
    }
    for hid, is_keys, ho_key, lfam, kind in specs:
        R = res[hid]
        common = {**base, "kind": kind, "prior": C.PRIOR[hid], "family": C.FAMILY[hid], "ledger_family": lfam,
                  "n_trials": {lfam: n[lfam], "PROGRAM": n["PROGRAM"]}, "holm_IS": res["holm_IS"]["holm"][hid], "sidak_IS": res["sidak_IS"][hid],
                  "segment_verdicts": R["verdict"], "premise_power": pr["power"][hid], "post_hoc_loo": {k: {kk: vv for kk, vv in v.items() if kk != "without_each"}
                                                                                                     for k, v in ph[hid].items()}}
        arms = {k: v for k, v in R["arms"].items() if not k.startswith("per_event")}
        rows.append(C.record(hid, "llm_in_sample", R["verdict"]["llm_in_sample"],
                             {**common, "eras": {k: _prim(R["primary"][k]) for k in is_keys}, "arms": arms,
                              **({"reported_GAP": _prim(R["primary"]["GAP"])} if "GAP" in R["primary"] else {})},
                             note=notes[hid](R), data=DATA, registry=reg))
        rows.append(C.record(hid, "clean_holdout", R["verdict"]["clean_holdout"], {**common, "HO": _prim(R["primary"][ho_key])},
                             note=notes[hid](R), data=DATA, registry=reg))
    C.log("recorded", [(r["id"], r["segment"], r["verdict"]) for r in rows])
    return rows


if __name__ == "__main__":
    main()
