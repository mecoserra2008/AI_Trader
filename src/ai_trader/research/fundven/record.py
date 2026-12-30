"""FUNDVEN result rows (block rule as registered in 040071d; tests run on code frozen at d5a274f).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.fundven.record <registration commit> <premise commit> <ledger commit>

OSA-FUNDTAB-ROLL (primary) writes one llm_in_sample and one clean_holdout row; D-FUNDVEN-0, D-FUNDVEN-ARITH and D-BNFUND-FEED write
one pooled descriptive row each (placeholder verdict inconclusive). tier3a is false for every id (tier3a_eligible false). Sidak
uses ledger.n_trials on origin's ledger files at record time (run.verdicts used the working tree's older results file).
"""

from __future__ import annotations

import subprocess
import sys

from . import common as C


def origin_ntrials() -> dict:
    from ai_trader.research import ledger

    root = C.OUT / "ledger_root"
    subprocess.run(["git", "fetch", "-q", "origin"], cwd=C.ROOT, check=True)
    for f in ("research/hypotheses.yaml", "research/ledger/trials.yaml", "research/ledger/forward_reads.yaml", "research/hypotheses_results.jsonl",
              "scripts/ops/desk_start.sh"):
        b = subprocess.run(["git", "show", f"origin/main:{f}"], cwd=C.ROOT, capture_output=True, check=True).stdout
        C.guard(root / f).write_bytes(b)
    return {f: ledger.n_trials(f, root=root) for f in ("FORECAST", "PROGRAM")}


def _seg(s: dict) -> dict:
    p = s["part"]
    return {"L": p["L"], "ratio": p.get("ratio"), "ci90_month": s["month"]["ci90"], "ci90_symbol": s["symbol"]["ci90"], "p_band_month": s["month"]["p_band"],
            "p_band_symbol": s["symbol"]["p_band"], "p_analytic": p.get("decisive_p_analytic"), "pass": p["pass"], "contra": p["contra"], "side": p.get("side"),
            "rows": s["rows"], "months": s["months"], "symbols": s["symbols"], "comparators": s["comparators"], "level_share": s["level_share"], "by_month": s["by_month"]}


def record(reg_commit: str, premise_commit: str, ledger_commit: str) -> None:
    V = C.load("verdicts.json")
    nt = origin_ntrials()
    o = V["ids"][C.PRIMARY]
    o["sidak"] = {"family": C.sidak(o["decisive_p"], nt["FORECAST"]), "family_analytic": C.sidak(o["decisive_p_analytic"], nt["FORECAST"]),
                  "program": C.sidak(o["decisive_p"], nt["PROGRAM"])}
    V["n_trials"] = nt | {"source": "origin's ledger files at record time"}
    C.save("verdicts_origin.json", V)
    reg = C.origin_registry()
    common = {"registered": reg_commit, "premise_commit": premise_commit, "ledger_commit": ledger_commit, "n_trials": V["n_trials"], "run": True}
    r = C.load("res_tab.json")
    base = common | {"family": "DESKAUD", "ledger_family": o["ledger_family"], "overall_verdict": o["verdicts"]["overall"],
                     "segment_verdicts": {k: o["verdicts"][k] for k in ("llm_in_sample", "clean_holdout")}, "decisive_p": o["decisive_p"],
                     "decisive_p_analytic": o["decisive_p_analytic"], "sidak": o["sidak"]}
    arms = r["arms"]
    for seg, names in (("llm_in_sample", C.IS_SEGS), ("clean_holdout", C.HO_SEGS)):
        m = base | {"segments": {s: _seg(r["segments"][s]) for s in names},
                    "decisive_p_segment": r["decisive_p_is"] if seg == "llm_in_sample" else r["decisive_p_ho"],
                    "arms": {k: {s: v for s, v in arms[k].items() if s in names} for k in ("window_30d", "window_180d", "horizon_7d", "by_interval")}}
        if seg == "clean_holdout":
            m["arms"] |= {"bybit_2026_12_partial": arms["bybit_2026_12_partial"], "deribit_all_months": arms["deribit_all_months"]}
        txt = "; ".join(f"{s} L {r['segments'][s]['part']['L']:+.3f} month [{r['segments'][s]['month']['ci90'][0]:+.3f}, {r['segments'][s]['month']['ci90'][1]:+.3f}] "
                        f"symbol [{r['segments'][s]['symbol']['ci90'][0]:+.3f}, {r['segments'][s]['symbol']['ci90'][1]:+.3f}] "
                        f"({'passes' if r['segments'][s]['part']['pass'] else ('contradicts' if r['segments'][s]['part']['contra'] else 'neither')})" for s in names)
        note = f"FUNDVEN OSA-FUNDTAB-ROLL {seg} (trailing 90-day table by venue x interval x side): {o['verdicts'][seg]} (overall {o['verdicts']['overall']}); {txt}"
        C.record(C.PRIMARY, seg, o["verdicts"][seg], m, note=note, data="data/research/fundven/res_tab.json", registry=reg)
    pr = C.load("premise.json")
    parts = {q: C.load(f"premise_{q}.json") for q in "abcd"}
    C.record("D-FUNDVEN-0", "pooled", "inconclusive",
             common | {"family": "data_quality", "descriptive": True, "all_pass": pr["all_pass"], "checks": pr["checks"],
                       "rb1": {k: parts["a"][k] for k in ("phi_T", "EARLY", "HO", "phi_8h_cell", "phi_7d", "own_fits")},
                       "counts": {k: {kk: v[kk] for kk in ("months", "counts", "symbols")} for k, v in parts["b"].items() if k in C.SEG},
                       "calibration": parts["c"]["calibration"]["best"],
                       "worlds": {w: {k: parts["c"][w][k] for k in ("is_joint", "ho_joint", "overall", "any_contra")} for w in ("constant", "drift", "constant_m0", "constant_m20", "drift_m20")},
                       "power": parts["d"]},
             note="FUNDVEN premise outputs: RB-1 reproduction of FUNDTOT, segment counts, the AR(1) null simulation of the trailing table, power and the later reads' pins (descriptive placeholder verdict; 7 / 7 checks pass)",
             data="data/research/fundven/premise.json", registry=reg)
    a = C.load("res_arith.json")
    C.record("D-FUNDVEN-ARITH", "pooled", "inconclusive", common | {"family": "DESKAUD", "descriptive": True, "result": "descriptive",
                                                                       **{k: a[k] for k in ("options", "BYHO", "BNHO", "ws16_funding_term", "d_er_gate_net_arm_c", "xs_flags")}},
             note="FUNDVEN D-FUNDVEN-ARITH: what each funding cost option (venue constants, 0.85, the trailing table, 0.40) does to printed costs, realised calibration and within-day ranks on the HO panels; WS16's E[R] term, D-ER-GATE-NET's arm (c) and the xs prints use no phi (descriptive)",
             data="data/research/fundven/res_arith.json", registry=reg)
    f = C.load("res_feed.json")
    C.record("D-BNFUND-FEED", "pooled", "inconclusive", common | {"family": "DESKAUD", "descriptive": True, **f},
             note="FUNDVEN D-BNFUND-FEED: Binance funding on disk ends 2026-11-30 (archive) / 2026-12-29 (REST top-up); no scheduled job refreshes it; a refresh is about 0.15 MB a month (relx_data funding + bnrefresh funding, a download and the user's decision); OSA-FPHI-BN-L records run false without it (descriptive)",
             data="data/research/fundven/res_feed.json", registry=reg)


if __name__ == "__main__":
    record(sys.argv[1], sys.argv[2], sys.argv[3])
