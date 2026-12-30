"""VOVREP verdict rows (block rule as registered at d8950ab; vovrep.run.verdicts wrote verdicts.json).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.vovrep.record <registration> <premise> <ledger>

One row per id and segment (llm_in_sample, clean_holdout) with the block verdict of that segment, and one pooled row for
D-VOVREP-0. The exact lines are captured in data/research/vovrep/append/results.append for the commit on origin's blob.
"""

from __future__ import annotations

import sys

from ai_trader.research.vovrep import common as C

FILES = {"REP-VOV-ALLPERP": "res_allperp.json", "REP-VOV-BN": "res_bn.json"}
KEEP = ("n", "k", "rho", "raw_rho", "p_perm", "boot", "fisher", "fisher_contra", "fisher_lb", "pass", "fail", "decisive_p", "decisive_p_analytic", "own_label")


def _slim(t: dict) -> dict:
    return {k: t.get(k) for k in KEEP if k in t}


def _seg(x: dict) -> dict:
    arms = {}
    for k, v in x["arms"].items():
        arms[k] = v if k in ("disattenuated", "cross_venue") else (_slim(v) | ({"halves": v["halves"]} if "halves" in v else {}))
    return {"n_units": x["n_units"], "halves": x["halves"], "median": x.get("median_days") or x.get("median_origins"), "primary": _slim(x["primary"]),
            "level_arm": _slim(x["level_arm"]), "pooled": x["pooled"], "breakeven": x["breakeven"], "arms": arms}


def record(reg_commit: str, premise_commit: str, ledger_commit: str) -> None:
    V = C.load("verdicts.json")
    R = {h: C.load(f) for h, f in FILES.items()}
    reg = C.origin_registry()
    pr = C.load("premise.json")
    common = {"registered": reg_commit, "premise_commit": premise_commit, "ledger_commit": ledger_commit, "n_trials": V["n_trials"], "run": True}
    for h, f in FILES.items():
        o, x = V["ids"][h], R[h]
        base = common | {"family": C.FAMILY[h], "ledger_family": o["ledger_family"], "overall": o["verdicts"]["overall"], "own_rule": o["own_rule"],
                         "decisive_p": o["decisive_p"], "decisive_p_analytic": o["decisive_p_analytic"], "holm": o["holm"], "holm_analytic": o["holm_analytic"],
                         "sidak": o["sidak"], "later_read": "REP-VOV-ALLPERP-L" if h == "REP-VOV-ALLPERP" else None}
        for seg, name in C.SEGMENTS.items():
            s = x["segments"][seg]
            p = s["primary"]
            m = base | {"segment_verdict": o["verdicts"][seg], "segment_own_rule_pass": s["pass"], "segment_own_rule_fail": s["fail"], "segment": _seg(s)}
            note = (f"VOVREP {h} {name}: {o['verdicts'][seg]} (overall {o['verdicts']['overall']}); partial Spearman of the half-1 / half-2 b residuals "
                    f"{p['rho']:.3f} (coin-bootstrap p10 {p['boot']['p10']:.3f}, p95 {p['boot']['p95']:.3f}; P*(rho <= 0.1) {p['decisive_p']:.4f}, Fisher "
                    f"{p['decisive_p_analytic']:.3g}; perm p {p['p_perm']:.3g}), n {p['n']}; own rule {'passes' if s['pass'] else ('fails' if s['fail'] else 'neither')}; "
                    f"level arm {s['level_arm']['rho']:.3f}")
            C.record(h, name, o["verdicts"][seg], m, note=note, data=f"data/research/vovrep/{f}", registry=reg)
    parts = {q: C.load(f"premise_{q}.json") for q in "abcdef"}
    C.record("D-VOVREP-0", "pooled", "inconclusive",
             common | {"family": "data_quality", "descriptive": True, "all_pass": pr["all_pass"], "checks": pr["checks"], "n_pins": len(pr["pins"]),
                       "reproductions": {"sigbias": parts["a"]["sigbias"], "panel": parts["a"]["panel"], "by1h_rows": parts["a"]["by1h_rows"],
                                         "allperp_house": parts["b"]["allperp_house"], "lake_1d": parts["b"]["lake_1d"],
                                         "bn_vs_lake_binance_spot": parts["b"]["bn_vs_lake_binance"], "btc_bn_vs_by_sigma": parts["b"]["btc_bn_vs_by_sigma"]},
                       "panel_qa": {"bn1h": {k: v for k, v in parts["c"]["bn1h"].items()}, "allperp": parts["c"]["allperp"],
                                    "note": "overlaps D-BN1H-QA (run by another agent, 96f405e) and STRESSCORR's bn1h QA; computed independently here"},
                       "counts": {"allperp": parts["d"]["allperp"], "bn": {k: v for k, v in parts["d"]["bn"].items()}},
                       "synthetic": parts["e"]["synthetic"], "first_run_bar": parts["e"].get("first_run_bar"),
                       "power": {k: parts["f"][k] for k in ("REP-VOV-ALLPERP", "REP-VOV-BN", "REP-VOV-ALLPERP-L", "ip1", "bn_is_choice")}},
             note="VOVREP premise outputs: RB-1 reproductions (TRT-SIGBIAS exact, SIGAUD's daily rows from by1h, the house daily sigma on the lake's daily bars), "
                  "panel QA, counts, the bn1h IS halves, synthetic checks, power (descriptive placeholder verdict)",
             data="data/research/vovrep/premise.json", registry=reg)


if __name__ == "__main__":
    record(*sys.argv[1:4])
