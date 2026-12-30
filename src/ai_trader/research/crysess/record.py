"""CRYSESS verdict rows (block rule as registered at b199e14; crysess.run.verdicts wrote verdicts.json).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.crysess.record <registration> <premise> <ledger>

One row per id and segment (llm_in_sample, clean_holdout) with the block verdict of that segment, and one pooled row for
D-CRYSESS-0. The exact lines are captured in data/research/crysess/append/results.append for the commit on origin's blob.
TRT-USOPEN-CRY-L is recorded by crysess.later.record after its read (on or after 2027-07-06).
"""

from __future__ import annotations

import sys

from ai_trader.research.crysess import common as C

FILES = {"TRT-USOPEN-CRY": "res_usopen.json", "TRT-USHRVAR-CRY": "res_ushrvar.json"}
KEEP = ("n", "k", "rho", "raw_rho", "p_perm", "boot", "fisher", "fisher_contra", "fisher_lb", "pass", "fail", "decisive_p", "decisive_p_analytic", "own_label")


def _slim(t: dict) -> dict:
    return {k: t.get(k) for k in KEEP if k in t}


def _seg(x: dict) -> dict:
    arms = {}
    for k, v in x["arms"].items():
        arms[k] = ({"test": _slim(v["test"]), "units": v["units"], "cross_venue": v.get("cross_venue")} if k == "binance" else _slim(v))
    return {"n_units": x["n_units"], "halves": x["halves"], "median": x.get("median_opens") or x.get("median_days"), "primary": _slim(x["primary"]),
            "pooled": x["pooled"], "breakeven": x["breakeven"], "arms": arms}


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
                         "sidak": o["sidak"], "later_read": "TRT-USOPEN-CRY-L" if h == C.PRIMARY else None}
        for seg, name in C.SEGMENTS.items():
            s = x["segments"][seg]
            p = s["primary"]
            m = base | {"segment_verdict": o["verdicts"][seg], "segment_own_rule_pass": s["pass"], "segment_own_rule_fail": s["fail"], "segment": _seg(s)}
            note = (f"CRYSESS {h} {name}: {o['verdicts'][seg]} (overall {o['verdicts']['overall']}); partial Spearman of the half-1 / half-2 residuals "
                    f"{p['rho']:.3f} (coin-bootstrap p10 {p['boot']['p10']:.3f}, p95 {p['boot']['p95']:.3f}; P*(rho <= 0.1) {p['decisive_p']:.4f}, Fisher "
                    f"{p['decisive_p_analytic']:.3g}; perm p {p['p_perm']:.3g}), n {p['n']}; own rule {'passes' if s['pass'] else ('fails' if s['fail'] else 'neither')}; "
                    f"break-even matters: {s['breakeven'].get('matters')}")
            C.record(h, name, o["verdicts"][seg], m, note=note, data=f"data/research/crysess/{f}", registry=reg)
    parts = {q: C.load(f"premise_{q}.json") for q in "abcde"}
    C.record("D-CRYSESS-0", "pooled", "inconclusive",
             common | {"family": "data_quality", "descriptive": True, "all_pass": pr["all_pass"], "checks": pr["checks"], "n_pins": len(pr["pins"]),
                       "reproductions": {"sigbias": parts["a"]["sigbias"], "tfgap": parts["a"]["tfgap"], "house": parts["a"]["house"], "session": parts["a"]["session"]},
                       "panel_qa": {"universe": parts["b"]["universe"], "qa": parts["b"]["qa"], "bn": parts["b"]["bn"]},
                       "counts": {k: parts["c"][k] for k in ("IS", "HO", "bn_arm")} | {"later": {k: v for k, v in parts["c"]["later"].items() if k != "launch_ms"}},
                       "synthetic": {k: v for k, v in parts["d"].items() if k != "checks"},
                       "power": {"stated": parts["e"]["stated"], "ip1": parts["e"]["ip1"], "priors": parts["e"]["priors"]}},
             note="CRYSESS premise outputs: RB-1 reproductions (TRT-SIGBIAS and TRT-TFGAP exact, the house 1h sigma = SIGAUD's frame, the session-hour "
                  "mapping and NYSE calendar), panel QA, counts, synthetic checks, placebo power pilot (descriptive placeholder verdict)",
             data="data/research/crysess/premise.json", registry=reg)


if __name__ == "__main__":
    record(*sys.argv[1:4])
