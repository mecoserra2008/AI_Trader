"""FUNDTOT verdicts, multiple testing and result rows (block rule as registered in 7e81d17).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.fundtot.record verdicts|record <registration commit> <premise commit>

OSA-FPHI-TOTAL is the programme primary (raw decisive p, its own STD rule). OSA-ERFUND-ROLL is the only secondary, so its Holm
over the secondary set equals its raw decisive p. Holm over both ids and Sidak at ledger n_trials (each id's ledger family and
PROGRAM, from origin's ledger files) are reported on the decisive and on the analytic companion p, not the verdict. Each id
writes one llm_in_sample and one clean_holdout row (the registered segment verdicts); D-FUNDTOT-0 and D-BNFUND21-QA write one
pooled row each. tier3a is false for every id (none is a trading rule; tier3a_eligible false).
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

from . import common as C

FILES = {"OSA-FPHI-TOTAL": "res_total.json", "OSA-ERFUND-ROLL": "res_roll.json"}
LEDGER_FILES = ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml", "research/ledger/forward_reads.yaml",
                "research/ledger/loops.yaml", "scripts/ops/desk_start.sh")


def origin_ledger_root() -> Path:
    d = Path(tempfile.mkdtemp(prefix="fundtot_ledger_"))
    for rel in LEDGER_FILES:
        r = subprocess.run(["git", "show", f"origin/main:{rel}"], cwd=C.ROOT, capture_output=True)
        if r.returncode != 0:
            continue
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(r.stdout)
    return d


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials

    R = {h: C.load(f) for h, f in FILES.items()}
    root = origin_ledger_root()
    fam = {h: family_of(C.FAMILY[h], root=root) for h in R}
    nt = {"PROGRAM": n_trials("PROGRAM", root=root)} | {f: n_trials(f, root=root) for f in set(fam.values())}
    hs = C.holm({h: R[h].get("decisive_p") for h in C.SECONDARIES})
    ha = C.holm({h: R[h].get("decisive_p") for h in R})
    haa = C.holm({h: R[h].get("decisive_p_analytic") for h in R})
    out = {}
    for h, r in R.items():
        ov = r["verdict"]
        if h in C.SECONDARIES and ov == "supports" and not (hs.get(h) is not None and hs[h] < 0.05):
            ov = "inconclusive"
        out[h] = {"verdict": ov, "segment_verdicts": r["segment_verdicts"], "decisive_p": r.get("decisive_p"),
                  "decisive_p_analytic": r.get("decisive_p_analytic"), "block_holm": hs.get(h), "holm_all": ha.get(h), "holm_all_analytic": haa.get(h),
                  "ledger_family": fam[h],
                  "sidak": {"family": C.sidak(r.get("decisive_p"), nt[fam[h]]), "program": C.sidak(r.get("decisive_p"), nt["PROGRAM"]),
                            "family_analytic": C.sidak(r.get("decisive_p_analytic"), nt[fam[h]]),
                            "program_analytic": C.sidak(r.get("decisive_p_analytic"), nt["PROGRAM"])}}
    return {"ids": out, "n_trials": nt}


def _slim_total(sg: dict) -> dict:
    keep = ("n", "clusters", "L", "ratio", "ci90", "boot_se", "delta_se", "undefined_draws", "p_lo", "p_hi", "p_band", "p_analytic", "sum_num", "sum_den")
    return {"day": {k: sg["day"].get(k) for k in keep}, "symbol": {k: sg["symbol"].get(k) for k in keep}, "part": sg["part"], "rows": sg["rows"],
            "days": sg["days"], "symbols": sg["symbols"], "comparators": sg["comparators"]}


def record(reg_commit: str, premise_commit: str) -> None:
    V = verdicts()
    C.save("verdicts.json", V)
    reg = C.origin_registry()
    pr = C.load("premise.json")
    common = {"registered": reg_commit, "premise_commit": premise_commit, "n_trials": V["n_trials"], "run": True}

    def base(h):
        o = V["ids"][h]
        return common | {"family": C.FAMILY[h], "ledger_family": o["ledger_family"], "overall_verdict": o["verdict"], "segment_verdicts": o["segment_verdicts"],
                         "decisive_p": o["decisive_p"], "decisive_p_analytic": o["decisive_p_analytic"], "block_holm": o["block_holm"],
                         "holm_all": o["holm_all"], "holm_all_analytic": o["holm_all_analytic"], "sidak": o["sidak"]}

    f = C.load("res_total.json")
    for seg, lab in (("llm_in_sample", "EARLY"), ("clean_holdout", "HO")):
        sg = f["segments"][lab]
        m = base("OSA-FPHI-TOTAL") | {"phi_T": f["phi_T"], "edge": f["edge"], "fit": f["fit"], "fit_rows": f["fit_rows"], "segment": _slim_total(sg)}
        if seg == "clean_holdout":
            m["arms"] = {k: (v if k not in ("bybit_IS_fit_sample", "bybit_HO_seen", "binance_MID_information") else _slim_total(v)) for k, v in f["arms"].items()}
        p, d, s = sg["part"], sg["day"], sg["symbol"]
        note = (f"FUNDTOT OSA-FPHI-TOTAL {seg} (Binance {lab}): {f['segment_verdicts'][seg]} (overall {f['verdict']}); total-calibrated phi_T {f['phi_T']} per 8 h "
                f"(Bybit IS D(0.85)); L = ln(sum realised 24 h / sum cost at phi_T) {p['L']:.4f} (ratio {p['ratio']:.3f}); 90 % day {[round(x, 4) for x in d['ci90']]}, "
                f"symbol {[round(x, 4) for x in s['ci90']]}; band [ln 0.8, ln 1.25]; decisive p {p['decisive_p']:.4f} (analytic {p['decisive_p_analytic']:.4f}); "
                f"{sg['rows']} rows, {sg['symbols']} symbols, {sg['days']} days; L at 0.40 {sg['comparators']['L_040']:.3f}, at 0.85 {sg['comparators']['L_085']:.3f}")
        C.record("OSA-FPHI-TOTAL", seg, f["segment_verdicts"][seg], m, note=note, data="data/research/fundtot/res_total.json", registry=reg)
    r = C.load("res_roll.json")
    o = V["ids"]["OSA-ERFUND-ROLL"]
    for seg, labs in (("llm_in_sample", ("ERA1", "ERA2")), ("clean_holdout", ("HO",))):
        m = base("OSA-ERFUND-ROLL") | {"segments": {lab: r["segments"][lab] for lab in labs}, "loss": "squared error (mean loss); MAE descriptive"}
        if seg == "clean_holdout":
            m["arms"] = r["arms"]
        txt = "; ".join(f"{lab}: L {r['segments'][lab]['L']:.3f} (ratio {r['segments'][lab]['ratio']:.3f}), mean d {r['segments'][lab]['mean_d']:.5f} "
                        f"(MSE flat {r['segments'][lab]['mse_flat']:.5f} -> roll {r['segments'][lab]['mse_roll']:.5f}), p_gain {r['segments'][lab]['p_gain']:.4f}, "
                        f"pass {r['segments'][lab]['pass']}, n {r['segments'][lab]['n']}" for lab in labs)
        C.record("OSA-ERFUND-ROLL", seg, o["segment_verdicts"][seg], m,
                 note=f"FUNDTOT OSA-ERFUND-ROLL {seg}: {o['segment_verdicts'][seg]} (overall {o['verdict']}; block Holm {o['block_holm']:.4f}); {txt}",
                 data="data/research/fundtot/res_roll.json", registry=reg)
    parts = {q: C.load(f"premise_{q}.json") for q in ("repro", "qa", "null", "pilot", "pins")}
    C.record("D-FUNDTOT-0", "pooled", "inconclusive",
             common | {"family": "data_quality", "descriptive": True, "all_pass": pr["all_pass"], "checks": pr["checks"], "inputs": pr["inputs"],
                       "reproductions": {k: parts["repro"][k] for k in ("R1", "R2", "R3", "R4", "R5", "R6")},
                       "null": {k: v for k, v in parts["null"].items() if k not in ("checks", "part", "all_pass")},
                       "power": {k: parts["pilot"][k] for k in ("se", "total_power", "total_power_stated", "roll_power")}},
             note="FUNDTOT premise outputs: RB-1 reproductions (OSA-FPHI-REFIT and its post hoc ratio of sums, H-REP-FREAD-BN, FUNDDECAY's and REPL-2b's panels rebuilt from raw, REP-DECAY-DBT counts, AUD-ER-FUND, TRENDCOST's trailing term), PS-1(d) null simulations, pilot power, pins (descriptive placeholder verdict; 37 / 37 checks pass)",
             data="data/research/fundtot/premise.json", registry=reg)
    q = parts["qa"]
    C.record("D-BNFUND21-QA", "pooled", "inconclusive",
             common | {"family": "data_quality", "descriptive": True, "all_pass": q["all_pass"], "checks": q["checks"],
                       **{k: q[k] for k in ("counts", "tie_rule", "early_symbols_with_gap_over_8h", "payer_sign", "early_last_positive_share", "realised_coverage",
                                            "tradfi_symbols", "bybit", "lake_subset_HO_D085", "deribit", "roll_counts")}},
             note="FUNDTOT D-BNFUND21-QA: Binance 2021-04 .. 2022 funding origins usable for a total phi: mid-rank flag = 3,333 extremes (tie-inclusive 7,433), all 8 h, no gap > 8 h, payer sign = Bybit's (92 % daily agreement), realised complete, D(0.85) 3,045 rows / 35 symbols / 550 days (descriptive placeholder verdict)",
             data="data/research/fundtot/premise_qa.json", registry=reg)


def main(argv: list[str]) -> None:
    if argv[0] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1))
    elif argv[0] == "record":
        record(argv[1], argv[2])


if __name__ == "__main__":
    main(sys.argv[1:])
