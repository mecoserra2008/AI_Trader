"""FUNDDECAY verdicts, multiple testing and result rows (block rule as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.funddecay.record verdicts|record <registration commit> <premise commit>

OSA-FPHI-REFIT is the programme primary (raw decisive p, its own STD rule). REP-DECAY-DBT is the only secondary, so its Holm
over the secondary set equals its raw decisive p. Holm over both ids and Sidak at ledger n_trials (each id's ledger family and
PROGRAM, from origin's ledger files) are reported on the decisive and on the analytic companion p, not the verdict. Each id
writes one llm_in_sample and one clean_holdout row (the registered segment verdicts); D-FUNDDECAY-0 writes one pooled row.
tier3a is false for every id (none is a trading rule; tier3a_eligible false).
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

from . import common as C

FILES = {"OSA-FPHI-REFIT": "res_refit.json", "REP-DECAY-DBT": "res_dbt.json"}
LEDGER_FILES = ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml", "research/ledger/forward_reads.yaml",
                "research/ledger/loops.yaml")


def origin_ledger_root() -> Path:
    d = Path(tempfile.mkdtemp(prefix="funddecay_ledger_"))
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
        out[h] = {"verdict": r["verdict"], "segment_verdicts": r["segment_verdicts"], "decisive_p": r.get("decisive_p"),
                  "decisive_p_analytic": r.get("decisive_p_analytic"), "block_holm": hs.get(h), "holm_all": ha.get(h), "holm_all_analytic": haa.get(h),
                  "ledger_family": fam[h],
                  "sidak": {"family": C.sidak(r.get("decisive_p"), nt[fam[h]]), "program": C.sidak(r.get("decisive_p"), nt["PROGRAM"]),
                            "family_analytic": C.sidak(r.get("decisive_p_analytic"), nt[fam[h]]),
                            "program_analytic": C.sidak(r.get("decisive_p_analytic"), nt["PROGRAM"])}}
    return {"ids": out, "n_trials": nt}


def _slim_seg(sg: dict) -> dict:
    keep = ("n", "clusters", "median", "ratio_median", "median_085", "ratio_median_085", "ci90", "ci90_085", "boot_se", "gain", "gain_ci90", "p_lo", "p_hi",
            "p_band", "p_gain", "nae_085", "nae_refit", "nae_gain", "nae_gain_p", "mae_log_085", "mae_log_refit", "share_payer_received")
    return {"day": {k: sg["day"].get(k) for k in keep} | {"analytic_p": sg["day"]["analytic"]["p"]},
            "symbol": {k: sg["symbol"].get(k) for k in keep} | {"analytic_p": sg["symbol"]["analytic"]["p"]},
            "part": sg["part"], "rows": sg["rows"], "eligible_rows": sg["eligible_rows"], "days": sg["days"], "symbols": sg["symbols"],
            "refit_sign_flips": sg["refit_sign_flips"], "materiality": sg["materiality"], "mean_bias": sg["mean_bias"]}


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

    f = C.load("res_refit.json")
    for seg, lab in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        sg = f.get("segments", {}).get(lab)
        m = base("OSA-FPHI-REFIT") | {"phi_hat": f["phi_hat"], "edge": f["edge"], "fit": f["fit"], "segment": _slim_seg(sg) if sg else None}
        if seg == "clean_holdout":
            m["arms"] = f.get("arms")
        p = sg["part"] if sg else {}
        d = sg["day"] if sg else {}
        note = (f"FUNDDECAY OSA-FPHI-REFIT {seg}: {f['segment_verdicts'][seg]} (overall {f['verdict']}); pooled phi refit {f['phi_hat']} per 8 h "
                f"(median calibration on IS D(phi)); median ln(realised 24 h / refit cost) {d.get('median')} (90 % day {d.get('ci90')}), "
                f"under 0.85 {d.get('median_085')}; calibration gain {d.get('gain')}; decisive p {p.get('decisive_p')} (analytic {p.get('decisive_p_analytic')}); "
                f"{sg['rows'] if sg else 0} rows")
        C.record("OSA-FPHI-REFIT", seg, f["segment_verdicts"][seg], m, note=note, data="data/research/funddecay/res_refit.json", registry=reg)
    r = C.load("res_dbt.json")
    for seg, lab in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        t, p = r["tests"][lab], r["parts"][lab]
        m = base("REP-DECAY-DBT") | {"part": p, "test": {k: t.get(k) for k in ("n", "clusters", "median", "ratio_median", "ci90", "p_reg", "p_opp", "share_below_thr",
                                                                                "share_se", "z_companion", "p_companion", "share_nonpositive_real",
                                                                                "expected_nonpositive_dropped")}}
        if seg == "clean_holdout":
            m["arms"] = r["arms"] | {"counts": r["counts"]}
        C.record("REP-DECAY-DBT", seg, r["segment_verdicts"][seg], m,
                 note=(f"FUNDDECAY REP-DECAY-DBT {seg}: {r['segment_verdicts'][seg]} (overall {r['verdict']}); median ln(realised 24 h / decay cost 0.85) "
                       f"{t.get('median')} (ratio {t.get('ratio_median')}), 90 % {t.get('ci90')}, week-bootstrap p_reg {t.get('p_reg')}, companion "
                       f"{t.get('p_companion')}, n {t.get('n')}"),
                 data="data/research/funddecay/res_dbt.json", registry=reg)
    parts = {q: C.load(f"premise_{q}.json") for q in ("repro", "qa", "synth", "pilot", "pins")}
    C.record("D-FUNDDECAY-0", "pooled", "inconclusive",
             common | {"family": "data_quality", "descriptive": True, "all_pass": pr["all_pass"], "checks": pr["checks"],
                       "reproductions": {k: parts["repro"][k] for k in ("R1", "R2", "R3", "R4", "R5", "R6")},
                       "counts": parts["qa"]["counts"], "deribit": parts["qa"]["deribit"], "lake": parts["qa"]["lake"],
                       "power": {k: parts["pilot"][k] for k in ("osa_power", "osa_l_power", "dbt_power")}, "manifest": pr["manifest"]},
             note="FUNDDECAY premise outputs: RB-1 reproductions (decay identity, READAUD 7D_DECAY / 24H_LAST, H-AUD-DECAY rows and rebuild, D-FPHI-QA counts, DBTFUND F8, REP-FREAD-DBT 24H_LAST), restated counts, synthetic checks, pilot power (descriptive placeholder verdict)",
             data="data/research/funddecay/premise.json", registry=reg)


def main(argv: list[str]) -> None:
    if argv[0] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1))
    elif argv[0] == "record":
        record(argv[1], argv[2])


if __name__ == "__main__":
    main(sys.argv[1:])
