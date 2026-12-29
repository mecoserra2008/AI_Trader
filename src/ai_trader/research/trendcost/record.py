"""TRENDCOST verdicts, multiple testing, harsh readings and result rows (block rule as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.trendcost.record verdicts|record <registration commit> <premise commit>

AUD-LATCOST is the primary (raw; one llm_in_sample and one clean_holdout row, each carrying its registered segment verdict,
the overall verdict in metrics). OSA-ERFUND-FC is the only secondary: Holm over the secondaries is its raw decisive p; it
supports only if it passes its own rule and that p < 0.05; it contradicts if its fail condition holds. Holm over both ids
and Sidak at ledger n_trials (family and PROGRAM, from origin's ledger files copied to a temporary root) are reported, on
the decisive and the analytic p. D-TRENDCOST-0 writes one pooled descriptive row. record() patches the registry in memory to
origin's.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

from ai_trader.research.trendcost import common as C

LEDGER_FILES = ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml", "research/ledger/forward_reads.yaml",
                "research/ledger/loops.yaml")
SEC = C.SECONDARIES[0]


def origin_ledger_root() -> Path:
    d = Path(tempfile.mkdtemp(prefix="trendcost_ledger_"))
    for rel in LEDGER_FILES:
        b = subprocess.run(["git", "show", f"origin/main:{rel}"], cwd=C.ROOT, capture_output=True, check=True).stdout
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b)
    return d


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials

    lat, fc = C.load("res_lat.json"), C.load("res_erfc.json")
    root = origin_ledger_root()
    fam = {C.PRIMARY: family_of(C.FAMILY[C.PRIMARY], root=root), SEC: family_of(C.FAMILY[SEC], root=root)}
    nt = {"PROGRAM": n_trials("PROGRAM", root=root)} | {f: n_trials(f, root=root) for f in set(fam.values())}
    hs, hsa = C.holm({SEC: fc["decisive_p"]}), C.holm({SEC: fc["decisive_p_analytic"]})
    hb = C.holm({C.PRIMARY: lat["decisive_p"], SEC: fc["decisive_p"]})
    hba = C.holm({C.PRIMARY: lat["decisive_p_analytic"], SEC: fc["decisive_p_analytic"]})
    ok = hs[SEC] is not None and hs[SEC] < 0.05
    out = {C.PRIMARY: {"verdict": lat["verdict"], "segments": lat["segment_verdicts"], "pass": lat["pass"], "contra": lat["contra"]},
           SEC: {"verdict": "supports" if (fc["pass"] and ok) else "contradicts" if fc["contra"] else "inconclusive",
                 "segments": fc["segment_verdicts"], "pass": fc["pass"], "contra": fc["contra"], "block_holm": hs[SEC], "block_holm_analytic": hsa[SEC]}}
    for h, r in ((C.PRIMARY, lat), (SEC, fc)):
        o = out[h]
        o["decisive_p"], o["decisive_p_analytic"] = r["decisive_p"], r["decisive_p_analytic"]
        o["holm_both"], o["holm_both_analytic"] = hb[h], hba[h]
        o["ledger_family"] = fam[h]
        o["sidak"] = {"family": C.sidak(r["decisive_p"], nt[fam[h]]), "program": C.sidak(r["decisive_p"], nt["PROGRAM"]),
                      "family_analytic": C.sidak(r["decisive_p_analytic"], nt[fam[h]]), "program_analytic": C.sidak(r["decisive_p_analytic"], nt["PROGRAM"])}
    return {"ids": out, "n_trials": nt, "ledger_root": "origin/main ledger files (temporary copy)"}


def _slim(s: dict, drop=("arms",)) -> dict:
    return {k: v for k, v in s.items() if k not in drop}


def _slim_arms(a: dict) -> dict:
    keep = ("n", "G", "mean", "se_cr1", "lo90", "hi90", "p_tost", "p_tost_analytic", "p_contra", "pass", "contra", "mean_bp_signed", "post_lag_min_median",
            "mae_flat", "mae_fc", "ratio", "ratio_lo95", "ratio_hi95", "p_gt0", "p_lt_mat", "p_gt0_analytic", "p_lt_mat_analytic", "bound")
    return {k: ({kk: vv for kk, vv in v.items() if kk in keep} if isinstance(v, dict) and "n" in v else v) for k, v in a.items()}


def record(reg_commit: str, premise_commit: str) -> None:
    V = verdicts()
    C.save("verdicts.json", V)
    reg = C.origin_registry()
    common = {"registered": reg_commit, "premise_commit": premise_commit, "n_trials": V["n_trials"], "run": True}
    names = (("IS", "llm_in_sample"), ("HO", "clean_holdout"))
    lat = C.load("res_lat.json")
    o = V["ids"][C.PRIMARY]
    m = common | {"family": C.FAMILY[C.PRIMARY], "ledger_family": o["ledger_family"],
                  "verdict_rule": {"pass": o["pass"], "contra": o["contra"], "segments": o["segments"], "overall": o["verdict"]},
                  "decisive_p": o["decisive_p"], "decisive_p_analytic": o["decisive_p_analytic"], "holm_both": o["holm_both"],
                  "holm_both_analytic": o["holm_both_analytic"], "sidak": o["sidak"], "bound_R": lat["bound_R"], "bound_sigma_arm": lat["bound_sigma_arm"], "lag_primary_min": lat["lag_primary_min"]}
    for seg, name in names:
        s = lat["segments"][seg]
        C.record(C.PRIMARY, name, o["segments"][seg], m | {"segment": _slim(s), "arms": _slim_arms(s["arms"])},
                 note=(f"TRENDCOST AUD-LATCOST {seg}: {o['segments'][seg]} (overall {o['verdict']}); mean 13-min lag cost {s['mean']:+.5f} R "
                       f"[90 % {s['lo90']:+.4f}, {s['hi90']:+.4f}], TOST p {s['p_tost']:.4g} (analytic {s['p_tost_analytic']:.3g}), n {s['n']}, {s['G']} days"),
                 data="data/research/trendcost/res_lat.json", registry=reg)
    fc = C.load("res_erfc.json")
    o = V["ids"][SEC]
    m = common | {"family": C.FAMILY[SEC], "ledger_family": o["ledger_family"],
                  "verdict_rule": {"pass": o["pass"], "contra": o["contra"], "segments": o["segments"], "overall": o["verdict"]},
                  "decisive_p": o["decisive_p"], "decisive_p_analytic": o["decisive_p_analytic"], "block_holm": o["block_holm"],
                  "block_holm_analytic": o["block_holm_analytic"], "holm_both": o["holm_both"], "holm_both_analytic": o["holm_both_analytic"],
                  "sidak": o["sidak"], "mat_ratio": fc["mat_ratio"]}
    for seg, name in names:
        s = fc["segments"][seg]
        C.record(SEC, name, o["segments"][seg], m | {"segment": _slim(s), "arms": _slim_arms(s["arms"])},
                 note=(f"TRENDCOST OSA-ERFUND-FC {seg}: {o['segments'][seg]} (overall {o['verdict']}); MAE flat {s['mae_flat']:.4f} vs forecast "
                       f"{s['mae_fc']:.4f} R, improvement {s['ratio']:+.3f} [90 % {s['ratio_lo95']:+.3f}, {s['ratio_hi95']:+.3f}], p(d > 0) {s['p_gt0']:.4g}, n {s['n']}"),
                 data="data/research/trendcost/res_erfc.json", registry=reg)
    pr = C.load("premise.json")
    C.record("D-TRENDCOST-0", "pooled", "inconclusive",
             common | {"family": "OTHER", "descriptive": True, "all_pass": pr["all_pass"], "gates": pr["gates"], "counts": pr["d_counts"],
                       "proxy": {k: pr["e_proxy"][k] for k in ("IS", "HO", "flow13")}, "sanity": pr["f_sanity"], "pilot_lat": pr["h_pilot_lat"],
                       "pilot_erfc": pr["h_pilot_erfc"], "erfc_counts": pr["g_erfc"]["counts"], "d_kill_1": pr["a_sample"]["d_kill_1"],
                       "posting": pr["c_mechanics"]["costsess_posting"], "binance": {k: pr["d_binance"][k] for k in ("missing", "common_end")}},
             note="TRENDCOST premise outputs D-TRENDCOST-P: reproductions (trade sample, D-KILL-1, V1CCOST F_R, D-FUND-BASE), lag mechanics, counts, proxy checks, pilots (descriptive placeholder verdict)",
             data="data/research/trendcost/premise.json", registry=reg)


def main(argv: list[str]) -> None:
    if argv[0] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1))
    elif argv[0] == "record":
        record(argv[1], argv[2])


if __name__ == "__main__":
    main(sys.argv[1:])
