"""V1CCOST verdicts, multiple testing, harsh readings and result rows (block rule as registered in b7542ac).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.v1ccost.record verdicts|record <registration commit> <premise commit>

AUD-ER-FUND is the primary (raw; one llm_in_sample and one clean_holdout row, each carrying its registered segment verdict,
the overall verdict in metrics). TRT-TRENDFUND is the only secondary: Holm over the secondaries is its raw decisive p; it
supports only if it passes its own rule and that p < 0.05; it contradicts if its fail condition holds. Holm over both ids
and Sidak at ledger n_trials (family and PROGRAM, from origin's ledger files copied to a temporary root) are reported.
D-V1CCOST-0 writes one pooled descriptive row. record() patches the registry in memory to origin's.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

from ai_trader.research.v1ccost import common as C

LEDGER_FILES = ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml", "research/ledger/forward_reads.yaml",
                "research/ledger/loops.yaml")


def origin_ledger_root() -> Path:
    """A temporary root holding origin/main's registry, results and ledger files (the working tree may lag or carry CRLF)."""
    d = Path(tempfile.mkdtemp(prefix="v1ccost_ledger_"))
    for rel in LEDGER_FILES:
        b = subprocess.run(["git", "show", f"origin/main:{rel}"], cwd=C.ROOT, capture_output=True, check=True).stdout
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b)
    return d


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials

    er, tf = C.load("res_er.json"), C.load("res_tf.json")
    root = origin_ledger_root()
    fam = {C.PRIMARY: family_of(C.FAMILY_ER, root=root), C.SECONDARY: family_of(C.FAMILY_TF, root=root)}
    nt = {"PROGRAM": n_trials("PROGRAM", root=root)} | {f: n_trials(f, root=root) for f in set(fam.values())}
    holm_sec = C.holm({C.SECONDARY: tf["decisive_p"]})
    holm_sec_a = C.holm({C.SECONDARY: tf["decisive_p_analytic"]})
    holm_both = C.holm({C.PRIMARY: er["decisive_p"], C.SECONDARY: tf["decisive_p"]})
    holm_both_a = C.holm({C.PRIMARY: er["decisive_p_analytic"], C.SECONDARY: tf["decisive_p_analytic"]})
    ok = holm_sec[C.SECONDARY] is not None and holm_sec[C.SECONDARY] < 0.05
    out = {C.PRIMARY: {"verdict": er["verdict"], "segments": er["segment_verdicts"], "pass": er["pass"], "contra": er["contra"]},
           C.SECONDARY: {"verdict": "supports" if (tf["pass"] and ok) else "contradicts" if tf["contra"] else "inconclusive",
                         "segments": tf["segment_verdicts"], "pass": tf["pass"], "contra": tf["contra"], "block_holm": holm_sec[C.SECONDARY],
                         "block_holm_analytic": holm_sec_a[C.SECONDARY]}}
    for h, r in ((C.PRIMARY, er), (C.SECONDARY, tf)):
        o = out[h]
        o["decisive_p"], o["decisive_p_analytic"] = r["decisive_p"], r["decisive_p_analytic"]
        o["holm_both"], o["holm_both_analytic"] = holm_both[h], holm_both_a[h]
        o["ledger_family"] = fam[h]
        o["sidak"] = {"family": C.sidak(r["decisive_p"], nt[fam[h]]), "program": C.sidak(r["decisive_p"], nt["PROGRAM"]),
                      "family_analytic": C.sidak(r["decisive_p_analytic"], nt[fam[h]]), "program_analytic": C.sidak(r["decisive_p_analytic"], nt["PROGRAM"])}
    return {"ids": out, "n_trials": nt, "ledger_root": "origin/main ledger files (temporary copy)"}


def _slim_er_seg(s: dict) -> dict:
    keep = ("n", "weeks_calendar", "weeks_with_trades", "G", "mean", "se_cr1", "boot_sd", "lb95", "ub95", "p_gt0", "p_lt_mat", "p_gt0_analytic", "p_lt_mat_analytic",
            "mean_F_bp", "median_F_R", "trimmed_mean_1pct", "entry_price_arm", "by_spec", "by_side", "by_tier", "by_year", "by_exit", "sign_change_share",
            "mean_R_ex_funding", "mean_R_with_funding", "share_F_R_gt_0.05", "max_abs_F_R", "segment_verdict")
    return {k: s.get(k) for k in keep}


def record(reg_commit: str, premise_commit: str) -> None:
    V = verdicts()
    C.save("verdicts.json", V)
    reg = C.origin_registry()
    common = {"registered": reg_commit, "premise_commit": premise_commit, "n_trials": V["n_trials"], "run": True}
    er = C.load("res_er.json")
    o = V["ids"][C.PRIMARY]
    m = common | {"family": C.FAMILY_ER, "ledger_family": o["ledger_family"],
                  "verdict_rule": {"pass": o["pass"], "contra": o["contra"], "segments": o["segments"], "overall": o["verdict"]},
                  "decisive_p": o["decisive_p"], "decisive_p_analytic": o["decisive_p_analytic"], "holm_both": o["holm_both"],
                  "holm_both_analytic": o["holm_both_analytic"], "sidak": o["sidak"], "material_R": er["material"],
                  "prior_net_r_after_funding": er["prior_net_r_after_funding"], "prior_net_r_after_funding_pooled_A": er["prior_net_r_after_funding_pooled_A"],
                  "forward_spec_A_since_FORWARD_START": er["forward_spec_A_since_FORWARD_START"]}
    for seg, name in (("IS", "llm_in_sample"), ("HO", "clean_holdout")):
        s = er["segments"][seg]
        C.record(C.PRIMARY, name, o["segments"][seg], m | {"segment": _slim_er_seg(s)},
                 note=(f"V1CCOST AUD-ER-FUND {seg}: {o['segments'][seg]} (overall {o['verdict']}); mean funding paid {s['mean']:.4f} R "
                       f"[{s['lb95']:.4f}, {s['ub95']:.4f}], p(>0) {s['p_gt0']:.4g}, n {s['n']}"),
                 data="data/research/v1ccost/res_er.json", registry=reg)
    tf = C.load("res_tf.json")
    o = V["ids"][C.SECONDARY]
    m = common | {"family": C.FAMILY_TF, "ledger_family": o["ledger_family"],
                  "verdict_rule": {"pass": o["pass"], "contra": o["contra"], "segments": o["segments"], "overall": o["verdict"]},
                  "decisive_p": o["decisive_p"], "decisive_p_analytic": o["decisive_p_analytic"], "block_holm": o["block_holm"],
                  "block_holm_analytic": o["block_holm_analytic"], "holm_both": o["holm_both"], "holm_both_analytic": o["holm_both_analytic"],
                  "sidak": o["sidak"], "rho_min": tf["rho_min"]}
    for seg, name in (("IS", "llm_in_sample"), ("HO", "clean_holdout")):
        s = tf["segments"][seg]
        C.record(C.SECONDARY, name, o["segments"][seg], m | {"segment": s},
                 note=(f"V1CCOST TRT-TRENDFUND {seg}: {o['segments'][seg]} (overall {o['verdict']}); partial Spearman {s['rho']:.3f} "
                       f"(90 % {s['fisher_lo95']:.3f} .. {s['fisher_hi95']:.3f}), p_perm {s['p_perm']:.3g}, n {s['n']} coins"),
                 data="data/research/v1ccost/res_tf.json", registry=reg)
    pr = C.load("premise.json")
    fs = pr["b_fundsign"]
    C.record("D-V1CCOST-0", "pooled", "inconclusive",
             common | {"family": C.FAMILY_ER, "descriptive": True, "all_pass": pr["all_pass"], "gates": pr["gates"], "counts": pr["counts"],
                       "fundsign": {"pooled_spearman": fs["premium"]["pooled_spearman"], "pooled_n": fs["premium"]["pooled_n"],
                                    "symbols_positive": fs["premium"]["n_symbols_positive"], "n_symbols": fs["premium"]["n_symbols"],
                                    "agree_big": fs["premium"]["pooled_agree_big"], "convention": "positive rate = longs pay"},
                       "ws10_rebuild": {k: fs["ws10_rebuild"][k] for k in ("n", "reprice_json", "rebuilt", "abs_diff", "v1c_conventions_mean",
                                                                            "window_rule_only_mean", "settlement_price_only_mean")},
                       "rewalk": {s: v["walked"] for s, v in pr["a_rewalk"]["symbols"].items()},
                       "code": pr["a_comparators"]["code"]},
             note="V1CCOST premise outputs (D-ER-FUNDSIGN folded in): reproductions, sign convention, mechanics counts, metric sanity (descriptive placeholder verdict)",
             data="data/research/v1ccost/premise.json", registry=reg)


def main(argv: list[str]) -> None:
    if argv[0] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1))
    elif argv[0] == "record":
        record(argv[1], argv[2])


if __name__ == "__main__":
    main(sys.argv[1:])
