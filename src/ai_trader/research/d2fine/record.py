"""D2FINE result rows (block rules as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.d2fine.record premise <registration commit> <premise commit>
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.d2fine.record results <registration commit> <premise commit>

premise: descriptive row D-D2FINE-P (verdict inconclusive as a placeholder).
results: MEC-D2FOMC-5M (llm_in_sample and clean_holdout) with Sidak at ledger n_trials of FORECAST and PROGRAM as harsh
readings. The later read MEC-D2FOMC-5M-L writes nothing today (d2fine.later.read after 2028-01-10).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from . import common as C

LEDGER_FILES = ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/forward_reads.yaml", "research/ledger/trials.yaml",
                "scripts/ops/desk_start.sh")
SCRATCH = Path(os.environ.get("D2FINE_SCRATCH", tempfile.gettempdir())) / "d2fine_ledger_root"   # origin copies for ledger reads


def origin_ledger_root(root: Path = SCRATCH) -> Path:
    for rel in LEDGER_FILES:
        r = subprocess.run(["git", "show", f"origin/main:{rel}"], cwd=C.ROOT, capture_output=True)
        if r.returncode != 0:
            continue
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(r.stdout)
    return root


def _ledger() -> tuple[str, dict]:
    from ai_trader.research.ledger import family_of, n_trials

    root = origin_ledger_root()
    fam = family_of(C.FAMILY, root=root)
    return fam, {"PROGRAM": n_trials("PROGRAM", root=root), fam: n_trials(fam, root=root)}


def premise(reg_commit: str, premise_commit: str) -> None:
    reg = C.origin_registry()
    P = {k: C.load(f"premise_{k}.json") for k in "abce"}
    pr = C.load("premise.json")
    a, b, c = P["a"], P["b"], P["c"]
    C.record("D-D2FINE-P", "pooled", "inconclusive",
             {"registered": reg_commit, "premise_commit": premise_commit, "descriptive": True, "family": C.FAMILY, "all_pass": pr["all_pass"],
              "checks": pr["checks"], "coverage": {k: v for k, v in a.items() if k not in ("checks", "coverage_per_meeting")},
              "rb1": {k: v for k, v in b.items() if k != "checks"}, "null_power": {k: v for k, v in c.items() if k != "checks"},
              "n_pins": P["e"]["n_pins"]},
             note=(f"D2FINE premise outputs: Bybit BTCUSDT 5m 2020-04-01 .. 2026-09-27 ({a['bars_5m']:,} bars); FOMC days with every 5m bar "
                   f"+60 .. +120 per year {a['fomc_full_60_120_per_year']}; IS meetings with a pair {a['IS_with_pair_AB']}, HO 2; RB-1 D2SCOPE "
                   f"REP-D2FOMC-BN1H rebuilt to 1e-9 from frozen code, BTC 15:00 ET bar bn1h {b['btc_bn1h_rr']['IS']:.3f} vs Bybit 5m aggregated "
                   f"{b['btc_bybit5m_rr']['IS']:.3f}, 5m -> 1h aggregation exact on {b['agg_exact_share']:.4f} of hours; PS-1(d) power "
                   f"{c['power']['IS_pass_at_2/1']:.2f} at (2, 1), HO {c['power']['HO_pass_at_2/1']:.2f} (descriptive placeholder verdict)"),
             data="data/research/d2fine/premise.json", registry=reg)


def results(reg_commit: str, premise_commit: str) -> None:
    reg = C.origin_registry()
    fam, nt = _ledger()
    common = {"registered": reg_commit, "premise_commit": premise_commit, "ledger_family": fam, "n_trials": nt, "family": C.FAMILY}
    R = C.load("res.json")
    pw = C.load("premise_c.json")["power"]
    li = R["llm_in_sample"]
    d = li["decision"]
    sid = {"family": C.sidak(li["decisive_p"], nt[fam]), "program": C.sidak(li["decisive_p"], nt["PROGRAM"])}
    arms = {k: ({kk: vv for kk, vv in v.items() if kk != "per_meeting"} if isinstance(v, dict) else v) for k, v in R["arms"].items() if k != "per_meeting_AB"}
    C.record("MEC-D2FOMC-5M", "llm_in_sample", li["verdict"],
             common | {"rr_a": li["rr_a"], "rr_b": li["rr_b"], "decision": d, "bootstrap": li["bootstrap"], "qmle_a_vs_1.2": li["qmle_a_vs_1.2"],
                       "qmle_b_vs_1.5": li["qmle_b_vs_1.5"], "eras": li["eras"], "meetings": li["meetings"], "decisive_p": li["decisive_p"],
                       "sidak": sid, "programme_holm": li["decisive_p"], "arms": arms, "overall": R["overall"],
                       "power_premise": {k: v for k, v in pw.items() if k.startswith("IS")}, "prior": C.PRIOR["MEC-D2FOMC-5M"]},
             note=(f"D2FINE MEC-D2FOMC-5M llm_in_sample: {li['verdict']}; BTCUSDT 5m RV vs 8 matched days, {li['meetings']} FOMC meetings 2020-06 .. 2026-06: "
                   f"RR_A (+60 .. +90) {li['rr_a']:.3f} (p at 1.2 {d['p_a_at_1.2']:.4f}), RR_B (+90 .. +120) {li['rr_b']:.3f} (low-side p at 1.5 "
                   f"{d['q_b_low_at_1.5']:.4f}, high-side {d['p_b_high_at_1.5']:.4f}); bootstrap 90 % A {li['bootstrap']['lb90_a']:.2f}-{li['bootstrap']['ub90_a']:.2f}, "
                   f"B {li['bootstrap']['lb90_b']:.2f}-{li['bootstrap']['ub90_b']:.2f}; eras B "
                   + " / ".join(f"{li['eras'][e]['rr_b']:.2f}" for e in C.IS_ERAS)),
             data="data/research/d2fine/res.json", registry=reg)
    ho = R["clean_holdout"]
    dh = ho["decision"]
    C.record("MEC-D2FOMC-5M", "clean_holdout", ho["verdict"],
             common | {"rr_a": ho["rr_a"], "rr_b": ho["rr_b"], "decision": dh, "bootstrap": ho["bootstrap"], "meetings": ho["meetings"],
                       "overall": R["overall"], "power_premise": {k: v for k, v in pw.items() if k.startswith("HO")}, "prior": C.PRIOR["MEC-D2FOMC-5M"]},
             note=(f"D2FINE MEC-D2FOMC-5M clean_holdout: {ho['verdict']}; {len(ho['meetings'])} meetings (the 5m file ends 2026-09-27), RR_A "
                   f"{ho['rr_a']:.3f}, RR_B {ho['rr_b']:.3f}; premise power {pw['HO_pass_at_2/1']:.2f} at (2, 1) (IP-1: MEC-D2FOMC-5M-L reads 2027)"),
             data="data/research/d2fine/res.json", registry=reg)


if __name__ == "__main__":
    a = sys.argv[1:]
    {"premise": premise, "results": results}[a[0]](a[1], a[2])
