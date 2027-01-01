"""ALTD2 result rows (block rules as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.altd2.record premise <registration commit> <premise commit>
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.altd2.record results <registration commit> <premise commit>

premise: descriptive row D-ALTD2-P (verdict inconclusive as a placeholder, metrics.descriptive true).
results: MEC-D2FOMC-ALT1M (llm_in_sample and clean_holdout) with Sidak at ledger n_trials of the ledger family and PROGRAM as
harsh readings. The later read MEC-D2FOMC-ALT1M-L writes nothing today (altd2.later.read on or after 2028-01-10).
"""

from __future__ import annotations

import subprocess
import sys

from . import common as C

LEDGER_FILES = ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/forward_reads.yaml", "research/ledger/trials.yaml",
                "scripts/ops/desk_start.sh")
SCRATCH = C.CACHE / "ledger_root"      # origin copies for ledger reads (outside the repository)


def origin_ledger_root(root=SCRATCH):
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
    C.record("D-ALTD2-P", "pooled", "inconclusive",
             {"registered": reg_commit, "premise_commit": premise_commit, "descriptive": True, "family": C.FAMILY, "all_pass": pr["all_pass"],
              "checks": pr["checks"], "coverage": {k: v for k, v in a.items() if k not in ("checks", "basket_symbols_75") and not k.startswith("seg_")},
              "segments": {k: {kk: vv for kk, vv in v.items() if kk != "per_meeting"} for k, v in a.items() if k.startswith("seg_")},
              "rb1": {k: v for k, v in b.items() if k != "checks"}, "null_power": {k: v for k, v in c.items() if k != "checks"}, "n_pins": P["e"]["n_pins"]},
             note=(f"ALTD2 premise outputs: Binance USDT-M 1m klines ({a['symbols']} symbols, {a['files']} symbol-year files, manifest "
                   f"{a['manifest_sha16']}); pilot counts (raw rows) all-meeting {a['pilot_raw_all']}, >= 75 % {a['pilot_raw_75']}; registered basket "
                   f"(kept rows) {a['basket_members_75']}; IS meetings with a B pair {a['IS_with_pair_B']}, HO {a['seg_HO']['with_pair_B']}; RB-1 D2FINE "
                   f"RR_A {b['d2fine_rebuilt']['rr_a']:.3f} / RR_B {b['d2fine_rebuilt']['rr_b']:.3f} rebuilt from frozen code; PS-1(d) power "
                   f"{c['power']['IS_pass_at_2.0']:.2f} at c 2, HO {c['power']['HO_pass_at_2.0']:.2f} (descriptive placeholder verdict)"),
             data="data/research/altd2/premise.json", registry=reg)


def results(reg_commit: str, premise_commit: str) -> None:
    reg = C.origin_registry()
    fam, nt = _ledger()
    common = {"registered": reg_commit, "premise_commit": premise_commit, "ledger_family": fam, "n_trials": nt, "family": C.FAMILY}
    R = C.load("res.json")
    pw = C.load("premise_c.json")["power"]
    li = R["llm_in_sample"]
    d = li["decision"]
    dp = li["decisive_p"] if li["verdict"] != "contradicts" else d["q_low_at_1.2"]
    sid = {"family": C.sidak(dp, nt[fam]), "program": C.sidak(dp, nt["PROGRAM"])}
    arms = {k: ({kk: vv for kk, vv in v.items() if kk != "per_meeting"} if isinstance(v, dict) else v) for k, v in R["arms"].items() if k != "per_meeting_B"}
    C.record("MEC-D2FOMC-ALT1M", "llm_in_sample", li["verdict"],
             common | {"rr_b": li["rr_b"], "decision": d, "eras": li["eras"], "companions": li["companions"], "meetings": li["meetings"],
                       "decisive_p": dp, "sidak": sid, "programme_holm": dp, "arms": arms, "overall": R["overall"], "members": R["members"],
                       "power_premise": {k: v for k, v in pw.items() if k.startswith("IS")}, "prior": C.PRIOR["MEC-D2FOMC-ALT1M"]},
             note=(f"ALTD2 MEC-D2FOMC-ALT1M llm_in_sample: {li['verdict']}; equal-weight alt basket (Binance 1m -> 5m RV), {li['meetings']} FOMC meetings "
                   f"2021-03 .. 2026-06: RR_B (+90 .. +120) {li['rr_b']:.3f} (p at 1.2 {d['p_high_at_1.2']:.4f}, low-side {d['q_low_at_1.2']:.4f}); eras "
                   + " / ".join(f"{li['eras'][e]['rr_b']:.2f}" for e in C.IS_ERAS)
                   + f"; A arm {R['arms']['A_60_90']['pooled_IS']:.2f}; ETH B {R['arms']['B_ETH_alone']['pooled_IS']:.2f}"),
             data="data/research/altd2/res.json", registry=reg)
    ho = R["clean_holdout"]
    dh = ho["decision"]
    C.record("MEC-D2FOMC-ALT1M", "clean_holdout", ho["verdict"],
             common | {"rr_b": ho["rr_b"], "decision": dh, "bootstrap": ho["bootstrap"], "meetings": ho["meetings"], "overall": R["overall"],
                       "power_premise": {k: v for k, v in pw.items() if k.startswith("HO")}, "prior": C.PRIOR["MEC-D2FOMC-ALT1M"],
                       "bybit_ix_arm": R["arms"]["B_bybit_ix_HO"]},
             note=(f"ALTD2 MEC-D2FOMC-ALT1M clean_holdout: {ho['verdict']}; {len(ho['meetings'])} meetings, RR_B "
                   f"{ho['rr_b'] if ho['rr_b'] is None else round(ho['rr_b'], 3)}; premise power {pw['HO_pass_at_2.0']:.2f} at c 2 "
                   f"(IP-1: MEC-D2FOMC-ALT1M-L reads 2027)"),
             data="data/research/altd2/res.json", registry=reg)


if __name__ == "__main__":
    a = sys.argv[1:]
    {"premise": premise, "results": results}[a[0]](a[1], a[2])
