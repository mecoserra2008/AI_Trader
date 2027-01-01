"""HOLMM result rows (block rules as registered).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.holmm.record <registration commit> <premise commit>

D-HOLMM-P: one pooled descriptive row (verdict inconclusive as a placeholder; metrics.descriptive true). MEC-USHOL-VOLU:
llm_in_sample and clean_holdout, Sidak at ledger n_trials(FORECAST) and PROGRAM as harsh readings (the only verdict-bearing
id today, so Holm within HOLMM is the p itself). The later reads write nothing today.
"""

from __future__ import annotations

import sys

from . import common as C


def main(reg: str, prem: str) -> None:
    from ai_trader.research.ledger import family_of, n_trials

    root = C.ledger_root()
    fam = family_of("TRAIT", root=root)
    nt = {fam: n_trials(fam, root=root), "PROGRAM": n_trials("PROGRAM", root=root)}
    registry = C.origin_registry()
    pr = C.load("premise.json")
    P = {k: C.load(f"premise_{k}.json") for k in "abcde"}
    R = C.load("res.json")
    a, b, c, d = P["a"], P["b"], P["c"], P["d"]
    C.record("D-HOLMM-P", "pooled", "inconclusive",
             {"registered": reg, "premise_commit": prem, "descriptive": True, "result": "descriptive", "family": "TRAIT",
              "all_pass": pr["all_pass"], "checks": pr["checks"], "coverage": a["coverage"], "flow": a["flow"], "config": a["config"],
              "mm_replay_census": a["mm_replay_census"], "rb1": {k: v for k, v in b.items() if k != "checks"},
              "ps1d": {p: {k: v for k, v in c[p].items() if k != "placebo_meta"} for p in ("IS", "HO")},
              "tfperp_null_2026": d["null_2026"], "tf_names": d["tf_names"], "pins": P["e"]["pins"]},
             note=("HOLMM premise outputs: 58 NYSE holidays 2021-26 (QQQ gap list = rule-based list; 12-22 excluded), each with 24 valid "
                   "bn1h hours carrying quote volume (1,392 hours); usable v = RV24 / QV24 holidays 17 / 16 / 21 IS, 3 HO; RB-1 USHOL's era "
                   "lr equal (1e-12) and own RV = USHOL's RV24 on 2,186 days (8e-11); the weekday x month design null's pass line alone "
                   "passed 12.6 % of cluster-shift placebo worlds -> registered lines the more conservative of both (pass size 0.050 / "
                   "0.014, contradiction 0.019 / 0.051); power 0.38 / 0.86 / 0.99 at d -0.10 / -0.20 / -0.30; HO power 0.08 / 0.15 / "
                   "0.22; correction after the run: bn1h's n is the count of 1 m sub-bars (60 per hour), not trades, so the coverage row 'qv and n' "
                   "means qv and 60 sub-bars, and the trade-count arm is void; MM replay census (atx mm-replay needs archives; wkmm_replay reads 1 m bars = flow_1m; c3 only for a 3 s arm); "
                   "14 TradFi perps with >= 180 days; 2026 null sd 0.153 for the 9-holiday design (descriptive placeholder verdict)"),
             data="data/research/holmm/premise.json", registry=registry)
    hid = "MEC-USHOL-VOLU"
    r = R[hid]
    V, I, H = r["verdict"], r["IS"], r["HO"]
    p = r["decisive_p_IS"]
    sid = {"family": C.sidak(p, nt[fam]), "program": C.sidak(p, nt["PROGRAM"])}
    common = {"registered": reg, "premise_commit": prem, "ledger_family": fam, "n_trials": nt, "family": "TRAIT", "prior": C.PRIOR[hid],
              "thr_equals_premise": r["thr_equals_premise"]}
    arms = R["arms_slim"]
    A = {k: v["IS"]["mean"] for k, v in arms.items() if "IS" in v}
    seen = " SEEN: the RV half (USHOL lr -0.68) was printed before registration; d < 0 needs only ln QV24 to fall by less than 0.68."
    C.record(hid, "llm_in_sample", V["llm_in_sample"],
             common | {"segment": {k: v for k, v in I.items() if k not in ("per_day", "lines")}, "per_day": I["per_day"], "decisive_p": p,
                       "decisive_p_high": r["decisive_p_high_IS"], "holm_programme": p, "sidak": sid, "arms": arms,
                       "arms_void": {"per_trade_rv_over_n": "bn1h column n = 1 m sub-bars per hour (constant 60), not trades: RV24 / N24 = RV24 / 1440",
                                     "decomp_n_lv": "same (ln N24 constant)"},
                       "power_premise": c["IS"]["power"]},
             note=(f"HOLMM {hid} llm_in_sample: {V['llm_in_sample']}; d = ln(RV24 / QV24)(H) - mean ln(RV24 / QV24)(matched) (BTC bn1h, "
                   f"USHOL's 'frozen' matched rule) on {I['n']} NYSE holidays (2021-22 / 2023-24H1 / 2024H2-26H1): pooled {I['mean']:.3f} (pass "
                   f"line {I['thr']['pass_q05']:.4f}, contradiction {I['thr']['contra_q95']:.4f}); eras "
                   f"{', '.join(f'{k} {v:.3f}' for k, v in I['cell_means'].items())}; p (max of design null / placebo) {p:.4g}; Sidak FORECAST "
                   f"{sid['family']:.3g} / PROGRAM {sid['program']:.3g}; decomposition RV {A.get('decomp_rv_lr', float('nan')):.3f}, QV "
                   f"{A.get('decomp_qv_lv', float('nan')):.3f}; trade-count arm void (bn1h n is the count of 1 m sub-bars, 60 every hour); ETH "
                   f"{A.get('ETH_ratio', float('nan')):.3f}; alt basket {A.get('alt_basket_ratio', float('nan')):.3f}.{seen}"),
             data="data/research/holmm/res.json", registry=registry)
    C.record(hid, "clean_holdout", V["clean_holdout"],
             common | {"segment": {k: v for k, v in H.items() if k not in ("per_day", "lines")}, "per_day": H["per_day"],
                       "power_premise": c["HO"]["power"], "later_read": "none registered for this id (MNT-HOLMM-L carries the holiday MM money read)"},
             note=(f"HOLMM {hid} clean_holdout: {V['clean_holdout']}; 3 holidays 2026-07-03 / 09-07 / 11-26: mean {H['mean']:.3f} (pass line "
                   f"{H['thr']['q05']:.4f}, contradiction {H['thr']['q95']:.4f}); per day {', '.join(f'{dd} {x:.3f}' for dd, _, x, _ in H['per_day'])}; "
                   f"leave-one-out {H['loo_range'][0]:.3f} .. {H['loo_range'][1]:.3f}; premise HO power 0.15 at -0.20.{seen}"),
             data="data/research/holmm/res.json", registry=registry)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
