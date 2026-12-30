"""DESKNUM part 2 result rows (block DESKNUM2 as registered; bookkeeping only).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.desknum.srzhold_record results <registration commit> <premise commit>

D-SRZHOLD-P: one pooled descriptive row (verdict inconclusive as a placeholder). AUD-SRZ-HOLD-BN: llm_in_sample (E1 2021-22 and
E2 2023-24H1, both eras must pass) and clean_holdout (HO 2026-07-01 .. 12-17 origins, the same rule on one era), with the
TOST p (max of the two one-sided normal p, CR1 coin-day SE; worse IS era) and Sidak at ledger.n_trials of FORECAST and PROGRAM.
"""

from __future__ import annotations

import sys

from . import srzhold as S


def _ledger() -> tuple[str, dict]:
    from ai_trader.research.ledger import family_of, n_trials
    from ai_trader.research.v1ccost.record import origin_ledger_root

    root = origin_ledger_root()
    fam = family_of("DESKAUD", root=root)
    return fam, {"PROGRAM": n_trials("PROGRAM", root=root), fam: n_trials(fam, root=root)}


def _slim(r: dict) -> dict:
    return {k: r.get(k) for k in ("n", "clusters", "coins", "mean", "se", "lb90", "ub90", "deff", "p_tost", "hold", "p_mean", "passes", "fails")}


def results(reg_commit: str, premise_commit: str) -> None:
    reg = S.origin_registry()
    fam, nt = _ledger()
    pr = S.load("premise.json")
    P = {k: S.load(f"premise_{k}.json") for k in "abcdef"}
    R = S.load("res.json")
    common = {"registered": reg_commit, "premise_commit": premise_commit, "ledger_family": fam, "n_trials": nt, "family": "DESKAUD"}
    S.record("D-SRZHOLD-P", "pooled", "inconclusive",
             common | {"descriptive": True, "all_pass": pr["all_pass"], "checks": pr["checks"],
                       "identity": {k: P["a"][k] for k in ("fit23_on_binance", "fit23_absent_on_binance", "bn_coins", "out_of_universe", "model_version", "hold_n")},
                       "rb1": {"h3_zone_hold": P["b"]["h3"]["zone_hold"], "h3_n_zone": P["b"]["h3"]["n_zone"], "h3_stat_mean": P["b"]["h3"]["stat"]["mean"],
                               "weekend_coef": P["b"]["hold_fit_weekend"]},
                       "fit_sample_calibration": {k: _slim(v) for k, v in P["b"]["fit_sample_calibration"].items()},
                       "adapter_bybit": {k: P["c"][k] for k in ("sigma_rel_diff", "share_same_near_edge", "rows_both")},
                       "bn1h_vs_1m": P["d"]["ohlc"], "coverage_q": P["d"]["coverage_q"], "counts": P["e"]["groups"], "null": P["f"]["summary"]},
             note=("DESKNUM part 2 premise outputs: 23 fit symbols (20 on Binance), srz-card-v1 hold block (n 972,840), RB-1 H-SRZ-3 "
                   "zone_hold / n_zone / stat mean and the H-SRZ-8 weekend coefficient rebuilt from frozen code, printed-p replicate, "
                   "Bybit adapter check, bn1h vs 1m, counts per era, PS-1(d) null and IP-1 power (descriptive placeholder verdict)"),
             data="data/research/desknum2/premise.json", registry=reg)
    pis, pho = R["decisive_p_is"], R["decisive_p_ho"]
    for seg, verdict, eras, p in (("llm_in_sample", R["verdict_is"], ("E1", "E2"), pis), ("clean_holdout", R["verdict_ho"], ("HO",), pho)):
        prim = {e: _slim(R["primary"][e]) for e in eras}
        arms = {e: {k: (_slim(v) if isinstance(v, dict) and "mean" in v else v) for k, v in R["arms"][e].items()
                    if k not in ("reliability", "reliability_fit")} for e in eras}
        m = common | {"eras": prim, "decisive_p_tost": p, "sidak": {k: S.sidak(p, v) for k, v in nt.items()}, "arms": arms,
                      "fit_minus_out": {e: R["fit_minus_out"][e] for e in eras}, "codes": {e: R["codes"].get(f"out|{e}") for e in eras},
                      "reliability": {e: R["arms"][e]["reliability"] for e in eras}, "prior": S.PRIOR["AUD-SRZ-HOLD-BN"]}
        if seg == "clean_holdout":
            m["read"] = True
        txt = "; ".join(f"{e} {prim[e]['mean']:+.4f} [{prim[e]['lb90']:+.4f}, {prim[e]['ub90']:+.4f}] ({prim[e]['n']:,} events, "
                        f"{prim[e]['clusters']:,} coin-days, {prim[e]['coins']} coins)" for e in eras)
        S.record("AUD-SRZ-HOLD-BN", seg, verdict, m,
                 note=(f"mean(realised hold - printed srz-card-v1 p_hold_if_touched) on Binance coins outside the 23 fit perps, "
                       f"coin-day CR1 90 % interval vs +-0.05: {txt} -> {verdict}; TOST p {p:.3g}"),
                 data="data/research/desknum2/res.json", registry=reg)


if __name__ == "__main__":
    if sys.argv[1] == "results":
        results(sys.argv[2], sys.argv[3])
