"""BOOKXR result rows (block rule as registered in ac0642f; tests run on code frozen at 65747d5).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.bookxr.record <registration commit> <premise commit> <ledger commit>

REP-V1CP-CORR17 (primary) and AUD-V1CP-VOLX (secondary) write one llm_in_sample and one clean_holdout row each; D-BOOKXR-0,
D-DDMETH-LONG, D-FUTCOST-AR and D-V11-PRE05-QA write one pooled descriptive row each (placeholder verdict inconclusive). tier3a
is false for every id (none is a trading rule; tier3a_eligible false). REP-V1CP-CORR17-L is read on or after 2027-07-01.
"""

from __future__ import annotations

import sys

from . import common as C


def origin_ntrials(fams=("TREND", "PROGRAM")) -> dict:
    """ledger.n_trials on origin's ledger files copied to a guarded root (the working tree's results file is older)."""
    import subprocess

    from ai_trader.research import ledger

    root = C.OUT / "ledger_root"
    subprocess.run(["git", "fetch", "-q", "origin"], cwd=C.ROOT, check=True)
    for f in ("research/hypotheses.yaml", "research/ledger/trials.yaml", "research/ledger/forward_reads.yaml", "research/hypotheses_results.jsonl",
              "scripts/ops/desk_start.sh"):
        b = subprocess.run(["git", "show", f"origin/main:{f}"], cwd=C.ROOT, capture_output=True, check=True).stdout
        C.guard(root / f).write_bytes(b)
    return {f: ledger.n_trials(f, root=root) for f in fams}


def _c(x: dict) -> dict:
    keep = ("n", "r", "hac_se", "nw_lag", "ci90_hac", "ci90_boot", "fisher90", "boot_sd", "p_tost_hac", "p_boot", "pass", "contra", "side", "decisive_p",
            "decisive_p_analytic", "first", "last", "weeks", "months", "ratio")
    return {k: x.get(k) for k in keep if k in x}


def record(reg_commit: str, premise_commit: str, ledger_commit: str) -> None:
    V = C.load("verdicts.json")
    nt = origin_ntrials()
    for o in V["ids"].values():
        o["sidak"] = {"family": C.sidak(o["decisive_p"], nt["TREND"]), "family_analytic": C.sidak(o["decisive_p_analytic"], nt["TREND"]),
                      "program": C.sidak(o["decisive_p"], nt["PROGRAM"])}
    V["n_trials"] = nt | {"source": "origin's ledger files at record time"}
    C.save("verdicts_origin.json", V)
    reg = C.origin_registry()
    pr = C.load("premise.json")
    common = {"registered": reg_commit, "premise_commit": premise_commit, "ledger_commit": ledger_commit, "n_trials": V["n_trials"], "run": True}

    def base(h):
        o = V["ids"][h]
        return common | {"family": C.FAMILY[h], "ledger_family": o["ledger_family"], "overall_verdict": o["verdicts"]["overall"],
                         "segment_verdicts": {k: o["verdicts"][k] for k in ("llm_in_sample", "clean_holdout")}, "decisive_p": o["decisive_p"],
                         "decisive_p_analytic": o["decisive_p_analytic"], "holm_all": o["holm_all"], "holm_all_analytic": o["holm_all_analytic"], "sidak": o["sidak"]}

    # REP-V1CP-CORR17
    c = C.load("res_corr17.json")
    o = V["ids"]["REP-V1CP-CORR17"]
    p, h = c["primary_IS"], c["HO"]
    arms = {k: (_c(v) if isinstance(v, dict) else v) for k, v in c["arms"].items()}
    C.record("REP-V1CP-CORR17", "llm_in_sample", o["verdicts"]["llm_in_sample"], base("REP-V1CP-CORR17") | {"cell": _c(p), "arms": arms},
             note=(f"BOOKXR REP-V1CP-CORR17 llm_in_sample (spec A on Binance ETHUSDT spot vs V11, vol-scaled daily, {p['first']} .. {p['last']}, n {p['n']}): "
                   f"{o['verdicts']['llm_in_sample']} (overall {o['verdicts']['overall']}); r {p['r']:+.3f}, HAC 90 % [{p['ci90_hac'][0]:+.3f}, {p['ci90_hac'][1]:+.3f}], "
                   f"bootstrap [{p['ci90_boot'][0]:+.3f}, {p['ci90_boot'][1]:+.3f}] inside (-0.15, 0.15); decisive p {p['decisive_p']:.2g}; arms: weekly sums "
                   f"{c['arms']['weekly_sums']['r']:+.3f}, 2020 {c['arms']['split_2020']['r']:+.3f}, VIX > 30 days {c['arms']['vix_gt_30_days']['r']:+.3f} "
                   f"(n {c['arms']['vix_gt_30_days']['n']}), BTC EWMAC {c['arms']['btc_ewmac']['r']:+.3f}"),
             data="data/research/bookxr/res_corr17.json", registry=reg)
    C.record("REP-V1CP-CORR17", "clean_holdout", o["verdicts"]["clean_holdout"], base("REP-V1CP-CORR17") | {"cell": _c(h)},
             note=(f"BOOKXR REP-V1CP-CORR17 clean_holdout (WS16|spec_a|ETHUSDT Bybit perp vs V11, {h['first']} .. {h['last']}, n {h['n']}): "
                   f"{o['verdicts']['clean_holdout']} (overall {o['verdicts']['overall']}); r {h['r']:+.3f}, HAC 90 % [{h['ci90_hac'][0]:+.3f}, {h['ci90_hac'][1]:+.3f}], "
                   f"bootstrap [{h['ci90_boot'][0]:+.3f}, {h['ci90_boot'][1]:+.3f}]: outside the band on the negative side but not wholly below -0.15 "
                   f"(premise holdout power 0.32; later read REP-V1CP-CORR17-L)"),
             data="data/research/bookxr/res_corr17.json", registry=reg)
    # AUD-V1CP-VOLX
    v = C.load("res_volx.json")
    o = V["ids"]["AUD-V1CP-VOLX"]
    cells = v["cells"]
    fmt = lambda k: f"{k} {cells[k]['ratio']:.3f} [{cells[k]['ci90_boot'][0]:.3f}, {cells[k]['ci90_boot'][1]:.3f}] / HAC [{cells[k]['ci90_hac'][0]:.3f}, {cells[k]['ci90_hac'][1]:.3f}]"  # noqa: E731
    C.record("AUD-V1CP-VOLX", "llm_in_sample", o["verdicts"]["llm_in_sample"],
             base("AUD-V1CP-VOLX") | {"cells": {k: _c(cells[k]) for k in ("v1cP_A", "v1cP_B", "analog_A", "analog_B")},
                                      "arms": {"per_year": v["arms"]["per_year"], "v1c_with_TRB": {k: _c(x) for k, x in v["arms"]["v1c_with_TRB"].items()},
                                               "block10_circular": v["arms"]["block10_circular"]}},
             note=(f"BOOKXR AUD-V1CP-VOLX llm_in_sample (vol ratio sd x sqrt(365) / 10 %, month-block bootstrap and HAC 90 %): {o['verdicts']['llm_in_sample']} "
                   f"(overall {o['verdicts']['overall']}); " + "; ".join(fmt(k) for k in ("v1cP_A", "v1cP_B", "analog_A", "analog_B"))),
             data="data/research/bookxr/res_volx.json", registry=reg)
    C.record("AUD-V1CP-VOLX", "clean_holdout", o["verdicts"]["clean_holdout"], base("AUD-V1CP-VOLX") | {"cells": {k: _c(cells[k]) for k in ("v1cP_HO", "analog_HO")}},
             note=(f"BOOKXR AUD-V1CP-VOLX clean_holdout (2026-07-01 .. 12-22): {o['verdicts']['clean_holdout']} (overall {o['verdicts']['overall']}); "
                   + "; ".join(fmt(k) for k in ("v1cP_HO", "analog_HO")) + " (the analog's bootstrap lower bound falls below 0.8; premise holdout power 0.35; "
                   "AUD-V1CP-VOL-L reads 2027 H1)"),
             data="data/research/bookxr/res_volx.json", registry=reg)
    # descriptive ids
    parts = {q: C.load(f"premise_{q}.json") for q in "abcdef"}
    a = parts["a"]
    C.record("D-BOOKXR-0", "pooled", "inconclusive",
             common | {"family": "data_quality", "descriptive": True, "all_pass": pr["all_pass"], "checks": pr["checks"],
                       "rb1": {k: a[k] for k in ("book_daily_v1cP", "book_daily_v1c", "d_v1cp_stress_is_all", "v11_is_sharpe", "ddmeth")},
                       "spot_proxy": {k: parts["b"][k] for k in ("overlap", "first_form", "arm_full_overlap", "warmup_days")},
                       "counts": {"corr17": parts["d"]["corr17"], "volx": parts["d"]["volx"]["cells"], "ddl_pairs": parts["d"]["ddmeth_long"]["vol"]["pairs"],
                                  "futcost_markets": parts["d"]["futcost"]["n_markets"]},
                       "power": parts["e"]["power"], "ip1": parts["f"]["ip1"]},
             note="BOOKXR premise outputs: RB-1 reproductions (book_daily_v1c, D-V1CP-STRESS, V11 IS Sharpe, BOOKX streams, D-DDMETH thresholds), spot spec A proxy check (first form disclosed), counts, PS-1(d) null simulations, power and the later read's pins (descriptive placeholder verdict; 16 / 16 checks pass)",
             data="data/research/bookxr/premise.json", registry=reg)
    d = C.load("res_ddl.json")
    slim = {u: {m: {lv: {k: x[k] for k in ("nominal", "pooled", "stream_weighted", "stream_weighted_ci95", "by_era", "by_kind")} for lv, x in mo.items() if lv.startswith("p")}
                    | {"calibration_slope": mo["calibration"]["slope"]} for m, mo in d["units"][u]["methods"].items()} for u in ("vol", "raw")}
    A, B = d["units"]["vol"]["methods"]["A"]["p95"], d["units"]["vol"]["methods"]["B"]["p95"]
    C.record("D-DDMETH-LONG", "pooled", "inconclusive", common | {"family": "DESKAUD", "descriptive": True, "result": "descriptive", "pairs": d["units"]["vol"]["pairs"],
                                                                    "units": slim, "bookx_2008_2026_reference": d.get("bookx_2008_2026_reference")},
             note=(f"BOOKXR D-DDMETH-LONG (S&P 500 / NDX / DX closes and their 12-month trend streams, 498 semiannual origins 1935-2007, vol-scaled): p95 exceedance "
                   f"A (rolling, the K2 / FcP method) {A['stream_weighted']:.3f} [{A['stream_weighted_ci95'][0]:.3f}, {A['stream_weighted_ci95'][1]:.3f}], "
                   f"B {B['stream_weighted']:.3f} [{B['stream_weighted_ci95'][0]:.3f}, {B['stream_weighted_ci95'][1]:.3f}] (nominal 0.05; BOOKX 2008-2026: A 0.130, B 0.073) (descriptive)"),
             data="data/research/bookxr/res_ddl.json", registry=reg)
    f = C.load("res_futcost.json")
    C.record("D-FUTCOST-AR", "pooled", "inconclusive", common | {"family": "DESKAUD", "descriptive": True, "result": "descriptive", "proxy": True, "eras": f["eras"],
                                                                   "cost_sensitivity_V0_IS_sharpe": f["cost_sensitivity_V0_IS_sharpe"], "d_fut_roll": f["d_fut_roll"]},
             note=("BOOKXR D-FUTCOST-AR (proxy): Abdi-Ranaldo pooled / Corwin-Schultz monthly half-spreads 4-12 bp per era against V11's modelled 1.0-1.1 bp per side "
                   "(D-FUT-OHLC's kept markets), but a zero-spread GBM null at each market's vol gives 2-5 bp and the clipped forms 12-19 bp: daily high-low "
                   "estimators cannot resolve futures spreads at the 1 bp level (descriptive)"),
             data="data/research/bookxr/res_futcost.json", registry=reg)
    q = parts["c"]
    C.record("D-V11-PRE05-QA", "pooled", "inconclusive", common | {"family": "DESKAUD", "descriptive": True, "result": "descriptive",
                                                                     **{k: q[k] for k in ("instruments_trading_per_year", "v11_first_valid", "v11_first_nonzero", "v11_nonzero_days_before_2005",
                                                                                          "engine_min_sessions", "frames_start", "markets_eligible_before_2005", "selection_windows",
                                                                                          "years_2000_2004_used_by_selection", "v11_return_exists_2000_2004", "rep_v11_pre05")}},
             note=("BOOKXR D-V11-PRE05-QA: no instrument trades in 2000-2004 (frames start 2000-01-01, MIN_SESSIONS 1,280; V11's first return 2005-01-04); "
                   "2000-2004 entered no V11 selection because no V11 return exists there; REP-V11-PRE05 void and not registered (descriptive)"),
             data="data/research/bookxr/premise_c.json", registry=reg)


if __name__ == "__main__":
    record(sys.argv[1], sys.argv[2], sys.argv[3])
