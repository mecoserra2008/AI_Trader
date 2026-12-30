"""XREGCRY result rows (block rule as registered in bf6bfa2; tests run on code frozen at 0f602b5).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.xregcry.record <registration commit> <premise commit> <ledger commit>

REP-USHRVAR-XR (primary) and OSA-CORR-2160 (the only secondary) write one llm_in_sample and one clean_holdout row each, with the
block verdicts of xregcry.run.verdicts; D-XREGCRY-0 writes one pooled descriptive row. tier3a is false for every id (none is a
trading rule; tier3a_eligible false). Post hoc diagnostics (labelled) are attached to the clean_holdout rows.
"""

from __future__ import annotations

import sys

from ai_trader.research.xregcry import common as C


def _slim_share(t: dict) -> dict:
    keep = ("n", "k", "rho", "raw_rho", "p_perm", "boot", "fisher_lb", "fisher_contra", "fisher_ci90", "pass", "fail", "own_label", "decisive_p",
            "decisive_p_analytic")
    return {k: t.get(k) for k in keep}


def record(reg_commit: str, premise_commit: str, ledger_commit: str) -> None:
    V = C.load("verdicts.json")
    reg = C.origin_registry()
    pr = C.load("premise.json")
    ph = C.load("posthoc.json")
    common = {"registered": reg_commit, "premise_commit": premise_commit, "ledger_commit": ledger_commit, "n_trials": V["n_trials"], "run": True}

    def base(h):
        o = V["ids"][h]
        return common | {"family": C.FAMILY[h], "ledger_family": o["ledger_family"], "overall_verdict": o["verdicts"]["overall"],
                         "segment_verdicts": {k: o["verdicts"][k] for k in ("llm_in_sample", "clean_holdout")}, "own_rule": o["own_rule"],
                         "decisive_p": o["decisive_p"], "decisive_p_analytic": o["decisive_p_analytic"], "block_holm_secondaries": o["block_holm_secondaries"],
                         "holm_all": o["holm_all"], "holm_all_analytic": o["holm_all_analytic"], "sidak": o["sidak"]}

    # REP-USHRVAR-XR
    u = C.load("res_ushrvar.json")
    o = V["ids"]["REP-USHRVAR-XR"]
    for seg, row in (("llm_in_sample", "R1"), ("clean_holdout", "R2")):
        x = u["rows"][row]
        m = base("REP-USHRVAR-XR") | {"row": row, "blocks": x["blocks"], "n_units": x["n_units"], "units": x["units"], "median_days": x["median_days"],
                                      "primary": _slim_share(x["primary"]), "arms": x["arms"], "pooled": x["pooled"], "breakeven": x["breakeven"]}
        if seg == "clean_holdout":
            m["lake_arm"] = {k: {kk: vv for kk, vv in v.items() if kk != "units"} | {"n_units": len(v["units"])} for k, v in u["lake_arm"].items()}
            m["posthoc_labelled"] = {"u_vs_asia_block_share": ph["u_vs_asia_block_share"]}
        p = x["primary"]
        note = (f"XREGCRY REP-USHRVAR-XR {seg} (row {row}, Binance 1h, blocks {x['blocks'][0][0][:7]} .. {x['blocks'][0][1][:7]} -> {x['blocks'][1][0][:7]} .. "
                f"{x['blocks'][1][1][:10]}): {o['verdicts'][seg]} (own rule {'passes' if x['pass'] else ('fails' if x['fail'] else 'neither')}; overall "
                f"{o['verdicts']['overall']}); partial {p['rho']:.3f} (raw {p['raw_rho']:.3f}, n {x['n_units']}); bootstrap p10 {p['boot']['p10']:.3f}, "
                f"p95 {p['boot']['p95']:.3f}, P*(rho <= 0.1) {p['boot']['p_le_bar']:.4f}; Fisher P {p['fisher_lb']['p_le_bar']:.4f}, ub95 "
                f"{p['fisher_contra']['ub95']:.3f}; stop move top / bottom quintile {x['breakeven']['stop_move_top_sigma']:.3f} / "
                f"{x['breakeven']['stop_move_bottom_sigma']:.3f} sigma (bar 0.25)")
        C.record("REP-USHRVAR-XR", seg, o["verdicts"][seg], m, note=note, data="data/research/xregcry/res_ushrvar.json", registry=reg)
    # OSA-CORR-2160
    r = C.load("res_corr2160.json")
    o = V["ids"]["OSA-CORR-2160"]
    for seg, lab in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        x = r["segments"][lab]
        t = x["test"]
        m = base("OSA-CORR-2160") | {"segment_label": lab, "test": t, "origins": x["origins"], "coin_origins": x["coin_origins"], "symbols": x["symbols"],
                                     "mean_spearman_L2160": x["mean_spearman_L2160"], "mean_spearman_L": x["mean_spearman_L"],
                                     "breakeven_switch_share": x["breakeven_switch_share"], "breakeven_matters": x["breakeven_matters"], "arms": x["arms"]}
        if seg == "clean_holdout":
            m["posthoc_labelled"] = {"stresscorr_stored_binance_window_arm": ph["stresscorr_binance_window_arm"]}
        note = (f"XREGCRY OSA-CORR-2160 {seg} (Binance 1h, {x['origins']} Monday origins, {x['coin_origins']} coin-origins): {o['verdicts'][seg]} "
                f"(overall {o['verdicts']['overall']}); mean per-origin Spearman gain of the 2,160 h window over the live 720 h rule {t['mean']:+.4f} "
                f"(90 % block-bootstrap [{t['ci90_block'][0]:+.4f}, {t['ci90_block'][1]:+.4f}]); decisive p {t['decisive_p']:.4f} (HAC {t['p_hac']:.4f}, "
                f"iid week {t['p_week_boot']:.4f}); mean Spearman with the stress outcome {x['mean_spearman_L2160']:.3f} vs {x['mean_spearman_L']:.3f}; "
                f"same-bet status switch at 0.7 {x['breakeven_switch_share']:.3f} (bar 0.10)")
        C.record("OSA-CORR-2160", seg, o["verdicts"][seg], m, note=note, data="data/research/xregcry/res_corr2160.json", registry=reg)
    # D-XREGCRY-0
    parts = {q: C.load(f"premise_{q}.json") for q in "abcdef"}
    C.record("D-XREGCRY-0", "pooled", "inconclusive",
             common | {"family": "data_quality", "descriptive": True, "all_pass": pr["all_pass"], "checks": pr["checks"],
                       "reproductions": {"ushrvar": {s: {k: parts["a"]["ushrvar"][s][k] for k in ("n", "rho", "boot_p_le_bar", "ref_rho")} for s in ("IS", "HO")},
                                         "bybit_window_arm": parts["a"]["bybit_window_arm"], "rep_corrst_bn": parts["b"]["rep"],
                                         "h_aud_corr": {s: parts["b"]["h_aud_corr"][s] for s in ("IS", "HO")},
                                         "live_rule_max_diff": parts["a"]["live_rule"]["max_diff"], "osa_builder": parts["b"]["osa_builder"],
                                         "vs_crysess_tables": {k: v for k, v in parts["c"]["vs_crysess"].items() if k != "only_crysess_dates"}},
                       "calendar": parts["a"]["calendar"]["per_year"], "units": pr["units"], "osa_origins": pr["osa_origins"],
                       "null": {k: parts["e"][k] for k in ("share_null", "share_planted", "osa_null_homog", "osa_const_beta", "osa_drift_beta")},
                       "power": {k: parts["f"][k] for k in ("REP-USHRVAR-XR", "OSA-CORR-2160", "ip1")},
                       "later": {k: v for k, v in parts["f"]["OSA-CORR-2160-L"].items() if k != "info"}},
             note="XREGCRY premise outputs: RB-1 reproductions (TRT-USHRVAR-CRY, STRESSCORR's Bybit window arm, REP-CORRST-BN from raw bn1h, H-AUD-CORR, the live same-bet rule, the OSA row builder, CRYSESS's day tables), the 2020-2027 NYSE calendar, PS-1(d) null simulations, power and the later read's pins (descriptive placeholder verdict; 44 / 44 checks pass)",
             data="data/research/xregcry/premise.json", registry=reg)


if __name__ == "__main__":
    record(sys.argv[1], sys.argv[2], sys.argv[3])
