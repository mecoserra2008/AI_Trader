"""COSTOPX result rows (block rule as registered in 5fdaab0; tests run on code frozen at 6b9c142).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.costopx.record <registration commit> <premise commit> <ledger commit>

MEC-COSTOP-TRAIL (primary) and TRT-COSTOP-XR (secondary) write one llm_in_sample and one clean_holdout row each; D-COSTOPX-0,
D-COSTOP-FIXSET and D-COSTOP-CAP write one pooled descriptive row each (placeholder verdict inconclusive). tier3a is false for
every id (none is a trading rule; tier3a_eligible false).
"""

from __future__ import annotations

import sys

from . import common as C


def _cell(c: dict) -> dict:
    i = c.get("interval", {})
    return {"n_blocks": c.get("n_blocks"), "mean_e": i.get("mean"), "ci90_t": i.get("ci90_t"), "ci90_boot": i.get("ci90_boot"), "hac_se": i.get("hac_se"),
            "mae_trail": c.get("mae_trail"), "mae_exp": c.get("mae_exp"), "dm": c.get("dm"), "pass": c.get("pass"), "contra": c.get("contra"),
            "decisive_p": c.get("decisive_p"), "blocks": c.get("blocks")}


def _ho(c: dict) -> dict:
    return {k: c.get(k) for k in ("origins", "Y", "F_trail", "F_exp", "e_trail", "e_exp", "ci90", "p_band", "pass", "contra", "side", "n_trail", "n_exp")}


def _slim(t: dict) -> dict:
    keep = ("n", "k", "rho", "raw_rho", "p_perm", "boot", "fisher_lb", "fisher_contra", "pass", "fail", "own_label", "decisive_p", "decisive_p_analytic")
    return {k: t.get(k) for k in keep}


def origin_ntrials(fams=("FORECAST", "PROGRAM")) -> dict:
    """ledger.n_trials on origin's ledger files (registry, trials, forward reads, results, desk_start) copied to a guarded root;
    run.verdicts used the working tree's (older) results file, so its Sidak values are replaced by these (reporting only)."""
    import subprocess

    from ai_trader.research import ledger

    root = C.OUT / "ledger_root"
    subprocess.run(["git", "fetch", "-q", "origin"], cwd=C.ROOT, check=True)
    for f in ("research/hypotheses.yaml", "research/ledger/trials.yaml", "research/ledger/forward_reads.yaml", "research/hypotheses_results.jsonl",
              "scripts/ops/desk_start.sh"):
        b = subprocess.run(["git", "show", f"origin/main:{f}"], cwd=C.ROOT, capture_output=True, check=True).stdout
        C.guard(root / f).write_bytes(b)
    return {f: ledger.n_trials(f, root=root) for f in fams}


def refresh_sidak(V: dict, nt: dict) -> dict:
    for h, o in V["ids"].items():
        p, pa = o["decisive_p"], o["decisive_p_analytic"]
        o["sidak"] = {"family": C.sidak(p, nt["FORECAST"]), "family_analytic": C.sidak(pa, nt["FORECAST"]), "program": C.sidak(p, nt["PROGRAM"])}
    V["n_trials"] = {"FORECAST": nt["FORECAST"], "PROGRAM": nt["PROGRAM"], "source": "origin's ledger files at record time"}
    return V


def record(reg_commit: str, premise_commit: str, ledger_commit: str) -> None:
    V = refresh_sidak(C.load("verdicts.json"), origin_ntrials())
    C.save("verdicts_origin.json", V)
    reg = C.origin_registry()
    pr = C.load("premise.json")
    common = {"registered": reg_commit, "premise_commit": premise_commit, "ledger_commit": ledger_commit, "n_trials": V["n_trials"], "run": True}

    def base(h):
        o = V["ids"][h]
        return common | {"family": C.FAMILY[h], "ledger_family": o["ledger_family"], "overall_verdict": o["verdicts"]["overall"],
                         "segment_verdicts": {k: o["verdicts"][k] for k in ("llm_in_sample", "clean_holdout")}, "decisive_p": o["decisive_p"],
                         "decisive_p_analytic": o["decisive_p_analytic"], "holm_all": o["holm_all"], "holm_all_analytic": o["holm_all_analytic"], "sidak": o["sidak"]}

    # MEC-COSTOP-TRAIL
    t = C.load("res_trail.json")
    o = V["ids"]["MEC-COSTOP-TRAIL"]
    cells = t["cells"]
    m_is = base("MEC-COSTOP-TRAIL") | {"cells": {f"{v}_{e}": _cell(cells[v][e]) for v in ("bn", "by") for e in ("A", "B")}, "decisive_p_is": t["decisive_p_is"],
                                       "arms": {"parent_full_rows": {f"{v}_{e}": {k: _cell(t["arms"]["parent_full_rows"][v][e]).get(k) for k in ("mean_e", "mae_trail", "mae_exp", "pass")}
                                                                     for v in ("bn", "by") for e in ("A", "B")},
                                                "trail_26w": t["arms"]["trail_26w"], "trail_104w": t["arms"]["trail_104w"]}}
    note_is = ("COSTOPX MEC-COSTOP-TRAIL llm_in_sample (13-week blocks, 52-week trailing ratio of closed origins vs the block ratio): "
               f"{o['verdicts']['llm_in_sample']} (overall {o['verdicts']['overall']}); mean ln F / Y "
               + ", ".join(f"{v} {e} {cells[v][e]['interval'].get('mean', float('nan')):+.3f} [{cells[v][e]['interval']['ci90_t'][0]:+.3f}, {cells[v][e]['interval']['ci90_t'][1]:+.3f}] "
                           f"MAE {cells[v][e]['mae_trail']:.3f} vs expanding {cells[v][e]['mae_exp']:.3f}" for v in ("bn", "by") for e in ("A", "B"))
               + f"; decisive p {t['decisive_p_is']}")
    C.record("MEC-COSTOP-TRAIL", "llm_in_sample", o["verdicts"]["llm_in_sample"], m_is, note=note_is, data="data/research/costopx/res_trail.json", registry=reg)
    m_ho = base("MEC-COSTOP-TRAIL") | {"cells": {v: _ho(cells[v]["HO"]) for v in ("bn", "by")}, "decisive_p_ho": t["decisive_p_ho"], "ho_split": t["arms"]["ho_split"],
                                       "parent_full_rows_ho": {v: _ho(t["arms"]["parent_full_rows"][v]["HO"]) for v in ("bn", "by")}}
    note_ho = ("COSTOPX MEC-COSTOP-TRAIL clean_holdout (forecast at 2026-07-06 vs HO origins 2026-07-06 .. 11-23): "
               f"{o['verdicts']['clean_holdout']} (overall {o['verdicts']['overall']}); "
               + ", ".join(f"{v} F {cells[v]['HO']['F_trail']:.3f} Y {cells[v]['HO']['Y']:.3f} ln F / Y {cells[v]['HO']['e_trail']:+.3f} [{cells[v]['HO']['ci90'][0]:+.3f}, "
                           f"{cells[v]['HO']['ci90'][1]:+.3f}] (expanding {cells[v]['HO']['e_exp']:+.3f})" for v in ("bn", "by")))
    C.record("MEC-COSTOP-TRAIL", "clean_holdout", o["verdicts"]["clean_holdout"], m_ho, note=note_ho, data="data/research/costopx/res_trail.json", registry=reg)
    # TRT-COSTOP-XR
    r = C.load("res_trait.json")
    o = V["ids"]["TRT-COSTOP-XR"]
    for seg, row in (("llm_in_sample", "R1"), ("clean_holdout", "R2")):
        x = r["rows"][row]
        p = x["primary"]
        m = base("TRT-COSTOP-XR") | {"row": row, "n_units": x["n_units"], "units": x["units"], "primary": _slim(p),
                                     "arms": {k: _slim(v) for k, v in x["arms"].items()}, "pooled": x["pooled"]}
        b = p.get("boot", {})
        note = (f"COSTOPX TRT-COSTOP-XR {seg} (row {row}, Binance, n {x['n_units']}): {o['verdicts'][seg]} (own rule "
                f"{'passes' if x['pass'] else ('fails' if x['fail'] else 'neither')}; overall {o['verdicts']['overall']}); partial {p.get('rho', float('nan')):.3f} "
                f"(raw {p.get('raw_rho', float('nan')):.3f}); bootstrap P*(rho <= 0.1) {b.get('p_le_bar')}, p95 {b.get('p95')}; ideation controls "
                f"{x['arms']['ideation_controls'].get('rho', float('nan')):.3f}, window-share outcome {x['arms']['window_share_outcome'].get('rho', float('nan')):.3f}")
        C.record("TRT-COSTOP-XR", seg, o["verdicts"][seg], m, note=note, data="data/research/costopx/res_trait.json", registry=reg)
    # descriptive ids
    parts = {q: C.load(f"premise_{q}.json") for q in "abcdef"}
    C.record("D-COSTOPX-0", "pooled", "inconclusive",
             common | {"family": "data_quality", "descriptive": True, "all_pass": pr["all_pass"], "checks": pr["checks"],
                       "rb1": {v: {k: {kk: c[kk] for kk in ("ratio", "q05", "q95", "exact")} for k, c in parts["a"][v].items()} for v in ("binance", "bybit")},
                       "blocks": {v: parts["b"]["mec"][v]["scored_blocks"] for v in ("bn", "by")}, "trt_units": {k: parts["b"]["trt_units"][k]["n"] for k in ("R1", "R2")},
                       "fixed_sets": {v: parts["b"]["fixed_sets"][v]["n_fixed"] for v in ("bn", "by")}, "sigma": parts["c"]["sigma"],
                       "mec_worlds": {w: {k: parts["c"][w][k] for k in ("is_joint_pass", "ho_joint_pass", "overall_pass", "is_any_contra")} for w in ("constant", "slide", "steps", "constant_binomial")},
                       "trt_worlds": {w: parts["d"][w] for w in ("class", "linear", "planted")}, "power": parts["e"]},
             note="COSTOPX premise outputs: RB-1 reproduction of D-COSTOP-ERA's eight cells, counts, PS-1(d) null simulations (trailing rule; per-coin trait), power and the later reads' pins (descriptive placeholder verdict; 13 / 13 checks pass)",
             data="data/research/costopx/premise.json", registry=reg)
    f = C.load("res_fixset.json")
    C.record("D-COSTOP-FIXSET", "pooled", "inconclusive", common | {"family": "DESKAUD", "descriptive": True, "result": "descriptive",
                                                                       "bn": {k: f["bn"][k] for k in ("n_fixed", "frozen_labels_btc_beta", "shift_share_vs_E1", "eras")},
                                                                       "by": {k: f["by"][k] for k in ("n_fixed", "frozen_labels_btc_beta", "shift_share_vs_E1", "eras")}},
             note="COSTOPX D-COSTOP-FIXSET: shift-share split of the co-stop slide into within-fixed-set change, relabelling and composition (Binance 36 / Bybit 19 fixed coins) and the pegged-token effect on Bybit (descriptive)",
             data="data/research/costopx/res_fixset.json", registry=reg)
    c = C.load("res_cap.json")
    C.record("D-COSTOP-CAP", "pooled", "inconclusive", common | {"family": "DESKAUD", "descriptive": True, "result": "descriptive", "entries": c["entries"],
                                                                    "btc_beta_share": c["btc_beta_share"], "stress1_share": c["stress1_share"], "stress24_share": c["stress24_share"],
                                                                    "sleeves": c["sleeves"], "not_run": c["not_run"]},
             note="COSTOPX D-COSTOP-CAP: 'one bet in stress' cluster caps (w 1.0 / 0.9 / 0.76 / 0.63 / trailing) replayed on the WS16 sleeves against the live btc_beta cap (descriptive)",
             data="data/research/costopx/res_cap.json", registry=reg)


if __name__ == "__main__":
    record(sys.argv[1], sys.argv[2], sys.argv[3])
