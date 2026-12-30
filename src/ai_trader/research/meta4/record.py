"""META4 verdict rows (block META4 as registered at 40518fb; meta4.run wrote results.json).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.meta4.record <registration> <premise>

One 'pooled' row per id. The exact lines are captured in data/research/meta4/append/results.append for the commit on
origin's blob."""

from __future__ import annotations

import sys

from .capture import origin_registry, record
from .common import load

DATA = "data/research/meta4/results.json"


def _slim(d: dict, drop=("table", "entries", "items", "ids_strict", "survivors")) -> dict:
    return {k: v for k, v in d.items() if k not in drop}


def main(reg_commit: str, premise_commit: str) -> None:
    R = load("results.json")
    X = load("exploratory.json")
    P = load("premise.json")
    reg = origin_registry()
    base = {"registered": reg_commit, "premise_commit": premise_commit, "rev": R["rev"], "n_P": R["n_P"],
            "programmes": R["programmes"], "family": "PROC", "descriptive": False}

    def rec(hid, verdict, metrics, note):
        record(hid, "pooled", verdict, base | metrics, note=note, data=DATA, registry=reg)

    rec("D-META4-P", "inconclusive",
        {"descriptive": True, "premise": {k: P[k] for k in ("registered_after_meta3", "with_rows", "without_rows",
                                                            "descriptive_ids_with_rows", "hypothesis_ids_with_rows",
                                                            "excluded_not_run", "layout", "population_v3", "programmes_v3",
                                                            "by_kind", "kind_rule", "persistence", "sum_prior",
                                                            "power_pairs", "premise_changed_programmes", "proc_status")}},
        "META4 premise outputs (2ffb1ef): sample, frozen codes, counts; descriptive placeholder verdict")
    h1 = R["H-META4-1"]
    rec("H-META4-1", h1["verdict"], _slim(h1) | {"survivors": h1["survivors"]},
        f"META4 H-META4-1: {h1['s']} strict survivors of {h1['n']} against summed priors {h1['sum_prior']:.2f} "
        f"(ratio {h1['ratio']:.2f}, cluster 90 % {h1['ratio_boot90'][0]:.2f}-{h1['ratio_boot90'][1]:.2f}; P(S >= s) "
        f"{h1['p_ge']:.2g}): {h1['classification']}; two-segment {h1['subsets']['two_segments']['ratio']:.2f}, "
        f"clean-holdout only {h1['subsets']['ho_only']['ratio']:.2f}, primaries {h1['subsets']['ideation_primaries']['ratio']:.2f}")
    h2 = R["H-META4-2"]
    rec("H-META4-2", h2["verdict"], _slim(h2),
        f"META4 H-META4-2: kind heterogeneity beyond a common scale {h2['common_scale']:.2f}: Monte Carlo p {h2['p_mc']:.4f} "
        f"(D {h2['D']:.1f}); audit at 0.63x the common scale, replication 1.26x, trait 1.21x, mechanical 1.13x")
    h3 = R["H-META4-3"]
    low = [k for k, v in h3["per_kind"].items() if v["cap_too_low"]]
    rec("H-META4-3", h3["verdict"], {"per_kind": h3["per_kind"], "tested": h3["tested"]},
        "META4 H-META4-3: caps too low (Holm < 0.05) for " + ", ".join(
            f"{k} {h3['per_kind'][k]['k']}/{h3['per_kind'][k]['n']} vs cap {h3['per_kind'][k]['mean_cap']:.2f} "
            f"(proposed {h3['per_kind'][k]['proposed']:.2f})" for k in low)
        + f"; audit {h3['per_kind']['audit']['k']}/{h3['per_kind']['audit']['n']} consistent with 0.30; own structural "
          f"{h3['per_kind']['own_structural']['k']}/{h3['per_kind']['own_structural']['n']} consistent")
    d4 = R["D-META4-4"]
    rec("D-META4-4", "inconclusive", d4 | {"descriptive": True},
        f"META4 D-META4-4: 'X beyond Y' claims {d4['n']} (AUD-SIG-YOUNG inconclusive, H-REP-WS05-10-NP-BTC contradicts, "
        f"an artefact per LIQGATE's mistake entry); 0 survivors; {d4['classification']}; no prior above its kind cap")
    h5 = R["H-META4-5"]
    rec("H-META4-5", h5["verdict"], _slim(h5) | {"table": h5["table"]},
        f"META4 H-META4-5: AUC of the META3 cap order for strict survival {h5['auc']:.3f} (p_dir {h5['p_dir']:.3f}): the "
        f"cap order does not rank survival (replication 32/45 and trait 18/34 above audit 18/54); the registered prior's "
        f"AUC {h5['prior_auc']['auc']:.3f} (p_dir {h5['prior_auc']['p_dir']:.3f}); kind x strict permutation p {h5['perm_chi2_p']:.4f}")
    h6 = R["H-META4-6"]
    rec("H-META4-6", h6["verdict"], _slim(h6),
        f"META4 H-META4-6: persistent {h6['k_a']}/{h6['n_a']} vs near-martingale {h6['k_b']}/{h6['n_b']} (META's frozen "
        f"codebook), diff {h6['diff']:.3f}, cluster p_opp {h6['p_opp']:.3f}: {h6['classification']} (effect claims only "
        f"{h6['effect_only']['classification']}); the codebook's persistence code does not transfer to measurement claims")
    d6 = R["D-META4-6"]
    rec("D-META4-6", "inconclusive", d6 | {"descriptive": True},
        f"META4 D-META4-6: strict rate {d6['meta4']['s']}/{d6['meta4']['n']} = {d6['meta4']['rate'][0]:.3f} against META "
        f"0.105, META2 0.056, META3 0.064 (0.046 audited); IS pass -> HO support {d6['replication_given_is']['ho_supports']}/"
        f"{d6['replication_given_is']['is_pass']} (META3 6/25); samples differ in rules and kinds (context, not a test)")
    d7 = R["D-META4-7"]
    rec("D-META4-7", "inconclusive", _slim(d7) | {"table": d7["table"], "descriptive": True},
        f"META4 D-META4-7: premise / ideation power over {d7['n']} primaries: median {d7['median_r']:.2f}, geometric mean "
        f"{d7['geo_mean_r']:.2f}, {d7['below_1']} below 1, {d7['share_r_lt_0.5']:.0%} below 0.5, median |ln r| "
        f"{d7['median_abs_log_r']:.2f}; rounds 5-9 geometric mean {d7['early_rounds_5_9']['geo_mean_r']:.2f}, rounds 10-14 "
        f"{d7['late_rounds_10_14']['geo_mean_r']:.2f}; Wilcoxon p {d7['wilcoxon_p_two']:.2f}")
    h8 = R["H-META4-8"]
    rec("H-META4-8", h8["verdict"], h8,
        f"META4 H-META4-8: AUC of the ideation's judged power for a decisive verdict {h8['auc']:.3f} (cluster 90 % "
        f"{h8['boot90'][0]:.2f}-{h8['boot90'][1]:.2f}, p_dir {h8['p_dir']:.4f}, n {h8['n']}); power-weighted expectation "
        f"{h8['power_weighted_expected']:.1f} vs {h8['s']} strict survivors (summed priors {h8['sum_prior']:.1f})")
    h9 = R["H-META4-9"]
    rec("H-META4-9", h9["verdict"], h9,
        f"META4 H-META4-9: premise changed {h9['programmes_changed']} of {h9['programmes_changed'] + h9['programmes_unchanged']} "
        f"programmes; strict {h9['changed']['strict']}/{h9['changed']['n']} vs {h9['unchanged']['strict']}/{h9['unchanged']['n']} "
        f"(diff {h9['diff']:.3f}, cluster 95 % {h9['boot95'][0]:.2f} to {h9['boot95'][1]:.2f}, Fisher p {h9['fisher_p_two']:.2f})")
    d10 = R["D-META4-10"]
    rec("D-META4-10", "inconclusive", _slim(d10) | {"hand_check_post_hoc": X["mistakes_hand"], "descriptive": True},
        f"META4 D-META4-10: {d10['n_mistakes']} diary mistake entries; the frozen regex typing over-counts git (commit hashes "
        f"in bodies) and finds no verdict-touching entry; the hand check (post hoc): data / ideation premise 17, code 17, "
        f"process 12, design 10, power 6, governor 3, scope 1; 6 entries say a recorded verdict is an artefact or mostly "
        f"something else (none re-recorded); 0 correction rows; 1 repair commit (a CRLF restore)")
    d11 = R["D-META4-11"]
    rec("D-META4-11", "inconclusive", {"tiers": d11["tiers"], "items": d11["items"][:60], "descriptive": True},
        f"META4 D-META4-11: {len(d11['items'])} decided ids with a registry decision field, tiers {d11['tiers']}; the report "
        f"ranks the desk / user items by hand")
    dr = R["D-META4-R"]
    rec("D-META4-R", "inconclusive", dr | {"descriptive": True, "post_hoc_divisor_sims": X["analyst_priors"]["divisor_sims"],
                                          "post_hoc_analyst": {k: v for k, v in X["analyst_priors"].items() if k != "divisor_sims"}},
        "META4 D-META4-R (rule): proposed caps mechanical 0.10 -> 0.26, replication 0.20 -> 0.50, trait 0.15 -> 0.43; audit, "
        "own structural, 0.03 kinds and 'X beyond Y' 0.02 kept; divisor kept at 3 by the rule (the cap changes cover 45 of "
        "the 56.5 excess); post hoc: under min(analyst / 3, cap) the new caps barely move priors (ratio 2.99 -> 2.59), the "
        "raw analyst priors are near calibrated (82.9 vs 70), so the report proposes analyst / 1.5 for measurement kinds")


if __name__ == "__main__":
    main(*sys.argv[1:3])
