"""Run META4 on the pinned record (block META4, registered 40518fb) and write data/research/meta4/results.json.

    .venv/Scripts/python.exe -m ai_trader.research.meta4.run
"""

from __future__ import annotations

import json

from . import analysis as A
from .common import REV, dump, registry_at
from .frame import outcomes, units


def recommend(res: dict) -> dict:
    """D-META4-R's registered rule."""
    caps = res["H-META4-3"]["per_kind"]
    cal = res["H-META4-1"]
    new_caps = {}
    for kind, v in caps.items():
        act = v["cap_too_low"] or v["cap_too_high"]
        new_caps[kind] = {"old": v["old_cap"], "proposed": round(v["proposed"], 3), "adopt": bool(act),
                          "basis": "Holm cap test" if act else "information only (cap kept)"}
    excess = cal["s"] - cal["sum_prior"]
    changed = [k for k, v in new_caps.items() if v["adopt"]]
    per = res["H-META4-2"]["per_group"]
    expl = sum(per[k]["s"] - per[k]["sum_prior"] for k in changed if k in per)
    divisor = None
    if cal["classification"] in ("PESSIMISTIC", "OPTIMISTIC") and (excess == 0 or abs(expl) < 0.5 * abs(excess)):
        divisor = min(4.0, max(1.5, 3.0 / cal["ratio"]))
    inc = res["D-META4-4"]["classification"]
    pr = res["D-META4-7"]
    return {"caps": new_caps, "divisor": divisor if divisor is not None else 3.0, "divisor_changed": divisor is not None,
            "excess": excess, "excess_explained_by_cap_changes": expl,
            "x_beyond_y": "keep 0.02" if inc != "BROKEN" else "re-examine 0.02",
            "kind_order": "rebuild" if res["H-META4-5"]["verdict"] == "contradicts" else "keep",
            "ideation_power_rule": bool(pr["median_abs_log_r"] is not None and pr["median_abs_log_r"] > 0.6931),
            "top_process_types": sorted(res["D-META4-10"]["types_primary"].items(), key=lambda kv: -kv[1])[:4]}


def main() -> dict:
    reg, _order, _blk = registry_at(REV)
    df = outcomes(units(REV), REV)
    P = A.population(df)
    hyp = df[~df["descriptive"]]
    micro = hyp[~hyp["v3"]]
    res = {"rev": REV, "n_P": len(P), "programmes": int(P["programme"].nunique())}
    res["H-META4-1"] = A.calibration_overall(P)
    res["H-META4-2"] = A.calibration_by_kind(P)
    res["H-META4-3"] = A.caps(P)
    res["D-META4-4"] = A.incremental(P)
    res["H-META4-5"] = A.kind_rank(P)
    res["H-META4-6"] = A.persistence(P)
    res["D-META4-6"] = A.base_rates(P, micro)
    res["D-META4-7"] = A.power_ratio(P)
    res["H-META4-8"] = A.power_predicts(P)
    res["H-META4-9"] = A.premise_change(P)
    res["D-META4-10"] = A.process(list(df["id"]))
    items = A.desk_impact(df, reg)
    res["D-META4-11"] = {"items": items, "tiers": A.tier_counts(items)}
    res["D-META4-R"] = recommend(res)
    out = dump("results.json", res)
    df.to_csv(out.parent / "units.csv", index=False, lineterminator="\n")
    return res


def _print(res: dict) -> None:
    c = res["H-META4-1"]
    print(f"P {res['n_P']} in {res['programmes']} programmes")
    print(f"H1 s {c['s']} sum {c['sum_prior']:.2f} ratio {c['ratio']:.2f} boot90 {c['ratio_boot90']} p_le {c['p_le']:.3g} "
          f"p_ge {c['p_ge']:.3g} -> {c['verdict']} {c['classification']}")
    for k, v in c["subsets"].items():
        print(f"   {k}: n {v['n']} s {v['s']} sum {v['sum_prior']:.2f} ratio {v['ratio']} boot {v['ratio_boot90']} p_ge {v['p_ge']:.3g}")
    print("   reliability", [(r["bin"], r["n"], r["strict"]) for r in c["reliability"]])
    h2 = res["H-META4-2"]
    print(f"H2 p_mc {h2.get('p_mc')} D {h2.get('D')} c {h2.get('common_scale')} -> {h2['verdict']}")
    for k, v in h2["per_group"].items():
        print(f"   {k}: n {v['n']} s {v['s']} sum {v['sum_prior']:.2f} ratio {v['ratio']:.2f} to-common {v.get('ratio_to_common', 0):.2f} p2 {v['p_two']:.3g}")
    h3 = res["H-META4-3"]
    print(f"H3 -> {h3['verdict']} tested {h3['tested']}")
    for k, v in h3["per_kind"].items():
        print(f"   {k}: {v['k']}/{v['n']} rate {v['rate'][0]:.3f} [{v['rate'][1]:.3f},{v['rate'][2]:.3f}] cap {v['mean_cap']:.3f} "
              f"p_ge {v['p_ge_cap']:.3g} holm_low {v['holm_too_low']} p_le {v['p_le_cap']:.3g} holm_high {v['holm_too_high']} "
              f"proposed {v['proposed']:.3f} (meta4-only {v['proposed_meta4_only']:.3f})")
    print("D4", json.dumps({k: v for k, v in res["D-META4-4"].items()}, default=str)[:900])
    h5 = res["H-META4-5"]
    print(f"H5 auc {h5['auc']:.3f} p_dir {h5['p_dir']:.3f} p_opp {h5['p_opp']:.3f} -> {h5['verdict']}; prior auc "
          f"{h5['prior_auc']['auc']:.3f} p_dir {h5['prior_auc']['p_dir']:.3f}; perm chi2 p {h5['perm_chi2_p']:.4f}")
    for k, v in h5["table"].items():
        print(f"   {k}: {v['strict']}/{v['n']} deciding {v['deciding']} IS pass {v['is_pass']} -> HO {v['is_pass_ho_supports']} meta3 {v['meta3']}")
    h6 = res["H-META4-6"]
    print(f"H6 {h6['k_a']}/{h6['n_a']} vs {h6['k_b']}/{h6['n_b']} diff {h6['diff']:.3f} p_dir {h6['p_dir']:.3f} -> {h6['classification']} "
          f"{h6['verdict']}; effect-only {h6['effect_only']['classification']} {h6['effect_only']['diff']:.3f}; levels {h6['levels']}")
    d6 = res["D-META4-6"]
    print("D6", json.dumps(d6["meta4"]), {k: (v['rate'], round(v['fisher_p_two'], 4)) for k, v in d6['compare'].items()})
    print("   layout", d6["by_layout"], "rep", d6["replication_given_is"])
    d7 = res["D-META4-7"]
    print("D7", {k: v for k, v in d7.items() if k not in ("table", "by_kind")})
    h8 = res["H-META4-8"]
    print("H8", {k: v for k, v in h8.items() if k != "by_power_bin"}, h8["by_power_bin"])
    h9 = res["H-META4-9"]
    print("H9", {k: v for k, v in h9.items() if k != "by_kind"})
    d10 = res["D-META4-10"]
    print("D10", d10["n_mistakes"], d10["types_primary"], d10["types_multi"], "touched", len(d10["touched_verdict"]),
          "corr", d10["corrections_multi_row"])
    print("D11", res["D-META4-11"]["tiers"])
    print("R", json.dumps(res["D-META4-R"], default=str))


if __name__ == "__main__":
    _print(main())
