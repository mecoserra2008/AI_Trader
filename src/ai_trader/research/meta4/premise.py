"""D-META4-P: the premise step (counts and codes only; no outcome statistic, no verdict is read).

    .venv/Scripts/python.exe -m ai_trader.research.meta4.premise

Writes data/research/meta4/premise.json and research/reports/meta4_2026-12-30_codes.csv (the frozen per-id codes)."""

from __future__ import annotations

import collections
import json

from . import codes as K
from .common import OUT, REV, REV_META3, REV_V3, ROOT, T_END, T_META3, dump, git_show, keys_at, registry_at, rows_at
from .frame import units

CODES_CSV = ROOT / "research" / "reports" / "meta4_2026-12-30_codes.csv"
COLS = ["id", "programme", "descriptive", "v3", "prior", "family", "kind", "kind_rule", "cap", "cid", "round",
        "ideation_kind", "ideation_primary", "judged_power", "ideation_prior", "premise_changed", "premise_power",
        "layout", "excluded", "claim_type", "target", "persistence"]


def proc_status() -> dict:
    """H-PROC-1..4 status (counts only; deskcal.proc.status computes no verdict, rate or effect). Read from the working
    tree by that module, so it is information about overlap, not a META4 input."""
    try:
        from ai_trader.research.deskcal import proc

        return proc.status()
    except Exception as e:  # noqa: BLE001 - information only
        return {"error": repr(e)}


def main() -> dict:
    df = units(REV)
    rows = rows_at(REV)
    reg, order, blk = registry_at(REV)
    before = keys_at(REV_META3)
    new_keys = [k for k in order if k not in before]
    have = {r["id"] for r in rows}
    no_rows = [k for k in new_keys if k not in have]
    hyp = df[~df["descriptive"]]
    v3 = hyp[hyp["v3"]]
    pop = v3[~v3["excluded"] & v3["layout"].isin(["two", "ho_only"])]
    prim = pop[pop["ideation_primary"]]
    pairs = prim[prim["judged_power"].notna() & prim["premise_power"].notna()]
    caps_viol = pop[pop["prior"] > pop["cap"] + 1e-9]
    diary = [json.loads(x) for x in git_show("research/diary/index.jsonl", REV).splitlines() if x.strip()]
    mist = [d for d in diary if T_META3 <= d["ts"] <= T_END and d.get("kind") == "mistake"]
    res = {
        "rev": REV, "rev_meta3": REV_META3, "rev_v3": REV_V3,
        "registered_after_meta3": len(new_keys), "with_rows": len(df), "without_rows": len(no_rows),
        "without_rows_ids": no_rows,
        "descriptive_ids_with_rows": int(df["descriptive"].sum()), "hypothesis_ids_with_rows": len(hyp),
        "hypothesis_ids_pre_v3": sorted(hyp.loc[~hyp["v3"], "id"]),
        "excluded_not_run": sorted(hyp.loc[hyp["excluded"], "id"]),
        "layout": hyp["layout"].value_counts().to_dict(),
        "population_v3": len(pop), "programmes_v3": int(pop["programme"].nunique()),
        "by_programme": pop.groupby("programme").size().to_dict(),
        "by_kind": {k: {"n": int(len(g)), "sum_prior": float(g["prior"].sum()), "mean_prior": float(g["prior"].mean()),
                        "programmes": int(g["programme"].nunique()), "two": int((g["layout"] == "two").sum()),
                        "ho_only": int((g["layout"] == "ho_only").sum())}
                    for k, g in pop.groupby("kind")},
        "kind_rule": pop["kind_rule"].value_counts().to_dict(),
        "persistence": pop["persistence"].value_counts(dropna=False).to_dict(),
        "claim_type": pop["claim_type"].value_counts(dropna=False).to_dict(),
        "sum_prior": float(pop["prior"].sum()), "mean_prior": float(pop["prior"].mean()),
        "prior_above_cap": caps_viol[["id", "kind", "prior", "cap"]].to_dict("records"),
        "incremental_ids": pop.loc[pop["kind"] == "incremental", ["id", "prior"]].to_dict("records"),
        "ideation_matched": int(pop["cid"].notna().sum()), "judged_power_known": int(pop["judged_power"].notna().sum()),
        "primaries": len(prim), "power_pairs": len(pairs),
        "power_pairs_table": pairs[["id", "programme", "round", "judged_power", "premise_power"]].to_dict("records"),
        "premise_changed_programmes": collections.Counter(
            str(K.PREMISE_CHANGED.get(p, (None,))[0]) for p in pop["programme"].unique()),
        "premise_changed_ids": pop["premise_changed"].value_counts(dropna=False).to_dict(),
        "uncoded_programmes": sorted(set(pop["programme"]) - set(K.PREMISE_CHANGED)),
        "diary_mistakes_window": len(mist), "diary_window": [T_META3, T_END],
        "proc_status": proc_status(),
    }
    dump("premise.json", res)
    df[COLS].to_csv(CODES_CSV, index=False, lineterminator="\n")
    return res


if __name__ == "__main__":
    r = main()
    print(json.dumps({k: v for k, v in r.items() if k not in ("without_rows_ids", "power_pairs_table", "by_programme")},
                     indent=1, default=str))
    print("OUT", OUT)
