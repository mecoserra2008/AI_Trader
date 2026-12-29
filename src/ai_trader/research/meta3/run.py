"""Run META3 on the pinned record and write data/research/meta3/results.json plus the committed codes CSV.

    .venv/Scripts/python.exe -m ai_trader.research.meta3.run
"""

from __future__ import annotations

import json

from . import analysis as A
from .common import OUT, PROC_STAMP, REV, REV_BEFORE, ROOT, clean, first_ts, git_show, registry_at, rows_at

CODES_CSV = ROOT / "research" / "reports" / "meta3_2026-12-29_codes.csv"


def main() -> dict:
    rows = rows_at(REV)
    reg, order = registry_at(REV)
    kb = A.keys_before(git_show("research/hypotheses.yaml", REV_BEFORE))
    ft = first_ts(rows)
    late = sorted(h for h, t in ft.items() if t >= PROC_STAMP)
    df = A.classify(rows, reg)
    sample_all = [h for h, t in ft.items() if "2026-12-29T00:00:00+00:00" <= t < PROC_STAMP]
    res = {
        "rev": REV, "rev_before": REV_BEFORE, "n_rows": len(rows), "proc_stamp": PROC_STAMP,
        "ids_first_resolved_at_or_after_proc_stamp": late,  # must be empty: PROC's sample is never read
        "n_sample_ids": len(sample_all), "n_sample_hypotheses": len(df),
        "n_descriptive_ids": sum(1 for h in sample_all if not h.startswith("H-")),
        "excluded": {h: r for h, r in zip(df["id"], df["excluded"]) if r},
        "survival_by_type": A.survival_by_type(df),
        "by_kind": A.by_kind(df),
        "by_programme": A.by_programme(df),
        "replication": A.replication(df),
        "reliability": A.reliability(df),
        "frozen_meta_today": A.frozen_meta(rows, sample_all, reg, order),
        "frozen_meta_inter": A.frozen_meta(rows, A.inter_meta_ids(rows), reg, order),
        "directions": A.directions(df),
        "forward": A.forward(reg, kb, rows),
        "segment_label_overrides": sorted(df.loc[df["segment_label_override"], "id"]),
        "meta2_ratio": A.META2_RATIO,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(clean(res), indent=1), encoding="utf-8")
    cols = ["id", "programme", "type", "kind", "layout", "is", "ho", "overall_metric", "strict", "strict_audited",
            "prior", "prior_src", "registry_prior", "family", "excluded", "audit", "note"]
    df[cols].to_csv(CODES_CSV, index=False, lineterminator="\n")
    return res


def _print(res: dict) -> None:
    print(f"rev {res['rev'][:8]}  rows {res['n_rows']}  sample ids {res['n_sample_ids']} "
          f"(hypotheses {res['n_sample_hypotheses']}, descriptive {res['n_descriptive_ids']}); "
          f"ids at/after PROC stamp: {len(res['ids_first_resolved_at_or_after_proc_stamp'])}")
    print("\nSURVIVAL BY TYPE")
    for r in res["survival_by_type"]:
        print(f"  {r['group']:44s} n {r['n']:3d}  strict {r['strict']} / audited {r['strict_audited']}  "
              f"sum prior {r['sum_prior']:.2f}  mean {r['mean_prior']:.3f}  ratio {r['ratio']:.2f} / {r['ratio_audited']:.2f}  "
              f"P(S<=k) {r['p_at_most_k']:.3f} / {r['p_at_most_k_audited']:.3f}  {r['ids_strict']}")
    print("\nBY KIND")
    for r in res["by_kind"]:
        print(f"  {r['group']:12s} n {r['n']:3d} two {r['n_two']:3d} IS-pass {r['is_pass']:2d} IS-only {r['is_only_pass']:2d} "
              f"HO-sup {r['ho_supports']:2d} strict {r['strict']} aud {r['strict_audited']} sum prior {r['sum_prior']:.2f} "
              f"clusters {r['clusters']} {r['programmes']}")
    print("\nREPLICATION", json.dumps(clean(res["replication"])))
    print("\nRELIABILITY", json.dumps(clean(res["reliability"])))
    for k in ("frozen_meta_today", "frozen_meta_inter"):
        f = res[k]
        print(f"\n{k}: ids {f['n_ids']} S {f['n_S']} strict {f['strict']} rate {f['rate'][0]:.3f} "
              f"mean registry prior {f['mean_registry_prior']:.3f} ratio {f['ratio']:.2f} survivors {f['survivors']} "
              f"all y=1 {f['all_y1']}")
    print("\nDIRECTIONS")
    for r in res["directions"]:
        print(f"  {r['direction'][:75]:75s} n {r['n']:3d} cl {r['clusters']:2d} strict {r['strict']} aud {r['strict_audited']} "
              f"hi {r['wilson_hi']:.3f} / {r['wilson_hi_audited']:.3f} {r['rule']} / {r['rule_audited']}")
    f = res["forward"]
    print(f"\nFORWARD n {f['n']} sum prior {f['sum_prior']:.2f} expected (META2 reliability) {f['expected_meta2']:.2f}; "
          f"registered today {f['n_registered_today']}; uncoded {f['registered_today_without_rows_uncoded']}")
    for p, b in f["by_programme"].items():
        print(f"  {p:10s} n {b['n']} sum prior {b['sum_prior']:.3f} expected {b['expected_meta2']:.3f}")
    print("\nsegment-label overrides:", res["segment_label_overrides"])
    print("by programme:", [(r["group"], r["n"], r["strict"], round(r["sum_prior"], 2)) for r in res["by_programme"]])


if __name__ == "__main__":
    _print(main())
