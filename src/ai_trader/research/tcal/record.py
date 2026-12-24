"""TCAL result rows -> data/research/tcal/result_rows.jsonl (aggregates only; appended to research/hypotheses_results.jsonl).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tcal.record
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import polars as pl

from ai_trader.research.tcal.analyse import OUT

DATA = ("data/research/tardis_deribit (Tardis.dev free first-of-month samples, git-ignored, licence ToS 9.1-9.5); data/research/tcal "
        "(panel, calib.json, half_model.json, re-priced books, fom, results.json); research/reports/tardis_calibration_2026-12-24.md")
NOTE = ("registered in block TCAL (048d031, draft research/hypotheses_pending/TCAL.yaml); quotes for 81 of 93 first-of-month days "
        "(12 missing: Tardis free data-transfer limit), options_chain validation days missing (same limit)")
MISSING = ["2025-10-01", "2025-12-01", "2026-02-01", "2026-03-01", "2026-04-01", "2026-05-01", "2026-06-01", "2026-07-01", "2026-08-01",
           "2026-09-01", "2026-11-01", "2026-12-01"]


def seg(st: dict, s: str) -> dict:
    x = (st or {}).get(s, {})
    return {k: x.get(k) for k in ("n", "mean", "t", "p", "sharpe")}


def main() -> int:
    C = json.loads((OUT / "calib.json").read_text())
    R = json.loads((OUT / "results.json").read_text())
    sb = pl.read_parquet(OUT / "svi_bias.parquet")
    med = {f"{c}_{t}d": {"median_gap_vs_mid": float(g["gap_mid"].median()), "median_gap_vs_bid": float(g["gap_bid"].median())}
           for (c, t), g in sb.group_by("coin", "tenor")}
    ts = datetime.now(UTC).isoformat()
    rows = []

    def add(hid, verdict, is_m, ho_m, extra=None, units="weekly net P&L, % of USD 250k book, NW lag 4"):
        for s, m in (("llm_in_sample", is_m), ("clean_holdout", ho_m)):
            rows.append({"ts": ts, "id": hid, "segment": s, "verdict": verdict, "metrics": {**m, **(extra or {}), "units": units, "dsr_N": 455,
                                                                                               "missing_days": MISSING}, "data": DATA, "note": NOTE})

    t1 = C["H-TCAL-1"]
    summ = {c: {"all_log_ratio_vs_volx": t1[c]["all"], "hour08": t1[c]["hour08"],
                "buckets": {k: {kk: v.get(kk) for kk in ("mean", "t", "p2", "n_days", "rel_half_median")} for k, v in t1[c].items() if k.endswith("|all")}}
            for c in ("BTC", "ETH")}
    summ["BTC_vs_print_proxy"] = t1["BTC_vs_proxy"]
    add("H-TCAL-1", "descriptive: the VOLX model understates the quoted half-spread", summ, {"note": "HO days present: 2026-10-01 only"},
        {"calibrated_model": C["calibrated_model"]}, units="log(quoted half / model half), day-clustered")
    add("H-TCAL-2", "descriptive", {k: v for k, v in C["H-TCAL-2"].items()}, {"note": "pooled over days"}, units="share of instrument-hours filled")
    add("H-TCAL-3", "descriptive: SVI rich vs real mid for BTC 7d / 30d; ETH not significant (means outlier-driven, medians +0.4)",
        C["H-TCAL-3"], {"note": "pooled"}, {"medians_information": med}, units="vol pts, SVI - quoted IV")
    for k in ("H-TCAL-4a", "H-TCAL-4b", "H-TCAL-4c", "H-TCAL-4d"):
        v = R[k]
        ref = v.get("proxy_same_trades") or v.get("proxy_registered")
        add(k, v["tier"]["verdict"], {**seg(v["stats"], "IS"), "x15": seg(v.get("x15"), "IS"), "proxy_cost": seg(ref, "IS"), "dsr": v["dsr"]},
            {**seg(v["stats"], "HO"), "x15": seg(v.get("x15"), "HO"), "proxy_cost": seg(ref, "HO")}, {"per_year": v["per_year"], "tails": v["tails"]})
    e = R["H-TCAL-4e"]
    add("H-TCAL-4e", f"{e['headline']['tier']['verdict']} / {e['always_on_maker']['tier']['verdict']} (MODEL-DEPENDENT)",
        {"headline": seg(e["headline"]["stats"], "IS"), "always_on_maker": seg(e["always_on_maker"]["stats"], "IS")},
        {"headline": seg(e["headline"]["stats"], "HO"), "always_on_maker": seg(e["always_on_maker"]["stats"], "HO")})
    add("H-TCAL-4f", "information", seg(R["H-TCAL-4f"]["stats"], "IS"), seg(R["H-TCAL-4f"]["stats"], "HO"), {"maker_p_fill": R["H-TCAL-4f"]["maker_p_fill"]})
    t5 = R["H-TCAL-5"]
    vs = {k: v["tier"]["verdict"] for k, v in t5.items()}
    add("H-TCAL-5", "; ".join(f"{k} {v}" for k, v in vs.items()) + " (LOW POWER; HO = 1 trade per cell)",
        {k: {kk: v["IS"].get(kk) for kk in ("n", "mean", "t", "p", "mean_at_mid", "spread_cost_pct")} for k, v in t5.items()},
        {k: {kk: v["HO"].get(kk) for kk in ("n", "mean", "mean_at_mid")} for k, v in t5.items()}, units="monthly net P&L, % of USD 250k, NW lag 2")
    (OUT / "result_rows.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))
    print(len(rows), [(r["id"], r["verdict"]) for r in rows[::2]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
