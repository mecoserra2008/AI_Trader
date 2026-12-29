"""UNTESTED-1 batch 1: build and append the result rows (one call; refuses to run twice).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.untested1.record [--dry]
"""

from __future__ import annotations

import sys

import numpy as np
from scipy import stats

from ai_trader.research import hypotheses, ledger
from ai_trader.research.untested1.common import AS_OF, LEDGER_FAMILY, META2_PRIOR, REG_COMMIT, holm, load_json, sidak

AS_OF_D = "2026-12-29"
BATCH = ["H-F3", "H-F1", "H-F4", "H-S3", "H-VC6", "H-VC7", "H-PAN6", "H-AN1", "H-AN2"]
FAMILY = {"H-F3": "flow", "H-F1": "flow", "H-F4": "flow", "H-S3": "shock", "H-VC6": "microstructure", "H-VC7": "microstructure",
          "H-PAN6": "panel", "H-AN1": "volatility", "H-AN2": "regime", "H-ED-1": "ECMDTW", "H-ED-2": "ECMDTW", "H-ED-3": "ECMDTW",
          "H-ED-4": "ECMDTW", "D-UNT1-0": "data_quality"}


def common(hid: str, decisive: dict, holm_adj: dict) -> dict:
    fam = LEDGER_FAMILY[FAMILY[hid]]
    n_f = ledger.n_trials(fam, AS_OF_D)
    n_p = ledger.n_trials("PROGRAM", AS_OF_D)
    p = decisive.get(hid)
    return {"programme": "UNTESTED-1", "registration": REG_COMMIT, "as_of": AS_OF.isoformat(), "ledger_family": fam,
            "meta2_prior": META2_PRIOR.get(hid), "decisive_p": p, "batch_holm_p": holm_adj.get(hid),
            "sidak_family": {"N": n_f, "p": sidak(p, n_f)}, "sidak_program": {"N": n_p, "p": sidak(p, n_p)}}


def build() -> list[tuple[str, str, str, dict, str, str]]:
    an, ev, fl, pa = (load_json(x) for x in ("an_results.json", "events_results.json", "flow_results.json", "pan6_results.json"))
    d0p, d0r = load_json("d0_pit.json"), load_json("d0_repro.json")
    f1p = stats.norm.sf(fl["H-F1"]["pooled"]["A"]["t_pred5"])
    decisive = {"H-F3": fl["H-F3"]["decisive_p"], "H-F1": float(f1p), "H-F4": fl["H-F4"]["decisive_p"],
                "H-S3": ev["H-S3"]["decisive_p"], "H-VC6": ev["H-VC6"]["decisive_p"], "H-VC7": ev["H-VC7"]["decisive_p"],
                "H-PAN6": pa["decisive_p"], "H-AN1": an["H-AN1"]["llm_in_sample"]["p_lt"], "H-AN2": min(an["H-AN2"]["holm_is"].values())}
    if ev["H-S3"]["verdict"] == "not_due":
        decisive.pop("H-S3")
    h = holm(decisive)
    rows = []
    D = "data/research/untested1/"
    # ---------------------------------------------------------------- D-UNT1-0
    rows.append(("D-UNT1-0", "pooled", "inconclusive", {
        "descriptive": True, "pit_pass": d0p["pass"], "repro_pass": d0r["pass"],
        "pit": [{"table": x["table"], "n_ok": x["n_ok"], "n": x["n"], "known_ts_le_asof": x["max_known_ts_le_asof"]} for x in d0p["lake"]],
        "fred": d0p["fred"], "repro": {k: {kk: vv for kk, vv in v.items() if kk not in ("mine", "pub")} for k, v in d0r.items() if isinstance(v, dict)},
        **common("D-UNT1-0", {}, {})},
        "PIT spot checks exact for every lake source; reproductions exact (H-S1 needs burn_in=False: it predates the listing burn-in; "
        "regime_context stable30 differs by an ingestion-lag timing on 2026-11-07, explained in the metrics).", D + "d0_pit.json, d0_repro.json"))
    # ---------------------------------------------------------------- H-ED-1..4 (reproduced from the ECMDTW summary)
    ed = d0r["ecmdtw"]
    edh = {"H-ED-1": 0.12451171875, "H-ED-3": 0.921875, "H-ED-4": 0.2265625}
    ed_rows = {
        "H-ED-1": ("inconclusive", {"median_diff_sharpe_mt": ed["median1"], "wilcoxon_p": ed["p1"], "holm_p_ed_block": edh["H-ED-1"], "n_pairs": 11,
                                    "secondary_7_trading_pairs": {"median": 3.094920185094627, "p": ed["p1_secondary"]},
                                    "note": "gain driven by abstention on beta-1 same-coin / gold pairs; loses on the three LETF pairs"}),
        "H-ED-2": ("contradicts", {"median_diff_sharpe_mt": 0.0, "n_nonzero": 0, "dtw_lag_bars_all_folds": 0,
                                   "note": "ECM+DTW-lag identical to ECM in every fold (median DTW lag 0 bars in 13/13 pairs): no effect"}),
        "H-ED-3": ("contradicts", {"median_hit_rate_change": ed["median3"], "wilcoxon_p": ed["p3"], "holm_p_ed_block": edh["H-ED-3"],
                                   "pnl_sum_gate_bp_day": 47.44420996290607, "pnl_sum_ecm_bp_day": 183.21988131028587}),
        "H-ED-4": ("inconclusive", {"k_thin_corrects": 8, "n_pairs": 11, "sign_test_p": ed["p4"], "holm_p_ed_block": edh["H-ED-4"], "needed": 9}),
    }
    for hid, (v, m) in ed_rows.items():
        rows.append((hid, "pooled", v, {**m, "exploratory": True, "computed": "2026-12-09 (ECMDTW, afa5660), never recorded until UNTESTED-1",
                                        "reproduced_exactly": ed["ok"], "tier3a": False if hid in ("H-ED-1", "H-ED-3") else None,
                                        **common(hid, {}, {}), "ed_block_holm_note": "the ECMDTW block declared Holm over H-ED-1..4"},
                     "Recorded from data/research/ecmdtw/summary.json after reproducing its p-values exactly; K-fold over each pair's whole "
                     "fold history (7 of 11 replication pairs post-cutoff only), so exploratory. Report: research/reports/ecmdtw_2026-12-09.md.",
                     "data/research/ecmdtw/summary.json"))
    # ---------------------------------------------------------------- flow
    f3 = fl["H-F3"]
    rows.append(("H-F3", "clean_holdout", f3["verdict"], {"verdict_overall": f3["verdict"], "split": "Part A 2026-11-07..12-02 / Part B 12-03..12-27",
                 "A": f3["A"], "B": f3["B"], "all": f3["all"], "by_cell_h60": f3["by_cell_h60_all"], **common("H-F3", decisive, h)},
                 "flow_1m spot vs linear, 20 Tier-A pairs; EMA-15 taker delta z vs trailing 1,440 min; |z| > 1.5 opposite signs; "
                 "signed by spot; hourly clusters, NW lag 1.", D + "flow_results.json, f3_events.parquet"))
    f1 = fl["H-F1"]
    rows.append(("H-F1", "clean_holdout", f1["verdict"], {"verdict_overall": f1["verdict"], "n_pass_A": f1["n_pass_A"], "n_pass_B": f1["n_pass_B"],
                 "btc_eth_r2_gt_02_A": f1["btc_eth_r2_gt_02_A"], "n_r2_gt_02_A": f1["n_r2_gt_02_A"], "n_tpred_gt2_A": f1["n_tpred_gt2_A"],
                 "median_r2_A": f1["median_r2_A"], "median_tpred_A": f1["median_tpred_A"], "pooled": f1["pooled"],
                 "per_symbol": f1["per_symbol"], "deviation": "depth within 25 bp replaces the unstored L1 depth", **common("H-F1", decisive, h)},
                 "flow_1m linear, 20 Tier-A perps; contemporaneous R2 of r on ofi_n and EMA-5 ofi_n -> next-5-min return (NW lag 5).",
                 D + "flow_results.json"))
    f4 = fl["H-F4"]
    rows.append(("H-F4", "clean_holdout", f4["verdict"], {"verdict_overall": f4["verdict"], "A": f4["A"], "B": f4["B"],
                 "kendall_tau_next_min": f4["kendall_tau_next_min"], **common("H-F4", decisive, h)},
                 "D1 = weekend - weekday mean ln depth_25; D2 = weekend - weekday impact slope per unit depth; week-block bootstrap B 2,000.",
                 D + "flow_results.json"))
    # ---------------------------------------------------------------- forward-only events
    s3 = ev["H-S3"]
    if s3["verdict"] != "not_due":
        rows.append(("H-S3", "clean_holdout", s3["verdict"], {"verdict_overall": s3["verdict"], "low": s3["low"], "normal_high": s3["normal_high"],
                     "by_cell": s3["by_cell"], "window": [s3["first"], s3["last"]], "tier3a": False, **common("H-S3", decisive, h)},
                     "Forward-only read from 2026-11-08 (23 symbols, 1h, |z| >= 4, declustered 24 bars, 24-bar signed z).", D + "events_results.json"))
    v6 = ev["H-VC6"]
    if v6["verdict"] != "not_due":
        rows.append(("H-VC6", "clean_holdout", v6["verdict"], {"verdict_overall": v6["verdict"], **{k: v6[k] for k in ("mean", "t", "n_events", "n_clusters", "p_lt", "p_gt", "first", "last")},
                     "non_thin_reference": v6["non_thin_reference"], "tier3a": False, **common("H-VC6", decisive, h)},
                     "Forward-only read from 2026-11-08: thin vector candles, 24-bar signed z, timestamp-clustered NW t.", D + "events_results.json"))
    v7 = ev["H-VC7"]
    rows.append(("H-VC7", "clean_holdout", v7["verdict"], {"verdict_overall": v7["verdict"], **{k: v7[k] for k in v7 if k != "verdict"},
                 "tier3a": False, **common("H-VC7", decisive, h)},
                 "Forward-only read from 2026-11-08: first +-1 sigma close race from the vector close; events with the 168 h window observable.",
                 D + "events_results.json"))
    # ---------------------------------------------------------------- PAN6
    for seg in ("llm_in_sample", "clean_holdout"):
        rows.append(("H-PAN6", seg, pa["verdict"][seg], {"verdict_overall": pa["verdict"]["overall"], "per_sector": {s: pa["per_sector"][s][seg] for s in pa["per_sector"]},
                     "sectors": pa["sectors"], "n_is_pass": pa["n_is_pass"], "n_ho_pass": pa["n_ho_pass"], "nw_lag": 24, **common("H-PAN6", decisive, h)},
                     "23-symbol 1h universe, vol-standardised z; sector baskets from config/sectors.yaml (static 2026-11-08 map).", D + "pan6_results.json"))
    # ---------------------------------------------------------------- AN1 / AN2
    a1 = an["H-AN1"]
    a1_ho = "inconclusive"
    if a1["verdict"]["llm_in_sample"] == "supports" and a1["clean_holdout"]["mean_d"] < 0 and a1["clean_holdout"]["p_lt"] < 0.05:
        a1_ho = "supports"
    elif a1["clean_holdout"]["mean_d"] > 0 and a1["clean_holdout"]["p_gt"] < 0.05:
        a1_ho = "contradicts"
    a1_overall = "supports" if a1_ho == "supports" else ("contradicts" if a1["verdict"]["llm_in_sample"] == "contradicts" else "inconclusive")
    for seg, vv in (("llm_in_sample", a1["verdict"]["llm_in_sample"]), ("clean_holdout", a1_ho)):
        rows.append(("H-AN1", seg, vv, {"verdict_overall": a1_overall, **a1[seg], "loss": "QLIKE on the 1h-RV week; analog median RV7 vs HAR-RV",
                                        **common("H-AN1", decisive, h)},
                     "Weekly Sunday origins from 2022-06-05; 12 analogs (crypto set), >= 21 days apart, last 45 days excluded; DM NW lag 1.",
                     D + "an_results.json, an_walk.parquet"))
    a2 = an["H-AN2"]
    for seg in ("llm_in_sample", "clean_holdout"):
        rows.append(("H-AN2", seg, a2["verdict"][seg], {"verdict_overall": a2["verdict"]["overall"],
                     "arms": {arm: a2["arms"][arm][seg] for arm in a2["arms"]}, "holm_over_arms": a2["holm_is"] if seg == "llm_in_sample" else a2["holm_ho"],
                     "macro_arm_note": "macro arm starts 2024-11-03 (cached HY OAS from 2023-11-14); IS n 82", "tier3a": False,
                     **common("H-AN2", decisive, h)},
                     "Sign of the mean next-7-day return of 12 analogs vs the expanding base-rate rule; arms crypto / crypto+macro, Holm over arms.",
                     D + "an_results.json, an_walk.parquet"))
    return rows


def main() -> None:
    rows = build()
    done = {r["id"] for r in hypotheses.results() if r.get("metrics", {}).get("programme") == "UNTESTED-1"}
    if done and "--dry" not in sys.argv:
        raise SystemExit(f"already recorded: {sorted(done)}")
    for hid, seg, v, m, note, data in rows:
        print(hid, seg, v, "holm", m.get("batch_holm_p"), "p", m.get("decisive_p"))
        if "--dry" not in sys.argv:
            hypotheses.record(hid, seg, v, m, note=note, data=data)
    print(len(rows), "rows")


if __name__ == "__main__":
    main()
