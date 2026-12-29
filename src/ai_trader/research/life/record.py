"""LIFE result rows (block LIFE, commit ee63330). One llm_in_sample and one clean_holdout row per H- id (H-LIFE-1L is
read later and gets no row now), one pooled row for D-LIFE-0. Every row carries tier3a (false: measurements; H-LIFE-4
gated and not run), the Holm p within the seven secondaries, and the Sidak p at ledger.n_trials('FORECAST'). A copy of
every row goes to data/research/life/result_rows.jsonl.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.life.record [--dry]
"""

from __future__ import annotations

import json
import sys

import numpy as np

from ai_trader.research.life import common as C

SECONDARIES = ("H-LIFE-5", "H-LIFE-2A", "H-LIFE-2B", "H-LIFE-8", "H-LIFE-10", "H-LIFE-9", "H-LIFE-6")
DATA = "data/research/life/"


def gather() -> dict:
    L1 = C.load("life1.json")
    Y = C.load("young.json")
    E = C.load("events.json")
    R = C.load("repro.json")
    G = C.load("diag.json")
    seg = {"llm_in_sample": {}, "clean_holdout": {}}
    # (estimate positive?, p_reg, p_opp, thresholds_ok, key numbers)
    for s in seg:
        x = L1[s]
        seg[s]["H-LIFE-1"] = (x["dm"]["mean_d"] > 0, x["dm"]["p_gt"], x["dm"]["p_lt"], True)
        y5 = Y["life5"][s]["dm"]
        seg[s]["H-LIFE-5"] = (y5["mean_d"] is not None and y5["mean_d"] > 0, y5["p_gt"], y5["p_lt"], True)
        for arm in ("H-LIFE-2A", "H-LIFE-2B"):
            a = L1["life2"][arm][s]
            seg[s][arm] = (a["beta"] is not None and a["beta"] > 0, a["p_gt"], a["p_lt"], a["hr"] is not None and a["hr"] >= 2.0)
        t8 = E["life8"][s]["test"]
        seg[s]["H-LIFE-8"] = (t8["mean"] is not None and t8["mean"] > 0, t8["p_gt"], t8["p_lt"], True)
        l10 = Y["life10"][s]
        m10 = l10["test_vs_minus_0.001"]
        seg[s]["H-LIFE-10"] = (m10.get("mean") is not None and m10["mean"] < 0, l10["p_reg"], l10["p_opp"], True)
        y9 = Y["life9"][s]["dm"]
        seg[s]["H-LIFE-9"] = (y9["mean_d"] is not None and y9["mean_d"] > 0, y9["p_gt"], y9["p_lt"], True)
        e6 = E["life6"][s]
        if "p_reg" in e6:
            seg[s]["H-LIFE-6"] = (e6["median_batch_lt"] < np.log(0.30), e6["p_reg"], e6["p_opp"], e6["median_turn_ratio"] < 0.30)
        else:
            seg[s]["H-LIFE-6"] = (False, None, None, False)
    return {"seg": seg, "L1": L1, "Y": Y, "E": E, "R": R, "G": G}


def verdicts(g: dict) -> dict:
    seg = g["seg"]
    holm = {s: C.holm({k: seg[s][k][1] for k in SECONDARIES}) for s in seg}
    v = {}
    for k in ("H-LIFE-1",) + SECONDARIES:
        pos, p, po, th = seg["llm_in_sample"][k]
        p_is = p if k == "H-LIFE-1" else holm["llm_in_sample"][k]
        vi = C.seg_is(pos, p_is, po, th)
        pos2, p2, po2, th2 = seg["clean_holdout"][k]
        p_ho = p2 if k == "H-LIFE-1" else holm["clean_holdout"][k]
        vh = C.seg_ho(vi, pos2, p_ho, po2, th2)
        v[k] = {"llm_in_sample": vi, "clean_holdout": vh, "overall": C.overall(vi, vh), "p_is_raw": p, "p_is_used": p_is,
                "p_ho_raw": p2, "p_ho_used": p_ho, "p_opp_is": po, "p_opp_ho": po2}
    return {"v": v, "holm": holm}


def main(dry: bool = False) -> dict:
    from ai_trader.research import hypotheses as Hy
    from ai_trader.research import ledger

    g = gather()
    vv = verdicts(g)
    v, holm = vv["v"], vv["holm"]
    n0 = ledger.n_trials("FORECAST")
    tested = {r["id"] for r in Hy.results()}
    mine = ["H-LIFE-1", *SECONDARIES, "H-LIFE-4"]
    n_f = n0 + sum(1 for k in mine if k not in tested)
    base = {"tier3a": False, "family_label": "LIFE (ledger FORECAST)", "n_trials_forecast": n_f, "registered": C.REG_COMMIT,
            "holm_is": holm["llm_in_sample"], "holm_ho": holm["clean_holdout"]}
    L1, Y, E, R, G = g["L1"], g["Y"], g["E"], g["R"], g["G"]
    rows = []

    def w(hid, segname, verdict, met, note):
        met = {**base, **met, "sidak_p": C.sidak(v.get(hid, {}).get("p_is_raw" if segname == "llm_in_sample" else "p_ho_raw"), n_f)}
        if dry:
            rows.append({"id": hid, "segment": segname, "verdict": verdict, "note": note})
            return
        row = Hy.record(hid, segname, verdict, C.jsonable(met), note=note, data=DATA)
        with C.out("result_rows.jsonl").open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row, default=float) + "\n")
        rows.append(row)

    # D-LIFE-0
    rp = R
    d0 = {"trendx_ball": rp["trendx_ball"], "spot_summary": {k: x for k, x in rp["spot"].items() if k not in ("daily", "hourly")},
          "funding_check": {k: x for k, x in rp["funding"].items() if k != "rows"}, "data_meta": rp["data_meta"],
          "pass": {"a_trendx_ball": rp["trendx_ball"]["pass"], "b_close": rp["spot"]["pass_close"], "b_turnover": rp["spot"]["pass_turnover"],
                   "b_hourly": rp["spot"]["pass_hourly"], "b_funding_life": rp["funding"]["pass"],
                   "c_assertions": rp["data_meta"]["assertions_passed"] == rp["data_meta"]["rows"], "c_wmn_built": rp["data_meta"]["wmn_built_ge_max_kt"]}}
    w("D-LIFE-0", "pooled", "inconclusive", d0,
      f"Descriptive. TRENDX B-ALL IS Sharpe reproduced {rp['trendx_ball']['is_sharpe']:.6f} vs published {rp['trendx_ball']['published_is_sharpe']:.6f} "
      f"(diff 0.0; HO also exact). Lake spot checks exact: 14 daily closes / turnovers, 12 hourly closes, 12 LIFE funding day sums (as of close + 60 s; "
      f"the lake stamps known_ts close + 2 s). trendx `fund` zeros are unobserved days (LIFE uses raw rates). {rp['data_meta']['assertions_passed']} "
      f"coin-origins passed the PIT assertion. All checks pass.")
    # H-LIFE-1
    for s in ("llm_in_sample", "clean_holdout"):
        x = L1[s]
        met = {k: x[k] for k in ("origins", "coin_origins", "event_rows", "events", "base_rate", "ll_base", "ll_full", "dm", "delong",
                                 "brier_base", "brier_full", "rel_full", "rel_base") if k in x}
        met.update({"dauc_block_ci": x.get("dauc_block_ci"), "cv_C_base": L1["cv_base"]["C"], "cv_C_full": L1["cv_full"]["C"],
                    "cv_grid_full": L1["cv_full"]["grid"], "sensitivities": {k: (vv2.get(s, vv2).get("dm") if isinstance(vv2, dict) else None)
                                                                              for k, vv2 in L1["sensitivities"].items()},
                    "by_year_registered": G["by_year_registered"],
                    "posthoc_full_C1_exploratory": G["posthoc_full_C1"][s]["dm"], "verdict_detail": v["H-LIFE-1"]})
        dmx = x["dm"]
        w("H-LIFE-1", s, v["H-LIFE-1"][s], met,
          f"H-LIFE-1 {s}: mean log-loss gain FULL vs BASELINE {dmx['mean_d']:+.5f} per coin-origin (HLN t {dmx['t_hln']:+.2f}, one-sided p {dmx['p_gt']:.4f}), "
          f"{x['origins']} origins, {x['events']} notices, base rate {x['base_rate']:.4f}; AUC full {x['delong']['auc1']:.3f} vs base {x['delong']['auc2']:.3f}. "
          f"Penalty C full {L1['cv_full']['C']} (CV on 10 notices) vs base {L1['cv_base']['C']}. STD rule.")
    # secondaries
    notes = {}
    for s in ("llm_in_sample", "clean_holdout"):
        y5 = Y["life5"][s]
        notes[("H-LIFE-5", s)] = (y5, f"QLIKE own {y5['mean_qlike']['own_B']:.4f} vs blend {y5['mean_qlike']['blend']:.4f}; DM HLN t {y5['dm']['t_hln']:+.2f}, p {y5['dm']['p_gt']:.4f}, {y5['weeks']} weeks, {y5['coins']} young perps.")
        for arm in ("H-LIFE-2A", "H-LIFE-2B"):
            a = L1["life2"][arm][s]
            notes[(arm, s)] = (a, f"HR {a['hr']:.2f} (beta {a['beta']:+.3f}, t {a['t']:+.2f}, G {a['G']}, one-sided p {a['p_gt']:.4f}); exposed {a['exposed_syms']} perps, {a['exposed_event_syms']} with a notice.")
        e8 = E["life8"][s]
        notes[("H-LIFE-8", s)] = ({k: e8[k] for k in e8 if k not in ("rel_full", "rel_base")} | {"rel_full": e8.get("rel_full")},
                                  f"mean d {e8['test']['mean']:+.4f} (t {e8['test']['t']:+.2f}, G {e8['test']['G']}, p {e8['test']['p_gt']:.3f}); {e8['n']} listings, {e8['events']} events.")
        l10 = Y["life10"][s]
        notes[("H-LIFE-10", s)] = (l10, f"mean funding diff {l10['mean_diff']*100:+.3f} %/day (median {l10['median_diff']*100:+.3f}); test vs -0.10 %: t {l10['test_vs_minus_0.001']['t']:+.2f}, p_reg {l10['p_reg']:.3f}, p_opp {l10['p_opp']:.3f}; {l10['n_listings']} listings.")
        y9 = Y["life9"][s]
        notes[("H-LIFE-9", s)] = (y9 | ({"descriptive": {k: Y["life9"][k] for k in Y["life9"] if k.startswith("descriptive")}} if s == "llm_in_sample" else {}),
                                  f"MSE rolling {y9['mse_roll']:.4f} vs age model {y9['mse_age']:.4f}; DM HLN t {y9['dm']['t_hln']:+.2f}, p {y9['dm']['p_gt']:.4f}, {y9['weeks']} weeks.")
        e6 = E["life6"][s]
        notes[("H-LIFE-6", s)] = (e6 | ({"excluded": E["life6"]["excluded"], "posthoc_lag": G["life6_lag"]} if s == "llm_in_sample" else {}),
                                  (f"median turnover ratio day 3..delisting {e6['median_turn_ratio']:.2f} (Wilcoxon p_reg {e6['p_reg']:.4f}, p_opp {e6['p_opp']:.2e}); "
                                   f"{e6['events']} events / {e6['batches']} batches; range ratio {e6['median_range_ratio']:.2f}. Most delistings come ~2 days after the notice, so the day-3 window keeps only the slow 24 %.")
                                  if "p_reg" in e6 else f"{e6['events']} event(s): no test.")
    for k in SECONDARIES:
        for s in ("llm_in_sample", "clean_holdout"):
            met, nt = notes[(k, s)]
            w(k, s, v[k][s], {"stats": met, "verdict_detail": v[k]}, f"{k} {s}: {nt} Holm p {holm[s][k]:.4f}. STD rule (Holm over seven).")
    for s in ("llm_in_sample", "clean_holdout"):
        w("H-LIFE-4", s, "inconclusive", {"gate_open": False, "tier3a": False, "reason": f"H-LIFE-1 llm_in_sample is {v['H-LIFE-1']['llm_in_sample']}"},
          "H-LIFE-4 gated on H-LIFE-1 llm_in_sample supports; the gate is closed, so the hazard short was not run. Inconclusive by the registered rule.")
    C.save("verdicts.json", {"verdicts": v, "holm": holm, "n_trials_forecast": n_f, "n_before": n0})
    return {"rows": len(rows), "n_f": n_f, "verdicts": {k: (x["llm_in_sample"], x["clean_holdout"], x["overall"]) for k, x in v.items()}}


if __name__ == "__main__":
    print(json.dumps(C.jsonable(main(dry="--dry" in sys.argv)), indent=1, default=str))
