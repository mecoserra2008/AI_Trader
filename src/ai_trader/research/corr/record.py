"""CORR: result rows (ai_trader.research.hypotheses.record), failures included; block CORR (bbbbc9e).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.corr.record
"""

from __future__ import annotations

import json
import sys

from ai_trader.research.corr import common as C

SEGS = ("llm_in_sample", "clean_holdout")
DATA = "data/research/corr/ (panel.npz, origins.parquet, corr1/2/4 forecasts and json, book.json, repro.json)"


def _j(name: str) -> dict:
    return json.loads((C.OUT / name).read_text())


def _slim(t: dict) -> dict:
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in t.items() if k in ("n", "mean_d", "rel", "t", "p_lt", "p_gt", "t_hln", "p_lt_hln")}


def rows() -> list[dict]:
    from ai_trader.research import ledger

    r1, r2, r4, rp = _j("corr1.json"), _j("corr2.json"), _j("corr4.json"), _j("repro.json")
    bk = _j("book.json")
    gate = _j("gate.json")
    n_fc = ledger.n_trials("FORECAST")
    out = []
    # ---------------------------------------------------------------- D-CORR-0
    out.append(dict(hid="D-CORR-0", segment="pooled", verdict="inconclusive",
                    metrics={"descriptive": True, "a_v1c": rp["a_v1c"], "b_panel": rp["b_panel"], "c_pit": {k: rp["c_pit"][k] for k in ("n_bad", "pass")},
                             "d_sleeves": rp["d_sleeves"], "all_pass": all(rp[k]["pass"] for k in ("a_v1c", "b_panel", "c_pit", "d_sleeves"))},
                    note="D-CORR-0 descriptive: v1c reconciles (max |diff| {:.1e}) and reproduces SQZH Sharpe {:.3f} IS / {:.3f} HO; TRENDX panel BTC/ETH closes = lake (max rel {:.1e}); PIT spot checks {} bad of {}; V0 sleeves sum to V0 (max |diff| {:.1e}).".format(
                        rp["a_v1c"]["reconcile_maxabs"], rp["a_v1c"]["sharpe_is"], rp["a_v1c"]["sharpe_ho"],
                        max(rp["b_panel"]["BTCUSDT"]["max_rel"], rp["b_panel"]["ETHUSDT"]["max_rel"]), rp["c_pit"]["n_bad"], len(rp["c_pit"]["rows"]), rp["d_sleeves"]["sum_vs_V0_maxabs"])))
    # ---------------------------------------------------------------- family p (IS) for BH / Holm
    h7 = r1["horizons"]["7d"]
    P = h7["primary_nw7"]
    p_is = {k: P["llm_in_sample"][k]["p_iut"] for k in ("H-CORR-1", "H-CORR-1b", "H-CORR-1c")}
    p_is["H-CORR-2"] = r2["primary"]["llm_in_sample"]["qlike"]["p_iut"]
    p_is["H-CORR-4"] = r4["segments"]["llm_in_sample"]["stein"]["p_iut"]
    q_bh, q_holm = C.bh(p_is), C.holm(p_is)
    mt = lambda k: {"p_is_registered": p_is[k], "bh_q_block": q_bh[k], "holm_block": q_holm[k], "n_trials_forecast": n_fc,
                    "sidak_at_ledger_n": C.sidak(p_is[k], n_fc)}
    # ---------------------------------------------------------------- CORR-1 family
    mde = {s: C.mde_weeks(h7["target_desc"][s]["n_weeks"]) for s in SEGS}
    for k in ("H-CORR-1", "H-CORR-1b", "H-CORR-1c"):
        vs = {s: P[s][k]["verdict"] for s in SEGS}
        ov = C.overall(vs["llm_in_sample"], vs["clean_holdout"])
        for s in SEGS:
            m = {"verdict_overall": ov, "loss": "MSE on Fisher-z of the next-168h mean pairwise correlation", "n_origins": P[s]["n"],
                 "mean_loss": P[s]["mean_loss"], "dm_nw7": {b: _slim(t) for b, t in P[s][k]["tests"].items()}, "p_iut": P[s][k]["p_iut"],
                 "mde_sd_d": mde[s], "multiple_testing": mt(k)}
            if s == "llm_in_sample":
                rob = {}
                for nm in ("nw14", "monday_nw1", "mae", "mse_corr_scale", "huber"):
                    rob[nm] = {"verdict": h7[nm][s][k]["verdict"], "p_iut": h7[nm][s][k]["p_iut"]}
                rob["per_horizon"] = {h: {"verdict": r1["horizons"][h]["primary_nw7"][s][k]["verdict"], "p_iut": r1["horizons"][h]["primary_nw7"][s][k]["p_iut"],
                                          "mean_loss": r1["horizons"][h]["primary_nw7"][s]["mean_loss"]} for h in ("1d", "3d", "14d")}
                rob["per_year_t_vs"] = {y: {kk: v[kk] for kk in ("dm_harx_ewma", "dm_harx_dcc", "dm_harx_har")} for y, v in h7["per_year"].items()}
                rob["mcs90"] = h7["mcs90"][s]
                m["robustness"] = rob
                m["dcc_fits"] = [{kk: f[kk] for kk in ("year", "a", "b", "converged")} for f in r1["dcc_fits"]]
                m["stationarity"] = {c: {kk: v.get(kk) for kk in ("adf_p", "kpss_p", "fails_both", "transform")} for c, v in r1["stationarity"].items()}
                m["coef_harx_last_is"] = r1["coefs"]["harx_last_is"]
            else:
                m["mcs90"] = h7["mcs90"][s]
                m["robustness"] = {nm: {"verdict": h7[nm][s][k]["verdict"], "p_iut": h7[nm][s][k]["p_iut"]} for nm in ("nw14", "monday_nw1", "mae", "huber")}
            out.append(dict(hid=k, segment=s, verdict=vs[s], metrics=m, note=f"{k} {s} {vs[s]} (overall {ov})"))
    # ---------------------------------------------------------------- CORR-2
    v2 = {s: r2["primary"][s]["qlike"]["verdict"] for s in SEGS}
    ov2 = C.overall(*[v2[s] for s in SEGS])
    for s in SEGS:
        p = r2["primary"][s]
        m = {"verdict_overall": ov2, "loss": "QLIKE of the next-7-day mean cross-sectional variance (TRENDX PIT panel)", "n_origins": p["n"],
             "mean_qlike_har_harx": p["mean_qlike"], "dm_nw7": _slim(p["qlike"]["tests"]["har_disp"]), "mse_log": _slim(p["mse_log"]["tests"]["har_disp"]),
             "mde_sd_d": C.mde_weeks(p["n_weeks"]), "multiple_testing": mt("H-CORR-2"),
             "exploratory_post_hoc_fdp_clip6": {"verdict": r2["exploratory_fdp_clip6"][s]["qlike"]["verdict"], "dm": _slim(r2["exploratory_fdp_clip6"][s]["qlike"]["tests"]["har_disp"]),
                                                "mean_qlike": r2["exploratory_fdp_clip6"][s]["mean_qlike"]},
             "robustness_lake_L": {"verdict": r2["lake_L_arm"][s]["qlike"]["verdict"], "dm": _slim(r2["lake_L_arm"][s]["qlike"]["tests"]["har_disp"]),
                                   "mean_qlike": r2["lake_L_arm"][s]["mean_qlike"]}}
        if s == "llm_in_sample":
            m["stationarity"] = {c: {kk: v.get(kk) for kk in ("adf_p", "kpss_p", "fails_both", "transform")} for c, v in r2["stationarity"].items()}
        out.append(dict(hid="H-CORR-2", segment=s, verdict=v2[s], metrics=m,
                        note=f"H-CORR-2 {s} {v2[s]} (overall {ov2}); registered funding-z has no sd floor (diary mistake): one origin's X forecast collapses; the clipped variant is exploratory only."))
    # ---------------------------------------------------------------- CORR-4
    v4 = {s: r4["segments"][s]["stein"]["verdict"] for s in SEGS}
    ov4 = C.overall(*[v4[s] for s in SEGS])
    for s in SEGS:
        g = r4["segments"][s]
        m = {"verdict_overall": ov4, "loss": "Stein on the next-21-session correlation matrix of the V0 class sleeves", "n_blocks": g["n_blocks"],
             "mean_loss": g["mean_loss"], "dm_nw2": {b: _slim(t) for b, t in g["stein"]["tests"].items()}, "p_iut": g["stein"]["p_iut"],
             "frobenius": {"verdict": g["frobenius"]["verdict"], "p_iut": g["frobenius"]["p_iut"]},
             "six_sleeves": {"verdict": g["six_sleeves"]["verdict"], "p_iut": g["six_sleeves"]["p_iut"]},
             "noint": {b: _slim(t) for b, t in g["noint"]["tests"].items()},
             "g_active_only": {"n": g["g_active_only"]["n"], "dcc": _slim(g["g_active_only"]["dcc"]), "ewma": _slim(g["g_active_only"]["ewma"])},
             "dcc_vs_ewma": _slim(g["dcc_vs_ewma"]), "multiple_testing": mt("H-CORR-4"),
             "mde_sd_d": C.mde_weeks(g["n_blocks"]) if s == "llm_in_sample" else "uninformative (5 blocks)"}
        out.append(dict(hid="H-CORR-4", segment=s, verdict=v4[s], metrics=m, note=f"H-CORR-4 {s} {v4[s]} (overall {ov4}); correlation angle only (COTRISK owns bad weeks)."))
    # ---------------------------------------------------------------- D-CORR-G and H-CORR-6
    out.append(dict(hid="D-CORR-G", segment="pooled", verdict="inconclusive",
                    metrics={"descriptive": True, "gate_open": gate["open"], "h_corr_1_is": gate["h_corr_1_is"]},
                    note=f"D-CORR-G: gate {'OPEN' if gate['open'] else 'CLOSED'} (H-CORR-1 llm_in_sample = {gate['h_corr_1_is']})."))
    if not bk.get("tested"):
        for s in SEGS:
            out.append(dict(hid="H-CORR-6", segment=s, verdict="inconclusive",
                            metrics={"tier3a": False, "tested": False, "reason": bk.get("reason"), "verdict_overall": "inconclusive"},
                            note="H-CORR-6 not tested: D-CORR-G closed."))
    else:
        tv = bk["verdict"]
        for s in SEGS:
            c = bk["cmp"][s]["X_vs_v1c"]
            m = {"tier3a": bool(tv["tier3a"]), "tested": True, "verdict_overall": tv["verdict"], "strict": tv["strict"], "sharpe_route": tv["sharpe_route"],
                 "tail_route": tv["tail_route"], "dSR": c["dSR"], "dSR_ci90": c["dSR_ci90"], "p_sr_le0": c["p_sr_le0"], "dES5": c["dES5"], "dES5_ci90": c["dES5_ci90"],
                 "p_es_ge0": c["p_es_ge0"], "dMDD": c["dMDD"], "sharpe_x": c["x"]["sharpe"], "sharpe_v1c": c["y"]["sharpe"], "corr_x_v1c": c["corr"],
                 "g": bk["g"][s], "ewma_arm_dSR": bk["cmp"][s]["E_vs_v1c"]["dSR"], "x_vs_ewma_arm_dSR": bk["cmp"][s]["X_vs_E"]["dSR"],
                 "x_vs_ewma_arm_p": bk["cmp"][s]["X_vs_E"]["p_sr_le0"], "puni_dSR": bk["cmp"][s]["PUNI_vs_v1c"]["dSR"], "gross_dSR": bk["cmp"][s]["Xgross_vs_v1c"]["dSR"]}
            if s == "llm_in_sample":
                m.update({"prand": bk["prand"], "size_cut": bk["size_cut_is"], "break_even_cost": bk["break_even_cost"], "wf_gate_sensitivity": bk["wf_gate"],
                          "dsr": bk["dsr"], "n_trials_trend_overlay": bk["n_trials_trend_overlay"]})
            out.append(dict(hid="H-CORR-6", segment=s, verdict=tv[s], metrics=m, note=f"H-CORR-6 {s} {tv[s]} (overall {tv['verdict']}, tier3a {tv['tier3a']})"))
    return out


def main(argv=None) -> int:
    from ai_trader.research.hypotheses import record

    rs = rows()
    if argv and "--dry" in argv:
        for r in rs:
            print(r["hid"], r["segment"], r["verdict"], r["note"][:160])
        return 0
    for r in rs:
        record(r["hid"], r["segment"], r["verdict"], r["metrics"], note=r["note"], data=DATA)
    print(len(rs), "rows recorded")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
