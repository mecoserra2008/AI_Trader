"""TAILX result rows (block TAILX, commit 246a2f1). One llm_in_sample and one clean_holdout row per H- id, one pooled row for
D-TAILX-0. Every row carries tier3a false, the Holm p over {H-TAILX-3, H-TAILX-4}, the Sidak p and the DSR at
ledger.n_trials('FORECAST'). A copy of every row goes to data/research/tailx/result_rows.jsonl.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.tailx.record [--dry]
"""

from __future__ import annotations

import json
import sys

from ai_trader.research.tailx import common as C

SECONDARIES = ("H-TAILX-3", "H-TAILX-4")
DATA = "data/research/tailx/"
SEGS = ("llm_in_sample", "clean_holdout")


def verdicts(M: dict) -> dict:
    seg = {s: {} for s in SEGS}
    for s in SEGS:
        p = M["primary"]["seg"][s]
        seg[s]["H-TAILX-1"] = (p["mean_d"] > 0, p["p_gt"], p["p_lt"], True)
        b = M["tailx3"]["partB"]["seg"][s]
        thr3 = (M["tailx3"]["partA_IS_halves"]["rho"] or -1) >= 0.5 if s == "llm_in_sample" else True
        seg[s]["H-TAILX-3"] = (b["mean_d"] > 0, b["p_gt"], b["p_lt"], thr3)
        u = M["tailx4"]["seg"][s]
        thr4 = (M["tailx4"]["spearman_IS_halves"]["rho"] or -1) >= 0.3 if s == "llm_in_sample" else True
        seg[s]["H-TAILX-4"] = (u["mean_d"] > 0, u["p_gt"], u["p_lt"], thr4)
    holm = {s: C.holm({k: seg[s][k][1] for k in SECONDARIES}) for s in SEGS}
    v = {}
    for k in ("H-TAILX-1",) + SECONDARIES:
        pos, p, po, th = seg["llm_in_sample"][k]
        p_is = p if k == "H-TAILX-1" else holm["llm_in_sample"][k]
        vi = C.seg_is(pos, p_is, po, th)
        pos2, p2, po2, th2 = seg["clean_holdout"][k]
        p_ho = p2 if k == "H-TAILX-1" else holm["clean_holdout"][k]
        vh = C.seg_ho(vi, pos2, p_ho, po2, th2)
        v[k] = {"llm_in_sample": vi, "clean_holdout": vh, "overall": C.overall(vi, vh), "p_is_raw": p, "p_is_used": p_is, "p_ho_raw": p2,
                "p_ho_used": p_ho, "p_opp_is": po, "p_opp_ho": po2, "threshold_is": th}
    return {"v": v, "holm": holm}


def main(dry: bool = False) -> dict:
    from ai_trader.research import hypotheses as Hy
    from ai_trader.research import ledger

    M = C.load("model.json")
    R = C.load("repro.json")
    vv = verdicts(M)
    v, holm = vv["v"], vv["holm"]
    n0 = ledger.n_trials("FORECAST")
    tested = {r["id"] for r in Hy.results()}
    n_f = n0 + sum(1 for k in ("H-TAILX-1",) + SECONDARIES if k not in tested)
    # DSR of the primary's IS loss-difference series, SR0 from the block's IS variants (primary + S1-S5)
    var_keys = ("primary", "S1_4h", "S2_by1h", "S3_trendx_daily", "S4_lag30", "S5_3sigma", "S5_5sigma")
    srs = [M[k]["seg"]["llm_in_sample"]["sr_per_obs"] for k in var_keys if M.get(k) and M[k]["seg"]["llm_in_sample"].get("sr_per_obs") is not None]
    pis = M["primary"]["seg"]["llm_in_sample"]
    dsr = C.dsr(pis["sr_per_obs"], pis["n_origins"], srs, n_f)
    base = {"tier3a": False, "family_label": "TAILX (ledger FORECAST)", "n_trials_forecast": n_f, "registered": C.REG_COMMIT,
            "holm_is": holm["llm_in_sample"], "holm_ho": holm["clean_holdout"]}
    rows = []

    def w(hid, segname, verdict, met, note):
        pr = v.get(hid, {}).get("p_is_raw" if segname == "llm_in_sample" else "p_ho_raw")
        met = {**base, **met, "sidak_p": C.sidak(pr, n_f)}
        if dry:
            rows.append({"id": hid, "segment": segname, "verdict": verdict, "note": note})
            return
        row = Hy.record(hid, segname, verdict, C.jsonable(met), note=note, data=DATA)
        with C.out("result_rows.jsonl").open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row, default=float) + "\n")
        rows.append(row)

    sm = R["summary"]
    w("D-TAILX-0", "pooled", "inconclusive", {"summary": sm, "timing": R["c_timing"], "all_pass": all(x["pass"] for x in sm.values())},
      "Descriptive. House robust_bc sigma path equals risk.sigma.sigma_risk(spec robust_bc) at 12 1h and 6 4h points (max |rel diff| 0.0, after fixing "
      "an off-by-one comparison in the check itself; diary mistake entry). 12 PIT spot checks each: lake 1h, lake 4h vs read_asof at known_ts, trendx daily "
      "vs lake 1d, by1h vs lake 1h: all exact. Origin builder timing assertion passed on every coin-origin of the four panels. All checks pass.")
    sens = {k: {s: {kk: M[k]["seg"][s].get(kk) for kk in ("mean_d", "t_hln", "p_gt", "n_origins", "coin_origins", "obs", "exp_base", "exp_full")} for s in SEGS}
            for k in var_keys[1:] if M.get(k)}
    for s in SEGS:
        x = M["primary"]["seg"][s]
        met = {k: x.get(k) for k in ("n", "mean_d", "sd_d", "se", "t", "t_hln", "p_gt", "p_lt", "n_origins", "coin_origins", "coins", "obs",
                                     "exp_base", "exp_full", "mean_logS_base", "mean_logS_full", "calibration_full")}
        met.update({"clark_west_mse": M["primary"]["cw"][s], "coins_last_origin": x.get("coins_last_origin"), "sensitivities": sens,
                    "refits": [{kk: r[kk] for kk in ("R", "nu", "s", "p0", "n_train")} | {"b": r["full"]["b"][0], "a_full": r["full"]["a"], "a_base": r["base"]["a"]}
                               for r in M["primary"]["refits"]], "dsr": dsr if s == "llm_in_sample" else None, "dsr_variant_srs": srs,
                    "verdict_detail": v["H-TAILX-1"]})
        w("H-TAILX-1", s, v["H-TAILX-1"][s], met,
          f"H-TAILX-1 {s}: mean log-score gain FULL vs BASE {x['mean_d']:+.4f} per coin-origin (HLN t {x['t_hln']:+.2f}, one-sided p {x['p_gt']:.2g}), "
          f"{x['n_origins']} origins, {x['coin_origins']} coin-origins, {x['obs']:.0f} exceedances vs {x['exp_base']:.0f} expected (BASE) / {x['exp_full']:.0f} (FULL). "
          f"Slope b 0.37-0.62 across refits. 4h stop unit (S1) null: {sens['S1_4h'][s]['mean_d']:+.4f} (t {sens['S1_4h'][s]['t_hln']:+.2f}). STD rule.")
    for s in SEGS:
        b = M["tailx3"]["partB"]["seg"][s]
        a = M["tailx3"]["partA_IS_halves"] if s == "llm_in_sample" else M["tailx3"]["partA_IS_vs_HO"]
        met = {"partB": b, "partA": {k: a.get(k) for k in ("n", "rho", "ci90", "p_rho_gt0", "coins", "a", "b")}, "c_by_refit": M["tailx3"]["partB"]["c"],
               "verdict_detail": v["H-TAILX-3"]}
        w("H-TAILX-3", s, v["H-TAILX-3"][s], met,
          f"H-TAILX-3 {s}: joint 4-sigma hours of the C6 coins, FULL vs calibrated t-copula BASE: mean d {b['mean_d']:+.4f} (HLN t {b['t_hln']:+.2f}, raw p {b['p_gt']:.3f}, "
          f"Holm {holm[s]['H-TAILX-3']:.3f}); J observed {b['J_obs']:.0f} vs raw copula {b['E_copula_raw']:.0f}. Part A Spearman of BTC co-exceedance shares "
          f"{a['rho']:+.2f} (n {a['n']}; threshold 0.5 applies to IS only). STD rule.")
    for s in SEGS:
        u = M["tailx4"]["seg"][s]
        a = M["tailx4"]["spearman_IS_halves"] if s == "llm_in_sample" else M["tailx4"]["spearman_IS_vs_HO"]
        met = {**u, "spearman": {k: a.get(k) for k in ("n", "rho", "ci90", "p_rho_gt0", "coins", "a", "b")}, "pi": M["tailx4"]["pi"], "verdict_detail": v["H-TAILX-4"]}
        w("H-TAILX-4", s, v["H-TAILX-4"][s], met,
          f"H-TAILX-4 {s}: shrunk own up-share vs pooled share, mean binomial log-score gain {u['mean_d']:+.4f} (HLN t {u['t_hln']:+.2f}, p_gt {u['p_gt']:.3f}, "
          f"p_lt {u['p_lt']:.4f}; Holm {holm[s]['H-TAILX-4']:.3f}); pooled up-share {u['up_share']:.3f}; Spearman {a['rho']:+.2f} (n {a['n']}; threshold 0.3 IS only). "
          f"The own up-share loses to the pooled share. STD rule.")
    out = {"verdicts": v, "holm": holm, "n_trials_forecast": n_f, "dsr_primary_is": dsr, "rows": len(rows)}
    if not dry:
        C.save("verdicts.json", out)
    return out


if __name__ == "__main__":
    print(json.dumps(C.jsonable(main(dry="--dry" in sys.argv)), indent=1))
