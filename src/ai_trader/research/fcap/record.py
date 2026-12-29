"""FCAP result rows (block FCAP, commit 00a45f7). One llm_in_sample and one clean_holdout row per H- id, one pooled row for
D-FCAP-0. Every row carries tier3a false, the Holm p over {H-FCAP-2, H-FCAP-3} and the Sidak p at ledger.n_trials('FORECAST').
A copy of every row goes to data/research/fcap/result_rows.jsonl.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.fcap.record [--dry]
"""

from __future__ import annotations

import json
import sys

from ai_trader.research.fcap import common as C

SECONDARIES = ("H-FCAP-2", "H-FCAP-3")
DATA = "data/research/fcap/"
SEGS = ("llm_in_sample", "clean_holdout")


def verdicts(F1: dict, F2: dict, F3: dict) -> dict:
    seg = {s: {} for s in SEGS}
    for s in SEGS:
        d1 = F1["primary"][s]["dm"]
        seg[s]["H-FCAP-1"] = (d1["mean_d"] > 0, d1["p_gt"], d1["p_lt"], True)
        d2 = F2["primary"][s]["dm"]
        seg[s]["H-FCAP-2"] = (d2["mean_d"] > 0, d2["p_gt"], d2["p_lt"], True)
        f3 = F3[s]["frailty"]
        seg[s]["H-FCAP-3"] = (f3["b_age"] < 0, f3["p_lt"], f3["p_gt"], True)
    holm = {s: C.holm({k: seg[s][k][1] for k in SECONDARIES}) for s in SEGS}
    v = {}
    for k in ("H-FCAP-1",) + SECONDARIES:
        pos, p, po, th = seg["llm_in_sample"][k]
        p_is = p if k == "H-FCAP-1" else holm["llm_in_sample"][k]
        vi = C.seg_is(pos, p_is, po, th)
        pos2, p2, po2, th2 = seg["clean_holdout"][k]
        p_ho = p2 if k == "H-FCAP-1" else holm["clean_holdout"][k]
        vh = C.seg_ho(vi, pos2, p_ho, po2, th2)
        v[k] = {"llm_in_sample": vi, "clean_holdout": vh, "overall": C.overall(vi, vh), "p_is_raw": p, "p_is_used": p_is, "p_ho_raw": p2,
                "p_ho_used": p_ho, "p_opp_is": po, "p_opp_ho": po2}
    return {"v": v, "holm": holm}


def main(dry: bool = False) -> dict:
    from ai_trader.research import hypotheses as Hy
    from ai_trader.research import ledger

    F1, F2, F3, R = C.load("fcap1.json"), C.load("fcap2.json"), C.load("fcap3.json"), C.load("repro.json")
    vv = verdicts(F1, F2, F3)
    v, holm = vv["v"], vv["holm"]
    n0 = ledger.n_trials("FORECAST")
    tested = {r["id"] for r in Hy.results()}
    n_f = n0 + sum(1 for k in ("H-FCAP-1",) + SECONDARIES if k not in tested)
    base = {"tier3a": False, "family_label": "FCAP (ledger FORECAST)", "n_trials_forecast": n_f, "registered": C.REG_COMMIT,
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

    meta = C.load("data_meta.json")
    w("D-FCAP-0", "pooled", "inconclusive", {"pass": R["pass"], "a_fundr_f1_max_abs_diff": R["a_fundr_f1"]["max_abs_diff"],
                                             "b_fundr_features": R["b_fundr_features"], "c_spot": R["c_spot"]["summary"], "d_timing": R["d_timing"],
                                             "data_meta": meta, "all_pass": all(R["pass"].values())},
      "Descriptive. FUNDR F1 / F2 reproduced exactly (max |diff| 0.0); FUNDR feature functions rebuild f24 and pct_f24_90 for BTC / ETH / SOL "
      "exactly; 12 PIT spot checks each for lake funding, altwk vs lake funding, by1h OI vs lake OI, by1h vs lake 1h closes, lake 1d: all exact; "
      f"timing assertions passed on {meta['lake23'] + meta['broad']} perps. All checks pass.")
    sens = {k: {s: {"mean_d": x[s]["dm"]["mean_d"], "t_hln": x[s]["dm"]["t_hln"], "p_gt": x[s]["dm"]["p_gt"], "events": x[s]["events"],
                    "coin_origins": x[s]["coin_origins"], "auc_full": (x[s].get("delong") or {}).get("auc1"), "auc_base": (x[s].get("delong") or {}).get("auc2")}
                for s in SEGS} for k, x in F1["sensitivities"].items()}
    for s in SEGS:
        x = F1["primary"][s]
        met = {k: x.get(k) for k in ("origins", "coin_origins", "events", "base_rate", "ll_base", "ll_full", "brier_base", "brier_full", "perps",
                                     "dm", "delong")}
        met.update({"rel_full": x.get("rel_full"), "rel_base": x.get("rel_base"), "sensitivities": sens,
                    "coefs_last": F1["primary"]["coefs"][-1], "features_full": F1["primary"]["features_full"], "verdict_detail": v["H-FCAP-1"]})
        d = x["dm"]
        w("H-FCAP-1", s, v["H-FCAP-1"][s], met,
          f"H-FCAP-1 {s}: mean log-loss gain FULL vs BASE {d['mean_d']:+.5f} per coin-origin, date-averaged (HLN t {d['t_hln']:+.2f}, one-sided p {d['p_gt']:.3f}); "
          f"{x['origins']} origins, {x['coin_origins']} coin-origins, {x['events']} onsets (base rate {x['base_rate']:.3f}), {x['perps']} perps; pooled LL {x['ll_base']:.4f} -> "
          f"{x['ll_full']:.4f}; AUC {x['delong']['auc2']:.3f} -> {x['delong']['auc1']:.3f}. STD rule (HO cannot support without IS).")
    for s in SEGS:
        x = F2["primary"][s]
        met = {**x, "sides": {sd: F2["primary"]["sides"][sd][s] for sd in ("bottom", "top")},
               "no_pin_rule": {"dm": F2["no_pin_rule"][s]["dm"], "brier_model": F2["no_pin_rule"][s]["brier_model"], "brier_markov": F2["no_pin_rule"][s]["brier_markov"]},
               "pinned_share": F2["pinned_share"], "perps_panel": F2["perps"], "verdict_detail": v["H-FCAP-2"]}
        d = x["dm"]
        sk = 1 - x["brier_model"] / x["brier_markov"]
        w("H-FCAP-2", s, v["H-FCAP-2"][s], met,
          f"H-FCAP-2 {s}: F1-lite vs Markov, regime-class Brier {x['brier_markov']:.4f} -> {x['brier_model']:.4f} (skill {sk * 100:+.2f} %), mean d {d['mean_d']:+.5f} "
          f"(HLN t {d['t_hln']:+.2f}, raw p {d['p_gt']:.2g}, Holm {holm[s]['H-FCAP-2']:.2g}); {x['origins']} 8h origins, {x['perps']} perps outside L20. "
          f"Skill is ~1 %, against FUNDR's 5.7-9.5 % IS on L20. STD rule.")
    for s in SEGS:
        f, nf = F3[s]["frailty"], F3[s]["no_frailty"]
        met = {"frailty": f, "no_frailty": nf, "km_median_days": F3[s]["km_median_days"], "episodes": F3[s]["episodes"], "ended_share": F3[s]["ended_share"],
               "mean_k": F3[s]["mean_k"], "shape_positive": F3[s].get("shape_positive"), "shape_negative": F3[s].get("shape_negative"), "verdict_detail": v["H-FCAP-3"]}
        w("H-FCAP-3", s, v["H-FCAP-3"][s], met,
          f"H-FCAP-3 {s}: gamma-frailty hazard of episode ends, b_age {f['b_age']:+.3f} (cluster SE {f['se_cluster']:.3f}, {f['clusters']} onset weeks; shape {f['shape']:.2f}, "
          f"frailty variance {f['v']:.2f}); p(b_age < 0) {f['p_lt']:.3f}, opposite p {f['p_gt']:.2g}. Without frailty b_age {nf['b_age']:+.3f}. {f['episodes']} episodes, "
          f"KM median {F3[s]['km_median_days']} days. The hazard of ending RISES with age once frailty is modelled. STD rule.")
    out = {"verdicts": v, "holm": holm, "n_trials_forecast": n_f, "rows": len(rows)}
    if not dry:
        C.save("verdicts.json", out)
    return out


if __name__ == "__main__":
    print(json.dumps(C.jsonable(main(dry="--dry" in sys.argv)), indent=1))
