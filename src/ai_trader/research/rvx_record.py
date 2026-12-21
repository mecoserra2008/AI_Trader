"""RVX verdicts (registered rules of 10e631d), result rows and report tables.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.rvx_record verdicts | record | tables
"""

from __future__ import annotations

import argparse
import json
import math

from ai_trader.research import rvx_core as K
from ai_trader.research.rvx_run import OUT, RES, save_json

DATA = ("RVX (registered 10e631d): RELX-R2b hourly panel (Bybit 5m hourly RV: VOLTF 5m majors 2022-24, DCX k5 2025+; Binance USD-M "
        "1m hourly RV from the R1 klines; |TFI|, VPIN), universe C members with both venues (84-88 symbols with forecasts), hourly "
        "origins 2022-04 .. 2026-12-18 21:00 UTC, monthly expanding walk-forward purged by the horizon; H-RVX-3 on TRX C 4h bars / "
        "TRB EW 4h construction")
TABLES = OUT.parents[2] / "research" / "reports" / "rvx_tables_2026-12-21.md"


def two_of_three(p_holm: list[float], p_opp_holm: list[float]) -> str:
    if sum(p < 0.05 for p in p_holm) >= 2:
        return "supports"
    if sum(p < 0.05 for p in p_opp_holm) >= 2:
        return "contradicts"
    return "inconclusive"


def verdicts() -> dict:
    ev = json.loads((RES / "eval.json").read_text(encoding="utf-8"))
    h3 = json.loads((RES / "h3.json").read_text(encoding="utf-8"))
    out = {}
    for hid in ("H-RVX-1", "H-RVX-2"):
        v = {sg: two_of_three(ev["holm"][hid][sg]["p_holm"], ev["holm"][hid][sg]["p_opp_holm"]) for sg in ("IS", "HO")}
        v["overall"] = v["HO"]
        out[hid] = v
    out["H-RVX-3"] = h3["verdict"]
    save_json(RES / "verdicts.json", out)
    return out


def _cells(ev: dict, pair: str, sg: str, hid: str) -> dict:
    c = {}
    for i, h in enumerate(K.HORIZONS):
        r = ev["horizons"][str(h)][sg]
        d = r["qlike_dm"][pair]
        a, b = pair.split("_vs_")
        c[f"qlike_{h}h"] = {"est": d["mean"], "z": d["t"], "p": d["p"], "p_holm": ev["holm"][hid][sg]["p_holm"][i],
                            "p_opp": d["p_opp"], "days": d["n"], f"qlike_{a}": r["qlike_daymean"][a], f"qlike_{b}": r["qlike_daymean"][b],
                            "mse_dm_t": r["mse_dm"][pair]["t"], "mcs90": r["mcs"]["included"]}
    return c


def record() -> None:
    from ai_trader.research.hypotheses import record as rec

    V = json.loads((RES / "verdicts.json").read_text(encoding="utf-8"))
    ev = json.loads((RES / "eval.json").read_text(encoding="utf-8"))
    h3 = json.loads((RES / "h3.json").read_text(encoding="utf-8"))
    note_seen = ("forecast comparison, not a trading result; the Binance-ridge vs Bybit-HAR comparison was SEEN in RELX-R2b, so the "
                 "registered verdict rests on HO (IS recorded as seen); Holm m = 3 horizons, >= 2 of 3 rule")
    for hid, pair in (("H-RVX-1", "M0_vs_M2"), ("H-RVX-2", "M0_vs_M1")):
        for seg, key in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
            m = {"overall": V[hid]["overall"], "cells": _cells(ev, pair, key, hid)}
            m["pooled_estimator_check"] = {f"{h}h": {k: ev["horizons"][str(h)][key]["qlike_dm_extra"][k]["t"]
                                                    for k in ("M0_vs_M0p", "M0p_vs_M2", "M0p_vs_M1p")} for h in K.HORIZONS}
            rec(hid, seg, V[hid][key], m, note=note_seen + "; M0 / M1 per-asset 24h forecasts explode for short-history alts (QLIKE "
                "mean dominated by a few rows); vs pooled HAR (M0p) the M2 gain is smaller (see pooled_estimator_check)", data=DATA)
    for seg, key in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        c, s = h3["coverage"][key], h3["sharpe"][key]
        m = {"overall": h3["verdict"]["overall"], "winner": h3["winner"]["winner"],
             "coverage": {nm: {"k": c[nm]["k"], "miss": c[nm]["kupiec"]["miss"], "kupiec_p": c[nm]["kupiec"]["p"],
                               "christoffersen_p": c[nm]["christoffersen"]["p"], "mean_stop": c[nm]["mean_stop"]} for nm in ("M0", "W")},
             "coverage_error_test": c["coverage_error_test"], "rows": c["eval_rows"],
             "sharpe_ann": s["sharpe_ann"], "sharpe_W_minus_M0": s["W_vs_M0"]["diff"], "p_noninf": s["W_vs_M0"]["p_noninf"],
             "noninferior": s["W_vs_M0"]["noninferior"], "bars": s["bars"]}
        rec("H-RVX-3", seg, h3["verdict"][key], m, note=("risk-input test on the TRB EW 4h book (paper, research only); W = M2 (IS 4h QLIKE); "
                                                          "k fitted on the R2a 2-fold scheme; Sharpe margin 0.05 annualised"), data=DATA)
    print("recorded")


def f(x, d=4) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    if abs(x) >= 1e4:
        return f"{x:.2e}"
    return f"{x:.{d}f}"


def pf(p) -> str:
    return "n/a" if p is None else (f"{p:.1e}" if p < 1e-3 else f"{p:.3f}")


def tables() -> str:
    ev = json.loads((RES / "eval.json").read_text(encoding="utf-8"))
    h3 = json.loads((RES / "h3.json").read_text(encoding="utf-8"))
    fits = json.loads((OUT / "fits.json").read_text(encoding="utf-8"))
    L = ["# RVX tables (2026-12-21)", "", "Registered 10e631d. Generated by `ai_trader.research.rvx_record tables` from data/research/rvx/res/.",
         "Daily-averaged losses (UTC day of the origin); DM = HLN-corrected, NW lag 5 days; t > 0 = the second model is better.", ""]
    L += ["## T1. Rows", "", "| h | IS rows | IS days | IS symbols | HO rows | HO days | HO symbols |", "|---|---|---|---|---|---|---|"]
    for h in K.HORIZONS:
        a, b = ev["horizons"][str(h)]["IS"], ev["horizons"][str(h)]["HO"]
        L.append(f"| {h}h | {a['rows']:,} | {a['days']} | {a['symbols']} | {b['rows']:,} | {b['days']} | {b['symbols']} |")
    for lk, title in (("qlike", "QLIKE"), ("mse", "MSE of log RV")):
        L += ["", f"## T2{'a' if lk == 'qlike' else 'b'}. Mean daily {title} by model", "",
              "| h | seg | " + " | ".join(K.MODELS + K.EXTRA) + " |", "|---|---|" + "---|" * 7]
        for h in K.HORIZONS:
            for sg in ("IS", "HO"):
                r = ev["horizons"][str(h)][sg][f"{lk}_daymean"]
                L.append(f"| {h}h | {sg} | " + " | ".join(f(r[k]) for k in K.MODELS + K.EXTRA) + " |")
    L += ["", "## T3. H-RVX-1 / H-RVX-2 decisive cells (QLIKE, one-sided, Holm m = 3 per segment)", "",
          "| hyp | pair | h | IS diff | IS t | IS p | IS Holm p | HO diff | HO t | HO p | HO Holm p | HO MSE t |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for hid, pair in (("H-RVX-1", "M0_vs_M2"), ("H-RVX-2", "M0_vs_M1")):
        for i, h in enumerate(K.HORIZONS):
            a, b = ev["horizons"][str(h)]["IS"]["qlike_dm"][pair], ev["horizons"][str(h)]["HO"]["qlike_dm"][pair]
            L.append(f"| {hid} | {pair.replace('_vs_', ' vs ')} | {h}h | {f(a['mean'])} | {a['t']:+.2f} | {pf(a['p'])} | "
                     f"{pf(ev['holm'][hid]['IS']['p_holm'][i])} | {f(b['mean'])} | {b['t']:+.2f} | {pf(b['p'])} | "
                     f"{pf(ev['holm'][hid]['HO']['p_holm'][i])} | {ev['horizons'][str(h)]['HO']['mse_dm'][pair]['t']:+.2f} |")
    L += ["", "## T4. Pairwise QLIKE DM (t; Holm over 30 cells per segment in brackets)", "",
          "| pair | 1h IS | 1h HO | 4h IS | 4h HO | 24h IS | 24h HO |", "|---|---|---|---|---|---|---|"]
    pairs = [(a, b) for i, a in enumerate(K.MODELS) for b in K.MODELS[i + 1:]]
    for a, b in pairs:
        cells = []
        for h in K.HORIZONS:
            for sg in ("IS", "HO"):
                d = ev["horizons"][str(h)][sg]["qlike_dm"][f"{a}_vs_{b}"]
                hp = ev["pairwise_holm30"][sg][f"{h}h:{a}_vs_{b}"]
                ho = ev["pairwise_holm30_opp"][sg][f"{h}h:{a}_vs_{b}"]
                cells.append(f"{d['t']:+.2f} [{pf(min(hp, ho))}]")
        L.append(f"| {a} vs {b} | " + " | ".join(cells) + " |")
    L += ["", "Robustness (pooled OLS versions of the HAR models; reported, not verdict inputs): QLIKE DM t", "",
          "| pair | 1h IS | 1h HO | 4h IS | 4h HO | 24h IS | 24h HO |", "|---|---|---|---|---|---|---|"]
    for k in ("M0_vs_M0p", "M1_vs_M1p", "M0p_vs_M1p", "M0p_vs_M2"):
        L.append(f"| {k.replace('_vs_', ' vs ')} | " + " | ".join(f"{ev['horizons'][str(h)][sg]['qlike_dm_extra'][k]['t']:+.2f} "
                                                                   f"(p {pf(ev['horizons'][str(h)][sg]['qlike_dm_extra'][k]['p'])})"
                                                                   for h in K.HORIZONS for sg in ("IS", "HO")) + " |")
    L += ["", "## T5. Model confidence set (90 %, QLIKE, M0..M4)", "", "| h | seg | MCS | MCS p-values | MCS incl. M0p / M1p |", "|---|---|---|---|---|"]
    for h in K.HORIZONS:
        for sg in ("IS", "HO"):
            r = ev["horizons"][str(h)][sg]
            L.append(f"| {h}h | {sg} | {{{', '.join(r['mcs']['included'])}}} | " + ", ".join(f"{k} {v:.3f}" for k, v in r["mcs"]["pvalues"].items())
                     + f" | {{{', '.join(r['mcs_with_pooled_har']['included'])}}} |")
    L += ["", "## T6. Tier breakdown (descriptive): mean QLIKE (row mean) and DM t", "",
          "| h | seg | tier | rows | symbols | M0 | M1 | M2 | M3 | M4 | DM t M0 vs M2 | DM t M0 vs M1 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for h in K.HORIZONS:
        for sg in ("IS", "HO"):
            for g, r in ev["horizons"][str(h)][sg]["tiers"].items():
                q = r["qlike_mean"]
                L.append(f"| {h}h | {sg} | {g} | {r['rows']:,} | {r['symbols']} | " + " | ".join(f(q[k]) for k in K.MODELS)
                         + f" | {r['dm_M0_vs_M2']['t']:+.2f} | {r['dm_M0_vs_M1']['t']:+.2f} |")
    L += ["", "## T7. H-RVX-3: stop coverage (k x sigma_hat, nominal 90 %)", "",
          (f"Winner on IS 4h QLIKE: {h3['winner']['winner']} (day-mean M0 {f(h3['winner']['is_qlike_daymean']['M0'])}, M2 "
          f"{f(h3['winner']['is_qlike_daymean']['M2'])}; row mean agrees: {h3['winner']['row_mean_agrees']}). Book pairs: {h3['pairs']}. "
          f"Reconciliation of the unrestricted TRX-sigma EW book with TRB books_4h 'ew': max |diff| {h3['reconcile_vs_trb_ew']['max_abs_diff']:.1e}, "
          f"corr {h3['reconcile_vs_trb_ew']['corr']:.6f}."), "",
          "| cell | sigma | fit rows | eval rows | k | miss rate | Kupiec LR (p) | Christoffersen LR (p) | P(miss after miss) | mean stop (log) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for sg in ("IS", "HO"):
        c = h3["coverage"][sg]
        for nm in ("M0", "W"):
            x = c[nm]
            L.append(f"| {sg} | {nm} | {c['fit_rows']:,} | {c['eval_rows']:,} | {x['k']:.3f} | {x['kupiec']['miss']:.4f} | "
                     f"{x['kupiec']['lr']:.2f} ({pf(x['kupiec']['p'])}) | {x['christoffersen']['lr']:.2f} ({pf(x['christoffersen']['p'])}) | "
                     f"{x['christoffersen']['p_miss_after_miss']:.3f} | {x['mean_stop']:.4f} |")
        t = c["coverage_error_test"]
        L.append(f"| {sg} | D = abs(miss M0 - 0.1) - abs(miss W - 0.1) | | | | {t['D']:+.4f} | p {pf(t['p'])} (opp {pf(t['p_opp'])}) | "
                 f"90 % CI [{t['ci90'][0]:+.4f}, {t['ci90'][1]:+.4f}] | {t['days']} days | |")
    L += ["", "## T8. H-RVX-3: TRB EW 4h book net Sharpe (bar level, annualised)", "",
          "| seg | bars | mean active pairs | TRX sigma | M0 | W | W - M0 (90 % CI) | P(diff <= -0.05) | non-inferior | overlay M0 | overlay W | overlay W - M0 (90 % CI) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for sg in ("IS", "HO"):
        s = h3["sharpe"][sg]
        w, o = s["W_vs_M0"], s["overlay"]
        L.append(f"| {sg} | {s['bars']:,} | {s['mean_active']:.1f} | {s['sharpe_ann']['trx']:.3f} | {s['sharpe_ann']['M0']:.3f} | {s['sharpe_ann']['W']:.3f} | "
                 f"{w['diff']:+.3f} [{w['ci90'][0]:+.3f}, {w['ci90'][1]:+.3f}] | {pf(w['p_noninf'])} | {w['noninferior']} | "
                 f"{o['sharpe_ann']['M0']:.3f} | {o['sharpe_ann']['W']:.3f} | {o['W_vs_M0']['diff']:+.3f} [{o['W_vs_M0']['ci90'][0]:+.3f}, {o['W_vs_M0']['ci90'][1]:+.3f}] |")
    L += ["", "## T9. Ridge penalties chosen per refit (M2 / M3 / M4, share of refits by alpha)", "", "| h | model | " +
          " | ".join(str(a) for a in K.ALPHAS) + " |", "|---|---|" + "---|" * len(K.ALPHAS)]
    for h in K.HORIZONS:
        for nm in ("M2", "M3", "M4"):
            al = list(fits["alphas"][str(h)][nm].values())
            L.append(f"| {h}h | {nm} | " + " | ".join(f"{sum(1 for x in al if x == a) / len(al):.2f}" for a in K.ALPHAS) + " |")
    txt = "\n".join(L) + "\n"
    TABLES.write_text(txt, encoding="utf-8")
    return txt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["verdicts", "record", "tables"])
    a = ap.parse_args()
    if a.cmd == "verdicts":
        print(json.dumps(verdicts(), indent=1))
    elif a.cmd == "record":
        record()
    else:
        print(tables()[:3000])


if __name__ == "__main__":
    main()
