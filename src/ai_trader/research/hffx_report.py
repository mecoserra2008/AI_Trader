"""HFFX report: research/reports/hffx_2026-12-20.md from the JSON outputs of hffx_f0 / hffx_p1 / hffx_p2 / hffx_f4.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.hffx_report
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from ai_trader.research import hffx_data as HD

REPORT = HD.ROOT / "research" / "reports" / "hffx_2026-12-20.md"


def _j(p: Path) -> dict | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def f(x, nd: int = 2) -> str:
    if x is None:
        return "-"
    try:
        if isinstance(x, bool):
            return "yes" if x else "no"
        if isinstance(x, (int,)) and not isinstance(x, bool):
            return f"{x:,}"
        if not math.isfinite(float(x)):
            return "n/a"
        return f"{float(x):+.{nd}f}" if abs(float(x)) < 1e4 else f"{float(x):.3g}"
    except (TypeError, ValueError):
        return str(x)


def table(head: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c).replace("|", " / ") for c in r) + " |" for r in rows]
    return "\n".join(out)


def build() -> str:
    O = HD.OUT
    t0, mb = _j(O / "f0" / "ticks.json"), _j(O / "f0" / "minbar.json")
    f1, f2, f3, h5 = (_j(O / "p1" / f"{k}.json") for k in ("f1", "f2", "f3", "h5"))
    p2, fc, f4, h12 = _j(O / "p2" / "f2.json"), _j(O / "p2" / "fillcheck.json"), _j(O / "p2" / "f4.json"), _j(O / "p2" / "h12.json")
    L = []
    L.append("# HFFX: the 2025 HF-finance coursework ideas, tested (2026-12-20)\n")
    L.append("Source: the user's own coursework (Aarhus, 2025-09-15; not committed). Plan: `research/plans/2026-12-20_hffx_framework.md`. "
             "Registration: `research/hypotheses.yaml` block HFFX (commit d568adb, before any statistic), including a dated block of "
             "operational clarifications. The 'std' reading for the P2 strategy tests was logged in the diary before any P1/P2 "
             "statistic. Research only: no orders. Splits: llm_in_sample < 2026-07-01 <= clean_holdout. NAS100, SPX500, XAUUSD and US500 "
             "CFD bars end before the cutoff, so they are in-sample only.\n")
    # ---------------------------------------------------------------- summary
    rows = []

    def add(h, title, is_v, ho_v, key):
        rows.append([h, title, is_v, ho_v, key])
    if t0:
        add("H-HFFX-0", "tick anti-persistence = bounce", t0["verdict"], "not run (no holdout ticks)",
            f"{t0['k']}/{t0['n']} symbols meet the 80 % rule, CP95 [{t0['cp95'][0]:.2f}, {t0['cp95'][1]:.2f}]")
    if f1:
        add("H-HFFX-1", "DFA H forecasts next-window autocorrelation", f1["verdict_is"], f1["verdict_ho"],
            f"0 of {f1['n_cells']} cells pass Holm; H worse than trailing rho1 in {f1['n_worse_than_rho_is']} of {f1['n_cells']}")
    add("H-HFFX-2", "Hurst-gated trend / MR rules net > 0", "not run (gate)", "not run (gate)", "H-HFFX-1 contradicted")
    if f2:
        add("H-HFFX-3", "within-window VR < 1 at session opens", f2["verdict_is"], f2["verdict_ho"],
            f"{f2['n_pass_is']} of {f2['n_units']} market x session units pass Holm (VR > 1 significant in {f2['n_contra_is']})")
    if p2:
        a = p2["agg_is"]
        add("H-HFFX-4", "sigma-scaled session-open grid net > 0", p2["verdict_is"], p2["verdict_ho"],
            f"{p2['n_is_pass']} of {p2['n_cells']} cells pass; pooled IS R/session {p2['pooled_is']['mean']:+.3f} (t {p2['pooled_is']['t']:+.1f}), "
            f"gross {a['gross_bp']:+.1f} bp, cost {a['cost_bp']:.1f} bp, net {a['net_bp']:+.1f} bp per session")
    if h5:
        k = "fixed 14:30 UTC (paper) | IS 2024-08-01..2025-05-01"
        k2 = "DST-correct 09:30 NY | IS 2024-08-01..2025-05-01"
        add("H-HFFX-5", "reproduction of the paper's grid (descriptive)", "descriptive", "-",
            f"paper clock: {h5[k]['trades']} trades, PF {h5[k]['pf']:.2f} (paper 42, 1.72); DST-correct: {h5[k2]['trades']} trades, PF {h5[k2]['pf']:.2f}")
    if f3:
        add("H-HFFX-6", "extension fade beats break-even hit rate (ADX > 45)", f3["verdict_is"], f3["verdict_ho"],
            f"0 of {f3['n_cells']} cells pass; below break-even (Holm) in {f3['n_below']}; hit {f3['pooled']['is']['hit']:.3f} vs 0.60 cost-free "
            f"break-even (median cell cost-adjusted break-even "
            f"{sorted(c['is']['be'] for c in f3['cells'].values() if 'is' in c)[len([c for c in f3['cells'].values() if 'is' in c]) // 2]:.2f})")
    add("H-HFFX-7", "extension fade net > 0", "not run (gate)", "not run (gate)", "H-HFFX-6 contradicted")
    add("H-HFFX-8", "SmartGrid + fade hybrid beats both", "not run (gate)", "not run (gate)", "H-HFFX-6 contradicted")
    if f4:
        h9, h10 = f4["h9"], f4["h10"]
        add("H-HFFX-9", "pooled Markov chain beats the marginal", h9["verdict_is"], h9["verdict_ho"],
            f"{h9['n_pass_is']} of {h9['n_cells']} cells pass Holm IS; holdout DM p < 0.05 in {h9['ho_p05']} of {h9['ho_cells']}")
        add("H-HFFX-10", "day-of-week matrices do not beat pooled", h10["verdict_is"], h10["verdict_ho"],
            f"DOW better (DM p < 0.05) in {h10['dow_better_is']} of {len(h10['cells'])} 1d cells IS, {h10['dow_better_ho']} holdout")
        if "h11" in f4:
            h = f4["h11"]
            a = h["agg_is"]
            add("H-HFFX-11", "Markov-state rules net > 0", h["verdict_is"], h["verdict_ho"],
                f"{h['n_is_pass']} of {h['n_cells']} cells pass; pooled IS R/trade {h['pooled_is']['mean']:+.3f} (t {h['pooled_is']['t']:+.1f}), gross "
                f"{a['gross_bp']:+.1f} bp, cost {a['cost_bp']:.1f} bp, net {a['net_bp']:+.1f} bp")
    if h12:
        for name, v in h12.items():
            add("H-HFFX-12", f"scale invariance, {name}", v["verdict"], "-", f"Q {v['q']['Q']:.1f}, p {v['q']['p']:.3g}, I2 {v['q']['I2']:.2f}")
    L.append("## Verdicts\n")
    L.append(table(["id", "claim", "llm_in_sample", "clean_holdout", "key numbers"], rows))
    L.append("\nGates fired (registered: P2 runs only if the family's P1 test is not contradicted): F1 (H-HFFX-1 contradicts) -> "
             "H-HFFX-2 not run; F3 (H-HFFX-6 contradicts) -> H-HFFX-7, -8 not run; F2 (H-HFFX-3 inconclusive) -> H-HFFX-4 run on the 43 "
             "market x session x L cells with in-sample VR < 1; F4 (H-HFFX-9 has no contradiction clause) -> H-HFFX-11 run on cells "
             "where the chain did not lose to both comparators. H-HFFX-12 ran for F2 and F4 only.\n")
    # ---------------------------------------------------------------- F0
    if t0:
        L.append("## F0: microstructure (H-HFFX-0) and the minimum bar\n")
        L.append("BlackBull cache ticks are bid / ask quote updates only (no trade prints), so 'trade/bid' = the bid quote; bid-ask bounce "
                 "in the usual sense needs trade prices alternating between bid and ask, so this is a weaker version of the test. "
                 "Per day, on the tick clock; medians over <= 30 evenly spaced days.\n")
        r = []
        for s, v in t0["symbols"].items():
            m = v["median"]
            r.append([s, v["days"], f"{m['vr2_bid']:.3f}", f"{m['vr2_mid']:.3f}", f"{m['h_bid']:.3f}", f"{m['h_mid']:.3f}",
                      f(v["shrink_vr"]), f(v["shrink_h"]), f"[{v['ci_vr'][0]:+.2f}, {v['ci_vr'][1]:+.2f}]", f(v["meets"])])
        L.append(table(["symbol", "days", "VR(2) bid", "VR(2) mid", "H bid", "H mid", "shrink VR", "shrink H", "CI shrink VR", "meets"], r))
        L.append("\nThe paper's tick Hurst of 0.007 on XAG/USD is not reproduced on any instrument: DFA-1 over scales 4 .. n/4 ticks gives "
                 "H 0.48-0.52 on indices, gold and the dollar majors and 0.38-0.45 on the CHF / JPY crosses. VR(2) of bid quotes is below 1 "
                 "for the FX majors and crosses; mid-quotes remove 25-75 % of it on majors (not >= 80 %), and the crosses keep most of it "
                 "(quote staleness and price discreteness, not bounce). Indices and gold show no tick anti-persistence on bid quotes at all.\n")
        sig = []
        for s, v in t0["symbols"].items():
            m5 = v["signature"]["mid"]["5m"]
            sig.append([s] + [f"{v['signature']['mid'][k] / m5:.2f}" for k in ("tick", "1s", "5s", "15s", "1m")] +
                       [f"{v['tsrv']['mid'] / m5:.2f}" if m5 else "-", f"{v['preavg']['mid'] / m5:.2f}" if m5 else "-"])
        L.append("Mid-quote signature plot (RV(delta) / RV(5m), daily medians), TSRV and pre-averaged RV on the same scale:\n")
        L.append(table(["symbol", "tick", "1s", "5s", "15s", "1m", "TSRV", "pre-avg"], sig))
        if mb:
            cnt = {}
            for v in mb.values():
                cnt.setdefault(v["cls"], {}).setdefault(v["min_bar"], 0)
                cnt[v["cls"]][v["min_bar"]] += 1
            L.append("\nMinimum usable bar (smallest of 1m / 5m / 15m / 1h with RV within 10 % of the 15m-1h plateau, in-sample days); "
                     "cells below it were dropped from every family:\n")
            L.append(table(["class", "min bar counts"], [[k, ", ".join(f"{b}: {n}" for b, n in sorted(v.items(), key=lambda x: HD.TF_MS[x[0]]))]
                                                         for k, v in cnt.items()]))
    # ---------------------------------------------------------------- F1
    if f1:
        L.append("\n## F1: Hurst regime switch (H-HFFX-1; H-HFFX-2 gated off)\n")
        L.append("Origins every W/4 bars; targets = sign of rho1 and VR(4) over the next W/4 returns. Cell p = the largest of the four "
                 "one-sided DM p-values (H vs intercept-only and vs trailing rho1, for the logit log score and the OLS MSE); Holm within class.\n")
        r = []
        for cls, v in f1["per_class"].items():
            r.append([cls, v["cells"], v["pass"], v["worse_than_rho"], v["verdict"]])
        L.append(table(["class", "cells", "pass Holm", "H worse than trailing rho1", "class verdict"], r))
        r = []
        for k, v in sorted(f1["cells"].items()):
            i = v["is"]
            r.append([k, i["n"], f(i["logit_vs_0"]["t"]), f(i["logit_vs_R"]["t"]), f(i["ols_vs_0"]["t"]), f(i["ols_vs_R"]["t"]),
                      f(i.get("p_holm"), 3), f(v["ho"]["logit_vs_R"]["t"]) if "ho" in v else "-"])
        L.append("\nPer cell (DM t; positive = H better):\n")
        L.append(table(["class|TF|W", "IS n", "logit vs 0", "logit vs rho", "OLS vs 0", "OLS vs rho", "p Holm", "HO logit vs rho"], r))
        L.append("\nThe rolling DFA exponent carries no forecast information about the next window's autocorrelation that plain trailing "
                 "autocorrelation does not already carry; in most cells it is worse. The paper's rules are therefore not run (gate). The "
                 "plan's structural objections stand regardless: DFA on 100 points has SE ~0.1 and the paper's TP = 3 ATR (H - 0.5)^2 is "
                 "below the round-trip cost at any plausible H.\n")
    # ---------------------------------------------------------------- F2
    if f2:
        L.append("## F2: session-open grid (H-HFFX-3, -4, -5)\n")
        L.append("Within-window Lo-MacKinlay VR(bar -> L) after the DST-correct opens (robust z, one-sided for VR < 1, Holm across markets x L "
                 "within each session). UKBRENT.F has no bars at the 18:00 NY re-open in the session-only cache, so it drops out of CME.\n")
        r = []
        for x in f2["rows"]:
            if not x["is"]:
                continue
            r.append([x["session"], x["market"], x["L"], x["bar"], f"{x['is']['vr']:.3f}", f(x["is"]["z"]), x["is"]["windows"], f(x["is"]["p_lt1_holm"], 3),
                      f"{x['ho']['vr']:.3f}" if x["ho"] else "-", f(x["ho"]["z"]) if x["ho"] else "-"])
        L.append(table(["session", "market", "L", "bar", "VR IS", "z IS", "windows", "p Holm (VR<1)", "VR HO", "z HO"], r))
        if p2:
            L.append("\nH-HFFX-4: the grid on the 43 cells with in-sample VR < 1 (6 variants each: n 2 / 3 / 5 x c 0.5 / 1.0). One observation "
                     "per session window, R = sum of level-trade net returns / alpha. Best cells by walk-forward OOS mean:\n")
            r = []
            for k, c in sorted(p2["cells"].items(), key=lambda kv: -(kv[1]["wf"]["mean"] if kv[1]["wf"]["mean"] == kv[1]["wf"]["mean"] else -99)):
                b = c.get("baselines", {})
                r.append([k, c["wf"]["n"], f(c["wf"]["mean"], 3), f(c["wf"]["t"]), f(c["wf"]["p_holm"], 2), c["final_var"],
                          f(c["is"].get("gross_R"), 3), f(c["is"].get("cost_R"), 3), f(c["is"]["R_mean"], 3), f(c["is"]["sharpe"]), f(c["dsr"]),
                          f(c["cpcv"]["pbo"]), f(c["ho"]["R_mean"], 3) if c["ho"] else "IS only", f(c["ho"]["t_trade"]) if c["ho"] else "-",
                          f(b.get("placebo_random_window", {}).get("diff_R"), 3)])
            L.append(table(["cell", "WF n", "WF R", "WF t", "p Holm", "final var", "IS gross R", "IS cost R", "IS net R", "IS Sharpe", "DSR", "PBO",
                            "HO R", "HO t", "minus random-window placebo"], r))
            a = p2["agg_is"]
            L.append(f"\nPooled over all cells and variants (in-sample): {a['sessions']:,} sessions, {a['fills_per_session']:.2f} fills per session, "
                     f"gross {a['gross_bp']:+.1f} bp, cost {a['cost_bp']:.1f} bp, net {a['net_bp']:+.1f} bp per session "
                     f"(R {a['gross_R']:+.3f} gross, {a['cost_R']:.3f} cost, {a['net_R']:+.3f} net). Holdout pooled R/session "
                     f"{p2['pooled_ho']['mean']:+.3f} (t {p2['pooled_ho']['t']:+.1f}). Variant codes: tens digit = n index (2, 3, 5), units = "
                     "c index (0.5, 1.0).\n")
        if fc:
            L.append("Fill validation (bar model vs tick-built bars, same sessions; grid on DCXT TC bars from the t1 ticks with real spreads):\n")
            r = [[s, v.get("sessions"), f"{v.get('fills_bc', 0):.2f}", f"{v.get('fills_tc', 0):.2f}", f"{100 * v.get('share_fill_count_differs', 0):.1f} %",
                  f(v.get("R_bc"), 3), f(v.get("R_tc"), 3), f"{v.get('corr_R', float('nan')):.3f}"] for s, v in fc.items()]
            L.append(table(["symbol", "sessions", "fills BC", "fills TC", "fill count differs", "R BC", "R TC", "corr"], r))
        if h5:
            L.append("\nH-HFFX-5 (descriptive reproduction, SPX500 CFD, alpha 0.7 %, n 2, 55 min, C6 costs, trade-through fills; level fills "
                     "are counted as trades, so the counts are comparable to the paper's only roughly):\n")
            r = [[k, v["sessions"], v["trades"], v["round_trips_tp"], v["flat_at_end"], f"{v['pf']:.2f}" if v["pf"] != float("inf") else "-",
                  f(v["gross_sum_pct"]), f(v["cost_sum_pct"]), f(v["net_sum_pct"])] for k, v in h5.items()]
            L.append(table(["clock | period", "sessions", "trades", "TP", "flat at end", "PF", "gross %", "cost %", "net %"], r))
            L.append("\nPaper: IS 42 trades, PF 1.72; OOS 4 trades. With the paper's (DST-wrong) 14:30 UTC clock we get 36 level trades and "
                     "PF 1.16 before the cutoff window (2025-05 .. 08: no fill); at the true 09:30 NY open the same grid loses (PF 0.65). "
                     "A 0.7 % step is ~2.5 sigma of a 55-min SPX window, so the grid trades on 14-20 % of days and the sample cannot "
                     "distinguish anything from noise. Both windows are before the knowledge cutoff.\n")
    # ---------------------------------------------------------------- F3
    if f3:
        L.append("## F3: extension fade (H-HFFX-6; H-HFFX-7, -8 gated off)\n")
        L.append("x = 1{take-profit exit} - (SL + c) / (TP + SL), c = 2 x the predicted per-side cost in ATR units at the signal; ADX14 > 45.\n")
        r = []
        for k, c in sorted(f3["cells"].items()):
            if "is" not in c:
                continue
            i = c["is"]
            r.append([k, i["n"], f"{i['hit']:.3f}", f"{i['be']:.3f}", f(i["mean"], 3), f(i["t"]), f(i.get("p_lower_holm"), 3),
                      f"{c['ho']['hit']:.3f}" if c.get("ho") else "-", f"{c['ho']['be']:.3f}" if c.get("ho") else "-"])
        L.append(table(["class|TF|m", "IS n", "hit", "break-even", "x mean", "t", "p Holm (below)", "HO hit", "HO break-even"], r))
        L.append("\nEven before costs the fade's take-profit rate (~0.50) is below the 0.60 that a 1.0 / 1.5 ATR bracket needs; at 1m-15m the "
                 "round-trip cost is a large fraction of one ATR, which pushes the break-even above 1. The paper's SR 4.6 with a 23-34 % "
                 "drawdown cannot come from this component.\n")
    # ---------------------------------------------------------------- F4
    if f4:
        L.append("## F4: return x vol Markov chain (H-HFFX-9, -10, -11)\n")
        r = []
        for k, c in f4["cells"].items():
            m = c["is"]["mean_ll"]
            r.append([k, c["is"]["n"], f"{m['ll_chain']:.4f}", f"{m['ll_marg']:.4f}", f"{m['ll_ol']:.4f}", f"{m['ll_v0']:.4f}",
                      f"{m.get('ll_gb', float('nan')):.4f}", f(c["is"]["chain_vs_marg"]["t"]), f(c["is"].get("p_holm_marg"), 3),
                      f(c["ho"]["chain_vs_marg"]["t"]) if c["ho"] else "-", f"{c['kappa_median']:.0f}", f(c["p2_gate"])])
        L.append(table(["class|P", "IS n", "chain", "marginal", "ordered logit", "v0 cell", "GB*", "DM t vs marg", "p Holm", "HO DM t",
                        "kappa", "P2 gate"], r))
        L.append("\nMean OOS log loss per transition (lower is better); * GB = the gradient-boosting challenger (last IS fold and holdout only). "
                 "The ordered-logit comparator is specified as two independent ordered logits (return quintile, range tertile); the "
                 "product of margins ignores that extreme returns come with high ranges, which is why it scores worse than the "
                 "joint marginal.\n")
        r = []
        for k, v in f4["h10"]["lr"].items():
            c = f4["cells"][k]
            r.append([k, f"{v['LR']:.0f}", v["df"], f(v["p"], 3), f"{v['per_cell']:.1f}", f"{100 * v['sparse_share']:.0f} %",
                      f(c["is"]["dow_vs_chain"]["t"]), f(c["ho"]["dow_vs_chain"]["t"]) if c["ho"] else "-"])
        L.append("H-HFFX-10 (P = 1d; DM t > 0 = day-of-week matrices better):\n")
        L.append(table(["cell", "LR", "df", "p", "transitions per cell", "empty cells", "DM t IS", "DM t HO"], r))
        if "h11" in f4:
            h = f4["h11"]
            L.append("\nH-HFFX-11 (rules on the OOS chain probabilities; variant = rule x theta; R = net / per-bar sigma):\n")
            r = []
            for k, c in sorted(h["cells"].items()):
                b = c.get("baselines", {})
                r.append([k, c["wf"]["n"], f(c["wf"]["mean"], 3), f(c["wf"]["t"]), f(c["wf"]["p_holm"], 2), c["final_var"], c["is"]["trades"],
                          f(c["is"].get("gross_R"), 3), f(c["is"].get("cost_R"), 3), f(c["is"]["R_mean"], 3), f(c["is"]["sharpe"]), f(c["dsr"]),
                          f(c["cpcv"]["pbo"]), f(c["ho"]["R_mean"], 3) if c["ho"] else "-", f(c["ho"]["t_trade"]) if c["ho"] else "-",
                          "/".join("y" if b.get(x, {}).get("beats") else "n" for x in ("random_entry", "ungated_state_only", "voltf_proxy"))])
            L.append(table(["cell", "WF n", "WF R", "WF t", "p Holm", "final var", "IS trades", "gross R", "cost R", "net R", "IS Sharpe", "DSR",
                            "PBO", "HO R", "HO t", "beats rnd/ungated/VOLTF"], r))
            a = h["agg_is"]
            L.append(f"\nPooled in-sample over all cells x variants: {a['trades']:,} trades, gross {a['gross_bp']:+.1f} bp, cost {a['cost_bp']:.1f} bp, "
                     f"net {a['net_bp']:+.1f} bp per trade. Variant codes: tens = rule (0 MR, 1 momentum, 2 vol-breakout), units = theta (0.25, 0.35).\n")
    # ---------------------------------------------------------------- H-12
    if h12:
        L.append("## H-HFFX-12: scale invariance\n")
        L.append("Per-trade (F2: per-session) net return in units of the trailing sigma, pooled over cells and variants of the family, in-sample; "
                 "Cochran Q across scales with day-clustered SEs. F2 windows are in minutes, so its scale axis is L (30 / 55 / 120 min); F4's "
                 "is P (1h / 4h / 1d). F1 and F3 did not reach P2.\n")
        r = []
        for name, v in h12.items():
            per = ", ".join(f"{k}: {x['mean']:+.4f} (se {x['se']:.4f}, n {x['n']:,})" for k, x in sorted(v["per_scale"].items()))
            r.append([name, per, f"{v['q']['Q']:.1f}", f(v["q"]["p"], 3), f"{v['q']['I2']:.2f}", v["verdict"]])
        L.append(table(["family", "per scale mean net / sigma", "Q", "p", "I2", "verdict"], r))
    # ---------------------------------------------------------------- caveats
    L.append("\n## Caveats and deviations\n")
    L.append("- Tick data have no trade prices; H-HFFX-0 compares bid quotes with mid-quotes.\n"
             "- The VOLTF baseline is a persistence proxy (RV of the last 20 bars > RV of the last 100 bars), not VOLTF's calibrated P2 model.\n"
             "- Pairs are close-synchronous: the spread's high / low are max / min of its open / close, every fill pays taker on both legs.\n"
             "- Crypto T2-T3 have no 1m store; QQQUSDT and SOLUSDT use 5m bars for F2; GER30 and the CFD XAU/XAG pair were not run.\n"
             "- NAS100, SPX500, XAUUSD and US500 CFD results are llm_in_sample only (needs a forward test to count).\n"
             "- F2 grids ignore funding inside <= 2 h windows; F4 random-entry baselines ignore funding.\n"
             "- The ordered-logit comparator in F4 is weak by specification (independent margins).\n"
             "- TradFi perps have only 3.5 months in-sample (2026-03-12 .. 06-30).\n"
             "- The gradient-boosting challenger beat the chain's log loss at 1h (all classes) and at 4h (3 of 5); the paper's rules were not "
             "run on GB probabilities (omission logged in the diary). With the chain-driven rules at +0.4 bp gross vs 18.9 bp cost per trade "
             "this is not expected to change H-HFFX-11.\n")
    L.append("\n## Mistakes found during the run (diary, 2026-12-20)\n")
    L.append("1. Pass A first ran with a stale `atx-hffx` binary that ignored the class `max_tier` (crypto_T23 / tradfi_TT12 too broad). Rebuilt, "
             "pass A rerun; H-HFFX-1 / -6 and the gated skips were re-recorded (the earlier rows stay in the results file; same verdicts). "
             "The F2 markets are a fixed list and do not depend on tiers.\n"
             "2. F4's marginal had zero mass on states unseen in a small training fold (infinite log loss in crypto_T1 / tradfi_TT12 1d). "
             "Jeffreys smoothing added and F4 rerun before anything was recorded; the first-run headline is in the diary.\n")
    L.append("## What is worth keeping\n")
    L.append("Only the F4 state machine has skill: the pooled 15-state chain beats the unconditional marginal out of sample in 12 of 15 "
             "class x period cells in-sample and 13 of 15 in the holdout (one-sided DM p < 0.05), and beats the v0 regime cell in 12 of 15 "
             "cells (point estimate). Its information is mostly in the range (volatility) dimension, i.e. vol clustering, which the desk "
             "already uses; the return direction it adds is far too small to trade (gross +0.4 bp per one-period trade). Use it, if at all, "
             "as a cheap discrete vol-state feature, not as a signal. Everything else (tick anti-persistence as bounce, Hurst regime "
             "switching, the open grid, the extension fade, day-of-week matrices) fails or cannot be told from noise after costs.\n")
    L.append("## Files\n")
    L.append("Code: `crates/at-hffx` (Rust kernels), `src/ai_trader/research/hffx_{data,f0,study,p1,p2,f4,eval,fillcheck,report}.py`, "
             "`tests/test_hffx.py`. Data: `data/research/hffx/` (bars, runs, f0, p1, p2). Results: `research/hypotheses_results.jsonl` "
             "(H-HFFX-0..12), diary 2026-12-20.\n")
    return "\n".join(L)


def main() -> None:
    REPORT.write_text(build(), encoding="utf-8")
    print(REPORT)


if __name__ == "__main__":
    main()
