"""OPTX tables: research/reports/optx_tables_2026-12-21.md from data/research/optx/results.json and sens.json.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.optx_report
"""

from __future__ import annotations

import json
import sys

from ai_trader.research import optx_data as D
from ai_trader.research.optx_run import CANDIDATES, HYP, SEGS

OUT = D.ROOT / "research" / "reports" / "optx_tables_2026-12-21.md"
SEG_S = {"llm_in_sample": "IS", "clean_holdout": "HO"}


def f(x, n=3):
    return "n/a" if x is None else f"{x:+.{n}f}"


def main(argv: list[str] | None = None) -> int:
    r = json.loads((D.OUT / "results.json").read_text())
    sens = json.loads((D.OUT / "sens.json").read_text()) if (D.OUT / "sens.json").exists() else {}
    b, x15, mk = r["base"], r["x15"], r["maker"]
    L = ["# OPTX tables (2026-12-21)", "", "Units: weekly net P&L in % of the USD 250k cell capital (Friday 08:00 -> Friday 08:00). "
         "IS = entries before 2026-07-01, HO = from 2026-07-01. t = Newey-West. Sharpe annualised (x sqrt 52). "
         "MDD = max drawdown of the daily-marked cumulative P&L (% of capital). Research / paper only.", ""]
    L += ["## T1. Every book, base costs", "", "| book | seg | weeks | mean | t | Sharpe | CVaR95 | CVaR99 | worst | MDD | recover (d) | DSR (N 32) | mean 1.5x | mean maker hedge |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    books = [*CANDIDATES, *[f"P4_{c}_{tf}" for c in D.COINS for tf in ("4h", "1d")], *[f"G4_{c}_{tf}" for c in D.COINS for tf in ("4h", "1d")],
             *[f"S1z_{c}_{tf}" for c in D.COINS for tf in ("4h", "1d")]]
    for k in books:
        c = b["cells"][k]
        for s in SEGS:
            q = c[s]
            dsr = (c.get("dsr") or {}).get("dsr") if s == "llm_in_sample" else None
            mm = mk["cells"].get(k, {}).get(s, {}).get("mean") if k in mk["cells"] else None
            L.append(f"| {k} | {SEG_S[s]} | {q.get('n')} | {f(q.get('mean'))} | {f(q.get('t'), 2)} | {f(q.get('sharpe'), 2)} | {f(q.get('cvar95'), 2)} | "
                     f"{f(q.get('cvar99'), 2)} | {f(q.get('worst'), 2)} | {f(q.get('mdd'), 1)} | {q.get('recover_days')} | "
                     f"{'' if dsr is None else f'{dsr:.3f}'} | {f(x15['cells'][k][s].get('mean'))} | {'' if mm is None else f(mm)} |")
    L += ["", "S1 = H-OPTX-1, S2 = H-OPTX-2, S3 = H-OPTX-3, T4 = H-OPTX-4 options book, P4 = its vol-matched perp baseline, C5 = H-OPTX-5; "
          "G4 / S1z = the H-OPTX-5 components (T4 held only while |z| >= 1; S1 sold only when |z| < 0.5). Maker-hedge column only for "
          "short-vol books (trend books have no hedge).", ""]
    L += ["## T2. Per-year weekly mean / Sharpe / worst week (base costs, entry-Friday year)", "",
          "| book | " + " | ".join(str(y) for y in range(2020, 2027)) + " |", "|---|" + "---|" * 7]
    for k in books:
        py = b["cells"][k]["per_year"]
        cells = []
        for y in range(2020, 2027):
            v = py[str(y)]
            sr = "n/a" if v["sharpe"] is None else f"{v['sharpe']:+.2f}"
            cells.append("n/a" if not v["n"] else f"{v['mean']:+.3f} / {sr} / {v['worst']:+.1f}")
        L.append(f"| {k} | " + " | ".join(cells) + " |")
    L += ["", "## T3. Holm (IS, within hypothesis), std checks (base | 1.5x)", "", "| hyp | cell | Holm p IS | IS part | HO part | IS part 1.5x | HO part 1.5x | checks (base) |", "|---|---|---|---|---|---|---|---|"]
    for h, cs in HYP.items():
        for c in cs:
            ck, ck15 = b["checks"][h][c], x15["checks"][h][c]
            flags = ", ".join(f"{k}={'Y' if v else 'n'}" for k, v in ck.items() if k not in ("is_part", "ho_part"))
            L.append(f"| {h} | {c} | {b['holm_is'][h][c]:.3f} | {ck['is_part']} | {ck['ho_part']} | {ck15['is_part']} | {ck15['ho_part']} | {flags} |")
    fam = b["family"]
    L += ["", f"Family (14 books, IS common weeks {fam['common_is_weeks']} from {fam['first_common_week']}): CPCV PBO {fam['pbo']:.3f} "
          f"({fam['pbo_splits']} splits); V[SR] (weekly) {fam['var_sr']:.5f}; walk-forward selection OOS Sharpe {fam['wf_oos_sharpe']:+.2f} over "
          f"{fam['wf_oos_weeks']} weeks, picks {', '.join(fam['wf_picks'])}. 1.5x: PBO {x15['family']['pbo']:.3f}.", ""]
    L += ["## T4. Paired comparisons (stationary block bootstrap, mean block 4 weeks, 2,000 reps; p = share of reps with diff <= 0)", "",
          "| comparison | seg | metric | diff | p(diff <= 0) | 95 % CI |", "|---|---|---|---|---|---|"]
    for k, v in r["comparisons"].items():
        for s in SEGS:
            for m, q in v[s].items():
                if isinstance(q, dict) and "diff" in q:
                    L.append(f"| {k} | {SEG_S[s]} | {m} | {f(q['diff'])} | {q['p_le0']:.3f} | [{q['ci'][0]:+.3f}, {q['ci'][1]:+.3f}] |")
                elif not isinstance(q, dict):
                    L.append(f"| {k} | {SEG_S[s]} | {m} | {q} | | |")
    L += ["", "mdd_perp_minus_opt = |MDD(perp)| - |MDD(options)| on the weekly path (> 0 = options drawdown smaller). "
          "p_sharpe_inferior_0.1 = share of reps with Sharpe(options) - Sharpe(perp) <= -0.1.", ""]
    L += ["## T5. Margin, costs, gap stress, capacity (information, never a filter; base costs)", "",
          "| book | IM peak % cap | IM mean % cap | peak week | premium % cap / wk | half-spread % | fee % | hedge cost % | funding paid % | delivery % | price source |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    rep = r["reporting"]
    for k in ("S1_BTC", "S1_ETH", "S3_BTC", "S3_ETH"):
        q = rep[k]
        src = ", ".join(f"{s['src']} {s['len']}" for s in q["src"])
        L.append(f"| {k} | {q['im_peak_pct']:.1f} | {q['im_mean_pct']:.1f} | {q['im_peak_week']} | {q['mean_premium_pct']:.2f} | {q['mean_halfspread_pct']:.3f} | "
                 f"{q['mean_fee_pct']:.3f} | {q['mean_hedge_cost_pct']:.3f} | {q['mean_funding_paid_pct']:.3f} | {q['mean_deliv_pct']:.3f} | {src} |")
    L += ["", "Gap stress: instantaneous spot move one day after entry, hedge held, loss in % of capital (mean / worst / last entry):", "",
          "| book | -30 %, IV x1 | -30 %, IV x1.5 | +30 %, IV x1 | +30 %, IV x1.5 |", "|---|---|---|---|---|"]
    for k in ("S1_BTC", "S1_ETH", "S3_BTC", "S3_ETH"):
        q = rep[k]
        L.append(f"| {k} | " + " | ".join(f"{q[g]['mean']:+.1f} / {q[g]['worst']:+.1f} / {q[g]['last']:+.1f}" for g in ("gap-30_iv1.0", "gap-30_iv1.5", "gap+30_iv1.0", "gap+30_iv1.5")) + " |")
    for k in sorted(x for x in rep if x.startswith("gap_")):
        q = rep[k]
        L.append(f"| {k[4:]} (Fridays) | " + " | ".join(f"{q[g]['mean']:+.1f} / {q[g]['worst']:+.1f} / -" for g in ("gap-30_iv1.0", "gap-30_iv1.5", "gap+30_iv1.0", "gap+30_iv1.5")) + " |")
    L += ["", "Capacity (BTC only; ETH has no prints): notional at which per-leg option execution cost doubles under cost(q) = half x (1 + q / V), "
          "V = entry-day traded amount of the leg's instrument.", "", "| book | median USD | p25 USD | " + " | ".join(str(y) for y in range(2020, 2027)) + " |",
          "|---|---|---|" + "---|" * 7]
    for k in ("S1_BTC", "S3_BTC"):
        q = rep[k]
        L.append(f"| {k} | {q['capacity_usd_median']:,.0f} | {q['capacity_usd_p25']:,.0f} | " + " | ".join(f"{q['capacity_by_year'][str(y)]:,.0f}" for y in range(2020, 2027)) + " |")
    L += ["", "## T6. Capital sensitivity (minimum-size rounding only)", "", "| book | capital | IS mean | IS Sharpe | HO mean | HO Sharpe |", "|---|---|---|---|---|---|"]
    for k in ("S1_BTC", "S1_ETH", "S3_BTC", "S3_ETH"):
        for cap in ("100000", "1000000"):
            q = rep[k][f"cap_{cap}"]
            L.append(f"| {k} | {int(cap):,} | {f(q['llm_in_sample']['mean'])} | {f(q['llm_in_sample']['sharpe'], 2)} | {f(q['clean_holdout']['mean'])} | {f(q['clean_holdout']['sharpe'], 2)} |")
    for k, q in sens.items():
        if "_cap" in k:
            book, cap = k.rsplit("_cap", 1)
            L.append(f"| {book} | {int(cap):,} | {f(q['llm_in_sample']['mean'])} | {f(q['llm_in_sample']['sharpe'], 2)} | {f(q['clean_holdout']['mean'])} | {f(q['clean_holdout']['sharpe'], 2)} |")
    L += ["", "## T7. H-OPTX-5 reported reading: z = the EW signal itself (straddle when |EW| < 0.5, options while |EW| >= 1)", "",
          "| cell | IS mean | IS t | IS Sharpe | HO mean | HO Sharpe | option trades |", "|---|---|---|---|---|---|---|"]
    for k, q in sens.items():
        if k.startswith("C5ew_"):
            L.append(f"| {k} | {f(q['llm_in_sample']['mean'])} | {f(q['llm_in_sample']['t'], 2)} | {f(q['llm_in_sample']['sharpe'], 2)} | {f(q['clean_holdout']['mean'])} | "
                     f"{f(q['clean_holdout']['sharpe'], 2)} | {q['llm_in_sample']['n_option_trades']} |")
    L += ["", f"Perp vol-match scalars (IS, base): {', '.join(f'{k[7:]} {v:.3f}' for k, v in b['scales'].items())}.", ""]
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
