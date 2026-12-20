"""TRB tables: research/reports/trb_tables_2026-12-20.md from data/research/trb/eval/*.json (block TRB, registered 87ab719).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.trb_report
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from ai_trader.research import trb_core as K
from ai_trader.research import trb_data as TD
from ai_trader.research import trb_run as TR

OUT = TD.D.ROOT / "research" / "reports" / "trb_tables_2026-12-20.md"
S_IS, S_HO = TR.SEGS


def f(x, nd=2):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def day_str(d) -> str:
    return str(np.datetime64(int(d), "D"))


def h1_tables() -> list[str]:
    L = ["## T1. H-TRB-1: pairwise correlations, trend streams vs returns", "",
         "Pearson over common active bars (>= 180 bars at 4h, >= 60 at 1d); the same pairs for both. p = stationary bootstrap "
         "(mean block 20 bars, 500 reps) share of reps with median(trend) - median(returns) >= 0.", "",
         "| TF | segment | symbols | pairs | median corr trend [IQR] | median corr returns [IQR] | diff (90 % CI) | p | share of pairs trend < returns | median corr vs BTC: trend / returns | median own corr (trend vs own return) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for tf in TR.TFS:
        h = TR.load(f"h1_{tf}")["segments"]
        for s in TR.SEGS:
            g = h[s]
            L.append(f"| {tf} | {s} | {g['symbols']} | {g['pairs']} | {f(g['median_corr_trend'])} [{f(g['iqr_trend'][0])}, {f(g['iqr_trend'][1])}] | "
                     f"{f(g['median_corr_ret'])} [{f(g['iqr_ret'][0])}, {f(g['iqr_ret'][1])}] | {f(g['diff'])} ({f(g['diff_ci90'][0])}, {f(g['diff_ci90'][1])}) | "
                     f"{f(g['p_corr'], 3)} | {f(g['share_trend_below_ret'])} | {f(g['median_corr_vs_btc_trend'])} / {f(g['median_corr_vs_btc_ret'])} | "
                     f"{f(g['median_own_corr_trend_vs_ret'])} |")
    L += ["", "IS eras (descriptive):", "", "| TF | era | pairs | median corr trend | median corr returns |", "|---|---|---|---|---|"]
    for tf in TR.TFS:
        for e, g in TR.load(f"h1_{tf}")["segments"][S_IS]["eras"].items():
            L.append(f"| {tf} | {e} | {g['pairs']} | {f(g['median_trend'])} | {f(g['median_ret'])} |")
    L += ["", "## T2. H-TRB-1: effective number of bets (ENB) per window", "",
          "Balanced panel per window (pairs active >= 90 % of the window's bars, rows where all are active). Ratio = ENB(trend) / "
          "ENB(returns); segment statistic = geometric mean over windows; p = bootstrap share of reps with ratio <= 2.", "",
          "| TF | segment | windows | ENB trend (gm) | ENB returns (gm) | ratio (gm) | 90 % CI | p (ratio > 2) |", "|---|---|---|---|---|---|---|---|"]
    for tf in TR.TFS:
        h = TR.load(f"h1_{tf}")["segments"]
        for s in TR.SEGS:
            g = h[s]
            ci = g["enb_ratio_ci90"] or [None, None]
            L.append(f"| {tf} | {s} | {len(g['enb_windows'])} | {f(g['enb_trend_gm'])} | {f(g['enb_ret_gm'])} | {f(g['enb_ratio_gm'])} | "
                     f"[{f(ci[0])}, {f(ci[1])}] | {f(g['p_enb'], 3)} |")
    L += ["", "| TF | window | pairs | rows | ENB trend | ENB returns | ratio | mean corr trend | mean corr returns |", "|---|---|---|---|---|---|---|---|---|"]
    for tf in TR.TFS:
        h = TR.load(f"h1_{tf}")["segments"]
        for s in TR.SEGS:
            for w in h[s]["enb_windows"]:
                L.append(f"| {tf} | {w['window']}{' (HO)' if s == S_HO else ''} | {w['pairs']} | {w['rows']} | {f(w['enb_trend'], 1)} | {f(w['enb_ret'], 1)} | "
                         f"{f(w['ratio'])} | {f(w['mean_corr_trend'])} | {f(w['mean_corr_ret'])} |")
    return L


def h2_tables() -> list[str]:
    h2 = TR.load("h2")
    L = ["", "## T3. H-TRB-2: alpha regressions (daily, NW lag 5), EW book", "",
         "alpha % / yr = intercept x 365 with the book scaled to 10 % annualised vol by its IS daily sd (the same scale in HO). "
         "Betas are in book risk units per unit log return (standardised exposure: the BTC / BASK correlations in T8).", "",
         "| TF | segment | days | model | alpha % / yr @10 % vol | t | one-sided p | beta BTC (t) | beta basket (t) | R2 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for tf in TR.TFS:
        r = h2["tfs"][tf]
        for s in TR.SEGS:
            g = r["regressions"][s]
            for m in ("btc", "basket", "both"):
                o = g[m]
                if m == "btc":
                    bb = (o["b"][1], o["t"][1], None, None)
                elif m == "basket":
                    bb = (None, None, o["b"][1], o["t"][1])
                else:
                    bb = (o["b"][1], o["t"][1], o["b"][2], o["t"][2])
                L.append(f"| {tf} | {s} | {r['days'][s]} | {m} | {f(o['alpha_ann_pct_10vol'])} | {f(o['t'][0])} | {f(o['p_gt'][0], 3)} | "
                         f"{f(bb[0])} ({f(bb[1])}) | {f(bb[2])} ({f(bb[3])}) | {f(o['r2'], 3)} |")
    L += ["", "## T4. H-TRB-2: book vs buy-and-hold, net Sharpe (annualised, daily)", "",
          "| TF | segment | book (EW) | EW long basket net | basket gross | BTC | book - basket (90 % CI) | p (book > basket) | book return % / yr @10 % vol |",
          "|---|---|---|---|---|---|---|---|---|"]
    a = math.sqrt(365)
    for tf in TR.TFS:
        for s in TR.SEGS:
            g = h2["tfs"][tf]["regressions"][s]
            bv = g["book_vs_basket"]
            L.append(f"| {tf} | {s} | {f(g['book_sharpe_ann'])} | {f(g['basket_net_sharpe_ann'])} | {f(g['basket_gross_sharpe_ann'])} | {f(g['btc_sharpe_ann'])} | "
                     f"{f(bv['diff'] * a)} ({f(bv['ci90'][0] * a)}, {f(bv['ci90'][1] * a)}) | {f(bv['p_gt'], 3)} | {f(g['book_ann_ret_pct_10vol'], 1)} |")
    L += ["", "## T5. H-TRB-2: alpha series (book - IS betas x factors) and the std rule", "",
          "| TF | construction | IS mean t | IS Sharpe | HO mean t | HO Sharpe | HO one-sided p |", "|---|---|---|---|---|---|---|"]
    for tf in TR.TFS:
        for c in TR.CONS:
            x = h2["tfs"][tf]["alpha_series"][c]
            L.append(f"| {tf} | {c} | {f(x[S_IS]['t'])} | {f(x[S_IS]['sharpe_ann'])} | {f(x[S_HO]['t'])} | {f(x[S_HO]['sharpe_ann'])} | {f(x[S_HO]['p_gt'], 3)} |")
    L += ["", "| TF (EW) | Holm p (IS, 2 TFs) | DSR (N 8) | PBO (4 constructions) | IS / HO / DSR / PBO pass | std |", "|---|---|---|---|---|---|"]
    for tf in TR.TFS:
        st = h2["std"][tf]
        p = st["pass"]
        L.append(f"| {tf} | {f(st['holm_p'], 3)} | {f(st['dsr']['dsr'], 3)} | {f(st['pbo']['pbo'], 2)} | {p['is']} / {p['ho']} / {p['dsr']} / {p['pbo']} | {st['std']} |")
    return L


def h3_tables() -> list[str]:
    h3 = TR.load("h3")
    L = ["", "## T6. H-TRB-3: constructions vs EW (bar-level net Sharpe, annualised)", "",
         "Paired stationary bootstrap (mean block 20 bars, 2,000 reps); Holm over 3 constructions x 2 TFs (IS). Cost share = "
         "trading costs / gross-of-cost P&L; wmax = mean largest pair weight.", "",
         "| TF | segment | construction | Sharpe | cost share | mean wmax | diff vs EW (90 % CI) | p (> EW) | Holm p |", "|---|---|---|---|---|---|---|---|---|"]
    for tf in TR.TFS:
        a = math.sqrt(TR.BARS_YR[tf])
        for s in TR.SEGS:
            for c in TR.CONS:
                r = h3["tfs"][tf][s][c]
                v = r.get("vs_ew")
                d = f"{f(v['diff_ann'])} ({f(v['ci90'][0] * a)}, {f(v['ci90'][1] * a)})" if v else "-"
                L.append(f"| {tf} | {s} | {c} | {f(r['sharpe_ann'])} | {f(r['ann_cost_share'])} | {f(r['mean_wmax'])} | {d} | "
                         f"{f(v['p_gt'], 3) if v else '-'} | {f(v.get('holm_p'), 3) if v else '-'} |")
    return L


def h4_tables() -> list[str]:
    h4 = TR.load("h4")
    L = ["", "## T7. H-TRB-4: streams and inverse-vol portfolios (daily, annualised Sharpe)", "",
         "Streams: T4 / T1 = EW trend book 4h / 1d; LV = XSD LV90 book (H-XSD-1 selected cell); WK = H-INTX-11 weekend "
         "continuation (built here); VOLX: " + h4["volx"] + "; DCX paper: " + h4["dcx_paper"] + ". Inverse-vol weights equalise "
         "each sleeve's trailing 90-day volatility, so sleeves contribute equal risk ex ante (raw weights are in each stream's own units).", "",
         "| portfolio | window | segment | days | portfolio | " + " | ".join(["single: T4", "T1", "LV", "WK"]) + " | best single (IS) | portfolio - best (90 % CI) | p (> best) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, lab in (("main", "T4+T1+LV+WK (registered)"), ("three", "T4+T1+LV"), ("two", "T4+T1"), ("trend_wk", "T4+T1+WK")):
        r = h4[k]
        win = f"{day_str(r['start_day'])} .. {day_str(r['end_day'])}"
        for s in TR.SEGS:
            g = r["segments"].get(s, {})
            if "vs_best" not in g:
                continue
            ss = g["single_sharpe_ann"]
            v = g["vs_best"]
            a = math.sqrt(365)
            L.append(f"| {lab} | {win} | {s} | {g['days']} | {f(g['portfolio_sharpe_ann'])} | " + " | ".join(f(ss.get(n)) if n in ss else "-" for n in ("T4", "T1", "LV", "WK"))
                     + f" | {r['best_single_is']} | {f(v['diff_ann'])} ({f(v['ci90'][0] * a)}, {f(v['ci90'][1] * a)}) | {f(v['p_gt'], 3)} |")
    for key, title in (("corr_main_window", "main window"), ("corr_three_window", "T4+T1+LV window")):
        c = h4[key]
        names = c["names"]
        L += ["", f"## T8. Stream correlation matrices ({title}): point [90 % CI]", ""]
        for s in [x for x in c if x != "names"]:
            g = c[s]
            C = np.array(g["corr"], dtype=float)
            lo = np.array(g.get("lo90", g["corr"]), dtype=float)
            hi = np.array(g.get("hi90", g["corr"]), dtype=float)
            L += [f"**{s}** ({g['days']} days{', BTC q10 ' + f(g['btc_q10'] * 100, 1) + ' %' if 'btc_q10' in g else ''})", "",
                  "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
            for i, n in enumerate(names):
                cells = []
                for j in range(len(names)):
                    if j == i:
                        cells.append("1")
                    elif not np.isfinite(C[i, j]):
                        cells.append("n/a")
                    elif "lo90" in g:
                        cells.append(f"{C[i, j]:+.2f} [{lo[i, j]:+.2f}, {hi[i, j]:+.2f}]")
                    else:
                        cells.append(f"{C[i, j]:+.2f}")
                L.append(f"| {n} | " + " | ".join(cells) + " |")
            L.append("")
    return L


def wk_tables() -> list[str]:
    w = pl.read_parquet(TD.OUT / "weekend_pairs.parquet").with_columns(ho=pl.col("sat") >= TD.D.CUTOFF_MS)
    L = ["", "## T9. Weekend continuation stream (WK) detail", "",
         "| segment | pair-weekends | weekends | gross bp | cost bp | funding bp | net bp / pair-weekend | weekly net bp (t) | weekly Sharpe | hit (weeks) | mean ex top-5 weeks bp |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for ho, s in ((False, S_IS), (True, S_HO)):
        x = w.filter(pl.col("ho") == ho)
        wk = x.group_by("sat").agg(pl.col("net").mean()).sort("sat")["net"].to_numpy()
        nw = K.ols_nw(wk, None, 2)
        srt = np.sort(wk)
        L.append(f"| {s} | {x.height} | {len(wk)} | {f(x['gross'].mean() * 1e4, 1)} | {f(x['cost'].mean() * 1e4, 1)} | {f(x['fund'].mean() * 1e4, 1)} | "
                 f"{f(x['net'].mean() * 1e4, 1)} | {f(wk.mean() * 1e4, 1)} ({f(nw['t'][0])}) | {f(K.sharpe(wk))} | {f(float((wk > 0).mean()))} | {f(srt[:-5].mean() * 1e4, 1)} |")
    p = TD.OUT / "weekend_delay.parquet"
    if p.exists():
        d = pl.read_parquet(p).with_columns(ho=pl.col("sat") >= TD.D.CUTOFF_MS)
        L += ["", "Execution-delay robustness (DCX 5m closes; signal at Sun 12:00, entry / exit delayed): net bp per pair-weekend", "",
              "| segment | n | same direction as 4h opens | delay 0 | 5 min | 15 min | 30 min |", "|---|---|---|---|---|---|---|"]
        for ho, s in ((False, S_IS), (True, S_HO)):
            x = d.filter(pl.col("ho") == ho)
            L.append(f"| {s} | {x.height} | {f(x['same_dir_as_4h'].mean())} | " + " | ".join(f(x[f'net_d{m}'].mean() * 1e4, 1) for m in (0, 5, 15, 30)) + " |")
    return L


def main() -> None:
    L = ["# TRB tables (2026-12-20)", "", "Generated by `src/ai_trader/research/trb_report.py` from `data/research/trb/eval/`. Report: "
         "[trb_2026-12-20.md](trb_2026-12-20.md).", ""]
    L += h1_tables() + h2_tables() + h3_tables() + h4_tables() + wk_tables()
    meta = {tf: TR.load(f"books_{tf}_meta")["reconcile_vs_trx"] for tf in TR.TFS}
    L += ["", "## T10. Reconciliation", "", "EW book without weight-change / exit costs vs the TRX class book (daily, base costs): " +
          "; ".join(f"{tf}: {m['days']} days, max |diff| {m['max_abs_diff']:.1e}, corr {m['corr']:.6f}" for tf, m in meta.items()), ""]
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
