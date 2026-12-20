"""XSX tables: renders data/research/xsx/{eval,ic,ic_t4}.json into research/reports/xsx_tables_<date>.md and copies the
specification-curve / robust-region CSVs to research/reports/xsx_<date>/.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.xsx_report tables --date 2026-12-20
"""

from __future__ import annotations

import argparse
import json
import shutil

import numpy as np

from ai_trader.research import xsx_data as D

REP = D.ROOT / "research" / "reports"


def f(x, d: int = 3) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:+.{d}f}" if isinstance(x, float) else str(x)


def h1_table(e: dict) -> list[str]:
    L = ["| null | sign | segment | median net SR | null median p5 / p50 / p95 | p | share > 0 | null share p5 / p50 / p95 | p | share NW t > 1.96 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for v in ("matched", "matched_x1_5", "literal"):
        for s in ("mom", "rev"):
            for seg in ("llm_in_sample", "clean_holdout"):
                c = e["h1"][v][s][seg]
                L.append(f"| {v} | {s} | {seg} | {f(c['median'], 3)} | {' / '.join(f(x, 3) for x in c['null_median_p5_p50_p95'])} | {c['p_median']:.3f} "
                         f"| {c['share_pos']:.3f} | {' / '.join(f'{x:.3f}' for x in c['null_share_p5_p50_p95'])} | {c['p_share']:.3f} | {c['share_sig']:.3f} |")
        L.append(f"| {v} | verdict | | {e['h1'][v]['verdict']} (Holm p mom {e['h1'][v]['mom']['p_sign_holm']:.3f}, rev {e['h1'][v]['rev']['p_sign_holm']:.3f}) | | | | | | |")
    return L


def h2_table(e: dict) -> list[str]:
    h = e["h2"]
    L = ["| level | IS effect | IS null p95 | IS p (one-sided) | Holm | HO effect | HO p | mean net SR IS | mean net SR HO | share > 0 IS | mean gross SR IS |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, lv in enumerate(h["levels"]):
        bi, bh = h["llm_in_sample"], h["clean_holdout"]
        d = e["by_level"][lv]
        L.append(f"| {lv} | {f(bi['effect'][i])} | {f(bi['null_p95'][i])} | {bi['p_gt'][i]:.3f} | {bi['p_holm'][i]:.3f} | {f(bh['effect'][i])} | {bh['p_gt'][i]:.3f} "
                 f"| {f(d['llm_in_sample']['mean'])} | {f(d['clean_holdout']['mean'])} | {d['llm_in_sample']['share_pos']:.3f} | {f(d['llm_in_sample']['gross_mean'])} |")
    L.append(f"\nR^2 IS {h['llm_in_sample']['r2']:.3f}, HO {h['clean_holdout']['r2']:.3f}; intercept (grand mean net SR) IS {f(h['llm_in_sample']['intercept'])}, "
             f"HO {f(h['clean_holdout']['intercept'])}. Verdict: {h['verdict']}.")
    return L


def h3_table(ic: dict) -> list[str]:
    L = ["| cell | IS groups | IS pooled IC | IS p | Holm | IS I^2 | HO groups | HO pooled IC | HO p (IS sign) | HO I^2 | pass |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in ic["h3"]["cells"].items():
        i, h = v["llm_in_sample"], v["clean_holdout"]
        sgn = np.sign(i["pooled"]) if np.isfinite(i.get("pooled", np.nan)) else 0
        p_ho = h.get("p_gt") if sgn > 0 else h.get("p_lt")
        L.append(f"| {k} | {i['k']} | {f(i['pooled'], 4)} | {f(i.get('p'), 3)} | {f(i.get('p_holm'), 3)} | {f(i.get('I2'), 2)} | {h['k']} | {f(h.get('pooled'), 4)} "
                 f"| {f(p_ho, 3)} | {f(h.get('I2'), 2)} | {v['pass_full']} |")
    L.append(f"\nCells passing IS {ic['h3']['n_pass_is']}, fully {ic['h3']['n_pass_full']}, contradicting {ic['h3']['n_contra']} of 12. Verdict: {ic['h3']['verdict']}.")
    return L


def h4_table(ic: dict) -> list[str]:
    L = ["| grouping | segment | dates | group slope (z) | t | p | within slope (z) | t | p |", "|---|---|---|---|---|---|---|---|---|"]
    for g in ("sector", "cluster"):
        for seg in ("llm_in_sample", "clean_holdout"):
            x = ic["h4"][g][seg]
            L.append(f"| {g} | {seg} | {x['n_dates']} | {f(x['group']['mean'], 4)} | {f(x['group']['t'], 2)} | {f(x['group']['p2'], 3)} "
                     f"| {f(x['within']['mean'], 4)} | {f(x['within']['t'], 2)} | {f(x['within']['p2'], 3)} |")
    L.append(f"\nVerdict: {ic['h4']['verdict']}.")
    return L


def h5_table(ic: dict) -> list[str]:
    L = ["| grouping | h | term | IS est | IS t | IS p | Holm | HO est | HO t | n IS / HO | pass |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in ic["h5"]["tests"]:
        L.append(f"| {t['grouping']} | {t['h']}d | {t['term']} | {f(t['est_is'], 4)} | {f(t['t_is'], 2)} | {f(t['p_is'], 3)} | {f(t['p_holm'], 3)} "
                 f"| {f(t['est_ho'], 4)} | {f(t['t_ho'], 2)} | {t['n_is']} / {t['n_ho']} | {t['pass_full']} |")
    L.append(f"\nVerdict: {ic['h5']['verdict']}.")
    return L


def tables(date: str) -> None:
    e = json.loads((D.OUT / "eval.json").read_text(encoding="utf-8"))
    ic = json.loads((D.OUT / "ic.json").read_text(encoding="utf-8"))
    ic4 = json.loads((D.OUT / "ic_t4.json").read_text(encoding="utf-8"))
    fs = json.loads((D.OUT / "features_summary.json").read_text(encoding="utf-8"))
    L = [f"# XSX tables ({date})", "", f"Generated by `ai_trader.research.xsx_report` from data/research/xsx (engine perms {e['n_perm']}, seed 20261220).", ""]
    L += ["## H-XSX-1 specification curve vs the date-wise permutation null", ""] + h1_table(e) + [""]
    L += ["## H-XSX-2 robust region (deviation-coded OLS of per-spec net Sharpe; permutation p)", ""] + h2_table(e) + [""]
    b = e["best_is"]
    L += ["## Overfitting diagnostics", "", f"- CSCV PBO over 5,184 specs (IS, 16 blocks, {e['pbo']['n_comb']} splits): {e['pbo']['pbo']:.3f} (median logit {e['pbo']['lambda_median']:+.2f}).",
          f"- Best IS spec: {b['label']}: net SR IS {b['sharpe_is']:+.2f}, HO {b['sharpe_ho']:+.2f}; DSR (N = 5,184) {b['dsr']['dsr']:.3f} (SR0 daily {b['dsr']['sr0']:.4f}).",
          (f"- XSMOM30 (raw 30 d, LSQ EW, 1d, none, mom): net SR IS {e['xsmom30']['llm_in_sample']['sharpe']:+.2f} (gross {e['xsmom30']['llm_in_sample']['gross_sharpe']:+.2f}), "
           f"HO {e['xsmom30']['clean_holdout']['sharpe']:+.2f} (gross {e['xsmom30']['clean_holdout']['gross_sharpe']:+.2f})."),
          f"- Flat-rebalance share by neutrality: {', '.join(f'{k} {v:.2f}' for k, v in e['flat_share_by_neut'].items())}.", ""]
    L += ["## H-XSX-3 within-group IC, DerSimonian-Laird (T1-T3)", ""] + h3_table(ic) + [""]
    L += ["## H-XSX-4 group vs within-group momentum, Fama-MacBeth (T1-T3)", ""] + h4_table(ic) + [""]
    L += ["## H-XSX-5 XS-RSI on relative prices (T1-T3 clusters; pairs)", ""] + h5_table(ic) + [""]
    L += ["## Descriptive: T1-T4 replication (not deciding)", "", "### H-XSX-3", ""] + h3_table(ic4) + ["", "### H-XSX-4", ""] + h4_table(ic4) + ["", "### H-XSX-5", ""] + h5_table(ic4) + [""]
    L += ["## Clusters (monthly fits)", "", f"clusters per month {fs['clusters_per_month']}", "", f"clustered names per month {fs['clustered_names_per_month']}", "",
          f"fit universe {fs['fit_universe']}", ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / f"xsx_tables_{date}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    d = REP / f"xsx_{date}"
    d.mkdir(exist_ok=True)
    for name in ("xsx_spec_curve.csv", "xsx_specs.csv"):
        shutil.copy(D.OUT / "tables" / name, d / name)
    with (d / "xsx_robust_region.csv").open("w", encoding="utf-8") as fh:
        h = e["h2"]
        fh.write("level,effect_is,null_p95_is,p_is,p_holm_is,effect_ho,p_ho,mean_net_sharpe_is,mean_net_sharpe_ho\n")
        for i, lv in enumerate(h["levels"]):
            fh.write(f"{lv},{h['llm_in_sample']['effect'][i]:.4f},{h['llm_in_sample']['null_p95'][i]:.4f},{h['llm_in_sample']['p_gt'][i]:.4f},"
                     f"{h['llm_in_sample']['p_holm'][i]:.4f},{h['clean_holdout']['effect'][i]:.4f},{h['clean_holdout']['p_gt'][i]:.4f},"
                     f"{e['by_level'][lv]['llm_in_sample']['mean']:.4f},{e['by_level'][lv]['clean_holdout']['mean']:.4f}\n")
    print(f"wrote {REP / f'xsx_tables_{date}.md'} and {d}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tables"])
    ap.add_argument("--date", default="2026-12-20")
    a = ap.parse_args()
    tables(a.date)


if __name__ == "__main__":
    main()
