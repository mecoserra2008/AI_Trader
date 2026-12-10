"""SPREADSC markdown tables from results.json (every number the report quotes)."""
from __future__ import annotations

import json


def _p(x, k=1):
    return "-" if x is None else f"{x * 100:.{k}f} %"


def _n(x, k=2):
    return "-" if x is None else f"{x:.{k}f}"


def _sh(m: dict, seg: str) -> str:
    return _n((m.get(seg) or {}).get("sharpe"))


def sleeve_table(res: dict) -> list[str]:
    L = ["### Sleeves (log returns; Sharpe in excess of the T-bill; ⚠ = fewer than 120 days)", "",
         "| sleeve:case | window | N | CAGR | vol | Sharpe full | Sharpe rf0 | IS | HO | Sortino | MaxDD | Calmar | skew | worst day |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, m in res["sleeves"].items():
        f = m["full"]
        warn = " ⚠" if f.get("short") else ""
        L.append(f"| {k}{warn} | {f['start']}..{f['end']} | {f['n']} | {_p(f['cagr'])} | {_p(f['vol'])} | {_n(f['sharpe'])} | {_n(f['sharpe0'])} | {_sh(m, 'is')} | "
                 f"{_sh(m, 'ho')} | {_n(f['sortino'])} | {_p(f['maxdd'])} | {_n(f['calmar'])} | {_n(f['skew'])} | {_p(f['worst'], 2)} |")
    return L + [""]


def matrix(cm: dict, title: str, n: dict | None = None) -> list[str]:
    cols = list(cm)
    L = [f"#### {title}", "", "| | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for a in cols:
        row = []
        for b in cols:
            v = cm[a].get(b)
            cell = "-" if v is None else f"{v:+.2f}"
            if n is not None and a != b:
                cell += f" ({n[a][b]})"
            row.append(cell)
        L.append(f"| {a} | " + " | ".join(row) + " |")
    return L + [""]


def enb_row(name: str, e: dict) -> str:
    if "pr" not in e:
        return f"| {name} | {e.get('k', '-')} | {e.get('n', '-')} | - | - | - | - | - |"
    return (f"| {name} | {e['k']} | {e['n']} | {e['pr']:.2f} | {e['entropy']:.2f} | {e['top_share'] * 100:.0f} % | {e['mean_abs_corr']:.2f} | "
            f"{e.get('start', '')}..{e.get('end', '')} |")


def corr_tables(res: dict) -> list[str]:
    c = res["corr"]
    L = ["### Correlation structure", ""]
    L += matrix(c["long"]["full"]["corr"], "U_long sleeves, full window (2021-06..2026-12, UTC days)")
    L += matrix(c["long"]["is"]["tail_btc"]["corr"], "U_long, worst 10 % BTC days (llm_in_sample)")
    L += matrix(c["long"]["is"]["tail_spx"]["corr"], "U_long, worst 10 % S&P sessions (llm_in_sample, trading clock)")
    L += matrix(c["spread_R"]["pairwise"], "Spread era, case R, pairwise-complete (N in brackets)", c["spread_R"]["n"])
    L += ["#### Effective number of bets (eigenvalues of the correlation matrix)", "",
          "| set | k | days | ENB (participation ratio) | ENB (entropy) | first eigenvalue share | mean abs corr | window |",
          "|---|---|---|---|---|---|---|---|"]
    for s in ("full", "is", "ho"):
        L.append(enb_row(f"U_long {s}", c["long"][s]["enb"]))
        L.append(enb_row(f"U_long {s}: worst 10 % BTC days", c["long"][s]["tail_btc"]))
        L.append(enb_row(f"U_long {s}: worst 10 % S&P sessions", c["long"][s]["tail_spx"]))
    for case in ("R", "UB"):
        sp = c[f"spread_{case}"]
        L.append(enb_row(f"spread era {case}, 7 sleeves (>= 120 d)", sp["enb7"]))
        L.append(enb_row(f"spread era {case}, 7 sleeves, worst 10 % BTC", sp["tail_btc_enb7"]))
        L.append(enb_row(f"spread era {case}, 7 sleeves, worst 10 % S&P", sp["tail_spx_enb7"]))
        L.append(enb_row(f"spread era {case}, all 9 ⚠", sp["enb9"]))
    L += ["", "#### Rolling 90-day correlation (average over pairs; per-pair p05 / median / p95 in results.json)", "",
          "| set | median of the average | max | max date | min |", "|---|---|---|---|---|"]
    for name, rs in (("U_long", c["long"]["rolling90"]), ("spread era R", c["spread_R"]["rolling90"])):
        a = rs.get("avg", {})
        L.append(f"| {name} | {_n(a.get('median'))} | {_n(a.get('max'))} | {a.get('max_date', '-')} | {_n(a.get('min'))} |")
    L += ["", "| pair (U_long) | n | p05 | median | p95 | max (date) |", "|---|---|---|---|---|---|"]
    for k, v in c["long"]["rolling90"]["pairs"].items():
        L.append(f"| {k} | {v['n']} | {v['p05']:+.2f} | {v['median']:+.2f} | {v['p95']:+.2f} | {v['max']:+.2f} ({v['max_date']}) |")
    L += ["", "#### Market exposure (corr with BTC on UTC days and with the S&P on the trading clock; mean on the worst 10 % days)", "",
          "| sleeve:case | corr BTC [95 % CI] (n) | tail BTC bp (t) vs other | corr S&P [CI] (n) | tail S&P bp (t) vs other |",
          "|---|---|---|---|---|"]
    for case in ("R", "UB"):
        for s, r in c[f"market_{case}"].items():
            b, x = r["btc"], r["spx"]
            L.append(f"| {s}:{case} | {b['corr']:+.2f} [{b['ci'][0]:+.2f}, {b['ci'][1]:+.2f}] ({b['n']}) | {b['tail_mean_bp']:+.1f} ({_n(b['tail_t'])}) vs "
                     f"{b['other_mean_bp']:+.1f} | {x['corr']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}] ({x['n']}) | "
                     f"{x['tail_mean_bp']:+.1f} ({_n(x['tail_t'])}) vs {x['other_mean_bp']:+.1f} |")
    return L + [""]


def alloc_table(res: dict, uni: str) -> list[str]:
    L = [f"### Portfolios, {uni} (Sharpe ex T-bill; DSR at N = {res['trials']['N']})", "",
         "| config | tag | CAGR | vol | Sharpe | Sharpe rf0 | IS | HO | Sortino | MaxDD | Calmar | CAGR IS / HO | turnover /yr | cost bp/yr | gross | DR | DSR full | DSR IS |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in res["configs"].items():
        if not k.startswith(uni + ":"):
            continue
        m = r["metrics"]
        f = m["full"]
        d = r.get("dsr") or {}
        L.append(f"| {k} | {r['cf'].get('tag')} | {_p(f['cagr'])} | {_p(f['vol'])} | {_n(f['sharpe'])} | {_n(f['sharpe0'])} | {_sh(m, 'is')} | {_sh(m, 'ho')} | "
                 f"{_n(f['sortino'])} | {_p(f['maxdd'])} | {_n(f['calmar'])} | {_p((m.get('is') or {}).get('cagr'))} / {_p((m.get('ho') or {}).get('cagr'))} | "
                 f"{_n(r.get('turnover_py'))} | {_n(r.get('cost_bp_py'), 1)} | {_n(r.get('gross_mean'))} | {_n(r.get('dr_mean'))} | "
                 f"{_n((d.get('full') or {}).get('dsr'), 3)} | {_n((d.get('is') or {}).get('dsr'), 3)} |")
    return L + [""]


def weights_table(res: dict) -> list[str]:
    L = ["### Weights (mean start-of-day weight; mean risk share at rebalances; last target)", ""]
    for k in ("long:M7", "spread:M7:R", "spread:M7:UB", "spread:M7:S"):
        r = res["configs"][k]
        L += [f"**{k}** (base method {r['cf']['method']}, last rebalance {r.get('w_last_date')})", "",
              "| sleeve | mean w | mean risk share | last w |", "|---|---|---|---|"]
        for s, w in (r.get("w_mean") or {}).items():
            L.append(f"| {s} | {_n(w, 3)} | {_p((r.get('risk_share_mean') or {}).get(s))} | {_n((r.get('w_last') or {}).get(s, 0.0), 3)} |")
        L.append("")
    return L


def tests_table(res: dict) -> list[str]:
    L = ["### Hypothesis tests (paired circular block bootstrap of the Sharpe difference, 10-day blocks, one-sided)", "",
         "| id | comparison | segment | Sharpe a | Sharpe b | diff | p | CI 95 % | CAGR a | CAGR b | MaxDD a | MaxDD b |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    names = {"H-SPC-2": "M7 vs BENCH (U_long)", "H-SPC-3": "M7 vs best single sleeve at 10 % vol (U_long)",
             "H-SPC-5": "M7 UB vs M7 R (U_spread)", "H-SPC-6": "best risk-based vs EW (U_long)", "H-SPC-7": "M7 vs M7 without SPECA (U_long)"}

    def rows(hid, name, t):
        for s, v in t.items():
            L.append(f"| {hid} | {name} | {s} | {_n(v['sharpe_a'])} | {_n(v['sharpe_b'])} | {v['diff']:+.2f} | {v['p']:.3f} | "
                     f"[{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}] | {_p(v['cagr_a'])} | {_p(v['cagr_b'])} | {_p(v['maxdd_a'])} | {_p(v['maxdd_b'])} |")

    for hid, t in res["tests"].items():
        if hid == "H-SPC-4":
            for case in ("R", "S"):
                rows(hid, f"M7 all 9 vs M7 CORE+SPECA+SPECB (case {case})", t[case])
        else:
            rows(hid, names[hid], t)
    L += ["", "Descriptive pairs (no hypothesis):", "", "| comparison | segment | Sharpe a | Sharpe b | diff | p | CAGR a | CAGR b |", "|---|---|---|---|---|---|---|---|"]
    for name, t in res["desc_tests"].items():
        for s, v in t.items():
            L.append(f"| {name} | {s} | {_n(v['sharpe_a'])} | {_n(v['sharpe_b'])} | {v['diff']:+.2f} | {v['p']:.3f} | {_p(v['cagr_a'])} | {_p(v['cagr_b'])} |")
    L += ["", "### Verdicts", "", "| id | verdict | note |", "|---|---|---|"]
    for k, (v, note) in res["verdicts"].items():
        L.append(f"| {k} | **{v}** | {note} |")
    L += ["", "### PBO (CSCV, 16 blocks, M1-M7)", ""]
    for k, v in res["deflation"]["pbo"].items():
        L.append(f"- {k}: {json.dumps(v)}")
    return L + [""]


def stress_tables(res: dict) -> list[str]:
    L = ["### Stress of the best portfolios", ""]
    for cid, s in res["stress"].items():
        L += [f"**{cid}**", "", "| window (days) | return | dates | by sleeve (pp of equity) |", "|---|---|---|---|"]
        for k, w in s["worst_windows"].items():
            L.append(f"| {k} | {_p(w['ret'], 2)} | {w['start']}..{w['end']} | {', '.join(f'{a} {b:+.2f}' for a, b in w['by_sleeve_pct'].items())} |")
        e = s["maxdd_episode"]
        L.append(f"| MaxDD episode | {_p(-e['dd'], 2)} | {e['peak']}..{e['trough']} | {', '.join(f'{a} {b:+.2f}' for a, b in e['by_sleeve_pct'].items())} |")
        co = s["co_loss"]
        L += ["", (f"- Co-loss days (>= 75 % of >= 3 active held sleeves lose): {co['days']} of {co['of']}; portfolio mean {_n(co['port_mean_bp'], 1)} bp "
              f"vs {_n(co['port_mean_other_bp'], 1)} bp on other days; worst {co['worst_day']} {_p(co['worst_ret'], 2)}; share of all losses {_p(co['share_of_losses'])}; "
              f"independence baseline (per-sleeve circular shifts) {co['indep_mean']:.0f} days (p95 {co['indep_p95']:.0f}), p(excess) {co['p_excess']:.3f}."),
              (f"- Correlation spike: rolling-90d average pairwise corr max {_n(s['corr_spike'].get('max'))} on {s['corr_spike'].get('max_date')} "
              f"(median {_n(s['corr_spike'].get('median'))}); portfolio over that window {_p(s['corr_spike'].get('port_ret_window'), 2)}, "
              f"Sharpe {_n(s['corr_spike'].get('port_sharpe_window'))}."),
              "- Contribution (sum of daily w x r, pp of equity), full: " + ", ".join(f"{a} {b:+.1f}" for a, b in s["contrib_pp"].items()),
              "- IS: " + ", ".join(f"{a} {b:+.1f}" for a, b in s["contrib_pp_seg"]["is"].items()) + "; HO: "
              + ", ".join(f"{a} {b:+.1f}" for a, b in s["contrib_pp_seg"]["ho"].items()),
              ""]
    L += ["#### Leave-one-out (M7 without the sleeve; same base method and vol target)", "",
          "| config | Sharpe | IS | HO | CAGR | MaxDD | Δ Sharpe vs M7 |", "|---|---|---|---|---|---|---|"]
    for uni, base in (("long", "long:M7"), ("spread", "spread:M7:R")):
        b = res["configs"][base]["metrics"]["full"]["sharpe"]
        for k, r in res["configs"].items():
            if k.startswith(tuple(uni + x for x in (":M7_LOO", ":M7_NO", ":M7_COST"))):
                m = r["metrics"]
                f = m["full"]
                L.append(f"| {k} | {_n(f['sharpe'])} | {_sh(m, 'is')} | {_sh(m, 'ho')} | {_p(f['cagr'])} | {_p(f['maxdd'])} | {f['sharpe'] - b:+.2f} |")
    return L + [""]


def live_table(res: dict) -> list[str]:
    lv = res["live"]
    L = [f"### Live-limit translation (research only; $2 worst case through a 12 % one-leg gap = ${lv['leg_max_usd']:.1f} a leg)", ""]
    for cid, b in lv["books"].items():
        L += [f"**{cid}** (target of {b['date']}, gross {b['gross']:.2f}x)", "", "| sleeve | weight | $ at $400 gross | binding limit | venue |", "|---|---|---|---|---|"]
        for s, r in b["rows"].items():
            L.append(f"| {s} | {r['w']:.3f} | {r['usd_at_400_gross']:.0f} | {r['binding']} | {lv['venue'].get(s, '')} |")
        L.append("")
    return L


def tables(res: dict) -> str:
    L = [f"# SPREADSC tables ({res['as_of']}; N = {res['trials']['N']} = {res['trials']['prior']} + {res['trials']['phase_c']})", "",
         f"Selection (llm_in_sample Sharpe, case R): {json.dumps(res['selection'])}", ""]
    L += sleeve_table(res) + corr_tables(res) + alloc_table(res, "long") + alloc_table(res, "spread") + weights_table(res)
    L += tests_table(res) + stress_tables(res) + live_table(res)
    L += ["### Gate cards (econ-gate-v1)", ""] + [f"- {k}: {v['summary']}" for k, v in res["cards"].items()]
    return "\n".join(L) + "\n"
