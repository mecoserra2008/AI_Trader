"""RELX-R3a: verdicts, result rows (hypotheses_results.jsonl) and the tables file. Registered 3942952.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.relx_r3a_record verdicts   -> data/research/relx_r3a/verdicts.json
    ... tables                                                                             -> research/reports/relx_r3a_tables_2026-12-21.md
    ... record        (run under governor.py lock results)
"""

from __future__ import annotations

import argparse
import json
import math

from ai_trader.research import relx_r3a_core as C
from ai_trader.research.trb_run import _f

RES = C.OUT / "res"
STD_IDS = ("H-RELX-R3a-1", "H-RELX-R3a-2", "H-RELX-R3a-4")
ALL_IDS = ("H-RELX-R3a-1", "H-RELX-R3a-2", "H-RELX-R3a-3", "H-RELX-R3a-4")
BARS_YR = {"H-RELX-R3a-1": 2190, "H-RELX-R3a-2": 2190, "H-RELX-R3a-3": 2190}
DATA = ("RELX-R3a (registered 3942952): TRB 4h panel (universe C, TRX ew_lev), RELX-R2a ls_lake / feat_4h / bars_1h / funding; "
        "LS_mkt = mean per-major ls_z (>= 10 majors) from 2021-11-08; costs taker 5.5 bp + ALTWK half-spread, maker 2.0 bp with "
        "trade-through fills (R3a-4), funding; edge 2026-12-18 21:00 UTC")
REPORT = C.R.ROOT / "research" / "reports"


def load(h: str) -> dict:
    return json.loads((RES / f"{h}.json").read_text(encoding="utf-8"))


def verdicts() -> dict:
    R = {h: load(h) for h in ALL_IDS}
    out = {}
    for tag in ("x1", "x1.5"):
        ev = {h: R[h]["res"][tag] for h in STD_IDS}
        hp = C.holm_std(ev)
        out[tag] = {h: C.std_verdict(ev[h], hp[h]) for h in STD_IDS}
        out[tag]["H-RELX-R3a-3"] = R["H-RELX-R3a-3"]["verdict"] if tag == "x1" else None
    out["passing_std"] = [h for h in STD_IDS if out["x1"][h]["std"]]
    (C.OUT / "verdicts.json").write_text(json.dumps(_f(out), indent=1), encoding="utf-8")
    print(json.dumps(_f({h: {k: out["x1"][h][k] for k in ("llm_in_sample", "clean_holdout", "std")} if h in STD_IDS else out["x1"][h]
                         for h in ALL_IDS})))
    return out


def _g(x, nd=3, scale=1.0):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x * scale:.{nd}f}"


def _pct(x):
    return "n/a" if x is None else f"{x:.3f}"


def std_rows(h: str, e: dict, v: dict, unit_bp: bool) -> list[str]:
    sc = 1e4 if unit_bp else 1.0
    IS, HO = C.SEGS
    w, pi, ph = e["wf_is"], e["picked_is"], e["picked_ho"]
    vb = e.get("vs_base")
    vb_is = vb[IS]["sharpe"] if vb else None
    vb_ho = vb[HO]["sharpe"] if vb else None
    return [(f"| {h} | {e['pick_is']} | {_g(w.get('mean'), 2, sc)} | {_g(w.get('t'), 2)} | {_g(v['holm_p'], 3)} | {_g(w.get('sharpe_ann'), 2)} "
            f"| {_g(pi.get('sharpe_ann'), 2)} | {_g(ph.get('mean'), 2, sc)} | {_g(ph.get('t'), 2)} | {_g(ph.get('sharpe_ann'), 2)} "
            f"| {_g(e['dsr']['dsr'], 2)} ({_g(e['dsr_n_all']['dsr'], 2)}) | {_pct(e['pbo'].get('pbo'))} "
            f"| {_g(vb_is['diff'] if vb_is else None, 4)} (p {_g(vb_is['p_gt'] if vb_is else None, 3)}) / {_g(vb_ho['diff'] if vb_ho else None, 4)} "
            f"| {''.join('Y' if v['parts'][k] else 'n' for k in ('is', 'ho', 'dsr', 'pbo', 'beats_base'))} | {v[IS]} / {v[HO]} |")]


def decomp_rows(name: str, d: dict, scale: float = 1.0) -> list[str]:
    rows = []
    for s in C.SEGS:
        x = d[s]
        pdv = x["per_day"]
        rows.append(f"| {name} | {s} | {x['days']} | {_g(pdv.get('gross'), 3, scale)} | {_g(pdv.get('fees'), 3, scale)} | "
                    f"{_g(pdv.get('spread'), 3, scale)} | {_g(pdv.get('spread_captured', 0.0), 3, scale)} | {_g(pdv.get('funding'), 3, scale)} | "
                    f"{_g(pdv.get('net'), 3, scale)} |")
    return rows


def tables() -> str:
    V = json.loads((C.OUT / "verdicts.json").read_text(encoding="utf-8"))
    R = {h: load(h) for h in ALL_IDS}
    L = ["# RELX-R3a tables (2026-12-21)", "", ("Companion to [relx_r3a_2026-12-21.md](relx_r3a_2026-12-21.md). Units: daily net in book risk "
         "units (R3a-1 / R3a-3 TRB: TRB units; R3a-2: fraction of capital at 1x notional, shown x 1e4 = bp; R3a-4: risk units "
         "with leg notional 1e-3 / sigma_1h, shown x 1e4). Sharpe annualised from daily (sqrt 365) unless 'per bar'."), ""]
    for tag in ("x1", "x1.5"):
        L += [f"## T1. std summary, costs {tag}", "",
              ("| id | IS pick | WF IS mean/day (x1e4) | WF IS t | Holm p | WF IS Sharpe | picked IS Sharpe | HO mean/day (x1e4) | HO t | "
              "HO Sharpe | DSR (N=11) | PBO | vs baseline Sharpe diff per bar/day IS (p) / HO | parts is/ho/dsr/pbo/base | verdict IS / HO |"),
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for h in STD_IDS:
            L += std_rows(h, R[h]["res"][tag], V[tag][h], True)
        L.append("")
    # variants
    L += ["## T2. Grid variants (daily net, costs x1)", "", "| id | variant | IS mean x1e4 | IS t | IS Sharpe | HO mean x1e4 | HO t | HO Sharpe |",
          "|---|---|---|---|---|---|---|---|"]
    for h in STD_IDS:
        for n, v in R[h]["res"]["x1"]["variants"].items():
            a, b = v[C.SEGS[0]], v[C.SEGS[1]]
            L.append(f"| {h} | {n} | {_g(a.get('mean'), 2, 1e4)} | {_g(a.get('t'), 2)} | {_g(a.get('sharpe_ann'), 2)} | {_g(b.get('mean'), 2, 1e4)} | "
                     f"{_g(b.get('t'), 2)} | {_g(b.get('sharpe_ann'), 2)} |")
    L.append("")
    # R3a-1 books
    e = R["H-RELX-R3a-1"]["res"]["x1"]
    L += ["## T3. R3a-1 books (gated vs ungated; costs x1)", "", "| book | segment | Sharpe | CVaR95 daily | MDD @10 % vol |", "|---|---|---|---|---|"]
    for k, v in e["books"].items():
        for s in C.SEGS:
            L.append(f"| {k} | {s} | {_g(v[s].get('sharpe_ann'), 2)} | {_g(v[s].get('cvar95'), 3)} | {_g(v[s].get('mdd_10vol'), 3)} |")
    cd = e["cvar_daily"]
    L += ["", (f"Daily CVaR95 gated ({e['pick_is']}) minus ungated: IS {_g(cd[C.SEGS[0]]['cvar95']['diff'], 4)} (p_gt {_g(cd[C.SEGS[0]]['cvar95']['p_gt'], 3)}, "
          f"CI90 {[round(x, 4) for x in cd[C.SEGS[0]]['cvar95']['ci90']]}), HO {_g(cd[C.SEGS[1]]['cvar95']['diff'], 4)} (p_gt {_g(cd[C.SEGS[1]]['cvar95']['p_gt'], 3)}). "
          f"Gate stats: {json.dumps(R['H-RELX-R3a-1']['gate_stats'])}; LS_mkt shares: {json.dumps(R['H-RELX-R3a-1']['ls_mkt_share'])}."), ""]
    # R3a-2 base
    e2 = R["H-RELX-R3a-2"]["res"]["x1"]
    L += ["## T4. R3a-2 vs buy-and-hold 50/50 BTC + ETH (costs x1)", "", "| book | segment | mean/day x1e4 | t | Sharpe | CVaR95 | MDD @10 % vol |",
          "|---|---|---|---|---|---|---|"]
    for s in C.SEGS:
        b = e2["base"][s]
        L.append(f"| buy-and-hold | {s} | {_g(b.get('mean'), 2, 1e4)} | {_g(b.get('t'), 2)} | {_g(b.get('sharpe_ann'), 2)} | {_g(b.get('cvar95'), 4)} | {_g(b.get('mdd_10vol'), 3)} |")
        for n, v in e2["variants"].items():
            x = v[s]
            L.append(f"| {n} | {s} | {_g(x.get('mean'), 2, 1e4)} | {_g(x.get('t'), 2)} | {_g(x.get('sharpe_ann'), 2)} | {_g(x.get('cvar95'), 4)} | {_g(x.get('mdd_10vol'), 3)} |")
    L += ["", f"Position shares: {json.dumps(R['H-RELX-R3a-2']['position_shares'])}.", ""]
    # R3a-3
    r3 = R["H-RELX-R3a-3"]
    L += ["## T5. R3a-3 left-tail sizing vs constant risk", "", "| costs | book | segment | Sharpe sized / const (daily) | Sharpe diff per bar (p_gt / p_lt) | MDD diff daily (sized - const) | MDD @10 % vol sized / const |",
          "|---|---|---|---|---|---|---|"]
    for tag, rr in r3["res"].items():
        for b, v in rr.items():
            for s in C.SEGS:
                bs = v["bars"][s]["sharpe"]
                L.append(f"| {tag} | {b} | {s} | {_g(v['sized'][s].get('sharpe_ann'), 2)} / {_g(v['const'][s].get('sharpe_ann'), 2)} | {_g(bs['diff'], 4)} "
                         f"({_g(bs['p_gt'], 3)} / {_g(bs['p_lt'], 3)}) | {_g(v['daily_mdd'][s]['mdd']['diff'], 3)} | {_g(v['sized'][s].get('mdd_10vol'), 3)} / "
                         f"{_g(v['const'][s].get('mdd_10vol'), 3)} |")
    L += ["", "QR fits (tau 0.05 of the 24h z-return on [1, ls_z, fpct]), every 4th quarter shown:", "", "| from | b0 | b_ls_z | b_fpct | rows | q_hat 1/50/99 % |", "|---|---|---|---|---|---|"]
    from datetime import UTC, datetime
    for f in r3["fits"][::4] + [r3["fits"][-1]]:
        L.append(f"| {datetime.fromtimestamp(f['from_ms'] / 1000, UTC).date()} | {f['beta'][0]:.3f} | {f['beta'][1]:.3f} | {f['beta'][2]:.3f} | {f['rows']} | "
                 f"{', '.join(f'{x:.2f}' for x in f['qhat_q'])} |")
    L += ["", f"Multiplier: {json.dumps(r3['mult_stats'])}.", ""]
    # R3a-4
    r4 = R["H-RELX-R3a-4"]
    L += ["## T6. R3a-4 trades (name legs; bp of leg notional; costs x1)", "",
          "| variant | segment | trades | net bp | gross bp | fee bp | spread paid bp | spread captured bp | t | hit | hold h | exit band/time/nan |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, tr in r4["trades"].items():
        for s in C.SEGS:
            x = tr.get(s, {"n": 0})
            if not x.get("n"):
                L.append(f"| {k} | {s} | 0 | | | | | | | | | |")
                continue
            w = x["exit_why"]
            L.append(f"| {k} | {s} | {x['n']} | {_g(x['mean_net_bp'], 2)} | {_g(x['mean_gross_bp'], 2)} | {_g(x['mean_fee_bp'], 2)} | {_g(x['mean_spread_paid_bp'], 2)} | "
                     f"{_g(x['mean_spread_cap_bp'], 2)} | {_g(x['t_net'], 2)} | {_g(x['hit'], 2)} | {_g(x['mean_hold_h'], 1)} | {w['band']:.2f}/{w['time']:.2f}/{w['nan']:.2f} |")
    L += ["", "Signals / fills / cancels: " + json.dumps(r4["fill_stats"]), "", "Matched mom24 bands: " + json.dumps(r4["matched_bands"]), ""]
    # decompositions
    L += ["## T7. P&L decomposition per day (book units; R3a-2 and R3a-4 x1e4)", "", "| book | segment | days | gross | fees | spread paid | spread captured | funding | net |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, d in R["H-RELX-R3a-1"]["decomp"].items():
        L += decomp_rows(f"R3a-1 {k}", d)
    for k, d in R["H-RELX-R3a-2"]["decomp"].items():
        L += decomp_rows(f"R3a-2 {k}", d, 1e4)
    for k, d in r3["decomp"].items():
        L += decomp_rows(f"R3a-3 {k}", d)
    for k, d in r4["decomp"].items():
        L += decomp_rows(f"R3a-4 {k}", d, 1e4)
    L.append("")
    txt = "\n".join(L)
    (REPORT / "relx_r3a_tables_2026-12-21.md").write_text(txt, encoding="utf-8")
    return txt


def record() -> None:
    from ai_trader.research.hypotheses import record as rec

    V = json.loads((C.OUT / "verdicts.json").read_text(encoding="utf-8"))
    R = {h: load(h) for h in ALL_IDS}
    for h in STD_IDS:
        e, v, e15, v15 = R[h]["res"]["x1"], V["x1"][h], R[h]["res"]["x1.5"], V["x1.5"][h]
        base = {"pick_is": e["pick_is"], "picks": [p["pick_name"] for p in e["picks"]], "holm_p_m3": v["holm_p"], "std": v["std"], "parts": v["parts"],
                "dsr": e["dsr"]["dsr"], "dsr_n11": e["dsr_n_all"]["dsr"], "pbo": e["pbo"].get("pbo"), "std_at_1.5x_cost": v15["std"],
                "decomp_picked": R[h]["decomp"].get(e["pick_is"]) if h != "H-RELX-R3a-1" else {"ungated": R[h]["decomp"]["ungated"], "gated": R[h]["decomp"][e["pick_is"]]}}
        IS, HO = C.SEGS
        rec(h, IS, v[IS], {**base, "wf_is": e["wf_is"], "picked_is": e["picked_is"], "vs_base": (e.get("vs_base") or {}).get(IS),
                           "wf_is_1.5x": e15["wf_is"]}, note="RELX-R3a std (walk-forward IS stream, Holm m = 3)", data=DATA)
        rec(h, HO, v[HO], {**base, "picked_ho": e["picked_ho"], "vs_base": (e.get("vs_base") or {}).get(HO), "ho_one_sided_p": v["ho_one_sided_p"],
                           "picked_ho_1.5x": e15["picked_ho"]}, note="RELX-R3a std; recorded HO 'supports' needs the D7a one-sided p < 0.05", data=DATA)
    r3 = R["H-RELX-R3a-3"]
    v3 = r3["verdict"]
    for s in C.SEGS:
        m = {b: {"bars_sharpe_diff": r3["res"]["x1"][b]["bars"][s]["sharpe"], "daily_mdd_diff": r3["res"]["x1"][b]["daily_mdd"][s]["mdd"],
                 "sized": r3["res"]["x1"][b]["sized"][s], "const": r3["res"]["x1"][b]["const"][s],
                 "bars_sharpe_diff_1.5x": r3["res"]["x1.5"][b]["bars"][s]["sharpe"]} for b in r3["res"]["x1"]}
        rec("H-RELX-R3a-3", s, v3[s], {**m, "mult_stats": r3["mult_stats"], "verdict_detail": v3}, note="RELX-R3a-3 (both books must hold)", data=DATA)
    print("recorded")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["verdicts", "tables", "record"])
    a = ap.parse_args()
    {"verdicts": verdicts, "tables": tables, "record": record}[a.cmd]()


if __name__ == "__main__":
    main()
