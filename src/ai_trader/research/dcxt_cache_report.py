"""DCXT Part C report: registered pooled tests (H-DCXT-C1..C6), the per-cell decision rule (H-DCXT-C7), tables, verdicts.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.dcxt_cache_report [--record]
Outputs: data/research/dcxt/eval/summary_C.json, research/reports/dcxt_c_tables_2026-12-20.md. Verdicts go to
research/hypotheses_results.jsonl only with --record (once per hypothesis x segment).
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime

import numpy as np
from scipy.stats import binomtest, norm

from ai_trader.research import dcx_eval as E
from ai_trader.research import dcxt_cache as C
from ai_trader.research import dcxt_report as R

EVAL = C.EVAL
REP = R.REP
TABLES = REP / "dcxt_c_tables_2026-12-20.md"
SUMMARY = EVAL / "summary_C.json"
HOLDOUT_SYMS = {"BC": ("USOIL.F", "UKBRENT.F", "EURUSD"), "TC": ("EURUSD", "NAS100")}


def load_cell(set_: str, sym: str, tf: str, comm: str, spr: str = "S1") -> dict | None:
    p = EVAL / f"{C.prefix(set_, sym, comm, spr)}_{tf}.json"
    return json.loads(p.read_text(encoding="utf-8"))["cells"]["SYM"] if p.exists() else None


def gather() -> dict:
    G = {}
    for set_, syms in (("BC", C.BC_SYMS), ("TC", C.TC_SYMS)):
        for s in syms:
            for tf in C.TFS:
                v = {"C6": load_cell(set_, s, tf, "C6"), "C0": load_cell(set_, s, tf, "C0")}
                if set_ == "BC":
                    v["S2"] = load_cell(set_, s, tf, "C6", "S2")
                if v["C6"]:
                    G[(set_, s, tf)] = v
    return G


def meta_cal(items: list[tuple[list[int], list[float]]]) -> tuple[np.ndarray, np.ndarray]:
    """Equal weight over the cells active on each calendar day (registered pooling)."""
    acc: dict[int, list[float]] = {}
    for days, ser in items:
        if days is None or ser is None:
            continue
        for d, x in zip(days, ser):
            acc.setdefault(int(d), []).append(float(x))
    if not acc:
        return np.zeros(0, int), np.zeros(0)
    ks = np.array(sorted(acc))
    return ks, np.array([np.mean(acc[k]) for k in ks])


def tstat(x: np.ndarray) -> dict:
    out = R.tstat(x)
    out["p_one"] = E.p_one(out["t"]) if np.isfinite(out["t"]) else float("nan")
    return out


def holm(p: list[float]) -> list[float]:
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    adj = np.full(len(p), np.nan)
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(p[idx])]
    m, run = len(order), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i]))
        adj[i] = run
    return adj.tolist()


def pooled_tests(G: dict) -> dict:
    T = {}
    for set_, (ii, e0) in (("BC", ("H-DCXT-C1", "H-DCXT-C1a")), ("TC", ("H-DCXT-C2", "H-DCXT-C2a"))):
        cells = [v["C6"] for k, v in G.items() if k[0] == set_]
        wi = [c for c in cells if c["with_is"]]
        for hid, gi, gh in ((ii, lambda c: c["families"]["II"]["series"]["k5_oos"], lambda c: c["families"]["II"]["series"]["final_ho"]),
                            (e0, lambda c: c["fixed"]["II"]["series_is"], lambda c: c["fixed"]["II"]["series_ho"])):
            di, xi = meta_cal([(c["abs_days"]["is"], gi(c)) for c in wi])
            dh, xh = meta_cal([(c["abs_days"]["ho"], gh(c)) for c in wi if len(c["abs_days"]["ho"])])
            T[hid] = {"is": {**tstat(xi), "n_cells": len(wi)},
                      "ho": {**tstat(xh), "n_cells": sum(1 for c in wi if len(c["abs_days"]["ho"])),
                             "first_day": str(datetime.fromtimestamp(int(dh[0]) * 86400, UTC).date()) if len(dh) else None,
                             "last_day": str(datetime.fromtimestamp(int(dh[-1]) * 86400, UTC).date()) if len(dh) else None}}
            # secondary (flagged, not a verdict): late25 of every cell, pooled by position (each cell's own late25 window)
            l_s = R.meta([(c["late25"]["families"]["II"]["series"]["k5_oos"] if hid == ii else c["late25"]["fixed"]["II"]["series_is"]) for c in cells])
            l_h = R.meta([(c["late25"]["families"]["II"]["series"]["final_ho"] if hid == ii else c["late25"]["fixed"]["II"]["series_ho"]) for c in cells])
            T[hid]["late25"] = {"sel": R.tstat(l_s), "test": R.tstat(l_h)}
    bc = [(k, v["C6"]) for k, v in G.items() if k[0] == "BC" and v["C6"]["with_is"]]
    tc = [(k, v["C6"]) for k, v in G.items() if k[0] == "TC" and v["C6"]["with_is"]]
    for lab, cells in (("", bc), ("TC_", tc)):
        for seg in ("is", "ho"):
            v = []
            for _, c in cells:
                f = c["families"]["I"]
                m, se, n = f["schemes"]["K5"]["trade_mean"] if seg == "is" else f["final_ho"]["trade_mean"]
                if n and n >= 5 and np.isfinite(se) and se > 0:
                    v.append((m, se))
            T.setdefault(lab + "H-DCXT-C3", {})[seg] = R.pooled_diff(v)
            rows, per = [], {}
            for k, c in cells:
                o = c["overshoot"]
                a, b = o["kl1.5"].get(f"{seg}_aligned", {}), o["kl1.5_null"].get(f"{seg}_aligned", {})
                if a.get("n", 0) >= 10 and b.get("n", 0) >= 10 and np.isfinite(a.get("se", np.nan)) and np.isfinite(b.get("se", np.nan)):
                    d, se = a["nu"] - b["nu"], math.hypot(a["se"], b["se"])
                    rows.append((d, se))
                    per[f"{k[1]}_{k[2]}"] = {"real": a["nu"], "null": b["nu"], "n": a["n"]}
            T.setdefault(lab + "H-DCXT-C4", {})[seg] = {**R.pooled_diff(rows), "per_cell": per}
            v, per = [], {}
            for k, c in cells:
                e = c["overshoot"]["kl1.5"].get(f"{seg}_all", {})
                if "pb_d" in e and np.isfinite(e.get("pb_d_se", np.nan)) and e["pb_d_se"] > 0:
                    v.append((e["pb_d"], e["pb_d_se"]))
                    per[f"{k[1]}_{k[2]}"] = e["skill_null"]
            T.setdefault(lab + "H-DCXT-C5", {})[seg] = {**R.pooled_diff(v), "skill_null_per_cell": per}
            w = l_ = 0
            ldc, lcu = [], []
            for _, c in cells:
                d = c["detection"].get(seg)
                if d:
                    w += d["cu_first"]
                    l_ += d["dc_first_or_miss"]
                    ldc.append(d["lag_dc_med_bars"])
                    lcu.append(d["lag_cu_med_bars"] if d["lag_cu_med_bars"] is not None else np.nan)
            p = binomtest(w, w + l_, 0.5, alternative="greater").pvalue if w + l_ else float("nan")
            T.setdefault(lab + "H-DCXT-C6", {})[seg] = {"cu_first": w, "dc_first_or_miss": l_, "share": w / (w + l_) if w + l_ else None,
                                                        "p": float(p), "med_lag_dc": float(np.nanmedian(ldc)) if ldc else None,
                                                        "med_lag_cu": float(np.nanmedian(lcu)) if lcu else None}
    return T


def decision_rule(G: dict) -> dict:
    rows = []
    for (set_, s, tf), v in G.items():
        c = v["C6"]
        if not c["with_is"]:
            rows.append({"cell": f"{set_}_{s}_{tf}", "with_is": False})
            continue
        f = c["families"]["II"]
        k5 = f["schemes"]["K5"]
        r = {"cell": f"{set_}_{s}_{tf}", "with_is": True, "k5_sharpe": k5["sharpe"], "k5_t": k5["t_nw"], "p": k5["p_one"], "dsr": k5.get("dsr"),
             "cpcv_med": f["schemes"]["CPCV"]["median"], "pbo": f["pbo"], "k5_trades": k5["trades"],
             "has_ho": bool(len(c["abs_days"]["ho"])), "ho_t": f["final_ho"]["t_nw"], "ho_sharpe": f["final_ho"]["sharpe"],
             "ho_trades": f["final_ho"]["trades"], "ho_mean": float(np.mean(f["series"]["final_ho"])) if f["series"]["final_ho"] else float("nan")}
        if set_ == "BC" and v.get("S2"):
            r["s2_k5_sharpe"] = v["S2"]["families"]["II"]["schemes"]["K5"]["sharpe"]
        rows.append(r)
    ok = [r for r in rows if r["with_is"]]
    adj = holm([r["p"] for r in ok])
    for r, a in zip(ok, adj):
        r["p_holm"] = a
        r["i"] = bool(np.isfinite(a) and a < 0.05)
        r["ii"] = bool(r["dsr"] is not None and r["dsr"] >= 0.95)
        r["iii"] = bool(r["cpcv_med"] > 0 and np.isfinite(r["pbo"]) and r["pbo"] < 0.5)
        r["iv"] = bool(r["cell"].startswith("TC") or (r.get("s2_k5_sharpe", -1) > 0))
        r["pass_is"] = r["i"] and r["ii"] and r["iii"] and r["iv"]
        r["v"] = bool(r["has_ho"] and np.isfinite(r["ho_t"]) and r["ho_t"] > 1.645)
    passing = [r for r in ok if r["pass_is"]]
    mean_k5 = float(np.mean([r["k5_sharpe"] for r in ok])) if ok else float("nan")
    v_is = "supports" if passing else ("contradicts" if mean_k5 < 0 else "inconclusive")
    ho_c = [r for r in passing if r["has_ho"]]
    if any(r["v"] for r in ho_c):
        v_ho = "supports"
    elif ho_c and all(not (r["ho_mean"] > 0) for r in ho_c):
        v_ho = "contradicts"
    else:
        v_ho = "inconclusive"
    return {"cells": rows, "n_cells": len(ok), "n_pass_is": len(passing), "mean_k5_sharpe": mean_k5, "verdict_is": v_is, "verdict_ho": v_ho,
            "n_holm_sig": sum(r["i"] for r in ok), "min_p": float(np.nanmin([r["p"] for r in ok])) if ok else float("nan"),
            "n_dsr95": sum(r["ii"] for r in ok), "n_cpcv_pbo": sum(r["iii"] for r in ok), "n_ho_pass_any": sum(r["v"] for r in ok)}


def verdicts(T: dict, Dr: dict) -> dict:
    out = {}
    for hid in ("H-DCXT-C1", "H-DCXT-C1a", "H-DCXT-C2", "H-DCXT-C2a"):
        out[hid] = {s: R.verdict(T[hid][s]["t"]) for s in ("is", "ho")}
    out["H-DCXT-C3"] = {s: R.verdict(T["H-DCXT-C3"][s]["z"], direction=-1) for s in ("is", "ho")}
    for hid in ("H-DCXT-C4", "H-DCXT-C5"):
        out[hid] = {s: R.verdict(T[hid][s]["z"]) for s in ("is", "ho")}
    h6 = T["H-DCXT-C6"]
    out["H-DCXT-C6"] = {s: ("supports" if h6[s]["p"] < 0.05 else ("contradicts" if (h6[s]["share"] or 0) < 0.5 else "inconclusive")) for s in ("is", "ho")}
    out["H-DCXT-C7"] = {"is": Dr["verdict_is"], "ho": Dr["verdict_ho"]}
    # Holm across the pooled claims (in-sample one-sided p), reported alongside
    ps = {}
    for hid in ("H-DCXT-C1", "H-DCXT-C1a", "H-DCXT-C2", "H-DCXT-C2a"):
        ps[hid] = T[hid]["is"]["p_one"]
    ps["H-DCXT-C3"] = float(norm.cdf(T["H-DCXT-C3"]["is"]["z"])) if np.isfinite(T["H-DCXT-C3"]["is"]["z"]) else float("nan")
    for hid in ("H-DCXT-C4", "H-DCXT-C5"):
        z = T[hid]["is"]["z"]
        ps[hid] = float(1 - norm.cdf(z)) if np.isfinite(z) else float("nan")
    ps["H-DCXT-C6"] = h6["is"]["p"]
    adj = holm(list(ps.values()))
    out["holm_is"] = {k: {"p": p, "p_holm": a} for (k, p), a in zip(ps.items(), adj)}
    return out


# ------------------------------------------------------------------ tables


def f(x, fmt="{:+.2f}") -> str:
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else fmt.format(x)


def cell_table(G: dict, set_: str) -> list[str]:
    hdr = ("| symbol | tf | E0 IS trades | gross bp | cost bp | swap bp | net bp | A / eps_e / eps_x (delta) | E0 Sharpe IS (t) | E0 Sharpe HO (t, trades) "
           "| II K5 Sharpe (t) | CPCV med | PBO | DSR | II HO Sharpe (t, trades) | II K5 C0 | II K5 2x spread | E0 net bp C0 |")
    out = [hdr, "|" + "---|" * 18]
    for (st, s, tf), v in G.items():
        if st != set_:
            continue
        c = v["C6"]
        e0i, e0h = c["fixed"]["II"]["is"], c["fixed"]["II"]["ho"]
        dc = c.get("decomp", {}).get("II_is", {})
        fam = c["families"]["II"] if c["with_is"] else None
        c0 = v.get("C0")
        s2 = v.get("S2")
        ho_txt = f"{f(e0h['sharpe'])} ({f(e0h['t_nw'])}, {e0h['trades']})" if len(c["abs_days"]["ho"]) else "no holdout"
        iiho = (f"{f(fam['final_ho']['sharpe'])} ({f(fam['final_ho']['t_nw'])}, {fam['final_ho']['trades']})" if fam and len(c["abs_days"]["ho"]) else "no holdout")
        out.append("| " + " | ".join([
            s, tf, str(e0i["trades"]), f(e0i.get("gross_bp"), "{:+.1f}"), f(dc.get("cost_bp"), "{:.1f}"), f(dc.get("fund_bp"), "{:.1f}"),
            f(e0i.get("net_bp"), "{:+.1f}"),
            (f"{dc['A_d']:.2f} / {dc['eps_e_d']:.2f} / {dc['eps_x_d']:.2f}" if dc else "–"),
            f"{f(e0i['sharpe'])} ({f(e0i['t_nw'])})", ho_txt,
            (f"{f(fam['schemes']['K5']['sharpe'])} ({f(fam['schemes']['K5']['t_nw'])})" if fam else "–"),
            f(fam["schemes"]["CPCV"]["median"]) if fam else "–", f(fam.get("pbo"), "{:.2f}") if fam else "–",
            f(fam["schemes"]["K5"].get("dsr"), "{:.2f}") if fam else "–", iiho,
            f(c0["families"]["II"]["schemes"]["K5"]["sharpe"]) if c0 and c0["with_is"] else "–",
            f(s2["families"]["II"]["schemes"]["K5"]["sharpe"]) if s2 and s2["with_is"] else "–",
            f(c0["fixed"]["II"]["is"].get("net_bp"), "{:+.1f}") if c0 else "–"]) + " |")
    return out


def other_families(G: dict) -> list[str]:
    out = ["| set | symbol | tf | Type I K5 Sharpe | Type I mean R/trade (n) | GPS K5 Sharpe | nu/delta real (IS) | null (IS) | pinball skill vs Exp(delta) IS | CUSUM first (IS) | med lag DC / CUSUM (bars) |",
           "|" + "---|" * 11]
    for (st, s, tf), v in G.items():
        c = v["C6"]
        if not c["with_is"]:
            continue
        I, Gp = c["families"]["I"]["schemes"]["K5"], c["families"]["GPS"]["schemes"]["K5"]
        m, _, n = I["trade_mean"]
        o = c["overshoot"]
        a, b = o["kl1.5"].get("is_aligned", {}), o["kl1.5_null"].get("is_aligned", {})
        sk = o["kl1.5"].get("is_all", {}).get("skill_null")
        d = c["detection"].get("is", {})
        cf = f"{d['cu_first']}/{d['cu_first'] + d['dc_first_or_miss']}" if d else "–"
        lag = f"{f(d.get('lag_dc_med_bars'), '{:.0f}')} / {f(d.get('lag_cu_med_bars'), '{:.0f}')}" if d else "–"
        out.append(f"| {st} | {s} | {tf} | {f(I['sharpe'])} | {f(m, '{:+.3f}')} ({n}) | {f(Gp['sharpe'])} | {f(a.get('nu'), '{:.3f}')} | "
                   f"{f(b.get('nu'), '{:.3f}')} | {f(sk, '{:+.3f}')} | {cf} | {lag} |")
    return out


def spread_table() -> list[str]:
    out = ["| symbol | measured | fit minutes (< 2026-07-01) | model median full spread bp | fill median bp | holdout check (measured / model, bp) |", "|---|---|---|---|---|---|"]
    for s in C.BC_SYMS:
        p = C.OUT / "spread" / f"{s}.json"
        if not p.exists():
            continue
        m = json.loads(p.read_text(encoding="utf-8"))
        hc = m.get("ho_check")
        out.append(f"| {s} | {'yes' if m['measured'] else 'NO (assumed 5 bp)'} | {m.get('fit_minutes', '–')} | {f(m.get('is_median_full_bp'), '{:.2f}')} | "
                   f"{f(m.get('is_fill_median_bp'), '{:.2f}')} | {(f(hc['measured_median_full_bp'], '{:.2f}') + ' / ' + f(hc['model_median_full_bp'], '{:.2f}')) if hc else '–'} |")
    return out


def decision_table(Dr: dict) -> list[str]:
    out = ["| cell | II K5 Sharpe | t | p one-sided | p Holm (40) | DSR | CPCV med | PBO | 2x spread K5 | holdout t | (i) | (ii) | (iii) | (iv) | (v) |", "|" + "---|" * 15]
    for r in Dr["cells"]:
        if not r["with_is"]:
            out.append(f"| {r['cell']} | no in-sample | | | | | | | | | | | | | |")
            continue
        yn = lambda b: "y" if b else "n"
        out.append(f"| {r['cell']} | {f(r['k5_sharpe'])} | {f(r['k5_t'])} | {f(r['p'], '{:.3f}')} | {f(r['p_holm'], '{:.3f}')} | {f(r['dsr'], '{:.2f}')} | "
                   f"{f(r['cpcv_med'])} | {f(r['pbo'], '{:.2f}')} | {f(r.get('s2_k5_sharpe'))} | {f(r['ho_t']) if r['has_ho'] else 'no holdout'} | "
                   f"{yn(r['i'])} | {yn(r['ii'])} | {yn(r['iii'])} | {yn(r['iv'])} | {yn(r['v'])} |")
    return out


def record(T: dict, Vd: dict, Dr: dict) -> None:
    from ai_trader.research import hypotheses as H
    seg = {"is": "llm_in_sample", "ho": "clean_holdout"}
    note = ("DCXT Part C (research/reports/dcxt_c_2026-12-20.md); BlackBull cTrader cache; NAS100/SPX500/XAUUSD bars and SPX500/XAUUSD ticks "
            "end before 2026-07-01 (in-sample only); clean holdout = USOIL.F/UKBRENT.F (07-01..08-30, spread ASSUMED 5 bp), EURUSD bars "
            "(07-01..11-27), EURUSD ticks (08-01..11-27), NAS100 ticks (07-21..30, 8 days)")
    data = "data/research/dcxt/eval/summary_C.json"
    for hid in ("H-DCXT-C1", "H-DCXT-C1a", "H-DCXT-C2", "H-DCXT-C2a", "H-DCXT-C3", "H-DCXT-C4", "H-DCXT-C5", "H-DCXT-C6"):
        for s in ("is", "ho"):
            m = {k: v for k, v in T[hid][s].items() if k not in ("per_cell", "skill_null_per_cell")}
            m["holm_is"] = Vd["holm_is"].get(hid)
            H.record(hid, seg[s], Vd[hid][s], m, note + "; C6 costs, S1 spread", data)
    for s in ("is", "ho"):
        m = {k: Dr[k] for k in ("n_cells", "n_pass_is", "mean_k5_sharpe", "n_holm_sig", "min_p", "n_dsr95", "n_cpcv_pbo", "n_ho_pass_any")}
        H.record("H-DCXT-C7", seg[s], Vd["H-DCXT-C7"][s], m, note + "; decision rule (i)-(v), Holm across 40 cells", data)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args()
    G = gather()
    T = pooled_tests(G)
    Dr = decision_rule(G)
    Vd = verdicts(T, Dr)
    SUMMARY.write_text(json.dumps({"tests": T, "decision": Dr, "verdicts": Vd}, default=float, indent=1), encoding="utf-8")
    md = ["# DCXT Part C tables (2026-12-20)", "",
          "All P&L at r0 = 1 % risk per trade, daily calendar series, Sharpe x sqrt(365), NW(5) t. Primary costs C6 (C0 + $3/lot/side) with the S1 spread "
          "(BC: hour-of-week model from the symbol's own pre-cutoff ticks; USOIL.F / UKBRENT.F ASSUMED 5 bp). 'no holdout' = the series ends before "
          "2026-07-01 (entirely llm_in_sample).", "", "## Spread model", ""] + spread_table() + [
          "", "## BC: cache m1 bid bars + modelled spread", ""] + cell_table(G, "BC") + [
          "", "## TC: cache ticks, real bid/ask", ""] + cell_table(G, "TC") + [
          "", "## Type I, GPS, overshoot law, pinball skill, CUSUM (C6 runs, in-sample)", ""] + other_families(G) + [
          "", "## Decision rule per cell (H-DCXT-C7)", ""] + decision_table(Dr)
    TABLES.write_text("\n".join(md) + "\n", encoding="utf-8")
    short = {k: ({s: {kk: vv for kk, vv in v[s].items() if kk not in ("per_cell", "skill_null_per_cell")} for s in ("is", "ho")} | (
        {"late25": v["late25"]} if "late25" in v else {})) for k, v in T.items()}
    print(json.dumps({"tests": short, "verdicts": Vd, "decision": {k: v for k, v in Dr.items() if k != "cells"}}, default=float, indent=1))
    if a.record:
        record(T, Vd, Dr)
        print("recorded")


if __name__ == "__main__":
    main()
