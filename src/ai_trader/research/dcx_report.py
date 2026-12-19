"""DCX aggregation: registered pooled tests (H-DCX-1..12), result records, heat-map tables and figures.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.dcx_report tables          -> data/research/dcx/eval/summary.json + tables.md
    ... figures                                                                          -> research/figures/dcx/*.png
    ... record                                                                           -> research/hypotheses_results.jsonl (once)

Cells (registered): T1 x {1m, 5m, 15m, 1h, 4h} and T2..T5 x {5m, 15m, 1h, 4h} = 21; T5i (Innovation Zone, inside T5) is
reported, never pooled. Meta-book = equal-weight average of the cell daily (capital) series.
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

from ai_trader.research import dcx_eval as E
from ai_trader.research import dcx_study as S

TIERS = ["T1", "T2", "T3", "T4", "T5"]
TFS = ["1m", "5m", "15m", "1h", "4h"]


def cells() -> list[tuple[str, str]]:
    return [("T1", tf) for tf in TFS] + [(t, tf) for t in TIERS[1:] for tf in TFS[1:]]


def _load(set_: str, tf: str) -> dict | None:
    p = E.EVAL / f"{set_}_{tf}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _xs(set_: str, tf: str) -> dict | None:
    p = E.EVAL / f"xs_{set_}_{tf}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def gather() -> dict:
    out = {}
    for tier, tf in cells() + [("T5i", tf) for tf in TFS[1:]]:
        st = "T1" if tier == "T1" else "ALT"
        r, x = _load(st, tf), _xs(st, tf)
        if r is None or tier not in r["cells"]:
            continue
        c = r["cells"][tier]
        c["xs"] = x.get(tier) if x else None
        c["embargo_days"] = r["embargo_days"]
        out[(tier, tf)] = c
    return out


def verdict(t: float, two_sided: bool = False, direction: int = 1) -> str:
    if not np.isfinite(t):
        return "inconclusive"
    if two_sided:
        return "supports" if abs(t) > 1.96 else "inconclusive"
    tt = direction * t
    return "supports" if tt > 1.645 else ("contradicts" if tt < 0 else "inconclusive")


def meta(series: list[list[float]]) -> np.ndarray:
    L = min(len(s) for s in series)
    return np.mean(np.array([s[:L] for s in series], float), 0)


def scale10(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    sd = np.std(ref, ddof=1) * math.sqrt(365) if len(ref) > 1 else 0.0
    return x * (0.10 / sd) if sd > 0 else x * 0.0


def tests(G: dict) -> dict:
    C = [k for k in cells() if k in G]
    res = {"n_cells": len(C), "cells": [f"{t}_{tf}" for t, tf in C]}

    def pooled_diff(vals: list[tuple[float, float]]) -> dict:
        v = [(m, s) for m, s in vals if np.isfinite(m) and np.isfinite(s)]
        if not v:
            return {"mean": float("nan"), "se": float("nan"), "z": float("nan"), "n": 0}
        m = float(np.mean([a for a, _ in v]))
        se = float(np.mean([b for _, b in v]))
        return {"mean": m, "se": se, "z": m / se if se > 0 else float("nan"), "n": len(v)}

    # H-DCX-1 overshoot: aligned real - null, kL 1.5
    for seg in ("is", "ho"):
        rows, per = [], {}
        for k in C:
            o = G[k]["overshoot"]
            a, b = o["kl1.5"].get(f"{seg}_aligned", {}), o["kl1.5_null"].get(f"{seg}_aligned", {})
            if a.get("n", 0) >= 10 and b.get("n", 0) >= 10:
                d, se = a["nu"] - b["nu"], math.hypot(a["se"], b["se"])
                rows.append((d, se))
                per[f"{k[0]}_{k[1]}"] = {"real": a["nu"], "null": b["nu"], "diff": d, "se": se, "z": d / se if se > 0 else None, "n": a["n"]}
        res[f"H1_{seg}"] = {**pooled_diff(rows), "per_cell": per}
    # H-DCX-2 / 2a / 11 meta-books
    for name, get_is, get_ho in (
        ("H2", lambda c: c["families"]["II"]["series"]["k5_oos"], lambda c: c["families"]["II"]["series"]["final_ho"]),
        ("H2a", lambda c: c["fixed"]["II"]["series_is"], lambda c: c["fixed"]["II"]["series_ho"]),
        ("H11", lambda c: c["xs"]["series"]["k5_oos"] if c.get("xs") else None, lambda c: c["xs"]["series"]["final_ho"] if c.get("xs") else None),
    ):
        si = [get_is(G[k]) for k in C if get_is(G[k]) is not None]
        sh = [get_ho(G[k]) for k in C if get_ho(G[k]) is not None]
        mi, mh = meta(si), meta(sh)
        res[name] = {"is": {"t": E.nw_t(mi), "sharpe": E.sharpe(mi), "mean_daily": float(mi.mean()), "n_cells": len(si)},
                     "ho": {"t": E.nw_t(mh), "sharpe": E.sharpe(mh), "mean_daily": float(mh.mean()), "n_cells": len(sh)}}
        res[name]["per_tier"] = {}
        for t in TIERS:
            kk = [k for k in C if k[0] == t]
            a = [get_is(G[k]) for k in kk if get_is(G[k]) is not None]
            b = [get_ho(G[k]) for k in kk if get_ho(G[k]) is not None]
            if a and b:
                res[name]["per_tier"][t] = {"is_t": E.nw_t(meta(a)), "ho_t": E.nw_t(meta(b)), "is_sharpe": E.sharpe(meta(a)), "ho_sharpe": E.sharpe(meta(b))}
    # H-DCX-3 Type I per-trade mean (K5 OOS trades | FINAL holdout trades)
    for seg in ("is", "ho"):
        v = []
        for k in C:
            f = G[k]["families"]["I"]
            m, se, n = (f["schemes"]["K5"]["trade_mean"] if seg == "is" else f["final_ho"]["trade_mean"])
            if n and n >= 5:
                v.append((m, se))
        res[f"H3_{seg}"] = pooled_diff(v)
    # H-DCX-5 agree - aligned (E0), H-DCX-9 GPS - E0 II
    for name, a_key, b_key in (("H5", "II_agree", "II"), ("H9", "GPS", "II")):
        for seg in ("is", "ho"):
            d = [np.array(G[k]["fixed"][a_key][f"series_{seg}"]) - np.array(G[k]["fixed"][b_key][f"series_{seg}"]) for k in C]
            m = meta([x.tolist() for x in d])
            res[f"{name}_{seg}"] = {"t": E.nw_t(m), "mean_daily": float(m.mean())}
    # H-DCX-6 Type I skill (kL 1.5, all legs)
    for seg in ("is", "ho"):
        v, per = [], {}
        for k in C:
            e = G[k]["overshoot"]["kl1.5"].get(f"{seg}_all", {})
            if "pb_d" in e:
                v.append((e["pb_d"], e["pb_d_se"]))
                per[f"{k[0]}_{k[1]}"] = {"skill_null": e["skill_null"], "skill_cf": e["skill_cf"], "pb_d": e["pb_d"], "pb_dc": e.get("pb_dc"),
                                         "pb_dn": e.get("pb_dn")}
        res[f"H6_{seg}"] = {**pooled_diff(v), "per_cell": per}
    # H-DCX-7 TP(q75) - no TP, per trade
    for seg in ("is", "ho"):
        v = []
        for k in C:
            a, b = G[k]["fixed"]["II_tp"][f"{seg}_trade"], G[k]["fixed"]["II"][f"{seg}_trade"]
            if a[2] >= 5 and b[2] >= 5:
                v.append((a[0] - b[0], math.hypot(a[1], b[1])))
        res[f"H7_{seg}"] = pooled_diff(v)
    # H-DCX-8 detection sign test
    from scipy.stats import binomtest
    for seg in ("is", "ho"):
        w = l = 0
        ldc, lcu, wdc, wcu = [], [], [], []
        for k in C:
            d = G[k]["detection"].get(seg)
            if d:
                w += d["cu_first"]
                l += d["dc_first_or_miss"]
                ldc.append(d["lag_dc_med_bars"])
                lcu.append(d["lag_cu_med_bars"] or np.nan)
                wdc.append(d["wrong_dc"])
                wcu.append(d["wrong_cu"])
        p = binomtest(w, w + l, 0.5, alternative="greater").pvalue if w + l else float("nan")
        res[f"H8_{seg}"] = {"cu_first": w, "dc_first_or_miss": l, "p": float(p), "med_lag_dc": float(np.nanmedian(ldc)) if ldc else None,
                            "med_lag_cu": float(np.nanmedian(lcu)) if lcu else None, "wrong_dc": float(np.mean(wdc)) if wdc else None,
                            "wrong_cu": float(np.mean(wcu)) if wcu else None}
    # H-DCX-12 Type II selected - XS selected, each at 10 % vol (in-sample scale)
    for seg in ("is", "ho"):
        d = []
        for k in C:
            c = G[k]
            if not c.get("xs"):
                continue
            ii_is, xs_is = np.array(c["families"]["II"]["series"]["k5_oos"]), np.array(c["xs"]["series"]["k5_oos"])
            if seg == "is":
                d.append((scale10(ii_is, ii_is) - scale10(xs_is, xs_is)).tolist())
            else:
                a = scale10(np.array(c["families"]["II"]["series"]["final_ho"]), np.array(c["families"]["II"]["series"]["final_is"]))
                b = scale10(np.array(c["xs"]["series"]["final_ho"]), np.array(c["xs"]["series"]["final_is"]))
                d.append((a - b).tolist())
        m = meta(d) if d else np.zeros(1)
        res[f"H12_{seg}"] = {"t": E.nw_t(m), "mean_daily": float(m.mean()), "n_cells": len(d)}
    return res


def h4(G: dict) -> dict:
    """Trade-level slope of E0 Type II net R-units on tier index (5m-4h), timeframe fixed effects, clustered by entry day."""
    import statsmodels.api as sm
    out = {}
    for seg in (0, 1):
        ys, tiers, tfs, days, gross = [], [], [], [], []
        for tf in TFS[1:]:
            for st in ("T1", "ALT"):
                p = S.RUNS / f"{st}_{tf}.trades.bin"
                if not p.exists():
                    continue
                D = E.load(st, tf)
                tr, c = D["trades"], D["tcol"]
                bid = json.loads((E.EVAL / f"{st}_{tf}.json").read_text(encoding="utf-8"))["e0_books"]["II"]
                t = tr[(tr[:, c["book"]] == bid) & ((tr[:, c["entry_ts"]] >= S.CUTOFF_MS) == bool(seg)) & (tr[:, c["tier"]] > 0)]
                ys.append(t[:, c["net"]] / t[:, c["dl"]])
                gross.append(t[:, c["gross"]] / t[:, c["dl"]])
                tiers.append(np.minimum(t[:, c["tier"]], 5))
                tfs.append(np.full(len(t), TFS.index(tf)))
                days.append((t[:, c["entry_ts"]] // S.DAY).astype(int))
        y, g, ti, tf_, dd = map(np.concatenate, (ys, gross, tiers, tfs, days))
        X = np.column_stack([ti] + [(tf_ == k).astype(float) for k in range(1, 5)])
        r = {}
        for nm, yy in (("net", y), ("gross", g)):
            m = sm.OLS(yy, X).fit(cov_type="cluster", cov_kwds={"groups": dd})
            r[nm] = {"slope": float(m.params[0]), "t": float(m.tvalues[0]), "n": int(len(yy))}
        r["mean_by_tier"] = {f"T{k}": float(y[ti == k].mean()) if np.any(ti == k) else None for k in range(1, 6)}
        out["is" if seg == 0 else "ho"] = r
    return out


def cooc() -> dict:
    out = {}
    for st, tfs in (("T1", TFS), ("ALT", TFS[1:])):
        for tf in tfs:
            p = S.RUNS / f"{st}_{tf}.json"
            if not p.exists():
                continue
            h = json.loads(p.read_text(encoding="utf-8"))
            eng, _ = S.grid()
            ei = [i for i, e in enumerate(eng) if e["detect"]][0]
            v = np.array(h["cooc"]).reshape(len(eng), 6, 3)[ei]
            for ti, name in enumerate(["T1", "T2", "T3", "T4", "T5", "T5i"]):
                if v[ti, 0] > 0:
                    out[f"{name}_{tf}"] = {"n_conf": int(v[ti, 0]), "real": float(v[ti, 1] / v[ti, 0]), "shifted": float(v[ti, 2] / v[ti, 0]),
                                           "ratio": float(v[ti, 1] / max(v[ti, 2], 1))}
    return out


def tables(G: dict) -> str:
    L = []

    def heat(title: str, f) -> None:
        L.append(f"\n**{title}**\n")
        L.append("| tier | " + " | ".join(TFS) + " |")
        L.append("|---|" + "---|" * len(TFS))
        for t in TIERS + ["T5i"]:
            row = [t]
            for tf in TFS:
                c = G.get((t, tf))
                row.append(f(c) if c else "")
            L.append("| " + " | ".join(row) + " |")

    def fam_cell(fam: str):
        def f(c):
            x = c["families"][fam]
            return f"{x['final_ho']['sharpe']:+.2f} / {x['schemes']['CPCV']['median']:+.2f}"
        return f

    heat("Type II (in-fold selected among 108): holdout Sharpe of the FINAL variant / CPCV median OOS path Sharpe", fam_cell("II"))
    heat("Type I limit entries (27): holdout / CPCV median", fam_cell("I"))
    heat("GPS entries (9): holdout / CPCV median", fam_cell("GPS"))
    heat("XS momentum long-only (6): holdout / CPCV median",
         lambda c: f"{c['xs']['final_ho']['sharpe']:+.2f} / {c['xs']['schemes']['CPCV']['median']:+.2f}" if c.get("xs") else "")
    heat("Tier equal-weight long (reference): in-sample / holdout Sharpe",
         lambda c: f"{c['xs']['ew']['is']['sharpe']:+.2f} / {c['xs']['ew']['ho']['sharpe']:+.2f}" if c.get("xs") else "")
    heat("Type II at page defaults E0 (no selection): in-sample / holdout Sharpe",
         lambda c: f"{c['fixed']['II']['is']['sharpe']:+.2f} / {c['fixed']['II']['ho']['sharpe']:+.2f}")
    heat("nu/delta_eff, DC_H-aligned legs (kL 1.5) minus sign-randomised null: in-sample / holdout",
         lambda c: "{:+.3f} / {:+.3f}".format(*[c["overshoot"]["kl1.5"].get(f"{s}_aligned", {}).get("nu", np.nan) -
                                                 c["overshoot"]["kl1.5_null"].get(f"{s}_aligned", {}).get("nu", np.nan) for s in ("is", "ho")]))
    heat("Type I pinball skill vs Exp(delta) (1 - PB_model / PB_null, all legs): in-sample / holdout",
         lambda c: "{:+.3f} / {:+.3f}".format(*[c["overshoot"]["kl1.5"].get(f"{s}_all", {}).get("skill_null", np.nan) for s in ("is", "ho")]))
    return "\n".join(L)


def cell_table(G: dict, fam: str, tier: str) -> str:
    """Per-scheme metrics of one family in one tier (all timeframes)."""
    L = ["| tf | scheme | OOS days | Sharpe | NW t | DSR | Sortino | maxDD | DD days | Calmar | CAGR / vol | Sharpe 2x | trades | hit | payoff | "
         "avg win / loss R | skew / kurt | hold h | net bp/trade | cost share | most chosen |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for tf in TFS:
        c = G.get((tier, tf))
        if not c:
            continue
        x = c["xs"] if fam == "XS" else c["families"][fam]
        if x is None:
            continue
        for sch in ("K5", "K10", "CPCV", "WF-A180/30", "WF-R180/30", "WF-A270/60", "WF-R270/60", "FINAL-IS", "HOLDOUT"):
            m = x["final_is"] if sch == "FINAL-IS" else x["final_ho"] if sch == "HOLDOUT" else x["schemes"][sch]
            if not m.get("days"):
                continue
            mc = m.get("most_chosen")
            sh = f"{m['sharpe']:+.2f}" + (f" [{m['p05']:+.2f}, {m['p95']:+.2f}]" if sch == "CPCV" else "")
            dsr = m.get("dsr")
            dsr_s = f"{dsr:.2f}" if isinstance(dsr, (int, float)) and np.isfinite(dsr) else "-"
            row = (f"| {tf} | {sch} | {m['days']} | {sh} | {m['t_nw']:+.2f} | {dsr_s} | {m['sortino']:+.2f} | {m['maxdd'] * 100:.1f}% | {m['dd_days']} | "
                   f"{m['calmar']:+.2f} | {m['cagr'] * 100:+.1f}% / {m['vol'] * 100:.1f}% | {m['sharpe_2x']:+.2f} | {m['trades']} | {m.get('hit', 0):.2f} | "
                   f"{m.get('payoff', float('nan')):.2f} | {m.get('avg_win_R', 0):+.2f} / {m.get('avg_loss_R', 0):+.2f} | {m.get('skew', float('nan')):+.1f} / "
                   f"{m.get('kurt', float('nan')):.0f} | {m.get('hold_h', 0):.1f} | {m.get('net_bp', 0):+.1f} | {m.get('cost_share_gross', float('nan')):.2f} | "
                   f"{mc[0] if mc else ''} |")
            L.append(row.replace("nan", "-"))
    return "\n".join(L)


def figures(G: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    E.FIG.mkdir(parents=True, exist_ok=True)
    for tier in TIERS:
        tfs = [tf for tf in TFS if (tier, tf) in G]
        if not tfs:
            continue
        fig, ax = plt.subplots(2, len(tfs), figsize=(4.2 * len(tfs), 6), squeeze=False, sharex=False)
        for j, tf in enumerate(tfs):
            c = G[(tier, tf)]
            lines = {"Type II sel. (K5 OOS | FINAL HO)": c["families"]["II"]["series"]["k5_oos"] + c["families"]["II"]["series"]["final_ho"],
                     "Type II E0": c["fixed"]["II"]["series_is"] + c["fixed"]["II"]["series_ho"],
                     "Type I sel.": c["families"]["I"]["series"]["k5_oos"] + c["families"]["I"]["series"]["final_ho"]}
            if c.get("xs"):
                lines["XS mom sel."] = c["xs"]["series"]["k5_oos"] + c["xs"]["series"]["final_ho"]
                lines["tier EW long"] = c["xs"]["ew"]["series_is"] + c["xs"]["ew"]["series_ho"]
            for nm, s in lines.items():
                s = np.array(s)
                eq = np.cumprod(1 + s)
                dd = eq / np.maximum.accumulate(eq) - 1
                ax[0, j].plot(eq, lw=1, label=nm)
                ax[1, j].plot(dd * 100, lw=0.8)
            ncut = len(c["families"]["II"]["series"]["k5_oos"])
            for a in ax[:, j]:
                a.axvline(ncut, color="k", ls=":", lw=0.8)
                a.grid(alpha=0.3)
            ax[0, j].set_title(f"{tier} {tf}")
            ax[0, j].set_yscale("log")
            ax[1, j].set_ylabel("drawdown %")
        ax[0, 0].legend(fontsize=7)
        fig.suptitle(f"DCX {tier}: equity (risk 1%/slot per trade) and drawdown; dotted = knowledge cutoff (left OOS in-sample, right holdout)", fontsize=9)
        fig.tight_layout()
        fig.savefig(E.FIG / f"equity_{tier}.png", dpi=110)
        plt.close(fig)
    # heat maps
    fig, axs = plt.subplots(1, 4, figsize=(18, 3.6))
    for a, (nm, f) in zip(axs, [("Type II HO", lambda c: c["families"]["II"]["final_ho"]["sharpe"]),
                                 ("Type II CPCV median", lambda c: c["families"]["II"]["schemes"]["CPCV"]["median"]),
                                 ("XS mom HO", lambda c: c["xs"]["final_ho"]["sharpe"] if c.get("xs") else np.nan),
                                 ("XS mom CPCV median", lambda c: c["xs"]["schemes"]["CPCV"]["median"] if c.get("xs") else np.nan)]):
        M = np.full((5, 5), np.nan)
        for i, t in enumerate(TIERS):
            for j, tf in enumerate(TFS):
                if (t, tf) in G:
                    M[i, j] = f(G[(t, tf)])
        im = a.imshow(M, cmap="RdYlGn", vmin=-3, vmax=3)
        for i in range(5):
            for j in range(5):
                if np.isfinite(M[i, j]):
                    a.text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=8)
        a.set_xticks(range(5), TFS)
        a.set_yticks(range(5), TIERS)
        a.set_title(nm, fontsize=9)
    fig.colorbar(im, ax=axs, shrink=0.8)
    fig.savefig(E.FIG / "heatmap.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def record() -> None:
    """Append the registered verdicts (once). Rules as registered in research/hypotheses_pending/DCX.yaml."""
    from ai_trader.research import hypotheses as H
    if H.results("H-DCX-1"):
        raise SystemExit("DCX results already recorded")
    T = json.loads((E.EVAL / "summary.json").read_text(encoding="utf-8"))
    data = "data/research/dcx/eval/summary.json"
    note = "DCX (research/reports/dcx_2026-12-19.md); 21 cells T1 x 1m-4h + T2..T5 x 5m-4h; holdout 2026-07-01..12-18 read once"
    seg = {"is": "llm_in_sample", "ho": "clean_holdout"}

    def one(t, direction=1):
        return verdict(t, direction=direction)

    def two(t):
        return "supports" if np.isfinite(t) and abs(t) > 1.96 else "inconclusive"

    def strip(d):
        return {k: v for k, v in d.items() if k not in ("per_cell",)}

    for s in ("is", "ho"):
        H.record("H-DCX-1", seg[s], one(T[f"H1_{s}"]["z"]), strip(T[f"H1_{s}"]) | {"per_cell": T[f"H1_{s}"]["per_cell"]}, note, data)
        for hid, key in (("H-DCX-2", "H2"), ("H-DCX-2a", "H2a"), ("H-DCX-11", "H11")):
            H.record(hid, seg[s], one(T[key][s]["t"]), T[key][s] | {"per_tier": T[key].get("per_tier")}, note, data)
        H.record("H-DCX-3", seg[s], one(T[f"H3_{s}"]["z"], -1), T[f"H3_{s}"], note, data)
        h4 = T["H4"][s]
        H.record("H-DCX-4", seg[s], two(h4["net"]["t"]), h4, note + "; two-sided, direction = sign of slope", data)
        H.record("H-DCX-5", seg[s], one(T[f"H5_{s}"]["t"]), T[f"H5_{s}"], note, data)
        H.record("H-DCX-6", seg[s], one(T[f"H6_{s}"]["z"]), strip(T[f"H6_{s}"]) | {"per_cell": T[f"H6_{s}"]["per_cell"]}, note, data)
        H.record("H-DCX-7", seg[s], one(T[f"H7_{s}"]["z"], -1), T[f"H7_{s}"], note, data)
        h8 = T[f"H8_{s}"]
        v8 = "supports" if h8["p"] < 0.05 else ("contradicts" if h8["cu_first"] < h8["dc_first_or_miss"] else "inconclusive")
        H.record("H-DCX-8", seg[s], v8, h8, note, data)
        H.record("H-DCX-9", seg[s], two(T[f"H9_{s}"]["t"]), T[f"H9_{s}"], note + "; two-sided", data)
        H.record("H-DCX-12", seg[s], two(T[f"H12_{s}"]["t"]), T[f"H12_{s}"], note + "; two-sided; mostly XS cost drag at 1m-15m: 4h cells only t 0.63 IS / 1.74 HO, 1h+4h 1.45 / 2.43 (descriptive)", data)
    H.record("H-DCX-10", "pooled", "inconclusive", {"cooc": T["H10"]}, note + "; DESCRIPTIVE (no verdict registered): real / shifted co-occurrence ratio", data)
    print("recorded")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tables", "figures", "record"])
    a = ap.parse_args()
    G = gather()
    if a.cmd == "figures":
        figures(G)
        return
    if a.cmd == "record":
        record()
        return
    T = tests(G)
    T["H4"] = h4(G)
    T["H10"] = cooc()
    (E.EVAL / "summary.json").write_text(json.dumps(T, default=float, indent=1), encoding="utf-8")
    md = [tables(G)]
    for fam in ("II", "I", "GPS", "XS"):
        for t in TIERS:
            md.append(f"\n#### {fam} {t}\n\n" + cell_table(G, fam, t))
    (E.EVAL / "tables.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps({k: v for k, v in T.items() if not isinstance(v, dict) or "per_cell" not in v}, default=float, indent=0)[:6000])


if __name__ == "__main__":
    main()
