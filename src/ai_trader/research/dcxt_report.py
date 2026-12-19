"""DCXT report: registered tests / verdicts, heat maps, tables and figures for Part A (TradFi perps) and Part B (CFDs).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.dcxt_report A [--record]
    ... B --sym NAS100 [--record]
Outputs: data/research/dcxt/eval/summary_A.json, summary_B.json; research/reports/dcxt_tables_2026-12-19.md (sections);
research/figures/dcxt/*.png. Verdicts go to research/hypotheses_results.jsonl only with --record (once per hypothesis x segment).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from ai_trader.research import dcx_eval as E
from ai_trader.research import dcxt_data as D
from ai_trader.research import dcxt_eval as V
from ai_trader.research import dcxt_xs as XS

EVAL = V.EVAL
FIG = D.A.ROOT / "research" / "figures" / "dcxt"
REP = D.A.ROOT / "research" / "reports"
TFS = ("1m", "5m", "15m", "1h", "4h")
TIERS = ("TT1", "TT2", "TT3", "TT4")
VARS = ("S24", "SESS")


def _j(p: Path) -> dict | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def verdict(t: float, two_sided: bool = False, direction: int = 1) -> str:
    if t is None or not np.isfinite(t):
        return "inconclusive"
    if two_sided:
        return "supports" if abs(t) > 1.96 else "inconclusive"
    tt = direction * t
    return "supports" if tt > 1.645 else ("contradicts" if tt < 0 else "inconclusive")


def meta(series: list) -> np.ndarray:
    series = [s for s in series if s is not None and len(s)]
    if not series:
        return np.zeros(0)
    L = min(len(s) for s in series)
    return np.mean(np.array([s[:L] for s in series], float), 0)


def pooled_diff(vals: list[tuple[float, float]]) -> dict:
    v = [(m, s) for m, s in vals if np.isfinite(m) and np.isfinite(s)]
    if not v:
        return {"mean": float("nan"), "se": float("nan"), "z": float("nan"), "n": 0}
    m, se = float(np.mean([a for a, _ in v])), float(np.mean([b for _, b in v]))
    return {"mean": m, "se": se, "z": m / se if se > 0 else float("nan"), "n": len(v)}


def tstat(x: np.ndarray) -> dict:
    return {"t": E.nw_t(x) if len(x) >= 10 else float("nan"), "sharpe": E.sharpe(x) if len(x) > 1 else float("nan"),
            "mean_daily": float(x.mean()) if len(x) else float("nan"), "days": int(len(x))}


# ------------------------------------------------------------------ Part A


def gather_A() -> dict:
    G = {}
    for var in VARS:
        for tf in TFS:
            ev = _j(EVAL / f"A_{var}_{tf}.json")
            xs = _j(XS.XS / f"A_{var}_{tf}.json") or {}
            if not ev:
                continue
            for cell, c in ev["cells"].items():
                c["xs"] = xs.get(cell)
                c["n_symbols"] = ev["n_symbols"]
                G[(var, cell, tf)] = c
    return G


def tests_A(G: dict) -> dict:
    res = {}
    C = {v: [k for k in G if k[0] == v and G[k]["with_is"]] for v in VARS}
    res["cells_with_is"] = {v: [f"{k[1]}_{k[2]}" for k in C[v]] for v in VARS}
    res["cells_holdout_only"] = {v: [f"{k[1]}_{k[2]}" for k in G if k[0] == v and not G[k]["with_is"]] for v in VARS}
    S24 = C["S24"]
    for seg in ("is", "ho"):
        rows, per = [], {}
        for k in S24:
            o = G[k]["overshoot"]
            a, b = o["kl1.5"].get(f"{seg}_aligned", {}), o["kl1.5_null"].get(f"{seg}_aligned", {})
            if a.get("n", 0) >= 10 and b.get("n", 0) >= 10 and np.isfinite(a.get("se", np.nan)) and np.isfinite(b.get("se", np.nan)):
                d, se = a["nu"] - b["nu"], math.hypot(a["se"], b["se"])
                rows.append((d, se))
                per[f"{k[1]}_{k[2]}"] = {"real": a["nu"], "null": b["nu"], "diff": d, "se": se, "n": a["n"]}
        res[f"H1_{seg}"] = {**pooled_diff(rows), "per_cell": per}
    defs = {
        "H2": (S24, lambda c: c["families"]["II"]["series"]["k5_oos"], lambda c: c["families"]["II"]["series"]["final_ho"]),
        "H2a": (S24, lambda c: c["fixed"]["II"]["series_is"], lambda c: c["fixed"]["II"]["series_ho"]),
        "H2s": (C["SESS"], lambda c: c["families"]["II"]["series"]["k5_oos"], lambda c: c["families"]["II"]["series"]["final_ho"]),
        "H11": (S24, lambda c: c["xs"]["series"]["k5_oos"] if c.get("xs") and c["xs"].get("with_is") else None,
                lambda c: c["xs"]["series"]["final_ho"] if c.get("xs") and c["xs"].get("with_is") else None),
    }
    for name, (cells, gi, gh) in defs.items():
        si, sh = [gi(G[k]) for k in cells], [gh(G[k]) for k in cells]
        res[name] = {"is": {**tstat(meta(si)), "n_cells": sum(s is not None for s in si)}, "ho": {**tstat(meta(sh)), "n_cells": sum(s is not None for s in sh)}}
        res[name]["per_tier"] = {}
        for t in TIERS:
            kk = [k for k in cells if k[1] == t]
            a, b = meta([gi(G[k]) for k in kk]), meta([gh(G[k]) for k in kk])
            if len(a) and len(b):
                res[name]["per_tier"][t] = {"is_t": E.nw_t(a), "ho_t": E.nw_t(b), "is_sharpe": E.sharpe(a), "ho_sharpe": E.sharpe(b)}
    for seg in ("is", "ho"):
        v = []
        for k in S24:
            f = G[k]["families"]["I"]
            m, se, n = f["schemes"]["K5"]["trade_mean"] if seg == "is" else f["final_ho"]["trade_mean"]
            if n and n >= 5:
                v.append((m, se))
        res[f"H3_{seg}"] = pooled_diff(v)
    for seg in ("is", "ho"):
        v, per = [], {}
        for k in S24:
            e = G[k]["overshoot"]["kl1.5"].get(f"{seg}_all", {})
            if "pb_d" in e and np.isfinite(e.get("pb_d_se", np.nan)) and e["pb_d_se"] > 0:
                v.append((e["pb_d"], e["pb_d_se"]))
                per[f"{k[1]}_{k[2]}"] = {"skill_null": e["skill_null"], "skill_cf": e["skill_cf"]}
        res[f"H6_{seg}"] = {**pooled_diff(v), "per_cell": per}
    from scipy.stats import binomtest
    for seg in ("is", "ho"):
        w = l_ = 0
        ldc, lcu, wdc, wcu = [], [], [], []
        for k in S24:
            d = G[k]["detection"].get(seg)
            if d:
                w += d["cu_first"]
                l_ += d["dc_first_or_miss"]
                ldc.append(d["lag_dc_med_bars"])
                lcu.append(d["lag_cu_med_bars"] if d["lag_cu_med_bars"] is not None else np.nan)
                wdc.append(d["wrong_dc"])
                wcu.append(d["wrong_cu"])
        p = binomtest(w, w + l_, 0.5, alternative="greater").pvalue if w + l_ else float("nan")
        res[f"H8_{seg}"] = {"cu_first": w, "dc_first_or_miss": l_, "share": w / (w + l_) if w + l_ else None, "p": float(p),
                            "med_lag_dc": float(np.nanmedian(ldc)) if ldc else None, "med_lag_cu": float(np.nanmedian(lcu)) if lcu else None,
                            "wrong_dc": float(np.mean(wdc)) if wdc else None, "wrong_cu": float(np.mean(wcu)) if wcu else None}
    both = [k for k in S24 if ("SESS", k[1], k[2]) in G and G[("SESS", k[1], k[2])]["with_is"]]
    for seg in ("is", "ho"):
        d = [np.array(G[("SESS", k[1], k[2])]["fixed"]["II"][f"series_{seg}"]) - np.array(G[k]["fixed"]["II"][f"series_{seg}"]) for k in both]
        res[f"H13_{seg}"] = {**tstat(meta([x.tolist() for x in d])), "n_cells": len(d)}
    # secondary (not a verdict): late25 meta-books over ALL cells
    for var in VARS:
        kk = [k for k in G if k[0] == var]
        for fam in ("II", "I", "GPS"):
            si = [G[k]["late25"]["families"][fam]["series"]["k5_oos"] for k in kk]
            sh = [G[k]["late25"]["families"][fam]["series"]["final_ho"] for k in kk]
            res[f"late25_{var}_{fam}"] = {"sel": tstat(meta(si)), "ho": tstat(meta(sh)), "n_cells": len(kk)}
        e0i = [G[k]["late25"]["fixed"]["II"]["series_is"] for k in kk]
        e0h = [G[k]["late25"]["fixed"]["II"]["series_ho"] for k in kk]
        res[f"late25_{var}_E0"] = {"sel": tstat(meta(e0i)), "ho": tstat(meta(e0h))}
        xi = [G[k]["xs"]["late25"]["series"]["k5_oos"] for k in kk if G[k].get("xs")]
        xh = [G[k]["xs"]["late25"]["series"]["final_ho"] for k in kk if G[k].get("xs")]
        res[f"late25_{var}_XS"] = {"sel": tstat(meta(xi)), "ho": tstat(meta(xh))}
    return res


def _fmt(x, f="{:+.2f}") -> str:
    return f.format(x) if x is not None and np.isfinite(x) else "-"


def heat_A(G: dict, var: str, fam: str) -> str:
    """Cell: 'holdout Sharpe of FINAL / CPCV median' (cutoff split) or 'late25 HO / late25 CPCV median' with a dagger."""
    lines = [f"| {fam} ({var}) | " + " | ".join(TFS) + " |", "|---|" + "---|" * len(TFS)]
    for t in TIERS:
        row = []
        for tf in TFS:
            c = G.get((var, t, tf))
            if c is None:
                row.append("")
                continue
            if fam == "XS":
                f = c.get("xs")
                if not f:
                    row.append("")
                    continue
                if f.get("with_is"):
                    row.append(f"{_fmt(f['final_ho']['sharpe'])} / {_fmt(f['schemes']['CPCV']['median'])}")
                else:
                    row.append(f"{_fmt(f['late25']['final_ho']['sharpe'])} / {_fmt(f['late25']['schemes']['CPCV']['median'])} †")
                continue
            if c["with_is"]:
                f = c["families"][fam]
                row.append(f"{_fmt(f['final_ho']['sharpe'])} / {_fmt(f['schemes']['CPCV']['median'])}")
            else:
                f = c["late25"]["families"][fam]
                row.append(f"{_fmt(f['final_ho']['sharpe'])} / {_fmt(f['schemes']['CPCV']['median'])} †")
        lines.append(f"| {t} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def heat_late25(G: dict, var: str, fam: str) -> str:
    lines = [f"| {fam} late25 ({var}) | " + " | ".join(TFS) + " |", "|---|" + "---|" * len(TFS)]
    for t in TIERS:
        row = []
        for tf in TFS:
            c = G.get((var, t, tf))
            if c is None:
                row.append("")
                continue
            f = c["late25"]["families"][fam] if fam != "E0" else None
            if fam == "E0":
                fx = c["late25"]["fixed"]["II"]
                row.append(f"{_fmt(fx['is']['sharpe'])} / {_fmt(fx['ho']['sharpe'])}")
            else:
                row.append(f"{_fmt(f['schemes']['K5']['sharpe'])} / {_fmt(f['final_ho']['sharpe'])}")
        lines.append(f"| {t} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def cost_table_A(G: dict, var: str) -> str:
    lines = [f"| E0 Type II ({var}) | tf | trades (whole) | gross bp/trade | cost bp/trade | net bp/trade | cost / gross | hold h | late25 sel Sharpe | late25 HO Sharpe |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for t in TIERS:
        for tf in TFS:
            c = G.get((var, t, tf))
            if c is None:
                continue
            a, b = c["late25"]["fixed"]["II"]["is"], c["late25"]["fixed"]["II"]["ho"]
            n = a.get("trades", 0) + b.get("trades", 0)
            if n == 0:
                continue
            w = lambda k: (a.get(k, 0) * a.get("trades", 0) + b.get(k, 0) * b.get("trades", 0)) / n
            gross, net = w("gross_bp"), w("net_bp")
            share = (gross - net) / abs(gross) if abs(gross) > 1e-9 else float("nan")       # costs + funding over |gross|, pooled
            lines.append(f"| {t} | {tf} | {n} | {gross:+.1f} | {gross - net:.1f} | {net:+.1f} | {_fmt(share, '{:.2f}')} | "
                         f"{w('hold_h'):.1f} | {_fmt(a['sharpe'])} | {_fmt(b['sharpe'])} |")
    return "\n".join(lines)


def cell_rows(c: dict, fam_get, label: str) -> list[str]:
    out = []
    keys = ["sharpe", "t_nw", "dsr", "sortino", "maxdd", "dd_days", "calmar", "hit", "payoff", "cost_share_gross", "sharpe_2x", "trades", "hold_h", "net_bp"]
    for scheme, m in fam_get(c):
        if not m:
            continue
        out.append(f"| {label} | {scheme} | " + " | ".join(_fmt(m.get(k), "{:.3g}") if not isinstance(m.get(k), int) else str(m.get(k)) for k in keys) + " |")
    return out


def full_tables_A(G: dict) -> str:
    hdr = "| cell | scheme | Sharpe | NW t | DSR | Sortino | maxDD | DD days | Calmar | hit | payoff | cost/gross | Sharpe 2x | trades | hold h | net bp |"
    sep = "|---|---|" + "---|" * 14
    parts = ["## Part A: every cell x family x scheme (TradFi perps)", ""]
    for var in VARS:
        for fam in ("II", "I", "GPS", "XS"):
            parts += [f"### {fam} ({var})", "", hdr, sep]
            for t in TIERS:
                for tf in TFS:
                    c = G.get((var, t, tf))
                    if c is None:
                        continue

                    def get(c, fam=fam):
                        rows = []
                        f = c.get("xs") if fam == "XS" else (c["families"][fam] if c["with_is"] else None)
                        if fam == "XS" and f and not f.get("with_is"):
                            f = None
                        if f:
                            rows += [(s, f["schemes"][s]) for s in f["schemes"]] + [("FINAL IS", f["final_is"]), ("HOLDOUT", f["final_ho"])]
                            rows.append(("PBO", {"sharpe": f.get("pbo")}))
                        l2 = (c.get("xs") or {}).get("late25") if fam == "XS" else c["late25"]["families"][fam]
                        if l2:
                            rows += [("late25 K5", l2["schemes"]["K5"]), ("late25 CPCV", l2["schemes"]["CPCV"]), ("late25 HO", l2["final_ho"])]
                        return rows
                    parts += cell_rows(c, get, f"{t} {tf}")
            parts.append("")
    return "\n".join(parts)


def figures_A(G: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for r, var in enumerate(VARS):
        for ci, fam in enumerate(("II", "I", "XS")):
            M = np.full((4, 5), np.nan)
            for i, t in enumerate(TIERS):
                for j, tf in enumerate(TFS):
                    c = G.get((var, t, tf))
                    if c is None:
                        continue
                    f = c.get("xs") if fam == "XS" else c["late25"]["families"][fam]
                    if fam == "XS":
                        f = f["late25"] if f else None
                    if f:
                        M[i, j] = f["final_ho"]["sharpe"]
            ax = axes[r, ci]
            im = ax.imshow(np.clip(M, -5, 5), cmap="RdBu", vmin=-5, vmax=5)
            for i in range(4):
                for j in range(5):
                    if np.isfinite(M[i, j]):
                        ax.text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=8)
            ax.set_xticks(range(5), TFS)
            ax.set_yticks(range(4), TIERS)
            ax.set_title(f"{fam} {var}: late25 holdout Sharpe")
    fig.colorbar(im, ax=axes, shrink=0.6)
    fig.savefig(FIG / "heatmap_A.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    # equity of the late25 books per tier (1h), selection part then holdout
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for i, t in enumerate(TIERS):
        ax = axes[i]
        for var, ls in (("S24", "-"), ("SESS", "--")):
            c = G.get((var, t, "1h"))
            if not c:
                continue
            for lab, s in (("II sel", c["late25"]["families"]["II"]["series"]), ("E0 II", None)):
                if s is not None:
                    y = np.r_[s["k5_oos"], s["final_ho"]]
                else:
                    y = np.r_[c["late25"]["fixed"]["II"]["series_is"], c["late25"]["fixed"]["II"]["series_ho"]]
                ax.plot(np.cumsum(y), ls, label=f"{lab} {var}")
            ax.axvline(len(c["late25"]["families"]["II"]["series"]["k5_oos"]), color="k", ls=":")
        ax.set_title(f"{t} 1h (late25 split)")
        ax.legend(fontsize=7)
    fig.savefig(FIG / "equity_A_1h.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def entries_offsession(G: dict) -> dict:
    """Descriptive: share of S24 E0 Type II entries signalled off-session / on weekends, and their mean R."""
    out = {}
    u = D.universe()["symbols"]
    for tf in ("5m", "15m", "1h"):
        stem = V.RUNS / f"A_S24_{tf}"
        if not Path(f"{stem}.json").exists():
            continue
        Dd = V.load(stem)
        tr, c = Dd["trades"], Dd["tcol"]
        if not len(tr):
            continue
        e0 = V.fixed_books(Dd["books"])["II"]
        t = tr[tr[:, c["book"]] == e0]
        syms = [s["sym"] for s in Dd["man"]["symbols"]]
        bm = E.BAR_MS[tf]
        sig = t[:, c["sig_ts"]].astype(np.int64)
        ins = np.zeros(len(t), bool)
        for si in np.unique(t[:, c["sym"]].astype(int)):
            m = t[:, c["sym"]].astype(int) == si
            ins[m] = D.in_session(sig[m], bm, D.asset_class(u[syms[si]]))
        wk = D.weekend(sig)
        R = t[:, c["net"]] / t[:, c["dl"]]
        out[tf] = {"n": int(len(t)), "off_session_share": float(1 - ins.mean()), "weekend_share": float(wk.mean()),
                   "R_in": float(R[ins].mean()) if ins.any() else None, "R_off": float(R[~ins].mean()) if (~ins).any() else None,
                   "R_weekend": float(R[wk].mean()) if wk.any() else None}
    return out


def record_A(T: dict) -> None:
    from ai_trader.research import hypotheses as H
    seg = {"is": "llm_in_sample", "ho": "clean_holdout"}
    note = "DCXT Part A (research/reports/dcxt_2026-12-19.md); Bybit TradFi perps; in-sample 2026-03-12..06-30 (few names), holdout 07-01..12-18 read once"
    data = "data/research/dcxt/eval/summary_A.json"
    for s in ("is", "ho"):
        H.record("H-DCXT-1", seg[s], verdict(T[f"H1_{s}"]["z"]), T[f"H1_{s}"], note, data)
        for hid, key in (("H-DCXT-2", "H2"), ("H-DCXT-2a", "H2a"), ("H-DCXT-2s", "H2s"), ("H-DCXT-11", "H11")):
            H.record(hid, seg[s], verdict(T[key][s]["t"]), T[key][s] | {"per_tier": T[key].get("per_tier")}, note, data)
        H.record("H-DCXT-3", seg[s], verdict(T[f"H3_{s}"]["z"], direction=-1), T[f"H3_{s}"], note, data)
        H.record("H-DCXT-6", seg[s], verdict(T[f"H6_{s}"]["z"]), T[f"H6_{s}"], note, data)
        h8 = T[f"H8_{s}"]
        H.record("H-DCXT-8", seg[s], "supports" if h8["p"] < 0.05 else ("contradicts" if (h8["share"] or 0) < 0.5 else "inconclusive"), h8, note, data)
        H.record("H-DCXT-13", seg[s], verdict(T[f"H13_{s}"]["t"], two_sided=True), T[f"H13_{s}"], note + "; two-sided", data)


def report_A(record: bool = False) -> dict:
    G = gather_A()
    T = tests_A(G)
    T["offsession"] = entries_offsession(G)
    EVAL.mkdir(parents=True, exist_ok=True)
    (EVAL / "summary_A.json").write_text(json.dumps(T, default=float, indent=1), encoding="utf-8")
    md = ["# DCXT tables (2026-12-19)", "", "Cells: 'holdout Sharpe of the FINAL in-fold selection / CPCV median OOS path Sharpe'; † = holdout-only cell "
          "(< 30 in-sample days with a tier member), shown on the late25 split instead.", ""]
    for var in VARS:
        for fam in ("II", "I", "GPS", "XS"):
            md += [heat_A(G, var, fam), ""]
    for var in VARS:
        for fam in ("II", "I", "GPS", "E0"):
            md += [heat_late25(G, var, fam), ""]
        md += [cost_table_A(G, var), ""]
    md.append(full_tables_A(G))
    (REP / "dcxt_tables_2026-12-19.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    figures_A(G)
    if record:
        record_A(T)
    print(json.dumps({k: v for k, v in T.items() if not k.startswith(("H1_", "H6_"))}, default=float)[:6000])
    return T


# ------------------------------------------------------------------ Part B


def _daily_book(stem: Path, book: int) -> tuple[np.ndarray, np.ndarray, int]:
    """[n_days, NS] daily stats of one book (both entry segments, by exit day) and the absolute day ms of index 0."""
    Dd = V.load(stem)
    x = Dd["daily"][book, 0].sum(0)
    return x, Dd["man"], Dd["man"]["day0_ms"]


def venue_pair(cfd: str, comm: str, tf: str) -> dict | None:
    from ai_trader.research import dcxt_ticks as K
    perp = K.PERP_OF.get(cfd)
    bs, ps = V.RUNS / f"B_{cfd}_{comm}_{tf}", V.RUNS / f"P_{perp}_{tf}"
    if perp is None or not Path(f"{bs}.json").exists() or not Path(f"{ps}.json").exists():
        return None
    books = json.loads((V.RUNS / "books.json").read_text(encoding="utf-8"))["books"]
    e0 = V.fixed_books(books)["II"]
    xb, mb, d0b = _daily_book(bs, e0)
    xp, mp, d0p = _daily_book(ps, e0)
    lo = max(mb["start_ms"], mp["start_ms"])
    hi = min(mb["split"]["end_ms"], D.HI_MS)
    if hi <= lo:
        return {"perp": perp, "common_days": 0}
    days = np.arange(lo - lo % D.DAY, hi, D.DAY)
    ib, ip = (days - d0b) // D.DAY, (days - d0p) // D.DAY
    ok = (ib >= 0) & (ib < xb.shape[0]) & (ip >= 0) & (ip < xp.shape[0])
    act = V.active_days(mb)
    if act is not None:
        ok &= act[np.clip(ib, 0, len(act) - 1)]
    days, ib, ip = days[ok], ib[ok], ip[ok]
    B, P = xb[ib], xp[ip]
    r0 = E.RISK
    seg = (days >= mb["cutoff_ms"]).astype(int)
    out = {"perp": perp, "proxy": perp == "SPXLUSDT", "common_days": int(len(days)), "split": mb["split"]["split"], "segments": {},
           "first_common": int(days[0]) if len(days) else None, "last_common": int(days[-1]) if len(days) else None}
    for s, name in ((0, "is"), (1, "ho")):
        m = seg == s
        if m.sum() < 5:
            continue
        d = r0 * (B[m, E.COL["sR"]] - P[m, E.COL["sR"]])
        v = {"diff": tstat(d)}
        for lab, X_ in (("cfd", B[m]), ("perp", P[m])):
            n = X_[:, E.COL["n"]].sum()
            v[lab] = {"trades": int(n), "sharpe": E.sharpe(r0 * X_[:, E.COL["sR"]]),
                      "gross_bp": float(X_[:, E.COL["sgross"]].sum() / n * 1e4) if n else None,
                      "net_bp": float(X_[:, E.COL["snet"]].sum() / n * 1e4) if n else None,
                      "gross_R": float(X_[:, E.COL["sgrossR"]].sum() / n) if n else None,
                      "cost_R": float(X_[:, E.COL["scostR"]].sum() / n) if n else None,
                      "net_R": float(X_[:, E.COL["sR"]].sum() / n) if n else None}
        out["segments"][name] = v
        out.setdefault("series", {})[name] = d.tolist()
    return out


def gather_B(sym: str) -> dict:
    from ai_trader.research import dcxt_ticks as K
    meta = _j(K.BARS / sym / "meta.json") or {}
    R = {"meta": {k: v for k, v in meta.items() if k != "sig"}, "cells": {}}
    for comm in ("C6", "C0"):
        for tf in TFS:
            ev = _j(EVAL / f"B_{sym}_{comm}_{tf}.json")
            if not ev:
                continue
            c = ev["cells"]["SYM"]
            c["xs"] = (_j(XS.XS / f"B_{sym}_{comm}_{tf}.json") or {}).get("SYM")
            c["venue"] = venue_pair(sym, comm, tf)
            R["cells"][f"{comm}_{tf}"] = c
    return R


def summary_line(c: dict) -> dict:
    """Headline metrics of one CFD cell (cutoff split if it has an in-sample, else late25)."""
    out = {"split": c.get("split", {}).get("split"), "with_is": c["with_is"]}
    src = c if c["with_is"] else c["late25"]
    fam = src["families"]
    fx = src["fixed"]
    for f in ("II", "I", "GPS"):
        m = fam[f]
        out[f] = {"K5": m["schemes"]["K5"]["sharpe"], "CPCV_med": m["schemes"]["CPCV"]["median"], "PBO": m.get("pbo"),
                  "HO": m["final_ho"]["sharpe"], "HO_t": m["final_ho"]["t_nw"], "HO_trades": m["final_ho"]["trades"],
                  "HO_net_bp": m["final_ho"].get("net_bp"), "HO_cost_share": m["final_ho"].get("cost_share_gross"),
                  "DSR": m["schemes"]["K5"].get("dsr"), "HO_maxdd": m["final_ho"].get("maxdd"), "HO_hit": m["final_ho"].get("hit")}
    for k in ("II", "I"):
        a, b = fx[k]["is"], fx[k]["ho"]
        out[f"E0_{k}"] = {"IS": a["sharpe"], "HO": b["sharpe"], "IS_trades": a["trades"], "HO_trades": b["trades"],
                          "IS_gross_bp": a.get("gross_bp"), "IS_net_bp": a.get("net_bp"), "HO_gross_bp": b.get("gross_bp"), "HO_net_bp": b.get("net_bp"),
                          "IS_cost_share": a.get("cost_share_gross"), "hold_h": a.get("hold_h")}
    x = c.get("xs")
    if x:
        xs_src = x if x.get("with_is") else x["late25"]
        out["LMOM"] = {"K5": xs_src["schemes"]["K5"]["sharpe"], "HO": xs_src["final_ho"]["sharpe"], "HO_t": xs_src["final_ho"]["t_nw"],
                       "HO_trades": xs_src["final_ho"]["trades"], "HO_net_bp": xs_src["final_ho"].get("net_bp")}
    return out


def tests_B(Rs: dict[str, dict]) -> dict:
    res = {}
    cells = [(s, k, c) for s, R in Rs.items() for k, c in R["cells"].items() if k.startswith("C6_")]

    def series(c, fam, seg, late=False):
        src = c["late25"] if (late or not c["with_is"]) else c
        if late and fam == "LMOM":
            x = c.get("xs")
            return x["late25"]["series"]["k5_oos" if seg == "is" else "final_ho"] if x else None
        if fam == "E0":
            return src["fixed"]["II"]["series_is" if seg == "is" else "series_ho"]
        if fam == "LMOM":
            x = c.get("xs")
            if not x:
                return None
            x = x if x.get("with_is") else x["late25"]
            return x["series"]["k5_oos" if seg == "is" else "final_ho"]
        return src["families"][fam]["series"]["k5_oos" if seg == "is" else "final_ho"]
    for name, fam in (("H14", "II"), ("H14a", "E0"), ("H14m", "LMOM")):
        res[name] = {seg: {**tstat(meta([series(c, fam, seg) for _, _, c in cells])), "n_cells": len(cells)} for seg in ("is", "ho")}
        res[name + "_late25"] = {seg: {**tstat(meta([series(c, fam, seg, True) for _, _, c in cells])), "n_cells": len(cells)} for seg in ("is", "ho")}
    d = {"is": [], "ho": []}
    for _, k, c in cells:
        v = c.get("venue")
        if v and k.split("_")[1] != "1m":
            for seg in ("is", "ho"):
                if v.get("series", {}).get(seg):
                    d[seg].append(v["series"][seg])
    res["H15"] = {seg: {**tstat(meta(d[seg])), "n_pairs_tf": len(d[seg])} for seg in ("is", "ho")}
    return res


def report_B(syms: list[str], record: bool = False) -> dict:
    Rs = {s: gather_B(s) for s in syms}
    out = {"symbols": {}, "tests": tests_B(Rs)}
    for s, R in Rs.items():
        late = lambda c: summary_line({**c, "with_is": False, "xs": ({**c["xs"], "with_is": False} if c.get("xs") else None)})
        out["symbols"][s] = {"meta": R["meta"], "cells": {k: {"cutoff": summary_line(c), "late25": late(c)} for k, c in R["cells"].items()},
                             "venue": {k: {kk: vv for kk, vv in (c.get("venue") or {}).items() if kk != "series"} for k, c in R["cells"].items()}}
    (EVAL / "summary_B.json").write_text(json.dumps(out, default=float, indent=1), encoding="utf-8")
    if record:
        from ai_trader.research import hypotheses as H
        T = out["tests"]
        splits = {s: R["meta"].get("first_day", "?") + ".." + R["meta"].get("last_day", "?") for s, R in Rs.items()}
        anyc = next(iter(next(iter(Rs.values()))["cells"].values()), {})
        flag = anyc.get("split", {}).get("split", "?")
        note = (f"DCXT Part B (research/reports/dcxt_2026-12-19.md); BlackBull CFD ticks {splits}; split {flag}"
                + (" (late25 = latest 25 % of tick days, post-cutoff, flagged)" if flag == "late25" else ""))
        seg = {"is": "llm_in_sample", "ho": "clean_holdout"}
        for s_ in ("is", "ho"):
            for hid, key in (("H-DCXT-14", "H14"), ("H-DCXT-14a", "H14a"), ("H-DCXT-14m", "H14m")):
                H.record(hid, seg[s_], verdict(T[key][s_]["t"]), T[key][s_], note + "; C6 costs", "data/research/dcxt/eval/summary_B.json")
            H.record("H-DCXT-15", seg[s_], verdict(T["H15"][s_]["t"], two_sided=True), T["H15"][s_], note + "; two-sided; 5m-4h",
                     "data/research/dcxt/eval/summary_B.json")
    print(json.dumps(out, default=float)[:8000])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["A", "B"])
    ap.add_argument("--sym", nargs="*", default=[])
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args()
    if a.part == "A":
        report_A(a.record)
    else:
        report_B(a.sym, a.record)


if __name__ == "__main__":
    main()
