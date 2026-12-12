"""WKMMF evaluation: tests of H-WKMMF-1..20, Holm per segment, tables, result recording, notebook aggregates.

    uv run python -m ai_trader.research.wkmmf_eval eval     -> data/research/wkmmf/eval.json (+ tables/*.parquet)
    uv run python -m ai_trader.research.wkmmf_eval record   -> appends every H-WKMMF row to research/hypotheses_results.jsonl
    uv run python -m ai_trader.research.wkmmf_eval nbprep   -> small parquet aggregates for the notebooks
"""

from __future__ import annotations

import argparse
import glob
import json
from datetime import date

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from ai_trader.research import wkmm_study as ws
from ai_trader.research import wkmmf_flow as wf
from ai_trader.research import wkmmf_run as wrun

OUT = wf.OUT
TAB = OUT / "tables"
SEGS = ("llm_in_sample", "clean_holdout")
IDS = [f"H-WKMMF-{i}" for i in range(1, 21)]
COND = {"H-WKMMF-4": ("vpin50_pct", True), "H-WKMMF-5": ("bvc_vpin50_pct", False), "H-WKMMF-6": ("adv_tfi15", True),
        "H-WKMMF-7": ("lam_rel", True), "H-WKMMF-8": ("tox_z", True), "H-WKMMF-9": ("vr2", False),
        "H-WKMMF-10": ("volx", False)}
GATES = {"H-WKMMF-13": "vpin50_pct", "H-WKMMF-14": "bvc_vpin50_pct", "H-WKMMF-15": "tfi15", "H-WKMMF-16": "lam_rel",
         "H-WKMMF-17": "tox_z", "H-WKMMF-18": "vr2", "H-WKMMF-19": "volx"}
EXTRA = ("H", "adv_bvc_tfi15", "vpin10", "big60")          # descriptive buckets (Hurst reference etc.)


def _date(df: pd.DataFrame) -> pd.DataFrame:
    if "fri" in df:
        df["fri"] = pd.to_datetime(df.fri).dt.date
    return df


def load(name: str) -> pd.DataFrame:
    return _date(pd.read_parquet(OUT / name))


def seg_of(fri) -> str:
    return ws.segment(fri)


# ---------------------------------------------------------------- statistics helpers

def weekly(df: pd.DataFrame, strat: str, mask=None) -> pd.Series:
    r = df[df.strat == strat]
    if mask is not None:
        r = r[mask(r)]
    return r.groupby("fri").net.mean().sort_index()


def nw(x) -> dict:
    m = ws.nw_mean(np.asarray(x, float))
    return {**m, "p_up": ws.p_upper(m["t"], m["n"])}


def boot_mk(fa: pd.DataFrame, fb: pd.DataFrame, n: int = 2000, seed: int = 11) -> dict:
    """Fill-weighted mean mk15 of a minus b; weekend-clustered bootstrap, one-sided p (diff <= 0)."""
    ga = fa.groupby("fri").mk15.agg(["sum", "count"])
    gb = fb.groupby("fri").mk15.agg(["sum", "count"])
    w = sorted(set(ga.index) | set(gb.index))
    ga, gb = ga.reindex(w).fillna(0), gb.reindex(w).fillna(0)
    def stat(ix):
        a, b = ga.iloc[ix], gb.iloc[ix]
        return a["sum"].sum() / max(a["count"].sum(), 1) - b["sum"].sum() / max(b["count"].sum(), 1)
    if not w:
        return {"diff": np.nan, "p_one": np.nan}
    d0 = stat(np.arange(len(w)))
    rng = np.random.default_rng(seed)
    bs = np.array([stat(rng.integers(0, len(w), len(w))) for _ in range(n)])
    return {"diff": float(d0), "p_one": float(np.mean(bs <= 0)), "ci90": [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))],
            "mk_a": float(ga["sum"].sum() / max(ga["count"].sum(), 1)), "mk_b": float(gb["sum"].sum() / max(gb["count"].sum(), 1)),
            "n_a": int(ga["count"].sum()), "n_b": int(gb["count"].sum())}


def cl_ols(y, X, groups) -> dict:
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    g = np.asarray(groups)
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X, g = y[ok], X[ok], g[ok]
    G = len(np.unique(g))
    if len(y) < 30 or G < 3:
        return {"slope": np.nan, "se": np.nan, "t": np.nan, "n": int(len(y)), "g": G, "p_one": np.nan}
    res = sm.OLS(y, sm.add_constant(X)).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g)[0]})
    t = float(res.tvalues[1])
    out = {"slope": float(res.params[1]), "se": float(res.bse[1]), "t": t, "n": int(len(y)), "g": G,
           "p_one": float(stats.t.cdf(t, G - 1)), "const": float(res.params[0])}
    if X.shape[1] > 1:
        out["other"] = {"coef": [float(v) for v in res.params[2:]], "t": [float(v) for v in res.tvalues[2:]]}
    return out


def winsor_bounds(f: pd.DataFrame, col: str) -> tuple[float, float]:
    v = f[(f.segment == "llm_in_sample")][col].dropna()
    return (float(v.quantile(0.01)), float(v.quantile(0.99))) if len(v) else (-np.inf, np.inf)


def buckets(f: pd.DataFrame, col: str, q: int = 5) -> pd.DataFrame:
    v = f[f.segment == "llm_in_sample"][col].dropna()
    if len(v) < 50:
        return pd.DataFrame()
    edges = np.unique(np.quantile(v, np.linspace(0, 1, q + 1)[1:-1]))
    f = f[np.isfinite(f[col])].copy()
    f["b"] = np.searchsorted(edges, f[col].values, side="right")
    rows = []
    for (seg, b), g in f.groupby(["segment", "b"]):
        w = g.groupby("fri").mk15.agg(["sum", "count"])
        m = w["sum"].sum() / w["count"].sum()
        # weekend-clustered SE of a ratio mean
        if len(w) >= 3:
            e = (w["sum"] - m * w["count"]).values
            se = float(np.sqrt(np.sum(e**2)) / w["count"].sum() * np.sqrt(len(w) / (len(w) - 1)))
        else:
            se = np.nan
        rows.append({"filter": col, "segment": seg, "bucket": int(b) + 1, "n": int(len(g)), "mk15": float(m), "se": se,
                     "lo": float(g[col].min()), "hi": float(g[col].max())})
    out = pd.DataFrame(rows)
    out.attrs["edges"] = edges.tolist()
    return out


def holm(p: dict) -> dict:
    return ws.holm(p)


def verdict(sign_ok: bool, p_adj: float, n_w: int, extra_ok: bool = True, min_w: int = 8) -> str:
    if n_w < min_w or not np.isfinite(p_adj):
        return "inconclusive"
    if not sign_ok:
        return "contradicts"
    return "supports" if (p_adj < 0.05 and extra_ok) else "inconclusive"


# ---------------------------------------------------------------- summaries

def summarize(r: pd.DataFrame) -> dict:
    if not len(r):
        return {}
    w = r.groupby("fri").agg(net=("net", "sum"), dd=("w_dd", "first"))
    wk = r.groupby("fri").net.mean()
    m = ws.nw_mean(wk.values)
    f = r.fills.sum()
    out = {"net_symwk": float(r.net.mean()), "nw_mean_wk": m["mean"], "nw_t": m["t"], "n_weekends": int(len(w)),
           "book_usd_wk": float(w.net.mean()), "worst_wk": float(w.net.min()), "best_wk": float(w.net.max()),
           "mean_dd": float(w.dd.mean()), "worst_dd": float(w.dd.min()), "pct_wk_pos": float((w.net > 0).mean()),
           "fills_symwk": float(r.fills.mean()), "n_symwk": int(len(r))}
    for h in (1, 5, 15, 60):
        out[f"mk{h}"] = float(r[f"mk{h}"].sum() / f) if f else np.nan
    out["net_bp_fill"] = float((r.net / r.lot_usd).sum() * 1e4 / f) if f else np.nan
    if "n_recentre" in r:
        out["recentres_symwk"] = float(r.n_recentre.mean())
    return out


# ---------------------------------------------------------------- evaluation

def evaluate() -> dict:
    TAB.mkdir(parents=True, exist_ok=True)
    rep = _date(pd.read_parquet(ws.OUT / "replay.parquet"))
    grid = load("grid_rep.parquet")
    gsel = json.loads((OUT / "grid_sel.json").read_text(encoding="utf-8"))
    gstar = gsel["G_star"]
    gf = load("grid_fills.parquet")
    fD = load("fills_D.parquet")
    gate = load("gate_rep.parquet")
    gfl = load("gate_fills.parquet")
    tsel = json.loads((OUT / "gate_sel.json").read_text(encoding="utf-8"))
    res: dict = {"G_star": gstar, "grid_sel": {k: v for k, v in gsel.items() if k != "scores"}, "gate_sel": tsel,
                 "seg": {s: {} for s in SEGS}, "tables": {}}
    # ---------- replay table
    rows = []
    for seg in SEGS:
        for nm in ("B1", "B2", "D"):
            rows.append({"book": nm, "segment": seg, **summarize(rep[(rep.strat == nm) & (rep.segment == seg)])})
        for nm in sorted(grid.strat.unique()):
            r = grid[(grid.strat == nm) & (grid.segment == seg)]
            rows.append({"book": ("G* " if nm == gstar else "") + nm, "form": r.form.iloc[0] if len(r) else "", "segment": seg, **summarize(r)})
        for nm in sorted(gate.strat.unique()):
            r = gate[(gate.strat == nm) & (gate.segment == seg)]
            rows.append({"book": nm + " (all books)", "segment": seg, **summarize(r)})
            rt = r[r.tick]
            rows.append({"book": nm + " (tick subset)", "segment": seg, **summarize(rt)})
    rt = pd.DataFrame(rows)
    rt.to_parquet(TAB / "replay_table.parquet", index=False)
    # ---------- per-weekend book P&L (G*, B1, D, DH)
    pw = pd.concat([rep[rep.strat.isin(["B1", "D", "B2"])].groupby(["fri", "strat"]).agg(net=("net", "sum"), dd=("w_dd", "first"), fills=("fills", "sum")).reset_index(),
                    grid[grid.strat == gstar].assign(strat="G*").groupby(["fri", "strat"]).agg(net=("net", "sum"), dd=("w_dd", "first"), fills=("fills", "sum")).reset_index(),
                    gate[gate.strat == "DH"].groupby(["fri", "strat"]).agg(net=("net", "sum"), dd=("w_dd", "first"), fills=("fills", "sum")).reset_index()])
    pw["segment"] = pw.fri.map(seg_of)
    pw.to_parquet(TAB / "per_weekend.parquet", index=False)
    pvals = {s: {} for s in SEGS}
    det = {s: {} for s in SEGS}
    for seg in SEGS:
        g = grid[grid.segment == seg]
        d = rep[rep.segment == seg]
        # H1
        m = nw(weekly(g, gstar).values)
        det[seg]["H-WKMMF-1"] = {**m, "p_one": m["p_up"], "sign_ok": m["mean"] > 0}
        # H2
        diff = (weekly(g, gstar) - weekly(d, "D")).dropna()
        m = nw(diff.values)
        det[seg]["H-WKMMF-2"] = {**m, "p_one": m["p_up"], "sign_ok": m["mean"] > 0, "vs_B1": nw((weekly(g, gstar) - weekly(d, "B1")).dropna().values)}
        # H3
        fa = gf[gf.fri.map(seg_of) == seg]
        fb = fD[fD.segment == seg]
        b = boot_mk(fa, fb)
        det[seg]["H-WKMMF-3"] = {**b, "sign_ok": b["diff"] > 0, "n": int(fa.fri.nunique())}
        # conditional
        for hid, (col, tick) in COND.items():
            f = fD[(fD.segment == seg)]
            if tick:
                f = f[f.tick.astype(bool)]
            x = f[col].values.astype(float)
            if col in wrun.WINSOR:
                lo, hi = winsor_bounds(fD, col)
                x = np.clip(x, lo, hi)
            r = cl_ols(f.mk15.values, x, f.fri.astype(str).values)
            det[seg][hid] = {**r, "sign_ok": r["slope"] < 0, "n_w": r["g"], "filter": col}
        # incremental beyond H
        for hid, col in (("H-WKMMF-11", "adv_tfi15"), ("H-WKMMF-12", "vpin50_pct")):
            f = fD[(fD.segment == seg) & fD.tick.astype(bool)]
            r = cl_ols(f.mk15.values, np.column_stack([f[col].values, f["H"].values]), f.fri.astype(str).values)
            det[seg][hid] = {**r, "sign_ok": r["slope"] < 0, "n_w": r["g"], "filter": col, "H_coef": r.get("other", {})}
        # gates
        gs = gate[gate.segment == seg]
        gfs = gfl[gfl.fri.map(seg_of) == seg]
        for hid, k in GATES.items():
            nm = f"D_{k}"
            tick = k in wrun.TICK_FILTERS
            msk = (lambda r: r.tick) if tick else None
            diff = (weekly(gs, nm, msk) - weekly(gs, "D", msk)).dropna()
            m = nw(diff.values)
            fa = gfs[(gfs.strat == nm) & (gfs.tick if tick else True)]
            fb = gfs[(gfs.strat == "D") & (gfs.tick if tick else True)]
            b = boot_mk(fa, fb)
            det[seg][hid] = {**m, "p_one": m["p_up"], "sign_ok": m["mean"] > 0, "mk": b, "extra_ok": b["diff"] > 0 and b["p_one"] < 0.05,
                             "gate_on": float(gs[gs.strat == nm].gate_on.mean())}
        k = tsel["dh_flow"]
        nm = f"DH+{k}"
        diff = (weekly(gs, nm, lambda r: r.tick) - weekly(gs, "DH", lambda r: r.tick)).dropna()
        m = nw(diff.values)
        b = boot_mk(gfs[(gfs.strat == nm) & gfs.tick], gfs[(gfs.strat == "DH") & gfs.tick])
        det[seg]["H-WKMMF-20"] = {**m, "p_one": m["p_up"], "sign_ok": m["mean"] > 0, "flow": k, "mk": b}
        dh = (weekly(gs, "DH", lambda r: r.tick) - weekly(gs, "D", lambda r: r.tick)).dropna()
        det[seg]["ref_DH_vs_D_tick"] = nw(dh.values)
        for hid in IDS:
            pvals[seg][hid] = det[seg][hid].get("p_one", np.nan)
    # ---------- Holm and verdicts
    for seg in SEGS:
        adj = holm(pvals[seg])
        for hid in IDS:
            d = det[seg][hid]
            n_w = d.get("n_w", d.get("n", 0))
            d["p_holm"] = adj.get(hid, np.nan)
            d["verdict"] = verdict(bool(d["sign_ok"]), d["p_holm"], int(n_w or 0), bool(d.get("extra_ok", True)))
        res["seg"][seg] = det[seg]
    # ---------- (C) combined candidate H-WKMMF-21 (own family, single test)
    combo = load("combo_rep.parquet")
    csel = json.loads((OUT / "combo_sel.json").read_text(encoding="utf-8"))
    cname = f"C[{csel['chosen']}]"
    res["combo_sel"] = csel
    for seg in SEGS:
        q = combo[combo.segment == seg]
        m = nw(weekly(q, cname).values)
        dm = nw((weekly(q, cname) - weekly(q, "C[none]")).dropna().values)
        d = {**m, "p_one": m["p_up"], "p_holm": m["p_up"], "sign_ok": m["mean"] > 0, "C_minus_Gstar": dm, "C": cname}
        d["verdict"] = verdict(d["sign_ok"], d["p_one"], int(m["n"]))
        det[seg]["H-WKMMF-21"] = d
        res["seg"][seg]["H-WKMMF-21"] = d
    crow = []
    for seg in SEGS:
        crow.append({"book": f"C = G* + {csel['chosen']} gate", "segment": seg, **summarize(combo[(combo.strat == cname) & (combo.segment == seg)])})
    pd.concat([rt, pd.DataFrame(crow)], ignore_index=True).to_parquet(TAB / "replay_table.parquet", index=False)
    pw2 = combo[combo.strat == cname].groupby("fri").agg(net=("net", "sum"), dd=("w_dd", "first"), fills=("fills", "sum")).reset_index().assign(strat="C")
    pw2["segment"] = pw2.fri.map(seg_of)
    pd.concat([pw, pw2], ignore_index=True).to_parquet(TAB / "per_weekend.parquet", index=False)
    res["overall"] = {}
    for hid in [*IDS, "H-WKMMF-21"]:
        a, b = det["llm_in_sample"][hid], det["clean_holdout"][hid]
        ins_ok = bool(a["sign_ok"]) and np.isfinite(a.get("p_one", np.nan)) and a["p_one"] < 0.05
        if b["verdict"] == "contradicts":
            v = "contradicts"
        elif ins_ok and b["verdict"] == "supports":
            v = "supports"
        else:
            v = "inconclusive"
        res["overall"][hid] = v
    # ---------- bucket tables (registered filters + descriptive extras)
    bt = []
    for col, tick in [*COND.values(), *((c, c != "H" and c != "adv_bvc_tfi15") for c in EXTRA)]:
        f = fD[fD.tick.astype(bool)] if tick else fD
        b = buckets(f, col)
        if len(b):
            bt.append(b)
    bt = pd.concat(bt, ignore_index=True)
    bt.to_parquet(TAB / "buckets.parquet", index=False)
    # within-symbol robustness (demeaned) for the registered filters, holdout and in-sample
    rob = {}
    for hid, (col, tick) in COND.items():
        for seg in SEGS:
            f = fD[(fD.segment == seg)]
            if tick:
                f = f[f.tick.astype(bool)]
            f = f[np.isfinite(f[col]) & np.isfinite(f.mk15)]
            if len(f) < 50:
                continue
            x = f[col] - f.groupby("symbol")[col].transform("mean")
            y = f.mk15 - f.groupby("symbol").mk15.transform("mean")
            rob[f"{hid}|{seg}"] = cl_ols(y.values, x.values, f.fri.astype(str).values)
    res["within_symbol"] = rob
    # class split of the TFI / VPIN relation (descriptive)
    cls = {}
    for col in ("adv_tfi15", "vpin50_pct", "H"):
        for (seg, ac), f in fD[fD.tick.astype(bool)].groupby(["segment", "aclass"]):
            r = cl_ols(f.mk15.values, f[col].values, f.fri.astype(str).values)
            cls[f"{col}|{seg}|{ac}"] = {"slope": r["slope"], "t": r["t"], "n": r["n"]}
    res["by_class"] = cls
    # grid in-sample scores (all 72) and per-form holdout table
    sc = pd.Series(gsel["scores"])
    res["grid_ins_scores_top10"] = sc.sort_values(ascending=False).head(10).to_dict()
    res["grid_ins_scores_bottom5"] = sc.sort_values().head(5).to_dict()
    res["grid_ins_n_positive"] = int((sc > 0).sum())
    (OUT / "eval.json").write_text(json.dumps(res, indent=1, default=_js), encoding="utf-8")
    return res


def _js(o):
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, date):
        return o.isoformat()
    return str(o)


def record_all() -> None:
    from ai_trader.research.hypotheses import record
    res = json.loads((OUT / "eval.json").read_text(encoding="utf-8"))
    keys = ("mean", "se", "t", "n", "slope", "g", "p_one", "p_holm", "diff", "mk_a", "mk_b", "n_a", "n_b", "ci90", "gate_on",
            "filter", "flow", "mk", "vs_B1", "H_coef", "C_minus_Gstar", "C")
    for hid in [*IDS, "H-WKMMF-21"]:
        for seg in SEGS:
            d = res["seg"][seg][hid]
            met = {k: d[k] for k in keys if k in d}
            note = ("WKMMF_C 2026-12-12; single test (own family); C = G* + " + res["combo_sel"]["chosen"] + " gate") if hid == "H-WKMMF-21" else f"WKMMF 2026-12-12; Holm over 20 ids per segment; G*={res['G_star']}" if hid in ("H-WKMMF-1", "H-WKMMF-2", "H-WKMMF-3") else "WKMMF 2026-12-12; Holm over 20 ids per segment"
            record(hid, seg, d["verdict"], met, note=note, data="data/research/wkmmf/eval.json")
        record(hid, "pooled", res["overall"][hid], {"llm_in_sample": res["seg"]["llm_in_sample"][hid]["verdict"],
                                                    "clean_holdout": res["seg"]["clean_holdout"][hid]["verdict"]},
               note="WKMMF overall per protocol D7a: in-sample right sign with raw p < 0.05 AND holdout Holm-supported (not a pooled-data test)",
               data="data/research/wkmmf/eval.json")


# ---------------------------------------------------------------- notebook aggregates

def nbprep() -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    if not (TAB / "sign_acf.parquet").is_file():
        # hourly flow profile per symbol-weekend (hours since W_q start)
        prof = []
        for f in sorted(glob.glob(str(OUT / "flow" / "*.parquet"))):
            fri = date.fromisoformat(f[-18:-8])
            d = pd.read_parquet(f, columns=["symbol", "t", "vpin50", "tfi15", "lam60", "tox60", "buy", "sell", "ntr", "big60"])
            d["hour"] = d.t // 60
            d["abs_tfi15"] = d.tfi15.abs()
            d["usd"] = d.buy + d.sell
            g = d.groupby(["symbol", "hour"]).agg(vpin50=("vpin50", "mean"), abs_tfi15=("abs_tfi15", "mean"), lam60=("lam60", "median"),
                                                  tox60=("tox60", "mean"), usd=("usd", "sum"), ntr=("ntr", "sum"), big60=("big60", "mean")).reset_index()
            g["fri"] = fri
            prof.append(g)
        pr = pd.concat(prof, ignore_index=True)
        u = ws.universe().set_index("symbol")
        pr["aclass"] = pr.symbol.map(u.aclass)
        pr["segment"] = pr.fri.map(seg_of)
        pr.to_parquet(TAB / "flow_profile.parquet", index=False)
        # BVC vs true sign at minute level: a pooled sample
        smp = []
        for f in sorted(glob.glob(str(OUT / "flow" / "*.parquet")))[::3]:
            fri = f[-18:-8]
            a = pd.read_parquet(f, columns=["symbol", "t", "vpin50", "tfi15"])
            b = pd.read_parquet(OUT / "bvc" / f"{fri}.parquet", columns=["symbol", "t", "bvc_vpin50", "bvc_tfi15"])
            m = a.merge(b, on=["symbol", "t"]).iloc[::7]
            m["fri"] = fri
            smp.append(m)
        pd.concat(smp, ignore_index=True).to_parquet(TAB / "bvc_vs_true.parquet", index=False)
        # trade-sign ACF (IMC idea: sign autocorrelation separates makers from directional flow), sample of symbol-weekends
        acf = []
        for sym in ("NVDAUSDT", "XAUUSDT", "CLUSDT", "SOXLUSDT", "MSTRUSDT", "QQQUSDT", "PAXGUSDT", "SKHYNIXUSDT"):
            for f in sorted(glob.glob(str(wf.TICKS / sym / "*.parquet")))[-8:]:
                fri = date.fromisoformat(f[-18:-8])
                tk = pd.read_parquet(f, columns=["ts_us", "side", "usd"])
                tt = ws.weekend_times(fri, "us_stock")
                for part, lo, hi in (("fri_close", tk.ts_us.min(), tt["ws"].value // 1000), ("weekend", tt["ws"].value // 1000, tt["te"].value // 1000)):
                    s = tk[(tk.ts_us >= lo) & (tk.ts_us < hi)].side.values.astype(float)
                    if len(s) < 500:
                        continue
                    s = s - s.mean()
                    v = np.dot(s, s)
                    acf.append({"symbol": sym, "fri": fri, "part": part, "n": len(s),
                                **{f"lag{k}": float(np.dot(s[k:], s[:-k]) / v) for k in (1, 2, 5, 10, 20, 50)}})
        pd.DataFrame(acf).to_parquet(TAB / "sign_acf.parquet", index=False)
    # forward OBI (1 s books, weekend 12-12): L1 imbalance vs next 10 s / 60 s mid change, TradFi books only
    fs = sorted(glob.glob(str(ws.ROOT / "data" / "research" / "spreadmm" / "forward" / "rec" / "2026-12-12" / "*.parquet")))
    if fs and not (TAB / "fwd_obi.parquet").is_file():
        cols = ["t", "symbol", "bid", "ask", "bid_size", "ask_size", "mid", "buy_notional", "sell_notional"]
        parts = []
        for f in fs:
            x = pd.read_parquet(f, columns=cols)
            x = x[~x.symbol.isin(["BTCUSDT"]) & ~x.symbol.str.contains("SPY")]
            parts.append(x.astype({k: "float32" for k in cols[2:]}))
        d = pd.concat(parts, ignore_index=True)
        del parts
        out = []
        for sym, g in d.groupby("symbol"):
            g = g.sort_values("t")
            obi = (g.bid_size - g.ask_size) / (g.bid_size + g.ask_size)
            fl = (g.buy_notional - g.sell_notional).rolling(60, min_periods=10).sum()
            vv = (g.buy_notional + g.sell_notional).rolling(60, min_periods=10).sum()
            o = pd.DataFrame({"symbol": sym, "t": g.t.values, "obi": obi.values, "tfi60s": (fl / vv.replace(0, np.nan)).values,
                              "dmid10": ((g.mid.shift(-10) / g.mid - 1) * 1e4).values, "dmid60": ((g.mid.shift(-60) / g.mid - 1) * 1e4).values,
                              "mid": g.mid.values, "bid": g.bid.values, "ask": g.ask.values})
            out.append(o.iloc[::5])
        pd.concat(out, ignore_index=True).to_parquet(TAB / "fwd_obi.parquet", index=False)
        del d
    # per symbol-weekend DFA Hurst of the whole W_q (box 4..256), all books
    from ai_trader.research import wkmm_hurst as wh
    c = wrun.ctx()
    rows = []
    for fri in c["frs"]:
        gr = ws.load_grid(fri)
        if gr is None:
            continue
        C = gr["C"]
        r = np.diff(np.log(C), axis=0).T
        h = wh.dfa_h(r, wh.SCALES_FULL)
        for j, s in enumerate(gr["syms"]):
            if s in c["syms"]:
                rows.append({"symbol": s, "fri": fri, "H": float(h[j]), "segment": seg_of(fri)})
    hp = pd.DataFrame(rows)
    hp["aclass"] = hp.symbol.map(ws.universe().set_index("symbol").aclass)
    hp.to_parquet(TAB / "hurst_symwk.parquet", index=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval", "record", "nbprep"])
    a = ap.parse_args(argv)
    if a.cmd == "eval":
        res = evaluate()
        for seg in SEGS:
            for hid in IDS:
                d = res["seg"][seg][hid]
                print(f"{seg:14s} {hid:11s} {d['verdict']:12s} " + " ".join(f"{k}={d[k]:.4g}" for k in ("mean", "slope", "diff", "t", "p_one", "p_holm") if isinstance(d.get(k), float)))
        print(res["overall"])
    elif a.cmd == "record":
        record_all()
    else:
        nbprep()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
