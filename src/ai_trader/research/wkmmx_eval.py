"""WKMMX evaluation: tests of H-WKMMX-1..18, Holm (18 ids) per segment, verdicts, descriptive tables, result recording.

    uv run python -m ai_trader.research.wkmmx_eval eval    -> data/research/wkmmx/eval.json (+ tables/*.parquet)
    uv run python -m ai_trader.research.wkmmx_eval record  -> appends every H-WKMMX-1..18 row to research/hypotheses_results.jsonl
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from ai_trader.research import wkmm_study as ws
from ai_trader.research import wkmmx_common as xc
from ai_trader.research import wkmmx_fourier as xf

OUT = xc.OUT
TAB = OUT / "tables"
SEGS = xc.SEGS
IDS = [f"H-WKMMX-{i}" for i in range(1, 19)]
GROUPS = {"H-WKMMX-1": "crypto", "H-WKMMX-2": "etf", "H-WKMMX-3": "metals_oil"}
CLASS_IDS = dict(zip([f"H-WKMMX-{i}" for i in range(13, 19)], xc.CLASSES, strict=True))
VP = ("vp1_10_pct", "vp1_50_pct", "vp5_10_pct", "vp5_50_pct")


def _d(df: pd.DataFrame) -> pd.DataFrame:
    if "fri" in df:
        df["fri"] = pd.to_datetime(df.fri).dt.date
    return df


def load(name: str) -> pd.DataFrame:
    return _d(pd.read_parquet(OUT / name))


def reg(y, X, g, col: int, positive: bool) -> dict:
    r = xc.cl_ols(y, X, g)
    b, se, t = r["coef"][col], r["se"][col], r["t"][col]
    return {"coef": b, "se": se, "t": t, "n": r["n"], "g": r["g"], "p_one": xc.p_one(t, r["g"], positive),
            "sign_ok": bool(np.isfinite(b) and (b > 0 if positive else b < 0)), "all_coef": r["coef"], "all_t": r["t"],
            "r2": r.get("r2")}


def paired(rep: pd.DataFrame, a: str, b: str, mask=None) -> dict:
    d = (xc.weekly(rep, a, mask) - xc.weekly(rep, b, mask)).dropna()
    m = xc.nw(d.values)
    return {**m, "p_one": m["p_up"], "sign_ok": bool(np.isfinite(m["mean"]) and m["mean"] > 0)}


def evaluate() -> dict:
    TAB.mkdir(parents=True, exist_ok=True)
    det = {s: {} for s in SEGS}
    res: dict = {"seg": det, "tables": {}}
    # ------------------------------------------------ (1) fair value: predictive
    pred = pd.read_parquet(OUT / "fv_pred.parquet")
    for k in ("segment", "group", "link", "target"):
        pred[k] = pred[k].astype(str).astype("category")
    pred["fri"] = pd.to_datetime(pred.fri).dt.date.astype("category")
    pred["wk"] = pred.fri.cat.codes.astype("int16")
    for seg in SEGS:
        for hid, grp in GROUPS.items():
            f = pred[(pred.segment == seg) & (pred.group == grp)]
            r = reg(f.y15.values, f[["l", "o"]].values, f.wk.values, 1, True)
            r["b_o"] = r["all_coef"][2]
            r["t_o"] = r["all_t"][2]
            for h in (1, 5):
                q = reg(f[f"y{h}"].values, f[["l", "o"]].values, f.wk.values, 1, True)
                r[f"h{h}"] = {"b_l": q["coef"], "t": q["t"], "b_o": q["all_coef"][2]}
            q = reg(f.y15.values, f[["l"]].values, f.wk.values, 1, True)
            r["l_only"] = {"b_l": q["coef"], "t": q["t"]}
            r["n_w"] = r["g"]
            r["links"] = sorted(f.link.unique().tolist())
            det[seg][hid] = r
    # per-link predictive table (descriptive)
    rows = []
    for (seg, grp, lk), f in pred.groupby(["segment", "group", "link"], observed=True):
        r = xc.cl_ols(f.y15.values, f[["l", "o"]].values, f.wk.values)
        r1 = xc.cl_ols(f.y1.values, f[["l", "o"]].values, f.wk.values)
        rows.append({"segment": seg, "group": grp, "link": lk, "weekends": int(f.fri.nunique()), "n": len(f),
                     "b_l15": r["coef"][1], "t_l15": r["t"][1], "b_o15": r["coef"][2], "t_o15": r["t"][2],
                     "b_l1": r1["coef"][1], "t_l1": r1["t"][1]})
    links = pd.DataFrame(rows)
    desc = load("fv_desc.parquet")
    dsum = desc.groupby(["segment", "link"]).agg(beta_sum=("beta_sum", "median"), active_target=("active_a", "mean"),
                                                active_leader=("active_l", "mean"),
                                                stationary=("adf_p", lambda x: np.nan),
                                                adf_rej=("adf_p", lambda x: float((x < 0.05).mean())),
                                                kpss_ok=("kpss_p", lambda x: float((x > 0.05).mean()))).reset_index()
    st = desc.assign(st=(desc.adf_p < 0.05) & (desc.kpss_p > 0.05)).groupby(["segment", "link"]).st.mean().rename("adf_and_kpss")
    dsum = dsum.drop(columns="stationary").merge(st.reset_index(), on=["segment", "link"])
    xcr = load("fv_xcorr.parquet")
    xg = xcr.groupby(["segment", "link", "k"])[["sxy", "sxx", "syy"]].sum()
    xg["corr"] = xg.sxy / np.sqrt(xg.sxx * xg.syy)
    xg = xg.reset_index()
    xg.to_parquet(TAB / "xcorr.parquet", index=False)
    pk = xg.loc[xg.groupby(["segment", "link"])["corr"].idxmax()][["segment", "link", "k", "corr"]].rename(columns={"k": "peak_k", "corr": "peak_corr"})
    c0 = xg[xg.k == 0][["segment", "link", "corr"]].rename(columns={"corr": "corr_k0"})
    c1 = xg[xg.k == 1][["segment", "link", "corr"]].rename(columns={"corr": "corr_lead1"})
    cm1 = xg[xg.k == -1][["segment", "link", "corr"]].rename(columns={"corr": "corr_lag1"})
    gr = load("fv_granger.parquet")
    lt = (links.merge(dsum, on=["segment", "link"], how="left").merge(pk, on=["segment", "link"], how="left")
          .merge(c0, on=["segment", "link"], how="left").merge(c1, on=["segment", "link"], how="left")
          .merge(cm1, on=["segment", "link"], how="left")
          .merge(gr[["segment", "link", "granger_ra_lag1", "granger_ra_lag1_t", "granger_rl_lag1", "granger_rl_lag1_t",
                     "alpha_A", "alpha_A_t", "alpha_L", "alpha_L_t", "gg_share_A"]], on=["segment", "link"], how="left"))
    lt.to_parquet(TAB / "links.parquet", index=False)
    # binned (descriptive): mean y15 by l decile (in-sample edges), per group and segment
    bins = []
    for grp, g in pred.groupby("group", observed=True):
        e = np.quantile(g[g.segment == "llm_in_sample"].l.dropna(), np.linspace(0, 1, 11)[1:-1]) if (g.segment == "llm_in_sample").any() else np.quantile(g.l.dropna(), np.linspace(0, 1, 11)[1:-1])
        b = np.searchsorted(e, g.l.values, side="right")
        z = g.assign(b=b).groupby(["segment", "b"], observed=True).agg(l=("l", "mean"), y15=("y15", "mean"), yl15=("yl15", "mean"), n=("y15", "size"))
        bins.append(z.reset_index().assign(group=grp))
    pd.concat(bins).to_parquet(TAB / "fv_bins.parquet", index=False)
    # ------------------------------------------------ (1b) fair-value books
    fsel = json.loads((OUT / "fv_sel.json").read_text(encoding="utf-8"))
    fs = fsel["chosen"]
    rep = load("fv_rep.parquet")
    fl = load("fv_fills.parquet")
    res["fv_sel"] = fsel
    for seg in SEGS:
        r = rep[rep.segment == seg]
        d = paired(r, fs, "D")
        d["n_w"] = d["n"]
        det[seg]["H-WKMMX-4"] = {**d, "book": fs}
        b = xc.boot_mk(fl[(fl.segment == seg) & (fl.strat == fs)], fl[(fl.segment == seg) & (fl.strat == "D")])
        det[seg]["H-WKMMX-5"] = {**b, "sign_ok": bool(b["diff"] > 0), "n_w": b.get("n_w", 0)}
        m = xc.nw(xc.weekly(r, fs).values)
        det[seg]["H-WKMMX-6"] = {**m, "p_one": m["p_up"], "sign_ok": bool(m["mean"] > 0), "n_w": m["n"], "book": fs}
    # ------------------------------------------------ (2) Fourier
    fp = json.loads((OUT / "four_pred.json").read_text(encoding="utf-8"))
    frep = load("four_rep.parquet")
    fosel = json.loads((OUT / "four_sel.json").read_text(encoding="utf-8"))
    res["four_sel"] = fosel
    for seg in SEGS:
        stt = [v for v in fp.values() if v["segment"] == seg]
        r = xf.suff_ols(stt)
        cls = {}
        for k in xc.CLASSES:
            sk = [{**v["by_class"][k]} for v in stt if k in v["by_class"]]
            if sk:
                q = xf.suff_ols(sk)
                cls[k] = {"slope": q["slope"], "t": q["t"], "n": q["n"]}
        det[seg]["H-WKMMX-7"] = {**r, "p_one": xc.p_one(r["t"], r["g"], True), "sign_ok": bool(r["slope"] > 0), "n_w": r["g"], "by_class": cls}
        q = frep[frep.segment == seg]
        d = paired(q, fosel["chosen"], "D")
        det[seg]["H-WKMMX-8"] = {**d, "n_w": d["n"], "book": fosel["chosen"]}
    # ------------------------------------------------ (3) orders
    sw = load("orders_symwk.parquet")
    of = load("orders_fills.parquet")
    for seg in SEGS:
        w = sw[sw.segment == seg].groupby("fri").order_lag1.mean()
        m = xc.nw(w.values)
        det[seg]["H-WKMMX-9"] = {**m, "p_one": m["p_up"], "sign_ok": bool(m["mean"] > 0), "n_w": m["n"],
                                 "fill_lag1_mean": float(sw[sw.segment == seg].fill_lag1.mean()),
                                 "order_lag1_mean": float(sw[sw.segment == seg].order_lag1.mean())}
    ins = of[of.segment == "llm_in_sample"]
    vsel = {}
    for v in VP:
        r = reg(ins.mk15.values, ins[[v]].values, ins.fri.astype(str).values, 1, False)
        vsel[v] = {"slope": r["coef"], "t": r["t"]}
    vch = min(VP, key=lambda v: vsel[v]["t"] if np.isfinite(vsel[v]["t"]) else np.inf)
    res["vpin_sel"] = {"scores": vsel, "chosen": vch, "trials": len(VP)}
    grid_rows = []
    for seg in SEGS:
        f = of[of.segment == seg]
        for v in VP:
            r = reg(f.mk15.values, f[[v]].values, f.fri.astype(str).values, 1, False)
            rh = reg(f.mk15.values, f[[v, "H"]].values, f.fri.astype(str).values, 1, False)
            grid_rows.append({"segment": seg, "design": v, "slope": r["coef"], "t": r["t"], "n": r["n"],
                              "slope_given_H": rh["coef"], "t_given_H": rh["t"], "chosen": v == vch})
        r = reg(f.mk15.values, f[[vch]].values, f.fri.astype(str).values, 1, False)
        det[seg]["H-WKMMX-10"] = {**r, "design": vch, "n_w": r["g"]}
        for hid, col in (("H-WKMMX-11", "adv_lg_imb15"), ("H-WKMMX-12", "adv_oc_imb15")):
            r = reg(f.mk15.values, f[[col, "H"]].values, f.fri.astype(str).values, 1, False)
            r0 = reg(f.mk15.values, f[[col]].values, f.fri.astype(str).values, 1, False)
            det[seg][hid] = {**r, "H_coef": r["all_coef"][2], "H_t": r["all_t"][2], "without_H": {"coef": r0["coef"], "t": r0["t"]},
                             "n_w": r["g"], "filter": col}
    pd.DataFrame(grid_rows).to_parquet(TAB / "vpin_grid.parquet", index=False)
    # buckets (in-sample quintile edges) for the order features and the chosen VPIN design
    bt = []
    for col in (vch, "adv_lg_imb15", "adv_oc_imb15", "lg_share15"):
        v = ins[col].dropna()
        e = np.unique(np.quantile(v, [0.2, 0.4, 0.6, 0.8]))
        f = of[np.isfinite(of[col])].copy()
        f["b"] = np.searchsorted(e, f[col].values, side="right")
        for (seg, b), g in f.groupby(["segment", "b"]):
            wk = g.groupby("fri").mk15.agg(["sum", "count"])
            mm = wk["sum"].sum() / wk["count"].sum()
            ee = (wk["sum"] - mm * wk["count"]).values
            se = float(np.sqrt(np.sum(ee**2)) / wk["count"].sum() * np.sqrt(len(wk) / (len(wk) - 1))) if len(wk) >= 3 else np.nan
            bt.append({"filter": col, "segment": seg, "bucket": int(b) + 1, "n": len(g), "mk15": float(mm), "se": se})
    pd.DataFrame(bt).to_parquet(TAB / "order_buckets.parquet", index=False)
    # ------------------------------------------------ (4) per-class gates
    csel = json.loads((OUT / "class_sel.json").read_text(encoding="utf-8"))
    crep = load("class_rep.parquet")
    cfl = load("class_fills.parquet")
    res["class_sel"] = csel
    for seg in SEGS:
        for hid, k in CLASS_IDS.items():
            q = crep[(crep.segment == seg) & (crep.cls == k)]
            if csel["chosen"].get(k, "none") == "none" or not len(q):
                det[seg][hid] = {"mean": 0.0 if len(q) else np.nan, "t": np.nan, "n": int(q.fri.nunique()) if len(q) else 0,
                                 "p_one": np.nan, "sign_ok": False, "n_w": int(q.fri.nunique()) if len(q) else 0,
                                 "gate": "none", "note": "no gate chosen (rule: < 3 in-sample weekends or none best)"}
                continue
            d = paired(q, "DPC", "D")
            b = xc.boot_mk(cfl[(cfl.segment == seg) & (cfl.cls == k) & (cfl.strat == "DPC")],
                           cfl[(cfl.segment == seg) & (cfl.cls == k) & (cfl.strat == "D")])
            det[seg][hid] = {**d, "n_w": d["n"], "gate": csel["chosen"][k], "mk": b,
                             "books": int(q.symbol.nunique()), "symwk": len(q[q.strat == "D"])}
    # class table (descriptive): D / DPC / DH and fair-value books per class, H slope per class from D fills
    ct = []
    for seg in SEGS:
        for k in xc.CLASSES:
            row = {"segment": seg, "cls": k, "gate": csel["chosen"].get(k)}
            for nm in ("D", "DPC", "DH"):
                s = xc.summarize(crep[(crep.segment == seg) & (crep.cls == k) & (crep.strat == nm)])
                row[f"{nm}_net"] = s.get("net_symwk")
                row[f"{nm}_mk15"] = s.get("mk15")
                row[f"{nm}_fills"] = s.get("fills_symwk")
                row["symwk"] = s.get("n_symwk", 0)
                row["weekends"] = s.get("n_weekends", 0)
            f = cfl[(cfl.segment == seg) & (cfl.cls == k) & (cfl.strat == "D")]
            r = xc.cl_ols(f.mk15.values, f[["H"]].values, f.fri.astype(str).values) if len(f) > 30 else {"coef": [np.nan] * 2, "t": [np.nan] * 2}
            row["H_slope"] = r["coef"][1]
            row["H_t"] = r["t"][1]
            fv = rep.assign(cls=rep.aclass.map(xc.CLASS_OF))
            fv = fv[(fv.segment == seg) & (fv.cls == k)]
            row["FV_books_symwk"] = int((fv.strat == "D").sum())
            row["FV_D_net"] = xc.summarize(fv[fv.strat == "D"]).get("net_symwk")
            row[f"FV_{fs}_net"] = xc.summarize(fv[fv.strat == fs]).get("net_symwk")
            ct.append(row)
    pd.DataFrame(ct).to_parquet(TAB / "class_table.parquet", index=False)
    # ------------------------------------------------ Holm and verdicts
    for seg in SEGS:
        p = {h: det[seg][h].get("p_one", np.nan) for h in IDS}
        p = {h: (v if v is not None and np.isfinite(v) else 1.0) for h, v in p.items()}   # untestable ids keep m = 18
        adj = ws.holm(p)
        for h in IDS:
            d = det[seg][h]
            d["p_holm"] = adj.get(h, np.nan)
            d["verdict"] = xc.verdict(bool(d.get("sign_ok")), d["p_holm"], int(d.get("n_w") or 0))
            if h in CLASS_IDS and d.get("gate") == "none":
                d["verdict"] = "inconclusive"
    res["overall"] = {}
    for h in IDS:
        a, b = det["llm_in_sample"][h], det["clean_holdout"][h]
        ins_ok = bool(a.get("sign_ok")) and np.isfinite(a.get("p_one", np.nan) or np.nan) and a["p_one"] < 0.05
        if b["verdict"] == "contradicts":
            v = "contradicts"
        elif ins_ok and b["verdict"] == "supports":
            v = "supports"
        else:
            v = "inconclusive"
        res["overall"][h] = v
    # ------------------------------------------------ replay table
    rows = []
    for seg in SEGS:
        for nm in ("D", "DF", "DS", "DL"):
            rows.append({"section": "fair value (linked sub-book)", "book": nm + (" (F*)" if nm == fs else ""), "segment": seg,
                         **xc.summarize(rep[(rep.segment == seg) & (rep.strat == nm)])})
        for nm in sorted(frep.strat.unique()):
            rows.append({"section": "Fourier skew (97 books)", "book": nm + (" (chosen)" if nm == fosel["chosen"] else ""), "segment": seg,
                         **xc.summarize(frep[(frep.segment == seg) & (frep.strat == nm)])})
        for nm in ("D", "DPC", "DH"):
            rows.append({"section": "per-class gates (97 books)", "book": nm, "segment": seg,
                         **xc.summarize(crep[(crep.segment == seg) & (crep.strat == nm)])})
    pd.DataFrame(rows).to_parquet(TAB / "replay_table.parquet", index=False)
    # per-group fair-value books
    gb = []
    for seg in SEGS:
        for grp in ("crypto", "etf", "metals_oil"):
            for nm in ("D", "DF", "DS", "DL"):
                s = xc.summarize(rep[(rep.segment == seg) & (rep.group == grp) & (rep.strat == nm)])
                gb.append({"segment": seg, "group": grp, "book": nm, **s})
    pd.DataFrame(gb).to_parquet(TAB / "fv_groups.parquet", index=False)
    # HY summary
    hy = load("fv_hy.parquet")
    hs = hy.groupby(["segment", "pair", "lag_s"]).hy.mean().reset_index()
    hs.to_parquet(TAB / "hy.parquet", index=False)
    (OUT / "eval.json").write_text(json.dumps(res, indent=1, default=xc.js), encoding="utf-8")
    return res


def record_all() -> None:
    from ai_trader.research.hypotheses import record
    res = json.loads((OUT / "eval.json").read_text(encoding="utf-8"))
    keep = ("coef", "se", "t", "n", "g", "p_one", "p_holm", "mean", "slope", "diff", "mk_a", "mk_b", "n_a", "n_b", "ci90",
            "b_o", "t_o", "h1", "h5", "l_only", "book", "design", "H_coef", "H_t", "without_H", "filter", "gate", "mk",
            "by_class", "fill_lag1_mean", "order_lag1_mean", "books", "symwk", "note")
    for h in IDS:
        for seg in SEGS:
            d = res["seg"][seg][h]
            met = {k: d[k] for k in keep if k in d}
            note = "WKMMX 2026-12-12; Holm over 18 ids per segment"
            if h in ("H-WKMMX-4", "H-WKMMX-5", "H-WKMMX-6"):
                note += f"; F* = {res['fv_sel']['chosen']} (in-sample best of 3)"
            if h == "H-WKMMX-8":
                note += f"; Fourier book = {res['four_sel']['chosen']} (in-sample best of 6)"
            if h == "H-WKMMX-10":
                note += f"; VPIN design = {res['vpin_sel']['chosen']} (in-sample most negative t of 4)"
            if h in CLASS_IDS:
                note += f"; class gate = {res['class_sel']['chosen'].get(CLASS_IDS[h])}"
            record(h, seg, d["verdict"], met, note=note, data="data/research/wkmmx/eval.json")
        record(h, "pooled", res["overall"][h], {"llm_in_sample": res["seg"]["llm_in_sample"][h]["verdict"],
                                                "clean_holdout": res["seg"]["clean_holdout"][h]["verdict"]},
               note="WKMMX overall per protocol D7a: in-sample right sign with raw p < 0.05 AND holdout Holm-supported (not a pooled-data test)",
               data="data/research/wkmmx/eval.json")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval", "record"])
    a = ap.parse_args(argv)
    if a.cmd == "eval":
        res = evaluate()
        for seg in SEGS:
            for h in IDS:
                d = res["seg"][seg][h]
                vals = " ".join(f"{k}={d[k]:.4g}" for k in ("coef", "mean", "slope", "diff", "t", "p_one", "p_holm")
                                if isinstance(d.get(k), (int, float)) and d.get(k) is not None and np.isfinite(d.get(k)))
                print(f"{seg:14s} {h:11s} {d['verdict']:12s} {vals}")
        print(res["overall"])
    else:
        record_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())