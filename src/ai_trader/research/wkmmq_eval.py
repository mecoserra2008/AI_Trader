"""WKMMQ evaluation: queue-model replays vs the bar baseline, registered tests H-WKMMQ-1..11, tables for the notebooks.

    uv run python -m ai_trader.research.wkmmq_eval collect     -> data/research/wkmmq/rows.parquet, fills.parquet
    uv run python -m ai_trader.research.wkmmq_eval evaluate    -> data/research/wkmmq/eval.json, tables/*.parquet
    uv run python -m ai_trader.research.wkmmq_eval record      -> research/hypotheses_results.jsonl (once)

Units: net USD per symbol-weekend; markouts in bp per fill, signed in the fill's favour (queue replay: vs the mid at fill
+ 1 / 15 / 60 min; bar replay: vs the 1 m close). Inference as registered (research/hypotheses_pending/WKMMQ.yaml).
"""

from __future__ import annotations

import argparse
import gzip  # noqa: F401  (pandas reads the .csv.gz itself)
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research import wkmm_study as ws
from ai_trader.research import wkmmf_eval as fe
from ai_trader.research.wkmmq_data import OUT, RUNS

TAB = OUT / "tables"
SEGS = ("llm_in_sample", "clean_holdout")
FAMILY = [f"H-WKMMQ-{i}" for i in range(2, 10)]
STRATS = ("D", "DH", "DM", "G", "TJ", "TJH", "TJM")
FILLS = ("Q", "Qnone", "Q50", "Q200", "TT", "TO")
FWD_FROM = date(2026, 12, 11)


# ---------------------------------------------------------------- collect

FCOLS = {"quoter": "string", "ts": "int64", "side": "int8", "price": "float64", "qty": "float64", "kind": "string",
         "ahead0": "float32", "age_ms": "float64", "mid0": "float64", "mid_60": "float64", "mid_900": "float64", "mid_3600": "float64"}
PARTS = OUT / "fills_parts"


def collect() -> None:
    """rows.parquet: one row per symbol-weekend x quoter, with per-quoter markout sums for every fill model.
    fills_parts/: fill-level detail for the primary model Q only (memory-bounded)."""
    PARTS.mkdir(parents=True, exist_ok=True)
    rows = []
    for sj in sorted(RUNS.glob("*/*/summary.json")):
        d = sj.parent
        fri = date.fromisoformat(d.parent.name)
        sym = d.name
        cx = np.load(d / "ctx.npz")
        C, H = cx["C"], cx["H"]
        ws_ms = int(cx["ws_ms"])
        lot_usd = float(cx["lot"]) * float(C[-1])
        s = json.loads(sj.read_text(encoding="utf-8"))
        agg = {}
        fp = d / "fills.csv.gz"
        if fp.is_file():
            x = pd.read_csv(fp, usecols=list(FCOLS), dtype=FCOLS)
            x = x[x.kind != "exit"]
            if len(x):
                for h, nm in ((60, "mk1"), (900, "mk15"), (3600, "mk60")):
                    x[nm] = (x.side * (x[f"mid_{h}"] / x.price - 1) * 1e4).astype("float32")
                x["edge0"] = (x.side * (x.mid0 / x.price - 1) * 1e4).astype("float32")
                g = x.groupby("quoter")[["mk1", "mk15", "mk60", "edge0"]].agg(["sum", "count"])
                for q_ in g.index:
                    agg[q_] = {f"{c}_{k}": float(g.loc[q_, (c, k)]) for c in ("mk1", "mk15", "mk60", "edge0") for k in ("sum", "count")}
                xq = x[x.quoter.str.endswith("|Q")].copy()
                if len(xq):
                    qq = xq.quoter.str.split("|", expand=True)
                    xq["strat"] = qq[0].astype("string")
                    m = ((xq.ts - ws_ms) // 60_000).astype(int).clip(1, len(C) - 1).values
                    xq["H"] = H[m - 1].astype("float32")
                    r15 = np.full(len(C), np.nan)
                    r15[15:] = np.log(C[15:] / C[:-15])
                    xq["r15"] = r15[m - 1].astype("float32")
                    xq["usd"] = (xq.qty * xq.price).astype("float32")
                    xq["fri"], xq["symbol"], xq["segment"], xq["aclass"] = fri, sym, ws.segment(fri), str(cx["aclass"])
                    xq[["fri", "symbol", "segment", "aclass", "strat", "ts", "side", "price", "usd", "kind", "ahead0", "age_ms",
                        "edge0", "mk1", "mk15", "mk60", "H", "r15"]].to_parquet(PARTS / f"{fri}_{sym}.parquet", index=False)
        for q in s["quoters"]:
            f = q["funnel"]
            rows.append({"fri": fri, "symbol": sym, "segment": ws.segment(fri), "aclass": str(cx["aclass"]), "strat": q["strat"],
                         "fill": q["fill"], "net": q["net"], "fees": q["fees"], "exit_cost": q["exit_cost"], "fills": q["fills"],
                         "buys": q["buys"], "sells": q["sells"], "maker_usd": q["maker_usd"], "max_dd": q["max_dd"],
                         "mean_abs_lots": q["mean_abs_lots"], "max_abs_lots": q["max_abs_lots"], "exit_lots": q["exit_pos_lots"],
                         "lot_usd": lot_usd, "placed": f["placed"], "cancels": f["cancels"], "kept": f["kept"],
                         "postonly_rejects": f["postonly_rejects"], "f_queue": f["fills_queue"], "f_through": f["fills_through"],
                         "f_cross": f["fills_cross"], "f_touch": f["fills_touch"],
                         "ahead0_mean": f["ahead0_sum"] / f["ahead0_n"] if f["ahead0_n"] else np.nan,
                         "gate_h_share": f["gate_h_decisions"] / max(f["decisions"], 1),
                         "secs": s["secs"], "book_msgs": s["market"]["book_msgs"], "check_mismatch": s["market"]["check_mismatch"],
                         "crossed_msgs": s["market"]["crossed_msgs"], "bad_lines": s["market"].get("bad_lines", 0),
                         "trades_outside_touch": s["market"]["trades_outside_touch"], "n_trades": s["market"]["trades"],
                         **agg.get(q["name"], {})})
    r = pd.DataFrame(rows)
    r.to_parquet(OUT / "rows.parquet", index=False)
    print(len(r), r.groupby("fri").symbol.nunique().sum())


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    r = pd.read_parquet(OUT / "rows.parquet")
    f = load_fills()
    b = pd.read_parquet(OUT / "bar_rows.parquet")
    bf = pd.read_parquet(OUT / "bar_fills.parquet")
    for d in (r, b, bf):
        d["fri"] = pd.to_datetime(d.fri).dt.date
    # historical only (forward weekends are scored separately for H-10/11)
    if (f.fri >= pd.Timestamp(FWD_FROM)).any():
        f = f[(f.fri < pd.Timestamp(FWD_FROM)).values]
    return r[r.fri < FWD_FROM], f, b, bf


def load_fills(columns: list[str] | None = None) -> pd.DataFrame:
    """Q fills (6.9 M rows, mostly the touch quoters): strings as categories, fri as datetime64 (memory-bounded)."""
    import pyarrow.dataset as pds
    cols = columns or ["fri", "symbol", "segment", "aclass", "strat", "side", "kind", "ahead0", "age_ms", "edge0", "mk1", "mk15", "mk60", "H", "r15"]
    t = pds.dataset(PARTS).to_table(columns=cols)
    f = t.to_pandas(strings_to_categorical=True, date_as_object=False, split_blocks=True, self_destruct=True)
    if "age_ms" in f:
        f["age_ms"] = f.age_ms.astype("float32")
    return f


# ---------------------------------------------------------------- statistics

def weekly(r: pd.DataFrame, strat: str, fill: str, col: str = "net") -> pd.Series:
    x = r[(r.strat == strat) & (r.fill == fill)]
    return x.groupby("fri")[col].mean().sort_index()


def paired(a: pd.DataFrame, b: pd.DataFrame) -> pd.Series:
    k = ["fri", "symbol"]
    m = a[[*k, "net"]].merge(b[[*k, "net"]], on=k, suffixes=("_a", "_b"))
    return (m.net_a - m.net_b).groupby(m.fri).mean().sort_index()


def boot_diff(fa: pd.DataFrame, fb: pd.DataFrame, n: int = 2000, seed: int = 11) -> dict:
    """Fill-weighted mean mk15 of a minus b, weekend-clustered bootstrap; p_lower = P(diff >= 0) for H1: diff < 0."""
    ga = fa.groupby("fri").mk15.agg(["sum", "count"])
    gb = fb.groupby("fri").mk15.agg(["sum", "count"])
    w = sorted(set(ga.index) | set(gb.index))
    if not w:
        return {"diff": np.nan, "p_lower": np.nan}
    ga, gb = ga.reindex(w).fillna(0), gb.reindex(w).fillna(0)

    def stat(ix):
        a, b = ga.iloc[ix], gb.iloc[ix]
        return a["sum"].sum() / max(a["count"].sum(), 1) - b["sum"].sum() / max(b["count"].sum(), 1)

    d0 = stat(np.arange(len(w)))
    rng = np.random.default_rng(seed)
    bs = np.array([stat(rng.integers(0, len(w), len(w))) for _ in range(n)])
    return {"diff": float(d0), "p_lower": float(np.mean(bs >= 0)), "ci90": [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))],
            "mk_a": float(ga["sum"].sum() / max(ga["count"].sum(), 1)), "mk_b": float(gb["sum"].sum() / max(gb["count"].sum(), 1)),
            "n_a": int(ga["count"].sum()), "n_b": int(gb["count"].sum()), "n_w": len(w)}


def book_table(r: pd.DataFrame, f: pd.DataFrame, b: pd.DataFrame, bf: pd.DataFrame) -> pd.DataFrame:
    out = []
    for seg in SEGS:
        for (strat, fill), x in [*r[r.segment == seg].groupby(["strat", "fill"]), *b[b.segment == seg].groupby(["strat", "fill"])]:
            wk = x.groupby("fri").net.mean()
            bk = x.groupby("fri").net.sum()
            nw = fe.nw(wk.values)
            if fill == "BAR":
                ff = bf[(bf.segment == seg) & (bf.strat == strat)]
                usd = np.nan
                mk = {c: float(ff[c].mean()) if len(ff) else np.nan for c in ("mk1", "mk15", "mk60")}
                mk["edge0"] = np.nan
            else:
                usd = x.maker_usd.sum()
                mk = {c: float(x[f"{c}_sum"].sum() / x[f"{c}_count"].sum()) if x[f"{c}_count"].sum() > 0 else np.nan
                      for c in ("mk1", "mk15", "mk60", "edge0")}
            out.append({"segment": seg, "strat": strat, "fill": fill, "n_symwk": len(x), "n_wk": len(wk),
                        "net_symwk": float(x.net.mean()), "nw_mean_wk": nw["mean"], "nw_t": nw["t"],
                        "book_usd_wk": float(bk.mean()), "worst_wk": float(bk.min()), "pct_wk_pos": float((bk > 0).mean()),
                        "mean_dd": float(x.max_dd.mean()), "fills_symwk": float(x.fills.mean()),
                        **mk,
                        "net_bp_fill": float(x.net.sum() / usd * 1e4) if usd and np.isfinite(usd) and usd > 0 else
                        float(x.net.sum() / (x.fills * x.lot_usd).sum() * 1e4) if (x.fills * x.lot_usd).sum() > 0 else np.nan,
                        "mean_abs_lots": float(x.mean_abs_lots.mean()) if "mean_abs_lots" in x else np.nan,
                        "max_abs_lots": float(x.max_abs_lots.mean()) if "max_abs_lots" in x else np.nan,
                        "share_queue": float(x.f_queue.sum() / max(x.fills.sum(), 1)) if "f_queue" in x else np.nan,
                        "share_through": float(x.f_through.sum() / max(x.fills.sum(), 1)) if "f_through" in x else np.nan,
                        "share_cross": float(x.f_cross.sum() / max(x.fills.sum(), 1)) if "f_cross" in x else np.nan})
    return pd.DataFrame(out)


def evaluate() -> dict:
    r, f, b, bf = load()
    TAB.mkdir(parents=True, exist_ok=True)
    res: dict = {"n_symwk": int(r[(r.strat == "D") & (r.fill == "Q")].shape[0]), "seg": {}, "validation": {}}
    # ---- validation: Rust tick trade-through (TT) vs the Python bar replay on the same quotes
    val = []
    for strat in ("D", "DH", "DM", "G"):
        a = r[(r.strat == strat) & (r.fill == "TT")][["fri", "symbol", "segment", "net", "fills"]]
        c = b[b.strat == strat][["fri", "symbol", "net", "fills"]]
        m = a.merge(c, on=["fri", "symbol"], suffixes=("_tt", "_bar"))
        q = r[(r.strat == strat) & (r.fill == "Q")][["fri", "symbol", "net", "fills"]].merge(c, on=["fri", "symbol"], suffixes=("_q", "_bar"))
        val.append({"strat": strat, "n": len(m), "fills_tt": m.fills_tt.mean(), "fills_bar": m.fills_bar.mean(),
                    "fill_ratio_tt_bar": m.fills_tt.sum() / max(m.fills_bar.sum(), 1),
                    "corr_fills": m.fills_tt.corr(m.fills_bar), "net_tt": m.net_tt.mean(), "net_bar": m.net_bar.mean(),
                    "corr_net": m.net_tt.corr(m.net_bar), "fills_q": q.fills_q.mean(), "fill_ratio_q_bar": q.fills_q.sum() / max(q.fills_bar.sum(), 1),
                    "corr_net_q_bar": q.net_q.corr(q.net_bar)})
    vt = pd.DataFrame(val)
    vt.to_parquet(TAB / "validation_tt_bar.parquet", index=False)
    res["validation"]["tt_vs_bar"] = vt.to_dict("records")
    res["validation"]["engine"] = {"check_mismatch": int(r.check_mismatch.sum()), "crossed_msgs": int(r.crossed_msgs.sum()),
                                   "bad_lines": int(r.bad_lines.sum()), "secs_total": float(r.drop_duplicates(["fri", "symbol"]).secs.sum())}
    # ---- registered tests
    for seg in SEGS:
        rs = r[r.segment == seg]
        sm_ = (f.segment == seg).values
        bs = b[b.segment == seg]
        q = lambda s: rs[(rs.strat == s) & (rs.fill == "Q")]  # noqa: E731
        d: dict = {}
        for hid, s in (("H-WKMMQ-2", "D"), ("H-WKMMQ-4", "DH"), ("H-WKMMQ-5", "G"), ("H-WKMMQ-6", "TJ")):
            m = fe.nw(weekly(rs, s, "Q").values)
            d[hid] = {**m, "p_one": m["p_up"], "sign_ok": bool(m["mean"] > 0)}
        m = fe.nw(paired(q("D"), bs[bs.strat == "D"]).values)
        d["H-WKMMQ-3"] = {**m, "p_one": m["p_up"], "sign_ok": bool(m["mean"] > 0)}
        m = fe.nw(paired(q("TJH"), q("TJ")).values)
        d["H-WKMMQ-7"] = {**m, "p_one": m["p_up"], "sign_ok": bool(m["mean"] > 0)}
        tj = f.loc[sm_ & (f.strat == "TJ").values, ["fri", "mk15", "H"]].copy()
        ins = f.loc[((f.segment == "llm_in_sample") & (f.strat == "TJ")).values, "H"].dropna()
        lo, hi = (float(ins.quantile(0.01)), float(ins.quantile(0.99))) if len(ins) else (-np.inf, np.inf)
        tj["Hw"] = tj.H.clip(lo, hi)
        o = fe.cl_ols(tj.mk15.values.astype(float), tj.Hw.values.astype(float), tj.fri.values)
        d["H-WKMMQ-8"] = {**o, "sign_ok": bool(o["slope"] < 0) if np.isfinite(o["slope"]) else False, "n_w": o.get("g", 0),
                          "winsor": [lo, hi]}
        dq = f.loc[sm_ & (f.strat == "D").values, ["fri", "kind", "mk15"]]
        bt = boot_diff(dq[dq.kind == "queue"], dq[dq.kind == "through"])
        d["H-WKMMQ-9"] = {**bt, "p_one": bt["p_lower"], "sign_ok": bool(bt["diff"] < 0), "n_cross": int((dq.kind == "cross").sum()),
                          "mk_cross": float(dq[dq.kind == "cross"].mk15.mean())}
        ph = fe.holm({h: d[h]["p_one"] for h in FAMILY})
        for h in FAMILY:
            d[h]["p_holm"] = ph[h]
            n_w = d[h].get("n", d[h].get("n_w", 0)) or 0
            d[h]["verdict"] = fe.verdict(d[h]["sign_ok"], ph[h], int(n_w))
        # exploratory (not counted): momentum skew on historical weekends
        ex = {}
        for a_, b_ in (("DM", "D"), ("TJM", "TJ")):
            m1 = fe.nw(paired(q(a_), q(b_)).values)
            m2 = fe.nw(weekly(rs, a_, "Q").values)
            ex[f"{a_}-{b_}"] = {"diff": m1, "own": m2}
        mb = bs[bs.strat == "DM"]
        ex["DM-D bar"] = fe.nw(paired(mb, bs[bs.strat == "D"]).values)
        d["exploratory_momentum"] = ex
        res["seg"][seg] = d
    res["overall"] = {}
    for h in FAMILY:
        i, o = res["seg"]["llm_in_sample"][h], res["seg"]["clean_holdout"][h]
        res["overall"][h] = ("supports" if (i["sign_ok"] and i["p_one"] < 0.05 and o["verdict"] == "supports")
                             else "contradicts" if o["verdict"] == "contradicts" else "inconclusive")
    cj = OUT / "calib.json"
    if cj.is_file():
        res["calib"] = json.loads(cj.read_text(encoding="utf-8"))
    # ---- tables
    bt = book_table(r, f, b, bf)
    bt.to_parquet(TAB / "replay_table.parquet", index=False)
    per_sym = (r[r.fill == "Q"].groupby(["segment", "aclass", "symbol", "strat"]).agg(net=("net", "mean"), fills=("fills", "mean"), n=("net", "size"))
               .reset_index())
    per_sym.to_parquet(TAB / "per_symbol.parquet", index=False)
    pd.concat([b.assign(src="bar"), r.assign(src="queue")], ignore_index=True)[["fri", "symbol", "segment", "aclass", "strat", "fill", "net", "fills"]] \
        .to_parquet(TAB / "symwk_net.parquet", index=False)
    # fill-level aggregates for the notebooks (full data, one strategy at a time) and a 400k-row sample for histograms
    (OUT / "eval.json").write_text(json.dumps(res, indent=1, default=fe._js), encoding="utf-8")
    import gc
    del r, b, bf
    gc.collect()
    kv = dict(n=("mk15", "size"), edge0=("edge0", "mean"), mk1=("mk1", "mean"), mk15=("mk15", "mean"), mk60=("mk60", "mean"))
    parts: dict[str, list] = {k: [] for k in ("kind", "strat", "H", "aligned", "class")}
    samp = []
    for st in STRATS:
        x = f[f.strat == st].copy()
        x["aligned"] = (np.sign(x.r15) * x.side).astype("float32")      # +1 = fill in the direction of the last 15 min move
        x["Hq"] = np.where(x.H.isna(), 0, np.searchsorted([0.420, 0.481, 0.532, 0.590], x.H.values, side="right") + 1).astype("int8")
        for k, by in (("kind", ["segment", "strat", "kind"]), ("strat", ["segment", "strat"]), ("H", ["segment", "strat", "Hq"]),
                      ("aligned", ["segment", "strat", "aligned"]), ("class", ["segment", "aclass", "strat"])):
            parts[k].append(x.groupby(by, observed=True).agg(**kv).reset_index())
        samp.append(x.sample(min(len(x), 60_000), random_state=7))
        del x
        gc.collect()
    for k, v in parts.items():
        pd.concat(v, ignore_index=True).to_parquet(TAB / f"agg_{k}.parquet", index=False)
    pd.concat(samp, ignore_index=True).to_parquet(TAB / "fills_Q_sample.parquet", index=False)
    (OUT / "eval.json").write_text(json.dumps(res, indent=1, default=fe._js), encoding="utf-8")
    return res


def record_all() -> None:
    from ai_trader.research.hypotheses import record
    res = json.loads((OUT / "eval.json").read_text(encoding="utf-8"))
    keys = ("mean", "se", "t", "n", "slope", "g", "p_one", "p_holm", "diff", "mk_a", "mk_b", "n_a", "n_b", "ci90", "n_cross", "mk_cross", "winsor")
    note = "WKMMQ 2026-12-12; primary fill model Q (queue, pro-rata, 100 ms); Holm over H-WKMMQ-2..9 per segment; 16-symbol subset, single-symbol books"
    for h in FAMILY:
        for seg in SEGS:
            d = res["seg"][seg][h]
            record(h, seg, d["verdict"], {k: d[k] for k in keys if k in d}, note=note, data="data/research/wkmmq/eval.json")
        record(h, "pooled", res["overall"][h], {s: res["seg"][s][h]["verdict"] for s in SEGS},
               note="WKMMQ overall per protocol D7a: in-sample right sign with raw p < 0.05 AND holdout Holm-supported (not a pooled-data test)",
               data="data/research/wkmmq/eval.json")
    c = res.get("calib")
    if c:
        q = c["by_model"]["Q"]
        record("H-WKMMQ-1", "clean_holdout", c["verdict_H1"],
               {"orders": q["orders"], "live_filled": q["live_filled"], "sim_filled": q["sim_filled"], "ratio": q["ratio"],
                "agreement": q["agreement"], "recall": q["recall"], "precision": q["precision"],
                "other_models": {k: {"ratio": v["ratio"], "agreement": v["agreement"]} for k, v in c["by_model"].items()}},
               note="WKMMQ calibration criterion on the live oil MM session mm12101421 (2026-12-10/11, after the cutoff); outside the Holm family",
               data="data/research/wkmmq/calib.json")
    for h in ("H-WKMMQ-10", "H-WKMMQ-11"):
        k = "DM-D" if h.endswith("10") else "TJM-TJ"
        ex = {s: res["seg"][s]["exploratory_momentum"][k] for s in SEGS}
        record(h, "clean_holdout", "inconclusive", {"forward_weekends_scored": 0, "exploratory_historical": ex},
               note="WKMMQ forward-only: open, no forward weekend (Friday >= 2026-12-11) scored yet; historical values are exploratory and not counted",
               data="data/research/wkmmq/eval.json")


def forward() -> dict:
    """H-WKMMQ-10/11 on forward weekends (Fridays >= 2026-12-11) under Q; verdict only after >= 8 weekends."""
    r = pd.read_parquet(OUT / "rows.parquet")
    r["fri"] = pd.to_datetime(r.fri).dt.date
    r = r[(r.fri >= FWD_FROM) & (r.fill == "Q")]
    out = {"weekends": sorted(str(f) for f in r.fri.unique())}
    for h, a_, b_ in (("H-WKMMQ-10", "DM", "D"), ("H-WKMMQ-11", "TJM", "TJ")):
        d = fe.nw(paired(r[r.strat == a_], r[r.strat == b_]).values)
        o = fe.nw(weekly(r, a_, "Q").values)
        n = len(out["weekends"])
        v = "open" if n < 8 else ("supports" if d["mean"] > 0 and d["p_up"] < 0.05 and o["mean"] > 0 and o["p_up"] < 0.05
                                  else "contradicts" if d["mean"] < 0 else "inconclusive")
        out[h] = {"diff": d, "own": o, "verdict": v}
    (OUT / "forward.json").write_text(json.dumps(out, indent=1, default=fe._js), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "evaluate", "record", "forward"])
    a = ap.parse_args(argv)
    if a.cmd == "collect":
        collect()
    elif a.cmd == "evaluate":
        res = evaluate()
        print(json.dumps({"overall": res["overall"], "validation": res["validation"]}, indent=1, default=fe._js))
    elif a.cmd == "forward":
        print(json.dumps(forward(), indent=1, default=fe._js))
    else:
        record_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
