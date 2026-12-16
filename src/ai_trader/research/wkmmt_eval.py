"""WKMMT evaluation: bar re-run, collection of the tick / queue runs, tests, Holm, recording and report tables.

    uv run python -m ai_trader.research.wkmmt_eval bars      -> data/research/wkmmt/rows_B.parquet, fills_B.parquet
    uv run python -m ai_trader.research.wkmmt_eval collect   -> rows_T.parquet, fills_T.parquet, te_book.parquet
    uv run python -m ai_trader.research.wkmmt_eval eval      -> eval.json, tables/*.csv
    uv run python -m ai_trader.research.wkmmt_eval record    -> research/hypotheses_results.jsonl (H-WKMMT-1..12)
    uv run python -m ai_trader.research.wkmmt_eval select    -> selection.json (S2F for H-WKMMT-F; all 37 weekends, Q)

B = WKMMR's bar engine (wkmmr_sim.simulate, R* = D 32 / L 1 / m 1, F0, E1) on single-symbol books (no book-wide gross cap);
the U97 multi-symbol book (with the 200 USD gross cap) is read from WKMMR's rep.parquet for reference only.
Markouts everywhere: side * (P_{t+h} / fill price - 1) * 1e4 (bp, positive = favourable); B uses 1 m closes (clipped at the
last W_q minute, as WKMMR), T / Q the L2 mid at t + h.
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research import wkmm_replay as wr
from ai_trader.research import wkmm_study as ws
from ai_trader.research import wkmmr_sim as rs
from ai_trader.research import wkmmt_data as td

ROOT = Path(__file__).resolve().parents[3]
OUT = td.OUT
TAB = OUT / "tables"
SEGS = ("llm_in_sample", "clean_holdout")
R_CFG = rs.Cfg(32.0, 1, 1)
S1_CLASSES = ("us_stock", "etf", "asia_equity")
PRIMARY = {"TT": "TT_250_1m", "TO": "TO_250_1m", "Q": "Q_250_1m"}
HOLM_IDS = [f"H-WKMMT-{i}" for i in (1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12)]
HOLDOUT_ONLY = ("H-WKMMT-7", "H-WKMMT-8")
MK = (1, 5, 15, 60)


def _js(o):
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (date, pd.Timestamp)):
        return str(o)
    return str(o)


def _d(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["fri"] = pd.to_datetime(df.fri).dt.date
    return df


# ---------------------------------------------------------------- B: bars on single-symbol books

def _simulate_uncapped(bk):
    """rs.simulate with the book-wide 200 USD gross cap lifted: symbols then never interact, so one call on the
    multi-symbol book equals one call per single-symbol book (the cap is the only cross-symbol term; R* holds at most one
    lot). wkmmr_sim reads GROSS_CAP from its module namespace; it is restored afterwards (the file is not modified)."""
    old = rs.GROSS_CAP
    rs.GROSS_CAP = float("inf")
    try:
        return rs.simulate(bk, R_CFG)
    finally:
        rs.GROSS_CAP = old


def bars(fwd: bool = False) -> pd.DataFrame:
    cov = _d(pd.read_parquet(OUT / "coverage.parquet"))
    cov = cov[(cov.segment == "forward") if fwd else (cov.segment != "forward")]
    c = td.Ctx()
    rows, fl = [], []
    for fri, g in cov.groupby("fri"):
        syms = sorted(g.symbol)
        if fri >= td.FWD_SINCE:
            td.fwd_book(c, fri, syms[0])
            full = c._fwd[fri]
        else:
            full = wr.build_book(fri, syms, c.panel, c.li)
        if full is None:
            continue
        keep = [j for j, s in enumerate(full.syms) if s in set(syms)]
        r = _simulate_uncapped(full)
        seg = "forward" if fri >= td.FWD_SINCE else ws.segment(fri)
        for j in keep:
            rows.append({"fri": fri, "symbol": full.syms[j], "aclass": full.aclass[j], "segment": seg, "net": float(r["net"][j]),
                         "fills": float(r["fills"][j]), "buys": float(r["buys"][j]), "sells": float(r["sells"][j]),
                         "fees": float(r["fees"][j]), "exit_cost": float(r["exit_cost"][j]), "inv_final": float(r["inv_final"][j]),
                         "lot": float(full.lot[j]), "lot_usd": float(full.lot[j] * full.C[-1, j]), "p_ref": float(full.p_ref[j]),
                         "sigma": float(full.sig[j]), "half_spread": float(full.half_spread[j]), "taker": float(full.taker[j]),
                         "c_te": float(full.C[-1, j]), **{f"mk{h}_sum": float(r["mk"][h][j]) for h in MK}})
        ks = set(keep)
        for (m_, j, side, px, *mks) in r["fill_log"]:
            if j in ks:
                fl.append({"fri": fri, "symbol": full.syms[j], "segment": seg, "engine": "B", "ts": int(full.t[m_].value // 10**6),
                           "side": int(side), "price": float(px), "w": 1.0, **{f"mk{h}": float(v) for h, v in zip(MK, mks)}})
    df = pd.DataFrame(rows)
    name = "fwd_" if fwd else ""
    df.to_parquet(OUT / f"{name}rows_B.parquet", index=False)
    pd.DataFrame(fl).to_parquet(OUT / f"{name}fills_B.parquet", index=False)
    return df


# ---------------------------------------------------------------- T / Q: collect the engine runs

def collect(fwd: bool = False, root: Path | None = None) -> pd.DataFrame:
    root = root or td.RUNS
    u = ws.universe().set_index("symbol")
    rows, fl, te = [], [], []
    for f in sorted(root.glob("*/*/summary.json")):
        fri = date.fromisoformat(f.parent.parent.name)
        if (fri >= td.FWD_SINCE) != fwd:
            continue
        s = json.loads(f.read_text(encoding="utf-8"))
        sym = s["symbol"]
        seg = "forward" if fwd else ws.segment(fri)
        spec = json.loads((f.parent / "spec.json").read_text(encoding="utf-8"))
        fz = pd.read_csv(f.parent / "fills.csv.gz")
        fz = fz[fz.kind != "exit"].copy()
        fz["w"] = fz.qty / spec["lot_qty"]          # order-lot units: a queue fill of a multi-step lot can come in pieces
        lots = fz.groupby("variant").w.sum()
        lb = fz[fz.side > 0].groupby("variant").w.sum()
        k = float(spec.get("_meta", {}).get("p_scale", 1.0))   # as-traded / kline scale (td.price_scale); USD at B's notional
        for q in s["variants"]:
            q = {**q, "net": q["net"] / k, "fees": q["fees"] / k, "exit_cost": q["exit_cost"] / k,
                 "exit_cost_touch": q["exit_cost_touch"] / k}
            fn = q["funnel"]
            w = q.get("exit_walk") or {}
            rows.append({"fri": fri, "symbol": sym, "aclass": u.aclass.get(sym, ""), "segment": seg, "variant": q["name"],
                         "model": q["model"], "latency_ms": q["latency_ms"], "clock_ms": q["clock_ms"], "net": q["net"],
                         "fees": q["fees"], "exit_cost": q["exit_cost"], "exit_cost_touch": q["exit_cost_touch"],
                         "fills": float(lots.get(q["name"], 0.0)), "fill_events": q["fills"],
                         "buys": float(lb.get(q["name"], 0.0)), "sells": float(lots.get(q["name"], 0.0) - lb.get(q["name"], 0.0)),
                         "inv_final": q["exit_pos_lots"],
                         "exit_levels": w.get("levels", 0), "exit_short_lots": w.get("short_lots", 0),
                         "max_dd": q["max_dd"], "mean_abs_lots": q["mean_abs_lots"], "lot_usd": spec["lot_qty"] * spec["p_ref"] / k, "p_scale": k,
                         "fills_queue": fn["fills_queue"], "fills_through": fn["fills_through"], "fills_cross": fn["fills_cross"],
                         "fills_touch": fn["fills_touch"], "fills_clamped": fn["fills_clamped"],
                         "postonly_rejects": fn["postonly_rejects"], "placed": fn["placed"], "cancels": fn["cancels"],
                         "clamped_decisions": fn["clamped_ask_decisions"] + fn["clamped_bid_decisions"], "decisions": fn["decisions"]})
        if len(fz):
            for h, hs in zip(MK, td.MARKOUTS_S):
                fz[f"mk{h}"] = fz.side * (fz[f"mid_{hs}"] / fz.price - 1) * 1e4
            fz["edge0"] = fz.side * (fz.mid0 / fz.price - 1) * 1e4
            fz = fz.rename(columns={"variant": "engine"})
            fz["fri"], fz["symbol"], fz["segment"] = fri, sym, seg
            fl.append(fz[["fri", "symbol", "segment", "engine", "ts", "side", "price", "kind", "ahead0", "age_ms", "clamped",
                          "w", "edge0", *[f"mk{h}" for h in MK]]])
        lm = f.parent / "l1m.csv.gz"
        if lm.is_file():
            l1 = pd.read_csv(lm)
            r = l1[l1.ts <= s["end_ms"]].tail(1)
            if len(r):
                r = r.iloc[0]
                te.append({"fri": fri, "symbol": sym, "segment": seg, "bid": r.bid, "ask": r.ask, "bid_qty": r.bid_qty,
                           "ask_qty": r.ask_qty, "dep10_bid": r.dep10_bid, "dep10_ask": r.dep10_ask, "taker": spec["taker_fee"],
                           "half_spread_snap": spec["_meta"]["half_spread"], "lot_qty": spec["lot_qty"],
                           "quote_tick": spec["quote_tick"], "lot_tick": spec["_meta"]["lot_tick"],
                           "win_usd_median_min": float(l1[(l1.ts > s["start_ms"]) & (l1.ts <= s["end_ms"])].usd.median())})
    df = pd.DataFrame(rows)
    name = "fwd_" if fwd else ""
    df.to_parquet(OUT / f"{name}rows_T.parquet", index=False)
    (pd.concat(fl, ignore_index=True) if fl else pd.DataFrame()).to_parquet(OUT / f"{name}fills_T.parquet", index=False)
    pd.DataFrame(te).to_parquet(OUT / f"{name}te_book.parquet", index=False)
    return df


# ---------------------------------------------------------------- statistics

def weekly(df: pd.DataFrame, col: str = "net") -> pd.Series:
    return df.groupby("fri")[col].mean().sort_index()


def nw(x) -> dict:
    m = ws.nw_mean(np.asarray(x, float))
    m["p_up"] = ws.p_upper(m["t"], m["n"])
    return m


def paired(a: pd.DataFrame, b: pd.DataFrame, col: str = "net") -> pd.Series:
    m = a[["fri", "symbol", col]].merge(b[["fri", "symbol", col]], on=["fri", "symbol"], suffixes=("_a", "_b"))
    m["d"] = m[f"{col}_a"] - m[f"{col}_b"]
    return m.groupby("fri").d.mean().sort_index()


def verdict(sign_ok: bool, p_adj: float, n_w: int, min_w: int = 8) -> str:
    if n_w < min_w:
        return "inconclusive"
    if not sign_ok:
        return "contradicts"
    return "supports" if np.isfinite(p_adj) and p_adj < 0.05 else "inconclusive"


def wmean(f: pd.DataFrame, col: str) -> float:
    """Lot-weighted mean of a fill column (NaN-safe)."""
    ok = f[col].notna()
    w = f.w[ok]
    return float((f[col][ok] * w).sum() / w.sum()) if w.sum() > 0 else np.nan


def book_stats(df: pd.DataFrame, fills: pd.DataFrame | None = None) -> dict:
    if not len(df):
        return {}
    w = weekly(df)
    m = nw(w.values)
    book = df.groupby("fri").net.sum().sort_index()
    tot = float(book.sum())
    top3 = float(book.sort_values(ascending=False).head(3).sum())
    out = {"net": m["mean"], "t": m["t"], "p_up": m["p_up"], "n_w": m["n"], "n_symwk": len(df),
           "total_usd": tot, "book_usd_wk": float(book.mean()), "worst_wk": float(book.min()), "wk_pos": float((book > 0).mean()),
           "top3_share": top3 / tot if tot > 0 else np.nan, "top3_weeks": [str(x) for x in book.sort_values(ascending=False).head(3).index],
           "fills_symwk": float(df.fills.mean()), "traded_share": float((df.fills > 0).mean()),
           "exit_cost_symwk": float(df.exit_cost.mean()), "inv_final_abs": float(df.inv_final.abs().mean())}
    usd = float((df.fills * df.lot_usd).sum())
    out["net_bp_fill"] = float(df.net.sum() / usd * 1e4) if usd > 0 else np.nan
    if fills is not None and len(fills):
        k = fills.merge(df[["fri", "symbol"]], on=["fri", "symbol"])
        for h in MK:
            out[f"mk{h}"] = wmean(k, f"mk{h}")
        out["n_fills"] = float(k.w.sum())
    return out


class Data:
    def __init__(self, fwd: bool = False) -> None:
        p = "fwd_" if fwd else ""
        self.B = _d(pd.read_parquet(OUT / f"{p}rows_B.parquet"))
        self.T = _d(pd.read_parquet(OUT / f"{p}rows_T.parquet"))
        self.fB = _d(pd.read_parquet(OUT / f"{p}fills_B.parquet"))
        self.fT = _d(pd.read_parquet(OUT / f"{p}fills_T.parquet"))
        self.te = _d(pd.read_parquet(OUT / f"{p}te_book.parquet"))
        if "w" not in self.fB:
            self.fB["w"] = 1.0
        keys = self.T[["fri", "symbol"]].drop_duplicates()
        self.B = self.B.merge(keys, on=["fri", "symbol"])
        k2 = self.B[["fri", "symbol"]]
        self.T = self.T.merge(k2, on=["fri", "symbol"])
        self.variants = sorted(self.T.variant.unique())

    def eng(self, name: str) -> pd.DataFrame:
        if name == "B":
            return self.B
        v = PRIMARY.get(name, name)
        return self.T[self.T.variant == v].drop(columns=["variant"])

    def fills(self, name: str) -> pd.DataFrame:
        if name == "B":
            return self.fB
        v = PRIMARY.get(name, name)
        return self.fT[self.fT.engine == v]


def s2_symbols(df: pd.DataFrame, seg: str | None = "llm_in_sample") -> list[str]:
    x = df if seg is None else df[df.segment == seg]
    s = x.groupby("symbol").net.sum()
    return sorted(s[s > 0].index)


def universes(d: Data, eng: pd.DataFrame, sel_engine: str) -> dict[str, pd.DataFrame]:
    s2 = s2_symbols(d.eng(sel_engine))
    return {"S0": eng, "S1": eng[eng.aclass.isin(S1_CLASSES)], f"S2({sel_engine})": eng[eng.symbol.isin(s2)]}


# ---------------------------------------------------------------- tests

def tests(d: Data) -> dict:
    B, Q, TO, TT = d.eng("B"), d.eng("Q"), d.eng("TO"), d.eng("TT")
    Q1s, Qf = d.eng("Q_1s_1m"), d.eng("Q_250_1s")
    s2q = s2_symbols(Q)
    seg = {}
    for sg in SEGS:
        def sub(x, sg=sg):
            return x[x.segment == sg]
        r = {}

        def one(h, w: pd.Series, extra: dict | None = None, r=r):
            m = nw(w.values)
            r[h] = {"mean": m["mean"], "t": m["t"], "p_up": m["p_up"], "n_w": m["n"], **(extra or {}),
                    "weekly": {str(k): float(v) for k, v in w.items()}}

        one("H-WKMMT-1", paired(sub(Q), sub(B), "fills"), {"fills_Q": float(sub(Q).fills.mean()), "fills_B": float(sub(B).fills.mean())})
        one("H-WKMMT-2", paired(sub(Q), sub(B)), {"net_Q": float(weekly(sub(Q)).mean()), "net_B": float(weekly(sub(B)).mean())})
        one("H-WKMMT-3", paired(sub(TO), sub(B)), {"net_TO": float(weekly(sub(TO)).mean())})
        one("H-WKMMT-5", weekly(sub(Q)))
        one("H-WKMMT-6", weekly(sub(Q)[sub(Q).aclass.isin(S1_CLASSES)]))
        if sg == "clean_holdout":
            q2 = Q[Q.symbol.isin(s2q)]
            one("H-WKMMT-7", weekly(sub(q2)), {"symbols": s2q, "n_symbols": len(s2q), "n_symwk": len(sub(q2))})
            wi, wo = weekly(q2[q2.segment == "llm_in_sample"]), weekly(q2[q2.segment == "clean_holdout"])
            mi, mo = nw(wi.values), nw(wo.values)
            gap = mi["mean"] - mo["mean"]
            se = float(np.hypot(mi["se"], mo["se"]))
            t = gap / se if se > 0 else np.nan
            r["H-WKMMT-8"] = {"mean": gap, "t": t, "p_up": ws.p_upper(t, min(mi["n"], mo["n"])), "n_w": int(mo["n"]),
                              "in_sample": mi["mean"], "holdout": mo["mean"], "se_in": mi["se"], "se_out": mo["se"]}
        one("H-WKMMT-9", paired(sub(Q), sub(Q1s)))
        one("H-WKMMT-10", paired(sub(Qf), sub(Q)))
        fb, fq = d.fills("B"), d.fills("Q")
        wb = fb[fb.segment == sg].groupby("fri").apply(lambda g: wmean(g, "mk15"))
        wq = fq[fq.segment == sg].groupby("fri").apply(lambda g: wmean(g, "mk15"))
        j = pd.concat([wb, wq], axis=1, keys=["b", "q"]).dropna()
        one("H-WKMMT-11", (j.b - j.q).sort_index(), {"mk15_B": wmean(fb[fb.segment == sg], "mk15"),
                                                     "mk15_Q": wmean(fq[fq.segment == sg], "mk15")})
        te = d.te[d.te.segment == sg].merge(B[["fri", "symbol", "half_spread", "taker"]], on=["fri", "symbol"], suffixes=("", "_b"))
        mid = (te.bid + te.ask) / 2
        te["real_bp"] = ((te.ask - te.bid) / 2 / mid + te.taker) * 1e4
        te["bar_bp"] = (te.half_spread + te.taker_b) * 1e4
        te["d"] = te.real_bp - te.bar_bp
        one("H-WKMMT-12", te.groupby("fri").d.mean().sort_index(), {"real_bp": float(te.real_bp.mean()), "bar_bp": float(te.bar_bp.mean()),
                                                                  "real_bp_median": float(te.real_bp.median())})
        ids = [h for h in HOLM_IDS if h in r and (sg == "clean_holdout" or h not in HOLDOUT_ONLY)]
        adj = ws.holm({h: r[h]["p_up"] for h in ids})
        for h in ids:
            r[h]["p_holm"] = adj[h]
            r[h]["verdict"] = verdict(r[h]["mean"] > 0, adj[h], r[h]["n_w"])
        # H-4: engine consistency (outside Holm)
        m = sub(TT)[["fri", "symbol", "fills"]].merge(sub(B)[["fri", "symbol", "fills"]], on=["fri", "symbol"], suffixes=("_t", "_b"))
        ratio = float(m.fills_t.sum() / m.fills_b.sum()) if m.fills_b.sum() > 0 else np.nan
        corr = float(np.corrcoef(m.fills_t, m.fills_b)[0, 1])
        mn = sub(TT)[["fri", "symbol", "net"]].merge(sub(B)[["fri", "symbol", "net"]], on=["fri", "symbol"], suffixes=("_t", "_b"))
        ok = 0.85 <= ratio <= 1.15 and corr >= 0.8
        r["H-WKMMT-4"] = {"ratio": ratio, "corr_fills": corr, "corr_net": float(np.corrcoef(mn.net_t, mn.net_b)[0, 1]),
                          "n_symwk": len(m), "criteria_met": ok,
                          "verdict": "supports" if ok else ("contradicts" if sg == "clean_holdout" else "inconclusive")}
        seg[sg] = r
    overall = {}
    for h in HOLM_IDS:
        ho = seg["clean_holdout"].get(h, {})
        if h in HOLDOUT_ONLY:
            overall[h] = {"verdict": ho.get("verdict", "inconclusive"), "rule": "holdout-only"}
            continue
        ins = seg["llm_in_sample"].get(h, {})
        ok_in = ins.get("mean", np.nan) > 0 and ins.get("p_up", 1.0) < 0.05
        if ok_in and ho.get("verdict") == "supports":
            v = "supports"
        elif ho.get("verdict") == "contradicts" or (ins.get("mean", 0) < 0 and ins.get("n_w", 0) >= 8 and ho.get("verdict") != "supports"):
            v = "contradicts"
        else:
            v = "inconclusive"
        overall[h] = {"verdict": v, "in_sample": ins.get("verdict"), "holdout": ho.get("verdict")}
    v4 = [seg[s]["H-WKMMT-4"]["criteria_met"] for s in SEGS]
    overall["H-WKMMT-4"] = {"verdict": "supports" if all(v4) else ("contradicts" if not v4[1] else "inconclusive")}
    return {"seg": seg, "overall": overall, "s2_Q_symbols": s2q}


# ---------------------------------------------------------------- tables

def tables(d: Data) -> dict:
    TAB.mkdir(parents=True, exist_ok=True)
    engines = ["B", *d.variants]
    out = {"engine_universe": [], "by_class": [], "by_week": [], "selection": {}, "fills": [], "u97_cap": {}}
    for e in engines:
        x = d.eng(e)
        fx = d.fills(e)
        for un, ux in universes(d, x, "Q").items():
            for sg in SEGS:
                if un.startswith("S2") and sg == "llm_in_sample":
                    pass
                b = book_stats(ux[ux.segment == sg], fx)
                if b:
                    out["engine_universe"].append({"engine": e, "universe": un, "segment": sg, **b})
        for (sg, ac), g in x.groupby(["segment", "aclass"]):
            b = book_stats(g, fx)
            out["by_class"].append({"engine": e, "segment": sg, "aclass": ac, **{k: b[k] for k in ("net", "t", "n_symwk", "total_usd", "fills_symwk")}})
        w = x.groupby(["fri", "segment"]).agg(net=("net", "sum"), mean=("net", "mean"), fills=("fills", "sum"), n=("net", "size")).reset_index()
        w["engine"] = e
        out["by_week"] += w.to_dict("records")
    # fill decomposition of the queue / touch variants
    for v in d.variants:
        x = d.eng(v)
        for sg in SEGS:
            g = x[x.segment == sg]
            f = d.fills(v)
            f = f[f.segment == sg]
            out["fills"].append({"variant": v, "segment": sg, "fills_symwk": float(g.fills.mean()),
                                 "queue": int(g.fills_queue.sum()), "through": int(g.fills_through.sum()), "cross": int(g.fills_cross.sum()),
                                 "touch": int(g.fills_touch.sum()), "clamped": int(g.fills_clamped.sum()),
                                 "postonly_rejects": int(g.postonly_rejects.sum()),
                                 **{f"mk15_{k}": wmean(f[f.kind == k], "mk15") for k in ("queue", "through", "cross", "touch")},
                                 **{f"lots_{k}": float(f[f.kind == k].w.sum()) for k in ("queue", "through", "cross", "touch")},
                                 "mk15_clamped": wmean(f[f.clamped == 1], "mk15"), "mk15_level": wmean(f[f.clamped == 0], "mk15"),
                                 "lots_clamped": float(f[f.clamped == 1].w.sum()),
                                 "exit_cost_walk": float(g.exit_cost.sum()), "exit_cost_touch": float(g.exit_cost_touch.sum()),
                                 "exit_multi_level": int((g.exit_levels > 1).sum()), "exit_short_lots": int(g.exit_short_lots.sum())})
    # fill matching: B vs Q fills per symbol-weekend (more / fewer / same)
    B, Q = d.eng("B"), d.eng("Q")
    m = Q[["fri", "symbol", "segment", "fills", "net"]].merge(B[["fri", "symbol", "fills", "net"]], on=["fri", "symbol"], suffixes=("_q", "_b"))
    out["fill_match"] = {sg: {"symwk": len(g), "q_more": int((g.fills_q > g.fills_b).sum()), "q_fewer": int((g.fills_q < g.fills_b).sum()),
                              "same": int((g.fills_q == g.fills_b).sum()), "fills_q": int(g.fills_q.sum()), "fills_b": int(g.fills_b.sum()),
                              "net_q_when_more": float(g[g.fills_q > g.fills_b].net_q.sum()), "net_b_when_more": float(g[g.fills_q > g.fills_b].net_b.sum()),
                              "net_q_when_fewer": float(g[g.fills_q < g.fills_b].net_q.sum()), "net_b_when_fewer": float(g[g.fills_q < g.fills_b].net_b.sum()),
                              "corr_net": float(np.corrcoef(g.net_q, g.net_b)[0, 1])}
                         for sg, g in m.groupby("segment")}
    # selection bias: S2 by engine, in-sample vs holdout; naive full-sample selection
    for e in ("B", "Q", "TO", "TT"):
        x = d.eng(e)
        s2 = s2_symbols(x)
        naive = s2_symbols(x, None)
        rest = x[~x.symbol.isin(s2) & x.symbol.isin(x[x.segment == "llm_in_sample"].symbol.unique())]
        sel = x[x.symbol.isin(s2)]
        nv = x[x.symbol.isin(naive)]
        out["selection"][e] = {
            "n_s2": len(s2), "s2": s2, "n_insample_symbols": int(x[x.segment == "llm_in_sample"].symbol.nunique()),
            "s2_in": book_stats(sel[sel.segment == "llm_in_sample"]), "s2_out": book_stats(sel[sel.segment == "clean_holdout"]),
            "rest_in": book_stats(rest[rest.segment == "llm_in_sample"]), "rest_out": book_stats(rest[rest.segment == "clean_holdout"]),
            "naive_n": len(naive), "naive_all": book_stats(nv), "naive_out": book_stats(nv[nv.segment == "clean_holdout"]),
            "all_out": book_stats(x[x.segment == "clean_holdout"]),
            "s2B_under_Q_out": book_stats(d.eng("Q")[d.eng("Q").symbol.isin(s2_symbols(d.B)) & (d.eng("Q").segment == "clean_holdout")]) if e == "Q" else None}
    # the U97 multi-symbol bar book (gross cap) vs single-symbol B, same symbol-weekends
    rep = _d(pd.read_parquet(td.REP))
    rep = rep[(rep.strat == "R_D32_L1_m1") & (rep.cell == "F0")][["fri", "symbol", "net", "fills"]]
    mm = B.merge(rep, on=["fri", "symbol"], suffixes=("", "_u97"))
    out["u97_cap"] = {sg: {"net_single": float(g.net.sum()), "net_u97": float(g.net_u97.sum()), "fills_single": float(g.fills.sum()),
                           "fills_u97": float(g.fills_u97.sum()), "symwk": len(g),
                           "weekly_single": float(weekly(g).mean()), "weekly_u97": float(weekly(g, "net_u97").mean())}
                      for sg, g in mm.groupby("segment")}
    pd.DataFrame(out["engine_universe"]).drop(columns=["top3_weeks"]).to_csv(TAB / "engine_universe.csv", index=False)
    pd.DataFrame(out["by_class"]).to_csv(TAB / "by_class.csv", index=False)
    pd.DataFrame(out["by_week"]).to_csv(TAB / "by_week.csv", index=False)
    pd.DataFrame(out["fills"]).to_csv(TAB / "fills.csv", index=False)
    return out


def evaluate() -> dict:
    d = Data()
    ev = {"tests": tests(d), "tables": tables(d), "n_symwk": len(d.B), "variants": d.variants,
          "ts": pd.Timestamp.now("UTC").isoformat(timespec="seconds")}
    (OUT / "eval.json").write_text(json.dumps(ev, indent=1, default=_js), encoding="utf-8")
    return ev


def record_all() -> dict:
    from ai_trader.research.hypotheses import record
    ev = json.loads((OUT / "eval.json").read_text(encoding="utf-8"))["tests"]
    note = ("WKMMT tick / queue replay of R* F0 (research/reports/wkmmt_2026-12-15.md); Holm over H-WKMMT-1..3, 5..12 per "
            "segment; H-5..8 EXPLORATORY (R* and its holdout seen; S1 post hoc)")
    expl = {f"H-WKMMT-{i}" for i in (5, 6, 7, 8)}
    for sg in SEGS:
        for h, dd in ev["seg"][sg].items():
            m = {k: v for k, v in dd.items() if k != "weekly"}
            if h in expl:
                m["label"] = "EXPLORATORY"
            record(h, sg, dd["verdict"], m, note=note, data="data/research/wkmmt/eval.json")
    for h, dd in ev["overall"].items():
        record(h, "pooled", dd["verdict"], {**dd, **({"label": "EXPLORATORY"} if h in expl else {})}, note=note,
               data="data/research/wkmmt/eval.json")
    return ev["overall"]


def select_forward() -> dict:
    """S2F for H-WKMMT-F: symbols with total Q_250_1m net > 0 over all 37 historical weekends (frozen before 12-18)."""
    d = Data()
    q = d.eng("Q")
    s = q.groupby("symbol").net.sum()
    s2f = sorted(s[s > 0].index)
    sel = {"rule": "total Q_250_1m net > 0 over all historical weekends (03-27 .. 12-04)", "symbols": s2f, "n": len(s2f),
           "net_by_symbol": {k: float(v) for k, v in s.items()}, "variant": PRIMARY["Q"],
           "frozen_at": pd.Timestamp.now("UTC").isoformat(timespec="seconds"), "first_forward_friday": "2026-12-18"}
    (OUT / "selection.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    return sel


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bars", "collect", "eval", "record", "select"])
    ap.add_argument("--fwd", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "bars":
        df = bars(a.fwd)
        print(len(df))
    elif a.cmd == "collect":
        df = collect(a.fwd)
        print(len(df), df[["fri", "symbol"]].drop_duplicates().shape[0])
    elif a.cmd == "eval":
        ev = evaluate()
        print(json.dumps(ev["tests"]["overall"], indent=1, default=_js))
    elif a.cmd == "record":
        print(json.dumps(record_all(), indent=1, default=_js))
    else:
        sel = select_forward()
        print(sel["n"], sel["symbols"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
