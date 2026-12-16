"""MMATTR evaluation: per-asset, per-weekend and factor attribution of R* F0 P&L (one-off; EXPLORATORY throughout).

    uv run python -m ai_trader.research.mmattr_eval run   -> data/research/mmattr/{eval.json, summary.json, per_asset.json,
                                                              per_weekend.json, examples.parquet, tables/*.csv}
    uv run python -m ai_trader.research.mmattr_eval fwd --fri <FRI>   H-MMATTR-F1 weekend score (after WKMMT's forward run)
    uv run python -m ai_trader.research.mmattr_eval fwd-eval          H-MMATTR-F1 verdict after 8 weekends from 2026-12-18

Primary P&L = WKMMT queue engine Q_250_1m on per-symbol books; B (single-symbol bars) and the WKMMR U97 capped bar book are
robustness columns. Segments: llm_in_sample (< 2026-07-01), clean_holdout (07-03 .. 12-04); forward 12-11 descriptive.
No hypothesis here was registered before the numbers were seen except where an id is cited; every regression and sort is
EXPLORATORY and the test count is reported in eval.json['multiple_testing'].
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from ai_trader.research import mmattr_data as md
from ai_trader.research import wkmm_study as ws

OUT = md.OUT
TAB = OUT / "tables"
SEGS = ("llm_in_sample", "clean_holdout")
SEED = 20261216
CON_SYM = ["reach", "two_way", "rev_share", "late_rev", "rv_ratio", "vr2", "hurst", "abs_beta_qqq", "abs_beta_btc", "log_turn",
           "log_dep10"]
CON_WK = ["qqq_move", "btc_move", "gri_sat"]
PRE_SYM = ["ws_lv", "fri_ret", "sigf_ratio", "vr_prev", "hurst_prev", "beta_qqq_prev", "reach_prev", "turn_prev", "mm_prev",
           "weeks_listed", "half_spread"]
PRE_WK = ["gri_ws", "news_n_ws", "abs_qqq_fri", "mkt_sigf", "book_prev"]
CLASS_DUMMIES = ["c_etf", "c_asia", "c_commod"]      # base = us_stock; commod = fx + metals + gold tokens + oil


def _js(o):
    if isinstance(o, dict):
        return {str(k): _js(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_js(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 6)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (date, pd.Timestamp)):
        return str(o)
    return o


def _rows(df: pd.DataFrame) -> list[dict]:
    return [_js(r) for r in df.to_dict(orient="records")]


def nw(x) -> dict:
    m = ws.nw_mean(np.asarray(x, float))
    m["p_up"] = ws.p_upper(m["t"], m["n"])
    return m


# ---------------------------------------------------------------- frame prep

def prep(sw: pd.DataFrame) -> pd.DataFrame:
    sw = sw.copy()
    sw["abs_beta_qqq"] = sw.beta_qqq.abs()
    sw["abs_beta_btc"] = sw.beta_btc.abs()
    sw["abs_qqq_fri"] = sw.qqq_fri.abs()
    sw["c_etf"] = (sw.aclass == "etf").astype(float)
    sw["c_asia"] = (sw.aclass == "asia_equity").astype(float)
    sw["c_commod"] = sw.aclass.isin(["fx", "metal", "metal_token", "oil"]).astype(float)
    sw["traded"] = sw.fills > 0
    sw["exit_bp"] = np.where(sw.inv_lots.abs() > 0, -sw.exit / (sw.inv_lots.abs() * sw.lot_usd) * 1e4, np.nan)
    for c in ("rev_share", "late_rev"):
        sw[c] = sw[c].clip(-1.5, 2.5)
    return sw


def hist(sw: pd.DataFrame) -> pd.DataFrame:
    return sw[sw.segment.isin(SEGS)]


# ---------------------------------------------------------------- 1. per asset

def per_asset(sw: pd.DataFrame, fl: pd.DataFrame, top_wk: list) -> pd.DataFrame:
    h = hist(sw)
    fh = fl[fl.segment.isin(SEGS)]
    g = h.groupby("symbol")
    t = pd.DataFrame({
        "aclass": g.aclass.first(), "sector": g.sector.first(), "listed": g.launch.first(), "first_wk": g.fri.min(),
        "n_wk": g.size(), "n_is": g.segment.apply(lambda s: int((s == SEGS[0]).sum())),
        "n_ho": g.segment.apply(lambda s: int((s == SEGS[1]).sum())),
        "net_Q": g.net.sum(), "net_B": g.net_B.sum(), "net_cap": g.net_cap.sum(),
        "net_is": h[h.segment == SEGS[0]].groupby("symbol").net.sum(), "net_ho": h[h.segment == SEGS[1]].groupby("symbol").net.sum(),
        "net_top3": h[h.fri.isin(top_wk)].groupby("symbol").net.sum(),
        "per_wk": g.net.mean(), "y_lv_mean": g.y_lv.mean(),
        "t_wk": g.net.apply(lambda x: x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else np.nan),
        "wk_pos": g.net.apply(lambda x: float((x > 0).mean())), "traded_share": g.traded.mean(),
        "fills": g.fills.sum(), "buys": g.buys_lots.sum(), "sells": g.sells_lots.sum(),
        "two_way_wk": g.pattern.apply(lambda s: int((s == "two_way").sum())),
        "edge_ref": g.edge_ref.sum(), "drift": g.drift.sum(), "exit": g.exit.sum(),
        "lot_usd": g.lot_usd.median(), "L_bp": g.L.median() * 1e4, "reach_mean": g.reach.mean(),
        "half_spread_bp": g.half_spread.first(),
    })
    fg = fh.groupby("symbol")
    wavg = lambda c: fg.apply(lambda d: np.average(d[c], weights=d.w) if d.w.sum() > 0 else np.nan)  # noqa: E731
    for c, n in (("edge_ref_bp", "fill_edge_ref_bp"), ("edge_mid_bp", "fill_edge_mid_bp"), ("mk1", "mk1"), ("mk5", "mk5"),
                 ("mk15", "mk15"), ("mk60", "mk60"), ("to_te_bp", "to_te_bp")):
        t[n] = wavg(c)
    t["exit_bp_per_lot"] = h.groupby("symbol").apply(lambda d: -d.exit.sum() / (d.inv_lots.abs() * d.lot_usd).sum() * 1e4
                                                      if (d.inv_lots.abs() > 0).any() else np.nan)
    f = sw[sw.segment == "forward"].set_index("symbol")
    t["net_fwd"] = f.net
    t = t.fillna({"net_is": 0.0, "net_ho": 0.0, "net_top3": 0.0})
    t["net_ex_top3"] = t.net_Q - t.net_top3
    return t.sort_values("net_Q", ascending=False)


def concentration(x: pd.Series) -> dict:
    x = x.sort_values(ascending=False)
    tot = x.sum()
    cs = x.cumsum()
    return {"total": tot, "n": len(x), "n_pos": int((x > 0).sum()), "gross_pos": float(x[x > 0].sum()),
            "gross_neg": float(x[x < 0].sum()),
            **{f"top{k}_share": float(cs.iloc[k - 1] / tot) if len(x) >= k else np.nan for k in (1, 3, 5, 10, 20)},
            "n_to_total": int(np.argmax(cs.values >= tot) + 1) if (cs.values >= tot).any() else np.nan,
            "peak_cum": float(cs.max()), "gini_signed": md.gini_signed(x.values), "gini_pos_winners": md.gini_pos(x[x > 0].values)}


def concentration_null(h: pd.DataFrame, n_perm: int = 1000, seed: int = SEED) -> dict:
    """Permute symbol labels within each weekend (keeps every weekend's P&L set and each symbol's weekend count):
    the Gini / top-10 share of symbol totals that random allocation of the same weekend outcomes would give."""
    rng = np.random.default_rng(seed)
    obs = h.groupby("symbol").net.sum()
    by = [(g.symbol.values, g.net.values) for _, g in h.groupby("fri")]
    syms = sorted(obs.index)
    ix = {s: i for i, s in enumerate(syms)}
    gs, t10 = [], []
    for _ in range(n_perm):
        acc = np.zeros(len(syms))
        for s, v in by:
            np.add.at(acc, [ix[a] for a in s], rng.permutation(v))
        gs.append(md.gini_signed(acc))
        xs = np.sort(acc)[::-1]
        t10.append(xs[:10].sum() / xs.sum())
    go = md.gini_signed(obs.values)
    o10 = np.sort(obs.values)[::-1][:10].sum() / obs.sum()
    return {"gini_obs": go, "gini_null_mean": float(np.mean(gs)), "gini_null_p95": float(np.percentile(gs, 95)),
            "p_gini": float(np.mean(np.array(gs) >= go)), "top10_obs": o10, "top10_null_median": float(np.median(t10)),
            "p_top10": float(np.mean(np.array(t10) >= o10)), "n_perm": n_perm}


def persistence(h: pd.DataFrame) -> dict:
    """Do the same assets win again? Rank correlation of per-symbol mean y_lv across disjoint weekend sets."""
    def rc(a, b):
        m = pd.concat([a, b], axis=1, join="inner").dropna()
        if len(m) < 8:
            return {"rho": np.nan, "n": len(m)}
        rho = m.iloc[:, 0].rank().corr(m.iloc[:, 1].rank())
        return {"rho": float(rho), "n": len(m), "t": float(rho * np.sqrt((len(m) - 2) / max(1 - rho**2, 1e-9)))}
    is_ = h[h.segment == SEGS[0]].groupby("symbol").y_lv.mean()
    ho = h[h.segment == SEGS[1]]
    fr = sorted(ho.fri.unique())
    a = ho[ho.fri.isin(fr[: len(fr) // 2])].groupby("symbol").y_lv.mean()
    b = ho[ho.fri.isin(fr[len(fr) // 2:])].groupby("symbol").y_lv.mean()
    even = ho[ho.fri.isin(fr[0::2])].groupby("symbol").y_lv.mean()
    odd = ho[ho.fri.isin(fr[1::2])].groupby("symbol").y_lv.mean()
    top = sorted(ho.groupby("fri").net.sum().nlargest(3).index)
    hx = ho[~ho.fri.isin(top)]
    ex_a = hx[hx.fri.isin(fr[: len(fr) // 2])].groupby("symbol").y_lv.mean()
    ex_b = hx[hx.fri.isin(fr[len(fr) // 2:])].groupby("symbol").y_lv.mean()
    return {"is_vs_ho": rc(is_, ho.groupby("symbol").y_lv.mean()), "ho_h1_vs_h2": rc(a, b), "ho_even_vs_odd": rc(even, odd),
            "ho_h1_vs_h2_ex_top3": rc(ex_a, ex_b)}


def per_class(sw: pd.DataFrame) -> pd.DataFrame:
    h = hist(sw)
    out = []
    for (seg, ac), g in pd.concat([h, h.assign(segment="all")]).groupby(["segment", "aclass"]):
        wk = g.groupby("fri").net.mean()
        m = nw(wk.values)
        out.append({"segment": seg, "aclass": ac, "symbols": g.symbol.nunique(), "sym_wk": len(g), "net_Q": g.net.sum(),
                    "net_B": g.net_B.sum(), "net_cap": g.net_cap.sum(), "per_sym_wk": g.net.mean(), "t_nw": m["t"],
                    "y_lv": g.y_lv.mean(), "traded": g.traded.mean(), "fills_per_sw": g.fills.mean(),
                    "edge_ref": g.edge_ref.sum(), "drift": g.drift.sum(), "exit": g.exit.sum(), "reach": g.reach.mean(),
                    "two_way_share": (g.pattern == "two_way").mean()})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- 2. time concentration

def per_weekend(sw: pd.DataFrame) -> pd.DataFrame:
    g = sw.groupby("fri")
    w = pd.DataFrame({"segment": g.segment.first(), "n_sym": g.size(), "net_Q": g.net.sum(), "net_B": g.net_B.sum(),
                      "net_cap": g.net_cap.sum(), "per_sym": g.net.mean(), "y_lv": g.y_lv.mean(), "fills": g.fills.sum(),
                      "traded_share": g.traded.mean(), "edge_ref": g.edge_ref.sum(), "drift": g.drift.sum(), "exit": g.exit.sum()})
    for p in ("two_way", "one_way_reverted", "one_way_ran"):
        w[f"pnl_{p}"] = sw[sw.pattern == p].groupby("fri").net.sum()
        w[f"n_{p}"] = sw[sw.pattern == p].groupby("fri").size()
    return w.fillna(0.0).reset_index()


def topk_share(w: pd.DataFrame, col: str = "net_Q") -> dict:
    x = w[col].sort_values(ascending=False)
    tot = x.sum()
    return {f"top{k}": float(x.iloc[:k].sum() / tot) for k in (1, 2, 3, 5)} | {"total": float(tot), "n_wk": len(x),
                                                                                "rest_after_top3": float(x.iloc[3:].sum())}


def cluster_bootstrap(wk_tot: np.ndarray, n_boot: int = 20000, seed: int = SEED) -> dict:
    """Weekend-cluster bootstrap of the summed P&L (resample whole weekends with replacement)."""
    rng = np.random.default_rng(seed)
    x = np.asarray(wk_tot, float)
    n = len(x)
    if n < 3:
        return {"n": n}
    s = x[rng.integers(0, n, size=(n_boot, n))].sum(1)
    return {"n": n, "total": float(x.sum()), "lo95": float(np.percentile(s, 2.5)), "hi95": float(np.percentile(s, 97.5)),
            "lo90": float(np.percentile(s, 5)), "p_le0": float(np.mean(s <= 0)), "boot_sd": float(s.std())}


def bootstraps(w: pd.DataFrame) -> dict:
    out = {}
    hw = w[w.segment.isin(SEGS)]
    for name, d in (("all37", hw), ("holdout", hw[hw.segment == SEGS[1]]), ("in_sample", hw[hw.segment == SEGS[0]])):
        for col in ("net_Q", "net_B", "net_cap"):
            x = d[col].values
            order = np.argsort(-x)
            out[f"{name}|{col}"] = cluster_bootstrap(x)
            out[f"{name}|{col}|ex_top1"] = cluster_bootstrap(np.delete(x, order[:1]))
            out[f"{name}|{col}|ex_top3"] = cluster_bootstrap(np.delete(x, order[:3]))
    return out


# ---------------------------------------------------------------- 3. why those weekends

WK_FEATS = ["traded_share", "reach_mean", "reach_ge1", "two_way_share", "rev_share_reached", "late_rev_reached",
            "end_lv_mean", "rv_ratio_mean", "vr2_mean", "hurst_mean", "coherence", "qqq_dmax_lv", "qqq_move_bp",
            "qqq_open_bp", "qqq_reopen_giveback", "btc_move_bp", "btc_maxabs_bp", "gri_ws", "gri_sat", "news_n_ws",
            "mkt_sigf", "ws_lv_mean", "abs_qqq_fri_bp", "book_prev", "disp_dend"]


def weekend_features(sw: pd.DataFrame) -> pd.DataFrame:
    out = []
    for fri, g in sw.groupby("fri"):
        r = g[g.reach >= 1]
        q = g[g.symbol == "QQQUSDT"]
        eq = g[g.aclass.isin(["us_stock", "etf"])]
        # coherence: share of equity books whose largest deviation has the sign of the equity-median largest deviation
        sgn = np.sign(eq.dmax_lv.median()) if len(eq) else np.nan
        out.append({
            "fri": fri, "segment": g.segment.iloc[0], "traded_share": g.traded.mean(), "reach_mean": g.reach.mean(),
            "reach_ge1": (g.reach >= 1).mean(), "two_way_share": g.two_way.mean(),
            "rev_share_reached": r.rev_share.mean() if len(r) else np.nan, "late_rev_reached": r.late_rev.mean() if len(r) else np.nan,
            "end_lv_mean": g.end_lv.mean(), "rv_ratio_mean": g.rv_ratio.mean(), "vr2_mean": g.vr2.mean(), "hurst_mean": g.hurst.mean(),
            "coherence": float((np.sign(eq.dmax_lv) == sgn).mean()) if len(eq) else np.nan,
            "eq_dmax_sign": sgn, "qqq_dmax_lv": float(q.dmax_lv.iloc[0]) if len(q) else np.nan,
            "qqq_move_bp": float(q.qqq_d_te.iloc[0] * 1e4) if len(q) else np.nan,
            "qqq_open_bp": float(q.qqq_d_open.iloc[0] * 1e4) if len(q) else np.nan,
            "qqq_reopen_giveback": float(q.reopen_giveback.iloc[0]) if len(q) else np.nan,
            "btc_move_bp": float(g.btc_d_te.iloc[0] * 1e4), "btc_maxabs_bp": float(g.btc_maxabs.iloc[0] * 1e4),
            "gri_ws": float(g.gri_ws.iloc[0]), "gri_sat": float(g.gri_sat.iloc[0]), "news_n_ws": float(g.news_n_ws.iloc[0]),
            "mkt_sigf": float(g.mkt_sigf.iloc[0]), "ws_lv_mean": g.ws_lv.mean(),
            "abs_qqq_fri_bp": float(g.abs_qqq_fri.iloc[0] * 1e4), "book_prev": float(g.book_prev.iloc[0]),
            "disp_dend": float(eq.dend_lv.std()) if len(eq) > 2 else np.nan,
            "reopen_gb_med": float(r.reopen_giveback.median()) if len(r) else np.nan})
    return pd.DataFrame(out)


def compare_top(wf: pd.DataFrame, w: pd.DataFrame, top: list) -> pd.DataFrame:
    m = wf.merge(w[["fri", "net_Q"]], on="fri")
    ho = m[m.segment == SEGS[1]]
    rows = []
    for c in WK_FEATS + ["reopen_gb_med"]:
        a, b = ho[ho.fri.isin(top)][c], ho[~ho.fri.isin(top)][c]
        pct = [float((ho[c] < v).mean()) for v in a]
        rows.append({"feature": c, "timing": ("pre" if c in ("gri_ws", "news_n_ws", "mkt_sigf", "ws_lv_mean", "abs_qqq_fri_bp", "book_prev") else "con"),
                     "top3_mean": a.mean(), "rest_ho_mean": b.mean(), "in_sample_mean": m[m.segment == SEGS[0]][c].mean(),
                     "top3_pctiles_in_ho": pct, "spearman_with_pnl_ho": float(ho[c].rank().corr(ho.net_Q.rank())),
                     "spearman_with_pnl_is": float(m[m.segment == SEGS[0]][c].rank().corr(m[m.segment == SEGS[0]].net_Q.rank()))})
    return pd.DataFrame(rows)


def pattern_table(sw: pd.DataFrame, top: list) -> pd.DataFrame:
    h = hist(sw)
    h = h.assign(group=np.where(h.fri.isin(top), "top3", np.where(h.segment == SEGS[1], "rest_holdout", "in_sample")))
    t = h[h.traded].groupby(["group", "pattern"]).agg(n=("net", "size"), net=("net", "sum"), edge_ref=("edge_ref", "sum"),
                                                     drift=("drift", "sum"), exit=("exit", "sum"), y_lv=("y_lv", "mean"),
                                                     reach=("reach", "mean"), rev_share=("rev_share", "mean"),
                                                     late_rev=("late_rev", "mean"), first_fill_h=("first_fill_h", "mean"))
    return t.reset_index()


def reversion_timing(fl: pd.DataFrame, sw: pd.DataFrame, top: list) -> pd.DataFrame:
    """For one-way books: when were they filled, and how much of their profit came in the last 6 h before T_e."""
    h = hist(sw)
    one = h[h.pattern.isin(["one_way_reverted", "one_way_ran"])]
    one = one.assign(group=np.where(one.fri.isin(top), "top3", np.where(one.segment == SEGS[1], "rest_holdout", "in_sample")))
    return one.groupby(["group", "pattern"]).agg(n=("net", "size"), fill_h=("first_fill_h", "median"),
                                                 late_rev=("late_rev", "median"), rev_share=("rev_share", "median"),
                                                 end_lv=("end_lv", "median"), dmax_lv=("dmax_lv", lambda x: x.abs().median())).reset_index()


TIME_BINS = [0, 3, 6, 12, 24, 36, 45.5]
CUTOFFS_H = (3, 6, 12, 24, 36, 45.5)


def fill_timing(fl: pd.DataFrame, top: list) -> pd.DataFrame:
    """Per fill: P&L of holding the fill to T_e (at the T_e mid), in level units, by hours since W_q start."""
    f = fl[fl.segment.isin(SEGS)].copy()
    f["to_te_lv"] = f.to_te_bp / 1e4 / f.L
    f["hbin"] = pd.cut(f.h_in, TIME_BINS).astype(str)
    out = []
    for name, d in (("all", f), ("ex_top3", f[~f.fri.isin(top)])):
        g = d.groupby(["segment", "hbin"]).agg(n=("w", "size"), to_te_lv=("to_te_lv", "mean"), to_te_bp=("to_te_bp", "mean"),
                                               usd_te=("usd_te", "sum"), mk60=("mk60", "mean"), clamped=("clamped", "mean"))
        out.append(g.reset_index().assign(sample=name))
    return pd.concat(out, ignore_index=True)


def early_vs_late(fl: pd.DataFrame, split_h: float = 6.0) -> dict:
    """Per weekend: mean P&L to T_e (L) of fills before split_h minus fills after; NW t over weekends with both."""
    f = fl[fl.segment.isin(SEGS)].copy()
    f["to_te_lv"] = f.to_te_bp / 1e4 / f.L
    f["early"] = f.h_in < split_h
    d = f.groupby(["fri", "early"]).to_te_lv.mean().unstack()
    d = d.dropna()
    d["diff"] = d[True] - d[False]
    d["seg"] = [md.segment(x) for x in d.index]
    return {seg: nw(g["diff"].values) for seg, g in d.groupby("seg")}


def cutoff_counterfactual(sw: pd.DataFrame, fl: pd.DataFrame) -> pd.DataFrame:
    """EXPLORATORY counterfactual: quote R* only during the first c hours of W_q, then place nothing and hold the inventory
    to T_e, crossing at the T_e touch + taker. Exact for the fills before c (the engine's path up to c is unchanged); it
    ignores the gold-token maker fee and the book walk (both tiny). c = 45.5 h reproduces F0 as a check."""
    base = sw[["fri", "symbol", "segment", "net", "cost_lot_te"]]
    rows = []
    for c in CUTOFFS_H:
        e = fl[fl.h_in < c].groupby(["fri", "symbol"]).agg(g=("usd_te", "sum"), inv=("signed_lots", "sum")).reset_index()
        m = base.merge(e, on=["fri", "symbol"], how="left").fillna({"g": 0.0, "inv": 0.0})
        m["net_c"] = m.g - m.inv.abs() * m.cost_lot_te.fillna(0.0)
        m["d"] = m.net_c - m.net
        for seg, d in m.groupby("segment"):
            wk_c = d.groupby("fri").net_c.mean()
            wk_d = d.groupby("fri").d.mean()
            a, b = nw(wk_c.values), nw(wk_d.values)
            tops = d.groupby("fri").net_c.sum().sort_values(ascending=False)
            rows.append({"cutoff_h": c, "segment": seg, "total_c": d.net_c.sum(), "total_F0": d.net.sum(), "per_sw_c": a["mean"],
                         "t_c": a["t"], "diff_per_sw": b["mean"], "t_diff": b["t"], "p_diff_up": b["p_up"], "n_wk": a["n"],
                         "wk_pos": float((d.groupby("fri").net_c.sum() > 0).mean()),
                         "ex_top3_total_c": float(tops.iloc[3:].sum()) if len(tops) > 3 else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- forward scoring of H-MMATTR-F1 (manual, after WKMMT's run)

F1_CUTOFF_H = 12.0
F1_FIRST = date(2026, 12, 18)
F1_N_WEEKENDS = 8


def cutoff_run(d: Path, cutoff_h: float = F1_CUTOFF_H) -> dict | None:
    """One WKMMT run dir (runs/<fri>/<sym>/): F0 net under Q_250_1m and the 'stop adding after cutoff_h hours, hold to T_e,
    cross the T_e touch + taker' net, both in USD at B's notional (divided by the price scale k)."""
    if not (d / "summary.json").is_file():
        return None
    spec = json.loads((d / "spec.json").read_text(encoding="utf-8"))
    summ = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    v = next((x for x in summ["variants"] if x["name"] == md.ENGINE), None)
    if v is None:
        return None
    k = float(spec.get("_meta", {}).get("p_scale", 1.0))
    fz = pd.read_csv(d / "fills.csv.gz")
    fz = fz[(fz.variant == md.ENGINE) & (fz.kind != "exit")]
    l1 = pd.read_csv(d / "l1m.csv.gz", usecols=["ts", "bid", "ask"])
    l1 = l1[l1.ts <= spec["end_ms"]].tail(1)
    if not len(l1):
        return None
    bid, ask = float(l1.bid.iloc[0]), float(l1.ask.iloc[0])
    m_te, hs = (bid + ask) / 2, (ask - bid) / 2
    e = fz[(fz.ts - spec["start_ms"]) / 3.6e6 < cutoff_h]
    g = float(np.sum(e.side * e.qty * (m_te - e.price)))
    inv = float(np.sum(e.side * e.qty))
    net_c = (g - abs(inv) * (hs + float(spec["taker_fee"]) * m_te)) / k
    return {"symbol": spec["symbol"], "net_F0": float(v["net"]) / k, "net_c": net_c, "lot_usd": spec["lot_qty"] * spec["p_ref"] / k}


def score_forward(fri: date) -> dict:
    """H-MMATTR-F1 weekend score on WKMMT's forward Q runs (runs/<fri>/<sym>/, the S2F symbols): mean paired difference."""
    from ai_trader.research import wkmmt_forward as wf
    syms = set(wf.s2f())
    rows = [r for s in sorted(syms) if (r := cutoff_run(md.WT / "runs" / fri.isoformat() / s)) is not None]
    df = pd.DataFrame(rows)
    out = {"fri": str(fri), "n": int(len(df)), "cutoff_h": F1_CUTOFF_H,
           "mean_diff": float((df.net_c - df.net_F0).mean()) if len(df) else None,
           "mean_c": float(df.net_c.mean()) if len(df) else None, "mean_F0": float(df.net_F0.mean()) if len(df) else None}
    (OUT / "fwd").mkdir(parents=True, exist_ok=True)
    (OUT / "fwd" / f"{fri.isoformat()}.json").write_text(json.dumps(_js(out), indent=1), encoding="utf-8")
    return out


def eval_forward() -> dict:
    fs = sorted((OUT / "fwd").glob("*.json"))
    sc = [json.loads(f.read_text(encoding="utf-8")) for f in fs]
    sc = [x for x in sc if date.fromisoformat(x["fri"]) >= F1_FIRST and x.get("mean_diff") is not None][:F1_N_WEEKENDS]
    m = nw([x["mean_diff"] for x in sc])
    verdict = "pending" if len(sc) < F1_N_WEEKENDS else (
        "supports" if m["mean"] > 0 and m["p_up"] < 0.05 else ("contradicts" if m["mean"] < 0 else "inconclusive"))
    return {"n_weekends": len(sc), **m, "verdict": verdict, "weekends": [x["fri"] for x in sc]}


# ---------------------------------------------------------------- 4. decomposition

def decomposition(sw: pd.DataFrame, top: list) -> pd.DataFrame:
    h = hist(sw)
    tr = h[h.traded].copy()
    tr["outcome"] = np.where(tr.net > 0, "winner", "loser")
    tr["wk_group"] = np.where(tr.fri.isin(top), "top3", np.where(tr.segment == SEGS[1], "rest_holdout", "in_sample"))
    out = []
    for key in ("outcome", "wk_group", "aclass", "pattern", "segment"):
        for v, g in tr.groupby(key):
            out.append({"by": key, "group": v, "n": len(g), "net": g.net.sum(), "edge_ref": g.edge_ref.sum(), "drift": g.drift.sum(),
                        "exit": g.exit.sum(), "edge_lv": g.edge_ref_lv.mean(), "drift_lv": g.drift_lv.mean(),
                        "exit_lv": g.exit_lv.mean(), "y_lv": g.y_lv.mean(), "edge_mid": g.edge_mid.sum()})
    # variance share: which component moves P&L across traded symbol-weekends
    v = tr[["y_lv", "edge_ref_lv", "drift_lv", "exit_lv"]]
    cov = {c: float(np.cov(v[c], v.y_lv)[0, 1] / v.y_lv.var()) for c in ("edge_ref_lv", "drift_lv", "exit_lv")}
    out.append({"by": "variance_share_of_y_lv", "group": "traded", "n": len(tr), **{f"vs_{k}": x for k, x in cov.items()}})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- 5. factor regressions

def _z(df: pd.DataFrame, cols: list, ref: pd.DataFrame | None = None) -> pd.DataFrame:
    ref = df if ref is None else ref
    out = df.copy()
    for c in cols:
        if c.startswith("c_") or c == "two_way":
            continue
        mu, sd = ref[c].mean(), ref[c].std()
        out[c] = (df[c] - mu) / sd if sd > 0 else 0.0
    return out


def ols2(df: pd.DataFrame, y: str, xs: list, cluster: str = "two_way") -> dict:
    d = df[[y, *xs, "fri", "symbol"]].dropna()
    xs = [c for c in xs if len(d) and d[c].astype(float).std() > 0]
    if len(d) < len(xs) + 20:
        return {"n": len(d)}
    X = sm.add_constant(d[xs].astype(float))
    gw = pd.factorize(d.fri)[0]
    gs = pd.factorize(d.symbol)[0]
    groups = np.column_stack([gw, gs]) if cluster == "two_way" else gw
    try:
        r = sm.OLS(d[y].astype(float), X).fit(cov_type="cluster", cov_kwds={"groups": groups})
    except Exception:  # noqa: BLE001  (two-way can fail on singular blocks; fall back to weekend clusters)
        r = sm.OLS(d[y].astype(float), X).fit(cov_type="cluster", cov_kwds={"groups": gw})
        cluster = "weekend(fallback)"
    return {"n": int(len(d)), "n_wk": int(d.fri.nunique()), "n_sym": int(d.symbol.nunique()), "r2": float(r.rsquared),
            "cluster": cluster, "coef": {k: float(v) for k, v in r.params.items()}, "t": {k: float(v) for k, v in r.tvalues.items()},
            "se": {k: float(v) for k, v in r.bse.items()}}


MODELS = {
    "C_sym": CON_SYM + CLASS_DUMMIES,
    "C_all": CON_SYM + CON_WK + CLASS_DUMMIES,
    "P_sym": PRE_SYM + CLASS_DUMMIES,
    "P_all": PRE_SYM + PRE_WK + CLASS_DUMMIES,
}


def winsor(s: pd.Series, q: float = 0.01) -> pd.Series:
    lo, hi = s.quantile(q), s.quantile(1 - q)
    return s.clip(lo, hi)


def regressions(sw: pd.DataFrame) -> dict:
    h = hist(sw).copy()
    h["y"] = winsor(h.y_lv)
    out = {}
    allx = sorted({c for v in MODELS.values() for c in v})
    hz = _z(h, allx)
    for name, xs in MODELS.items():
        for sub, d in (("all", hz), ("traded", hz[hz.traded])):
            for seg in ("pooled", *SEGS):
                dd = d if seg == "pooled" else d[d.segment == seg]
                out[f"{name}|{sub}|{seg}"] = ols2(dd, "y", xs)
    # robustness: raw (non-winsorised) y, and the bars engine's P&L in level units
    h["y_raw"] = h.y_lv
    h["y_B"] = winsor(h.net_B / (h.lot_usd * h.L))
    hz = _z(h, allx)
    for name in ("C_all", "P_all"):
        out[f"{name}|all|pooled|raw_y"] = ols2(hz, "y_raw", MODELS[name])
        out[f"{name}|all|pooled|bars_B"] = ols2(hz, "y_B", MODELS[name])
        out[f"{name}|all|pooled|wk_cluster"] = ols2(hz, "y", MODELS[name], cluster="weekend")
    return out


def coef_table(reg: dict, model: str, sub: str = "all") -> pd.DataFrame:
    rows = []
    for seg in ("pooled", *SEGS):
        r = reg.get(f"{model}|{sub}|{seg}", {})
        for k, v in r.get("coef", {}).items():
            if k == "const":
                continue
            rows.append({"model": model, "sub": sub, "segment": seg, "factor": k,
                         "timing": "class" if k.startswith("c_") else ("pre" if k in PRE_SYM + PRE_WK else "con"),
                         "coef": v, "t": r["t"][k], "r2": r["r2"], "n": r["n"]})
    return pd.DataFrame(rows)


def _tercile_spread(d: pd.DataFrame, col: str, sign: float, ycol: str = "y_lv") -> pd.Series:
    """Per weekend: mean ycol in the top cross-sectional tercile of sign*col minus the bottom tercile."""
    out = {}
    for fri, g in d.dropna(subset=[col]).groupby("fri"):
        if len(g) < 9:
            continue
        x = sign * g[col]
        lo, hi = x.quantile(1 / 3), x.quantile(2 / 3)
        a, b = g[x >= hi][ycol].mean(), g[x <= lo][ycol].mean()
        out[fri] = a - b
    return pd.Series(out).sort_index()


def predetermined_oos(sw: pd.DataFrame) -> dict:
    """In-sample -> holdout only. For each predetermined symbol-level factor: sign from the llm_in_sample univariate slope
    (weekend-clustered); holdout per-weekend top-minus-bottom tercile spread of y_lv, NW t, one-sided; Holm over factors.
    Then the multivariate P_sym model and a depth-2 tree / small GBM fitted in-sample, scored on the holdout."""
    h = hist(sw).copy()
    h["y"] = winsor(h.y_lv)
    is_, ho = h[h.segment == SEGS[0]], h[h.segment == SEGS[1]]
    uni = {}
    for c in PRE_SYM:
        r = ols2(_z(is_, [c]), "y", [c], cluster="weekend")
        if "coef" not in r:
            continue
        sgn = float(np.sign(r["coef"][c])) or 1.0
        sp = _tercile_spread(ho, c, sgn)
        sp_usd = _tercile_spread(ho, c, sgn, "net")
        m = nw(sp.values)
        uni[c] = {"is_coef": r["coef"][c], "is_t": r["t"][c], "sign": sgn, "ho_spread_lv": m["mean"], "ho_t": m["t"],
                  "ho_p_one": m["p_up"], "ho_n_wk": m["n"], "ho_spread_usd": float(sp_usd.mean()),
                  "pooled_ho_slope_t": ols2(_z(ho, [c]), "y", [c])["t"].get(c, np.nan) if len(ho) else np.nan}
    hp = ws.holm({k: v["ho_p_one"] for k, v in uni.items()})
    for k in uni:
        uni[k]["holm"] = hp.get(k, np.nan)
    # weekend-level predetermined factors: rank correlation with the weekend's book P&L
    wk = h.groupby("fri").agg(seg=("segment", "first"), y=("y_lv", "mean"), net=("net", "sum"),
                              **{c: (c, "first") for c in PRE_WK})
    wl = {}
    for c in PRE_WK:
        a, b = wk[wk.seg == SEGS[0]], wk[wk.seg == SEGS[1]]
        wl[c] = {"rho_is": float(a[c].rank().corr(a.y.rank())), "rho_ho": float(b[c].rank().corr(b.y.rank())),
                 "n_is": int(a[c].notna().sum()), "n_ho": int(b[c].notna().sum())}
    # multivariate P_sym fitted in-sample
    xs = PRE_SYM + CLASS_DUMMIES
    d_is = is_.dropna(subset=PRE_SYM)
    zs = _z(d_is, xs)
    keep = [c for c in xs if zs[c].std() > 0]
    fit = sm.OLS(zs.y.astype(float), sm.add_constant(zs[keep].astype(float))).fit()
    d_ho = ho.dropna(subset=PRE_SYM).copy()
    zh = _z(d_ho, xs, ref=d_is)
    d_ho["pred_lin"] = fit.predict(sm.add_constant(zh[keep].astype(float), has_constant="add"))
    res = {"univariate": uni, "weekend_level": wl, "multi": {}}
    for name, col in (("linear_P_sym", "pred_lin"),):
        res["multi"][name] = _score_pred(d_ho, col)
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.tree import DecisionTreeRegressor
        tr = DecisionTreeRegressor(max_depth=2, min_samples_leaf=30, random_state=0).fit(d_is[keep].astype(float), d_is.y)
        d_ho["pred_tree"] = tr.predict(d_ho[keep].astype(float))
        res["multi"]["tree_d2"] = _score_pred(d_ho, "pred_tree")
        res["multi"]["tree_d2"]["splits"] = [keep[i] for i in tr.tree_.feature if i >= 0]
        cst = [0] * len(keep)   # monotone constraints left free (no prior signs registered)
        gb = HistGradientBoostingRegressor(max_depth=2, max_iter=60, learning_rate=0.05, min_samples_leaf=30,
                                           monotonic_cst=cst, random_state=0).fit(d_is[keep].astype(float), d_is.y)
        d_ho["pred_gbm"] = gb.predict(d_ho[keep].astype(float))
        res["multi"]["gbm_d2"] = _score_pred(d_ho, "pred_gbm")
    except Exception as e:  # noqa: BLE001
        res["multi"]["ml_error"] = repr(e)
    res["multi"]["n_is"] = int(len(d_is))
    res["multi"]["n_ho"] = int(len(d_ho))
    res["multi"]["is_r2"] = float(fit.rsquared)
    return res


def _score_pred(d: pd.DataFrame, col: str) -> dict:
    sp = _tercile_spread(d, col, 1.0)
    top_usd = {}
    for fri, g in d.groupby("fri"):
        if len(g) >= 9:
            top_usd[fri] = g[g[col] >= g[col].quantile(2 / 3)].net.mean() - g.net.mean()
    m = nw(sp.values)
    mu = nw(np.array(list(top_usd.values())))
    return {"ho_spread_lv": m["mean"], "ho_t": m["t"], "ho_p_one": m["p_up"], "n_wk": m["n"],
            "top_minus_all_usd": mu["mean"], "top_minus_all_t": mu["t"],
            "rank_ic": float(d[col].rank().corr(d.y_lv.rank()))}


# ---------------------------------------------------------------- examples

def pick_examples(sw: pd.DataFrame, top: list) -> list[tuple]:
    h = hist(sw)
    t3 = h[h.fri.isin(top)]
    ex = []
    for pat, asc in (("two_way", False), ("one_way_reverted", False)):
        g = t3[t3.pattern == pat].sort_values("net", ascending=asc)
        if len(g):
            ex.append((g.fri.iloc[0], g.symbol.iloc[0], pat))
    g = h[(h.pattern == "one_way_ran") & (h.segment == SEGS[1])].sort_values("net")
    if len(g):
        ex.append((g.fri.iloc[0], g.symbol.iloc[0], "one_way_ran"))
    g = h[(h.pattern == "one_way_reverted") & (~h.fri.isin(top)) & (h.segment == SEGS[1])].sort_values("net", ascending=False)
    if len(g):
        ex.append((g.fri.iloc[0], g.symbol.iloc[0], "one_way_reverted (ordinary weekend)"))
    return ex


def example_paths(ex: list[tuple]) -> pd.DataFrame:
    out = []
    for fri, sym, pat in ex:
        d = md.WT / "runs" / fri.isoformat() / sym
        spec = json.loads((d / "spec.json").read_text(encoding="utf-8"))
        summ = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        v = next(x for x in summ["variants"] if x["name"] == md.ENGINE)
        l1 = pd.read_csv(d / "l1m.csv.gz")
        l1 = l1[(l1.ts >= spec["start_ms"]) & (l1.ts <= spec["end_ms"])]
        fz = pd.read_csv(d / "fills.csv.gz")
        fz = fz[fz.variant == md.ENGINE]
        p_ref = spec["p_ref"]
        lv = md.D_LEVEL * spec["sigma"]
        base = {"fri": fri, "symbol": sym, "pattern": pat, "p_ref": p_ref, "s1": p_ref * np.exp(lv), "b1": p_ref * np.exp(-lv),
                "net": v["net"] / float(spec.get("_meta", {}).get("p_scale", 1.0))}
        for r in l1.itertuples(index=False):
            out.append({**base, "kind": "mid", "h": (r.ts - spec["start_ms"]) / 3.6e6, "price": (r.bid + r.ask) / 2, "side": 0})
        for r in fz.itertuples(index=False):
            out.append({**base, "kind": r.kind, "h": (r.ts - spec["start_ms"]) / 3.6e6, "price": r.price, "side": r.side})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- run

def run() -> dict:
    TAB.mkdir(parents=True, exist_ok=True)
    sw, fl = md.load()
    sw = prep(sw)
    h = hist(sw)
    w = per_weekend(sw)
    hw = w[w.segment.isin(SEGS)]
    top = sorted(hw[hw.segment == SEGS[1]].nlargest(3, "net_Q").fri.tolist())
    top_all = sorted(hw.nlargest(3, "net_Q").fri.tolist())
    pa = per_asset(sw, fl, top)
    pc = per_class(sw)
    wf = weekend_features(sw)
    ct = compare_top(wf, w, top)
    pt = pattern_table(sw, top)
    rt = reversion_timing(fl, sw, top)
    dc = decomposition(sw, top)
    reg = regressions(sw)
    oos = predetermined_oos(sw)
    ftime = fill_timing(fl.merge(sw[["fri", "symbol"]], on=["fri", "symbol"]), top)
    cut = cutoff_counterfactual(sw, fl)
    ex = pick_examples(sw, top)
    exp = example_paths(ex)
    exp.to_parquet(OUT / "examples.parquet", index=False)
    heat = h.pivot_table(index="symbol", columns="fri", values="net", aggfunc="sum")
    heat.columns = [str(c) for c in heat.columns]
    heat.to_csv(TAB / "heat_symbol_weekend.csv")
    top_contrib = (h[h.fri.isin(top)].groupby(["fri", "symbol"]).agg(net=("net", "sum"), pattern=("pattern", "first"),
                                                                       aclass=("aclass", "first"))
                   .reset_index().sort_values(["fri", "net"], ascending=[True, False]))
    top_contrib = top_contrib.groupby("fri").head(10)
    conc = {seg: concentration(d.groupby("symbol").net.sum()) for seg, d in (("all37", h), *[(s, h[h.segment == s]) for s in SEGS])}
    conc["all37_per_active_wk"] = concentration(h.groupby("symbol").net.mean())
    conc["all37_bars_B"] = concentration(h.groupby("symbol").net_B.sum())
    conc["all37_ex_top3"] = concentration(h[~h.fri.isin(top)].groupby("symbol").net.sum())
    cnull = concentration_null(h)
    pers = persistence(h)
    boots = bootstraps(w)
    tk = {"all37": topk_share(hw), "holdout": topk_share(hw[hw.segment == SEGS[1]]), "in_sample": topk_share(hw[hw.segment == SEGS[0]]),
          "holdout_B": topk_share(hw[hw.segment == SEGS[1]], "net_B"), "holdout_cap": topk_share(hw[hw.segment == SEGS[1]], "net_cap")}
    # symbol-level multiple testing: how many symbols look 'significant' vs chance
    tt = pa.t_wk.dropna()
    nsig = {"n_sym": int(len(tt)), "t_gt2": int((tt > 2).sum()), "t_lt_m2": int((tt < -2).sum()),
            "expected_each_side_at_null": float(len(tt) * 0.025 * 1.0)}
    n_tests = {"regression_coefs": int(sum(len(r.get("coef", {})) - 1 for r in reg.values() if "coef" in r)),
               "univariate_oos_factors": len(oos["univariate"]), "multivariate_oos_models": 3,
               "weekend_feature_comparisons": len(ct), "weekend_level_rank_corrs": 2 * len(PRE_WK),
               "symbol_t_stats": int(len(tt)), "fill_timing_bins": len(TIME_BINS) - 1, "cutoff_variants": len(CUTOFFS_H) - 1}
    fwd = sw[sw.segment == "forward"]
    ev = {
        "meta": {"engine": md.ENGINE, "level": "32 sigma_W", "segments": SEGS, "top3_holdout": top, "top3_all": top_all,
                 "n_sym_wk_hist": int(len(h)), "n_symbols": int(h.symbol.nunique()), "n_weekends": int(h.fri.nunique()),
                 "built": pd.Timestamp.utcnow().isoformat(timespec="seconds"),
                 "note": "EXPLORATORY one-off attribution; Q primary, B and the U97 capped book as robustness"},
        "totals": {"Q": h.net.sum(), "B": h.net_B.sum(), "cap": h.net_cap.sum(),
                   "Q_by_seg": h.groupby("segment").net.sum().to_dict(), "B_by_seg": h.groupby("segment").net_B.sum().to_dict(),
                   "cap_by_seg": h.groupby("segment").net_cap.sum().to_dict(),
                   "edge_ref": h.edge_ref.sum(), "drift": h.drift.sum(), "exit": h.exit.sum(),
                   "fwd_Q": fwd.net.sum(), "fwd_B": fwd.net_B.sum(), "fwd_n": int(len(fwd))},
        "concentration_assets": conc, "concentration_null": cnull, "persistence": pers, "symbol_significance": nsig,
        "topk_weekends": tk, "bootstrap": boots,
        "patterns": pt.to_dict(orient="records"), "reversion_timing": rt.to_dict(orient="records"),
        "decomposition": dc.to_dict(orient="records"), "regressions": reg, "predetermined_oos": oos,
        "fill_timing": ftime.to_dict(orient="records"), "cutoff": cut.to_dict(orient="records"),
        "early_vs_late_6h": early_vs_late(fl),
        "examples": [list(map(str, e)) for e in ex], "multiple_testing": n_tests,
    }
    (OUT / "eval.json").write_text(json.dumps(_js(ev), indent=1), encoding="utf-8")
    pa.reset_index().to_csv(TAB / "per_asset.csv", index=False)
    pc.to_csv(TAB / "per_class.csv", index=False)
    w.to_csv(TAB / "per_weekend.csv", index=False)
    wf.to_csv(TAB / "weekend_features.csv", index=False)
    ct.to_csv(TAB / "top3_vs_rest.csv", index=False)
    pt.to_csv(TAB / "patterns.csv", index=False)
    dc.to_csv(TAB / "decomposition.csv", index=False)
    ftime.to_csv(TAB / "fill_timing.csv", index=False)
    cut.to_csv(TAB / "cutoff.csv", index=False)
    top_contrib.to_csv(TAB / "top3_contributors.csv", index=False)
    pd.concat([coef_table(reg, m, s) for m in MODELS for s in ("all", "traded")]).to_csv(TAB / "coefficients.csv", index=False)
    # chartable summaries
    pa_rows = pa.reset_index()[["symbol", "aclass", "sector", "first_wk", "n_wk", "n_is", "n_ho", "net_Q", "net_B", "net_cap",
                                "net_is", "net_ho", "net_top3", "net_ex_top3", "per_wk", "y_lv_mean", "t_wk", "fills",
                                "two_way_wk", "edge_ref", "drift", "exit", "fill_edge_ref_bp", "fill_edge_mid_bp", "mk1", "mk15",
                                "mk60", "exit_bp_per_lot", "net_fwd"]]
    wk_rows = w.merge(wf.drop(columns=["segment"]), on="fri", how="left")
    meta_a = {"title": "R* F0 P&L per asset (USD, one minimum lot, Q_250_1m primary)", "unit": "USD", "engine": md.ENGINE,
              "weekends": "2026-03-27 .. 2026-12-04 (+ forward 12-11 in net_fwd)", "top3_holdout": top,
              "columns": {"net_Q": "queue engine total", "net_B": "single-symbol bars", "net_cap": "WKMMR U97 capped bar book",
                          "per_wk": "mean per active weekend", "y_lv_mean": "mean P&L in level units (32 sigma_W x lot)",
                          "edge_ref/drift/exit": "decomposition, sums to net_Q"}}
    meta_w = {"title": "R* F0 P&L per weekend with weekend features", "unit": "USD", "engine": md.ENGINE, "top3_holdout": top}
    (OUT / "per_asset.json").write_text(json.dumps(_js({"rows": _rows(pa_rows), "meta": meta_a}), indent=0), encoding="utf-8")
    (OUT / "per_weekend.json").write_text(json.dumps(_js({"rows": _rows(wk_rows), "meta": meta_w}), indent=0), encoding="utf-8")
    summ = {"rows": {"per_asset": _rows(pa_rows), "per_weekend": _rows(wk_rows), "per_class": _rows(pc)},
            "meta": {"per_asset": meta_a, "per_weekend": meta_w, "totals": _js(ev["totals"]), "top3_holdout": top,
                     "report": "research/reports/mmattr_2026-12-16.md"}}
    (OUT / "summary.json").write_text(json.dumps(_js(summ), indent=0), encoding="utf-8")
    return {"Q": float(h.net.sum()), "top3": [str(x) for x in top], "examples": ev["examples"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "fwd", "fwd-eval"])
    ap.add_argument("--fri", type=date.fromisoformat)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        print(json.dumps(run(), indent=1, default=str), flush=True)
    elif a.cmd == "fwd":
        print(json.dumps(score_forward(a.fri), indent=1), flush=True)
    else:
        print(json.dumps(_js(eval_forward()), indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
