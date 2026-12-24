"""INTAKE1 analysis: statistics, verdicts (block rule in research/hypotheses_pending/INTAKE1.yaml) and result rows.

    python -m ai_trader.research.intake1.analyse [x4 x6 x3 others marginal]   -> data/research/intake1/res/*.json
    python -m ai_trader.research.intake1.analyse record                      -> data/research/intake1/rows.jsonl
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import scipy.stats as st

from ai_trader.research.bookx.book import _sb_index, sharpe
from ai_trader.research.intake1 import common as K

ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT / "data" / "research" / "intake1"
RES = BASE / "res"
N_TOTAL = K.N_PRIOR + 256


def js(o):
    if isinstance(o, dict):
        return {str(k): js(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [js(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp, datetime)):
        return str(o)
    return o


def save(name, obj):
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"{name}.json").write_text(json.dumps(js(obj), indent=1))


def per_year(s: pd.Series, ppy: int) -> dict:
    s = s.dropna()
    return {str(y): {"mean": float(g.mean()), "sharpe": sharpe(g.to_numpy(), ppy), "n": int(len(g))} for y, g in s.groupby(s.index.year)}


def sr_var(cells: dict[str, pd.Series]) -> float:
    v = [x.dropna().mean() / x.dropna().std() for x in cells.values() if x.dropna().std() > 0]
    return float(np.var(v)) if len(v) > 2 else None


def boot_sharpe_diff(a: pd.Series, b: pd.Series, ppy: int, reps=2000, seed=20261224) -> dict:
    x = pd.concat([a, b], axis=1).dropna().to_numpy()
    rng = np.random.default_rng(seed)
    obs = sharpe(x[:, 0], ppy) - sharpe(x[:, 1], ppy)
    d = np.array([sharpe(x[ix, 0], ppy) - sharpe(x[ix, 1], ppy) for ix in (_sb_index(len(x), 20.0, rng) for _ in range(reps))])
    return {"diff": obs, "p_le0": float((d <= 0).mean()), "p_ge0": float((d >= 0).mean()), "n": int(len(x))}


# ====================================================================== X4
def x4_load(tier: str) -> pd.DataFrame:
    d = pl.read_parquet(BASE / "x4" / "daily" / f"{tier}.parquet").to_pandas()
    d["date"] = pd.to_datetime(d["date"])
    return d.pivot(index="date", columns="variant", values="R")


def payoff(tr: pd.DataFrame) -> dict:
    if not len(tr):
        return {}
    r = tr["R"].to_numpy()
    tot = r.sum()
    top = np.sort(r)[::-1][: max(1, len(r) // 10)].sum()
    return {"trades": int(len(r)), "hit": float((r > 0).mean()), "stopped": float(tr["stopped"].mean()), "mean_R": float(r.mean()),
            "gross_R": float(tr["gross_R"].mean()), "top10_share_of_total": float(top / tot) if tot != 0 else None,
            "long_mean": float(tr.loc[tr.side > 0, "R"].mean()), "short_mean": float(tr.loc[tr.side < 0, "R"].mean())}


def analyse_x4() -> dict:
    M1 = ["N1", "S1", "G1", "O1"]
    E5 = [f"E5_{s}" for s in ("QQQ", "IWM", "GLD", "USO", "DIA", "IVV")]
    E1 = [f"E1h_{s}" for s in ("QQQ", "IWM", "GLD", "USO", "DIA", "IVV")]
    CR = [f"CUS_{s}" for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT", "ADAUSDT", "LINKUSDT")]
    P = {t: x4_load(t) for t in M1 + E5 + E1 + CR}
    prim = "n5_x0.4"
    out = {}

    def book(tiers, var):
        return pd.concat({t: P[t][var] for t in tiers if var in P[t]}, axis=1).mean(axis=1)

    # H-IN1-01
    b_all = book(M1 + E5, prim)
    b_m1 = book(M1, prim)
    b_e5 = book(E5, prim)
    s01 = K.by_seg(b_all, 252)
    out["H-IN1-01"] = {"stats": s01, "verdict": K.verdict_3a(s01), "tier3a": K.tier3a(s01), "m1_book": K.by_seg(b_m1, 252),
                       "e5_book_HO": K.stats(b_e5.dropna(), 252), "per_year_m1": per_year(b_m1, 252),
                       "gross_m1": K.by_seg(book(M1, "gross"), 252), "cost2x_m1": K.by_seg(book(M1, "cost2x"), 252),
                       "dsr_N_total": K.dsr(K.seg_split(b_m1)[0], N_TOTAL, 252),
                       "dsr_within": K.dsr(K.seg_split(b_m1)[0], 12, 252, sr_var({c: book(M1, c) for c in [f"n{n}_x{x}" for n in (3, 5, 7, 10) for x in (0.3, 0.4, 0.5)]}))}
    tr = pd.concat([pl.read_parquet(BASE / "x4" / "trades" / f"{t}.parquet").to_pandas() for t in M1])
    tr["date"] = pd.to_datetime(tr["date"])
    out["H-IN1-01"]["payoff_m1"] = payoff(tr[tr.date < K.CUT])
    out["H-IN1-01"]["book_info_r0_0.33pct"] = {"ann_ret_pct": float(b_m1.mean() * 252 * 0.33 * len(M1)), "note": "sum over markets at 0.33 % risk each (author's sizing), IS"}
    # H-IN1-02
    per = {}
    n_pass = 0
    for t in M1 + E5:
        s = K.by_seg(P[t][prim], 252)
        per[t] = {"stats": s, "tier3a": K.tier3a(s), "verdict": K.verdict_3a(s)}
        if t in M1 and K.tier3a(s):
            n_pass += 1
    pb = float(1 - st.binom.cdf(n_pass - 1, 4, 0.15)) if n_pass else 1.0
    out["H-IN1-02"] = {"per_market": per, "m1_3a_passes": n_pass, "binom_p": pb,
                       "verdict": ("supports" if pb < 0.15 else "inconclusive", "inconclusive")}
    # H-IN1-03
    cells = {f"n{n}_x{x}": book(M1, f"n{n}_x{x}") for n in (3, 5, 7, 10) for x in (0.3, 0.4, 0.5)}
    nb = K.neighbourhood(cells, 252)
    v3 = "supports" if nb["pass"] else ("contradicts" if nb["share_pos"] <= 0.5 else "inconclusive")
    nb_avg_ho = nb["avg"]["HO"]
    out["H-IN1-03"] = {"neighbourhood": nb, "verdict": (v3, "inconclusive")}
    # H-IN1-04: random-entry null, averaged across markets by day (IS)
    nul = {}
    for t in M1:
        a = np.load(BASE / "x4" / "null" / f"{t}.npy")
        nul[t] = pd.DataFrame(a.T, index=P[t].index)
    draws = next(iter(nul.values())).shape[1]
    nb_means = []
    for j in range(draws):
        bj = pd.concat({t: nul[t][j] for t in M1}, axis=1).mean(axis=1)
        nb_means.append(K.seg_split(bj)[0].mean())
    obs = K.seg_split(b_m1)[0].mean()
    p4 = float(np.mean(np.array(nb_means) >= obs))
    out["H-IN1-04"] = {"obs_IS_mean": obs, "null_mean": float(np.mean(nb_means)), "null_p95": float(np.quantile(nb_means, 0.95)),
                       "p": p4, "per_market_p": {t: float(np.mean(nul[t].loc[nul[t].index < K.CUT].mean(axis=0).to_numpy() >= P[t][prim][P[t].index < K.CUT].mean())) for t in M1},
                       "verdict": ("supports" if p4 < 0.10 else "contradicts" if p4 > 0.5 else "inconclusive", "inconclusive")}
    # H-IN1-05: filters
    f5 = {}
    for f in ("F1", "F2"):
        kept_days = {t: set(P[t].index[(P[t][f"filt_{f}"] != 0)]) for t in M1}
        # a filtered day with trades has R != 0 almost surely; use the n column for exactness
        dn = {t: pl.read_parquet(BASE / "x4" / "daily" / f"{t}.parquet").filter(pl.col("variant") == f"filt_{f}").to_pandas() for t in M1}
        kept_days = {t: set(pd.to_datetime(dn[t].loc[dn[t]["n"] > 0, "date"])) for t in M1}
        tri = tr[tr.date < K.CUT].copy()
        tri["kept"] = [d in kept_days[t] for d, t in zip(tri["date"], tri["tier"], strict=True)]
        k_, r_ = tri.loc[tri.kept, "R"], tri.loc[~tri.kept, "R"]
        w = st.ttest_ind(k_, r_, equal_var=False) if len(k_) > 2 and len(r_) > 2 else None
        diff = float(k_.mean() - r_.mean()) if w is not None else float("nan")
        p_one = float(w.pvalue / 2 if diff > 0 else 1 - w.pvalue / 2) if w is not None else float("nan")
        fb = K.by_seg(book(M1, f"filt_{f}"), 252)
        ok = diff > 0 and p_one < 0.15 and K.tier3a({"IS": fb["IS"], "HO": {}})
        neg = diff < 0 and (1 - p_one) < 0.05
        f5[f] = {"kept_n": int(len(k_)), "removed_n": int(len(r_)), "kept_mean": float(k_.mean()), "removed_mean": float(r_.mean()),
                 "diff": diff, "p_one": p_one, "filtered_book": fb, "e5_filtered_HO": K.stats(book(E5, f"filt_{f}").dropna(), 252),
                 "verdict": ("supports" if ok else "contradicts" if neg else "inconclusive", "inconclusive")}
    out["H-IN1-05"] = f5
    # H-IN1-06 crypto CUS
    bc = book(CR[:2], prim)
    b8 = book(CR, prim)
    s6 = K.by_seg(bc, 252)
    nulc = {}
    for t in CR[:2]:
        a = np.load(BASE / "x4" / "null" / f"{t}.npy")
        dfn = pd.DataFrame(a.T, index=P[t].index)
        nulc[t] = float(np.mean(dfn.loc[dfn.index < K.CUT].mean(axis=0).to_numpy() >= P[t][prim][P[t].index < K.CUT].mean()))
    out["H-IN1-06"] = {"stats": s6, "verdict": K.verdict_3a(s6), "tier3a": K.tier3a(s6), "pool8": K.by_seg(b8, 252),
                       "gross_btceth": K.by_seg(book(CR[:2], "gross"), 252), "null_p": nulc,
                       "per_coin": {t: K.by_seg(P[t][prim], 252) for t in CR},
                       "neighbourhood_btceth": K.neighbourhood({c: book(CR[:2], c) for c in cells}, 252)}
    # descriptive 1h tiers
    out["D-IN1-1h"] = {t: {"worst": K.by_seg(P[t][prim], 252), "ohlc": K.by_seg(P[t]["ohlc"], 252)} for t in E1}
    out["D-IN1-1h"]["book"] = {"worst": K.by_seg(book(E1, prim), 252), "ohlc": K.by_seg(book(E1, "ohlc"), 252)}
    out["_streams"] = {"x4_m1_primary": b_m1, "x4_all_primary": b_all, "x4_crypto_btceth": bc}
    return out


# ====================================================================== X6
X6C = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT", "ADAUSDT", "LINKUSDT"]
X6F = ["NAS100", "SPX500", "XAUUSD", "USOIL.F", "UKBRENT.F", "EURUSD", "USDJPY", "EURJPY", "AUDUSD"]


def x6_trades(mkts) -> pd.DataFrame:
    return pd.concat([pl.read_parquet(BASE / "x6" / "trades" / f"{m}.parquet").to_pandas() for m in mkts], ignore_index=True)


def x6_book(tr: pd.DataFrame, k: float, hold: int, col: str, calendar: bool) -> pd.Series:
    t = tr[(tr.k == k) & (tr.hold == hold)].copy()
    t["date"] = pd.to_datetime(t["exit_ms"], unit="ms").dt.normalize()
    per = t.groupby(["date", "mkt"])[col].sum().unstack("mkt")
    # markets with data on a date but no exit contribute 0: approximate 'available' by each market's first..last exit
    rng = pd.date_range(per.index.min(), per.index.max(), freq="D")
    per = per.reindex(rng)
    for m in per.columns:
        f, l = per[m].first_valid_index(), per[m].last_valid_index()
        per.loc[f:l, m] = per.loc[f:l, m].fillna(0.0)
    b = per.mean(axis=1)
    if not calendar:
        b = b[per.notna().any(axis=1) & (b != 0) | (per.fillna(0).abs().sum(axis=1) > 0)]
        b = b[b.index.dayofweek < 5]
    return b.dropna()


def analyse_x6() -> dict:
    out = {}
    groups = {"crypto": (x6_trades(X6C), True, 365), "cfd": (x6_trades(X6F), False, 252)}
    meta = json.loads((BASE / "x6" / "meta.json").read_text())
    out["meta"] = meta
    streams = {}
    for g, (tr, cal, ppy) in groups.items():
        gb = x6_book(tr, 1.0, 60, "gross_R", cal)
        nb = x6_book(tr, 1.0, 60, "net_R", cal)
        streams[f"x6_{g}_net"] = nb
        sg, sn = K.by_seg(gb, ppy), K.by_seg(nb, ppy)
        hid_g, hid_n = ("H-IN1-07", "H-IN1-08") if g == "crypto" else ("H-IN1-09", "H-IN1-10")
        t1 = tr[(tr.k == 1.0) & (tr.hold == 60)]
        t1is = t1[pd.to_datetime(t1.exit_ms, unit="ms") < K.CUT]
        per_mkt = {m: {"trades_IS": int((t1is.mkt == m).sum()), "gross_R": float(t1is.loc[t1is.mkt == m, "gross_R"].mean()),
                       "net_R": float(t1is.loc[t1is.mkt == m, "net_R"].mean()), "cost_R": float(t1is.loc[t1is.mkt == m, "cost_R"].mean()),
                       "gross_t": float(st.ttest_1samp(t1is.loc[t1is.mkt == m, "gross_R"], 0).statistic) if (t1is.mkt == m).sum() > 5 else None}
                   for m in t1.mkt.unique()}
        trade_lvl = {"IS_trades": int(len(t1is)), "gross_R_mean": float(t1is.gross_R.mean()), "net_R_mean": float(t1is.net_R.mean()),
                     "cost_R_mean": float(t1is.cost_R.mean()), "long_gross": float(t1is.loc[t1is.side > 0, "gross_R"].mean()),
                     "short_gross": float(t1is.loc[t1is.side < 0, "gross_R"].mean())}
        out[hid_g] = {"stats": sg, "verdict": K.verdict_3a(sg), "per_market": per_mkt, "trade_level": trade_lvl,
                      "per_year": per_year(gb, ppy)}
        out[hid_n] = {"stats": sn, "verdict": K.verdict_3a(sn), "tier3a": K.tier3a(sn), "per_year": per_year(nb, ppy),
                      "dsr_N_total": K.dsr(K.seg_split(nb)[0], N_TOTAL, ppy)}
        # hold curve
        hc = {h: {"gross": K.by_seg(x6_book(tr, 1.0, h, "gross_R", cal), ppy)["IS"], "net": K.by_seg(x6_book(tr, 1.0, h, "net_R", cal), ppy)["IS"]}
              for h in (30, 60, 120, 300, 600, 1440, 2880)}
        g2 = x6_book(tr, 1.0, 2880, "gross_R", cal)
        a, b, c = K.seg_split(gb)[0], K.seg_split(x6_book(tr, 1.0, 600, "gross_R", cal))[0], K.seg_split(g2)[0]
        d1 = boot_sharpe_diff(a, c, ppy)
        d2 = boot_sharpe_diff(b, c, ppy)
        sup = d1["diff"] > 0 and d1["p_le0"] < 0.15 and d2["diff"] > 0 and d2["p_le0"] < 0.15
        con = d1["diff"] < 0 and d1["p_ge0"] < 0.05 and d2["diff"] < 0 and d2["p_ge0"] < 0.05
        out.setdefault("H-IN1-11", {})[g] = {"hold_curve_IS": hc, "1h_minus_2d": d1, "10h_minus_2d": d2,
                                             "verdict": "supports" if sup else "contradicts" if con else "inconclusive"}
        cells = {f"k{k}_h{h}": x6_book(tr, k, h, "net_R", cal) for k in (0.75, 1.0, 1.25, 1.5) for h in (30, 60, 120, 300, 600)}
        nbh = K.neighbourhood(cells, ppy)
        out.setdefault("H-IN1-12", {})[g] = nbh
        gcells = {f"k{k}_h{h}": x6_book(tr, k, h, "gross_R", cal) for k in (0.75, 1.0, 1.25, 1.5) for h in (30, 60, 120, 300, 600)}
        out["H-IN1-12"][g + "_gross_info"] = {"share_pos": K.neighbourhood(gcells, ppy)["share_pos"]}
        # null
        nl = json.loads((BASE / "x6" / "null" / "BTCUSDT.json").read_text()) if g == "crypto" else None
        res = {}
        for h in (60, 600, 2880):
            obs_t = tr[(tr.k == 1.0) & (tr.hold == h)]
            obs = float(obs_t.gross_R.mean())
            # trade-weighted pooled null mean across markets
            nulls = []
            for m in (X6C if g == "crypto" else X6F):
                f = BASE / "x6" / "null" / f"{m}.json"
                for r in json.loads(f.read_text()):
                    if r["hold"] == h:
                        nulls.append((int((obs_t.mkt == m).sum()), np.array(r["null_gross_mean"])))
            wsum = sum(w for w, _ in nulls)
            pooled = sum(w * a for w, a in nulls) / max(1, wsum)
            res[h] = {"obs_gross_mean": obs, "null_mean": float(np.mean(pooled)), "p": float(np.mean(pooled >= obs))}
        out.setdefault("H-IN1-13", {})[g] = res
    for hid in ("H-IN1-11",):
        vs = [out[hid][g]["verdict"] for g in ("crypto", "cfd")]
        out[hid]["verdict"] = ("supports" if "supports" in vs else "contradicts" if all(v == "contradicts" for v in vs) else "inconclusive", "inconclusive")
    nbv = [out["H-IN1-12"][g] for g in ("crypto", "cfd")]
    out["H-IN1-12"]["verdict"] = ("supports" if any(n["pass"] for n in nbv) else "contradicts" if all(n["share_pos"] <= 0.5 for n in nbv) else "inconclusive",
                                  "inconclusive")
    ps = [out["H-IN1-13"][g][60]["p"] for g in ("crypto", "cfd")]
    out["H-IN1-13"]["verdict"] = ("supports" if min(ps) < 0.10 else "contradicts" if all(p > 0.5 for p in ps) else "inconclusive", "inconclusive")
    out["_streams"] = streams
    return out


# ====================================================================== X3
def analyse_x3() -> dict:
    S = pd.read_parquet(BASE / "x3" / "streams.parquet")
    S.index = pd.to_datetime(S.index)
    meta = json.loads((BASE / "x3" / "meta.json").read_text())
    out = {}
    p = S["L126_N5_F200"]
    s14 = K.by_seg(p, 252)
    ex = p.dropna()
    eq = (1 + ex).cumprod()
    out["H-IN1-14"] = {"stats": s14, "verdict": K.verdict_3a(s14), "tier3a": K.tier3a(s14), "per_year": per_year(p, 252),
                       "cagr_excess": float(eq.iloc[-1] ** (252 / len(ex)) - 1), "max_dd": float((eq / eq.cummax() - 1).min()),
                       "qqq_bh": K.by_seg(S["qqq_bh"], 252), "qqq_timing": K.by_seg(S["qqq_timing"], 252),
                       "turnover_cost_ann": meta.get("primary_turnover_cost_ann"),
                       "dsr_N_total": K.dsr(K.seg_split(p)[0], N_TOTAL, 252), "skip21": K.by_seg(S["primary_skip21"], 252),
                       "nofilter": K.by_seg(S["primary_nofilter"], 252),
                       "exposure": float(np.mean([h["on"] for h in meta["primary_holdings"]]))}
    d = (p - S["qqq_timing"]).dropna()
    s15 = K.by_seg(d, 252)
    out["H-IN1-15"] = {"stats": s15, "verdict": K.verdict_3a(s15), "sharpe_diff_IS": boot_sharpe_diff(K.seg_split(p)[0], K.seg_split(S["qqq_timing"])[0], 252),
                       "vs_ew_members_filter": K.by_seg((p - S["ew_members_filter"]).dropna(), 252)}
    timing = {100: None, 200: S["qqq_timing"]}
    # timing control for F100 built from the same function is not stored; use the F200 control for all cells (declared
    # deviation: F100 cells are compared with the F200 timing control) -- disclosed in the report
    cells = {c: (S[c] - S["qqq_timing"]) for c in S.columns if c.startswith("L") and "_N" in c}
    nb = K.neighbourhood(cells, 252)
    out["H-IN1-16"] = {"neighbourhood": nb, "verdict": ("supports" if nb["pass"] else "contradicts" if nb["share_pos"] <= 0.5 else "inconclusive", "inconclusive"),
                       "cells_abs": {c: K.seg_split(S[c])[0].mean() * 252 for c in cells}}
    cov = pd.DataFrame(meta["primary_coverage"])
    cov["year"] = cov["s"].str[:4]
    gauge = {"coverage_by_year": cov.groupby("year")[["members", "mapped", "eligible"]].mean().round(1).to_dict(orient="index")}
    if "qqqe_bh" in S:
        gap = (S["ew_members_nofilter"] - S["qqqe_bh"]).dropna()
        m = gap.groupby(gap.index.to_period("M")).sum()
        gauge["ew_covered_minus_qqqe_monthly"] = {"mean_pct": float(m.mean() * 100), "t": float(m.mean() / (m.std() / math.sqrt(len(m)))), "months": int(len(m)),
                                                   "ann_pct": float(gap.mean() * 252 * 100)}
    sv = (S["survivors_primary"] - p).dropna()
    gauge["survivors_minus_pit_ann_pct"] = float(sv.mean() * 252 * 100)
    gauge["survivors_primary"] = K.by_seg(S["survivors_primary"], 252)
    out["H-IN1-17"] = gauge
    out["_streams"] = {"x3_primary": p}
    return out


# ====================================================================== others
def analyse_others() -> dict:
    from ai_trader.research.intake1 import others as O
    out = {}
    streams = {}
    # HOD
    h = pd.read_parquet(BASE / "others" / "hod.parquet")
    h["date"] = pd.to_datetime(h["date"])
    def hs(sym, cell, col="net"):
        x = h[(h.cell == cell) & (h.sym == sym)].set_index("date")[col]
        return x
    def hpool(cell, col="net"):
        return h[h.cell == cell].pivot(index="date", columns="sym", values=col).mean(axis=1)
    pc = "h22_k2"
    btc = hs("BTCUSDT", pc)
    s18 = K.by_seg(btc, 365)
    streams["hod_btc"] = btc
    out["H-IN1-18"] = {"stats": s18, "verdict": K.verdict_3a(s18), "tier3a": K.tier3a(s18), "gross": K.by_seg(hs("BTCUSDT", pc, "gross"), 365),
                       "maker": K.by_seg(hs("BTCUSDT", pc, "maker"), 365), "eth": K.by_seg(hs("ETHUSDT", pc), 365),
                       "pool8": K.by_seg(hpool(pc), 365), "pool8_gross": K.by_seg(hpool(pc, "gross"), 365),
                       "per_year_gross_btc": per_year(hs("BTCUSDT", pc, "gross"), 365), "dsr_N_total": K.dsr(K.seg_split(btc)[0], N_TOTAL, 365)}
    cells = [f"h{a}_k{b}" for a, b in O.HOD_CELLS]
    nb = K.neighbourhood({c: hs("BTCUSDT", c) for c in cells}, 365)
    out["H-IN1-19"] = {"neighbourhood": nb, "verdict": ("supports" if nb["pass"] else "contradicts" if nb["share_pos"] <= 0.5 else "inconclusive", "inconclusive"),
                       "gross_btc": K.neighbourhood({c: hs("BTCUSDT", c, "gross") for c in cells}, 365),
                       "eth": K.neighbourhood({c: hs("ETHUSDT", c) for c in cells}, 365),
                       "pool8_gross": K.neighbourhood({c: hpool(c, "gross") for c in cells}, 365)}
    # IM
    im = pd.read_parquet(BASE / "others" / "im.parquet")
    im["date"] = pd.to_datetime(im["date"])
    def imb(tiers, col):
        sub = im[im.tier.isin(tiers)]
        if col not in sub:
            return pd.Series(dtype=float)
        return sub.pivot_table(index="date", columns="tier", values=col).mean(axis=1)
    M1 = ["N1", "S1", "G1", "O1"]
    E5 = [f"E5m_{s}" for s in ("QQQ", "IWM", "GLD", "USO", "DIA", "IVV")]
    E1 = [f"E1h_{s}" for s in ("QQQ", "IWM", "GLD", "USO", "DIA", "IVV")]
    CR = [f"CUS_{s}" for s in X6C]
    for hid, col in (("H-IN1-20", "f30_t30"), ("H-IN1-21", "rod_t30")):
        b = imb(M1 + E5, col)
        s = K.by_seg(b, 252)
        streams[f"im_{col}"] = b
        # high-|signal| tercile (expanding terciles per tier would be ideal; information only: full-sample tercile)
        sub = im[im.tier.isin(M1) & (im.date < K.CUT)]
        q = sub[f"{col}_absig"].quantile(2 / 3)
        hi = sub.loc[sub[f"{col}_absig"] >= q, col]
        out[hid] = {"stats": s, "verdict": K.verdict_3a(s), "tier3a": K.tier3a(s), "m1_book": K.by_seg(imb(M1, col), 252),
                    "gross_m1": K.by_seg(imb(M1, col + "_gross"), 252), "per_market": {t: K.by_seg(im[im.tier == t].set_index("date")[col], 252) for t in M1 + E5},
                    "hi_signal_tercile_IS_info": {"mean": float(hi.mean()), "n": int(hi.count()), "t": float(hi.mean() / (hi.std() / math.sqrt(hi.count())))},
                    "dsr_N_total": K.dsr(K.seg_split(imb(M1, col))[0], N_TOTAL, 252)}
    out["H-IN1-22"] = {"rod_t30": K.by_seg(imb(E1, "rod_t30"), 252), "f60_t30": K.by_seg(imb(E1, "f60_t30"), 252),
                       "per_etf_rod": {t: K.by_seg(im[im.tier == t].set_index("date")["rod_t30"], 252) for t in E1}}
    out["H-IN1-22"]["verdict"] = K.verdict_3a(out["H-IN1-22"]["rod_t30"])
    out["H-IN1-22"]["tier3a"] = K.tier3a(out["H-IN1-22"]["rod_t30"])
    streams["im_etf1h_rod"] = imb(E1, "rod_t30")
    bc = imb(CR, "f30_t30")
    s23 = K.by_seg(bc, 252)
    streams["im_crypto_f30"] = bc
    out["H-IN1-23"] = {"stats": s23, "verdict": K.verdict_3a(s23), "tier3a": K.tier3a(s23), "rod": K.by_seg(imb(CR, "rod_t30"), 252),
                       "gross": K.by_seg(imb(CR, "f30_t30_gross"), 252),
                       "c00_btc_eth_f30": K.by_seg(imb(["C00_BTCUSDT", "C00_ETHUSDT"], "f30_t30"), 365),
                       "c00_btc_eth_rod": K.by_seg(imb(["C00_BTCUSDT", "C00_ETHUSDT"], "rod_t30"), 365)}
    cells = {f"{sg}_t{tw}": imb(M1, f"{sg}_t{tw}") for sg in ("f15", "f30", "f60", "rod") for tw in (15, 30, 60)}
    cells = {k: v for k, v in cells.items() if len(v)}
    nb = K.neighbourhood(cells, 252)
    out["H-IN1-24"] = {"neighbourhood": nb, "verdict": ("supports" if nb["pass"] else "contradicts" if nb["share_pos"] <= 0.5 else "inconclusive", "inconclusive"),
                       "gross": K.neighbourhood({k: imb(M1, k + "_gross") for k in cells}, 252)}
    # VIX2
    v = pd.read_parquet(BASE / "others" / "vix2.parquet")
    v.index = pd.to_datetime(v.index)
    p = v["rv10_s1.0"].dropna()
    p = p[p.index >= p.index[0] + pd.Timedelta(days=45)]
    s25 = K.by_seg(p, 252)
    streams["vix2"] = p
    eq = (1 + p).cumprod()
    iv = v["ivv_excess"].reindex(p.index)
    out["H-IN1-25"] = {"stats": s25, "verdict": K.verdict_3a(s25), "tier3a": K.tier3a(s25), "per_year": per_year(p, 252),
                       "max_dd": float((eq / eq.cummax() - 1).min()), "worst_day": float(p.min()), "worst_day_date": str(p.idxmin().date()),
                       "worst_month": float(p.groupby(p.index.to_period("M")).sum().min()), "ivv": K.by_seg(iv, 252),
                       "sharpe_vs_ivv_IS": boot_sharpe_diff(K.seg_split(p)[0], K.seg_split(iv)[0], 252),
                       "lag0_info": K.by_seg(v["primary_lag0"].reindex(p.index), 252), "corr_ivv": float(p.corr(iv)),
                       "share_short_vol": float((v["primary_w_vixy"].reindex(p.index) < 0).mean()),
                       "share_long_vol": float((v["primary_w_vixy"].reindex(p.index) > 0).mean()),
                       "dsr_N_total": K.dsr(K.seg_split(p)[0], N_TOTAL, 252),
                       "since_2016": K.stats(p[(p.index >= "2016-01-01") & (p.index < K.CUT)], 252)}
    cells = {c: v[c].reindex(p.index) for c in v.columns if c.startswith("rv")}
    nb = K.neighbourhood(cells, 252)
    out["H-IN1-26"] = {"neighbourhood": nb, "verdict": ("supports" if nb["pass"] else "contradicts" if nb["share_pos"] <= 0.5 else "inconclusive", "inconclusive"),
                       "cell_sharpes_IS": {c: sharpe(K.seg_split(s)[0].to_numpy(), 252) for c, s in cells.items()}}
    # MEF
    m = pd.read_parquet(BASE / "others" / "mef.parquet")
    m.index = pd.to_datetime(m.index)
    pm = m["k5_thr0.0"].dropna()
    pm = pm[pm.index >= "2002-10-01"]
    s27 = K.by_seg(pm, 252)
    streams["mef"] = pm
    ep = pm[pm != 0].groupby(pm[pm != 0].index.to_period("M")).sum()
    out["H-IN1-27"] = {"stats": s27, "verdict": K.verdict_3a(s27), "tier3a": K.tier3a(s27), "per_year": per_year(pm, 252),
                       "episodes": {"n": int(len(ep)), "mean": float(ep.mean()), "t": float(ep.mean() / (ep.std() / math.sqrt(len(ep)))),
                                    "hit": float((ep > 0).mean())}, "dsr_N_total": K.dsr(K.seg_split(pm)[0], N_TOTAL, 252)}
    cells = {c: m[c].reindex(pm.index) for c in m.columns}
    nb = K.neighbourhood(cells, 252)
    out["H-IN1-28"] = {"neighbourhood": nb, "verdict": ("supports" if nb["pass"] else "contradicts" if nb["share_pos"] <= 0.5 else "inconclusive", "inconclusive")}
    # FOMC
    f = pd.read_parquet(BASE / "others" / "fomc.parquet").dropna(subset=["ret"])
    f["date"] = pd.to_datetime(f["date"])
    eqv = f[f.inst.isin(["SPX500", "NAS100", "IVV1h"])].groupby("date").agg(ret=("ret", "mean"), hi=("hi_iv", "first"))
    btcf = f[f.inst == "BTCUSDT"].set_index("date")
    def ev(x):
        x = x.dropna()
        a, b = x[x.index < K.CUT], x[x.index >= K.CUT]
        def one(y):
            if len(y) < 2:
                return {"n": int(len(y)), "mean": float(y.mean()) if len(y) else None}
            t = y.mean() / (y.std(ddof=1) / math.sqrt(len(y)))
            return {"n": int(len(y)), "mean": float(y.mean()), "t": float(t), "p_one": float(1 - st.t.cdf(t, len(y) - 1)), "hit": float((y > 0).mean())}
        return {"IS": one(a), "HO": one(b)}
    rows = {"equity_all": ev(eqv["ret"]), "equity_gated": ev(eqv.loc[eqv["hi"] == True, "ret"]),  # noqa: E712
            "btc_all": ev(btcf["ret"]), "btc_gated": ev(btcf.loc[btcf["hi_iv"] == True, "ret"])}  # noqa: E712
    def vrd(r):
        i, h_ = r["IS"], r["HO"]
        if i.get("n", 0) < 15 or "t" not in i:
            vi = "inconclusive"
        elif i["mean"] > 0 and i["p_one"] < 0.15:
            vi = "supports"
        elif i["mean"] < 0 and 1 - i["p_one"] < 0.05:
            vi = "contradicts"
        else:
            vi = "inconclusive"
        vh = "inconclusive"
        if h_.get("n", 0) >= 2 and "t" in h_:
            vh = "supports" if (h_["mean"] > 0 and h_["p_one"] < 0.05) else "contradicts" if (h_["mean"] < 0 and 1 - h_["p_one"] < 0.05) else "inconclusive"
        if vh == "supports" and vi != "supports":  # guard: HO 'supports' requires the IS to pass
            vh = "inconclusive"
        return vi, vh
    out["H-IN1-29"] = {"rows": rows, "verdict": vrd(rows["equity_gated"]), "verdicts_all_rows": {k: vrd(r) for k, r in rows.items()},
                       "ho_sign_equity_gated": rows["equity_gated"]["HO"].get("mean")}
    streams["fomc_btc_gated"] = btcf.loc[btcf["hi_iv"] == True, "ret"]  # noqa: E712
    streams["fomc_equity_gated"] = eqv.loc[eqv["hi"] == True, "ret"]  # noqa: E712
    out["_streams"] = streams
    return out


# ====================================================================== marginal + record
def run(groups):
    allstreams = {}
    for g in groups:
        if g == "marginal":
            continue
        r = {"x4": analyse_x4, "x6": analyse_x6, "x3": analyse_x3, "others": analyse_others}[g]()
        st_ = r.pop("_streams")
        allstreams.update(st_)
        save(g, r)
        pd.DataFrame(st_).to_parquet(RES / f"streams_{g}.parquet")
        print(g, "done", flush=True)
    if "marginal" in groups:
        S = {}
        for f in RES.glob("streams_*.parquet"):
            d = pd.read_parquet(f)
            d.index = pd.to_datetime(d.index)
            for c in d.columns:
                S[c] = d[c].dropna()
        out = {k: K.marginal(v, k) for k, v in S.items()}
        # correlation among candidate streams (calendar daily)
        cal = pd.concat({k: K.to_calendar(v) for k, v in S.items()}, axis=1)
        out["_corr_candidates"] = cal.corr().round(3).to_dict()
        save("marginal", out)
        print("marginal done", flush=True)


if __name__ == "__main__":
    run(sys.argv[1:] or ["x4", "x6", "x3", "others", "marginal"])
