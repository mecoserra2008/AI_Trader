"""INTAKE2 analysis, verdicts and result rows (rules: research/hypotheses_pending/INTAKE2.yaml, block INTAKE2).

    python -m ai_trader.research.intake2.analyse [ph vaa ct gtt qh cal marginal rows]
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st

from ai_trader.research.bookx.book import _sb_index, nw_t, p_one, sharpe
from ai_trader.research.intake1 import common as K
from ai_trader.research.intake1.analyse import boot_sharpe_diff, js, per_year

ROOT = Path(__file__).resolve().parents[4]
D2 = ROOT / "data" / "research" / "intake2"
RES = D2 / "res"
N_TOTAL = 1497
# H-IN2-18 primaries (QH is information only)
MARGINAL_STREAMS = ("ph_ivv", "vaa_excess", "ct_overlay", "gtt_excess", "qh_strategy")
CUT = K.CUT


def save(name, obj):
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"{name}.json").write_text(json.dumps(js(obj), indent=1))


def rd(name) -> pd.DataFrame:
    d = pd.read_parquet(D2 / f"{name}.parquet")
    d.index = pd.to_datetime(d.index)
    return d


def nb_verdict(nb: dict) -> tuple[str, str]:
    return ("supports" if nb["pass"] else "contradicts" if nb["share_pos"] <= 0.5 else "inconclusive", "inconclusive")


def ev_stats(x: pd.Series) -> dict:
    x = x.dropna()
    if len(x) < 2:
        return {"n": int(len(x)), "mean": float(x.mean()) if len(x) else None}
    t = x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))
    return {"n": int(len(x)), "mean": float(x.mean()), "t": float(t), "p_one": float(1 - st.t.cdf(t, len(x) - 1)), "hit": float((x > 0).mean())}


def ev_verdict(i: dict, h: dict, min_is: int = 30) -> tuple[str, str]:
    if i.get("n", 0) < min_is or "t" not in i:
        vi = "inconclusive"
    elif i["mean"] > 0 and i["p_one"] < 0.15:
        vi = "supports"
    elif i["mean"] < 0 and 1 - i["p_one"] < 0.05:
        vi = "contradicts"
    else:
        vi = "inconclusive"
    vh = "inconclusive"
    if h.get("n", 0) >= 2 and "t" in h:
        vh = "supports" if h["mean"] > 0 and h["p_one"] < 0.05 else "contradicts" if h["mean"] < 0 and 1 - h["p_one"] < 0.05 else "inconclusive"
    if vh == "supports" and vi != "supports":      # guard: HO 'supports' requires the IS to pass
        vh = "inconclusive"
    return vi, vh


def sharpe_verdict(b: dict) -> str:
    if b["diff"] > 0 and b["p_le0"] < 0.15:
        return "supports"
    if b["diff"] < 0 and b["p_ge0"] < 0.05:
        return "contradicts"
    return "inconclusive"


# ====================================================================== PH
def analyse_ph() -> dict:
    df = rd("ph")
    phd = set(pd.to_datetime(pd.read_parquet(D2 / "ph_days.parquet")["ph"]))
    out, streams = {}, {}
    ev = df.loc[df.index.isin(phd), "IVV_W1"].dropna()
    a, b = ev[ev.index < CUT], ev[ev.index >= CUT]
    si, sh = ev_stats(a), ev_stats(b)
    g = df.loc[df.index.isin(phd), "GSPC_W1"].dropna()
    out["H-IN2-01"] = {"IS": si, "HO": sh, "verdict": ev_verdict(si, sh), "tier3a": bool(si.get("mean", -1) > 0 and si.get("p_one", 1) < 0.15 and (sh.get("mean") or 0) > 0 if sh.get("n") else si.get("mean", -1) > 0 and si.get("p_one", 1) < 0.15),
                       "gspc_1970_2002": ev_stats(g[g.index < "2003-01-01"]), "gspc_2003_2026H1": ev_stats(g[(g.index >= "2003-01-01") & (g.index < CUT)]),
                       "per_decade_ivv": {str(y): ev_stats(x) for y, x in ev.groupby((ev.index.year // 10) * 10)},
                       "ho_events": [str(d.date()) for d in b.index]}
    s = df["IVV_W1"].dropna()
    streams["ph_ivv"] = s
    out["H-IN2-01"]["daily"] = K.by_seg(s, 252)
    out["H-IN2-01"]["dsr"] = K.dsr(K.seg_split(s)[0], N_TOTAL, 252)
    # random-day null (same count per year), IS, long side fixed ex ante
    r = df["IVV_ret"].dropna() - 2e-4
    r = r[r.index < CUT]
    non = r[~r.index.isin(phd)]
    rng = np.random.default_rng(20261224)
    cnt = a.groupby(a.index.year).size()
    byyear = {y: non[non.index.year == y].to_numpy() for y in cnt.index}
    nm = []
    for _ in range(2000):
        x = np.concatenate([rng.choice(byyear[y], size=int(c), replace=False) for y, c in cnt.items() if len(byyear[y]) >= c])
        nm.append(x.mean())
    p = float(np.mean(np.array(nm) >= a.mean()))
    out["H-IN2-02"] = {"obs": float(a.mean()), "null_mean": float(np.mean(nm)), "null_p95": float(np.quantile(nm, 0.95)), "p": p,
                       "verdict": ("supports" if p < 0.10 else "contradicts" if p > 0.5 else "inconclusive", "inconclusive")}
    cells = {f"{i}_W{w}": df[f"{i}_W{w}"].where(df.index >= "2000-06-01") for i in ("IVV", "QQQ", "IWM", "DIA", "GSPC") for w in (1, 2, 3)}
    cells = {k: v.dropna() for k, v in cells.items()}
    nb = K.neighbourhood(cells, 252)
    bt = rd("ph_btc")
    bev = bt.loc[bt.index.isin(phd), "btc_ph"]
    out["H-IN2-03"] = {"neighbourhood": nb, "verdict": nb_verdict(nb),
                       "event_means_IS": {k: ev_stats(df.loc[df.index.isin(phd) & (df.index >= "2000-06-01") & (df.index < CUT), k]) for k in cells},
                       "btc_IS": ev_stats(bev[bev.index < CUT]), "btc_HO": ev_stats(bev[bev.index >= CUT])}
    out["_streams"] = streams
    return out


# ====================================================================== VAA
def analyse_vaa() -> dict:
    df = rd("vaa")
    rf = df["rf"].fillna(0.0)
    p = df["W_B1_T1"]
    first = p.first_valid_index()
    df = df.loc[first:]
    rf = rf.loc[first:]
    p = df["W_B1_T1"].fillna(0.0)
    b = df["b6040"].fillna(0.0)
    ex = p - rf
    out = {}
    bi = boot_sharpe_diff(K.seg_split(ex)[0], K.seg_split(b - rf)[0], 252)
    bh = boot_sharpe_diff(K.seg_split(ex)[1], K.seg_split(b - rf)[1], 252) if (ex.index >= CUT).sum() > 30 else {}
    eq = (1 + p).cumprod()
    eqb = (1 + b).cumprod()
    vho = "inconclusive" if not bh else ("supports" if bh["diff"] > 0 and bh["p_le0"] < 0.05 else "contradicts" if bh["diff"] < 0 and bh["p_ge0"] < 0.05 else "inconclusive")
    if vho == "supports" and sharpe_verdict(bi) != "supports":     # guard: HO 'supports' requires the IS to pass
        vho = "inconclusive"
    out["H-IN2-04"] = {"sharpe_diff_IS": bi, "sharpe_diff_HO": bh, "verdict": (sharpe_verdict(bi), vho),
                       "excess": K.by_seg(ex, 252), "b6040_excess": K.by_seg(b - rf, 252), "ivv_excess": K.by_seg(df["ivv"] - rf, 252),
                       "max_dd": float((eq / eq.cummax() - 1).min()), "max_dd_6040": float((eqb / eqb.cummax() - 1).min()),
                       "cagr": float(eq.iloc[-1] ** (252 / len(p)) - 1), "per_year": per_year(ex, 252), "dsr": K.dsr(K.seg_split(ex)[0], N_TOTAL, 252)}
    out["H-IN2-04"]["tier3a"] = K.tier3a(out["H-IN2-04"]["excess"])
    obs = sharpe(K.seg_split(ex)[0].to_numpy(), 252)
    res = {}
    for nm in ("vaa_null_random", "vaa_null_randomall"):
        n = rd(nm).loc[first:]
        sh = [sharpe(K.seg_split(n[c].fillna(0.0) - rf)[0].to_numpy(), 252) for c in n.columns]
        res[nm] = {"obs": obs, "null_mean": float(np.mean(sh)), "null_p95": float(np.quantile(sh, 0.95)), "p": float(np.mean(np.array(sh) >= obs))}
    p5 = res["vaa_null_random"]["p"]
    out["H-IN2-05"] = {**res, "verdict": ("supports" if p5 < 0.10 else "contradicts" if p5 > 0.5 else "inconclusive", "inconclusive")}
    cells = [c for c in df.columns if c.count("_") == 2 and c[0] in "WEM"]
    sb = sharpe(K.seg_split(b - rf)[0].to_numpy(), 252)
    cs = {c: sharpe(K.seg_split(df[c].fillna(0.0) - rf)[0].to_numpy(), 252) for c in cells}
    pos = sum(1 for v in cs.values() if v > sb)
    avg = pd.concat([df[c].fillna(0.0) for c in cells], axis=1).mean(axis=1) - rf
    ba = boot_sharpe_diff(K.seg_split(avg)[0], K.seg_split(b - rf)[0], 252)
    passed = pos / len(cells) >= 0.75 and ba["diff"] > 0 and ba["p_le0"] < 0.15
    out["H-IN2-06"] = {"cells_sharpe_IS": cs, "b6040_sharpe_IS": sb, "positive": pos, "cells": len(cells), "avg_vs_6040": ba,
                       "verdict": ("supports" if passed else "contradicts" if pos / len(cells) <= 0.5 else "inconclusive", "inconclusive")}
    out["_streams"] = {"vaa_excess": ex}
    return out


# ====================================================================== CT
def analyse_ct() -> dict:
    df = rd("ct")
    out = {}
    pcol = "L12_rw0.75_IEF_diff"
    d = df[pcol].dropna()
    d = d[d.index >= d.index[0]]
    s = K.by_seg(d, 252)
    rf = df["rf"].fillna(0.0)
    t, f = df["L12_rw0.75_IEF_tilt"].reindex(d.index), df["L12_rw0.75_IEF_fixed"].reindex(d.index)
    out["H-IN2-07"] = {"stats": s, "verdict": K.verdict_3a(s), "tier3a": K.tier3a(s), "per_year": per_year(d, 252),
                       "sharpe_tilt_IS": sharpe(K.seg_split(t - rf.reindex(d.index))[0].to_numpy(), 252),
                       "sharpe_fixed_IS": sharpe(K.seg_split(f - rf.reindex(d.index))[0].to_numpy(), 252),
                       "tilt_vs_fixed_sharpe": boot_sharpe_diff(K.seg_split(t - rf.reindex(d.index))[0], K.seg_split(f - rf.reindex(d.index))[0], 252),
                       "dsr": K.dsr(K.seg_split(d)[0], N_TOTAL, 252)}
    n = rd("ct_null").reindex(d.index)
    nm = [K.seg_split(n[c])[0].mean() for c in n.columns]
    obs = K.seg_split(d)[0].mean()
    p8 = float(np.mean(np.array(nm) >= obs))
    out["H-IN2-08"] = {"obs": obs, "null_mean": float(np.mean(nm)), "null_p95": float(np.quantile(nm, 0.95)), "p": p8,
                       "verdict": ("supports" if p8 < 0.10 else "contradicts" if p8 > 0.5 else "inconclusive", "inconclusive")}
    cells = {c[:-5]: df[c].dropna() for c in df.columns if c.endswith("_diff")}
    nb = K.neighbourhood(cells, 252)
    out["H-IN2-09"] = {"neighbourhood": nb, "verdict": nb_verdict(nb)}
    out["_streams"] = {"ct_overlay": d}
    return out


# ====================================================================== GTT
def analyse_gtt() -> dict:
    df = rd("gtt")
    rf = df["rf"].fillna(0.0)
    p = df["U_n10"]
    first = p.first_valid_index()
    df, rf = df.loc[first:], rf.loc[first:]
    d = (df["U_n10"] - df["sma10"]).dropna()
    s = K.by_seg(d, 252)
    ex = (df["U_n10"] - rf).dropna()
    out = {}
    gi = rd("gtt_ivv")
    dvi = (gi["ivv_gtt"] - gi["ivv_sma10"]).dropna()
    eq = (1 + df["U_n10"].fillna(0)).cumprod()
    eqs = (1 + df["sma10"].fillna(0)).cumprod()
    eqb = (1 + df["gspc_bh"].fillna(0)).cumprod()
    sig = pd.read_parquet(D2 / "gtt_signals.parquet")
    out["H-IN2-13"] = {"stats": s, "verdict": K.verdict_3a(s), "per_decade": {str(k): K.stats(x, 252) for k, x in d.groupby((d.index.year // 10) * 10)},
                       "ivv_2000plus_diff": K.by_seg(dvi, 252), "excess_gtt": K.by_seg(ex, 252),
                       "excess_sma10": K.by_seg((df["sma10"] - rf).dropna(), 252), "excess_bh": K.by_seg((df["gspc_bh"] - rf).dropna(), 252),
                       "max_dd": {"gtt": float((eq / eq.cummax() - 1).min()), "sma10": float((eqs / eqs.cummax() - 1).min()), "bh": float((eqb / eqb.cummax() - 1).min())},
                       "share_U_bad": float(sig["U"].mean()), "share_P_bad": float(sig["P"].mean()), "dsr": K.dsr(K.seg_split(d)[0], N_TOTAL, 252)}
    n = rd("gtt_null").reindex(d.index)
    nm = [K.seg_split(n[c])[0].mean() for c in n.columns]
    obs = K.seg_split(d)[0].mean()
    p14 = float(np.mean(np.array(nm) >= obs))
    out["H-IN2-14"] = {"obs": obs, "null_mean": float(np.mean(nm)), "null_p95": float(np.quantile(nm, 0.95)), "p": p14,
                       "verdict": ("supports" if p14 < 0.10 else "contradicts" if p14 > 0.5 else "inconclusive", "inconclusive")}
    cells = {f"{k}_n{nn}": (df[f"{k}_n{nn}"] - df[f"sma{nn}"]).dropna() for k in ("U", "P", "OR", "AND") for nn in (8, 10, 12)}
    nb = K.neighbourhood(cells, 252)
    s3 = K.by_seg(ex, 252)
    out["H-IN2-15"] = {"neighbourhood": nb, "verdict": nb_verdict(nb), "gtt_excess": s3, "tier3a_excess": K.tier3a(s3),
                       "sharpe_gtt_vs_bh_IS": boot_sharpe_diff(K.seg_split(ex)[0], K.seg_split((df["gspc_bh"] - rf).dropna())[0], 252)}
    out["_streams"] = {"gtt_excess": ex, "gtt_minus_sma": d}
    return out


# ====================================================================== QH
def analyse_qh() -> dict:
    ev = pd.read_parquet(D2 / "qh_events.parquet")
    ev = ev[np.isfinite(ev["oi"]) & np.isfinite(ev["fwd"]) & np.isfinite(ev["vol5"]) & (ev["vol5"] > 0)]
    ev["y"] = ev["fwd"] / (ev["vol5"] * np.sqrt(12 * ev["h"]))            # forward return in units of its horizon sd
    out = {}

    def daily_slopes(sub):
        rows = {}
        for d, g in sub.groupby("date"):
            if len(g) < 20 or g["oi"].std() == 0:
                continue
            x = g["oi"] - g["oi"].mean()
            rows[d] = float((x * (g["y"] - g["y"].mean())).sum() / (x ** 2).sum())
        return pd.Series(rows).sort_index()

    cells, cellp = {}, {}
    for w in (30, 60, 120):
        for h in (1, 4, 8, 12):
            cells[f"w{w}_h{h}"] = daily_slopes(ev[(ev.kind == "mark") & (ev.w == w) & (ev.h == h)])
            cellp[f"w{w}_h{h}"] = daily_slopes(ev[(ev.kind == "placebo") & (ev.w == w) & (ev.h == h)])

    def tstat(x):
        x = x.dropna()
        t = nw_t(x.to_numpy(), 3) if len(x) >= 20 else float("nan")
        return {"n": int(len(x)), "mean": float(x.mean()), "nw_t": t, "p_one": p_one(t, len(x))}

    def hv(s):
        if s.get("n", 0) < 20:
            return "inconclusive"
        return "supports" if s["mean"] > 0 and s["p_one"] < 0.05 else "contradicts" if s["mean"] < 0 and 1 - s["p_one"] < 0.05 else "inconclusive"

    pm = tstat(cells["w60_h4"])
    out["H-IN2-10"] = {"HO": pm, "tier3a": bool(pm.get("mean", -1) > 0 and pm.get("p_one", 1) < 0.15), "verdict": ("inconclusive", hv(pm)),
                       "placebo_w60_h4": tstat(cellp["w60_h4"]), "cells": {k: tstat(v) for k, v in cells.items()},
                       "placebo_cells": {k: tstat(v) for k, v in cellp.items()}, "events": int((ev.kind == "mark").sum())}
    dd = (cells["w60_h4"] - cellp["w60_h4"]).dropna()
    s11 = tstat(dd)
    out["H-IN2-11"] = {"HO": s11, "verdict": ("inconclusive", hv(s11))}
    avg = pd.concat(cells, axis=1).mean(axis=1)
    sa = tstat(avg)
    pos = sum(1 for v in cells.values() if v.mean() > 0)
    # strategy: sign(OI) at each mark, primary cell, net costs; side-randomised null
    sub = ev[(ev.kind == "mark") & (ev.w == 60) & (ev.h == 4)].copy()
    cost = np.where(sub["sym"].isin(["BTCUSDT", "ETHUSDT"]), 2 * (5.5e-4 + 0.5e-4), 2 * (5.5e-4 + 1.5e-4))
    sub["pnl"] = np.sign(sub["oi"]) * sub["fwd"] - cost
    obs = sub.groupby("date")["pnl"].mean()
    rng = np.random.default_rng(20261224)
    nmeans = []
    for _ in range(1000):
        sg = np.where(rng.random(len(sub)) < 0.5, 1.0, -1.0)
        nmeans.append(float(pd.Series(sg * sub["fwd"].to_numpy() - cost, index=sub.index).groupby(sub["date"]).mean().mean()))
    pnull = float(np.mean(np.array(nmeans) >= obs.mean()))
    gross = (np.sign(sub["oi"]) * sub["fwd"]).groupby(sub["date"]).mean()
    passed = pos / 12 >= 0.75 and sa.get("mean", -1) > 0 and sa.get("p_one", 1) < 0.15 and pnull < 0.10
    out["H-IN2-12"] = {"positive": pos, "cells": 12, "avg": sa, "strategy_net": tstat(obs), "strategy_gross": tstat(gross),
                       "null_mean": float(np.mean(nmeans)), "null_p": pnull,
                       "verdict": ("inconclusive", "supports" if passed else "contradicts" if pos / 12 <= 0.5 else "inconclusive")}
    out["_streams"] = {"qh_strategy": obs}
    return out


# ====================================================================== CAL
def analyse_cal() -> dict:
    obs = pd.read_parquet(D2 / "cal_obs.parquet")
    obs["date"] = pd.to_datetime(obs["date"])
    nul = pd.read_parquet(D2 / "cal_null.parquet")
    nb = pd.read_parquet(D2 / "cal_nb.parquet")
    nb["date"] = pd.to_datetime(nb["date"])
    by = pd.read_parquet(D2 / "cal_bybit.parquet")
    by["date"] = pd.to_datetime(by["date"])
    cells = list(dict.fromkeys(obs["cell"]))
    pool = obs.pivot_table(index="date", columns=["cell"], values="r", aggfunc="mean")
    cost = 2 * (5.5e-4 + np.mean([0.5e-4, 0.5e-4] + [1.5e-4] * 6))
    rows = {}
    for c in cells:
        x = pool[c].dropna()
        a, h = x[x.index < CUT], x[x.index >= CUT]
        t = nw_t(a.to_numpy(), 5)
        p2 = float(2 * (1 - st.t.cdf(abs(t), len(a) - 1)))
        div = 3.0 if c.startswith("FUND") else 1.0                      # funding cells sum 3 settlements per day
        nm = nul[nul.cell == c].groupby("draw")["mean"].mean().to_numpy() * div
        # placebo null covers the full sample; compare with the full-sample observed mean
        om = float(x.mean())
        pp = float(2 * min(np.mean(nm >= om), np.mean(nm <= om)))
        coins = obs[(obs.cell == c) & (obs.date < CUT)].groupby("sym")["r"].mean()
        sgn = np.sign(a.mean())
        bym = by[(by.cell == c) & (by.date < CUT)].groupby("date")["r"].mean()
        nbm = nb[(nb.cell == c) & (nb.date < CUT)].groupby(["nb", "date"])["r"].mean().groupby("nb").mean()
        rows[c] = {"n_IS": int(len(a)), "mean_IS": float(a.mean()), "t_IS": float(t), "p2_IS": p2, "placebo_p": pp,
                   "placebo_mean": float(nm.mean()), "full_mean": om, "coins_same_sign": int((np.sign(coins) == sgn).sum()),
                   "bybit_mean_IS": (float(bym.mean()) if len(bym) else None), "bybit_n": int(len(bym)),
                   "nb_same_sign": int((np.sign(nbm) == sgn).sum()), "nb_n": int(len(nbm)), "cost_rt": float(cost),
                   "mean_HO": float(h.mean()) if len(h) else None, "n_HO": int(len(h))}
    # Benjamini-Hochberg
    ps = pd.Series({c: rows[c]["p2_IS"] for c in cells}).sort_values()
    m = len(ps)
    bh = (ps * m / (np.arange(1, m + 1))).iloc[::-1].cummin().iloc[::-1].clip(upper=1)
    # Romano-Wolf step-down on |t| with a stationary bootstrap of the aligned matrix
    M = pool.loc[pool.index < CUT, cells]
    Z = M.fillna(0.0).to_numpy()
    occ = M.notna().to_numpy()
    nocc = occ.sum(axis=0)
    mu = Z.sum(axis=0) / nocc
    sd = np.sqrt(((np.where(occ, Z - mu, 0.0)) ** 2).sum(axis=0) / (nocc - 1))
    tobs = mu / (sd / np.sqrt(nocc))
    rng = np.random.default_rng(20261224)
    B = 1000
    tb = np.empty((B, len(cells)))
    for b in range(B):
        ix = _sb_index(len(Z), 10.0, rng)
        Zb, ob = Z[ix], occ[ix]
        nb_ = ob.sum(axis=0)
        mb = Zb.sum(axis=0) / np.maximum(nb_, 1)
        sb = np.sqrt(((np.where(ob, Zb - mb, 0.0)) ** 2).sum(axis=0) / np.maximum(nb_ - 1, 1))
        tb[b] = (mb - mu) / (sb / np.sqrt(np.maximum(nb_, 1)))
    order = np.argsort(-np.abs(tobs))
    rw = np.empty(len(cells))
    prev = 0.0
    for k, j in enumerate(order):
        rest = order[k:]
        mx = np.abs(tb[:, rest]).max(axis=1)
        pv = max(prev, float(np.mean(mx >= abs(tobs[j]))))
        rw[j] = pv
        prev = pv
    disc = []
    for i, c in enumerate(cells):
        r = rows[c]
        r["bh_q"] = float(bh[c])
        r["rw_p"] = float(rw[i])
        aligned = c.startswith(("H", "D", "EXP", "TOM"))
        venue_ok = (not aligned) or (r["bybit_mean_IS"] is not None and np.sign(r["bybit_mean_IS"]) == np.sign(r["mean_IS"]))
        ok = (r["bh_q"] <= 0.10 and r["placebo_p"] < 0.05 and r["coins_same_sign"] >= 5 and venue_ok
              and abs(r["mean_IS"]) > cost and r["nb_same_sign"] >= 3)
        r["discovery"] = bool(ok)
        r["gates"] = {"bh": r["bh_q"] <= 0.10, "placebo": r["placebo_p"] < 0.05, "coins": r["coins_same_sign"] >= 5, "venue": bool(venue_ok),
                      "cost": abs(r["mean_IS"]) > cost, "neighbours": r["nb_same_sign"] >= 3}
        if ok:
            disc.append(c)
    out = {"cells": rows, "n_bh_pass": int((bh <= 0.10).sum()), "n_rw_pass": int((rw <= 0.10).sum()), "discoveries": disc, "cost_rt": cost}
    out["H-IN2-16"] = {"verdict": ("supports" if disc else ("contradicts" if (bh <= 0.10).sum() == 0 else "inconclusive"), "inconclusive")}
    streams = {}
    ho = {}
    for c in disc:
        x = pool[c].dropna()
        sgn = np.sign(rows[c]["mean_IS"])
        net = sgn * x - cost
        streams[f"cal_{c}"] = net
        ho[c] = K.by_seg(net, 365)
    if disc:
        book = pd.concat({c: streams[f"cal_{c}"] for c in disc}, axis=1).mean(axis=1)
        sb = K.by_seg(book, 365)
        streams["cal_book"] = book
        out["H-IN2-17"] = {"per_discovery": ho, "book": sb, "verdict": ("inconclusive", K.verdict_3a(sb)[1]), "tier3a": K.tier3a(sb)}
    else:
        out["H-IN2-17"] = {"verdict": ("inconclusive", "inconclusive"), "note": "no discovery"}
    out["_streams"] = streams
    return out


# ====================================================================== marginal / rows
def run(groups):
    for g in groups:
        if g in ("marginal", "rows"):
            continue
        r = {"ph": analyse_ph, "vaa": analyse_vaa, "ct": analyse_ct, "gtt": analyse_gtt, "qh": analyse_qh, "cal": analyse_cal}[g]()
        stx = r.pop("_streams")
        save(g, r)
        if stx:
            pd.DataFrame(stx).to_parquet(RES / f"streams_{g}.parquet")
        print(g, "done", flush=True)
    if "marginal" in groups:
        S = {}
        for f in RES.glob("streams_*.parquet"):
            d = pd.read_parquet(f)
            d.index = pd.to_datetime(d.index)
            for c in d.columns:
                if c in MARGINAL_STREAMS or c.startswith("cal_book"):
                    S[c] = d[c].dropna()
        out = {k: K.marginal(v, k) for k, v in S.items()}
        save("marginal", out)
        print("marginal done", flush=True)


if __name__ == "__main__":
    run(sys.argv[1:] or ["ph", "vaa", "ct", "gtt", "qh", "cal", "marginal"])
