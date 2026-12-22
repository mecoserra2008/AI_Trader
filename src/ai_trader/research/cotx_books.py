"""COTX Stage 2: rule books on stretched positioning (H-COTX-6) and cross-positioning relative value on log(Pa/Pb)
(H-COTX-7). Cumulative-return CSVs per instrument / class / pair go to research/reports/cotx_2026-12-22/.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.cotx_books
"""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from ai_trader.core.config import load
from ai_trader.research.cotx_data import COMMISSION, CUTOFF, HORIZONS, OUT, UNIVERSE, px
from ai_trader.research.cotx_stats import CLASSES, dk_ols, holm, lag_for, nw_slope, within
from ai_trader.research.econ_gate import deflated_sharpe, pbo_cscv

warnings.filterwarnings("ignore")
REP = load().root / "research" / "reports" / "cotx_2026-12-22"
N_COTX = 250
VOL_TGT = 0.10
WF0, WF1 = pd.Timestamp("2016-01-01"), pd.Timestamp("2026-06-30")
BOOK0 = pd.Timestamp("2007-06-01")
PAIRS = [("GC=F", "SI=F"), ("CL=F", "BZ=F"), ("GC=F", "HG=F"), ("ZC=F", "ZW=F"), ("ZS=F", "ZC=F"), ("ES=F", "NQ=F"),
         ("NQ=F", "RTY=F"), ("ES=F", "RTY=F"), ("ZN=F", "ZT=F"), ("ZB=F", "ZN=F"), ("6E=F", "6S=F"), ("6A=F", "6C=F")]
PAIR_ETF = {("GC=F", "SI=F"): ("GLD", "SLV"), ("CL=F", "BZ=F"): ("USO", "BNO"), ("ES=F", "NQ=F"): ("IVV", "QQQ")}


def cost_frac(tk: str, price: float, h: int, mult_cost: float = 1.0) -> float:
    _, _, _, _, tick, mult, roll = UNIVERSE[tk]
    notional = price * mult
    if not np.isfinite(notional) or notional <= 0:
        return np.nan
    side = tick * mult + COMMISSION
    rt = 2 * side / notional
    rolls = h / roll * (2 * tick * mult + 2 * COMMISSION) / notional
    return mult_cost * (rt + rolls)


# ------------------------------------------------------------------------------------------------------- daily books
class Daily:
    def __init__(self):
        R = pd.read_parquet(OUT / "daily_r.parquet")
        C = pd.read_parquet(OUT / "daily_close.parquet")
        S = pd.read_parquet(OUT / "daily_sigma.parquet")
        self.idx = R.index
        self.r = {tk: R[tk][C[tk].notna()] for tk in R.columns}
        self.s = {tk: S[tk][C[tk].notna()] for tk in R.columns}


def book(trades: pd.DataFrame, D: Daily, h: int, mult_cost: float = 1.0) -> pd.DataFrame:
    """Daily sleeve returns per instrument (columns) on the union calendar. Trades need ticker, entry, side, sigma_e,
    price_e. Position on days (entry, entry+h] = side * w / ceil(h/5), w = (VOL_TGT / sqrt 252) / sigma_e; cost at
    the first day."""
    cw = 1.0 / math.ceil(h / 5)
    out = {}
    for tk, g in trades.groupby("ticker"):
        r = D.r[tk]
        dates = r.index.to_numpy()
        n = len(dates)
        pos = np.zeros(n + 1)
        cost = np.zeros(n)
        e = np.searchsorted(dates, g.entry.to_numpy(dtype="datetime64[ns]"))
        for ei, side, sig, pr in zip(e, g.side.to_numpy(), g.sigma_e.to_numpy(), g.price_e.to_numpy()):
            if ei + 1 >= n or not np.isfinite(sig) or sig <= 0:
                continue
            w = (VOL_TGT / math.sqrt(252)) / sig * cw
            a, b = ei + 1, min(ei + h, n - 1)
            pos[a] += side * w
            pos[b + 1] -= side * w
            cf = cost_frac(tk, pr, h, mult_cost)
            if np.isfinite(cf):
                cost[a] += abs(w) * cf
        p = np.cumsum(pos)[:n]
        out[tk] = pd.Series(p * np.nan_to_num(r.to_numpy()) - cost, index=r.index)
    return pd.DataFrame(out).reindex(D.idx).fillna(0.0)


def universe_mask(D: Daily, panel: pd.DataFrame) -> pd.DataFrame:
    """1 where an instrument has both prices and a primary positioning feature (from its first L)."""
    first = panel.dropna(subset=["L"]).groupby("ticker").entry.min()
    m = pd.DataFrame(0.0, index=D.idx, columns=list(first.index))
    for tk, d0 in first.items():
        m.loc[m.index >= d0, tk] = 1.0
        last = D.r[tk].index.max()
        m.loc[m.index > last, tk] = 0.0
    return m


def portfolio(sleeves: pd.DataFrame, mask: pd.DataFrame, cols: list[str] | None = None) -> pd.Series:
    cols = [c for c in (cols or mask.columns) if c in mask.columns]
    s = sleeves.reindex(columns=cols).fillna(0.0)
    m = mask[cols]
    n = m.sum(axis=1).replace(0, np.nan)
    return (s.sum(axis=1) / n).fillna(0.0)


def hac_t(x: pd.Series, lag: int = 10) -> float:
    x = x.dropna()
    if len(x) < 50 or x.std() == 0:
        return float("nan")
    r = sm.OLS(x.to_numpy(), np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lag})
    return float(r.tvalues[0])


def series_stats(x: pd.Series, lag: int = 10) -> dict:
    x = x[x != 0] if (x == 0).mean() > 0.9 else x
    if len(x) < 30:
        return {"days": int(len(x))}
    eq = x.cumsum()
    dd = float((eq - eq.cummax()).min())
    return {"days": int(len(x)), "ann_ret": float(x.mean() * 252), "ann_vol": float(x.std() * math.sqrt(252)),
            "sharpe": float(x.mean() / x.std() * math.sqrt(252)) if x.std() > 0 else np.nan, "hac_t": hac_t(x, lag),
            "max_dd_logsum": dd, "cvar95_daily": float(x[x <= x.quantile(0.05)].mean()), "worst_week": float(x.rolling(5).sum().min())}


def trade_stats(t: pd.DataFrame, col: str = "R", block: int = 10, reps: int = 2000, seed: int = 7) -> dict:
    t = t.dropna(subset=[col])
    if len(t) < 20:
        return {"n": int(len(t))}
    g = t.groupby("report")[col].agg(["sum", "count"]).sort_index()
    sums, cnt = g["sum"].to_numpy(), g["count"].to_numpy()
    T = len(g)
    block = max(2, min(block, T // 10))       # small samples (holdout ~20 dates): short blocks, never 2 giant blocks
    rng = np.random.default_rng(seed)
    nb = max(1, T // block)
    boots = np.empty(reps)
    for i in range(reps):
        st = rng.integers(0, max(T - block, 1), nb)
        ix = (st[:, None] + np.arange(block)[None, :]).ravel()
        ix = ix[ix < T]
        boots[i] = sums[ix].sum() / cnt[ix].sum()
    m = float(t[col].mean())
    return {"n": int(len(t)), "dates": int(T), "mean_R": m, "median_R": float(t[col].median()), "hit": float((t[col] > 0).mean()),
            "p_pos": float((boots <= 0).mean()), "p_neg": float((boots >= 0).mean()),
            "ci95": [float(np.quantile(boots - boots.mean() + m, 0.025)), float(np.quantile(boots - boots.mean() + m, 0.975))],
            "long_n": int((t.side > 0).sum()), "long_mean": float(t.loc[t.side > 0, col].mean()) if (t.side > 0).any() else np.nan,
            "short_n": int((t.side < 0).sum()), "short_mean": float(t.loc[t.side < 0, col].mean()) if (t.side < 0).any() else np.nan}


def trades_R(t: pd.DataFrame, h: int, mult_cost: float = 1.0, ycol: str | None = None) -> pd.DataFrame:
    t = t.copy()
    ycol = ycol or f"y{h}"
    cf = np.array([cost_frac(tk, pr, h, mult_cost) for tk, pr in zip(t.ticker, t.price_e)])
    t["cost_R"] = cf / (t.sigma_e.to_numpy() * math.sqrt(h))
    t["R"] = t.side * t[ycol] - t.cost_R
    return t


# ------------------------------------------------------------------------------------------------- sign-learned book
def learned_sides(p: pd.DataFrame, h: int, k: float = 1.5) -> pd.DataFrame:
    """side = sign(b_class,h) x sign(L) when |L| > k; b from the within-class FE OLS on rows with exit_h < Jan 1 of the
    trade year and report >= 2006-06 (primary features); trading from 2009."""
    out = []
    for yr in range(2009, 2027):
        y0 = pd.Timestamp(f"{yr}-01-01")
        test = p[(p.entry >= y0) & (p.entry < pd.Timestamp(f"{yr + 1}-01-01")) & (p.L.abs() > k)]
        train = p[(p[f"exit{h}"] < y0) & p[f"y{h}"].notna() & p.L.notna()]
        for c, g in test.groupby("cls"):
            tr = train[train.cls == c]
            if len(tr) < 200:
                continue
            y, X, _ = within(tr, f"y{h}", ["L"])
            b = float((X[:, 0] @ y) / (X[:, 0] @ X[:, 0]))
            gg = g.copy()
            gg["side"] = np.sign(b) * np.sign(gg.L)
            gg["b_train"] = b
            out.append(gg)
    return pd.concat(out) if out else pd.DataFrame()


def seg_of(t: pd.DataFrame, h: int) -> pd.Series:
    return t[f"seg{h}"]


# ----------------------------------------------------------------------------------------------------------- run H6
def run_books(p: pd.DataFrame, D: Daily) -> dict:
    mask = universe_mask(D, p)
    res, daily_cols = {}, {}
    defs = []
    for k in (1.0, 1.5, 2.0):
        for h in HORIZONS:
            defs.append((f"FADE-{k}-h{h}", h, lambda d, k=k: d[d.L.abs() > k].assign(side=lambda x: -np.sign(x.L))))
            defs.append((f"FOLLOW-{k}-h{h}", h, lambda d, k=k: d[d.L.abs() > k].assign(side=lambda x: np.sign(x.L))))
    for h in (3, 5, 10):
        defs.append((f"CHANGE-fade-h{h}", h, lambda d: d[d.D1.abs() > 1.5].assign(side=lambda x: -np.sign(x.D1))))
    for h in (5, 21):
        defs.append((f"LEARNED-h{h}", h, lambda d, h=h: learned_sides(d, h)))
    pp = p[p.cls != "crypto"]
    for name, h, fn in defs:
        t = fn(pp.dropna(subset=["L", "sigma_e", "price_e"]))
        if t.empty:
            continue
        t = trades_R(t, h)
        r = {}
        for seg in ("llm_in_sample", "clean_holdout"):
            r[seg] = trade_stats(t[t[f"seg{h}"] == seg])
        r["WF"] = trade_stats(t[(t[f"seg{h}"] == "llm_in_sample") & (t.entry >= WF0)])
        r["S-1.5x"] = trade_stats(trades_R(t, h, 1.5)[lambda x: x[f"seg{h}"] == "llm_in_sample"])
        r["S-fri"] = trade_stats(t.assign(R=t.side * t[f"y{h}_fri"] - t.cost_R)[lambda x: x[f"seg{h}"] == "llm_in_sample"])
        r["V-etf"] = trade_stats(t.assign(R=t.side * t[f"y{h}_etf"] - t.cost_R)[lambda x: x[f"seg{h}"] == "llm_in_sample"])
        by_cls = {c: trade_stats(t[(t[f"seg{h}"] == "llm_in_sample") & (t.cls == c)], reps=500) for c in CLASSES}
        r["by_class_IS"] = by_cls
        sl = book(t, D, h)
        port = portfolio(sl, mask)
        port = port[port.index >= BOOK0]          # first primary-feature trades (L needs 52 reports from 2006-06)
        r["daily_IS"] = series_stats(port[port.index < CUTOFF])
        r["daily_WF"] = series_stats(port[(port.index >= WF0) & (port.index <= WF1)])
        r["daily_HO"] = series_stats(port[port.index >= CUTOFF], lag=5)
        r["n_trades"] = int(len(t))
        res[name] = r
        daily_cols[name] = port
        if name in ("FADE-1.5-h21", "FOLLOW-1.5-h21", "FADE-1.5-h5", "FOLLOW-1.5-h5", "LEARNED-h21", "LEARNED-h5", "CHANGE-fade-h5"):
            REP.mkdir(parents=True, exist_ok=True)
            cum = pd.DataFrame({"portfolio": port.cumsum()})
            for c in CLASSES:
                cum[f"class_{c}"] = portfolio(sl, mask, [tk for tk in sl.columns if UNIVERSE[tk][0] == c])[lambda x: x.index >= BOOK0].cumsum()
            for tk in sl.columns:
                cum[tk] = sl[tk][sl.index >= BOOK0].cumsum()
            cum = cum[cum.index >= "2006-06-01"]
            cum.iloc[::5].round(5).to_csv(REP / f"cum_{name}.csv", index_label="date")
            t[["ticker", "cls", "report", "entry", "side", "L", "D1", f"y{h}", "cost_R", "R", f"seg{h}"]].to_csv(REP / f"trades_{name}.csv", index=False)
        print(name, r["llm_in_sample"].get("mean_R"), r["daily_IS"].get("sharpe"), flush=True)
    M = pd.DataFrame(daily_cols)
    M_is = M[(M.index < CUTOFF) & (M.index >= "2009-01-01")]
    grid = [c for c in M.columns if not c.startswith("LEARNED")]
    sr_d = (M_is.mean() / M_is.std())
    var_sr = float(sr_d.var())
    for name in res:
        x = M_is[name].to_numpy()
        res[name]["dsr"] = deflated_sharpe(x, N_COTX, var_sr, periods=252)
    res["_pbo_grid_plus_learned"] = pbo_cscv(M_is.to_numpy())
    res["_pbo_grid"] = pbo_cscv(M_is[grid].to_numpy())
    # Holm over the 27 grid books on the IS one-sided p (positive)
    gp = [res[g]["llm_in_sample"].get("p_pos", 1.0) for g in grid]
    for g, a in zip(grid, holm(gp)):
        res[g]["holm_p_pos_IS"] = a
    gn = [res[g]["llm_in_sample"].get("p_neg", 1.0) for g in grid]
    for g, a in zip(grid, holm(gn)):
        res[g]["holm_p_neg_IS"] = a
    M.round(7).to_parquet(OUT / "books_daily.parquet")
    return res


# ----------------------------------------------------------------------------------------------------------- run H7
def pair_frame(a: str, b: str, p: pd.DataFrame, D: Daily, etf: tuple[str, str] | None = None) -> pd.DataFrame:
    if etf:
        ra = np.log(px(etf[0]).close).diff()
        rb = np.log(px(etf[1]).close).diff()
    else:
        ra, rb = D.r[a], D.r[b]
    j = pd.concat([ra.rename("a"), rb.rename("b")], axis=1, join="inner").dropna()
    s = j.a - j.b
    lvl = s.cumsum()
    from ai_trader.research.cotx_data import ewma_sigma

    sig = ewma_sigma(s)
    value = (lvl - lvl.rolling(260, min_periods=130).mean()) / lvl.rolling(260, min_periods=130).std()
    mom = (lvl - lvl.shift(20)) / (sig * math.sqrt(20))
    dates = j.index.to_numpy()
    fa = p[p.ticker == a][["report", "release", "L", "D4", "cls"]].rename(columns={"L": "La", "D4": "D4a"})
    fb = p[p.ticker == b][["report", "L", "D4"]].rename(columns={"L": "Lb", "D4": "D4b"})
    f = fa.merge(fb, on="report").dropna(subset=["La", "Lb"])
    e = np.searchsorted(dates, f.release.to_numpy(dtype="datetime64[ns]"), side="right")
    ok = e < len(dates)
    f, e = f[ok].copy(), e[ok]
    f["entry"] = dates[e]
    f["dL"] = f.La - f.Lb
    f["dD4"] = f.D4a - f.D4b
    f["value"] = value.to_numpy()[e]
    f["mom"] = mom.to_numpy()[e]
    f["sig_e"] = sig.to_numpy()[e]
    cs = np.concatenate([[0.0], np.cumsum(s.to_numpy())])
    for h in HORIZONS:
        y = np.full(len(e), np.nan)
        ex = np.full(len(e), np.datetime64("NaT"), dtype="datetime64[ns]")
        for i, ei in enumerate(e):
            if ei + h < len(dates) and f.sig_e.iloc[i] > 0:
                y[i] = (cs[ei + h + 1] - cs[ei + 1]) / (f.sig_e.iloc[i] * math.sqrt(h))
                ex[i] = dates[ei + h]
        f[f"s{h}"] = y
        f[f"exit{h}"] = ex
        f[f"seg{h}"] = np.where(f.entry >= CUTOFF, "clean_holdout", np.where(pd.to_datetime(f[f"exit{h}"]) < CUTOFF, "llm_in_sample", "purged"))
    f["pair"] = f"{a}/{b}"
    f["a"], f["b"] = a, b
    f["price_a"] = [D_close(a, d) for d in f.entry]
    f["price_b"] = [D_close(b, d) for d in f.entry]
    return f


_CLOSE = None


def D_close(tk: str, d) -> float:
    global _CLOSE
    if _CLOSE is None:
        _CLOSE = pd.read_parquet(OUT / "daily_close.parquet")
    s = _CLOSE[tk].dropna()
    i = s.index.searchsorted(d, side="right") - 1
    return float(s.iloc[i]) if i >= 0 else np.nan


def ols_nw(y: np.ndarray, X: np.ndarray, h: int, names: list[str]) -> dict:
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    if ok.sum() < 60:
        return {"n": int(ok.sum())}
    Xc = sm.add_constant(X[ok])
    r = sm.OLS(y[ok], Xc).fit(cov_type="HAC", cov_kwds={"maxlags": lag_for(h, ok.sum())})
    out = {"n": int(ok.sum()), "r2": float(r.rsquared), "coef": {nm: {"est": float(r.params[i + 1]), "t": float(r.tvalues[i + 1]),
                                                                       "p": float(r.pvalues[i + 1])} for i, nm in enumerate(names)}}
    try:
        hub = sm.RLM(y[ok], Xc, M=sm.robust.norms.HuberT()).fit()
        lad = sm.QuantReg(y[ok], Xc).fit(q=0.5, max_iter=2000)
        out["huber_t"] = {nm: float(hub.tvalues[i + 1]) for i, nm in enumerate(names)}
        out["lad_t"] = {nm: float(lad.tvalues[i + 1]) for i, nm in enumerate(names)}
    except Exception:  # noqa: BLE001
        pass
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    out["vif"] = [float(variance_inflation_factor(Xc, i)) for i in range(1, Xc.shape[1])]
    return out


def run_pairs(p: pd.DataFrame, D: Daily) -> dict:
    regs = ["dL", "dD4", "value", "mom"]
    frames = {f"{a}/{b}": pair_frame(a, b, p, D) for a, b in PAIRS}
    allp = pd.concat(frames.values(), ignore_index=True)
    allp.to_parquet(OUT / "pairs_panel.parquet")
    res = {"cells": {}, "pooled": {}, "books": {}, "etf": {}}
    pvals, keys = [], []
    for pr, f in frames.items():
        for h in HORIZONS:
            is_ = f[f[f"seg{h}"] == "llm_in_sample"]
            ho = f[f[f"seg{h}"] == "clean_holdout"]
            c = {"IS": ols_nw(is_[f"s{h}"].to_numpy(float), is_[regs].to_numpy(float), h, regs),
                 "WF": ols_nw(is_[is_.entry >= WF0][f"s{h}"].to_numpy(float), is_[is_.entry >= WF0][regs].to_numpy(float), h, regs)}
            hb = ho.dropna(subset=[f"s{h}", *regs])
            if len(hb) >= 10:
                r = sm.OLS(hb[f"s{h}"].to_numpy(), sm.add_constant(hb[regs].to_numpy())).fit(cov_type="HAC", cov_kwds={"maxlags": math.ceil(h / 5) + 1})
                c["HO"] = {"n": int(len(hb)), "coef": {nm: {"est": float(r.params[i + 1]), "t": float(r.tvalues[i + 1])} for i, nm in enumerate(regs)}}
            res["cells"][f"{pr}|h{h}"] = c
            for ft in ("dL", "dD4"):
                pvals.append(c["IS"].get("coef", {}).get(ft, {}).get("p", 1.0))
                keys.append(f"{pr}|h{h}|{ft}")
    adj = holm(pvals)
    res["holm96"] = {k: {"p": p_, "p_holm": a} for k, p_, a in zip(keys, pvals, adj)}
    res["n_raw_p05"] = int(sum(x < 0.05 for x in pvals))
    res["binom_p_excess"] = float(stats.binom.sf(res["n_raw_p05"] - 1, len(pvals), 0.05))
    # pooled pair panel (pair FE, DK)
    allp2 = allp.rename(columns={"pair": "ticker"})
    pp_p, pp_k = [], []
    for h in HORIZONS:
        is_ = allp2[allp2[f"seg{h}"] == "llm_in_sample"]
        f = dk_ols(is_, f"s{h}", regs, h)
        res["pooled"][f"h{h}"] = {k: v for k, v in f.items() if not k.startswith("_")}
        ho = allp2[allp2[f"seg{h}"] == "clean_holdout"]
        fh = dk_ols(ho, f"s{h}", regs, h)
        res["pooled"][f"h{h}_HO"] = {k: v for k, v in fh.items() if not k.startswith("_")}
        for ft in ("dL", "dD4"):
            pp_p.append(f.get("coef", {}).get(ft, {}).get("p", 1.0))
            pp_k.append(f"h{h}|{ft}")
    res["pooled_holm8"] = dict(zip(pp_k, holm(pp_p)))
    # ETF robustness for three pairs
    for (a, b), etf in PAIR_ETF.items():
        try:
            f = pair_frame(a, b, p, D, etf)
        except Exception as e:  # noqa: BLE001
            res["etf"][f"{a}/{b}"] = str(e)[:80]
            continue
        for h in HORIZONS:
            is_ = f[f[f"seg{h}"] == "llm_in_sample"]
            res["etf"][f"{a}/{b}|h{h}"] = ols_nw(is_[f"s{h}"].to_numpy(float), is_[regs].to_numpy(float), h, regs)
    # walk-forward pair books
    daily = {}
    for pr, f in frames.items():
        for h in (5, 21):
            trades = []
            for yr in range(2009, 2027):
                y0 = pd.Timestamp(f"{yr}-01-01")
                tr = f[(pd.to_datetime(f[f"exit{h}"]) < y0)].dropna(subset=[f"s{h}", *regs])
                te = f[(f.entry >= y0) & (f.entry < pd.Timestamp(f"{yr + 1}-01-01"))].dropna(subset=regs)
                if len(tr) < 150 or te.empty:
                    continue
                m = sm.OLS(tr[f"s{h}"].to_numpy(), sm.add_constant(tr[regs].to_numpy())).fit()
                pred = m.predict(sm.add_constant(te[regs].to_numpy(), has_constant="add"))
                te = te.assign(pred=pred)
                te = te[te.pred.abs() > 0.1]
                trades.append(te.assign(side=np.sign(te.pred)))
            if not trades:
                continue
            t = pd.concat(trades)
            ca = np.array([cost_frac(a_, pa, h) for a_, pa in zip(t.a, t.price_a)])
            cb = np.array([cost_frac(b_, pb, h) for b_, pb in zip(t.b, t.price_b)])
            # legs vol-balanced in log space: unit notional per leg ~ 1/2 each of the spread exposure; cost in spread R
            t["cost_R"] = (ca + cb) / 2 * math.sqrt(2) / (t.sig_e * math.sqrt(h))
            t["R"] = t.side * t[f"s{h}"] - t.cost_R
            t["report"] = t["report"]
            r = {seg: trade_stats(t[t[f"seg{h}"] == seg], reps=1000) for seg in ("llm_in_sample", "clean_holdout")}
            r["WF"] = trade_stats(t[(t[f"seg{h}"] == "llm_in_sample") & (t.entry >= WF0)], reps=1000)
            r["S-1.5x"] = trade_stats(t.assign(R=t.side * t[f"s{h}"] - 1.5 * t.cost_R)[lambda x: x[f"seg{h}"] == "llm_in_sample"], reps=500)
            res["books"][f"{pr}|h{h}"] = r
            # daily pair P&L in spread vol units scaled to 10 % ann: approximated per trade spread over the hold
            dd = t.groupby("entry").R.mean() * (VOL_TGT / math.sqrt(252 / h)) / math.ceil(h / 5)
            daily[f"{pr}|h{h}"] = dd
    if daily:
        M = pd.DataFrame(daily).sort_index().fillna(0.0)
        M.cumsum().round(5).to_csv(REP / "cum_pair_books.csv", index_label="entry")
        Mi = M[M.index < CUTOFF]
        sr = Mi.mean() / Mi.std()
        for k in daily:
            res["books"][k]["dsr"] = deflated_sharpe(Mi[k].to_numpy(), N_COTX, float(sr.var()), periods=52)
        res["books_pbo"] = pbo_cscv(Mi.to_numpy())
    return res


def run() -> dict:
    p = pd.read_parquet(OUT / "panel.parquet")
    D = Daily()
    REP.mkdir(parents=True, exist_ok=True)
    out = {"books": run_books(p, D)}
    out["pairs"] = run_pairs(p, D)
    (OUT / "stage2.json").write_text(json.dumps(out, indent=1, default=float))
    return out


if __name__ == "__main__":
    run()
