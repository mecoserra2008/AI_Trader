"""PAPERX Phase 2: three published low/mid-frequency effects, tested as registered (research/hypotheses_pending/PAPERX.yaml).

    uv run python -m ai_trader.research.paperx_study run        # all blocks -> data/research/paperx/results.json
    uv run python -m ai_trader.research.paperx_study record     # append verdicts to research/hypotheses_results.jsonl

Blocks
  PX-TS   multi-asset time-series momentum (Hurst, Ooi & Pedersen 2017) on the underlyings of the Bybit TradFi perps + BTC/ETH
  PX-TOM  turn of the month (McConnell & Xu 2008; Etula et al. 2020) on QQQ/IWM, BTC as a mechanism placebo
  PX-BAB  betting against beta (Frazzini & Pedersen 2014; Novy-Marx & Velikov 2022 check) on the lake crypto perps

Point in time: every price enters the US-close panel only once its known_ts has passed (FX and crypto daily closes are
known at 00:00 UTC of the next day, so at a US close t the latest usable FX/crypto close is that of day t-1). Signals at
close t are traded at close t+1 and earn from t+1 (rgm_core.backtest, lag 2). Signals are computed on the full history
and P&L is split by date at research.knowledge_cutoff (2026-07-01) afterwards.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research import paperx_data as D
from ai_trader.research import rgm_core as G

ROOT = D.ROOT
OUT = D.BASE
CUTOFF = pd.Timestamp("2026-07-01")
END = pd.Timestamp("2026-12-16")
COST_TRADFI = 2.75 + 2.0   # bp per side: Bybit TradFi taker + slippage (config/fees.yaml)
COST_CRYPTO = 5.5 + 2.0    # bp per side: Bybit crypto taker + slippage
LOOKBACKS = (21, 63, 252)


# ===================================================================================================== shared helpers
def known_at_us_close(tk: str, d: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """known_ts of the daily closes of `tk` (naive UTC)."""
    if tk in D.CRYPTO or tk in D.FX:
        return d + pd.Timedelta(days=1)
    return (d + pd.Timedelta(hours=16)).tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)


def us_close_panel(tickers, cal: pd.DatetimeIndex) -> pd.DataFrame:
    """Close of each ticker as known at each US close in `cal` (as-of join on known_ts; never a later close)."""
    C = D.load_closes(tickers)
    stamps = known_at_us_close("QQQ", cal)
    out = {}
    for tk in tickers:
        s = C[tk].dropna()
        k = pd.Series(s.to_numpy(), index=known_at_us_close(tk, s.index)).sort_index()
        k = k[~k.index.duplicated(keep="last")]
        pos = k.index.searchsorted(stamps, side="right") - 1
        v = np.where(pos >= 0, k.to_numpy()[np.clip(pos, 0, None)], np.nan)
        # an asset that stopped printing (none here) would be carried; limit staleness to 5 calendar days
        last_t = np.where(pos >= 0, k.index.to_numpy()[np.clip(pos, 0, None)], np.datetime64("NaT", "ns"))
        stale = (stamps.to_numpy() - last_t) > np.timedelta64(5, "D")
        v[stale] = np.nan
        out[tk] = v
    return pd.DataFrame(out, index=cal)


def crypto_funding_on_cal(cal: pd.DatetimeIndex) -> pd.DataFrame:
    """Realised Bybit funding of BTCUSDT / ETHUSDT summed over each US-close interval (same as-of clock as prices)."""
    F = pd.read_parquet(OUT / "lake_funding.parquet")
    stamps = known_at_us_close("QQQ", cal)
    out = {}
    for tk, sym in (("BTC-USD", "BTCUSDT"), ("ETH-USD", "ETHUSDT")):
        f = F[sym].fillna(0.0)
        cum = f.cumsum()
        k = pd.Series(cum.to_numpy(), index=f.index + pd.Timedelta(days=1))  # day d's settlements known by d+1 00:00
        pos = k.index.searchsorted(stamps, side="right") - 1
        v = np.where(pos >= 0, k.to_numpy()[np.clip(pos, 0, None)], 0.0)
        s = pd.Series(v, index=cal).diff().fillna(0.0)
        first = f[f != 0].index.min()
        s[stamps <= first + pd.Timedelta(days=1)] = np.nan  # before Bybit funding exists: cash rate instead
        out[tk] = s
    return pd.DataFrame(out)


def perf(x: pd.Series, ppy: float = 252.0) -> dict:
    a = pd.Series(x).dropna()
    if len(a) < 20 or a.std() == 0:
        return {"n": int(len(a))}
    cum = a.cumsum()
    nw = G.nw_mean(a, 10)
    return {"n": int(len(a)), "ann_ret": float(a.mean() * ppy), "ann_vol": float(a.std() * math.sqrt(ppy)),
            "sharpe": float(a.mean() / a.std() * math.sqrt(ppy)), "t": nw["t"],
            "p_one_sided": float(1 - _ncdf(nw["t"])) if np.isfinite(nw["t"]) else None,
            "maxdd": float((cum - cum.cummax()).min())}


def _ncdf(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def segs(x: pd.Series) -> dict[str, pd.Series]:
    x = x[x.index <= END]
    return {"llm_in_sample": x[x.index < CUTOFF], "clean_holdout": x[x.index >= CUTOFF]}


def seg_perf(x: pd.Series, ppy: float = 252.0) -> dict:
    return {k: perf(v, ppy) for k, v in segs(x).items()}


def turnover(W: pd.DataFrame, ppy: float) -> float:
    """Annual one-way turnover (sum |dw| per year, in units of capital) of the held weights."""
    H = W.ffill().fillna(0.0)
    return float(H.diff().abs().sum(axis=1).mean() * ppy)


def v0_cells(px: pd.Series, bar_hours: float = 24.0) -> pd.Series:
    """v0 regime cell of a daily price series (same labeller as the desk; EWMA sigma as sigma_next)."""
    import polars as pl

    from ai_trader.research import regimes

    s = px.dropna()
    r = np.log(s).diff()
    sig = np.sqrt((r ** 2).ewm(alpha=0.06, min_periods=20).mean())
    ev = s.index
    fr = pl.DataFrame({"event_ts": ev.to_pydatetime(), "close_ts": (ev + pd.Timedelta(hours=bar_hours)).to_pydatetime(),
                       "close": s.to_numpy(float), "sigma_next": sig.to_numpy(float)})
    lab = regimes.label(fr, bar_hours=bar_hours)
    return pd.Series(lab["cell"].to_list(), index=ev)


def by_cell(pnl: pd.Series, cells: pd.Series, ppy: float) -> dict:
    c = cells.reindex(pnl.index).shift(1)  # the cell known at the start of the P&L day
    out = {}
    for seg, x in segs(pnl).items():
        cc = c.reindex(x.index)
        out[seg] = {k: {"n": int(len(v)), "ann_ret": float(v.mean() * ppy), "t": G.nw_mean(v, 10)["t"]}
                    for k, v in x.groupby(cc) if len(v) >= 20}
    return out


def verdict(res: dict, key: str = "p_one_sided") -> str:
    ins, hol = res["llm_in_sample"], res["clean_holdout"]
    if ins.get("n", 0) < 20 or ins.get("ann_ret") is None:
        return "inconclusive"
    if ins["ann_ret"] <= 0:
        return "contradicts"
    return "supports" if ins["t"] > 1.645 else "inconclusive"


def holdout_verdict(res: dict) -> str:
    h = res["clean_holdout"]
    if h.get("n", 0) < 20 or h.get("ann_ret") is None:
        return "inconclusive"
    if h["ann_ret"] <= 0:
        return "contradicts"
    return "supports" if h["t"] > 1.645 else "inconclusive"


# ========================================================================================================== PX-TS
def ts_panel():
    tick = list(D.U14)
    base = D.load_closes(["QQQ", "IWM", "GLD", "TLT"])
    cal = base.dropna(how="all").index
    cal = cal[(cal >= pd.Timestamp("1999-03-10")) & (cal <= END)]
    P = us_close_panel(tick, cal)
    r = G.returns(P)
    rf = D.daily_rf(cal)
    fund = crypto_funding_on_cal(cal)
    x = r.copy()
    for tk in tick:
        if tk in D.FX:
            continue  # FX spot without carry (registered limitation)
        if tk in D.CRYPTO:
            f = fund[tk]
            x[tk] = r[tk] - f.where(f.notna(), rf)
        else:
            x[tk] = r[tk] - rf
    return P, r, x, rf


def ts_signal(x: pd.DataFrame, lookbacks=LOOKBACKS) -> pd.DataFrame:
    live = x.notna().cumsum() >= 252
    acc = sum(np.sign(x.rolling(k, min_periods=k).sum()) for k in lookbacks) / len(lookbacks)
    return acc.where(live)


def month_end_dates(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(idx, index=idx)
    return pd.DatetimeIndex(s.groupby(idx.to_period("M")).max().values)


def ts_book(x: pd.DataFrame, tickers, dates, lookbacks=LOOKBACKS, long_only=False, cost_mult=1.0):
    xs = x[list(tickers)]
    sig = ts_signal(xs, lookbacks)
    if long_only:
        sig = (sig.notna()).astype(float).where(sig.notna())
    sigma = G.ewma_sigma(xs) * math.sqrt(252)
    raw = (sig / sigma).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    W = G.vol_target(raw, xs.fillna(0.0), dates)
    cost = {tk: (COST_CRYPTO if tk in D.CRYPTO else COST_TRADFI) * cost_mult for tk in tickers}
    bt = G.backtest(W, xs, cost)
    return W, bt


def run_ts() -> dict:
    P, r, x, rf = ts_panel()
    me, we = month_end_dates(x.index), G.week_end_dates(x.index)
    allt, tradfi = list(D.U14), [t for t in D.U14 if t not in D.CRYPTO]
    books = {
        "M_all": ts_book(x, allt, me),
        "M_tradfi": ts_book(x, tradfi, me),
        "M_all_2x": ts_book(x, allt, me, cost_mult=2.0),
        "W_all": ts_book(x, allt, we),
        "M_longonly_rp": ts_book(x, allt, me, long_only=True),
    }
    for k in LOOKBACKS:  # exploratory single-lookback variants, only for PBO / DSR of the family
        books[f"M_all_k{k}"] = ts_book(x, allt, me, lookbacks=(k,))
    out = {"universe": {tk: D.U14[tk] for tk in allt},
           "first_live": {tk: str(x[tk].dropna().index[252].date()) if x[tk].notna().sum() > 252 else None for tk in allt}}
    res = {}
    for name, (W, bt) in books.items():
        res[name] = {"net": seg_perf(bt.net), "gross": seg_perf(bt.gross),
                     "cost_ann": {k: float(v.mean() * 252) for k, v in segs(bt.cost).items()},
                     "turnover_ann": turnover(W.reindex(x.index), 252), "mean_gross_expo": float(bt.expo[bt.expo > 0].mean())}
    out["books"] = res
    # convexity (H-PAPERX-4): monthly net of M_all on monthly long-only RP return and its square, NW(3)
    net_m = books["M_all"][1].net.groupby(x.index.to_period("M")).sum()
    bench_m = books["M_longonly_rp"][1].net.groupby(x.index.to_period("M")).sum()
    df = pd.concat([net_m.rename("y"), bench_m.rename("b")], axis=1)
    df = df[(df.y != 0) | (df.b != 0)]
    ins = df[df.index.to_timestamp() < CUTOFF]
    out["convexity"] = {"llm_in_sample": _ols_nw(ins.y, ins[["b"]].assign(b2=ins.b ** 2), 3),
                        "clean_holdout": _ols_nw(df[df.index.to_timestamp() >= CUTOFF].y,
                                                 df[df.index.to_timestamp() >= CUTOFF][["b"]].assign(b2=lambda d: d.b ** 2), 1)}
    # correlation with the long-only baseline and with crypto trend context
    m_all = books["M_all"][1].net
    out["corr_with_longonly"] = {k: float(v.corr(books["M_longonly_rp"][1].net.reindex(v.index))) for k, v in segs(m_all).items()}
    # family deflation: the 4 registered books + 3 single-lookback variants (7 trials); also N=30 (all trend trials here)
    fam = ["M_all", "M_tradfi", "W_all", "M_all_2x", "M_all_k21", "M_all_k63", "M_all_k252"]
    M = pd.concat([books[k][1].net.rename(k) for k in fam], axis=1)
    Mi = M[(M.index < CUTOFF) & (M.index >= pd.Timestamp("2005-01-01"))]
    srs = (Mi.mean() / Mi.std()).to_numpy()
    from ai_trader.research.econ_gate import deflated_sharpe, pbo_cscv

    var_sr = float(np.var(srs, ddof=1))
    out["dsr"] = {"N7": deflated_sharpe(Mi["M_all"].to_numpy(), 7, var_sr, 252),
                  "N30": deflated_sharpe(Mi["M_all"].to_numpy(), 30, var_sr, 252)}
    out["pbo"] = pbo_cscv(Mi.drop(columns=["M_all_2x"]).to_numpy(), 16)
    # 2005-2026 by decade-ish blocks (stability), net Sharpe of M_all
    net = m_all[m_all.index < CUTOFF]
    out["by_period"] = {f"{a}-{b}": perf(net[(net.index.year >= a) & (net.index.year <= b)])
                        for a, b in ((2000, 2007), (2008, 2012), (2013, 2017), (2018, 2022), (2023, 2026))}
    # per-asset contribution (in-sample, held weights x excess returns, net of nothing)
    H = books["M_all"][0].reindex(x.index).ffill().fillna(0.0).shift(2)
    contrib = (H * x.fillna(0.0))
    out["asset_contrib_ann"] = {seg: {tk: float(v[tk].mean() * 252) for tk in allt} for seg, v in
                                (("llm_in_sample", contrib[contrib.index < CUTOFF]), ("clean_holdout", contrib[contrib.index >= CUTOFF]))}
    # regime breakdown: v0 cell of the equal-weight long-only basket (daily labeller)
    bench_px = np.exp(books["M_longonly_rp"][1].net.cumsum())
    out["by_cell"] = by_cell(m_all, v0_cells(bench_px), 252)
    # current positions (for the forward test) at the last month end
    W = books["M_all"][0]
    out["last_weights"] = {"date": str(W.index[-1].date()), "w": {k: round(float(v), 4) for k, v in W.iloc[-1].items()}}
    out["_series"] = {k: books[k][1].net for k in ("M_all", "M_tradfi", "W_all", "M_all_2x", "M_longonly_rp")}
    return out


def _ols_nw(y: pd.Series, X: pd.DataFrame, lags: int) -> dict:
    y = pd.Series(y).astype(float)
    if len(y) < 8:
        return {"n": int(len(y))}
    Z = np.column_stack([np.ones(len(y)), X.to_numpy(float)])
    Y = y.to_numpy(float)
    XtX = np.linalg.inv(Z.T @ Z)
    b = XtX @ Z.T @ Y
    g = Z * (Y - Z @ b)[:, None]
    S = g.T @ g
    for k in range(1, min(lags, len(y) - 1) + 1):
        Gk = g[k:].T @ g[:-k]
        S += (1 - k / (lags + 1)) * (Gk + Gk.T)
    V = XtX @ S @ XtX
    names = ["const"] + list(X.columns)
    return {"n": int(len(y)), "coef": dict(zip(names, map(float, b))), "t": dict(zip(names, map(float, b / np.sqrt(np.diag(V)))))}


# ========================================================================================================= PX-TOM
def tom_flags(cal: pd.DatetimeIndex) -> pd.DataFrame:
    """Day offset relative to the month turn on a trading calendar: -1 = last day of month, +1..+3 = first days."""
    s = pd.Series(np.arange(len(cal)), index=cal)
    per = cal.to_period("M")
    first_pos = s.groupby(per).transform("min").to_numpy()
    last_pos = s.groupby(per).transform("max").to_numpy()
    pos = s.to_numpy()
    after = pos - first_pos + 1           # 1 = first trading day of the month
    before = pos - last_pos - 1           # -1 = last trading day of the month
    off = np.where(after <= 5, after, np.where(before >= -5, before, 0))
    tom = ((after <= 3) | (before == -1)).astype(int)
    return pd.DataFrame({"off": off, "tom": tom}, index=cal)


def tom_strategy(x: pd.Series, flags: pd.DataFrame, cost_bp: float, mult: float = 1.0) -> pd.Series:
    """Long 1x on TOM return days only; one entry (close of day -2) and one exit (close of day +3) per month."""
    t = flags.tom.reindex(x.index).fillna(0)
    pnl = t * x.fillna(0.0)
    entries = (t.diff() == 1)  # first TOM return day: the entry trade was at the previous close
    exits = (t.diff() == -1)   # first non-TOM day: the exit trade was at the previous close (charge on that close)
    c = cost_bp * mult / 1e4
    cost = pd.Series(0.0, index=x.index)
    cost[entries] += c
    cost[exits.shift(-1, fill_value=False)] += c  # exit charged on the last TOM day (close of +3)
    return pnl - cost


def run_tom() -> dict:
    eq = ["QQQ", "IWM"]
    C = D.load_closes(eq)
    cal = C.dropna(how="all").index
    cal = cal[cal <= END]
    rf = D.daily_rf(cal)
    r = G.returns(C.reindex(cal))
    x = r.sub(rf, axis=0)
    basket = x.mean(axis=1, skipna=True)
    fl = tom_flags(cal)
    out = {"n_months": int(cal.to_period("M").nunique())}
    reg = {}
    for seg, b in segs(basket.dropna()).items():
        reg[seg] = G.nw_diff(b, fl.tom.reindex(b.index), 10)
        reg[seg]["p_one_sided"] = float(1 - _ncdf(reg[seg]["t"])) if np.isfinite(reg[seg]["t"]) else None
        reg[seg]["mean_tom_bp"] = float(b[fl.tom.reindex(b.index) == 1].mean() * 1e4)
        reg[seg]["mean_other_bp"] = float(b[fl.tom.reindex(b.index) == 0].mean() * 1e4)
    out["basket_reg"] = reg
    out["per_asset"] = {tk: {seg: G.nw_diff(v, fl.tom.reindex(v.index), 10) for seg, v in segs(x[tk].dropna()).items()} for tk in eq}
    # long history: NASDAQCOM (price index, no dividends) minus DTB3, 1971+
    nq = D.fred("NASDAQCOM")
    nq = nq[nq.index <= END]
    nr = np.log(nq).diff().dropna()
    nr = nr - D.daily_rf(nr.index).reindex(nr.index).fillna(0.0)
    nfl = tom_flags(nr.index)
    out["nasdaqcom"] = {seg: G.nw_diff(v, nfl.tom.reindex(v.index), 10) for seg, v in segs(nr).items()}
    out["nasdaqcom_by_period"] = {f"{a}-{b}": G.nw_diff(nr[(nr.index.year >= a) & (nr.index.year <= b)],
                                                         nfl.tom.reindex(nr.index)[(nr.index.year >= a) & (nr.index.year <= b)], 10)
                                  for a, b in ((1971, 1989), (1990, 2005), (2006, 2015), (2016, 2026))}
    # event profile (descriptive): mean excess return by day offset, in-sample
    bi = basket[basket.index < CUTOFF].dropna()
    out["profile_bp"] = {int(o): float(v.mean() * 1e4) for o, v in bi.groupby(fl.off.reindex(bi.index)) if o != 0}
    # strategy
    strat = tom_strategy(basket, fl, COST_TRADFI)
    strat2 = tom_strategy(basket, fl, COST_TRADFI, 2.0)
    always = basket.fillna(0.0)
    out["strategy"] = {"net": seg_perf(strat), "net_2x": seg_perf(strat2), "always_long": seg_perf(always),
                       "time_in_market": float(fl.tom.mean()), "legs_per_year": 24}
    # Jobson-Korkie-Memmel z for Sharpe(strat) vs Sharpe(always) in-sample
    a, b = strat[strat.index < CUTOFF].dropna(), always[always.index < CUTOFF].reindex(strat[strat.index < CUTOFF].dropna().index)
    out["strategy"]["jkm_z"] = _jkm(a.to_numpy(), b.to_numpy())
    # placebo BTC on the US calendar (as-of at the US close)
    P = us_close_panel(["BTC-USD", "GLD"], cal)
    rb = G.returns(P)
    out["placebo"] = {tk: {seg: G.nw_diff(v, fl.tom.reindex(v.index), 10) for seg, v in segs(rb[tk].dropna()).items()}
                      for tk in ("BTC-USD", "GLD")}
    out["by_cell"] = by_cell(strat, v0_cells(np.exp(basket.fillna(0).cumsum())), 252)
    out["_series"] = {"TOM": strat, "always": always}
    return out


def _jkm(a: np.ndarray, b: np.ndarray) -> float:
    n = len(a)
    if n < 30:
        return float("nan")
    sa, sb = a.std(ddof=1), b.std(ddof=1)
    ra, rb_ = a.mean() / sa, b.mean() / sb
    rho = np.corrcoef(a, b)[0, 1]
    v = (2 - 2 * rho + 0.5 * (ra ** 2 + rb_ ** 2 - 2 * ra * rb_ * rho ** 2)) / n
    return float((ra - rb_) / math.sqrt(v))


# ========================================================================================================= PX-BAB
def bab_inputs():
    C = pd.read_parquet(OUT / "lake_closes.parquet")
    F = pd.read_parquet(OUT / "lake_funding.parquet").reindex(C.index).fillna(0.0)
    idx = pd.date_range(C.index.min(), C.index.max(), freq="D")
    C = C.reindex(idx)
    r = np.log(C).diff()
    xr = r - F.reindex(idx).fillna(0.0)   # perp P&L of a long: price return minus funding paid
    return C, r, xr


def betas(r: pd.DataFrame, fp: bool = True) -> pd.DataFrame:
    live = r.notna().rolling(365, min_periods=1).sum() >= 365
    rr = r.where(live)
    m = rr.mean(axis=1, skipna=True)
    if fp:
        sd_i = r.rolling(365, min_periods=250).std()
        sd_m = m.rolling(365, min_periods=250).std()
        r3, m3 = r.rolling(3).sum(), m.rolling(3).sum()
        rho = r3.rolling(365, min_periods=250).corr(m3)
        b = 0.6 * rho.mul(sd_i).div(sd_m, axis=0) + 0.4
    else:
        cov = r.rolling(365, min_periods=250).cov(m)
        b = cov.div(m.rolling(365, min_periods=250).var(), axis=0)
    return b.where(live)


def bab_weights(B: pd.DataFrame, dates: pd.DatetimeIndex, fp: bool = True) -> pd.DataFrame:
    W = pd.DataFrame(0.0, index=dates, columns=B.columns)
    for d in dates:
        b = B.loc[d].dropna()
        if len(b) < 6:
            continue
        if fp:
            z = b.rank()
            dz = z - z.mean()
            wh, wl = dz.clip(lower=0), (-dz).clip(lower=0)
            wh, wl = wh / wh.sum(), wl / wl.sum()
        else:
            q = b.quantile([1 / 3, 2 / 3])
            lo, hi = b[b <= q.iloc[0]].index, b[b >= q.iloc[1]].index
            wl = pd.Series(1.0 / len(lo), index=lo).reindex(b.index).fillna(0.0)
            wh = pd.Series(1.0 / len(hi), index=hi).reindex(b.index).fillna(0.0)
        bl, bh = float((wl * b).sum()), float((wh * b).sum())
        if bl <= 0.05 or bh <= 0.05:
            continue
        W.loc[d, b.index] = wl / bl - wh / bh
    return W


def run_bab() -> dict:
    C, r, xr = bab_inputs()
    sundays = r.index[r.index.weekday == 6]
    out = {"symbols": list(C.columns)}
    books = {}
    for name, fp in (("FP", True), ("NMV", False)):
        B = betas(r, fp)
        W = bab_weights(B, sundays, fp)
        bt = G.backtest(W, xr, {s: COST_CRYPTO for s in xr.columns})
        bt2 = G.backtest(W, xr, {s: 2 * COST_CRYPTO for s in xr.columns})
        books[name] = (W, bt)
        gross_price = G.backtest(W, r, {s: 0.0 for s in r.columns}).net
        fund = gross_price - bt.gross
        live = bt[bt.index >= W.index[(W.abs().sum(axis=1) > 0).to_numpy()].min()]
        out[name] = {"net": seg_perf(live.net, 365), "net_2x": seg_perf(bt2.net.reindex(live.index), 365),
                     "gross_price": seg_perf(gross_price.reindex(live.index), 365),
                     "funding_ann": {k: float(-v.mean() * 365) for k, v in segs(fund.reindex(live.index)).items()},
                     "cost_ann": {k: float(v.mean() * 365) for k, v in segs(live.cost).items()},
                     "turnover_ann": turnover(W.reindex(r.index), 365), "mean_gross_expo": float(live.expo.mean()),
                     "first_trade": str(live.index.min().date()),
                     "n_names_mean": float((W.abs() > 0).sum(axis=1)[W.abs().sum(axis=1) > 0].mean())}
        # ex-post market beta of the book (should be ~0 if the construction works): regress on EW market
        m = r.mean(axis=1)
        for seg, v in segs(live.net).items():
            out[name].setdefault("realised_beta", {})[seg] = _ols_nw(v, pd.DataFrame({"m": m.reindex(v.index)}), 5).get("coef", {}).get("m")
    btc = C["BTCUSDT"]
    # exploratory (not registered): is BAB just "long BTC / short alts"? regress on the EW market and BTC - market
    m = r.mean(axis=1)
    dom = (r["BTCUSDT"] - m).rename("dom")
    for name in ("FP", "NMV"):
        x = books[name][1].net
        x = x[x.index >= pd.Timestamp(out[name]["first_trade"])]
        out[name]["dominance_reg"] = {seg: _ols_nw(v, pd.DataFrame({"m": m.reindex(v.index), "dom": dom.reindex(v.index)}), 5)
                                      for seg, v in segs(x).items()}
        out[name]["by_year"] = {int(yr): perf(v, 365) for yr, v in x.groupby(x.index.year)}
    out["by_cell_FP"] = by_cell(books["FP"][1].net, v0_cells(btc), 365)
    out["_series"] = {"FP": books["FP"][1].net, "NMV": books["NMV"][1].net}
    return out


# ========================================================================================================== driver
def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def run() -> dict:
    ts, tom, bab = run_ts(), run_tom(), run_bab()
    ser = {f"TS_{k}": v for k, v in ts["_series"].items()} | {f"TOM_{k}": v for k, v in tom["_series"].items()} | \
          {f"BAB_{k}": v for k, v in bab["_series"].items()}
    pd.DataFrame(ser).to_parquet(OUT / "pnl_daily.parquet")
    res = _clean({"ts": ts, "tom": tom, "bab": bab, "cutoff": str(CUTOFF.date()), "end": str(END.date())})
    res["verdicts"] = verdicts(res)
    (OUT / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def _seg_verdict(ins_ok: bool, ins_neg: bool) -> str:
    return "contradicts" if ins_neg else ("supports" if ins_ok else "inconclusive")


def verdicts(res: dict) -> dict:
    """Mechanical verdicts per registered rule (one-sided 5 %); Holm within PAPERX_TS {1, 2} and the H-3 pair."""
    v = {}
    b = res["ts"]["books"]

    def book_v(name, blk=None):
        n = (blk or b[name])["net"] if blk is None else blk
        ins, hol = n["llm_in_sample"], n["clean_holdout"]
        vi = "contradicts" if ins["ann_ret"] <= 0 else ("supports" if ins["t"] > 1.645 else "inconclusive")
        vh = "contradicts" if hol["ann_ret"] <= 0 else ("supports" if hol["t"] > 1.645 else "inconclusive")
        return vi, vh, ins, hol

    for hid, name in (("H-PAPERX-1", "M_all"), ("H-PAPERX-2", "M_tradfi")):
        vi, vh, ins, hol = book_v(name)
        v[hid] = {"llm_in_sample": vi, "clean_holdout": vh, "metrics": {"in": ins, "hold": hol}}
    p = {"M_all_2x": b["M_all_2x"]["net"]["llm_in_sample"]["p_one_sided"], "W_all": b["W_all"]["net"]["llm_in_sample"]["p_one_sided"]}
    ph = G.holm(p)
    neg = any(b[k]["net"]["llm_in_sample"]["ann_ret"] <= 0 for k in p)
    vi = "contradicts" if neg else ("supports" if all(x < 0.05 for x in ph.values()) else "inconclusive")
    hneg = any(b[k]["net"]["clean_holdout"]["ann_ret"] <= 0 for k in p)
    v["H-PAPERX-3"] = {"llm_in_sample": vi, "clean_holdout": "contradicts" if hneg else "inconclusive",
                       "metrics": {"holm": ph, "in": {k: b[k]["net"]["llm_in_sample"] for k in p}, "hold": {k: b[k]["net"]["clean_holdout"] for k in p}}}
    cv = res["ts"]["convexity"]["llm_in_sample"]
    c, t = cv["coef"]["b2"], cv["t"]["b2"]
    v["H-PAPERX-4"] = {"llm_in_sample": "contradicts" if c <= 0 else ("supports" if t > 1.645 else "inconclusive"),
                       "clean_holdout": "inconclusive", "metrics": {"in": cv, "hold": res["ts"]["convexity"]["clean_holdout"]}}
    tr = res["tom"]["basket_reg"]
    vi = "contradicts" if tr["llm_in_sample"]["b"] <= 0 else ("supports" if tr["llm_in_sample"]["t"] > 1.645 else "inconclusive")
    vh = "contradicts" if tr["clean_holdout"]["b"] <= 0 else ("supports" if tr["clean_holdout"]["t"] > 1.645 else "inconclusive")
    v["H-PAPERX-5"] = {"llm_in_sample": vi, "clean_holdout": vh, "metrics": {"in": tr["llm_in_sample"], "hold": tr["clean_holdout"]}}
    s = res["tom"]["strategy"]["net"]
    vi, vh, ins, hol = book_v(None, s)
    v["H-PAPERX-6"] = {"llm_in_sample": vi, "clean_holdout": vh, "metrics": {"in": ins, "hold": hol, "jkm_z": res["tom"]["strategy"]["jkm_z"]}}
    pb = res["tom"]["placebo"]["BTC-USD"]
    tin = pb["llm_in_sample"]["t"]
    v["H-PAPERX-7"] = {"llm_in_sample": "supports" if abs(tin) < 1.645 else "contradicts", "clean_holdout": "inconclusive",
                       "metrics": {"in": pb["llm_in_sample"], "hold": pb["clean_holdout"]}}
    for hid, name in (("H-PAPERX-8", "FP"), ("H-PAPERX-9", "NMV")):
        vi, vh, ins, hol = book_v(None, res["bab"][name]["net"])
        v[hid] = {"llm_in_sample": vi, "clean_holdout": vh, "metrics": {"in": ins, "hold": hol}}
    return v


def record() -> None:
    from ai_trader.research import hypotheses as H

    res = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    note = "PAPERX Phase 2 (research/reports/paperx_2026-12-17.md); one-sided 5 %; holdout 2026-07-01..2026-12-16 read once"
    for hid, v in res["verdicts"].items():
        for seg, key in (("llm_in_sample", "in"), ("clean_holdout", "hold")):
            H.record(hid, seg, v[seg], {"summary": v["metrics"].get(key)}, data="data/research/paperx/results.json", note=note)


FORWARD = {  # H-PAPERX-F1..F3 (registered 2026-12-17): first P&L day of the forward record, per book
    "H-PAPERX-F1": ("ts", "M_all", "2027-01-05"),      # signal 2026-12-31 close, trade 2027-01-04 close, earn from 01-05
    "H-PAPERX-F2": ("bab", "FP", "2026-12-22"),        # signal Sunday 2026-12-20 close, trade 12-21 close
    "H-PAPERX-F3": ("tom", "TOM", "2026-12-31"),       # first TOM return day of the forward record (day -1 of Jan 2027)
}


def forward(end: str) -> dict:
    """Score the forward tests: refresh the data first (paperx_data fetch + lake), then rerun the frozen pipeline to
    `end` and summarise P&L from each registered start. Nothing is refitted: every parameter is in this module."""
    global END
    END = pd.Timestamp(end)
    ts, tom, bab = run_ts(), run_tom(), run_bab()
    ser = {"ts": ts["_series"], "tom": tom["_series"], "bab": bab["_series"]}
    out = {}
    for hid, (blk, name, start) in FORWARD.items():
        x = ser[blk][name]
        x = x[(x.index >= pd.Timestamp(start)) & (x.index <= END)]
        out[hid] = {"start": start, "end": end, **perf(x, 365.0 if blk == "bab" else 252.0)}
    (OUT / f"forward_{end}.json").write_text(json.dumps(_clean(out), indent=1), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    a = (argv or sys.argv[1:]) or ["run"]
    if a[0] == "run":
        res = run()
        print(json.dumps(res["verdicts"], indent=1, default=str)[:4000])
    elif a[0] == "record":
        record()
    elif a[0] == "forward":
        print(json.dumps(_clean(forward(a[1])), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
