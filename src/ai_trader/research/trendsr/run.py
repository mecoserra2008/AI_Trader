"""TRENDSR runner: builds every registered variant, computes the statistics and writes data/research/trendsr/results.json.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 700 --slots light --name trendsr -- \
        .venv/Scripts/python.exe -m ai_trader.research.trendsr.run futures|crypto|etf|combine|all

Registered: research/hypotheses.yaml H-TRENDSR-* (commit d0475f6). Research only.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research.trendsr import data as D
from ai_trader.research.trendsr import engine as E

OUT = D.OUT
CUT = D.CUTOFF
START = pd.Timestamp("2000-01-01")
N_TRIALS = 424
SEED = 20261222
THEIR = Path(r"C:\Users\Asus\AppData\Local\Temp\claude\c--Users-Asus-Desktop-AI-Trader\31faef80-e320-4ca6-ab63-04fa013eeb03"
             r"\scratchpad\trends-research\docs\data\expectations.json")

# their round-trip cost per contract in local currency (Live/instrument_mapping.csv, total_avg_cost_rt_LocalCurrency)
THEIR_COST_RT = {"6A": 15.0, "6B": 11.25, "6C": 15.0, "6E": 17.5, "6J": 17.5, "6M": 10.0, "6N": 15.0, "6S": 17.5, "DX": 6.0,
                 "ZT": 12.81, "ZF": 12.81, "ZN": 20.63, "ZB": 36.25, "UB": 36.25, "ES": 17.5, "NQ": 10.0, "RTY": 10.0,
                 "FESX9": 15.0, "FDAX9": 17.5, "LFT9": 10.0, "NIY": 6000.0, "HSI": 89.0, "YAP4": 32.0, "CL": 15.0, "BRN": 15.0,
                 "RB": 9.2, "HO": 9.2, "NG": 15.0, "GC": 15.0, "SI": 30.0, "HG": 17.5, "PL": 15.0, "PA": 35.0, "ZC": 17.5,
                 "ZS": 17.5, "ZL": 11.0, "ZM": 15.0, "ZW": 17.5, "KC": 42.5, "SB": 16.2, "LE": 25.0, "HE": 25.0, "GF": 42.5,
                 "BTC": 60.0, "ETH": 55.0, "SXF": 47.0}
PROXY_MULT = {"SXF": 12.0}           # ^GSPTSE level ~17x the TSX60: multiplier scaled to the SXF contract notional


# ------------------------------------------------------------------------------------------------------------ stats
def nw_t(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10 or x.std() == 0:
        return float("nan"), float("nan")
    L = int(math.floor(4 * (n / 100) ** (2 / 9)))
    e = x - x.mean()
    s = e @ e / n
    for l in range(1, L + 1):
        s += 2 * (1 - l / (L + 1)) * (e[l:] @ e[:-l]) / n
    t = x.mean() / math.sqrt(max(s, 1e-300) / n)
    from scipy.stats import norm
    return float(t), float(1 - norm.cdf(t))


def perf(r: pd.Series, ppy: float = 252.0, total: pd.Series | None = None) -> dict:
    r = r.dropna()
    if len(r) < 20:
        return {"n": int(len(r))}
    lr = np.log1p(r.to_numpy())
    t, p = nw_t(lr)
    eq = np.exp(np.cumsum(lr))
    dd = 1 - eq / np.maximum.accumulate(eq)
    yrs = len(r) / ppy
    out = {"n": int(len(r)), "start": str(r.index[0].date()), "end": str(r.index[-1].date()),
           "ann_ret": float(r.mean() * ppy), "ann_vol": float(r.std() * math.sqrt(ppy)),
           "sharpe": float(r.mean() / r.std() * math.sqrt(ppy)) if r.std() > 0 else float("nan"),
           "sharpe_log": float(lr.mean() / lr.std() * math.sqrt(ppy)) if lr.std() > 0 else float("nan"),
           "cagr": float(eq[-1] ** (1 / yrs) - 1) if yrs > 0 else float("nan"), "max_dd": float(dd.max()),
           "skew": float(pd.Series(lr).skew()), "hac_t": t, "p_pos": p, "p_neg": float(1 - p) if np.isfinite(p) else float("nan")}
    if total is not None:
        tt = total.reindex(r.index).fillna(0.0)
        e2 = np.cumprod(1 + tt.to_numpy())
        out["cagr_total"] = float(e2[-1] ** (1 / yrs) - 1)
        out["max_dd_total"] = float((1 - e2 / np.maximum.accumulate(e2)).max())
    out["ret_at_10vol"] = out["ann_ret"] / out["ann_vol"] * 0.10 if out["ann_vol"] > 0 else float("nan")
    return out


def sb_idx(n: int, B: int, block: float, rng: np.random.Generator) -> np.ndarray:
    p = 1.0 / block
    new = rng.random((B, n)) < p
    new[:, 0] = True
    starts = rng.integers(0, n, (B, n))
    pos = np.where(new, np.arange(n)[None, :], 0)
    np.maximum.accumulate(pos, axis=1, out=pos)
    st = np.take_along_axis(starts, pos, axis=1)
    return (st + (np.arange(n)[None, :] - pos)) % n


def sharpe_diff_boot(a: pd.Series, b: pd.Series, ppy: float = 252.0, B: int = 4000, block: float = 20.0) -> dict:
    df = pd.concat([a, b], axis=1).dropna()
    if len(df) < 60:
        return {"n": int(len(df))}
    x, y = df.iloc[:, 0].to_numpy(), df.iloc[:, 1].to_numpy()

    def sh(v):
        s = v.std(axis=-1)
        return v.mean(axis=-1) / np.where(s > 0, s, np.nan) * math.sqrt(ppy)

    d0 = float(sh(x) - sh(y))
    rng = np.random.default_rng(SEED)
    ds = []
    for _ in range(B // 500):
        idx = sb_idx(len(x), 500, block, rng)
        ds.append(sh(x[idx]) - sh(y[idx]))
    ds = np.concatenate(ds)
    se = float(np.nanstd(ds))
    # one-sided p of the null 'difference <= 0' from the centred bootstrap distribution
    p_pos = float(np.mean((ds - d0) >= d0)) if se > 0 else float("nan")
    p_neg = float(np.mean((ds - d0) <= d0)) if se > 0 else float("nan")
    return {"n": int(len(df)), "sharpe_a": float(sh(x)), "sharpe_b": float(sh(y)), "diff": d0, "se": se, "p_pos": p_pos,
            "p_neg": p_neg, "corr": float(np.corrcoef(x, y)[0, 1])}


def segs(r: pd.Series) -> dict:
    return {"IS": r[r.index < CUT], "HO": r[r.index >= CUT],
            "2000-2009": r[(r.index >= "2000-01-01") & (r.index < "2010-01-01")],
            "2010-2019": r[(r.index >= "2010-01-01") & (r.index < "2020-01-01")],
            "2020-2026H1": r[(r.index >= "2020-01-01") & (r.index < CUT)],
            "live2026": r[(r.index >= "2026-01-02") & (r.index <= "2026-12-21")]}


# ------------------------------------------------------------------------------------------------------------ futures
def futures_frames(mode: str = "cal", tiers: str = "FS") -> tuple[dict, dict]:
    frames, meta = {}, {}
    for code, (tk, cls, tier, ccy, mult, tick, months, anchor) in D.UNIVERSE.items():
        if tk is None or tier not in tiers:
            continue
        f = D.roll_frame(code, mode=mode)
        if f is None or len(f) < 300:
            continue
        f = f[f.index >= START]
        mult = PROXY_MULT.get(code, mult)
        frames[code] = f
        meta[code] = {"mult": float(mult), "ccy": ccy, "cls": cls, "tier": tier, "tick": tick}
    return frames, meta


def fx_dict(index: pd.DatetimeIndex | None = None) -> dict:
    out = {}
    for ccy, code in (("EUR", "6E"), ("GBP", "6B"), ("AUD", "6A"), ("CAD", "6C"), ("JPY", "6J")):
        f = D.load_px(D.UNIVERSE[code][0])
        out[ccy] = f.close
    hk = D.load_px("ES=F").close * 0 + 1 / 7.80
    out["HKD"] = hk
    return out


def set_costs(meta: dict, model: str = "base") -> dict:
    m2 = {}
    for code, m in meta.items():
        m = dict(m)
        if model == "their":
            m["cost_side"] = (THEIR_COST_RT.get(code, m["tick"] * m["mult"] + 5.0) / 2.0, 0.0)
        else:
            m["cost_side"] = (m["tick"] * m["mult"], D.COMMISSION_SIDE)
        m2[code] = m
    return m2


def run_book(frames, meta, cfg, fx=None, rf=None, cost_mult=1.0, tag=""):
    t0 = time.time()
    P = E.build_panel(frames, meta, cfg, fx=fx)
    P.extras.pop("sigs", None)
    import gc

    gc.collect()
    rfn = E.rf_accrual(P.dates, rf) if rf is not None else None
    s = E.simulate(P, cfg, rf_next=rfn, cost_mult=cost_mult)
    print(f"  {tag}: {len(P.names)} instruments, {len(P.dates)} sessions, {time.time() - t0:.0f}s", flush=True)
    return P, s


def series(s: dict, key: str = "net") -> pd.Series:
    r = pd.Series(s[key], index=s["dates"])
    return r.iloc[s["t0"]:]


def class_streams(s: dict, meta: dict) -> pd.DataFrame:
    nav = pd.Series(s["nav"], index=s["dates"]).shift(1)
    ip = pd.DataFrame(s["inst_pnl"], index=s["dates"], columns=s["names"])
    out = {}
    for cls in sorted({meta[n]["cls"] for n in s["names"]}):
        cols = [n for n in s["names"] if meta[n]["cls"] == cls]
        out[cls] = ip[cols].sum(axis=1) / nav
    return pd.DataFrame(out).iloc[s["t0"]:]


def run_futures() -> dict:
    rf = D.irx()
    fx = fx_dict()
    res = {"variants": {}, "coverage": {}}
    fr, meta0 = futures_frames("cal", "FS")
    meta = set_costs(meta0, "base")
    for c, f in fr.items():
        res["coverage"][c] = {"tier": meta[c]["tier"], "cls": meta[c]["cls"], "start": str(f.index[0].date()),
                              "end": str(f.index[-1].date()), "rows": int(len(f)), "rolls": int(f["roll"].sum()),
                              "big_moves_gt15pct": int((f["r_cc"].abs() > 0.15).sum())}
    base = E.Cfg()
    daily = {}
    P0, s0 = run_book(fr, meta, base, fx, rf, tag="V0")
    daily["V0"] = series(s0)
    daily["V0_total"] = series(s0, "total")
    daily["V0_gross"] = series(s0, "gross")
    cls0 = class_streams(s0, meta)
    for c in cls0:
        daily[f"V0_cls_{c}"] = cls0[c]
    # capacity / margin information
    gn = pd.Series(s0["gross_notional"], index=s0["dates"]).iloc[s0["t0"]:]
    navs = pd.Series(s0["nav"], index=s0["dates"]).iloc[s0["t0"]:]
    lev = (gn / navs)
    vol_share = {}
    for k, n in enumerate(P0.names):
        v = fr[n]["volume"].rolling(20).median().reindex(P0.dates).ffill().to_numpy()
        N = np.abs(s0["N"][:, k])
        ok = (N > 0) & np.isfinite(v) & (v > 0)
        if ok.sum() > 50 and meta[n]["tier"] == "F":
            q = N[ok] / v[ok]
            vol_share[n] = {"median": float(np.median(q)), "p95": float(np.quantile(q, 0.95)), "max_contracts": float(N.max())}
    res["capacity"] = {"gross_lev_mean": float(lev.mean()), "gross_lev_p95": float(lev.quantile(0.95)),
                       "margin_est_mean_pct_nav": float(0.10 * lev.mean() * 100), "position_over_front_volume": vol_share,
                       "idm_mean": float(np.nanmean(s0["idm"][s0["t0"]:])), "n_active_mean": float(np.nanmean(s0["n_act"][s0["t0"]:])),
                       "turnover_x_nav_per_yr": float((pd.Series(s0["traded_notional"], index=s0["dates"]).iloc[s0["t0"]:] / navs).mean() * 252),
                       "cost_pct_nav_per_yr": float((daily["V0_gross"] - daily["V0"]).mean() * 252 * 100),
                       "gdd_mean": float(np.nanmean(np.where(s0["N"] != 0, s0["gdd"], np.nan))),
                       "fdm_mean": float(np.nanmean(P0.extras["fdm"]))}
    # variants
    var = {
        "V1_lb0.5": (fr, meta, E.with_cfg(base, lb_mult=0.5), 1.0),
        "V2_lb1.5": (fr, meta, E.with_cfg(base, lb_mult=1.5), 1.0),
        "V5_theircost": (fr, set_costs(meta0, "their"), base, 1.0),
        "V6_nextclose": (fr, meta, E.with_cfg(base, exec_mode="close"), 1.0),
        "V10_nogates": (fr, meta, E.with_cfg(base, use_gvol=False, use_gdd=False), 1.0),
        "V11_trendonly": (fr, meta, E.with_cfg(base, sleeves=("trend",)), 1.0),
        "V12_nocarry": (fr, meta, E.with_cfg(base, sleeves=("trend", "skew", "vov")), 1.0),
        "B1_longonly": (fr, meta, E.with_cfg(base, long_only=True, use_gvol=False, use_gdd=False), 1.0),
    }
    for name, (f_, m_, c_, cm) in var.items():
        _, s = run_book(f_, m_, c_, fx, rf, cm, tag=name)
        daily[name] = series(s)
    for name, cm in (("V3_cost1.5", 1.5), ("V4_cost2", 2.0)):
        s = E.simulate(P0, base, rf_next=E.rf_accrual(P0.dates, rf), cost_mult=cm)
        daily[name] = series(s)
    frF = {k: v for k, v in fr.items() if meta[k]["tier"] == "F"}
    _, s = run_book(frF, {k: meta[k] for k in frF}, base, fx, rf, tag="V7_Fonly")
    daily["V7_Fonly"] = series(s)
    for mode, name in (("raw", "V8_rollraw"), ("cotx", "V9_rollcotx")):
        f2, m2 = futures_frames(mode, "FS")
        _, s = run_book(f2, set_costs(m2, "base"), base, fx, rf, tag=name)
        daily[name] = series(s)
    # 60/40
    ivv, ief = D.load_px("IVV").close, D.load_px("IEF").close
    r6 = pd.concat([ivv.pct_change(), ief.pct_change()], axis=1).dropna()
    r6.columns = ["eq", "bd"]
    w = np.array([0.6, 0.4])
    vals = []
    hold = w.copy()
    last_m = None
    for d, row in r6.iterrows():
        if last_m is None or d.month != last_m:
            hold = w.copy()
            last_m = d.month
        g = hold * (1 + row.to_numpy())
        vals.append(g.sum() / hold.sum() - 1)
        hold = g
    r60 = pd.Series(vals, index=r6.index)
    rfd = (rf.reindex(r60.index, method="ffill") / 252).fillna(0.0)
    daily["B2_6040"] = r60 - rfd
    pd.DataFrame(daily).to_parquet(OUT / "daily_futures.parquet")
    return res


# ------------------------------------------------------------------------------------------------------------ crypto / ETF
def run_crypto(tfs=("1d", "4h")) -> None:
    daily = {}
    for tf, ppy, mins in [x for x in (("1d", 365.0, 256), ("4h", 2190.0, 256)) if x[0] in tfs]:
        cf = D.crypto_frames(tf)
        if not cf:
            cf = D.crypto_frames(tf)
        meta = {s: {"mult": 1.0, "ccy": "USD", "cls": "crypto", "cost_side": (0.0, 0.0)} for s in cf}
        for s, f in cf.items():
            f["fin"] = f["fund"]
            for c in ("volume", "carry", "tier", "fund", "r_gap", "r_day", "r_cc"):
                f.drop(columns=c, inplace=True, errors="ignore")
        cfg = E.Cfg(ppy=ppy, min_sessions=mins, integer=False)
        P = E.build_panel(cf, meta, cfg)
        P.extras.pop("sigs", None)
        del cf
        import gc

        gc.collect()
        s = E.simulate(P, cfg)
        print(f"  crypto {tf} taker: {len(P.names)} instruments, {len(P.dates)} sessions", flush=True)
        r = series(s)
        # maker: 2.0 bp per side, no spread
        P.cost_side = np.where(np.isfinite(P.cost_side), 2.0e-4, 2.0e-4)
        sm = E.simulate(P, cfg)
        rm = series(sm)
        if tf == "4h":
            r = r.groupby(r.index.normalize()).apply(lambda x: float(np.prod(1 + x) - 1))
            rm = rm.groupby(rm.index.normalize()).apply(lambda x: float(np.prod(1 + x) - 1))
        daily[f"X_{tf}_taker"] = r
        daily[f"X_{tf}_maker"] = rm
        print(tf, "gross lev", float(np.nanmean(s["gross_notional"][s["t0"]:] / s["nav"][s["t0"]:])), flush=True)
    for k, v in daily.items():
        v.to_frame(k).to_parquet(OUT / f"daily_{k}.parquet")
    parts = [pd.read_parquet(p) for p in sorted(OUT.glob("daily_X_*.parquet"))]
    if parts:
        pd.concat(parts, axis=1).to_parquet(OUT / "daily_crypto.parquet")


def run_etf() -> None:
    rf = D.irx()
    frames, meta = {}, {}
    tiers = {t: bp for bp, ts in D.ETF_TIERS.items() for t in ts}
    for tk, cls in D.ETF_CLASS.items():
        f = D.etf_frame(tk)
        if f is None:
            continue
        bp = tiers[tk] * 1e-4
        f["cost"] = np.where(f.index < pd.Timestamp("2010-01-01"), 2 * bp, bp)
        rfd = rf.reindex(f.index, method="ffill").fillna(0.0)
        cal = np.r_[0, (f.index[1:] - f.index[:-1]).days]
        f["fin"] = (rfd / 360.0 * cal).to_numpy()
        f["short_fee"] = 0.005 / 360.0 * cal
        frames[tk], meta[tk] = f, {"mult": 1.0, "ccy": "USD", "cls": cls, "cost_side": (0.0, 0.0)}
    cfg = E.Cfg(integer=False)
    P, s = run_book(frames, meta, cfg, rf=rf, tag="ETF E1")
    daily = {"E1": series(s)}
    s2 = E.simulate(P, cfg, rf_next=E.rf_accrual(P.dates, rf), cost_mult=1.5)
    daily["E2_cost1.5"] = series(s2)
    cls = class_streams(s, meta)
    for c in cls:
        daily[f"E1_cls_{c}"] = cls[c]
    pd.DataFrame(daily).to_parquet(OUT / "daily_etf.parquet")


# ------------------------------------------------------------------------------------------------------------ combine
def hrp_weights(cov: np.ndarray) -> np.ndarray:
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    dist = np.sqrt(np.clip((1 - corr) / 2, 0, None))
    np.fill_diagonal(dist, 0)
    order = leaves_list(linkage(squareform(dist, checks=False), "single"))
    w = np.ones(len(sd))
    clusters = [list(order)]
    while clusters:
        nxt = []
        for c in clusters:
            if len(c) < 2:
                continue
            a, b = c[: len(c) // 2], c[len(c) // 2:]

            def cv(ix):
                sub = cov[np.ix_(ix, ix)]
                ivp = 1 / np.diag(sub)
                ivp /= ivp.sum()
                return float(ivp @ sub @ ivp)

            va, vb = cv(a), cv(b)
            al = 1 - va / (va + vb)
            w[a] *= al
            w[b] *= 1 - al
            nxt += [a, b]
        clusters = nxt
    return w / w.sum()


def to_futures_calendar(r: pd.Series, cal: pd.DatetimeIndex) -> pd.Series:
    lr = np.log1p(r).cumsum()
    lv = lr.reindex(lr.index.union(cal)).ffill().reindex(cal)
    out = np.expm1(lv.diff())
    return out


def run_combine() -> dict:
    fut = pd.read_parquet(OUT / "daily_futures.parquet")
    cr = pd.read_parquet(OUT / "daily_crypto.parquet")
    v0 = fut["V0"].dropna()
    x1 = cr["X_1d_taker"].dropna()
    x1 = x1[x1.index >= x1[x1 != 0].index[0]]
    x1f = to_futures_calendar(x1, v0.index[v0.index >= x1.index[0]]).dropna()
    common = v0.index.intersection(x1f.index)
    v0c, x1c = v0.reindex(common), x1f.reindex(common)
    month = pd.Series(common.to_period("M"), index=common)
    res = {}

    def wf_scale(r: pd.Series, win: int = 252) -> pd.Series:
        """inverse trailing vol, known at the previous month end (walk-forward)."""
        allr = r
        s = allr.rolling(win, min_periods=60).std().shift(1)
        sc = 1 / s
        first = month.ne(month.shift(1))
        return sc.where(first).ffill()

    # use the full-history V0 for trailing vols (no future data used: shift(1) + month-start sampling)
    s_v = (1 / v0.rolling(252, min_periods=60).std().shift(1)).reindex(common)
    s_x = (1 / x1f.rolling(252, min_periods=60).std().shift(1)).reindex(common)
    first = month.ne(month.shift(1))
    s_v, s_x = s_v.where(first).ffill(), s_x.where(first).ffill()
    k1 = 0.5 * s_v * v0c + 0.5 * s_x * x1c
    k1 = k1 / (0.5 * s_v + 0.5 * s_x) * 1.0     # rescale to V0-like vol units (weights sum to the V0 scale)
    # sleeves for HRP / ERC: 7 futures class streams + crypto perps
    cls = fut[[c for c in fut.columns if c.startswith("V0_cls_")]].reindex(common).fillna(0.0)
    sleeves = pd.concat([cls, x1c.rename("PERPS")], axis=1)
    full = pd.concat([fut[[c for c in fut.columns if c.startswith("V0_cls_")]].fillna(0.0),
                      x1f.rename("PERPS")], axis=1).dropna()
    hrp_r, erc_r = [], []
    w_hist = {}
    for m, idx in pd.Series(common, index=common).groupby(month.values):
        d0 = idx.index[0]
        hist = full[full.index < d0].tail(504)
        if len(hist) < 252:
            w = np.full(sleeves.shape[1], 1 / sleeves.shape[1])
            we = w
        else:
            cov = np.cov(hist.to_numpy().T) + np.eye(hist.shape[1]) * 1e-12
            w = hrp_weights(cov)
            iv = 1 / np.sqrt(np.diag(cov))
            we = iv / iv.sum()
        w_hist[str(m)] = dict(zip(sleeves.columns, np.round(w, 4).tolist()))
        blk = sleeves.loc[idx.index]
        hrp_r.append(blk @ w)
        erc_r.append(blk @ we)
    k2 = pd.concat(hrp_r)
    k3 = pd.concat(erc_r)
    out = pd.DataFrame({"V0": v0c, "X1": x1c, "K1": k1, "K2_hrp": k2, "K3_erc": k3})
    out.to_parquet(OUT / "daily_combine.parquet")
    res["weights_hrp_last"] = list(w_hist.items())[-1]
    return res


# ------------------------------------------------------------------------------------------------------------ analysis
def dsr(x: pd.Series, var_sr: float, ppy: float) -> dict:
    from ai_trader.research.econ_gate import deflated_sharpe

    return deflated_sharpe(np.log1p(x.dropna().to_numpy()), N_TRIALS, var_sr, periods=int(ppy))


def analyse() -> dict:
    fut = pd.read_parquet(OUT / "daily_futures.parquet")
    res = json.loads((OUT / "results_futures_meta.json").read_text()) if (OUT / "results_futures_meta.json").exists() else {}
    grid = [c for c in fut.columns if c.startswith("V") and "_cls_" not in c and c not in ("V0_total", "V0_gross")]
    # common IS window of the grid
    G = fut[grid].dropna()
    G_is = G[G.index < CUT]
    sr_daily = (G_is.mean() / G_is.std()).to_numpy()
    var_sr = float(max(np.var(sr_daily, ddof=1), 1.0 / len(G_is)))
    from ai_trader.research.econ_gate import pbo_cscv

    res["pbo"] = pbo_cscv(np.log1p(G_is.to_numpy()), blocks=16)
    res["var_sr_daily"] = var_sr
    res["perf"] = {}
    for c in grid + ["B1_longonly", "B2_6040", "V0_gross"]:
        r = fut[c].dropna()
        res["perf"][c] = {k: perf(v) for k, v in segs(r).items()}
        if c == "V0":
            tot = fut["V0_total"]
            res["perf"][c]["IS"] = perf(segs(r)["IS"], total=tot)
            res["perf"][c]["ALL"] = perf(r, total=tot)
    res["dsr_V0_IS"] = dsr(fut["V0"][fut.index < CUT], var_sr, 252)
    for c in grid:
        res.setdefault("dsr", {})[c] = dsr(fut[c][fut.index < CUT].dropna(), var_sr, 252).get("dsr")
    # classes
    res["classes"] = {}
    for c in [c for c in fut.columns if c.startswith("V0_cls_")]:
        r = fut[c].dropna()
        sg = segs(r)
        res["classes"][c[7:]] = {k: {"ann_ret": float(v.mean() * 252), "sharpe": float(v.mean() / v.std() * math.sqrt(252)) if v.std() > 0 else None,
                                     "hac_t": nw_t(np.asarray(v))[0], "n": int(len(v))} for k, v in sg.items() if len(v) > 20}
    # benchmarks
    v0 = fut["V0"].dropna()
    for b in ("B1_longonly", "B2_6040"):
        bb = fut[b].dropna()
        res.setdefault("bench", {})[b] = {
            "IS": sharpe_diff_boot(v0[v0.index < CUT], bb[bb.index < CUT]),
            "HO": sharpe_diff_boot(v0[v0.index >= CUT], bb[bb.index >= CUT], block=10.0)}
    # 50/50 risk V0 + 60/40 (descriptive)
    df = pd.concat([v0, fut["B2_6040"]], axis=1).dropna()
    df = df[df.index < CUT]
    mix = 0.5 * df.iloc[:, 0] / df.iloc[:, 0].std() + 0.5 * df.iloc[:, 1] / df.iloc[:, 1].std()
    res["mix_v0_6040_IS"] = {"sharpe_mix": float(mix.mean() / mix.std() * math.sqrt(252)),
                             "sharpe_6040": float(df.iloc[:, 1].mean() / df.iloc[:, 1].std() * math.sqrt(252)),
                             "corr": float(df.corr().iloc[0, 1])}
    # their published numbers vs ours
    th = json.loads(THEIR.read_text())
    lr = pd.Series({pd.Timestamp(x["date"]): x["ret"] for x in th["live_returns"]})
    ours = v0.reindex(lr.index)
    both = pd.concat([ours, lr], axis=1).dropna()
    both.columns = ["ours", "theirs"]
    both = both[both.index > "2026-01-02"]
    wk = both.resample("W-FRI").sum()
    res["live_compare"] = {"n": int(len(both)), "pearson": float(both.corr().iloc[0, 1]),
                           "spearman": float(both.corr("spearman").iloc[0, 1]), "weekly_pearson": float(wk.corr().iloc[0, 1]),
                           "ours": perf(both["ours"]), "theirs": perf(both["theirs"]),
                           "ours_H1": perf(both["ours"][both.index < CUT]), "ours_H2": perf(both["ours"][both.index >= CUT]),
                           "theirs_H1": perf(both["theirs"][both.index < CUT]), "theirs_H2": perf(both["theirs"][both.index >= CUT])}
    ann_th = {a["year"]: a["ret"] for a in th["annual"]}
    tot = fut["V0_total"].dropna()
    ann_ours = tot.groupby(tot.index.year).apply(lambda x: float(np.prod(1 + x) - 1))
    yrs = [y for y in ann_ours.index if y in ann_th and y >= 2006 and y <= 2025]
    a, b = np.array([ann_ours[y] for y in yrs]), np.array([ann_th[y] for y in yrs])
    res["annual_compare"] = {"years": yrs, "ours_total": a.round(4).tolist(), "theirs": b.round(4).tolist(),
                             "corr": float(np.corrcoef(a, b)[0, 1]), "mean_ours": float(a.mean()), "mean_theirs": float(b.mean())}
    # crypto / ETF / combine
    if (OUT / "daily_crypto.parquet").exists():
        cr = pd.read_parquet(OUT / "daily_crypto.parquet")
        res["crypto"] = {}
        crypto_cols = list(cr.columns)
        for c in crypto_cols:
            r = cr[c].dropna()
            r = r[r.index >= r[r != 0].index[0]] if (r != 0).any() else r
            res["crypto"][c] = {"IS": perf(r[r.index < CUT], 365), "HO": perf(r[r.index >= CUT], 365), "ALL": perf(r, 365),
                                "dsr_IS": dsr(r[r.index < CUT], var_sr, 365).get("dsr")}
    if (OUT / "daily_etf.parquet").exists():
        et = pd.read_parquet(OUT / "daily_etf.parquet")
        res["etf"] = {}
        for c in et.columns:
            r = et[c].dropna()
            res["etf"][c] = {k: perf(v) for k, v in segs(r).items()}
            res["etf"][c]["dsr_IS"] = dsr(r[r.index < CUT], var_sr, 252).get("dsr")
    if (OUT / "daily_combine.parquet").exists():
        cb = pd.read_parquet(OUT / "daily_combine.parquet")
        res["combine"] = {"corr_V0_X1": float(cb[["V0", "X1"]].corr().iloc[0, 1]),
                          "corr_V0_X1_weekly": float(cb[["V0", "X1"]].resample("W-FRI").sum().corr().iloc[0, 1])}
        for c in ("K1", "K2_hrp", "K3_erc", "X1"):
            res["combine"][c] = {"IS": sharpe_diff_boot(cb[c][cb.index < CUT], cb["V0"][cb.index < CUT]),
                                 "HO": sharpe_diff_boot(cb[c][cb.index >= CUT], cb["V0"][cb.index >= CUT], block=10.0)}
        res["combine"]["perf"] = {c: {"IS": perf(cb[c][cb.index < CUT]), "HO": perf(cb[c][cb.index >= CUT])} for c in cb.columns}
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def run_inst() -> None:
    """V0 per-instrument USD P&L (gross and net) for the attribution / discrepancy tables, and their 2026 per-instrument
    gross P&L from the published docs/data/pnl/*.json."""
    rf = D.irx()
    fx = fx_dict()
    fr, meta0 = futures_frames("cal", "FS")
    meta = set_costs(meta0, "base")
    P, s = run_book(fr, meta, E.Cfg(), fx, rf, tag="V0 inst")
    pd.DataFrame(s["inst_gross"], index=s["dates"], columns=s["names"]).to_parquet(OUT / "inst_gross_V0.parquet")
    pd.DataFrame(s["inst_pnl"], index=s["dates"], columns=s["names"]).to_parquet(OUT / "inst_net_V0.parquet")
    pd.DataFrame(s["N"], index=s["dates"], columns=s["names"]).to_parquet(OUT / "inst_N_V0.parquet")
    pd.Series(s["nav"], index=s["dates"]).to_frame("nav").to_parquet(OUT / "nav_V0.parquet")
    # V0_live: the same book started flat at USD 100m on 2026-01-02 (their START_DATE): USD-comparable with their run
    P2 = P
    s2 = E.simulate(P2, E.Cfg(start_date="2026-01-02"), rf_next=E.rf_accrual(P2.dates, rf))
    pd.DataFrame(s2["inst_gross"], index=s2["dates"], columns=s2["names"]).to_parquet(OUT / "inst_gross_V0live.parquet")
    pd.DataFrame(s2["N"], index=s2["dates"], columns=s2["names"]).to_parquet(OUT / "inst_N_V0live.parquet")
    pd.DataFrame({"net": s2["net"], "total": s2["total"], "nav": s2["nav"]}, index=s2["dates"]).to_parquet(OUT / "daily_V0live.parquet")
    rows = []
    for f in sorted((THEIR.parent / "pnl").glob("2026-*.json")):
        d = json.loads(f.read_text())
        for x in d["instruments"]:
            rows.append({"date": d["date"], "inst": x["instrument"], "gross": x.get("gross_pnl_USD") or 0.0})
    pd.DataFrame(rows).to_parquet(OUT / "their_inst_2026.parquet")


def run_sleeves() -> None:
    """Post-hoc diagnostics (disclosed, not verdict variants): each sleeve alone, to locate the gap to their results."""
    rf = D.irx()
    fx = fx_dict()
    fr, meta0 = futures_frames("cal", "FS")
    meta = set_costs(meta0, "base")
    out = {}
    for sl in ("carry", "skew", "vov"):
        _, s = run_book(fr, meta, E.Cfg(sleeves=(sl,)), fx, rf, tag=f"D_{sl}only")
        out[f"D_{sl}only"] = series(s)
    pd.DataFrame(out).to_parquet(OUT / "daily_sleeves.parquet")


if __name__ == "__main__":
    if (sys.argv[1] if len(sys.argv) > 1 else "") == "sleeves":
        run_sleeves()
        sys.exit(0)
    if (sys.argv[1] if len(sys.argv) > 1 else "") == "inst":
        run_inst()
        sys.exit(0)
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    OUT.mkdir(parents=True, exist_ok=True)
    if what in ("futures", "all"):
        meta = run_futures()
        (OUT / "results_futures_meta.json").write_text(json.dumps(meta, indent=1, default=float))
    if what in ("crypto", "all"):
        run_crypto()
    if what in ("crypto1d", "crypto4h"):
        run_crypto((what[-2:],))
    if what in ("etf", "all"):
        run_etf()
    if what in ("combine", "all"):
        (OUT / "results_combine_meta.json").write_text(json.dumps(run_combine(), indent=1, default=float))
    if what in ("analyse", "all"):
        analyse()
