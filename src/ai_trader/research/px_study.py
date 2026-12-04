"""PX study (2026-12-04): alt pairs and baskets as beta = 1 log ratios, maker legs, a stability gate, weekend vs weekday,
1m lead-lag, downside beta and a bearish tilt. Hypotheses H-PX-1..9, H-PX-4b (research/hypotheses.yaml, registered first;
the design lives in research/hypotheses_pending/PX.yaml and is implemented here without changes).

    PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=2 uv run python -m ai_trader.research.px_study run

Outputs: data/research/px/out/ (trades_*.parquet, gate_*.parquet, screen_*.parquet, eval.json). Recording of results and
the report are separate steps (px_study record) so the numbers can be read before anything is written to the registry.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from ai_trader.research import px_data

OUT = px_data.OUT / "out"
UNI = px_data.UNIVERSE
BAR = pd.Timedelta(minutes=5)
DAY5 = 288
MAKER, TAKER = 2.0e-4, 7.5e-4  # taker 5.5 bp fee + 2 bp slippage
ADF_CRIT, KPSS_CRIT = -2.86, 0.463

FOLDS = {
    "llm_in_sample": dict(disc=("2026-01-05", "2026-06-01"), test=("2026-06-01", "2026-07-01")),
    "clean_holdout": dict(disc=("2026-07-01", "2026-11-13"), test=("2026-11-13", "2026-12-04 22:00")),
}


def ts(x: str) -> pd.Timestamp:
    return pd.Timestamp(x, tz="UTC")


# --------------------------------------------------------------------------------------------------------------- data
@dataclass
class Panel:
    idx: pd.DatetimeIndex          # bar open times
    o: np.ndarray                  # [T, N]
    h: np.ndarray
    lo: np.ndarray
    c: np.ndarray
    fund: np.ndarray               # [T, N] funding rate settled at the close of bar t (0 otherwise)
    syms: list[str] = field(default_factory=list)

    @property
    def lc(self) -> np.ndarray:
        return np.log(self.c)


def load_panel(freq: str = "5m", syms: list[str] | None = None) -> Panel:
    syms = syms or UNI
    step = BAR if freq == "5m" else pd.Timedelta(minutes=1)
    start = px_data.START_5M if freq == "5m" else px_data.START_1M
    idx = pd.date_range(start, px_data.END - step, freq=step, tz="UTC")
    T, N = len(idx), len(syms)
    o, h, lo, c, fu = (np.full((T, N), np.nan) for _ in range(5))
    for k, s in enumerate(syms):
        d = (px_data.bars5m(s) if freq == "5m" else px_data.bars1m(s)).reindex(idx)
        cc = d.close.ffill()
        miss = d.close.isna()
        c[:, k] = cc.values
        o[:, k] = d.open.where(~miss, cc).values
        h[:, k] = d.high.where(~miss, cc).values
        lo[:, k] = d.low.where(~miss, cc).values
        f = px_data.funding_rates(s)
        pos = idx.get_indexer(f.ts - step)        # settlement at ts = close of the bar opening at ts - step
        fu[:, k] = 0.0
        ok = pos >= 0
        np.add.at(fu[:, k], pos[ok], f.rate.values[ok])
    return Panel(idx, o, h, lo, c, fu, list(syms))


# ------------------------------------------------------------------------------------------------------ statistics
def adf_t(x: np.ndarray) -> np.ndarray:
    """ADF t (constant, 1 lagged difference) per row of x [R, n]; NaN rows -> NaN."""
    d = np.diff(x, axis=1)
    y = d[:, 1:]
    x1 = x[:, 1:-1]
    x2 = d[:, :-1]
    n = y.shape[1]
    X = np.stack([np.ones_like(x1), x1, x2], axis=2)          # [R, n, 3]
    XtX = np.einsum("rni,rnj->rij", X, X)
    Xty = np.einsum("rni,rn->ri", X, y)
    out = np.full(x.shape[0], np.nan)
    ok = np.isfinite(XtX).all(axis=(1, 2)) & np.isfinite(Xty).all(axis=1)
    if not ok.any():
        return out
    inv = np.linalg.pinv(XtX[ok])
    b = np.einsum("rij,rj->ri", inv, Xty[ok])
    res = y[ok] - np.einsum("rni,ri->rn", X[ok], b)
    s2 = (res ** 2).sum(1) / (n - 3)
    se = np.sqrt(s2 * inv[:, 1, 1])
    out[ok] = b[:, 1] / np.where(se > 0, se, np.nan)
    return out


def kpss_stat(x: np.ndarray) -> np.ndarray:
    n = x.shape[1]
    L = int(12 * (n / 100) ** 0.25)
    e = x - x.mean(1, keepdims=True)
    S = np.cumsum(e, axis=1)
    eta = (S ** 2).sum(1) / n ** 2
    lrv = (e ** 2).sum(1) / n
    for l in range(1, L + 1):
        lrv += 2 * (1 - l / (L + 1)) * (e[:, l:] * e[:, :-l]).sum(1) / n
    return eta / np.where(lrv > 0, lrv, np.nan)


def ar1_hl(x: np.ndarray) -> np.ndarray:
    a, b = x[:, :-1], x[:, 1:]
    am, bm = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    phi = (am * bm).sum(1) / np.where((am ** 2).sum(1) > 0, (am ** 2).sum(1), np.nan)
    hl = np.full(len(phi), np.inf)
    hl[phi <= 0] = 0.5
    m = (phi > 0) & (phi < 1)
    hl[m] = -np.log(2) / np.log(phi[m])
    hl[~np.isfinite(phi)] = np.nan
    return hl


def vr_lm(d: np.ndarray, q: int = 12) -> tuple[float, float]:
    """Lo-MacKinlay variance ratio and heteroskedasticity-robust z of increments d."""
    d = d[np.isfinite(d)]
    n = len(d)
    mu = d.mean()
    e = d - mu
    v1 = (e ** 2).sum() / n
    cs = np.concatenate([[0], np.cumsum(d)])
    sq = cs[q:] - cs[:-q] - q * mu
    vq = (sq ** 2).sum() / (n * q)
    vr = vq / v1
    den = ((e ** 2).sum()) ** 2
    theta = 0.0
    for j in range(1, q):
        delta = ((e[j:] ** 2) * (e[:-j] ** 2)).sum() / den * n
        theta += (2 * (q - j) / q) ** 2 * delta
    return float(vr), float((vr - 1) / np.sqrt(theta / n))


def hac_mean(x: np.ndarray, lags: int = 2) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return {"n": n, "mean": float(x.mean()) if n else np.nan, "t": np.nan, "p_gt": np.nan}
    e = x - x.mean()
    v = (e ** 2).sum() / n
    for l in range(1, lags + 1):
        v += 2 * (1 - l / (lags + 1)) * (e[l:] * e[:-l]).sum() / n
    se = np.sqrt(v / n)
    t = x.mean() / se if se > 0 else np.nan
    return {"n": n, "mean": float(x.mean()), "t": float(t), "p_gt": float(1 - stats.t.cdf(t, n - 1)),
            "sharpe_ann": float(x.mean() / x.std(ddof=1) * np.sqrt(365)) if x.std(ddof=1) > 0 else np.nan}


def cluster_mean(x: np.ndarray, g: np.ndarray) -> dict:
    """Mean with SE clustered by group g (CR1)."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 3:
        return {"n": n, "mean": float(x.mean()) if n else np.nan, "t": np.nan, "p_gt": np.nan, "p_lt": np.nan}
    e = x - x.mean()
    sums = pd.Series(e).groupby(np.asarray(g)).sum().values
    G = len(sums)
    v = (sums ** 2).sum() / n ** 2 * G / max(G - 1, 1)
    se = np.sqrt(v)
    t = x.mean() / se if se > 0 else np.nan
    df = max(G - 1, 1)
    return {"n": n, "clusters": G, "mean": float(x.mean()), "t": float(t), "p_gt": float(1 - stats.t.cdf(t, df)),
            "p_lt": float(stats.t.cdf(t, df))}


# -------------------------------------------------------------------------------------------------------- screen
def clusters(P: Panel, m: np.ndarray, cut: float = 0.4) -> np.ndarray:
    r = np.diff(P.lc, axis=0)[m[1:]]
    C = pd.DataFrame(r).corr(min_periods=1000).values
    C = np.nan_to_num(C, nan=0.0)
    np.fill_diagonal(C, 1.0)
    D = np.clip(1 - C, 0, 2)
    Z = linkage(squareform(D, checks=False), method="average")
    return fcluster(Z, t=cut, criterion="distance")


def day_blocks(x: np.ndarray, idx: pd.DatetimeIndex, m: np.ndarray, per: int = DAY5) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Full UTC days inside mask m as rows [D, per]."""
    sel = np.where(m)[0]
    if len(sel) == 0:
        return np.empty((0, per)), pd.DatetimeIndex([])
    days = idx[sel].floor("D")
    codes = days.asi8
    u, first, cnt = np.unique(codes, return_index=True, return_counts=True)
    ok = cnt == per
    rows = np.stack([x[sel[f:f + per]] for f in first[ok]]) if ok.any() else np.empty((0, per))
    return rows, pd.DatetimeIndex(days[first[ok]])


def spread_series(P: Panel, legs: list[tuple[int, float]]) -> np.ndarray:
    lc = P.lc
    return sum(w * lc[:, k] for k, w in legs)


def daily_stats(s: np.ndarray, P: Panel, m: np.ndarray) -> pd.DataFrame:
    X, days = day_blocks(s, P.idx, m)
    if len(X) == 0:
        return pd.DataFrame()
    ok = np.isfinite(X).all(1)
    X, days = X[ok], days[ok]
    return pd.DataFrame({"day": days, "adf": adf_t(X), "kpss": kpss_stat(X), "hl": ar1_hl(X),
                         "sd": X.std(1)})


def screen(P: Panel, candidates: dict[str, list[tuple[int, float]]], disc: np.ndarray, top: int) -> pd.DataFrame:
    rows = []
    for name, legs in candidates.items():
        s = spread_series(P, legs)
        ds = daily_stats(s, P, disc)
        if ds.empty or len(ds) < 20:
            continue
        d = np.diff(s)[disc[1:]]
        vr, vz = vr_lm(d)
        stat = (ds.adf < ADF_CRIT) & (ds.kpss < KPSS_CRIT)
        rows.append({"name": name, "legs": json.dumps([[int(k), float(w)] for k, w in legs]), "days": len(ds),
                     "share": float(stat.mean()), "hl_med": float(ds.hl.median()), "vr12": vr, "vr_z": vz,
                     "hurst_vr": 0.5 + np.log(vr) / (2 * np.log(12)), "adf_share": float((ds.adf < ADF_CRIT).mean()),
                     "kpss_share": float((ds.kpss < KPSS_CRIT).mean()), "sd_med": float(ds.sd.median())})
    sc = pd.DataFrame(rows)
    if sc.empty:
        return sc
    sc["pass"] = (sc.hl_med >= 3) & (sc.hl_med <= 72) & (sc.vr12 < 1) & (sc.vr_z < -2) & (sc.share >= 0.25)
    sc = sc.sort_values("share", ascending=False).reset_index(drop=True)
    sc["selected"] = False
    sel = sc.index[sc["pass"]][:top]
    sc.loc[sel, "selected"] = True
    # screen b (H-PX-10..17): same cluster, HL band, VR(12) point < 1, top by share, no floor
    sc["pass_b"] = (sc.hl_med >= 3) & (sc.hl_med <= 72) & (sc.vr12 < 1)
    sc["selected_b"] = False
    sc.loc[sc.index[sc["pass_b"]][:top], "selected_b"] = True
    return sc


# ---------------------------------------------------------------------------------------------------------- signals
def rolling_z(s: np.ndarray, W: int) -> tuple[np.ndarray, np.ndarray]:
    ser = pd.Series(s)
    m = ser.rolling(W, min_periods=W).mean()
    sd = ser.rolling(W, min_periods=W).std(ddof=0)
    return ((ser - m) / sd).values, sd.values


def gate_series(P: Panel, legs: list[tuple[int, float]], s: np.ndarray, z: np.ndarray, hl_disc: float,
                active: np.ndarray, per_hour: int = 12, W3: int = 864, W1: int = DAY5) -> pd.DataFrame:
    """Gate components at each hour's last bar (index i with (i+1) % per_hour == 0 in bar time), forward-filled."""
    T = len(s)
    hour_end = np.where(((P.idx + (P.idx[1] - P.idx[0])).minute == 0) & active)[0]
    hour_end = hour_end[hour_end >= W3]
    win = np.lib.stride_tricks.sliding_window_view(s, W3)       # win[j] = s[j : j+W3]
    X = win[hour_end - W3 + 1]
    ok = np.isfinite(X).all(1)
    g1 = np.full(len(hour_end), False)
    g2 = g1.copy()
    kp = g1.copy()
    adf = np.full(len(hour_end), np.nan)
    hl = adf.copy()
    if ok.any():
        adf[ok] = adf_t(X[ok])
        hl[ok] = ar1_hl(X[ok])
        kp[ok] = kpss_stat(X[ok]) < KPSS_CRIT
    g1 = adf < ADF_CRIT
    g2 = hl <= 2 * hl_disc
    last = X[:, -W1:].mean(1)
    prev = X[:, :-W1].mean(1)
    sdd = np.diff(X, axis=1).std(1)
    brk = np.abs(last - prev) / (sdd * np.sqrt(W1))
    g3 = brk <= 0.75
    # leg return correlation over trailing W1 (A vs the rest of the spread for baskets)
    pos_legs = [(k, w) for k, w in legs if w > 0]
    neg_legs = [(k, w) for k, w in legs if w < 0]
    ra = np.diff(sum(w * P.lc[:, k] for k, w in pos_legs), prepend=np.nan)
    rb = np.diff(sum(-w * P.lc[:, k] for k, w in neg_legs), prepend=np.nan)
    cor = pd.Series(ra).rolling(W1, min_periods=W1 // 2).corr(pd.Series(rb)).values[hour_end]
    g4 = cor >= 0.5
    zmax = pd.Series(np.abs(z)).rolling(W1, min_periods=1).max().values[hour_end]
    g5 = zmax < 4.0
    df = pd.DataFrame({"i": hour_end, "adf": adf, "hl": hl, "brk": brk, "cor": cor, "zmax": zmax,
                       "g1": g1, "g2": g2, "g3": g3, "g4": g4, "g5": g5, "kpss_ok": kp})
    df["gate"] = df[["g1", "g2", "g3", "g4", "g5"]].all(1)
    return df


def expand(gdf: pd.DataFrame, col: str | list[str], T: int) -> np.ndarray:
    out = np.full(T, np.nan)
    v = gdf[col].all(1).values if isinstance(col, list) else gdf[col].values
    out[gdf.i.values] = v.astype(float)
    return pd.Series(out).ffill().fillna(0).values.astype(bool)


# ------------------------------------------------------------------------------------------------------- simulator
@dataclass
class Rule:
    z_in: float = 2.0
    z_stop: float = 4.0
    T: int = 48
    cool_stop: int = 12
    all_taker: bool = False
    z_in_short_hi: float | None = None   # asymmetric bearish variant: z_in when shorting the higher downside-beta leg
    tilt: bool = False                   # H-PX-7: skip fades long the high-beta_down leg while BTC 288-bar return < 0
    flatten_on_gate_off: bool = False


def simulate(P: Panel, legs: list[tuple[int, float]], z: np.ndarray, sd: np.ndarray, gate: np.ndarray, i0: int, i1: int,
             rule: Rule, hi_sign: int = 0, btc_down: np.ndarray | None = None, name: str = "") -> list[dict]:
    """Trades of one spread over signal bars [i0, i1). hi_sign = +1 if a long spread is long the higher beta_down leg,
    -1 if a long spread is short it, 0 unknown. Legs: (column, weight) with spread = sum w log C."""
    ks = np.array([k for k, _ in legs])
    ws = np.array([w for _, w in legs])
    aw = np.abs(ws)
    c, h, lo = P.c[:, ks], P.h[:, ks], P.lo[:, ks]
    fcs = np.cumsum(P.fund[:, ks], axis=0)
    fee_m = TAKER if rule.all_taker else MAKER
    trades = []
    i = i0
    cool_until = -1
    T_end = min(i1, len(z) - 2)
    while i < T_end:
        zi = z[i]
        if not (np.isfinite(zi) and np.isfinite(c[i]).all() and np.isfinite(c[i + 1]).all()) or i < cool_until or not gate[i]:
            i += 1
            continue
        pos = 0
        thr_short = thr_long = rule.z_in
        if rule.z_in_short_hi is not None and hi_sign != 0:
            # shorting the high-beta leg: short spread if hi_sign = +1, long spread if hi_sign = -1
            lo_thr = rule.z_in_short_hi
            hi_thr = 2 * rule.z_in - rule.z_in_short_hi
            if hi_sign > 0:
                thr_short, thr_long = lo_thr, hi_thr
            else:
                thr_short, thr_long = hi_thr, lo_thr
        if zi >= thr_short:
            pos = -1
        elif zi <= -thr_long:
            pos = 1
        if pos == 0:
            i += 1
            continue
        if rule.tilt and btc_down is not None and btc_down[i] and hi_sign != 0 and pos * hi_sign > 0:
            i += 1  # skipped by the tilt (long the high downside-beta leg in a down market)
            continue
        side = np.sign(pos * ws)
        lim = c[i]
        j = i + 1
        if rule.all_taker:
            filled = np.zeros(len(ks), bool)
        else:
            filled = np.where(side > 0, lo[j] < lim, h[j] > lim)
        if not filled.any() and not rule.all_taker:
            i += 1
            continue
        ent = np.where(filled, lim, c[j])
        fee = np.where(filled, fee_m, TAKER)
        n_tk = int((~filled).sum())
        cost = float((aw * fee).sum())
        e_idx = j
        # holding
        kind = None
        x = e_idx
        while True:
            if x >= len(z) - 2:
                kind = "eod"
                break
            zx = z[x]
            if np.isfinite(zx) and -pos * zx >= rule.z_stop:
                kind = "stop"
                break
            if np.isfinite(zx) and pos * zx >= 0:
                kind = "target"
                break
            if x - e_idx >= rule.T:
                kind = "time"
                break
            if rule.flatten_on_gate_off and not gate[x]:
                kind = "gate_off"
                break
            x += 1
        if kind in ("stop", "eod"):
            ex = c[x]
            cost += float((aw * TAKER).sum())
            n_tk += len(ks)
            x_idx = x
        else:
            lim2 = c[x]
            y = x + 1
            if rule.all_taker:
                f2 = np.zeros(len(ks), bool)
                ex = c[x]
                x_idx = x
            else:
                f2 = np.where(-side > 0, lo[y] < lim2, h[y] > lim2)
                ex = np.where(f2, lim2, c[y])
                x_idx = y
            cost += float((aw * np.where(f2, fee_m, TAKER)).sum())
            n_tk += int((~f2).sum())
        gross = float((side * aw * (ex / ent - 1)).sum())
        fund = float((side * aw * (fcs[x_idx] - fcs[e_idx - 1])).sum())
        net = gross - cost - fund
        stop_dist = (rule.z_stop - abs(zi)) * sd[i] if np.isfinite(sd[i]) else np.nan
        trades.append({"pair": name, "sig_i": i, "entry_i": e_idx, "exit_i": x_idx, "pos": pos, "z": float(zi),
                       "sd": float(sd[i]), "gross": gross, "cost": cost, "fund": fund, "net": net,
                       "R": net / ((rule.z_stop - rule.z_in) * sd[i]) if sd[i] > 0 else np.nan, "stop_dist": stop_dist,
                       "kind": kind, "n_taker": n_tk, "hold": x_idx - e_idx,
                       "long_hi": int(pos * hi_sign > 0) if hi_sign else -1,
                       "btc_down": bool(btc_down[i]) if btc_down is not None else False})
        i = x_idx + (rule.cool_stop if kind == "stop" else 0)
        if kind == "stop":
            cool_until = i
        if i <= x_idx:
            i = x_idx
    return trades


def to_frame(tr: list[dict], P: Panel) -> pd.DataFrame:
    d = pd.DataFrame(tr)
    if d.empty:
        return d
    step = P.idx[1] - P.idx[0]
    d["entry_ts"] = P.idx[d.sig_i.values] + step
    d["exit_ts"] = P.idx[d.exit_i.values] + step
    d["entry_day"] = d.entry_ts.dt.floor("D")
    d["exit_day"] = d.exit_ts.dt.floor("D")
    d["weekend"] = d.entry_ts.dt.dayofweek >= 5
    return d


def book_daily(trades: pd.DataFrame, pairs: list[str], t0: pd.Timestamp, t1: pd.Timestamp) -> pd.Series:
    days = pd.date_range(t0.floor("D"), (t1 - pd.Timedelta(seconds=1)).floor("D"), freq="D", tz="UTC")
    if trades.empty or not pairs:
        return pd.Series(0.0, index=days)
    per = trades.groupby(["exit_day", "pair"]).net.sum().unstack().reindex(index=days, columns=pairs).fillna(0.0)
    return per.mean(1)


def summarize(trades: pd.DataFrame, daily: pd.Series) -> dict:
    out = {"daily": hac_mean(daily.values * 1e4)}
    if trades.empty:
        out.update({"trades": 0})
        return out
    cm = cluster_mean(trades.net.values * 1e4, trades.entry_day.values)
    out.update({"trades": int(len(trades)), "net_bp": cm, "gross_bp": float(trades.gross.mean() * 1e4),
                "cost_bp": float(trades.cost.mean() * 1e4), "fund_bp": float(trades.fund.mean() * 1e4),
                "R": float(trades.R.mean()), "hit": float((trades.net > 0).mean()),
                "exits": trades.kind.value_counts().to_dict(), "taker_legs_per_trade": float(trades.n_taker.mean()),
                "hold_bars_med": float(trades.hold.median()), "trades_per_day": float(len(trades) / max(len(daily), 1)),
                "by_pair": trades.groupby("pair").net.agg(["count", "mean"]).assign(mean=lambda x: x["mean"] * 1e4)
                .round(2).to_dict("index")})
    return out


# ------------------------------------------------------------------------------------------------------------ run
def mask(P: Panel, a: str, b: str) -> np.ndarray:
    return np.asarray((P.idx >= ts(a)) & (P.idx < ts(b)))


def betas_4h(P: Panel, m: np.ndarray) -> pd.DataFrame:
    lc = pd.DataFrame(P.lc, index=P.idx, columns=P.syms)
    c4 = lc.resample("4h", label="left", closed="left").last()
    r4 = c4.diff()
    sel = r4.index.isin(P.idx[m][P.idx[m].hour % 4 == 0])
    r = r4[sel].dropna(how="any", subset=["BTCUSDT"])
    b = r.BTCUSDT
    rows = {}
    for s in P.syms:
        if s == "BTCUSDT":
            continue
        y = r[s]
        ok = y.notna()
        dn, up = ok & (b < 0), ok & (b > 0)
        f = lambda mm: float(np.polyfit(b[mm], y[mm], 1)[0]) if mm.sum() > 10 else np.nan
        rows[s] = {"beta_down": f(dn), "beta_up": f(up), "beta": f(ok), "n_down": int(dn.sum())}
    d = pd.DataFrame(rows).T
    d["asym"] = d.beta_down - d.beta_up
    return d


def perm_spearman(a: np.ndarray, b: np.ndarray, n: int = 5000, seed: int = 0) -> tuple[float, float]:
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    rho = stats.spearmanr(a, b).correlation
    rng = np.random.default_rng(seed)
    null = np.array([stats.spearmanr(a, rng.permutation(b)).correlation for _ in range(n)])
    return float(rho), float((null >= rho).mean())


def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    P = load_panel("5m")
    T = len(P.idx)
    lc = P.lc
    bi = P.syms.index("BTCUSDT")
    btc_ret288 = lc[:, bi] - np.concatenate([np.full(DAY5, np.nan), lc[:-DAY5, bi]])
    btc_down = np.nan_to_num(btc_ret288, nan=0.0) < 0
    res: dict = {"folds": {}}
    for seg, f in FOLDS.items():
        disc = mask(P, *f["disc"])
        test = mask(P, *f["test"])
        i0, i1 = int(np.where(test)[0][0]), int(np.where(test)[0][-1]) + 1
        cl = clusters(P, disc)
        cl_map = {s: int(cl[k]) for k, s in enumerate(P.syms)}
        bet = betas_4h(P, disc)
        bet_t = betas_4h(P, test)
        bd = {s: (bet.beta_down.get(s, np.nan) if s != "BTCUSDT" else 1.0) for s in P.syms}
        # pairs
        cand = {}
        for a in range(len(P.syms)):
            for b in range(a + 1, len(P.syms)):
                sa, sb = sorted([P.syms[a], P.syms[b]])
                ka, kb = P.syms.index(sa), P.syms.index(sb)
                if cl[ka] == cl[kb]:
                    cand[f"{sa}/{sb}"] = [(ka, 1.0), (kb, -1.0)]
        sc = screen(P, cand, disc, top=10)
        sc.to_parquet(OUT / f"screen_pairs_{seg}.parquet")
        # baskets
        bcand = {}
        for g in np.unique(cl):
            mem = [k for k in range(len(P.syms)) if cl[k] == g]
            if len(mem) >= 3:
                for k in mem:
                    others = [j for j in mem if j != k]
                    bcand[f"{P.syms[k]}~C{g}"] = [(k, 1.0)] + [(j, -1.0 / len(others)) for j in others]
        scb = screen(P, bcand, disc, top=5)
        if not scb.empty:
            scb.to_parquet(OUT / f"screen_baskets_{seg}.parquet")
        # H-PX-4: all eligible pairs, daily HL on every day of the segment
        seg_m = mask(P, "2026-01-05", "2026-07-01") if seg == "llm_in_sample" else mask(P, "2026-07-01", "2026-12-05")
        hlrows = []
        for name, legs in cand.items():
            ds = daily_stats(spread_series(P, legs), P, seg_m)
            if not ds.empty:
                ds["pair"] = name
                hlrows.append(ds)
        hl_all = pd.concat(hlrows) if hlrows else pd.DataFrame()
        if not hl_all.empty:
            hl_all.to_parquet(OUT / f"daily_hl_{seg}.parquet")
        fold = {"clusters": cl_map, "n_eligible_pairs": len(cand), "n_pass": int(sc["pass"].sum()) if not sc.empty else 0,
                "selected": sc[sc.selected].name.tolist() if not sc.empty else [],
                "baskets_selected": scb[scb.selected].name.tolist() if not scb.empty else [],
                "selected_b": sc[sc.selected_b].name.tolist() if not sc.empty else [],
                "baskets_selected_b": scb[scb.selected_b].name.tolist() if not scb.empty else [],
                "betas_disc": bet.round(3).to_dict("index"), "betas_test": bet_t.round(3).to_dict("index")}
        books: dict[str, pd.DataFrame] = {}
        gates = []
        variants = {
            "primary": Rule(), "zin1.5": Rule(z_in=1.5), "zin2.5": Rule(z_in=2.5), "T24": Rule(T=24), "T96": Rule(T=96),
            "all_taker": Rule(all_taker=True), "tilt": Rule(tilt=True), "asym_bear": Rule(z_in_short_hi=1.5),
        }
        for kind, scr, top in (("pair", sc, 10), ("basket", scb, 5)):
            if scr.empty:
                continue
            for _, row in scr[scr.selected | scr.selected_b].iterrows():
                legs = [(int(k), float(w)) for k, w in json.loads(row.legs)]
                s = spread_series(P, legs)
                z, sd = rolling_z(s, DAY5)
                hi_sign = 0
                if kind == "pair":
                    sa, sb = P.syms[legs[0][0]], P.syms[legs[1][0]]
                    hi_sign = 1 if bd[sa] > bd[sb] else -1
                act = np.zeros(T, bool)
                act[max(i0 - 2 * DAY5, 0):i1] = True
                g = gate_series(P, legs, s, z, row.hl_med, act)
                g["pair"] = row["name"]
                gates.append(g)
                ung = np.ones(T, bool)
                gmask = {"gated": expand(g, "gate", T), "gate_kpss": expand(g, ["gate", "kpss_ok"], T)}
                for gc in ("g1", "g2", "g3", "g4", "g5"):
                    gmask[f"only_{gc}"] = expand(g, gc, T)
                runs = {f"{kind}:{v}": (r, ung) for v, r in variants.items()}
                for gn, gm in gmask.items():
                    runs[f"{kind}:{gn}"] = (Rule(), gm)
                runs[f"{kind}:gated_flatten"] = (Rule(flatten_on_gate_off=True), gmask["gated"])
                runs[f"{kind}:gated_tilt"] = (Rule(tilt=True), gmask["gated"])
                for rn, (rule, gm) in runs.items():
                    tr = simulate(P, legs, z, sd, gm, i0, i1, rule, hi_sign=hi_sign, btc_down=btc_down, name=row["name"])
                    books.setdefault(rn, []).append(to_frame(tr, P))  # type: ignore[arg-type]
                # beta-hedged secondary (pairs only): beta of 5m log returns on discovery
                if kind == "pair":
                    ra, rb = np.diff(lc[:, legs[0][0]])[disc[1:]], np.diff(lc[:, legs[1][0]])[disc[1:]]
                    ok = np.isfinite(ra) & np.isfinite(rb)
                    beta = float(np.polyfit(rb[ok], ra[ok], 1)[0])
                    lb = [(legs[0][0], 1.0), (legs[1][0], -beta)]
                    sbh = spread_series(P, lb)
                    zb, sdb = rolling_z(sbh, DAY5)
                    tr = simulate(P, lb, zb, sdb, ung, i0, i1, Rule(), name=row["name"])
                    books.setdefault("pair:beta_hedged", []).append(to_frame(tr, P))
        if gates:
            gg = pd.concat(gates)
            gg["ts"] = P.idx[gg.i.values] + BAR
            gg.to_parquet(OUT / f"gate_{seg}.parquet")
        t0, t1 = ts(f["test"][0]), ts(f["test"][1])
        fold["books"] = {}
        for rn, parts in books.items():
            parts = [p for p in parts if not p.empty]
            allt = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
            for sl in ("a", "b"):
                key = ("baskets_selected" if rn.startswith("basket") else "selected") + ("_b" if sl == "b" else "")
                pairs = fold[key]
                tr = allt[allt.pair.isin(pairs)].reset_index(drop=True) if not allt.empty else allt
                daily = book_daily(tr, pairs, t0, t1)
                name = f"{sl}|{rn}"
                if not tr.empty:
                    tr.to_parquet(OUT / f"trades_{seg}_{sl}_{rn.replace(':', '_')}.parquet")
                fold["books"][name] = summarize(tr, daily)
                fold["books"][name]["daily_series_bp"] = (daily * 1e4).round(3).tolist()
                if rn in ("pair:primary", "pair:gated") and not tr.empty:
                    wk = tr[tr.weekend]
                    fold["books"][name]["weekend_bp"] = cluster_mean(wk.net.values * 1e4, wk.entry_day.values) if len(wk) > 2 else {"n": int(len(wk))}
                    fold["books"][name]["weekday_bp"] = cluster_mean(tr[~tr.weekend].net.values * 1e4, tr[~tr.weekend].entry_day.values)
        res["folds"][seg] = fold
        print(seg, "selected", fold["selected"], fold["selected_b"], "baskets", fold["baskets_selected"], fold["baskets_selected_b"], flush=True)
    (OUT / "eval.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        run()


# ---------------------------------------------------------------------------------------------- extras (4, 5, 6, 9)
def h4_weekend(seg: str) -> dict:
    d = pd.read_parquet(OUT / f"daily_hl_{seg}.parquet")
    d["lhl"] = np.log(np.clip(d.hl.replace(np.inf, 10 * DAY5), 0.5, 10 * DAY5))
    g = d.groupby("day").agg(lhl=("lhl", "mean"), lsd=("sd", lambda x: np.log(x).mean()), n=("lhl", "size"))
    g["wk"] = (pd.DatetimeIndex(g.index).dayofweek >= 5).astype(float)
    out = {}
    import statsmodels.api as sm
    for col in ("lhl", "lsd"):
        X = sm.add_constant(g.wk.values)
        f = sm.OLS(g[col].values, X).fit(cov_type="HAC", cov_kwds={"maxlags": 2})
        t = float(f.tvalues[1])
        out[col] = {"coef": float(f.params[1]), "t": t, "p_lt": float(stats.norm.cdf(t)), "days": int(len(g)),
                    "weekend_days": int(g.wk.sum()), "mean_weekday": float(g[col][g.wk == 0].mean()),
                    "mean_weekend": float(g[col][g.wk == 1].mean())}
    out["pairs"] = int(d.pair.nunique())
    return out


def h6_betas(res: dict) -> dict:
    out = {}
    for seg, f in res["folds"].items():
        a = pd.DataFrame(f["betas_disc"]).T
        b = pd.DataFrame(f["betas_test"]).T.reindex(a.index)
        rho, p = perm_spearman(a.asym.values.astype(float), b.asym.values.astype(float))
        rho2, p2 = perm_spearman(a.beta_down.values.astype(float), b.beta_down.values.astype(float))
        out[seg] = {"asym_spearman": rho, "asym_p_gt": p, "beta_down_spearman": rho2, "beta_down_p_gt": p2,
                    "n_alts": int(a.asym.notna().sum()),
                    "top_asym_disc": a.asym.astype(float).sort_values(ascending=False).head(6).round(3).to_dict(),
                    "top_beta_down_disc": a.beta_down.astype(float).sort_values(ascending=False).head(6).round(3).to_dict(),
                    "n_down_test": int(b.n_down.astype(float).median())}
    return out


def h7_tilt(seg: str, sl: str = "a") -> dict:
    p = OUT / f"trades_{seg}_{sl}_pair_primary.parquet"
    if not p.is_file():
        return {"n": 0}
    tr = pd.read_parquet(p)
    sk = tr[(tr.btc_down) & (tr.long_hi == 1)]
    out = {"skipped": cluster_mean(sk.net.values * 1e4, sk.entry_day.values) if len(sk) > 2 else {"n": int(len(sk))},
           "kept_down_mkt": cluster_mean(tr[(tr.btc_down) & (tr.long_hi == 0)].net.values * 1e4,
                                          tr[(tr.btc_down) & (tr.long_hi == 0)].entry_day.values)
           if ((tr.btc_down) & (tr.long_hi == 0)).sum() > 2 else {},
           "up_mkt": cluster_mean(tr[~tr.btc_down].net.values * 1e4, tr[~tr.btc_down].entry_day.values)
           if (~tr.btc_down).sum() > 2 else {}}
    return out


def h5_leadlag(pairs: list[str]) -> dict:
    syms = sorted({s for p in pairs for s in p.split("/")})
    P = load_panel("1m", syms)
    lc = pd.DataFrame(P.lc, index=P.idx, columns=P.syms)
    r = lc.diff()
    disc = (P.idx >= ts("2026-10-30")) & (P.idx < ts("2026-11-13"))
    val = (P.idx >= ts("2026-11-13")) & (P.idx < px_data.END)
    rows, info = [], {}
    k = 3
    for pr in pairs:
        a, b = pr.split("/")
        ra, rb = r[a], r[b]
        cab = ra[disc].corr(rb.shift(-1)[disc])     # A(t) -> B(t+1)
        cba = rb[disc].corr(ra.shift(-1)[disc])
        lead, lag = (a, b) if cab > cba else (b, a)
        info[pr] = {"leader": lead, "c_a_to_b": float(cab), "c_b_to_a": float(cba)}
        s = lc[lead] - lc[lag]
        z, _ = rolling_z(s.values, 1440)
        for kk in (1, 3, 5):
            x1 = lc[lead] - lc[lead].shift(kk)
            x2 = lc[lag] - lc[lag].shift(kk)
            y = lc[lag].shift(-kk) - lc[lag]
            d = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "z": z, "k": kk, "pair": pr})[val].dropna()
            rows.append(d)
    D = pd.concat(rows)
    D["day"] = D.index.floor("D")
    out = {"pairs": info}
    import statsmodels.api as sm
    for kk in (1, 3, 5):
        d = D[D.k == kk]
        X = sm.add_constant(d[["x1", "x2", "z"]].values)
        f = sm.OLS(d.y.values, X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.day)[0]})
        t = float(f.tvalues[1])
        daily = d.groupby("day").apply(lambda g: np.linalg.lstsq(sm.add_constant(g[["x1", "x2", "z"]].values),
                                                                 g.y.values, rcond=None)[0][1])
        q = d.x1.abs().quantile(0.9)
        top = d[d.x1.abs() >= q]
        out[f"k{kk}"] = {"coef_x1": float(f.params[1]), "t": t, "p_gt": float(1 - stats.norm.cdf(t)),
                         "n": int(len(d)), "days": int(d.day.nunique()), "daily_pos_share": float((daily > 0).mean()),
                         "top_decile_signed_move_bp": float((np.sign(top.x1) * top.y).mean() * 1e4),
                         "top_decile_abs_x1_bp": float(q * 1e4)}
    return out


def h9_1m(pairs: list[str], tag: str = "selected") -> dict:
    syms = sorted({s for p in pairs for s in p.split("/")})
    P = load_panel("1m", syms)
    T = len(P.idx)
    i0 = int(np.searchsorted(P.idx, ts("2026-11-13")))
    parts = []
    for pr in pairs:
        a, b = pr.split("/")
        legs = [(P.syms.index(a), 1.0), (P.syms.index(b), -1.0)]
        s = spread_series(P, legs)
        z, sd = rolling_z(s, 1440)
        tr = simulate(P, legs, z, sd, np.ones(T, bool), i0, T, Rule(T=240, cool_stop=60), name=pr)
        parts.append(to_frame(tr, P))
    tr = pd.concat([p for p in parts if not p.empty], ignore_index=True) if any(not p.empty for p in parts) else pd.DataFrame()
    if not tr.empty:
        tr.to_parquet(OUT / f"trades_clean_holdout_pair_1m_{tag}.parquet")
    daily = book_daily(tr, pairs, ts("2026-11-13"), px_data.END)
    out = summarize(tr, daily)
    out["daily_series_bp"] = (daily * 1e4).round(3).tolist()
    return out


def extras() -> dict:
    res = json.loads((OUT / "eval.json").read_text(encoding="utf-8"))
    ex = {"H-PX-4": {seg: h4_weekend(seg) for seg in FOLDS}, "H-PX-6": h6_betas(res),
          "H-PX-7": {seg: h7_tilt(seg, "a") for seg in FOLDS}, "H-PX-15": {seg: h7_tilt(seg, "b") for seg in FOLDS}}
    for hid5, hid9, key in (("H-PX-5", "H-PX-9", "selected"), ("H-PX-14", "H-PX-17", "selected_b")):
        ho = res["folds"]["clean_holdout"][key]
        if ho:
            ex[hid5] = h5_leadlag(ho)
            ex[hid9] = h9_1m(ho, tag=key)
    (OUT / "extras.json").write_text(json.dumps(ex, indent=1, default=float), encoding="utf-8")
    return ex


if __name__ == "__main__" and sys.argv[1:2] == ["extras"]:
    extras()


# ------------------------------------------------------------------------------------------------------- verdicts
FAMILY = {"px_pairs": ["H-PX-1", "H-PX-2", "H-PX-3", "H-PX-4", "H-PX-4b", "H-PX-8", "H-PX-9", "H-PX-10", "H-PX-11",
                       "H-PX-12", "H-PX-13", "H-PX-16", "H-PX-17"],
          "px_leadlag": ["H-PX-5", "H-PX-14"], "px_tilt": ["H-PX-6", "H-PX-7", "H-PX-15"]}


def _wk_diff(seg: str, sl: str) -> dict:
    p = OUT / f"trades_{seg}_{sl}_pair_primary.parquet"
    if not p.is_file():
        return {"n": 0}
    tr = pd.read_parquet(p)
    if tr.weekend.sum() < 3 or (~tr.weekend).sum() < 3:
        return {"n": int(len(tr)), "n_weekend": int(tr.weekend.sum())}
    import statsmodels.api as sm
    X = sm.add_constant(tr.weekend.astype(float).values)
    f = sm.OLS(tr.net.values * 1e4, X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(tr.entry_day)[0]})
    t = float(f.tvalues[1])
    return {"n": int(len(tr)), "n_weekend": int(tr.weekend.sum()), "diff_bp": float(f.params[1]), "t": t,
            "p_gt": float(1 - stats.norm.cdf(t))}


def _seg_v(mean: float, p: float, extra_ok: bool = True, n_ok: bool = True) -> str:
    if not n_ok or mean is None or not np.isfinite(mean):
        return "inconclusive"
    if mean <= 0:
        return "contradicts"
    return "supports" if (np.isfinite(p) and p < 0.05 and extra_ok) else "inconclusive"


def verdicts() -> dict:
    res = json.loads((OUT / "eval.json").read_text(encoding="utf-8"))
    ex = json.loads((OUT / "extras.json").read_text(encoding="utf-8"))
    F = res["folds"]
    V: dict = {}

    def book(seg, name):
        return F[seg]["books"].get(name, {"trades": 0, "daily": {"mean": np.nan, "p_gt": np.nan}})

    def book_h(hid, sl, name, sel_key):
        m = {}
        for seg in FOLDS:
            b = book(seg, f"{sl}|{name}")
            npairs = len(F[seg][sel_key])
            m[seg] = {"pairs": F[seg][sel_key], "trades": b.get("trades", 0), "daily": b["daily"],
                      "net_bp": b.get("net_bp"), "gross_bp": b.get("gross_bp"), "cost_bp": b.get("cost_bp"),
                      "R": b.get("R"), "hit": b.get("hit"), "exits": b.get("exits")}
            m[seg]["verdict"] = (_seg_v(b["daily"]["mean"], b["daily"].get("p_gt", np.nan),
                                        (b.get("net_bp") or {}).get("mean", -1) > 0) if npairs and b.get("trades", 0)
                                 else "inconclusive")
        V[hid] = m

    book_h("H-PX-1", "a", "pair:primary", "selected")
    book_h("H-PX-3", "a", "pair:gated", "selected")
    book_h("H-PX-8", "a", "basket:primary", "baskets_selected")
    book_h("H-PX-10", "b", "pair:primary", "selected_b")
    book_h("H-PX-12", "b", "pair:gated", "selected_b")
    book_h("H-PX-16", "b", "basket:primary", "baskets_selected_b")
    for hid, sl, key in (("H-PX-2", "a", "selected"), ("H-PX-11", "b", "selected_b")):
        m = {}
        for seg in FOLDS:
            g = np.array(book(seg, f"{sl}|pair:gated").get("daily_series_bp", []))
            u = np.array(book(seg, f"{sl}|pair:primary").get("daily_series_bp", []))
            if len(g) and len(g) == len(u) and F[seg][key]:
                d = hac_mean(g - u)
                m[seg] = {"diff_daily_bp": d, "verdict": _seg_v(d["mean"], d["p_gt"])}
            else:
                m[seg] = {"verdict": "inconclusive", "note": "no selected pairs"}
        V[hid] = m
    V["H-PX-4"] = {seg: {**ex["H-PX-4"][seg], "verdict": _seg_v(-ex["H-PX-4"][seg]["lhl"]["coef"],
                                                                 ex["H-PX-4"][seg]["lhl"]["p_lt"])} for seg in FOLDS}
    for hid, sl, key in (("H-PX-4b", "a", "selected"), ("H-PX-13", "b", "selected_b")):
        m = {}
        for seg in FOLDS:
            d = _wk_diff(seg, sl)
            ok = d.get("n_weekend", 0) >= (20 if seg == "clean_holdout" else 3)
            m[seg] = {**d, "verdict": _seg_v(d.get("diff_bp", np.nan), d.get("p_gt", np.nan), n_ok=ok and bool(F[seg][key]))}
        V[hid] = m
    for hid in ("H-PX-5", "H-PX-14"):
        x = ex.get(hid)
        if not x:
            V[hid] = {"clean_holdout": {"verdict": "inconclusive", "note": "no selected pairs"}}
            continue
        k = x["k3"]
        ok = k["daily_pos_share"] >= 0.6 and k["top_decile_signed_move_bp"] > 4
        V[hid] = {"clean_holdout": {**x, "verdict": _seg_v(k["coef_x1"], k["p_gt"], ok)}}
    for hid in ("H-PX-9", "H-PX-17"):
        x = ex.get(hid)
        if not x:
            V[hid] = {"clean_holdout": {"verdict": "inconclusive", "note": "no selected pairs"}}
            continue
        x = {k: v for k, v in x.items() if k != "daily_series_bp"}
        V[hid] = {"clean_holdout": {**x, "verdict": _seg_v(x["daily"]["mean"], x["daily"]["p_gt"],
                                                            (x.get("net_bp") or {}).get("mean", -1) > 0)
                                    if x.get("trades") else "inconclusive"}}
    V["H-PX-6"] = {seg: {**ex["H-PX-6"][seg], "verdict": _seg_v(ex["H-PX-6"][seg]["asym_spearman"],
                                                                 ex["H-PX-6"][seg]["asym_p_gt"])} for seg in FOLDS}
    for hid in ("H-PX-7", "H-PX-15"):
        m = {}
        for seg in FOLDS:
            x = ex[hid][seg]
            sk = x.get("skipped", {})
            n_ok = sk.get("n", 0) >= (15 if seg == "clean_holdout" else 3)
            m[seg] = {**x, "verdict": _seg_v(-sk.get("mean", np.nan), sk.get("p_lt", np.nan), n_ok=n_ok)}
        V[hid] = m

    def ho_p(hid):
        h = V[hid].get("clean_holdout", {})
        for path in (("daily", "p_gt"), ("diff_daily_bp", "p_gt"), ("lhl", "p_lt"), ("p_gt",), ("k3", "p_gt"),
                     ("asym_p_gt",), ("skipped", "p_lt")):
            x = h
            for k in path:
                x = x.get(k) if isinstance(x, dict) else None
            if isinstance(x, (int, float)) and np.isfinite(x):
                return float(x)
        return 1.0

    for ids in FAMILY.values():
        ps = sorted((ho_p(h), h) for h in ids)
        run = 0.0
        for r, (p, h) in enumerate(ps):
            run = max(run, min(1.0, (len(ps) - r) * p))
            V[h]["holm_p_holdout"] = run
            V[h]["raw_p_holdout"] = p
    for v in V.values():
        ho = v.get("clean_holdout", {}).get("verdict", "inconclusive")
        ins = v.get("llm_in_sample", {}).get("verdict")
        if ho == "contradicts":
            pooled = "contradicts"
        elif ins == "supports" and ho == "supports" and v["holm_p_holdout"] < 0.05:
            pooled = "supports"
        else:
            pooled = "inconclusive"
        v["pooled"] = pooled
    (OUT / "verdicts.json").write_text(json.dumps(V, indent=1, default=float), encoding="utf-8")
    return V


def record_all() -> None:
    from ai_trader.research.hypotheses import record
    V = json.loads((OUT / "verdicts.json").read_text(encoding="utf-8"))
    data = ("Bybit public v5 linear klines 5m 2026-01-01..2026-12-04 22:00 (BOS cache + px tail) and 1m 2026-10-30.., funding "
            "history, 33 crypto perps; src/ai_trader/research/px_study.py; data/research/px/out/{eval,extras,verdicts}.json")
    for hid, v in V.items():
        for seg in ("llm_in_sample", "clean_holdout"):
            if seg in v:
                mt = {k: x for k, x in v[seg].items() if k != "verdict"}
                record(hid, seg, v[seg]["verdict"], {**mt, "holm_p_holdout": v.get("holm_p_holdout")}, data=data,
                       note="PX study 2026-12-04")
        record(hid, "pooled", v["pooled"], {s: v[s]["verdict"] for s in ("llm_in_sample", "clean_holdout") if s in v},
               data=data, note="pooled")


if __name__ == "__main__" and sys.argv[1:2] == ["verdicts"]:
    for h, v in verdicts().items():
        print(h, v.get("llm_in_sample", {}).get("verdict"), v.get("clean_holdout", {}).get("verdict"), v["pooled"],
              round(v["holm_p_holdout"], 3))
if __name__ == "__main__" and sys.argv[1:2] == ["record"]:
    record_all()
