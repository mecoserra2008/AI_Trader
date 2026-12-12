"""WKMM phase A: weekend deviations of Bybit TradFi perps from the underlying's last close (H-WKMM-1..7).

    uv run python -m ai_trader.research.wkmm_study panel     -> data/research/wkmm/panel.parquet (+ paths.parquet)
    uv run python -m ai_trader.research.wkmm_study tests     -> data/research/wkmm/phaseA.json (+ records results)

Definitions are frozen in research/hypotheses.yaml (block WKMM, header in research/hypotheses_pending/WKMM.yaml).
Point-in-time: sigma_W uses only previous weekends; the event flag uses GDELT days known at t1 and z(t1).
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from ai_trader.research.tradfi_session_study import is_nyse_trading_day, nyse_session

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "wkmm"
K1M = OUT / "k1m"
NY = ZoneInfo("America/New_York")
CUTOFF = date(2026, 7, 1)
LAST_HIST_FRIDAY = date(2026, 12, 4)
SENSITIVE = {"CLUSDT", "BZUSDT", "XAUUSDT", "XAGUSDT", "PAXGUSDT", "XAUTUSDT", "EURUSDUSDT", "GBPUSDUSDT", "USDJPYUSDT",
             "USDBRLUSDT", "QQQUSDT", "TQQQUSDT", "SQQQUSDT", "SOXLUSDT", "SOXSUSDT", "SOXXUSDT", "EWYUSDT", "XLFUSDT",
             "XOMUSDT", "LMTUSDT", "XLEUSDT", "GDXUSDT"}
HOURS = list(range(0, 50))           # hours since t_c sampled for the profile
MIN_COVER = 0.8
GRI_EVENT = 1.0
ZP_EVENT = 3.0


# ---------------------------------------------------------------- calendar

def _et(d: date, hh: int, mm: int = 0) -> pd.Timestamp:
    return pd.Timestamp(datetime.combine(d, time(hh, mm), NY)).tz_convert(UTC)


def _utc(d: date, hh: int, mm: int = 0) -> pd.Timestamp:
    return pd.Timestamp(datetime(d.year, d.month, d.day, hh, mm, tzinfo=UTC))


def last_trading_day(fri: date) -> date:
    d = fri
    while not is_nyse_trading_day(d):
        d -= timedelta(days=1)
    return d


def next_nyse_open(fri: date) -> pd.Timestamp:
    d = fri + timedelta(days=3)
    while not is_nyse_trading_day(d):
        d += timedelta(days=1)
    return pd.Timestamp(nyse_session(d)[0])


def weekend_times(fri: date, aclass: str, region: str = "") -> dict[str, pd.Timestamp]:
    """Frozen WKMM clock for weekend `fri` (a Friday)."""
    ltd = last_trading_day(fri)
    sun = fri + timedelta(days=2)
    mon = fri + timedelta(days=3)
    if aclass in ("us_stock", "etf"):
        t_c = pd.Timestamp(nyse_session(ltd)[1])
        t_open = next_nyse_open(fri) + pd.Timedelta(minutes=5)
    elif aclass == "asia_equity":
        hh, mm = {"KR": (6, 30), "HK": (8, 0), "CN": (7, 0)}.get(region, (8, 0))
        t_c = _utc(ltd, hh, mm)
        t_open = _utc(mon, 0, 5) if region == "KR" else _utc(mon, 1, 35)
    elif aclass == "fx":
        t_c = _et(ltd, 17)
        t_open = _et(sun, 17, 30)
    else:  # oil, metal, metal_token
        t_c = _et(ltd, 17)
        t_open = _et(sun, 18, 30)
    return {"t_c": t_c, "ws": _et(fri, 20), "sat12": _et(fri + timedelta(days=1), 12), "t1": _utc(sun, 0),
            "te": _et(sun, 17), "t_open": t_open}


def segment(fri: date) -> str:
    return "llm_in_sample" if fri < CUTOFF else "clean_holdout"


# ---------------------------------------------------------------- data

def universe() -> pd.DataFrame:
    u = pd.read_csv(OUT / "universe.csv")
    u = u[~u.symbol.str.upper().str.contains("SPY")]
    return u


def load_k1m(sym: str) -> pd.DataFrame:
    assert "SPY" not in sym.upper()
    p = K1M / f"{sym}.parquet"
    if not p.is_file():
        return pd.DataFrame()
    df = pd.read_parquet(p)
    df["t"] = pd.to_datetime(df.t, utc=True)
    return df.sort_values("t").reset_index(drop=True)


def price_at(bars, ts: pd.Timestamp, max_stale_min: int = 60) -> float:
    """Close of the 1 m bar ending at ts (bar open = ts - 1 min); the last earlier close if missing, <= max_stale.
    `bars` is a DataFrame (t, c) or a tuple (int64 ns open times, closes)."""
    if isinstance(bars, tuple):
        tarr, carr = bars
    else:
        tarr, carr = bars.t.values.astype("datetime64[ns]").astype("int64"), bars.c.values
    key = (ts - pd.Timedelta(minutes=1)).value
    i = int(np.searchsorted(tarr, key, side="right")) - 1
    if i < 0 or key - tarr[i] > max_stale_min * 60_000_000_000:
        return np.nan
    return float(carr[i])


def grid_close(bars: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Minute-grid closes over [start, end) (bar open times), forward-filled from the last bar before start."""
    idx = pd.date_range(start, end - pd.Timedelta(minutes=1), freq="1min")
    s = bars.set_index("t").c
    s = s[~s.index.duplicated()]
    prev = s[s.index < start]
    g = s.reindex(idx)
    if len(prev):
        g.iloc[0] = g.iloc[0] if pd.notna(g.iloc[0]) else prev.iloc[-1]
    return g.ffill()


def robust_sigma(r: np.ndarray) -> float:
    r = r[np.isfinite(r)]
    if len(r) < 30:
        return np.nan
    mad = 1.4826 * np.median(np.abs(r - np.median(r)))
    if mad > 0:
        return float(mad)
    sd = float(np.std(r))       # illiquid books: > 50 % zero minutes -> MAD 0; fall back to the sd (documented)
    return sd if sd > 0 else np.nan


def variance_ratio(r5: np.ndarray, q: int = 12) -> tuple[float, float]:
    """Lo-MacKinlay VR(q) on 5 m returns with the heteroskedasticity-robust z2 (overlapping q-sums)."""
    r5 = r5[np.isfinite(r5)]
    n = len(r5)
    if n < 4 * q:
        return np.nan, np.nan
    mu = r5.mean()
    e = r5 - mu
    v1 = np.sum(e**2) / n
    if v1 <= 0:
        return np.nan, np.nan
    cs = np.convolve(r5, np.ones(q), "valid")
    vq = np.sum((cs - q * mu) ** 2) / (len(cs) * q)
    vr = vq / v1
    # z2 (heteroskedasticity-robust)
    theta = 0.0
    den = np.sum(e**2) ** 2
    for j in range(1, q):
        dj = n * np.sum(e[j:] ** 2 * e[:-j] ** 2) / den
        theta += (2 * (q - j) / q) ** 2 * dj
    z = (vr - 1) / np.sqrt(theta / n) if theta > 0 else np.nan
    return float(vr), float(z)


def build_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per symbol-weekend (scalars) + long table of hourly deviation paths."""
    u = universe()
    u = u[u.analysis]
    rows, paths, wq_rets = [], [], {}
    for _, m in u.iterrows():
        sym = m.symbol
        bars = load_k1m(sym)
        if not len(bars):
            continue
        per = []
        for fri_s, b in bars.groupby("fri"):
            fri = date.fromisoformat(fri_s)
            if fri > LAST_HIST_FRIDAY + timedelta(days=7):
                continue
            tt = weekend_times(fri, m.aclass, m.region if isinstance(m.region, str) else "")
            b = b.reset_index(drop=True)
            tc = (b.t.values.astype("datetime64[ns]").astype("int64"), b.c.values)
            wq = b[(b.t >= tt["ws"]) & (b.t < tt["te"])]
            n_wq = int((tt["te"] - tt["ws"]) / pd.Timedelta(minutes=1))
            cover = len(wq) / n_wq
            active = float((wq.v > 0).mean()) if len(wq) else 0.0
            g = grid_close(b, tt["ws"], tt["te"])
            r1 = np.diff(np.log(g.values))
            pre = b[(b.t >= tt["t_c"] - pd.Timedelta(minutes=390)) & (b.t < tt["t_c"])]
            sig_f = float(np.std(np.diff(np.log(pre.c.values)))) if len(pre) > 60 else np.nan
            p_ref = price_at(tc, tt["t_c"], 15)
            g5 = g.iloc[::5].values
            r5 = np.diff(np.log(g5))
            vr, vz = variance_ratio(r5)
            row = {"symbol": sym, "fri": fri, "aclass": m.aclass, "segment": segment(fri), "complete": bool(b.complete.all()),
                   "cover": cover, "active": active, "p_ref": p_ref, "sig_f": sig_f, "vr": vr, "vr_z": vz,
                   "sig_wq_own": robust_sigma(r1),
                   "sig_wq_sd": float(np.std(r1[np.isfinite(r1)])) if np.isfinite(r1).sum() > 30 else np.nan, "turn_wq": float(wq.to.sum()) if len(wq) else 0.0}
            for k in ("ws", "sat12", "t1", "te", "t_open"):
                row[f"p_{k}"] = price_at(tc, tt[k], 60)
                row[f"min_{k}"] = (tt[k] - tt["t_c"]) / pd.Timedelta(minutes=1)
            # max |d| inside W_q from 1 m highs / lows
            if len(wq) and np.isfinite(p_ref):
                row["maxabs_d"] = float(max(np.log(wq.h.max() / p_ref), -np.log(wq.l.min() / p_ref)))
            else:
                row["maxabs_d"] = np.nan
            per.append(row)
            wq_rets[(sym, fri)] = r1
            if np.isfinite(p_ref):
                for h in HOURS:
                    ts = tt["t_c"] + pd.Timedelta(hours=h)
                    if ts > tt["te"]:
                        break
                    paths.append({"symbol": sym, "fri": fri, "h": h, "d": np.log(price_at(tc, ts, 60) / p_ref)})
        # point-in-time sigma_W: previous 4 complete weekends (>= 2)
        per = sorted(per, key=lambda r: r["fri"])
        for i, r in enumerate(per):
            prev = [x for x in per[:i] if x["complete"] and x["cover"] >= MIN_COVER][-4:]
            r["n_prev"] = len(prev)
            r["sig_w"] = float(np.median([x["sig_wq_own"] for x in prev])) if len(prev) >= 2 else np.nan
            r["sig_w_sd"] = float(np.median([x["sig_wq_sd"] for x in prev])) if len(prev) >= 2 else np.nan  # H-WKMM-*b
        rows += per
    panel = pd.DataFrame(rows)
    for k in ("ws", "sat12", "t1", "te", "t_open"):
        panel[f"d_{k}"] = np.log(panel[f"p_{k}"] / panel.p_ref)
        panel[f"z_{k}"] = panel[f"d_{k}"] / (panel.sig_w * np.sqrt(panel[f"min_{k}"]))
    panel["r_open"] = np.log(panel.p_t_open / panel.p_te)
    panel["min_open_te"] = panel.min_t_open - panel.min_te
    pth = pd.DataFrame(paths)
    OUT.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(OUT / "panel.parquet", index=False)
    pth.to_parquet(OUT / "paths.parquet", index=False)
    np.save(OUT / "wq_keys.npy", np.array([f"{s}|{f}" for s, f in wq_rets], dtype=object), allow_pickle=True)
    return panel, pth


def build_grids(symbols: list[str]) -> None:
    """Cache W_q minute grids per weekend: data/research/wkmm/grid/<fri>.npz with O/H/L/C [T, N] float64 and symbols.
    Minutes without a trade carry the last close in O/H/L/C (no trade-through possible). Each symbol file is read once."""
    acc: dict[str, dict[str, list]] = {}
    for sym in symbols:
        bars = load_k1m(sym)
        if not len(bars):
            continue
        for fri_s, b in bars.groupby("fri"):
            fri = date.fromisoformat(fri_s)
            tt = weekend_times(fri, "us_stock")
            idx = pd.date_range(tt["ws"], tt["te"] - pd.Timedelta(minutes=1), freq="1min")
            bb = b.set_index("t")
            bb = bb[~bb.index.duplicated()]
            g = bb.reindex(idx)
            c = g.c.copy()
            prev = bb[bb.index < idx[0]].c
            if pd.isna(c.iloc[0]) and len(prev):
                c.iloc[0] = prev.iloc[-1]
            c = c.ffill()
            if c.isna().any():
                continue
            has = (g.v.fillna(0) > 0).values
            a = acc.setdefault(fri_s, {"s": [], "O": [], "H": [], "L": [], "C": []})
            a["s"].append(sym)
            a["O"].append(np.where(has, g.o.values, c.values))
            a["H"].append(np.where(has, g.h.values, c.values))
            a["L"].append(np.where(has, g.l.values, c.values))
            a["C"].append(c.values)
    gd = OUT / "grid"
    gd.mkdir(parents=True, exist_ok=True)
    for fri_s, a in acc.items():
        np.savez_compressed(gd / f"{fri_s}.npz", syms=np.array(a["s"]), O=np.array(a["O"]).T, H=np.array(a["H"]).T,
                            L=np.array(a["L"]).T, C=np.array(a["C"]).T)


def load_grid(fri: date) -> dict | None:
    f = OUT / "grid" / f"{fri.isoformat()}.npz"
    if not f.is_file():
        return None
    z = np.load(f, allow_pickle=False)
    return {"syms": [str(x) for x in z["syms"]], "O": z["O"], "H": z["H"], "L": z["L"], "C": z["C"]}


# ---------------------------------------------------------------- inference helpers

def nw_mean(x: np.ndarray, lags: int = 2) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return {"mean": float(np.mean(x)) if n else np.nan, "se": np.nan, "t": np.nan, "n": n}
    res = sm.OLS(x, np.ones(n)).fit(cov_type="HAC", cov_kwds={"maxlags": min(lags, n - 2)})
    return {"mean": float(res.params[0]), "se": float(res.bse[0]), "t": float(res.tvalues[0]), "n": n}


def p_lower(t: float, n: int) -> float:
    """One-sided p for H1: mean < 0 (Student-t, n-1 df)."""
    return float(stats.t.cdf(t, max(n - 1, 1))) if np.isfinite(t) else np.nan


def p_upper(t: float, n: int) -> float:
    return float(stats.t.sf(t, max(n - 1, 1))) if np.isfinite(t) else np.nan


def tost(mean: float, se: float, n: int, margin: float) -> float:
    """TOST p (max of the two one-sided p) for |mean| < margin."""
    if not np.isfinite(se) or se <= 0:
        return np.nan
    df = max(n - 1, 1)
    p1 = stats.t.sf((mean + margin) / se, df)   # H0 mean <= -margin
    p2 = stats.t.cdf((mean - margin) / se, df)  # H0 mean >= margin
    return float(max(p1, p2))


def cluster_ols(y, x, groups) -> dict:
    y, x, groups = np.asarray(y, float), np.asarray(x, float), np.asarray(groups)
    ok = np.isfinite(y) & np.isfinite(x)
    y, x, groups = y[ok], x[ok], groups[ok]
    if len(y) < 10 or len(np.unique(groups)) < 3:
        return {"slope": np.nan, "se": np.nan, "t": np.nan, "n": int(len(y)), "g": int(len(np.unique(groups)))}
    X = sm.add_constant(x)
    res = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(groups)[0]})
    return {"slope": float(res.params[1]), "se": float(res.bse[1]), "t": float(res.tvalues[1]), "const": float(res.params[0]),
            "r2": float(res.rsquared), "n": int(len(y)), "g": int(len(np.unique(groups)))}


def holm(p: dict[str, float]) -> dict[str, float]:
    items = sorted([(k, v) for k, v in p.items() if np.isfinite(v)], key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, v) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    for k, v in p.items():
        out.setdefault(k, np.nan)
    return out


# ---------------------------------------------------------------- events

def gri_daily() -> pd.Series:
    f = pd.read_parquet(ROOT / "data" / "research" / "sent" / "features_market.parquet")
    f["date"] = pd.to_datetime(f["date"]).dt.date
    return f.set_index("date")["gri_GLOBAL"]


def event_flags(panel: pd.DataFrame) -> pd.DataFrame:
    gri = gri_daily()
    out = []
    for fri, g in panel.groupby("fri"):
        vals = [gri.get(fri), gri.get(fri + timedelta(days=1))]
        vals = [v for v in vals if v is not None and np.isfinite(v)]
        e_news = (max(vals) >= GRI_EVENT) if vals else None
        zp = g[g.symbol.isin(["XAUUSDT", "CLUSDT"])].z_t1.abs()
        e_price = bool((zp >= ZP_EVENT).any()) if len(zp.dropna()) else False
        out.append({"fri": fri, "gri_max": max(vals) if vals else np.nan, "e_news": bool(e_news) if e_news is not None else False,
                    "gri_missing": not vals, "e_price": e_price, "event": bool(e_news) or e_price,
                    "zmax_xau_cl_t1": float(zp.max()) if len(zp.dropna()) else np.nan})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- tests

def eligible(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel[(panel.cover >= MIN_COVER) & panel.complete & np.isfinite(panel.sig_w) & (panel.sig_w > 0)
              & np.isfinite(panel.p_ref) & (panel.fri <= LAST_HIST_FRIDAY)].copy()
    return p


def per_weekend(p: pd.DataFrame, col: str) -> pd.Series:
    return p.groupby("fri")[col].mean().sort_index()


def verdict_from(p_one: float, sign_ok: bool, n_w: int, min_w: int = 8) -> str:
    if n_w < min_w:
        return "inconclusive"
    if not sign_ok:
        return "contradicts"
    return "supports" if p_one < 0.05 else "inconclusive"


def with_sd_sigma(panel: pd.DataFrame) -> pd.DataFrame:
    """Block WKMM_b: sigma_W := sd-based weekend sigma; z columns recomputed (the MAD version is kept as sig_w_mad)."""
    q = panel.copy()
    q["sig_w_mad"] = q.sig_w
    q["sig_w"] = q.sig_w_sd
    for k in ("ws", "sat12", "t1", "te", "t_open"):
        q[f"z_{k}"] = q[f"d_{k}"] / (q.sig_w * np.sqrt(q[f"min_{k}"]))
    return q


def run_tests(panel: pd.DataFrame, record: bool = False) -> dict:
    ev = event_flags(panel)
    p = eligible(panel).merge(ev[["fri", "event", "e_news", "e_price"]], on="fri", how="left")
    p["sens"] = p.symbol.isin(SENSITIVE)
    res: dict = {"n_symbol_weekends": int(len(p)), "n_symbols": int(p.symbol.nunique()),
                 "weekends": {s: int(p[p.segment == s].fri.nunique()) for s in ("llm_in_sample", "clean_holdout")},
                 "events": ev.assign(fri=ev.fri.astype(str)).to_dict("records")}
    # ---- descriptive: distribution of |d| and max|d|
    desc = []
    for (seg, ac), g in p.groupby(["segment", "aclass"]):
        desc.append({"segment": seg, "aclass": ac, "n": len(g), "symbols": g.symbol.nunique(),
                     "absd_te_bp_med": float(np.nanmedian(np.abs(g.d_te)) * 1e4),
                     "absd_te_bp_p90": float(np.nanpercentile(np.abs(g.d_te.dropna()), 90) * 1e4) if g.d_te.notna().any() else np.nan,
                     "maxabs_bp_med": float(np.nanmedian(g.maxabs_d) * 1e4),
                     "maxabs_bp_p90": float(np.nanpercentile(g.maxabs_d.dropna(), 90) * 1e4) if g.maxabs_d.notna().any() else np.nan,
                     "absz_te_med": float(np.nanmedian(np.abs(g.z_te))),
                     "sigw_1m_bp_med": float(np.nanmedian(g.sig_w) * 1e4),
                     "sigf_1m_bp_med": float(np.nanmedian(g.sig_f) * 1e4),
                     "ratio_w_f_med": float(np.nanmedian(g.sig_w / g.sig_f)),
                     "vr_med": float(np.nanmedian(g.vr)), "active_med": float(np.nanmedian(g.active))})
    res["desc"] = desc
    pvals: dict[str, dict[str, float]] = {"llm_in_sample": {}, "clean_holdout": {}}
    out_h: dict[str, dict] = {}
    for seg in ("llm_in_sample", "clean_holdout", "pooled"):
        q = p if seg == "pooled" else p[p.segment == seg]
        hs: dict[str, dict] = {}
        # H1: calm-weekend drift (TOST, margin 0.15)
        c = q[~q.event.fillna(False)]
        w = per_weekend(c, "z_te")
        m = nw_mean(w.values)
        pt = tost(m["mean"], m["se"], m["n"], 0.15)
        v = "inconclusive" if m["n"] < 8 else ("supports" if pt < 0.05 else ("contradicts" if abs(m["mean"]) > 0.15 and abs(m["t"]) > 2 else "inconclusive"))
        hs["H-WKMM-1"] = {**m, "p_tost": pt, "verdict": v, "p_one": pt,
                          "by_class": {ac: nw_mean(per_weekend(g, "z_te").values) for ac, g in c.groupby("aclass")},
                          "event_weekends": nw_mean(per_weekend(q[q.event.fillna(False)], "z_te").values)}
        # H2: VR(60/5)
        w = per_weekend(q.assign(vrm1=q.vr - 1), "vrm1")
        m = nw_mean(w.values)
        med = float(np.nanmedian(q.groupby("symbol").vr.median()))
        pl = p_lower(m["t"], m["n"])
        v = "inconclusive" if m["n"] < 8 else ("contradicts" if m["mean"] + 1 >= 1 else ("supports" if med < 0.9 and pl < 0.05 else "inconclusive"))
        hs["H-WKMM-2"] = {**m, "vr_mean": m["mean"] + 1, "vr_median_sym": med, "p_one": pl, "verdict": v,
                          "by_class": {ac: float(np.nanmedian(g.vr)) for ac, g in q.groupby("aclass")},
                          "frac_z_below_m1.96": float(np.nanmean(q.vr_z < -1.96))}
        # H3: reversion toward P_ref
        ys, xs, gs = [], [], []
        for k in ("sat12", "t1"):
            rem = (q.d_te - q[f"d_{k}"]) / (q.sig_w * np.sqrt(q.min_te - q[f"min_{k}"]))
            ys.append(rem.values)
            xs.append(q[f"z_{k}"].values)
            gs.append(q.fri.astype(str).values)
        r = cluster_ols(np.concatenate(ys), np.concatenate(xs), np.concatenate(gs))
        pl = p_lower(r["t"], r["g"])
        v = "inconclusive" if r["g"] < 8 else ("contradicts" if r["slope"] > 0 else ("supports" if r["slope"] < -0.1 and pl < 0.05 else "inconclusive"))
        hs["H-WKMM-3"] = {**r, "p_one": pl, "verdict": v,
                          "by_class": {ac: cluster_ols(((g.d_te - g.d_t1) / (g.sig_w * np.sqrt(g.min_te - g.min_t1))).values,
                                                       g.z_t1.values, g.fri.astype(str).values) for ac, g in q.groupby("aclass")}}
        # H4: martingale into the reopen
        y = q.r_open / (q.sig_f * np.sqrt(q.min_open_te.clip(lower=1)))
        x = q.d_te / (q.sig_f * np.sqrt(q.min_te))
        r = cluster_ols(y.values, x.values, q.fri.astype(str).values)
        ru = cluster_ols(q.r_open.values, q.d_te.values, q.fri.astype(str).values)
        pt = tost(r["slope"], r["se"], r["g"], 0.2) if np.isfinite(r["slope"]) else np.nan
        v = "inconclusive" if r["g"] < 8 else ("supports" if pt < 0.05 else ("contradicts" if abs(r["slope"]) > 0.2 and abs(r["t"]) > 2 else "inconclusive"))
        bycl = {}
        for ac, g in q.groupby("aclass"):
            bycl[ac] = cluster_ols(g.r_open.values, g.d_te.values, g.fri.astype(str).values)
        hs["H-WKMM-4"] = {**r, "p_tost": pt, "p_one": pt, "verdict": v, "unscaled": ru, "by_class_unscaled": bycl}
        # H5: event drift continuation in S
        s = q[q.sens]
        cont = np.sign(s.d_t1) * (s.d_te - s.d_t1) / (s.sig_w * np.sqrt(s.min_te - s.min_t1))
        s = s.assign(cont=cont)
        we = per_weekend(s[s.event.fillna(False)], "cont")
        wc = per_weekend(s[~s.event.fillna(False)], "cont")
        m = nw_mean(we.values)
        pu = p_upper(m["t"], m["n"])
        v = "inconclusive" if m["n"] < 4 else ("contradicts" if m["mean"] < 0 else ("supports" if pu < 0.05 else "inconclusive"))
        hs["H-WKMM-5"] = {**m, "p_one": pu, "verdict": v, "calm_placebo": nw_mean(wc.values),
                          "news_only": nw_mean(per_weekend(s[s.e_news.fillna(False)], "cont").values),
                          "price_only": nw_mean(per_weekend(s[s.e_price.fillna(False)], "cont").values),
                          "by_symbol_event": {sym: float(g.cont.mean()) for sym, g in s[s.event.fillna(False)].groupby("symbol")},
                          "n_event_weekends": int(q[q.event.fillna(False)].fri.nunique())}
        # H6: sensitivity DiD
        q2 = q.assign(az=np.abs(q.z_te))
        wk = q2.groupby(["fri", "sens"]).az.mean().unstack()
        evw = ev.set_index("fri").event.reindex(wk.index).fillna(False)
        def did(idx):
            ww, ee = wk.loc[idx], evw.loc[idx]
            if ee.sum() < 1 or (~ee).sum() < 1 or ww.isna().all().any():
                return np.nan
            ls_ = np.log(ww[True][ee].mean() / ww[True][~ee].mean())
            lr = np.log(ww[False][ee].mean() / ww[False][~ee].mean())
            return float(ls_ - lr)
        wk = wk.dropna()
        evw = evw.reindex(wk.index)
        d0 = did(wk.index) if True in wk.columns and False in wk.columns else np.nan
        rng = np.random.default_rng(12)
        boots = []
        if np.isfinite(d0):
            for _ in range(2000):
                idx = rng.choice(wk.index, len(wk.index), replace=True)
                boots.append(did(idx))
        boots = np.array([b for b in boots if np.isfinite(b)])
        pb = float(np.mean(boots <= 0)) if len(boots) else np.nan
        n_ev = int(evw.sum()) if len(evw) else 0
        v = "inconclusive" if n_ev < 3 or len(wk) < 8 else ("contradicts" if d0 < 0 else ("supports" if pb < 0.05 else "inconclusive"))
        ratios = {}
        for sym, g in q2.groupby("symbol"):
            e_ = g[g.event.fillna(False)].az.mean()
            c_ = g[~g.event.fillna(False)].az.mean()
            ratios[sym] = float(e_ / c_) if c_ > 0 and np.isfinite(e_) else np.nan
        hs["H-WKMM-6"] = {"did_log": d0, "p_one": pb, "verdict": v, "n_event_weekends": n_ev,
                          "ratio_by_symbol": dict(sorted(((k, v_) for k, v_ in ratios.items() if np.isfinite(v_)), key=lambda kv: -kv[1]))}
        out_h[seg] = hs
        if seg in pvals:
            for h, d in hs.items():
                pvals[seg][h] = d.get("p_one", np.nan)
    res["hyp"] = out_h
    res["pvals_raw"] = pvals
    return res


def factor_structure(panel: pd.DataFrame, mm_syms: list[str]) -> dict:
    """H-WKMM-7: PCA of hourly standardised W_q returns across MM-universe equities; out-of-sample QQQ beta hedge."""
    u = universe().set_index("symbol")
    eq = [s for s in mm_syms if u.loc[s, "aclass"] in ("us_stock", "etf")]
    out = {}
    for seg in ("llm_in_sample", "clean_holdout"):
        mats = []
        fr = sorted(panel[(panel.segment == seg) & (panel.fri <= LAST_HIST_FRIDAY)].fri.unique())
        for fri in fr:
            gr = load_grid(fri)
            if gr is None:
                continue
            cols = {}
            for j, s_ in enumerate(gr["syms"]):
                if s_ in eq:
                    cols[s_] = np.diff(np.log(gr["C"][::60, j]))
            if len(cols) >= 5:
                df = pd.DataFrame(cols)
                df = (df - df.mean()) / df.std(ddof=0).replace(0, np.nan)
                df["fri"] = fri
                mats.append(df)
        if not mats:
            out[seg] = {"verdict": "inconclusive", "note": "no data"}
            continue
        allm = pd.concat(mats, ignore_index=True)
        X = allm.drop(columns="fri")
        keep = X.columns[X.notna().mean() > 0.6]
        C = X[keep].corr(min_periods=30).fillna(0).values.copy()
        np.fill_diagonal(C, 1)
        ev = np.sort(np.linalg.eigvalsh(C))[::-1]
        pc1 = float(ev[0] / ev.sum())
        # out-of-sample beta hedge to QQQ: beta from previous 4 weekends
        ratios = []
        if "QQQUSDT" in keep:
            for s in keep:
                if s == "QQQUSDT":
                    continue
                res_v, raw_v = [], []
                for i, fri in enumerate(fr):
                    prev = allm[allm.fri.isin(fr[max(0, i - 4):i])][[s, "QQQUSDT"]].dropna()
                    cur = allm[allm.fri == fri][[s, "QQQUSDT"]].dropna()
                    if len(prev) < 60 or len(cur) < 20:
                        continue
                    beta = np.cov(prev[s], prev.QQQUSDT)[0, 1] / np.var(prev.QQQUSDT)
                    res_v.append(np.var(cur[s] - beta * cur.QQQUSDT))
                    raw_v.append(np.var(cur[s]))
                if raw_v:
                    ratios.append(np.sum(res_v) / np.sum(raw_v))
        med_ratio = float(np.median(ratios)) if ratios else np.nan
        mean_corr = float((C.sum() - len(C)) / (len(C) ** 2 - len(C)))
        v = "supports" if pc1 >= 0.4 and med_ratio <= 0.6 else ("contradicts" if pc1 < 0.25 or med_ratio > 0.8 else "inconclusive")
        out[seg] = {"pc1_share": pc1, "pc2_share": float(ev[1] / ev.sum()), "n_names": int(len(keep)), "mean_corr": mean_corr,
                    "median_resid_ratio_qqq": med_ratio, "n_weekends": len(mats), "verdict": v}
    return out


def class_corr(panel: pd.DataFrame) -> dict:
    """Correlation of total weekend moves d(T_e) across asset-class factors (per weekend class means)."""
    p = eligible(panel)
    w = p.groupby(["fri", "aclass"]).d_te.mean().unstack()
    picks = {}
    for s in ("QQQUSDT", "XAUUSDT", "CLUSDT", "SOXLUSDT", "NVDAUSDT", "MSTRUSDT", "EURUSDUSDT", "XAGUSDT", "AAPLUSDT"):
        g = p[p.symbol == s].set_index("fri").d_te
        if len(g):
            picks[s] = g
    pk = pd.DataFrame(picks)
    return {"class_corr": w.corr(min_periods=8).round(2).to_dict(), "pick_corr": pk.corr(min_periods=8).round(2).to_dict(),
            "n_weekends": int(len(w))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["panel", "tests"])
    a = ap.parse_args(argv)
    if a.cmd == "panel":
        panel, pth = build_panel()
        print(len(panel), "symbol-weekends;", panel.symbol.nunique(), "symbols")
    else:
        panel = pd.read_parquet(OUT / "panel.parquet")
        panel["fri"] = pd.to_datetime(panel.fri).dt.date
        res = run_tests(panel)
        res_b = run_tests(with_sd_sigma(panel))
        res["hyp_b"] = res_b["hyp"]
        res["events_b"] = res_b["events"]
        res["desc_b"] = res_b["desc"]
        (OUT / "phaseA.json").write_text(json.dumps(res, default=lambda o: None if isinstance(o, float) and not np.isfinite(o) else str(o), indent=1), encoding="utf-8")
        for tag in ("hyp", "hyp_b"):
            print(tag)
            for s_, hs in res[tag].items():
                for h, d in hs.items():
                    print(f"  {s_:14s} {h:10s} " + " ".join(f"{k}={d.get(k):.4g}" if isinstance(d.get(k), float) else f"{k}={d.get(k)}" for k in ("mean", "slope", "p_one", "verdict", "n", "g")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
