"""VOLTF stage 1: realised-variance forecasts and P(vol keeps rising) (block VOLTF, H-VOLTF-1..6).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.voltf_vol features --cls L [--symbols ...]
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.voltf_vol p2 --cls L

Per symbol and horizon h (L: base 5 m grid, h in {30m, 1h, 4h, 24h}; T: base 1 h grid, h in {4h, 24h}):
* origins = the non-overlapping h-grid aligned to UTC multiples of h (fitting and scoring); prediction rows = every close
  of the paired rule bar (5m <-> 30m, 15m <-> 1h, 1h <-> 4h, 4h <-> 24h) where the gate p is needed.
* features at t use bars <= t; target RV(t, t+h] = sum of squared base log returns (coverage >= 80% of the bars).
* M0 EWMA (0.94 on the h-grid), M1 log-HAR, M2 + diurnal/weekend, M3 HAR-RS-J-L, M4 + log Garman-Klass: per asset OLS,
  monthly expanding refits on origins whose label ended before the refit, first forecast after MIN_DAYS of history;
  M5/M6 GARCH(1,1)-t / GJR-GARCH-t on h-grid returns (D8 only), yearly refits on the trailing 2 years.
* P1 = HAR-implied P(UP) from M2 with a Student-t (method of moments on the in-fit residuals).
* P2 = pooled logistic per class (scale-free inputs), quarterly expanding refits (rows: OOS M2 gaps only), isotonic
  calibration on the trailing 25% of the training rows (Platt if fewer than 2,000).
Outputs data/research/voltf/stage1/<cls>/origins_<SYM>_<h>.parquet, pred_<SYM>_<h>.parquet, then p2 adds the column p2 and
writes origins_<h>.parquet (pooled, for scoring) and gate/<SYM>_<h>.parquet (p at every rule-bar close).
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research import voltf_data as V

S1 = V.OUT / "stage1"
GATE = V.OUT / "gate"
L_H = {"30m": 6, "1h": 12, "4h": 48, "24h": 288}                 # bars of 5 m
L_W = {"30m": [6, 48, 288, 2016], "1h": [12, 48, 288, 2016], "4h": [48, 288, 2016], "24h": [288, 2016, 8640]}
L_STEP = {"30m": 1, "1h": 3, "4h": 12, "24h": 48}               # prediction-row stride (rule bar 5m, 15m, 1h, 4h)
T_H = {"4h": 4, "24h": 24}                                      # bars of 1 h
T_W = {"4h": [4, 24, 168], "24h": [24, 168, 720]}
T_STEP = {"4h": 1, "24h": 4}
MIN_DAYS = {"L": 180, "T": 60}                                  # T: labelled deviation (short histories), diary 2026-12-13
LAM = 0.94
GARCH_REFITS = [datetime(2022, 7, 1, tzinfo=UTC)] + [datetime(y, 1, 1, tzinfo=UTC) for y in (2023, 2024, 2025, 2026)]
P2_CAP = 300_000
SEED = 20261213
EPS = 1e-14
DAY_MS = 86_400_000


def cls_cfg(cls: str) -> tuple[dict, dict, dict, int]:
    """(horizon bars, HAR windows, prediction stride, base bar minutes)."""
    return (L_H, L_W, L_STEP, 5) if cls == "L" else (T_H, T_W, T_STEP, 60)


# ====================================================================== base grids
def grid_T(sym: str) -> tuple[int, dict[str, np.ndarray]]:
    """T: the symbol's lake 1 h bars on a regular 1 h grid from its first bar."""
    f = pl.read_parquet(V.BARS / f"{sym}_1h.parquet")
    ms = f["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    t0 = int(ms.min()) // DAY_MS * DAY_MS          # midnight UTC: origins and 4 h prediction rows align with the lake 4 h closes
    n = int((int(V.AS_OF.timestamp() * 1000) - t0) // 3_600_000)
    idx = (ms - t0) // 3_600_000
    ok = (idx >= 0) & (idx < n)
    out = {}
    for k in ("open", "high", "low", "close"):
        x = np.full(n, np.nan)
        x[idx[ok]] = f[k].to_numpy()[ok]
        out[k] = x
    return t0, out


def prefix(x: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.nan_to_num(x))])


class Grid:
    """Prefix sums of a symbol's base-grid returns; window sums for windows ending at bar index i (inclusive)."""

    def __init__(self, t0: int, bar_ms: int, g: dict[str, np.ndarray]):
        self.t0, self.bar_ms, self.n = t0, bar_ms, len(g["close"])
        c = g["close"]
        r = np.full(self.n, np.nan)
        r[1:] = np.log(c[1:] / c[:-1])
        self.r = r
        ok = np.isfinite(r)
        r0 = np.where(ok, r, 0.0)
        self.P = {"rv": prefix(r0**2), "pos": prefix(np.where(r0 > 0, r0**2, 0)), "neg": prefix(np.where(r0 < 0, r0**2, 0)),
                  "bv": prefix(np.abs(r0) * np.abs(np.r_[0.0, r0[:-1]])), "r": prefix(r0), "ok": prefix(ok.astype(float))}
        self.g = g

    def time_ms(self, i: np.ndarray) -> np.ndarray:
        """Close time of bar i."""
        return self.t0 + (np.asarray(i, dtype=np.int64) + 1) * self.bar_ms

    def back(self, key: str, i: np.ndarray, w: int, min_cov: float = 0.8) -> np.ndarray:
        """Sum over bars i-w+1..i (NaN if the window starts before the grid or coverage < min_cov)."""
        i = np.asarray(i)
        lo = i + 1 - w
        out = np.full(len(i), np.nan)
        m = lo >= 0
        P, Pk = self.P["ok"], self.P[key]
        cov = P[i[m] + 1] - P[lo[m]]
        v = Pk[i[m] + 1] - Pk[lo[m]]
        out[m] = np.where(cov >= min_cov * w, v * (w / np.maximum(cov, 1)), np.nan)   # rescale to full coverage
        return out

    def fwd(self, key: str, i: np.ndarray, w: int, min_cov: float = 0.8) -> np.ndarray:
        """Sum over bars i+1..i+w."""
        i = np.asarray(i)
        hi = i + 1 + w
        out = np.full(len(i), np.nan)
        m = hi <= self.n
        P, Pk = self.P["ok"], self.P[key]
        cov = P[hi[m]] - P[i[m] + 1]
        v = Pk[hi[m]] - Pk[i[m] + 1]
        out[m] = np.where(cov >= min_cov * w, v * (w / np.maximum(cov, 1)), np.nan)
        return out

    def gk(self, i: np.ndarray, w: int) -> np.ndarray:
        """Garman-Klass variance of the window i-w+1..i from the base OHLC."""
        hi = pl.Series(self.g["high"]).fill_nan(None).rolling_max(w, min_samples=max(1, int(0.8 * w))).to_numpy()
        lo = pl.Series(self.g["low"]).fill_nan(None).rolling_min(w, min_samples=max(1, int(0.8 * w))).to_numpy()
        i = np.asarray(i)
        o_idx = i + 1 - w
        o = np.where(o_idx >= 0, self.g["open"][np.maximum(o_idx, 0)], np.nan)
        c = self.g["close"][i]
        H, L = hi[i].astype(float), lo[i].astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            return 0.5 * np.log(H / L) ** 2 - (2 * math.log(2) - 1) * np.log(c / o) ** 2


# ====================================================================== features
def calendar_flags(ms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(Sat/Sun UTC at t, TradFi weekend window at t) for the bar starting at t."""
    from ai_trader.research.calendar import add_calendar

    ts = pl.from_epoch(pl.Series(ms), time_unit="ms").dt.replace_time_zone("UTC")
    wd = ts.dt.weekday().to_numpy()
    wk = add_calendar(pl.DataFrame({"event_ts": ts}))["tradfi_weekend"].to_numpy().astype(float)
    return (wd >= 6).astype(float), wk


def asof(ts_known: np.ndarray, val: np.ndarray, t: np.ndarray) -> np.ndarray:
    j = np.searchsorted(ts_known, t, side="right") - 1
    return np.where(j >= 0, val[np.maximum(j, 0)], np.nan)


class Aux:
    def __init__(self):
        dv = pl.read_parquet(V.AUX / "dvol.parquet").filter(pl.col("entity") == "BTC").sort("known_ts")
        self.dv_t = dv["known_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
        self.dv_v = dv["value"].to_numpy().astype(float)
        self.fu = pl.read_parquet(V.AUX / "funding.parquet")
        self.oi = pl.read_parquet(V.AUX / "oi.parquet")

    def funding(self, sym: str, t: np.ndarray) -> np.ndarray:
        f = self.fu.filter(pl.col("symbol") == sym).sort("known_ts")
        if f.height == 0:
            return np.full(len(t), np.nan)
        return asof(f["known_ts"].dt.epoch("ms").to_numpy().astype(np.int64), f["rate"].cast(pl.Float64).to_numpy(), t)

    def oi_chg(self, sym: str, t: np.ndarray) -> np.ndarray:
        f = self.oi.filter(pl.col("symbol") == sym).sort("known_ts")
        if f.height == 0:
            return np.full(len(t), np.nan)
        kt = f["known_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
        v = np.log(np.maximum(f["open_interest"].to_numpy().astype(float), 1e-12))
        return asof(kt, v, t) - asof(kt, v, t - DAY_MS)


def features(G: Grid, h: str, idx: np.ndarray, cls: str, btc: dict | None, aux: Aux | None, sym: str) -> dict[str, np.ndarray]:
    H, W, _, bar_min = cls_cfg(cls)
    nh = H[h]
    day = 1440 // bar_min
    t = G.time_ms(idx)
    f: dict[str, np.ndarray] = {"ms": t}
    with np.errstate(divide="ignore", invalid="ignore"):
        rv_prev = G.back("rv", idx, nh)
        f["lrv_prev"] = np.log(rv_prev + EPS)
        f["lrv_next"] = np.log(G.fwd("rv", idx, nh) + EPS)
        for w in W[h]:
            f[f"har_{w}"] = np.log(G.back("rv", idx, w) * nh / w + EPS)
        f["lrs_pos"] = np.log(G.back("pos", idx, nh) + EPS)
        f["lrs_neg"] = np.log(G.back("neg", idx, nh) + EPS)
        rv1d = G.back("rv", idx, day) * nh / day
        bv = G.back("bv", idx, nh) * math.pi / 2
        f["jump"] = np.log1p(np.maximum(rv_prev - bv, 0) / (rv1d + EPS))
        sd = np.sqrt(rv1d)
        f["lev_h"] = np.minimum(G.back("r", idx, nh), 0) / sd
        f["lev_d"] = np.minimum(G.back("r", idx, day), 0) / np.sqrt(G.back("rv", idx, day))
        gk = G.gk(idx, nh)
        f["lgk"] = np.where(gk > 0, np.log(np.where(gk > 0, gk, 1.0)), np.nan)   # flat windows (H = L) carry no range information
    tod = ((t // 60_000) % 1440) / 1440.0
    for k in (1, 2, 3):
        f[f"s{k}"] = np.sin(2 * math.pi * k * tod) if h != "24h" else np.zeros(len(t))
        f[f"c{k}"] = np.cos(2 * math.pi * k * tod) if h != "24h" else np.zeros(len(t))
    f["satsun"], f["tradfi_wk"] = calendar_flags(t)
    if btc is not None:
        f["btc_rel"] = np.interp(t, btc["ms"], btc["lrv_prev"], left=np.nan, right=np.nan) - f["lrv_prev"] if sym != "BTCUSDT" else np.zeros(len(t))
    if aux is not None:
        if cls == "L":
            dv = asof(aux.dv_t, aux.dv_v, t)
            f["vrp"] = np.log((dv / 100.0) ** 2 * nh * bar_min / (365 * 1440) + EPS) - np.log(rv1d + EPS)
        fu = aux.funding(sym, t)
        f["absfund"] = np.abs(fu) * 1e4
        oc = aux.oi_chg(sym, t)
        f["oi_miss"] = (~np.isfinite(oc)).astype(float)
        f["oi_chg"] = np.nan_to_num(oc)
    f["UP"] = np.where(np.isfinite(f["lrv_next"]) & np.isfinite(f["lrv_prev"]), (f["lrv_next"] > f["lrv_prev"]).astype(float), np.nan)
    return f


def design(f: dict[str, np.ndarray], h: str, cls: str, model: str) -> np.ndarray:
    W = cls_cfg(cls)[1][h]
    har = [f[f"har_{w}"] for w in W]
    diur = [f[k] for k in ("s1", "c1", "s2", "c2", "s3", "c3")] if h != "24h" else []
    cal = [f["satsun"], f["tradfi_wk"]]
    cols = har if model == "M1" else har + diur + cal
    if model in ("M3", "M4"):
        cols = har[1:] + [f["lrs_pos"], f["lrs_neg"], f["jump"], f["lev_h"], f["lev_d"]] + diur + cal
    if model == "M4":
        cols = cols + [f["lgk"]]
    n = len(f["ms"])
    return np.column_stack([np.ones(n)] + cols)


# ====================================================================== per-asset fits
def month_starts(first_ms: int, min_days: int) -> list[int]:
    d = datetime.fromtimestamp(first_ms / 1000, UTC) + timedelta(days=min_days)
    m = datetime(d.year, d.month, 1, tzinfo=UTC)
    if m < d:
        m = datetime(d.year + (d.month == 12), d.month % 12 + 1, 1, tzinfo=UTC)
    out = []
    while m < V.AS_OF:
        out.append(int(m.timestamp() * 1000))
        m = datetime(m.year + (m.month == 12), m.month % 12 + 1, 1, tzinfo=UTC)
    return out


def t_mom(res: np.ndarray) -> tuple[float, float]:
    """Student-t (nu, scale) by the method of moments: nu = 4 + 6 / excess kurtosis (cap 4.1..60)."""
    res = res[np.isfinite(res)]
    s = float(res.std(ddof=1))
    k = float(np.mean((res - res.mean()) ** 4) / s**4 - 3) if s > 0 else 0.0
    nu = float(np.clip(4 + 6 / k, 4.1, 60)) if k > 0 else 60.0
    return nu, s * math.sqrt((nu - 2) / nu)


def fit_ols_piecewise(Xo: np.ndarray, yo: np.ndarray, end_o: np.ndarray, refits: list[int], Xp_list: list[tuple[np.ndarray, np.ndarray]]):
    """Monthly expanding OLS. Returns, for each (X, ms) in Xp_list, (mean, s, nu) arrays; NaN before the first refit."""
    outs = [(np.full(len(ms), np.nan), np.full(len(ms), np.nan), np.full(len(ms), np.nan)) for _, ms in Xp_list]
    ok_o = np.all(np.isfinite(Xo), axis=1) & np.isfinite(yo)
    for k, T in enumerate(refits):
        tr = ok_o & (end_o <= T)
        if tr.sum() < 10 * Xo.shape[1]:
            continue
        b, *_ = np.linalg.lstsq(Xo[tr], yo[tr], rcond=None)
        res = yo[tr] - Xo[tr] @ b
        nu, _ = t_mom(res)
        s = float(res.std(ddof=Xo.shape[1]))
        T1 = refits[k + 1] if k + 1 < len(refits) else 2**62
        for (X, ms), (m, ss, nn) in zip(Xp_list, outs, strict=True):
            sel = (ms >= T) & (ms < T1)
            m[sel] = X[sel] @ b
            ss[sel] = s
            nn[sel] = nu
    return outs


def ewma_h(rv: np.ndarray) -> np.ndarray:
    """M0 on the origin sequence: forecast at origin k = EWMA after observing RV(t-h, t]."""
    out = np.full(len(rv), np.nan)
    ok = np.where(np.isfinite(rv))[0]
    if len(ok) < 30:
        return out
    v = float(np.nanmean(rv[ok[:30]]))
    for k in range(ok[0], len(rv)):
        if np.isfinite(rv[k]):
            v = LAM * v + (1 - LAM) * rv[k]
        if k >= ok[29]:
            out[k] = v
    return out


def garch_forecasts(r: np.ndarray, ms: np.ndarray, gjr: bool) -> np.ndarray:
    """One-step variance forecasts on the h-grid return sequence (yearly refits on the trailing 2 years)."""
    from arch import arch_model

    out = np.full(len(r), np.nan)
    refits = [int(d.timestamp() * 1000) for d in GARCH_REFITS]
    rr = np.nan_to_num(r)
    for k, T in enumerate(refits):
        tr = (ms < T) & (ms >= T - 2 * 365 * DAY_MS) & np.isfinite(r)
        if tr.sum() < 300:
            continue
        sc = 1.0 / float(np.std(r[tr]))
        try:
            res = arch_model(r[tr] * sc, mean="Zero", vol="GARCH", p=1, o=int(gjr), q=1, dist="t", rescale=False).fit(disp="off", show_warning=False)
        except Exception:  # noqa: BLE001
            continue
        pr = res.params
        om, a, g, b = pr["omega"] / sc**2, pr["alpha[1]"], (pr["gamma[1]"] if gjr else 0.0), pr["beta[1]"]
        T1 = refits[k + 1] if k + 1 < len(refits) else 2**62
        start = int(np.argmax(tr))
        v = float(np.var(r[tr]))
        for j in range(start, len(r)):
            if ms[j] >= T1:
                break
            x = rr[j]
            v = om + (a + g * (x < 0)) * x * x + b * v      # forecast for (t, t+h] after observing r over (t-h, t]
            if ms[j] >= T:
                out[j] = v
    return out


def build_symbol(sym: str, cls: str, btc_cache: dict | None, aux: Aux) -> dict:
    H, W, STEP, bar_min = cls_cfg(cls)
    if cls == "L":
        t0, n = V.common_grid()
        G = Grid(t0, 300_000, V.grid_5m(sym, t0, n))
    else:
        t0, g = grid_T(sym)
        G = Grid(t0, 3_600_000, g)
    first_ok = int(np.argmax(np.isfinite(G.r)))
    od = S1 / cls
    od.mkdir(parents=True, exist_ok=True)
    info = {"symbol": sym}
    for h, nh in H.items():
        i_or = np.arange(nh - 1, G.n, nh)
        i_or = i_or[i_or >= first_ok + max(W[h])]
        i_pr = np.arange(STEP[h] - 1, G.n, STEP[h])
        i_pr = i_pr[i_pr >= first_ok + max(W[h])]
        btc = btc_cache.get(h) if btc_cache else None
        fo = features(G, h, i_or, cls, btc, aux, sym)
        fp = features(G, h, i_pr, cls, btc, aux, sym)
        if cls == "L" and sym == "BTCUSDT" and btc_cache is not None:
            btc_cache[h] = {"ms": fp["ms"], "lrv_prev": fp["lrv_prev"]}
        end_o = fo["ms"] + nh * G.bar_ms
        refits = month_starts(int(G.time_ms(np.array([first_ok]))[0]), MIN_DAYS[cls])
        y = fo["lrv_next"]
        rv_prev_o = np.exp(fo["lrv_prev"]) - EPS
        fo["f_M0"] = ewma_h(np.where(np.isfinite(fo["lrv_prev"]), rv_prev_o, np.nan))
        for mname in ("M1", "M2", "M3", "M4"):
            Xo, Xp = design(fo, h, cls, mname), design(fp, h, cls, mname)
            (mo, so, nuo), (mp, sp, nup) = fit_ols_piecewise(Xo, y, end_o, refits, [(Xo, fo["ms"]), (Xp, fp["ms"])])
            fo[f"lf_{mname}"], fo[f"f_{mname}"] = mo, np.exp(mo + so**2 / 2)
            if mname == "M2":
                from scipy.stats import t as tdist

                for f_, m_, s_, nu_ in ((fo, mo, so, nuo), (fp, mp, sp, nup)):
                    sc = s_ * np.sqrt(np.maximum(nu_ - 2, 1e-6) / nu_)
                    f_["m2"], f_["s2"] = m_, s_
                    f_["P1"] = 1 - tdist.cdf((f_["lrv_prev"] - m_) / sc, np.nan_to_num(nu_, nan=60.0))
                    f_["P1"] = np.where(np.isfinite(m_), f_["P1"], np.nan)
                    f_["gap"] = m_ - f_["lrv_prev"]
        if cls == "L" and sym in V.D8:
            r_o = G.back("r", i_or, nh, min_cov=0.8)
            fo["f_M5"] = garch_forecasts(r_o, fo["ms"], gjr=False)
            fo["f_M6"] = garch_forecasts(r_o, fo["ms"], gjr=True)
        fo["symbol"] = np.full(len(fo["ms"]), sym)
        fp["symbol"] = np.full(len(fp["ms"]), sym)
        to32 = lambda d: pl.DataFrame({k: (v.astype(np.float32) if isinstance(v, np.ndarray) and v.dtype.kind == "f" else v) for k, v in d.items()})  # noqa: E731
        to32(fo).write_parquet(od / f"origins_{sym}_{h}.parquet")
        keep = ["ms", "symbol", "m2", "s2", "P1", "gap", "lrv_prev"] + P2_FEATS[cls] + [f"har_{w}" for w in W[h]]
        to32({k: fp[k] for k in dict.fromkeys(keep) if k in fp}).write_parquet(od / f"pred_{sym}_{h}.parquet")
        info[h] = {"origins": int(np.isfinite(fo["lf_M2"]).sum()), "pred": int(np.isfinite(fp["m2"]).sum())}
    return info


# ====================================================================== pooled logistic P2
P2_FEATS = {
    "L": ["gap", "lrs_pos", "lrs_neg", "jump", "lev_h", "lev_d", "lgk", "s1", "c1", "s2", "c2", "s3", "c3", "satsun", "tradfi_wk",
          "btc_rel", "vrp", "absfund", "oi_chg", "oi_miss"],
    "T": ["gap", "lrs_pos", "lrs_neg", "jump", "lev_h", "lev_d", "lgk", "s1", "c1", "s2", "c2", "s3", "c3", "satsun", "tradfi_wk",
          "absfund", "oi_chg", "oi_miss"],
}


def p2_matrix(df: pl.DataFrame, cls: str, h: str) -> np.ndarray:
    """Scale-free inputs: HAR terms relative to the last-h log RV (the gap carries the level forecast)."""
    W = cls_cfg(cls)[1][h]
    cols = []
    lp = df["lrv_prev"].to_numpy().astype(float)
    for c in P2_FEATS[cls]:
        x = df[c].to_numpy().astype(float) if c in df.columns else np.zeros(df.height)
        if c in ("lrs_pos", "lrs_neg", "lgk"):
            x = x - lp
        cols.append(x)
    for w in W[1:]:
        k = f"har_{w}"
        if k in df.columns:
            cols.append(df[k].to_numpy().astype(float) - lp)
    return np.column_stack(cols)


def quarter_starts(first: datetime) -> list[int]:
    m = datetime(first.year, ((first.month - 1) // 3) * 3 + 1, 1, tzinfo=UTC)
    out = []
    while m < V.AS_OF:
        if m >= first:
            out.append(int(m.timestamp() * 1000))
        mm = m.month + 3
        m = datetime(m.year + (mm > 12), (mm - 1) % 12 + 1, 1, tzinfo=UTC)
    return out


def fit_p2(cls: str, h: str) -> dict:
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    H = cls_cfg(cls)[0]
    od = S1 / cls
    fs = sorted(od.glob(f"origins_*_{h}.parquet"))
    fs = [f for f in fs if f.name.count("_") == 2]
    O = pl.concat([pl.read_parquet(f) for f in fs], how="diagonal_relaxed").sort("ms")
    bar_ms = 300_000 if cls == "L" else 3_600_000
    end = O["ms"].to_numpy().astype(np.int64) + H[h] * bar_ms
    X = p2_matrix(O, cls, h)
    y = O["UP"].to_numpy().astype(float)
    ok = np.isfinite(O["gap"].to_numpy().astype(float)) & np.isfinite(y)
    first = datetime.fromtimestamp(float(O.filter(pl.Series(ok))["ms"].min()) / 1000, UTC)
    refits = quarter_starts(first + timedelta(days=1))
    rng = np.random.default_rng(SEED)
    models = []
    for T in refits:
        tr = np.where(ok & (end <= T))[0]
        if len(tr) < 2000:
            continue
        if len(tr) > P2_CAP:
            tr = np.sort(rng.choice(tr, P2_CAP, replace=False))
        n_fit = int(0.75 * len(tr))
        a, c = tr[:n_fit], tr[n_fit:]
        Xa = X[a]
        mu = np.nanmean(Xa, axis=0)
        sd = np.nanstd(Xa, axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        Z = lambda M: np.nan_to_num((M - mu) / sd)  # noqa: E731
        lr = LogisticRegression(C=1.0, max_iter=500).fit(Z(Xa), y[a])
        pc = lr.predict_proba(Z(X[c]))[:, 1]
        if len(c) >= 2000:
            cal = ("iso", IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(pc, y[c]))
        else:
            lg = np.log(np.clip(pc, 1e-6, 1 - 1e-6) / (1 - np.clip(pc, 1e-6, 1 - 1e-6)))
            cal = ("platt", LogisticRegression(C=1e6).fit(lg[:, None], y[c]))
        models.append({"T": T, "mu": mu, "sd": sd, "lr": lr, "cal": cal, "n": len(tr)})
    with open(od / f"p2_{h}.pkl", "wb") as fh:
        pickle.dump(models, fh)
    return {"h": h, "refits": len(models), "first": models[0]["T"] if models else None, "rows": O.height}


def p2_apply(models: list[dict], X: np.ndarray, ms: np.ndarray) -> np.ndarray:
    out = np.full(len(ms), np.nan)
    for k, m in enumerate(models):
        T1 = models[k + 1]["T"] if k + 1 < len(models) else 2**62
        sel = (ms >= m["T"]) & (ms < T1)
        if not sel.any():
            continue
        Z = np.nan_to_num((X[sel] - m["mu"]) / m["sd"])
        p = m["lr"].predict_proba(Z)[:, 1]
        kind, cal = m["cal"]
        if kind == "iso":
            out[sel] = cal.predict(p)
        else:
            lg = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
            out[sel] = cal.predict_proba(lg[:, None])[:, 1]
    return out


def apply_p2(cls: str, h: str) -> dict:
    od = S1 / cls
    with open(od / f"p2_{h}.pkl", "rb") as fh:
        models = pickle.load(fh)
    GATE.mkdir(parents=True, exist_ok=True)
    pooled = []
    for f in sorted(od.glob(f"origins_*_{h}.parquet")):
        if f.name.count("_") != 2:
            continue
        sym = f.name.split("_")[1]
        O = pl.read_parquet(f)
        bad = ~np.isfinite(O["gap"].to_numpy().astype(float))
        p = p2_apply(models, p2_matrix(O, cls, h), O["ms"].to_numpy().astype(np.int64))
        p[bad] = np.nan
        cols = [c for c in O.columns if c.startswith(("f_", "lf_")) or c in ("ms", "symbol", "lrv_prev", "lrv_next", "UP", "P1", "gap", "m2", "s2", "vrp")]
        pooled.append(O.select(cols).with_columns(pl.Series("P2", p.astype(np.float32))))
        P = pl.read_parquet(od / f"pred_{sym}_{h}.parquet")
        badp = ~np.isfinite(P["gap"].to_numpy().astype(float))
        pp = p2_apply(models, p2_matrix(P, cls, h), P["ms"].to_numpy().astype(np.int64))
        pp[badp] = np.nan
        P.select("ms", "m2", "s2", "P1", "lrv_prev").with_columns(pl.Series("p", pp.astype(np.float32))).write_parquet(GATE / f"{sym}_{h}.parquet")
    pl.concat(pooled, how="diagonal_relaxed").write_parquet(od / f"origins_{h}.parquet")
    return {"h": h, "symbols": len(pooled)}


# ====================================================================== CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["features", "p2"])
    ap.add_argument("--cls", default="L", choices=["L", "T"])
    ap.add_argument("--symbols", nargs="*")
    a = ap.parse_args(argv)
    if a.cmd == "features":
        syms = a.symbols or (V.UNIVERSE_L if a.cls == "L" else V.UNIVERSE_T)
        if a.cls == "L" and "BTCUSDT" in syms:
            syms = ["BTCUSDT"] + [s for s in syms if s != "BTCUSDT"]
        V.refuse_spy(list(syms))
        aux = Aux()
        btc: dict = {}
        if a.cls == "L" and "BTCUSDT" not in syms:
            pb = {}
            for h in L_H:
                p = S1 / "L" / f"pred_BTCUSDT_{h}.parquet"
                if p.exists():
                    d = pl.read_parquet(p)
                    pb[h] = {"ms": d["ms"].to_numpy().astype(np.int64), "lrv_prev": d["lrv_prev"].to_numpy().astype(float)}
            btc = pb
        for s in syms:
            if not ((V.BARS / f"{s}_5m.parquet").exists() if a.cls == "L" else (V.BARS / f"{s}_1h.parquet").exists()):
                print(json.dumps({"symbol": s, "skipped": "no bars"}), flush=True)
                continue
            t = time.time()
            info = build_symbol(s, a.cls, btc if a.cls == "L" else None, aux)
            info["secs"] = round(time.time() - t, 1)
            print(json.dumps(info), flush=True)
    else:
        for h in cls_cfg(a.cls)[0]:
            print(json.dumps(fit_p2(a.cls, h)), flush=True)
            print(json.dumps(apply_p2(a.cls, h)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
