"""MACROPC data: the real-time macro panel (one row per monthly origin, every value as known at that origin) and BTC monthly
realised variance rows with HAR terms (frozen at the premise commit)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import polars as pl

from . import common as C


# ============================================================================ calendar
def month_add(d: date, k: int) -> date:
    y, m = divmod(d.year * 12 + d.month - 1 + k, 12)
    return date(y, m + 1, 1)


def months(lo: str, hi: str) -> list[date]:
    """First days of months in [lo, hi)."""
    a, b = date.fromisoformat(lo).replace(day=1), date.fromisoformat(hi)
    out = []
    while a < b:
        out.append(a)
        a = month_add(a, 1)
    return out


def utc(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, tzinfo=UTC)


# ============================================================================ macro snapshots
def file_series(sid: str) -> pd.DataFrame:
    """data/research/macro/<sid>.parquet: obs_date, value, eff (effective_ts = min(rule_ts, first_seen_ts), revisions later)."""
    df = pl.read_parquet(C.MACRO / f"{sid}.parquet").drop_nulls("value").select("obs_date", "value", "effective_ts").to_pandas()
    df["eff"] = pd.to_datetime(df.effective_ts, utc=True)
    return df.sort_values(["obs_date", "eff"]).reset_index(drop=True)[["obs_date", "value", "eff"]]


def snap_file(df: pd.DataFrame, t: datetime) -> tuple[np.ndarray, np.ndarray]:
    """(obs dates, values) known at t: per obs the latest row with eff <= t."""
    m = df[df.eff <= pd.Timestamp(t)]
    if m.empty:
        return np.array([], dtype=object), np.array([])
    m = m.drop_duplicates("obs_date", keep="last")
    return np.array(pd.to_datetime(m.obs_date).dt.date.tolist(), dtype=object), m.value.to_numpy(float)


class Sources:
    """Snapshot provider: file rows for every series; ALFRED real-time vintages (macro_models.Vintages) for C.ALFRED when
    alfred=True."""

    def __init__(self, alfred: bool = True) -> None:
        self.alfred = alfred
        self.f = {s: file_series(s) for s in C.SERIES}
        self.V = None
        if alfred:
            from ai_trader.research.macro_models import Vintages

            self.V = Vintages(list(C.ALFRED))

    def snap(self, sid: str, t: datetime) -> tuple[np.ndarray, np.ndarray]:
        if self.alfred and sid in C.ALFRED and self.V is not None and self.V.has(sid):
            o, v, _ = self.V.asof(sid, t)
            return np.array(o, dtype=object), np.asarray(v, dtype=float)
        return snap_file(self.f[sid], t)


def raw_panel(src: Sources, origins: list[date]) -> dict:
    """Per series and origin: L (last known value), Y (12-month log change x 100 of monthly series, same snapshot), age (days
    from the last obs to the origin)."""
    out = {}
    for s in C.SERIES:
        L, Y, A = [], [], []
        for o in origins:
            t = utc(o)
            ob, v = src.snap(s, t)
            if len(ob) == 0:
                L.append(np.nan), Y.append(np.nan), A.append(np.nan)
                continue
            last = ob[-1]
            L.append(float(v[-1]))
            A.append(float((o - (last if isinstance(last, date) else pd.Timestamp(last).date())).days))
            if "yoy" in C.CANDS[s]:
                d12 = month_add(last, -12)
                hit = np.where(ob == d12)[0]
                Y.append(100 * np.log(v[-1] / v[hit[0]]) if len(hit) and v[hit[0]] > 0 and v[-1] > 0 else np.nan)
            else:
                Y.append(np.nan)
        out[s] = {"L": np.array(L), "Y": np.array(Y), "age": np.array(A)}
    return out


def transform(raw: dict, s: str, kind: str) -> np.ndarray:
    L, Y = raw[s]["L"], raw[s]["Y"]
    lag = lambda a: np.r_[np.nan, a[:-1]]  # noqa: E731
    with np.errstate(invalid="ignore", divide="ignore"):
        if kind == "lvl":
            return L.copy()
        if kind == "d":
            return L - lag(L)
        if kind == "llvl":
            return np.where(L > 0, np.log(L), np.nan)
        if kind == "dlog":
            lg = np.where(L > 0, np.log(L), np.nan)
            return lg - lag(lg)
        if kind == "yoy":
            return Y.copy()
        if kind == "dyoy":
            return Y - lag(Y)
    raise ValueError(kind)


def stationarity(x: np.ndarray) -> dict:
    """ADF (constant, AIC lags) and KPSS (level, auto lags) p-values; pass iff ADF p < 0.05 and KPSS p > 0.05."""
    import warnings

    from statsmodels.tsa.stattools import adfuller, kpss

    x = x[np.isfinite(x)]
    if len(x) < 24 or np.std(x) < C.MIN_SD:
        return {"n": int(len(x)), "adf_p": None, "kpss_p": None, "pass": False, "constant": bool(len(x) and np.std(x) < C.MIN_SD)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = float(adfuller(x, regression="c", autolag="AIC")[1])
        k = float(kpss(x, regression="c", nlags="auto")[1])
    return {"n": int(len(x)), "adf_p": a, "kpss_p": k, "pass": bool(a < C.ADF_P and k > C.KPSS_P)}


def choose_transforms(raw: dict, origins: list[date], spec_to: str = C.SPEC_TO) -> tuple[dict, dict]:
    """The first candidate passing ADF + KPSS on origins before spec_to, else the last candidate (macro data only)."""
    sel = np.array([o < date.fromisoformat(spec_to) for o in origins])
    choice, tests = {}, {}
    for s in C.SERIES:
        tests[s] = {}
        pick = None
        for k in C.CANDS[s]:
            r = stationarity(transform(raw, s, k)[sel])
            tests[s][k] = r
            if pick is None and r["pass"]:
                pick = k
        choice[s] = pick or C.CANDS[s][-1]
    return choice, tests


def panel(src: Sources, end: str = C.PANEL_END, choice: dict | None = None) -> dict:
    """Real-time macro panel: origins = first days of months PANEL_FROM .. end; Z (K x p) transformed features in C.SERIES order;
    row k uses only values known at origin k (00:00 UTC)."""
    origins = months(C.PANEL_FROM, end)
    raw = raw_panel(src, origins)
    if choice is None:
        choice, tests = choose_transforms(raw, origins)
    else:
        tests = {}
    Z = np.column_stack([transform(raw, s, choice[s]) for s in C.SERIES])
    return {"origins": origins, "Z": Z, "cols": list(C.SERIES), "choice": choice, "tests": tests, "raw": raw}


# ============================================================================ BTC
def _yf_close() -> dict:
    p = pd.read_parquet(C.COTX / "BTC-USD.parquet").dropna(subset=["close"])
    p["d"] = pd.to_datetime(p["date"]).dt.date
    p = p.drop_duplicates("d", keep="last")
    return dict(zip(p.d, p.close.astype(float), strict=True))


def bn_hourly(end_ms: int = C.END_MS) -> pl.DataFrame:
    """casclong/bn1h BTCUSDT (main + refresh, stresscorr.data.read_bn1h), bars opening before end_ms, filler runs removed
    (stresscorr.data.valid_bars): the same bars vovrep.data.bn_bars gives OSA-COTR-BTC at END_MS."""
    from ai_trader.research.stresscorr.data import read_bn1h, valid_bars

    df, _ = read_bn1h("BTCUSDT")
    df = df.filter(pl.col("ts") < end_ms)
    if df.height:
        df = df.filter(pl.Series(valid_bars(df)))
    return df


def btc_daily(end_ms: int = C.END_MS, bn: pl.DataFrame | None = None) -> pd.DataFrame:
    """UTC daily closes: yfinance BTC-USD before BN_FROM, bn1h BTCUSDT (close of the 23:00 UTC bar) from it; log returns between
    consecutive calendar days (r dated by the day whose close ends it; known at the next day's 00:00 UTC)."""
    yf = _yf_close()
    lo = date.fromisoformat(C.BN_FROM)
    rows = {d: c for d, c in yf.items() if d < lo}
    bn = bn if bn is not None else bn_hourly(end_ms)
    b = bn.select("ts", "close").to_pandas()
    b["dt"] = pd.to_datetime(b.ts, unit="ms", utc=True)
    last = b[b.dt.dt.hour == 23]
    for dt, c in zip(last.dt, last.close.astype(float), strict=True):
        if dt.date() >= lo:
            rows[dt.date()] = c
    s = pd.Series(rows).sort_index()
    out = pd.DataFrame({"d": s.index, "close": s.values})
    prev = out.d.shift(1)
    out["r"] = np.where([(a - b_).days == 1 if isinstance(b_, date) else False for a, b_ in zip(out.d, prev, strict=True)],
                        np.log(out.close / out.close.shift(1)), np.nan)
    return out


def daily_sq(daily: pd.DataFrame) -> dict:
    return {d: (r * r if np.isfinite(r) else np.nan) for d, r in zip(daily.d, daily.r, strict=True)}


def hourly_daily_rv(bn: pl.DataFrame) -> dict:
    """Per UTC day: sum of squared 1h log returns between consecutive valid bars (close to close), scaled by 24 / valid count;
    NaN when fewer than 20 valid returns."""
    b = bn.select("ts", "close").to_pandas().sort_values("ts")
    ts, c = b.ts.to_numpy(np.int64), b.close.to_numpy(float)
    ok = np.r_[False, np.diff(ts) == 3_600_000]
    r = np.r_[np.nan, np.diff(np.log(c))]
    r[~ok] = np.nan
    day = pd.to_datetime(ts + 3_600_000, unit="ms", utc=True).date     # a return is dated by its bar's close
    df = pd.DataFrame({"d": day, "r2": r * r})
    g = df.groupby("d").r2.agg(["sum", "count"])
    return {d: (float(s) * 24 / n if n >= 20 else np.nan) for d, s, n in zip(g.index, g["sum"], g["count"], strict=True)}


def _mean_over(dv: dict, d0: date, d1: date) -> tuple[float, int, int]:
    """mean of per-day values over [d0, d1), n days, n finite."""
    vals, n = [], 0
    d = d0
    while d < d1:
        n += 1
        x = dv.get(d, np.nan)
        if np.isfinite(x):
            vals.append(x)
        d += timedelta(days=1)
    return (float(np.mean(vals)) if vals else np.nan), n, len(vals)


def monthly_rows(dv: dict, lo: str = C.TARGET_FROM, hi: str | None = None, require_full: bool = True) -> pd.DataFrame:
    """One row per target month m (origin = first day of m, 00:00 UTC): rv = mean per-day variance over m (all days finite),
    y = log(rv); HAR terms known at the origin: xw = log mean over the last 7 days, xm = log rv of m-1, xq = log mean over
    m-3 .. m-1 (each needs every day finite); seg / era by target month."""
    last = max(d for d, x in dv.items() if np.isfinite(x))
    hi = hi or str(month_add(last.replace(day=1), 1))
    rows = []
    for m in months(lo, hi):
        nxt = month_add(m, 1)
        rv, n, k = _mean_over(dv, m, nxt)
        w, nw, kw = _mean_over(dv, m - timedelta(days=7), m)
        pm, npm, kpm = _mean_over(dv, month_add(m, -1), m)
        q, nq, kq = _mean_over(dv, month_add(m, -3), m)
        if kw < nw or kpm < npm or kq < nq:
            continue
        if require_full and k < n:
            continue
        era = C.era_of(str(m))
        rows.append({"month": m, "rv": rv, "y": np.log(max(rv, C.RV_FLOOR)), "xw": np.log(max(w, C.RV_FLOOR)),
                     "xm": np.log(max(pm, C.RV_FLOOR)), "xq": np.log(max(q, C.RV_FLOOR)), "era": era,
                     "seg": "HO" if era == "HO" else ("IS" if era in C.ERAS else None)})
    return pd.DataFrame(rows)


def har_X(rows: pd.DataFrame) -> np.ndarray:
    return np.column_stack([np.ones(len(rows)), rows.xw.to_numpy(float), rows.xm.to_numpy(float), rows.xq.to_numpy(float)])
