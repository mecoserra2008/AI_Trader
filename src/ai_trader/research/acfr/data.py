"""ACFR bar panels from the stored Binance USD-M 1m klines (no download) with point-in-time regime labels.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.acfr.data build [SYM ...]

Per symbol -> data/research/acfr/bars/{SYM}.npz with, for every freq in FREQS (prefix '<freq>_'):
  ts (bar open, ms), valid, r (log close-to-close, NaN unless both bars valid), rv (sum of 1m squared log returns x
  n_full / n_present), f (quote-weighted taker imbalance), r_ds / lrv / f_ds (hour-of-week deseasonalised, intraday
  only; identity at 4h / 1d), z = r / sigma_{t|t-1} (EWMA 0.94 at the bar frequency), zd = r_ds / sigma_day (EWMA, 1-day
  half-life; intraday only), lsig = log sigma_{t|t-1}, v = (lsig - trailing 365d mean) / trailing 365d sd (LeBaron),
  labels known at the bar OPEN: g1 v0 cell 0..8, g2 v0 vol state 0 low / 1 normal / 2 high, g3 MODX stage-1 R-HMM-T2-z
  filtered state, g4 R-MSAR1-z filtered state (0 = low variance, 1 = high variance), g5 weekend, g6 US session
  (intraday <= 1h), g7 trend (|s_zoo| >= 0.3) and s7 = s_zoo; -1 = not available.
"""

from __future__ import annotations

import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "acfr"
BARS = OUT / "bars"
KL = ROOT / "data" / "research" / "relx" / "binance_klines_1m"
MODX = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT", "ADAUSDT", "LINKUSDT"]
EXTRA = ["LTCUSDT", "BCHUSDT", "AVAXUSDT", "DOTUSDT", "NEARUSDT", "FILUSDT", "UNIUSDT", "AAVEUSDT", "XLMUSDT", "SUIUSDT",
         "ENAUSDT", "HYPEUSDT"]
A20 = MODX + EXTRA
FORBIDDEN = frozenset({"SPY", "SPYUSDT"})
assert not set(A20) & FORBIDDEN
MIN = 60_000
FREQS = {"5m": 5, "15m": 15, "1h": 60, "4h": 240, "1d": 1440}
BPD = {k: 1440 // v for k, v in FREQS.items()}
CUTOFF_MS = 1782864000000          # 2026-07-01 00:00 UTC (research.knowledge_cutoff)
T0_MS = 1609459200000              # 2021-01-01 00:00 UTC (global grid origin)
VALID_SHARE = 0.8
BURN = 500                         # bars dropped from z / zd / v at the start of each asset (EWMA warm-up)
TREND_TH = 0.3


# ------------------------------------------------------------------ 1m -> bars


def load_1m(sym: str) -> dict:
    import pyarrow.parquet as pq

    assert sym not in FORBIDDEN
    parts = {k: [] for k in ("ts", "o", "h", "l", "c", "q", "b")}
    for f in sorted((KL / sym).glob("*.parquet")):
        t = pq.read_table(f, columns=["ts", "px_exp", "open", "high", "low", "close", "quote_vol", "buy_q"])
        sc = 10.0 ** (-t.column("px_exp").to_numpy().astype(np.float64))
        parts["ts"].append(t.column("ts").to_numpy().astype(np.int64))
        for k, c in (("o", "open"), ("h", "high"), ("l", "low")):
            parts[k].append((t.column(c).to_numpy() * sc).astype(np.float32))
        parts["c"].append(t.column("close").to_numpy() * sc)
        parts["q"].append(t.column("quote_vol").to_numpy().astype(np.float32))
        parts["b"].append(t.column("buy_q").to_numpy().astype(np.float32))
        del t, sc
    d = {}
    for k in list(parts):
        d[k] = np.concatenate(parts.pop(k))
    if not np.all(np.diff(d["ts"]) > 0):
        o = np.argsort(d["ts"], kind="stable")
        d = {k: v[o] for k, v in d.items()}
        keep = np.r_[True, np.diff(d["ts"]) > 0]
        d = {k: v[keep] for k, v in d.items()}
    act = np.flatnonzero(d["q"] > 0)                       # drop a post-delisting flat tail
    if len(act):
        d = {k: v[: act[-1] + 1] for k, v in d.items()}
    return d


def bars_from_1m(d: dict, minutes: int) -> dict:
    ts, c = d["ts"], d["c"]
    lc = np.log(c)
    r1 = np.r_[np.nan, np.diff(lc)]
    r1[np.r_[True, np.diff(ts) != MIN]] = np.nan          # 1m return only across consecutive minutes
    bms = minutes * MIN
    b = (ts - T0_MS) // bms
    b0, b1 = int(b[0]), int(b[-1])
    nb = b1 - b0 + 1
    i = b - b0
    n = np.bincount(i, minlength=nb).astype(float)
    fin = np.isfinite(r1)
    nr = np.bincount(i, weights=fin.astype(float), minlength=nb)
    ss = np.bincount(i, weights=np.where(fin, r1 * r1, 0.0), minlength=nb)
    q = np.bincount(i, weights=d["q"], minlength=nb)
    bq = np.bincount(i, weights=d["b"], minlength=nb)
    last = np.full(nb, -1, np.int64)
    last[i] = np.arange(len(i))                            # sorted -> the last write per bin is its last minute
    first = np.full(nb, -1, np.int64)
    first[i[::-1]] = np.arange(len(i))[::-1]
    has = last >= 0
    close = np.where(has, c[np.maximum(last, 0)], np.nan)
    opn = np.where(has, d["o"][np.maximum(first, 0)], np.nan)
    hi = np.full(nb, -np.inf)
    lo = np.full(nb, np.inf)
    np.maximum.at(hi, i, d["h"])
    np.minimum.at(lo, i, d["l"])
    valid = n >= VALID_SHARE * minutes
    lcl = np.log(close)
    r = np.r_[np.nan, np.diff(lcl)]
    r[~(valid & np.r_[False, valid[:-1]])] = np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        rv = np.where(valid & (nr > 0), ss * minutes / np.maximum(nr, 1), np.nan)
        rv = np.where(rv > 0, rv, np.nan)
        f = np.where(valid & (q > 0), (2 * bq - q) / q, np.nan)
    tsb = T0_MS + (b0 + np.arange(nb)) * bms
    return {"ts": tsb.astype(np.int64), "valid": valid, "r": r, "rv": rv, "f": f, "o": opn, "h": np.where(has, hi, np.nan),
            "l": np.where(has, lo, np.nan), "c": close, "qv": q}


# ------------------------------------------------------------------ point-in-time transforms


def ewma_var_ahead(x: np.ndarray, lam: float) -> np.ndarray:
    """v[t] = EWMA of x^2 using x[..t-1] (NaN-skipping); NaN before the first finite value."""
    out = np.full(len(x), np.nan)
    v = np.nan
    for t in range(len(x)):
        out[t] = v
        xt = x[t]
        if xt == xt:                                       # finite
            v = xt * xt if v != v else lam * v + (1 - lam) * xt * xt
    return out


def hour_of_week(ts_ms: np.ndarray) -> np.ndarray:
    days = ts_ms // 86_400_000
    wd = (days + 3) % 7                                    # 1970-01-01 was a Thursday -> Monday = 0
    return (wd * 24 + (ts_ms // 3_600_000) % 24).astype(np.int64)


def week_index(ts_ms: np.ndarray) -> np.ndarray:
    days = ts_ms // 86_400_000
    return ((days + 3) // 7).astype(np.int64)              # weeks starting Monday


def weekly_profile(ts_h: np.ndarray, x_h: np.ndarray, shape: bool, min_weeks: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Expanding hour-of-week profile updated weekly from strictly earlier weeks (rough_vol_study.seasonal_profile logic).
    shape=True: circularly smoothed mean-zero shape (for log RV); False: plain mean (for flow). Returns (P[week], week0)."""
    how = hour_of_week(ts_h)
    wk = week_index(ts_h)
    w0 = int(wk[0])
    nw = int(wk[-1]) - w0 + 2
    P = np.full((nw, 168), np.nan)
    s, c = np.zeros(168), np.zeros(168)
    fin = np.isfinite(x_h)
    starts = np.searchsorted(wk, w0 + np.arange(nw + 1))
    for w in range(nw):
        if c.min() >= min_weeks:
            m = s / c
            if shape:
                m = 0.25 * np.roll(m, 1) + 0.5 * m + 0.25 * np.roll(m, -1)
                m = m - m.mean()
            P[w] = m
        a, e = starts[w], starts[w + 1]
        sel = np.arange(a, e)[fin[a:e]]
        np.add.at(s, how[sel], x_h[sel])
        np.add.at(c, how[sel], 1)
    return P, w0


def profile_at(P: np.ndarray, w0: int, ts_ms: np.ndarray) -> np.ndarray:
    wi = week_index(ts_ms) - w0
    ok = (wi >= 0) & (wi < len(P))
    out = np.full(len(ts_ms), np.nan)
    out[ok] = P[wi[ok], hour_of_week(ts_ms[ok])]
    return out


def trailing_std(x: np.ndarray, w: int, min_frac: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Mean / sd of x[t-w .. t-1] (point in time)."""
    fin = np.isfinite(x)
    xs = np.where(fin, x, 0.0)
    c1 = np.r_[0.0, np.cumsum(xs)]
    c2 = np.r_[0.0, np.cumsum(xs * xs)]
    cn = np.r_[0, np.cumsum(fin)]
    T = len(x)
    idx = np.arange(T)
    lo = np.maximum(idx - w, 0)
    n = cn[idx] - cn[lo]
    m = (c1[idx] - c1[lo]) / np.maximum(n, 1)
    v = (c2[idx] - c2[lo]) / np.maximum(n, 1) - m * m
    ok = n >= min_frac * w
    return np.where(ok, m, np.nan), np.where(ok, np.sqrt(np.maximum(v, 1e-12)), np.nan)


# ------------------------------------------------------------------ regime labels


def v0_daily(dd: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """regimes.label on Binance daily bars: (day open ms, cell 0..8 / -1, vol state 0..2 / -1) at each day's close."""
    import polars as pl

    from ai_trader.research.frame import enrich_bars
    from ai_trader.research.regimes import label

    ok = np.isfinite(dd["c"])
    ts = dd["ts"][ok]
    f = pl.DataFrame({"event_ts": ts, "close": dd["c"][ok]}).with_columns(
        pl.col("event_ts").cast(pl.Datetime("ms", "UTC")))
    f = f.with_columns((pl.col("event_ts") + pl.duration(days=1)).alias("close_ts"))
    f = label(enrich_bars(f), bar_hours=24.0)
    cell = np.array([int(c[1:]) - 1 if c else -1 for c in f["cell"].to_list()], np.int8)
    vs = np.array([{"low": 0, "normal": 1, "high": 2}.get(v, -1) if v else -1 for v in f["vol_state"].to_list()], np.int8)
    return ts, cell, vs


def zoo_4h(d4: dict, sym: str) -> tuple[np.ndarray, np.ndarray]:
    """(4h close ms, s_zoo at that close): MODX Bybit series cache for the 8 MODX crypto, Binance 4h bars otherwise."""
    import polars as pl

    if sym in MODX:
        from ai_trader.research.modx import data as MD

        s = MD.load(sym, "4h")
        return s["close_ms"].to_numpy().astype(np.int64), s["s_zoo"].to_numpy().astype(float)
    from ai_trader.research.frame import enrich_bars
    from ai_trader.strategies import trend_zoo

    ok = np.isfinite(d4["c"])
    f = pl.DataFrame({"event_ts": d4["ts"][ok], "open": d4["o"][ok], "high": d4["h"][ok], "low": d4["l"][ok],
                      "close": d4["c"][ok]}).with_columns(pl.col("event_ts").cast(pl.Datetime("ms", "UTC")))
    f = f.with_columns((pl.col("event_ts") + pl.duration(hours=4)).alias("close_ts"))
    f = enrich_bars(f)
    s = trend_zoo.ensemble(f, 6).to_numpy().astype(float)
    return d4["ts"][ok] + 4 * 3_600_000, s


FOLD_START = {"wf0": 1640995200000, "wf1": 1672531200000, "wf2": 1704067200000, "wf3": 1735689600000,
              "wf4": 1767225600000, "holdout": CUTOFF_MS}
FOLD_END = {"wf0": 1672531200000, "wf1": 1704067200000, "wf2": 1735689600000, "wf3": 1767225600000,
            "wf4": CUTOFF_MS, "holdout": 1893456000000}


def modx_states(sym: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(Bybit 4h close ms, HMM-T2 state, MS-AR state relabelled low/high variance), from the stage-1 fold whose test window
    contains the row's close (models fitted on data before that window)."""
    p = ROOT / "data" / "research" / "modx" / "stage1" / f"{sym}_4h.pkl"
    if not p.exists():
        return None
    with open(p, "rb") as fh:
        o = pickle.load(fh)
    cms = np.asarray(o["close_ms"], np.int64)
    g3 = np.full(len(cms), -1, np.int8)
    g4 = np.full(len(cms), -1, np.int8)
    swap = {}
    for m in o["info"]["models"].get("R-MSAR1-z", []):
        pr = m.get("params") or {}
        if "sigma2[0]" in pr:
            swap[m["fold"]] = pr["sigma2[0]"] > pr["sigma2[1]"]
    for fold, a in FOLD_START.items():
        sel = (cms >= a) & (cms < FOLD_END[fold])
        e3 = o["full"].get(("R-HMM-T2-z", fold))
        if e3 is not None and e3["state"] is not None:
            g3[sel] = e3["state"][sel]
        e4 = o["full"].get(("R-MSAR1-z", fold))
        if e4 is not None and e4["state"] is not None and fold in swap:
            st = e4["state"][sel].astype(np.int8)
            if swap[fold]:
                st = np.where(st >= 0, 1 - st, st).astype(np.int8)
            g4[sel] = st
    del o
    return cms, g3, g4


def asof(src_ms: np.ndarray, src_val: np.ndarray, at_ms: np.ndarray, fill) -> np.ndarray:
    """Value of the latest source row with src_ms <= at_ms."""
    j = np.searchsorted(src_ms, at_ms, side="right") - 1
    out = np.where(j >= 0, src_val[np.maximum(j, 0)], fill)
    return out


def us_session(ts_ms: np.ndarray) -> np.ndarray:
    import polars as pl

    s = pl.Series(ts_ms).cast(pl.Datetime("ms", "UTC")).dt.convert_time_zone("America/New_York")
    mins = (s.dt.hour().cast(pl.Int32) * 60 + s.dt.minute().cast(pl.Int32)).to_numpy()
    wd = s.dt.weekday().to_numpy()                         # 1 = Monday .. 7 = Sunday
    return ((wd <= 5) & (mins >= 570) & (mins < 960)).astype(np.int8)


# ------------------------------------------------------------------ build


def build_sym(sym: str) -> dict:
    t0 = time.time()
    d = load_1m(sym)
    B = {fq: bars_from_1m(d, m) for fq, m in FREQS.items()}
    del d
    # hourly seasonal profiles (point in time)
    h = B["1h"]
    with np.errstate(divide="ignore"):
        lrv_h = np.log(h["rv"])
    Pv, w0v = weekly_profile(h["ts"], lrv_h, shape=True)
    Pf, w0f = weekly_profile(h["ts"], h["f"], shape=False)
    # labels
    dts, dcell, dvs = v0_daily(B["1d"])
    zc_ms, zs = zoo_4h(B["4h"], sym)
    ms = modx_states(sym) if sym in MODX else None
    out = {}
    for fq, b in B.items():
        ts = b["ts"]
        intr = FREQS[fq] <= 60
        with np.errstate(divide="ignore", invalid="ignore"):
            lrv = np.log(b["rv"])
        if intr:
            sv = profile_at(Pv, w0v, ts)
            sf = profile_at(Pf, w0f, ts)
            r_ds = b["r"] / np.exp(sv / 2)
            lrv_ds = lrv - sv
            f_ds = b["f"] - sf
        else:
            r_ds, lrv_ds, f_ds = b["r"].copy(), lrv, b["f"].copy()
        v094 = ewma_var_ahead(b["r"], 0.94)
        sig = np.sqrt(v094)
        z = b["r"] / sig
        lsig = np.log(sig)
        bpd = BPD[fq]
        m365, s365 = trailing_std(lsig, 365 * bpd)
        v = (lsig - m365) / s365
        if intr:
            vd = ewma_var_ahead(r_ds, 2.0 ** (-1.0 / bpd))
            zd = r_ds / np.sqrt(vd)
        else:
            zd = np.full(len(ts), np.nan)
        first = int(np.argmax(np.isfinite(b["r"]))) if np.isfinite(b["r"]).any() else 0
        for a in (z, zd, v):
            a[: first + BURN] = np.nan
        # labels at the bar open: v0 of the previous UTC day's close; 4h state at the last 4h close <= open
        day_open = (ts // 86_400_000) * 86_400_000
        jd = np.searchsorted(dts, day_open - 86_400_000)
        okd = (jd < len(dts)) & (dts[np.minimum(jd, len(dts) - 1)] == day_open - 86_400_000)
        g1 = np.where(okd, dcell[np.minimum(jd, len(dts) - 1)], -1).astype(np.int8)
        g2 = np.where(okd, dvs[np.minimum(jd, len(dts) - 1)], -1).astype(np.int8)
        s7 = asof(zc_ms, zs, ts, np.nan)
        g7 = np.where(np.isfinite(s7), (np.abs(s7) >= TREND_TH).astype(np.int8), -1).astype(np.int8)
        if ms is not None:
            g3 = asof(ms[0], ms[1], ts, -1).astype(np.int8)
            g4 = asof(ms[0], ms[2], ts, -1).astype(np.int8)
            g3[ts < FOLD_START["wf0"]] = -1
            g4[ts < FOLD_START["wf0"]] = -1
        else:
            g3 = np.full(len(ts), -1, np.int8)
            g4 = np.full(len(ts), -1, np.int8)
        g5 = (((ts // 86_400_000) + 3) % 7 >= 5).astype(np.int8)
        g6 = us_session(ts) if intr else np.full(len(ts), -1, np.int8)
        f32 = lambda a: np.asarray(a, np.float32)
        out.update({f"{fq}_ts": ts, f"{fq}_valid": b["valid"], f"{fq}_r": b["r"], f"{fq}_rv": f32(b["rv"]),
                    f"{fq}_f": f32(b["f"]), f"{fq}_r_ds": r_ds, f"{fq}_lrv": f32(lrv_ds), f"{fq}_f_ds": f32(f_ds),
                    f"{fq}_z": f32(z), f"{fq}_zd": f32(zd), f"{fq}_lsig": f32(lsig), f"{fq}_v": f32(v),
                    f"{fq}_g1": g1, f"{fq}_g2": g2, f"{fq}_g3": g3, f"{fq}_g4": g4, f"{fq}_g5": g5, f"{fq}_g6": g6,
                    f"{fq}_g7": g7, f"{fq}_s7": f32(s7), f"{fq}_qv": f32(b["qv"])})
        if fq in ("4h", "1d", "1h"):
            out.update({f"{fq}_o": b["o"], f"{fq}_h": b["h"], f"{fq}_l": b["l"], f"{fq}_c": b["c"]})
    BARS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(BARS / f"{sym}.npz", **out)
    info = {"sym": sym, "secs": round(time.time() - t0, 1), "n_5m": int(len(out["5m_ts"])),
            "first": int(out["1d_ts"][0]), "last": int(out["1d_ts"][-1])}
    print(info, flush=True)
    return info


def load(sym: str, fq: str, keys: tuple[str, ...] | None = None) -> dict:
    z = np.load(BARS / f"{sym}.npz", allow_pickle=False)
    pre = f"{fq}_"
    out = {k[len(pre):]: z[k] for k in z.files if k.startswith(pre) and (keys is None or k[len(pre):] in keys)}
    z.close()
    return out


def main(argv: list[str] | None = None) -> int:
    a = argv if argv is not None else sys.argv[1:]
    if a and a[0] == "build":
        syms = a[1:] or A20
        for s in syms:
            if (BARS / f"{s}.npz").exists():
                print("skip", s, flush=True)
                continue
            build_sym(s)
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main())
