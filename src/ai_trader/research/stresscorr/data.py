"""STRESSCORR panels and per-origin / per-half builders (frozen at the premise commit).

Panel rule (both venues): 1h bars keyed by open time; duplicate ts keep the last row; a bar is VALID iff its close is finite
and > 0 and it is not inside a run of >= 3 consecutive filler bars (qv == 0 and O == H == L == C; tftrait.common's rule);
the grid return of hour h is ln(c_h / c_{h-1}) when both bars are valid, else NaN (H-AUD-CORR's grid arithmetic: on a
gap-free grid it equals the live rule's consecutive-common-bar returns; the premise measures the difference at the cache
dates).

Binance merge rule (the 7 bn1h_refresh files): the main file's bars, plus refresh bars with ts after the main file's last
bar (the premise reports agreement on the overlap). The Binance grid ends at BN_DATA_END.

Stress clock: H-AUD-CORR's definition, gateaud.corr.stress_flags unchanged (|r_btc,h| >= q90 of |r_btc| over the previous
2,160 h, at least 1,080 of them). Bybit: computed on the lake's Bybit BTCUSDT LAST 1h bars from 2020-09-01 (H-AUD-CORR's
series; by1h starts 2024-12-01, too late for the 2,160 h window) and mapped onto the by1h grid; Binance: on bn1h BTCUSDT.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research.stresscorr import common as C


# ============================================================================ per-file reads
def _read(p: Path) -> pl.DataFrame:
    return pl.read_parquet(p, columns=["ts", "open", "high", "low", "close", "qv"]).sort("ts").unique("ts", keep="last").sort("ts")


def read_by1h(sym: str) -> pl.DataFrame:
    return _read(C.BY1H / f"{sym}.parquet")


def read_bn1h(sym: str) -> tuple[pl.DataFrame, dict]:
    """Main file plus refresh bars after its last bar; info on the overlap (equal closes share)."""
    m = _read(C.BN1H / f"{sym}.parquet")
    rp = C.BN1H_REF / f"{sym}.parquet"
    info = {"refresh": rp.exists()}
    if rp.exists():
        r = _read(rp)
        last = int(m["ts"].max()) if m.height else -1
        ov = m.join(r.select("ts", pl.col("close").alias("c2")), on="ts", how="inner")
        info |= {"overlap_bars": ov.height, "overlap_equal_close": int((ov["close"] == ov["c2"]).sum()) if ov.height else 0,
                 "main_last": C.iso(last), "refresh_last": C.iso(int(r["ts"].max())), "added": int((r["ts"] > last).sum())}
        m = pl.concat([m, r.filter(pl.col("ts") > last)]).sort("ts")
    return m, info


def valid_bars(df: pl.DataFrame) -> np.ndarray:
    from ai_trader.research.tftrait.common import filler_flags, run_removal

    t = df["ts"].to_numpy().astype(np.int64)
    c = df["close"].to_numpy().astype(float)
    qv = df["qv"].fill_null(0.0).to_numpy().astype(float)
    fl = filler_flags(df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), c, qv)
    rm = run_removal(t, fl, C.FILLER_RUN, C.H1)
    return np.isfinite(c) & (c > 0) & ~rm


# ============================================================================ panels
def by_universe() -> tuple[list[str], dict]:
    """sigaud.data.universe: by1h perps minus TradFi (lake instruments symbol_type stock / ETF / commodity / forex) minus SPYUSDT."""
    from ai_trader.research.sigaud.data import universe

    return universe()


def bn_universe() -> list[str]:
    return sorted(p.stem for p in C.BN1H.glob("*.parquet"))


def build_panel(venue: str, symbols: list[str], t0: int, t1: int) -> dict:
    """Wide hourly grid [t0, t1) (bar opens): R = grid log returns (T x N), QV = quote volume of valid bars (NaN otherwise),
    BTC first. Also per-symbol QA counts."""
    syms = [C.BTC] + sorted(s for s in symbols if s != C.BTC)
    ts = np.arange(t0, t1, C.H1, dtype=np.int64)
    T = len(ts)
    R = np.full((T, len(syms)), np.nan)
    QV = np.full((T, len(syms)), np.nan, dtype=np.float32)
    qa, merge = [], {}
    for j, s in enumerate(syms):
        if venue == "by":
            df = read_by1h(s)
        else:
            df, info = read_bn1h(s)
            if info.get("refresh"):
                merge[s] = info
        n_rows = df.height
        dup = 0
        df = df.filter((pl.col("ts") >= t0) & (pl.col("ts") < t1))
        if df.height == 0:
            qa.append({"sym": s, "rows": n_rows, "in_grid": 0})
            continue
        v = valid_bars(df)
        t = df["ts"].to_numpy().astype(np.int64)
        off = (t - t0) % C.H1 != 0
        idx = ((t - t0) // C.H1).astype(np.int64)
        cl = np.full(T, np.nan)
        keep = v & ~off
        cl[idx[keep]] = df["close"].to_numpy()[keep]
        q = np.full(T, np.nan)
        q[idx[keep]] = df["qv"].fill_null(0.0).to_numpy()[keep]
        R[1:, j] = np.log(cl[1:] / cl[:-1])
        QV[:, j] = q
        span = int(idx.max() - idx.min() + 1)
        qa.append({"sym": s, "rows": n_rows, "in_grid": int(df.height), "valid": int(keep.sum()), "invalid_filler_or_price": int((~v).sum()),
                   "off_grid": int(off.sum()), "dup_removed": dup, "first": C.iso(int(t.min())), "last": C.iso(int(t.max())),
                   "gaps_h": int(span - df.height), "zero_qv_bars": int((df["qv"].fill_null(0.0).to_numpy() == 0).sum())})
    first = np.array([int(np.argmax(np.isfinite(R[:, j]))) if np.isfinite(R[:, j]).any() else T for j in range(len(syms))])
    return {"venue": venue, "symbols": syms, "ts": ts, "R": R, "QV": QV, "first": first, "qa": qa, "merge": merge}


def lake_btc_returns(t0: int = C.ms(2020, 9, 1)) -> tuple[np.ndarray, np.ndarray]:
    """The lake's Bybit BTCUSDT LAST 1h closes as of gateaud's AS_OF, on an hourly grid from t0; grid log returns."""
    from ai_trader.research.gateaud.corr import _bars

    b = _bars([C.BTC], C.LAKE_AS_OF, C.dt(t0))
    b = b.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ts")).filter(pl.col("close") > 0).select("ts", "close").sort("ts").unique("ts", keep="last").sort("ts")
    t = b["ts"].to_numpy().astype(np.int64)
    t1 = int(t.max()) + C.H1
    ts = np.arange(t0, t1, C.H1, dtype=np.int64)
    cl = np.full(len(ts), np.nan)
    ok = (t >= t0) & ((t - t0) % C.H1 == 0)
    cl[((t[ok] - t0) // C.H1).astype(np.int64)] = b["close"].to_numpy()[ok]
    r = np.full(len(ts), np.nan)
    r[1:] = np.log(cl[1:] / cl[:-1])
    return ts, r


def stress_from_returns(r_btc: np.ndarray) -> np.ndarray:
    """gateaud.corr.stress_flags (H-AUD-CORR's definition) on one BTC return series."""
    from ai_trader.research.gateaud.corr import stress_flags

    return stress_flags({"R": np.asarray(r_btc, float)[:, None]})


def proxy_flags(r_btc: np.ndarray) -> np.ndarray:
    """The ideation's proxy: |r_h| > 2 x the sd of the previous 720 hourly returns (all 720 required)."""
    a = np.asarray(r_btc, float)
    sd = pl.Series(a).fill_nan(None).shift(1).rolling_std(window_size=C.PROXY_W, min_samples=C.PROXY_W).to_numpy()
    sd = np.asarray(sd, float)
    return np.isfinite(a) & np.isfinite(sd) & (np.abs(a) > C.PROXY_K * sd)


def stress_for(P: dict) -> np.ndarray:
    """The panel's stress flags on its grid: lake BTC flags for Bybit, the panel's own BTC for Binance."""
    if P["venue"] == "bn":
        return stress_from_returns(P["R"][:, 0])
    lts, lr = lake_btc_returns()
    lf = stress_from_returns(lr)
    pos = {int(t): i for i, t in enumerate(lts)}
    out = np.zeros(len(P["ts"]), bool)
    for k, t in enumerate(P["ts"]):
        i = pos.get(int(t))
        if i is not None:
            out[k] = lf[i]
    return out


# ============================================================================ correlations
def pearson_cols(X: np.ndarray, y: np.ndarray, min_n: int) -> tuple[np.ndarray, np.ndarray]:
    """gateaud.corr._pearson_cols (pairwise-complete Pearson of each column with y; NaN below min_n)."""
    from ai_trader.research.gateaud.corr import _pearson_cols

    return _pearson_cols(X, y, min_n)


def pair_counts(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (np.isfinite(X) & np.isfinite(y)[:, None]).sum(0)


def _var_ratio(y: np.ndarray, sub: np.ndarray) -> float:
    a = y[np.isfinite(y)]
    b = y[sub & np.isfinite(y)]
    return float(np.var(b) / np.var(a)) if len(a) > 2 and len(b) > 2 and np.var(a) > 0 else float("nan")


def mondays(lo: int, hi: int) -> np.ndarray:
    from ai_trader.research.gateaud.common import mondays as _m

    return _m(lo, hi)


def osa_rows(P: dict, st: np.ndarray, lo: int, hi: int, crypto: set[str], with_target: bool) -> pl.DataFrame:
    """One row per (Monday origin o in [lo, hi), coin) with >= 720 h of history at o (the live rule's requirement):
    L = the live all-hour correlation over the 719 returns of bars opening in [o - 719 h, o) (gateaud.corr.classify_all's
    window; >= 300), S = the stress-hour correlation over bars opening in [o - 2160 h, o) (>= 60 stress pairs), arms
    L2160 (all-hour over the same 2,160 h, >= 300) and S1440 (stress hours of [o - 1440 h, o), >= 60), the placebo outcome
    Yp (all-hour over [o, o + 720 h), >= 300; power pilot only), and, only when with_target, the outcome Y = the stress-hour
    correlation over [o, o + 720 h) (H-AUD-CORR's, >= 30). Pair counts are always returned; k_S / k_Y are BTC's stress /
    all variance ratios in the predictor / outcome windows (Forbes-Rigobon arm)."""
    ts, R = P["ts"], P["R"]
    T = len(ts)
    cols = [j for j, s in enumerate(P["symbols"]) if j > 0 and s in crypto]
    rows = []
    for o in mondays(lo, hi):
        i = int(np.searchsorted(ts, o))
        if i >= T or ts[i] != o or i - C.S_W < 0 or i + C.CORR_W > T:
            continue
        js = [j for j in cols if P["first"][j] <= i - C.CORR_W]
        if not js:
            continue
        yb = R[:, 0]
        Wl = R[i - C.CORR_W + 1:i]
        L, nL = pearson_cols(Wl[:, js], Wl[:, 0], C.CORR_MIN_OBS)
        a, b = i - C.S_W, i
        sw = st[a:b]
        Xs = R[a:b][:, js][sw]
        S, _ = pearson_cols(Xs, yb[a:b][sw], C.MIN_STRESS_S)
        nS = pair_counts(Xs, yb[a:b][sw])
        L2, _ = pearson_cols(R[a:b][:, js], yb[a:b], C.CORR_MIN_OBS)
        a1 = i - C.ARM_S1440
        sw1 = st[a1:b]
        S1, _ = pearson_cols(R[a1:b][:, js][sw1], yb[a1:b][sw1], C.MIN_STRESS_S)
        k = i + C.CORR_W
        sy = st[i:k]
        Xy = R[i:k][:, js][sy]
        nY = pair_counts(Xy, yb[i:k][sy])
        Yp, _ = pearson_cols(R[i:k][:, js], yb[i:k], C.CORR_MIN_OBS)
        if with_target:
            Y, _ = pearson_cols(Xy, yb[i:k][sy], C.MIN_STRESS_Y)
        else:
            Y = np.full(len(js), np.nan)
        kS = _var_ratio(yb[a:b], sw)
        kY = _var_ratio(yb[i:k], sy)
        for q, j in enumerate(js):
            rows.append((int(o), P["symbols"][j], float(L[q]), int(nL[q]), float(S[q]), int(nS[q]), float(L2[q]), float(S1[q]), float(Yp[q]),
                         float(Y[q]), int(nY[q]), kS, kY, int(sw.sum()), int(sy.sum())))
    return pl.DataFrame(rows, schema=["origin", "sym", "L", "nL", "S", "nS", "L2160", "S1440", "Yp", "Y", "nY", "kS", "kY", "btc_stress_S", "btc_stress_Y"],
                        orient="row")


def trt_units(P: dict, st: np.ndarray, halves: tuple, min_bars: int, crypto: set[str], launch: dict, with_target: bool) -> pl.DataFrame:
    """Per coin and half: n (valid returns), nst (stress-hour pairs), and when with_target s (stress-hour correlation, >= 60
    pairs) and a (all-hour correlation); controls lsig = ln sd of the half's valid returns, lturn = ln mean daily quote volume
    (24 x mean hourly qv over valid bars), lage = ln mean age (days since listing; launch time, else the first panel bar)."""
    ts, R, QV = P["ts"], P["R"], P["QV"]
    out = []
    for j, s in enumerate(P["symbols"]):
        if j == 0 or s not in crypto:
            continue
        rec = {"sym": s}
        ok = True
        for h, (lo, hi) in enumerate(halves, start=1):
            a, b = int(np.searchsorted(ts, lo)), int(np.searchsorted(ts, hi))
            x, y, sw = R[a:b, j], R[a:b, 0], st[a:b]
            fin = np.isfinite(x) & np.isfinite(y)
            n = int(fin.sum())
            nst = int((fin & sw).sum())
            sfx = "" if h == 1 else "_2"
            rec[f"n{sfx}"], rec[f"nst{sfx}"] = n, nst
            if n < min_bars:
                ok = False
            if with_target and n >= 3 and nst >= 3:
                rec[f"s{sfx}"] = float(np.corrcoef(x[fin & sw], y[fin & sw])[0, 1]) if nst >= C.TRT_MIN_STRESS else float("nan")
                rec[f"a{sfx}"] = float(np.corrcoef(x[fin], y[fin])[0, 1])
            elif with_target:
                rec[f"s{sfx}"], rec[f"a{sfx}"] = float("nan"), float("nan")
            xv = x[np.isfinite(x)]
            rec[f"lsig{sfx}"] = float(np.log(np.std(xv, ddof=1))) if len(xv) > 2 and np.std(xv) > 0 else float("nan")
            q = QV[a:b, j].astype(float)
            q = q[np.isfinite(q)]
            rec[f"lturn{sfx}"] = float(np.log(24.0 * q.mean())) if len(q) and q.mean() > 0 else float("nan")
            tv = ts[a:b][np.isfinite(R[a:b, j])]
            l0 = launch.get(s)
            if l0 is None:
                l0 = int(ts[P["first"][j]]) if P["first"][j] < len(ts) else None
            age = (tv - l0) / C.DAY if (l0 is not None and len(tv)) else np.array([])
            rec[f"lage{sfx}"] = float(np.log(age.mean())) if len(age) and age.mean() > 0 else float("nan")
        rec["bars_ok"] = ok
        out.append(rec)
    return pl.DataFrame(out)


def launch_map(symbols: list[str]) -> tuple[dict, dict]:
    """sigaud.data.launches (lake instruments launch_ts, else allperp universe.json, else the first listing announcement)."""
    from ai_trader.research.sigaud.data import launches

    L = launches(symbols)
    src: dict[str, int] = {}
    for _s, (_t, w) in L.items():
        src[w] = src.get(w, 0) + 1
    return {s: t for s, (t, _w) in L.items() if t is not None}, src


def sectors() -> dict:
    import yaml

    return (yaml.safe_load((C.ROOT / "config" / "sectors.yaml").read_text(encoding="utf-8")) or {}).get("sectors", {})


def math_ok(x) -> bool:
    return x is not None and math.isfinite(x)
