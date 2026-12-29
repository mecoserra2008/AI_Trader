"""AUD-CORR: the live 'same bet' rule (crates/at-risk/src/live.rs clusters_of: btc_beta when the 720 h correlation of 1h
log returns to BTC > 0.7, or unknown with < 300 aligned returns) against BTC stress-hour co-movement in the next 720 h.

Panel: lake Bybit 1h last bars (as of C.AS_OF) of every crypto USDT perp in the lake (TradFi and SPYUSDT excluded).
Returns on the hourly grid: r_h = ln(c_h / c_{h-1}) when both bars exist (the live code aligns on common bars and
differences consecutive common bars; on a gap-free grid the two agree).
"""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import polars as pl

from . import common as C

BTC = "BTCUSDT"


def tradfi_set() -> set[str]:
    from ai_trader.research.life.data import tradfi_symbols

    return set(tradfi_symbols()) | {"SPYUSDT"}


def _bars(symbols: list[str] | None, as_of: datetime, start: datetime | None = None) -> pl.DataFrame:
    from ai_trader.storage.lake import Lake

    return Lake().read_asof("bars", as_of, symbols=symbols, start=start, filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                            columns=["symbol", "event_ts", "close"])


def corr_at(sym: str, t_ms: int) -> tuple[float | None, int]:
    """Reproduce one corr_cache.json value: bars with open in [t - 720 h, t) known at t, aligned on common bars,
    consecutive-common-bar log returns (live.rs aligned_log_returns), Pearson; None if < 300 returns."""
    t = C.dt(t_ms)
    b = _bars([sym, BTC], t, C.dt(t_ms - C.CORR_W * C.H1))
    b = b.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ts")).filter(pl.col("ts") < t_ms)
    a = b.filter(pl.col("symbol") == sym).select("ts", pl.col("close").alias("ca"))
    c = b.filter(pl.col("symbol") == BTC).select("ts", pl.col("close").alias("cb"))
    j = a.join(c, on="ts").sort("ts").filter((pl.col("ca") > 0) & (pl.col("cb") > 0))
    ra = np.diff(np.log(j["ca"].to_numpy()))
    rb = np.diff(np.log(j["cb"].to_numpy()))
    if len(ra) < C.CORR_MIN_OBS:
        return None, len(ra)
    return float(np.corrcoef(ra, rb)[0, 1]), len(ra)


def load_panel(as_of: datetime = C.AS_OF) -> dict:
    """Wide hourly log-return matrix (hours x symbols), BTC first."""
    tf = tradfi_set()
    b = _bars(None, as_of, datetime(2020, 9, 1, tzinfo=as_of.tzinfo))
    b = b.filter(~pl.col("symbol").is_in(list(tf)) & (pl.col("close") > 0))
    b = b.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ts")).select("symbol", "ts", "close")
    syms = [BTC] + sorted(s for s in b["symbol"].unique().to_list() if s != BTC)
    t0, t1 = int(b["ts"].min()), int(b["ts"].max())
    ts = np.arange(t0, t1 + C.H1, C.H1, dtype=np.int64)
    R = np.full((len(ts), len(syms)), np.nan, dtype=np.float64)
    for j, s in enumerate(syms):
        g = b.filter(pl.col("symbol") == s).sort("ts")
        idx = ((g["ts"].to_numpy() - t0) // C.H1).astype(np.int64)
        cl = np.full(len(ts), np.nan)
        cl[idx] = g["close"].to_numpy()
        lr = np.full(len(ts), np.nan)
        lr[1:] = np.log(cl[1:] / cl[:-1])
        R[:, j] = lr
    first = np.array([np.argmax(np.isfinite(R[:, j])) if np.isfinite(R[:, j]).any() else len(ts) for j in range(len(syms))])
    return {"symbols": syms, "ts": ts, "R": R, "first": first}


def _pearson_cols(X: np.ndarray, y: np.ndarray, min_n: int) -> tuple[np.ndarray, np.ndarray]:
    """Pearson of each column of X with y on rows where both are finite (pairwise), and the pair counts."""
    ok = np.isfinite(X) & np.isfinite(y)[:, None]
    n = ok.sum(0)
    Xz = np.where(ok, X, 0.0)
    Yz = np.where(ok, y[:, None], 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx, my = Xz.sum(0) / n, Yz.sum(0) / n
        sxy = (np.where(ok, (X - mx) * (y[:, None] - my), 0.0)).sum(0)
        sxx = (np.where(ok, (X - mx) ** 2, 0.0)).sum(0)
        syy = (np.where(ok, (y[:, None] - my) ** 2, 0.0)).sum(0)
        r = sxy / np.sqrt(sxx * syy)
    r[n < min_n] = np.nan
    return r, n


def stress_flags(P: dict) -> np.ndarray:
    """BTC stress hour: |r_btc,h| >= the 90 % quantile of |r_btc| over the previous 2160 hours (point in time)."""
    a = np.abs(P["R"][:, 0])
    s = pl.Series(a).fill_nan(None)
    q = s.shift(1).rolling_quantile(0.9, window_size=C.CORR_STRESS_LOOKBACK, min_samples=C.CORR_STRESS_LOOKBACK // 2).to_numpy()
    q = np.asarray(q, float)
    return np.isfinite(a) & np.isfinite(q) & (a >= q)


def classify_all(P: dict, lo: int = C.CORR_IS[0], hi: int = C.CORR_L[1]) -> pl.DataFrame:
    """The live classification at every Monday origin in [lo, hi): corr over the 720 bars before the origin."""
    ts, R = P["ts"], P["R"]
    rows = []
    for o in C.mondays(lo, hi):
        i = int(np.searchsorted(ts, o))
        if i - C.CORR_W < 0 or i > len(ts):
            continue
        W = R[i - C.CORR_W + 1:i]          # returns of bars opening in [o - 719 h, o) (719 returns from 720 bars)
        r, n = _pearson_cols(W[:, 1:], W[:, 0], C.CORR_MIN_OBS)
        for j, s in enumerate(P["symbols"][1:], start=1):
            if P["first"][j] > i - C.CORR_W:   # needs 720 h of history at the origin
                continue
            unknown = not np.isfinite(r[j - 1])
            rows.append({"origin": int(o), "symbol": s, "corr": None if unknown else float(r[j - 1]), "n": int(n[j - 1]), "unknown": unknown,
                         "btc_beta": bool(unknown or r[j - 1] > C.CORR_THR)})
    return pl.DataFrame(rows)


def outcomes(P: dict, cls: pl.DataFrame) -> pl.DataFrame:
    """Stress-hour correlation to BTC over the next 720 h (bars opening in [o, o + 720 h)), plus co-stop counts."""
    ts, R = P["ts"], P["R"]
    st = stress_flags(P)
    col = {s: j for j, s in enumerate(P["symbols"])}
    sd = pl.DataFrame(R).with_columns([pl.all().fill_nan(None)]).select(pl.all().shift(1).rolling_std(window_size=720, min_samples=300)).to_numpy()
    out = []
    for o, g in cls.group_by("origin"):
        o = int(o[0])
        i = int(np.searchsorted(ts, o))
        k = min(i + C.CORR_W, len(ts))
        if i + C.CORR_W > len(ts):
            continue
        S = st[i:k]
        Wy = R[i:k, 0][S]
        js = [col[s] for s in g["symbol"].to_list()]
        X = R[i:k][:, js][S]
        r, n = _pearson_cols(X, Wy, C.CORR_MIN_STRESS)
        # co-stop (descriptive): BTC down > 2 trailing sd and the symbol down > 2 trailing sd in the same hour
        zb = R[i:k, 0] / sd[i:k, 0]
        down = np.isfinite(zb) & (zb < -2.0)
        zs = R[i:k][:, js] / sd[i:k][:, js]
        co = (np.where(np.isfinite(zs), zs, 0.0) < -2.0) & down[:, None]
        for q, s in enumerate(g["symbol"].to_list()):
            out.append({"origin": o, "symbol": s, "stress_corr": None if not np.isfinite(r[q]) else float(r[q]), "stress_n": int(n[q]),
                        "btc_down_hours": int(down.sum()), "co_stops": int(co[:, q].sum())})
    return cls.join(pl.DataFrame(out), on=["origin", "symbol"], how="inner")


def segment_stat(df: pl.DataFrame, lo: int, hi: int) -> dict:
    q = df.filter((pl.col("origin") >= lo) & (pl.col("origin") < hi) & ~pl.col("btc_beta") & pl.col("stress_corr").is_not_null())
    by = q.group_by("origin").agg((pl.col("stress_corr") > C.CORR_THR).sum().alias("c"), pl.len().alias("n")).sort("origin")
    r = C.ratio_nw(by["c"].to_numpy(), by["n"].to_numpy(), C.CORR_NW_LAG)
    s, se = r["share"], r["se"]
    lb, ub = (s - 1.645 * se, s + 1.645 * se) if np.isfinite(se) else (float("nan"), float("nan"))
    p = C.norm_sf((s - C.CORR_LB) / se) if (np.isfinite(se) and se > 0 and s >= C.CORR_BAR) else 1.0
    p_opp = 1.0 - C.norm_sf((s - C.CORR_BAR) / se) if (np.isfinite(se) and se > 0) else 1.0
    bb = df.filter((pl.col("origin") >= lo) & (pl.col("origin") < hi) & pl.col("btc_beta") & ~pl.col("unknown") & pl.col("stress_corr").is_not_null())
    # co-stop rates (descriptive secondary): co_stops / btc_down_hours, non-btc_beta vs btc_beta
    def rate(x: pl.DataFrame):
        d = float(x["btc_down_hours"].sum())
        return float(x["co_stops"].sum()) / d if d > 0 else None
    rn, rb = rate(q), rate(bb)
    return {**r, "lb95": lb, "ub95": ub, "p": p, "p_opp": p_opp, "symbols": int(q["symbol"].n_unique()),
            "mean_stress_corr_non_btc_beta": float(q["stress_corr"].mean()) if q.height else None,
            "share_btc_beta_above_0.7_in_stress": float((bb["stress_corr"] > C.CORR_THR).mean()) if bb.height else None,
            "dropped_short_stress": int(df.filter((pl.col("origin") >= lo) & (pl.col("origin") < hi) & ~pl.col("btc_beta") & pl.col("stress_corr").is_null()).height),
            "co_stop_rate_non_btc_beta": rn, "co_stop_rate_btc_beta": rb, "co_stop_ratio": (rn / rb) if (rn is not None and rb) else None,
            "pass": bool(s >= C.CORR_BAR and np.isfinite(lb) and lb > C.CORR_LB), "fail": bool(np.isfinite(ub) and ub < C.CORR_BAR)}


def sector_overlap() -> dict:
    import yaml

    sec = (yaml.safe_load((C.ROOT / "config" / "sectors.yaml").read_text(encoding="utf-8")) or {}).get("sectors", {})
    b = sec.get(BTC)
    return {"btc_sector": b, "symbols_sharing_btc_sector": sorted(s for s, v in sec.items() if v == b and s != BTC), "updated": "config/sectors.yaml"}


def math_ok(x) -> bool:
    return x is not None and math.isfinite(x)
