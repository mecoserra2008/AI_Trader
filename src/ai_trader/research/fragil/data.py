"""FRAGIL data (frozen at the premise commit). Read-only. See common.py for the design; this module builds the 8 h panel.

Pieces (pure functions are unit-tested in tests/test_fragil.py):
  hourly_matrix   per-coin hourly log returns on the hour grid (sideh.common.coin_returns) and each coin's first bar.
  basket          equal-weight mean of the eligible coins (first bar >= 30 days before the hour; >= 5 present, else 0).
  har_rows        target and HAR-RS terms at each stamp from cumulative sums of the basket's squared returns.
  daily_matrix    per-coin UTC daily log returns (close of the 23:00 bar).
  ar_by_day       absorption ratios / cluster count from the 60 days before each UTC day.
  breadth         share of coins at or above p90 (or at or below p10) of their own card funding window at each stamp.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C


# ============================================================================ bars
def bars_bn(sym: str) -> tuple[np.ndarray, np.ndarray] | None:
    from ai_trader.research.stopbn import data as SB

    if not (C.ROOT / "data" / "research" / "casclong" / "bn1h" / f"{sym}.parquet").exists():
        return None
    b1, _ = SB.bn_bars_1h(sym)
    if b1.height == 0:
        return None
    b1 = b1.filter(pl.col("ts") < C.BN_END)
    return b1["ts"].to_numpy().astype(np.int64), b1["c"].to_numpy().astype(float)


def bars_lake(sym: str, as_of: datetime, start: datetime) -> tuple[np.ndarray, np.ndarray] | None:
    """The lake's Bybit 1h 'last' bars (Lake.read_asof; the later read's venue)."""
    from ai_trader.storage.lake import Lake

    b = Lake().read_asof("bars", as_of, symbols=[sym], start=start, filters={"venue": "bybit", "price_type": "last", "freq": "1h"})
    if b.height == 0:
        return None
    b = b.sort("event_ts").unique("event_ts", keep="last").sort("event_ts")
    ts = b["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    return ts, b["close"].cast(pl.Float64).to_numpy()


# ============================================================================ hourly basket
def hourly_matrix(bars: dict, nh: int, t0: int = C.GRID0) -> tuple[np.ndarray, list[str], dict]:
    from ai_trader.research.sideh import common as SH

    syms = sorted(bars)
    R = np.full((nh, len(syms)), np.nan)
    first = {}
    for j, s in enumerate(syms):
        ts, c = bars[s]
        R[:, j] = SH.coin_returns(ts, c, t0, nh, burn=C.BURN_H, cap=C.RET_CAP)
        first[s] = int(ts[0])
    return R, syms, first


def basket(R: np.ndarray, syms: list[str], first: dict, t0: int = C.GRID0, exclude=("BTCUSDT",)) -> tuple[np.ndarray, np.ndarray]:
    """Equal-weight basket of eligible non-excluded coins per hour; (returns, present count). Hours with < MIN_BASKET -> 0."""
    nh = R.shape[0]
    hour_ms = t0 + np.arange(nh, dtype=np.int64) * C.H1
    M = np.zeros_like(R, dtype=bool)
    for j, s in enumerate(syms):
        if s in exclude:
            continue
        M[:, j] = hour_ms >= first[s] + C.ELIG_D * C.DAY
    X = np.where(M, R, np.nan)
    n = np.isfinite(X).sum(1)
    with np.errstate(invalid="ignore"):
        rb = np.where(n >= C.MIN_BASKET, np.nansum(X, 1) / np.maximum(n, 1), 0.0)
    return rb, n


def _csum(x: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(x)])


def har_rows(rb: np.ndarray, nb: np.ndarray, stamps: np.ndarray, t0: int = C.GRID0) -> dict:
    """Target and HAR-RS terms at each stamp. A window is valid when >= 90 % of its hours have a basket (nb >= MIN_BASKET)."""
    neg = np.where(rb < 0, rb * rb, 0.0)
    pos = np.where(rb > 0, rb * rb, 0.0)
    ok = (nb >= C.MIN_BASKET).astype(float)
    cn, cp, co = _csum(neg), _csum(pos), _csum(ok)
    nh = len(rb)
    hb = ((np.asarray(stamps, np.int64) - t0) // C.H1).astype(np.int64)

    def win(c, a, b):
        a2, b2 = np.clip(a, 0, nh), np.clip(b, 0, nh)
        return c[b2] - c[a2]

    def valid(a, b, w):
        return (a >= 0) & (b <= nh) & (win(co, a, b) >= 0.9 * w)

    out = {}
    fl = C.RS_FLOOR
    a, b = hb, hb + C.HORIZON_H
    v = valid(a, b, C.HORIZON_H)
    out["rs_next"] = np.where(v, win(cn, a, b), np.nan)
    out["ret_next"] = np.where(v, _csum(rb)[np.clip(b, 0, nh)] - _csum(rb)[np.clip(a, 0, nh)], np.nan)
    out["y"] = np.log(np.maximum(out["rs_next"], fl))
    for name, w, kind in (("rsn_d", C.W_D, "neg"), ("rsp_d", C.W_D, "pos"), ("rv_w", C.W_W, "all"), ("rv_m", C.W_M, "all")):
        a, b = hb - w, hb
        v = valid(a, b, w)
        s = win(cn, a, b) if kind == "neg" else (win(cp, a, b) if kind == "pos" else win(cn, a, b) + win(cp, a, b))
        out[name] = np.where(v, np.log(np.maximum(s * (24.0 / w), fl)), np.nan)
    return out


HAR_COLS = ("rsn_d", "rsp_d", "rv_w", "rv_m")


# ============================================================================ daily returns and absorption
def daily_matrix(bars: dict, day0: int, nd: int) -> tuple[np.ndarray, list[str]]:
    """Per-coin UTC daily log returns: day k (UTC day starting day0 + k days) = log(close at its end / close at its start), closes
    = close of the bar opening at 23:00 UTC of the previous / same day (both needed)."""
    syms = sorted(bars)
    R = np.full((nd, len(syms)), np.nan)
    for j, s in enumerate(syms):
        ts, c = bars[s]
        m = (ts - day0) % C.DAY == 23 * C.H1
        k = ((ts[m] - day0) // C.DAY).astype(np.int64)        # bar opening 23:00 of day k closes at the end of day k
        cl = np.full(nd + 1, np.nan)
        ok = (k >= 0) & (k < nd)
        cl[k[ok] + 1] = c[m][ok]                              # index k + 1 = close at the end of day k = start of day k + 1
        with np.errstate(divide="ignore", invalid="ignore"):
            R[:, j] = np.log(cl[1:] / cl[:-1])
    R[~np.isfinite(R)] = np.nan
    return R, syms


def ar_stats(W: np.ndarray, ks=C.AR_K, min_cols: int = C.AR_MIN_COINS, clus: bool = True) -> dict:
    """Absorption ratios (eigenvalue share of the top k of the correlation matrix) and the cluster count of a window (rows = days);
    columns complete on the window only."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    keep = np.all(np.isfinite(W), 0) & (np.nanstd(W, 0) > 0)
    out = {f"ar{k}": np.nan for k in ks} | {"nclus": np.nan, "ncol": int(keep.sum())}
    if keep.sum() < min_cols:
        return out
    Rm = np.corrcoef(W[:, keep], rowvar=False)
    ev = np.sort(np.linalg.eigvalsh(Rm))[::-1]
    for k in ks:
        out[f"ar{k}"] = float(ev[:k].sum() / ev.sum())
    if clus:
        Dm = 1.0 - np.abs(Rm)
        np.fill_diagonal(Dm, 0.0)
        Dm = np.clip((Dm + Dm.T) / 2, 0, None)
        out["nclus"] = float(len(set(fcluster(linkage(squareform(Dm, checks=False), "average"), t=1.0 - C.CLUS_CUT, criterion="distance"))))
    return out


def ar_by_day(R: np.ndarray, win: int = C.AR_WIN_D, min_cols: int = C.AR_MIN_COINS, clus: bool = True) -> dict:
    """For each day index D, the stats of days [D - win, D) (known at 00:00 UTC of day D)."""
    nd = R.shape[0]
    out = {k: np.full(nd, np.nan) for k in ("ar1", "ar3", "nclus", "ncol")}
    for D in range(win, nd):
        s = ar_stats(R[D - win:D], min_cols=min_cols, clus=clus)
        for k in out:
            out[k][D] = s[k]
    return out


def xasset_ar(day0: int, nd: int, win: int = C.AR_WIN_D) -> tuple[dict, list[str]]:
    """Cross-asset AR1 per UTC day D from cotx daily_r futures (columns ending '=F'): trading rows = dates on which >= half of the
    futures have a return; the `win` trading rows dated strictly before D (a US close on D - 1 is known at 00:00 UTC of D); a
    missing return inside the window (a holiday of one exchange) counts 0; columns missing on > 10 % of the window are dropped;
    >= XA_MIN_COLS columns."""
    import pandas as pd

    R = pd.read_parquet(C.ROOT / "data" / "research" / "cotx" / "daily_r.parquet")
    cols = [c for c in R.columns if str(c).endswith("=F")]
    R = R[cols]
    idx = pd.to_datetime(R.index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    k = (idx.normalize().values.astype("datetime64[ms]").astype(np.int64) - day0) // C.DAY
    X = np.array(R.to_numpy(float), dtype=float, copy=True)
    X[~np.isfinite(X)] = np.nan
    trade = np.isfinite(X).sum(1) >= len(cols) / 2
    X, k = X[trade], np.asarray(k)[trade]
    o = np.argsort(k, kind="stable")
    X, k = X[o], k[o]
    out = {"ar1": np.full(nd, np.nan), "ncol": np.full(nd, np.nan)}
    for D in range(nd):
        j = int(np.searchsorted(k, D, side="left"))
        if j < win:
            continue
        W = X[j - win:j]
        keep = np.isfinite(W).mean(0) >= 0.9
        W = np.where(np.isfinite(W), W, 0.0)[:, keep]
        s = ar_stats(W, ks=(1,), min_cols=C.XA_MIN_COLS, clus=False)
        out["ar1"][D], out["ncol"][D] = s["ar1"], s["ncol"]
    return out, cols


# ============================================================================ funding breadth
def lake_funding(sym: str, as_of: datetime) -> dict | None:
    from ai_trader.storage.lake import Lake

    f = Lake().read_asof("funding", as_of, symbols=[sym], filters={"venue": "bybit"})
    if f.height == 0:
        return None
    f = f.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ts"), pl.col("known_ts").dt.epoch("ms").alias("kn"))
    f = f.sort("ts").unique("ts", keep="last").sort("ts")
    ts = f["ts"].to_numpy().astype(np.int64)
    return {"ts": ts, "known": np.maximum(f["kn"].to_numpy().astype(np.int64), ts + 1), "rate": f["rate"].to_numpy().astype(float)}


def pct_matrix(funds: dict, stamps: np.ndarray) -> tuple[np.ndarray, list[str]]:
    from ai_trader.research.fcrowd import common as FC

    syms = sorted(funds)
    P = np.full((len(stamps), len(syms)), np.nan)
    for j, s in enumerate(syms):
        P[:, j] = FC.pct_at(funds[s], stamps)
    return P, syms


def breadth(P: np.ndarray, hi: float | None = C.FUND_HI, lo: float | None = None, min_coins: int = C.MIN_FUND_COINS) -> np.ndarray:
    ok = np.isfinite(P)
    n = ok.sum(1)
    hit = (P >= hi) if hi is not None else (P <= lo)
    hit = hit & ok
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n >= min_coins, hit.sum(1) / np.maximum(n, 1), np.nan)


# ============================================================================ the panel
def stamps_between(a: int, b: int) -> np.ndarray:
    a = a + (-(a - C.GRID0)) % C.H8
    return np.arange(a, b, C.H8, dtype=np.int64)


def build(source: str = "bn", as_of: datetime | None = None, end_ms: int = C.BN_END, fund_bn_arm: bool = True) -> dict:
    """The 8 h panel (dict of arrays) and the daily coin matrix (for the Forbes-Rigobon worlds)."""
    from ai_trader.agent import trend_sleeves as TS

    as_of = as_of or datetime.fromtimestamp(end_ms / 1000, UTC)
    bars, info = {}, {}
    for s in TS.UNIVERSE_L:
        b = bars_bn(s) if source == "bn" else bars_lake(s, as_of, datetime(2020, 1, 1, tzinfo=UTC))
        if b is None or len(b[0]) < 100:
            info[s] = {"absent": True}
            continue
        m = b[0] < end_ms
        bars[s] = (b[0][m], b[1][m])
        info[s] = {"bars": int(m.sum()), "first": C.iso(b[0][0]), "last": C.iso(b[0][m][-1])}
    nh = int((end_ms - C.GRID0) // C.H1) + 24
    R, syms, first = hourly_matrix(bars, nh)
    rb, nb = basket(R, syms, first)
    stamps = stamps_between(C.STAMP0, end_ms)
    P = har_rows(rb, nb, stamps)
    nd = int((end_ms - C.GRID0) // C.DAY) + 2
    Rd, dsyms = daily_matrix(bars, C.GRID0, nd)
    A = ar_by_day(Rd)
    XA, xcols = xasset_ar(C.GRID0, nd)
    dk = ((stamps - C.GRID0) // C.DAY).astype(np.int64)
    for k in ("ar1", "ar3", "nclus", "ncol"):
        P[k] = A[k][dk]
    P["xar1"], P["xncol"] = XA["ar1"][dk], XA["ncol"][dk]
    funds = {}
    for s in TS.UNIVERSE_L:
        f = lake_funding(s, as_of)
        if f is not None:
            funds[s] = f
    Pm, fsyms = pct_matrix(funds, stamps)
    P["bf"], P["bf10"] = breadth(Pm, hi=C.FUND_HI), breadth(Pm, hi=None, lo=C.FUND_LO)
    P["nfund"] = np.isfinite(Pm).sum(1).astype(float)
    if fund_bn_arm:
        from ai_trader.research.fcrowd import common as FC

        fb = {s: FC.load_funding(s) for s in TS.UNIVERSE_L}
        fb = {s: v for s, v in fb.items() if v is not None}
        Pb, _ = pct_matrix(fb, stamps)
        P["bf_bn"] = breadth(Pb, hi=C.FUND_HI)
    P["t"] = stamps
    P["nbasket"] = nb[np.clip(((stamps - C.GRID0) // C.H1).astype(np.int64) - 1, 0, nh - 1)].astype(float)
    return {"panel": P, "Rd": Rd, "dsyms": dsyms, "info": info, "fsyms": fsyms, "xcols": xcols, "syms": syms}


def to_frame(P: dict) -> pl.DataFrame:
    return pl.DataFrame({k: np.asarray(v) for k, v in P.items()})


def rows_mask(F: pl.DataFrame, xcols=("bf", "ar1"), t_from: int = C.TRAIN_FROM) -> np.ndarray:
    ok = F["t"].to_numpy() >= t_from
    for c in ("y", *HAR_COLS, *xcols):
        ok &= np.isfinite(F[c].to_numpy().astype(float))
    return ok


# ============================================================================ Forbes-Rigobon worlds (ABSORB)
def ewma_sigma(R: np.ndarray, lam: float = C.FR_LAM) -> np.ndarray:
    """sigma_t from returns strictly before t (EWMA, seeded by the first 20 finite returns' variance); NaN before the seed."""
    nd, p = R.shape
    S = np.full((nd, p), np.nan)
    for j in range(p):
        x = R[:, j]
        f = np.where(np.isfinite(x))[0]
        if len(f) < 25:
            continue
        v = np.nanvar(x[f[:20]])
        for i in range(f[20], nd):
            S[i, j] = np.sqrt(v)
            if np.isfinite(x[i]):
                v = lam * v + (1 - lam) * x[i] * x[i]
    return S


def fr_world(R: np.ndarray, S: np.ndarray, Cm: np.ndarray, rng: np.random.Generator, df: float = C.FR_DF) -> np.ndarray:
    """Synthetic daily returns: sigma_it (real, EWMA) x z_it, z multivariate Student-t (unit variance) with constant correlation Cm,
    present where the real return is present."""
    nd, p = R.shape
    L = np.linalg.cholesky(Cm)
    g = rng.standard_normal((nd, p)) @ L.T
    w = rng.chisquare(df, size=(nd, 1))
    z = g / np.sqrt(w / df) * np.sqrt((df - 2) / df)
    return np.where(np.isfinite(R) & np.isfinite(S), S * z, np.nan)


def psd_corr(R: np.ndarray) -> np.ndarray:
    """Pairwise-complete correlation matrix clipped to positive definite (eigenvalues >= 1e-4), unit diagonal."""
    import pandas as pd

    Cm = pd.DataFrame(R).corr(min_periods=60).to_numpy()
    Cm = np.nan_to_num(Cm, nan=0.0)
    np.fill_diagonal(Cm, 1.0)
    w, V = np.linalg.eigh((Cm + Cm.T) / 2)
    Cm = (V * np.maximum(w, 1e-4)) @ V.T
    d = np.sqrt(np.diag(Cm))
    return Cm / np.outer(d, d)
