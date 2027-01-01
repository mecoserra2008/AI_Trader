"""ALTD2 data (frozen at the premise commit). Read-only.

BINANCE 1m (MEC-D2FOMC-ALT1M): data/research/relx/binance_klines_1m/<SYM>/<YEAR>.parquet, one symbol-year at a time (the file
bytes are hashed, sha256[:16], and parsed from the same bytes), rows deduplicated on ts (last kept), int ticks scaled by
10^-px_exp, REPL-2's frozen filler rule (repl2.common.filler_mask: runs of >= 30 flat zero-trade rows and the post-delisting
tail) applied per symbol-year; non-positive prices invalid. For every ET date d of the grid 2021-01-01 .. 2026-12-26 and
statement time T = 14:00 ET on d (relgap.common.et_ms, DST-correct), the 5m bar k (k = 0 .. 17) opens at T + 30 + 5k min;
it is valid iff its five 1m rows (minutes T + 30 + 5k .. + 4) survive the filler rule, and then
    r_k = ln(C / O),  O = open of its first minute, C = close of its last minute.
Coverage (the ideation pilot's count): the number of 1m rows present in [T + 60, T + 180) minutes, raw (before the filler
rule) and kept (after it); a 'full window' has >= 118 of 120.

BASKET (the registered unit): for segment s (E1 2021-22, E2 2023-24H1, E3 2024H2-26H1, HO 2026H2) the members are the alts
(every symbol except BTCUSDT and ETHUSDT) whose kept coverage is full at >= 75 % of s's FOMC meetings (arm: 100 %). Column s
of the basket is computed on every grid day: bar k's basket return is the mean of r_k over the members whose bar k is valid
and whose first kept 1m row is >= 30 days before d; the bar is valid iff at least half of the members carry it. A window's
value is RV_W = sum of the basket's squared 5m returns over its bars, valid only when every bar is valid. A meeting (or a
placebo day) uses the column of its own segment, so a meeting and its 8 baseline days share one basket composition.

COIN PANEL (arm): RV_W per coin (warm, every bar valid), pooled as a ratio of sums over the members of the anchor's basket.

BYBIT 1m (venue arm, HO only): data/research/ix/raw/k1m/<SYM>.parquet (Bybit public v5 linear, 2026-06-01 .. 2026-12-05
16:59 UTC), the same bars and basket rule (no filler rule: the Bybit files carry no zero-trade filler runs of that kind).
"""

from __future__ import annotations

import hashlib
import io
import json
from datetime import date, timedelta

import numpy as np
import polars as pl

from . import common as C

COLS_RAW = ["ts", "px_exp", "open", "high", "low", "close", "volume", "quote_vol", "n_trades"]


def day_grid(d0: str = C.D0, d1: str = C.D1) -> list[str]:
    a, b = date.fromisoformat(d0), date.fromisoformat(d1)
    return [(a + timedelta(days=i)).isoformat() for i in range((b - a).days)]


def statement_ms(days: list[str]) -> np.ndarray:
    return np.array([C.et_ms(d, 14, 0) for d in days], np.int64)


def symbols() -> list[str]:
    return sorted(p.name for p in C.BNK.iterdir() if p.is_dir())


def read_year(sym: str, year: int) -> dict | None:
    """One symbol-year: kept (ts, open, close) after the filler rule, the raw ts, the file hash and the filler counts."""
    from ai_trader.research.repl2.common import filler_mask

    p = C.BNK / sym / f"{year}.parquet"
    if not p.is_file():
        return None
    b = p.read_bytes()
    sha = hashlib.sha256(b).hexdigest()[:16]
    d = pl.read_parquet(io.BytesIO(b), columns=COLS_RAW).sort("ts").unique("ts", keep="last", maintain_order=True)
    del b
    if d.height == 0:
        return {"sha": sha, "ts": np.zeros(0, np.int64), "o": np.zeros(0), "c": np.zeros(0), "raw_ts": np.zeros(0, np.int64), "filler": {}}
    sc = pl.lit(10.0).pow(-pl.col("px_exp").cast(pl.Float64))
    d = d.with_columns(*[(pl.col(k).cast(pl.Float64) * sc).alias(k) for k in ("open", "high", "low", "close")])
    raw_ts = d["ts"].to_numpy().astype(np.int64)
    mask, cnt = filler_mask(raw_ts, d["open"].to_numpy(), d["high"].to_numpy(), d["low"].to_numpy(), d["close"].to_numpy(),
                            d["volume"].to_numpy(), d["n_trades"].to_numpy(), d["quote_vol"].to_numpy())
    keep = ~mask
    return {"sha": sha, "ts": raw_ts[keep], "o": d["open"].to_numpy()[keep], "c": d["close"].to_numpy()[keep], "raw_ts": raw_ts, "filler": cnt}


def read_ix(sym: str) -> dict | None:
    """Bybit public 1m (ix/raw/k1m): ts, open, close (venue arm)."""
    p = C.IXK / f"{sym}.parquet"
    if not p.is_file():
        return None
    b = p.read_bytes()
    sha = hashlib.sha256(b).hexdigest()[:16]
    d = pl.read_parquet(io.BytesIO(b), columns=["event_ts", "open", "close"]).sort("event_ts").unique("event_ts", keep="last", maintain_order=True)
    ts = d["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    return {"sha": sha, "ts": ts, "o": d["open"].to_numpy(), "c": d["close"].to_numpy(), "raw_ts": ts, "filler": {}}


def day_values(ts: np.ndarray, o: np.ndarray, c: np.ndarray, T: np.ndarray, raw_ts: np.ndarray | None = None) -> dict:
    """Per statement time T: the 18 bar returns (+30 .. +120 min; NaN invalid) and the kept / raw coverage of [+60, +180)."""
    offs = np.arange(C.OFF0, C.COV[1], dtype=np.int64) * C.MIN          # minutes +30 .. +179
    tm = T[:, None] + offs[None, :]
    nT = len(T)
    R = np.full((nT, C.NBARS), np.nan, np.float32)
    cov = np.zeros(nT, np.int16)
    covr = np.zeros(nT, np.int16)
    j0 = C.COV[0] - C.OFF0
    if len(ts):
        i = np.searchsorted(ts, tm)
        ic = np.minimum(i, len(ts) - 1)
        hit = (i < len(ts)) & (ts[ic] == tm)
        cov = hit[:, j0:].sum(axis=1).astype(np.int16)
        for k in range(C.NBARS):
            a, b = C.BAR * k, C.BAR * k + C.BAR - 1
            ok = hit[:, a:b + 1].all(axis=1)
            oo, cc = o[ic[:, a]], c[ic[:, b]]
            ok &= np.isfinite(oo) & (oo > 0) & np.isfinite(cc) & (cc > 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                R[:, k] = np.where(ok, np.log(cc / oo), np.nan)
    if raw_ts is not None and len(raw_ts):
        i = np.searchsorted(raw_ts, tm[:, j0:])
        ic = np.minimum(i, len(raw_ts) - 1)
        covr = ((i < len(raw_ts)) & (raw_ts[ic] == tm[:, j0:])).sum(axis=1).astype(np.int16)
    return {"R": R, "cov": cov, "cov_raw": covr}


def build(syms: list[str] | None = None, days: list[str] | None = None, source: str = "binance") -> dict:
    """The per-coin cube: R (n_sym, n_days, 18) float32, cov / cov_raw (n_sym, n_days), first_ms per symbol, file hashes."""
    syms = syms or symbols()
    days = days or day_grid()
    T = statement_ms(days)
    yrs = np.array([int(d[:4]) for d in days])
    R = np.full((len(syms), len(days), C.NBARS), np.nan, np.float32)
    cov = np.zeros((len(syms), len(days)), np.int16)
    covr = np.zeros((len(syms), len(days)), np.int16)
    first = np.full(len(syms), np.iinfo(np.int64).max, np.int64)
    shas: dict[str, str] = {}
    filler: dict[str, dict] = {}
    for u, s in enumerate(syms):
        chunks = [(y, read_year(s, y)) for y in sorted(set(yrs.tolist()))] if source == "binance" else [(None, read_ix(s))]
        for y, r in chunks:
            if r is None:
                continue
            shas[f"{s}/{y}" if y else s] = r["sha"]
            if r["filler"].get("filler_rows"):
                filler[f"{s}/{y}"] = r["filler"]
            if len(r["ts"]) == 0:
                continue
            first[u] = min(first[u], int(r["ts"][0]))
            k = np.flatnonzero(yrs == y) if y else np.arange(len(days))
            v = day_values(r["ts"], r["o"], r["c"], T[k], r["raw_ts"])
            if y is None:   # ix: one file for all days; only overwrite where present
                R[u, k] = v["R"]
                cov[u, k] = v["cov"]
                covr[u, k] = v["cov_raw"]
            else:
                R[u, k], cov[u, k], covr[u, k] = v["R"], v["cov"], v["cov_raw"]
        if u % 20 == 0:
            C.log("build", source, u, s)
    return {"syms": syms, "days": days, "T": T, "R": R, "cov": cov, "cov_raw": covr, "first_ms": first, "shas": shas, "filler": filler}


def cached(source: str = "binance", rebuild: bool = False) -> dict:
    """build() once, cached outside the repository (C.CACHE); the file hashes are re-checked on every load."""
    f = C.CACHE / f"cube_{source}.npz"
    m = C.CACHE / f"cube_{source}.json"
    if f.is_file() and m.is_file() and not rebuild:
        meta = json.loads(m.read_text(encoding="utf-8"))
        z = np.load(f)
        return {"syms": meta["syms"], "days": meta["days"], "T": z["T"], "R": z["R"], "cov": z["cov"], "cov_raw": z["cov_raw"],
                "first_ms": z["first_ms"], "shas": meta["shas"], "filler": meta["filler"]}
    if source == "binance":
        K = build()
    else:
        syms = sorted(p.stem for p in C.IXK.glob("*.parquet"))
        K = build(syms, day_grid("2026-06-01", "2026-12-06"), source="ix")
    C.guard(f)
    np.savez(f, T=K["T"], R=K["R"], cov=K["cov"], cov_raw=K["cov_raw"], first_ms=K["first_ms"])
    m.write_text(json.dumps({k: K[k] for k in ("syms", "days", "shas", "filler")}), encoding="utf-8")
    return K


def manifest_sha(shas: dict[str, str]) -> str:
    return hashlib.sha256("\n".join(f"{k} {v}" for k, v in sorted(shas.items())).encode()).hexdigest()[:16]


# ============================================================================ the basket and the coin panel
def members(K: dict, fomc_idx: dict[str, list[int]], share: float = C.MEMBER_SHARE, raw: bool = False) -> dict[str, list[int]]:
    """Per segment: indices of alts with a full coverage window at >= share of the segment's FOMC meetings."""
    cv = K["cov_raw"] if raw else K["cov"]
    alt = np.array([s not in C.MAJORS for s in K["syms"]])
    out = {}
    for s, idx in fomc_idx.items():
        if not idx:
            out[s] = []
            continue
        frac = (cv[:, idx] >= C.COV_FULL).mean(axis=1)
        out[s] = [int(u) for u in np.flatnonzero(alt & (frac >= share - 1e-12))]
    return out


def warm(K: dict) -> np.ndarray:
    """(n_sym, n_days): the day's UTC midnight is >= the symbol's first kept row day + WARMUP_DAYS. A symbol whose first kept
    row is on the grid's first day (the file start, not a listing) is warm from the start (amended before registration)."""
    d0 = K["T"] // C.DAY * C.DAY
    g0 = int(d0[0]) if len(d0) else 0
    f0 = np.where(K["first_ms"] < np.iinfo(np.int64).max, K["first_ms"] // C.DAY * C.DAY, np.iinfo(np.int64).max // 2)
    f0 = np.where(f0 <= g0, g0 - C.WARMUP_DAYS * C.DAY, f0)
    return d0[None, :] >= f0[:, None] + C.WARMUP_DAYS * C.DAY


def bars_of(w: str) -> slice:
    lo, hi = C.WINDOWS[w]
    return slice((lo - C.OFF0) // C.BAR, (hi - C.OFF0) // C.BAR)


def basket_bars(R: np.ndarray, M: list[int], W: np.ndarray, min_frac: float = C.BAR_MIN_FRAC) -> np.ndarray:
    """(n_days, 18) equal-weight basket 5m returns over members M (warm, valid bars); NaN where fewer than min_frac of M."""
    nd = R.shape[1]
    if not M:
        return np.full((nd, C.NBARS), np.nan)
    Rm = R[M].astype(np.float64)
    ok = np.isfinite(Rm) & W[M][:, :, None]
    n = ok.sum(axis=0)
    s = np.where(ok, Rm, 0.0).sum(axis=0)
    need = max(1, int(np.ceil(min_frac * len(M))))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n >= need, s / np.maximum(n, 1), np.nan)


def window_rv(bars: np.ndarray, w: str) -> np.ndarray:
    """RV of window w from (n_days, 18) bar returns: sum of squares, NaN unless every bar is valid."""
    x = bars[:, bars_of(w)]
    full = np.isfinite(x).all(axis=1)
    return np.where(full, np.nansum(x ** 2, axis=1), np.nan)


def basket_matrix(K: dict, mem: dict[str, list[int]], w: str, cols=C.COLS) -> np.ndarray:
    """(n_days, len(cols)) basket RV of window w; column j uses the members of segment cols[j]."""
    W = warm(K)
    return np.column_stack([window_rv(basket_bars(K["R"], mem.get(s, []), W), w) for s in cols])


def coin_matrix(K: dict, w: str, idx: list[int] | None = None) -> np.ndarray:
    """(n_days, n_units) per-coin RV of window w (warm coins only)."""
    idx = list(range(len(K["syms"]))) if idx is None else idx
    W = warm(K)
    x = K["R"][idx][:, :, bars_of(w)].astype(np.float64)
    full = np.isfinite(x).all(axis=2) & W[idx]
    return np.where(full, np.nansum(x ** 2, axis=2), np.nan).T


def mask_rows(X: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Premise masking: finite values on the given day rows become the sentinel -1 (validity kept, value never read)."""
    X = X.copy()
    X[rows] = np.where(np.isfinite(X[rows]), -1.0, X[rows])
    return X
