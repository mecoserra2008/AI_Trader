"""D2FINE data (frozen at the premise commit). Read-only.

BYBIT 5m (MEC-D2FOMC-5M): the lake's bars table, venue bybit, price_type last, freq 5m, symbol BTCUSDT (the only symbol of
the file), Lake.read_asof(as of 2026-12-30, rows known before it), one calendar year at a time, one row per open (last
kept), non-positive prices dropped. r_i = ln(C_i / O_i) of each 5m bar. For every ET date d of the grid 2020-04-01 ..
2026-09-27 and every window W = [lo, hi) minutes after 14:00 ET on d (relgap.common.et_ms, DST-correct; the FOMC statement
time), the window is VALID iff every one of its (hi - lo) / 5 bars is present; then
    RV_W(d) = sum_i r_i^2          (the registered variance: 5m realised variance of the window)
    R2_W(d) = ln(C_last / O_first)^2   (arm: the window's squared return; for W = H15 this is D2SCOPE's 15:00 ET bar)
and NaN otherwise.

mask_days / mask_windows (the premise) replace every finite value at those ET dates and windows by the sentinel -1
(validity kept, value never read), so no FOMC-day window value is read before registration.

BYBIT 1h (RB-1 only): the lake's Bybit linear LAST 1h BTCUSDT bars, to check the 5m -> 1h aggregation exactly.

FLOW 1m (the later read): the lake's flow_1m (venue bybit, category linear, BTCUSDT; the exact rollup of the collector's 3 s
candles). A 5m bar is built from five consecutive 1m rows (all five present, the first row's open not null): O = the
first row's open, C = the last row's close; then the same windows.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from . import common as C

SYM = "BTCUSDT"


def day_grid(d0: str = C.D0, d1: str = C.D1) -> list[str]:
    a, b = date.fromisoformat(d0), date.fromisoformat(d1)
    return [(a + timedelta(days=i)).isoformat() for i in range((b - a).days)]


def _lake():
    from ai_trader.research import port_study as PS
    from ai_trader.storage.lake import Lake

    PS._cap_duckdb()
    return Lake()


def bars_year(year: int, freq: str = "5m", lk=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(t_ms, open, close) of Bybit BTCUSDT LAST bars opening in the calendar year, known before C.AS_OF."""
    lk = lk or _lake()
    b = lk.read_asof("bars", C.AS_OF, symbols=[SYM], start=datetime(year, 1, 1, tzinfo=UTC), end=datetime(year + 1, 1, 1, tzinfo=UTC),
                     filters={"venue": "bybit", "freq": freq, "price_type": "last"}, columns=["event_ts", "open", "close", "known_ts"])
    if b.height == 0:
        return np.zeros(0, np.int64), np.zeros(0), np.zeros(0)
    b = b.filter(pl.col("known_ts") < C.AS_OF).sort("event_ts").unique("event_ts", keep="last", maintain_order=True)
    b = b.filter((pl.col("open") > 0) & (pl.col("close") > 0))
    t = b["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    return t, b["open"].cast(pl.Float64).to_numpy(), b["close"].cast(pl.Float64).to_numpy()


def statement_ms(days: list[str]) -> np.ndarray:
    return np.array([C.et_ms(d, 14, 0) for d in days], np.int64)


def window_values(t: np.ndarray, o: np.ndarray, c: np.ndarray, T: np.ndarray, lo: int, hi: int) -> dict:
    """Per day (statement time T): RV (sum of 5m r^2), R2 (squared window return) and the count of present bars."""
    offs = np.arange(lo, hi, C.BAR, dtype=np.int64) * C.MIN
    tm = T[:, None] + offs[None, :]
    n = len(t)
    if n == 0:
        z = np.full(len(T), np.nan)
        return {"RV": z, "R2": z.copy(), "n": np.zeros(len(T), np.int64)}
    i = np.searchsorted(t, tm)
    ic = np.minimum(i, n - 1)
    hit = (i < n) & (t[ic] == tm)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.log(c[ic] / o[ic])
    full = hit.all(axis=1)
    rv = np.where(full, np.sum(np.where(hit, r ** 2, 0.0), axis=1), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        rw = np.log(c[ic[:, -1]] / o[ic[:, 0]])
    r2 = np.where(full, rw ** 2, np.nan)
    return {"RV": rv, "R2": r2, "n": hit.sum(axis=1).astype(np.int64)}


def panel_from_bars(chunks, days: list[str], mask_days: set[str] | None = None, mask_windows: tuple[str, ...] = ()) -> dict:
    """chunks: iterable of (t, o, c) arrays (e.g. one per year). Values of a day come from the chunk holding its bars."""
    T = statement_ms(days)
    X = {w: {"RV": np.full(len(days), np.nan), "R2": np.full(len(days), np.nan), "n": np.zeros(len(days), np.int64)} for w in C.WINDOWS}
    nbars = 0
    first = last = None
    for t, o, c in chunks:
        if len(t) == 0:
            continue
        nbars += len(t)
        first = int(t[0]) if first is None else min(first, int(t[0]))
        last = int(t[-1]) if last is None else max(last, int(t[-1]))
        for w, (lo, hi) in C.WINDOWS.items():
            v = window_values(t, o, c, T, lo, hi)
            for k in ("RV", "R2"):
                X[w][k] = np.where(np.isfinite(v[k]), v[k], X[w][k])
            X[w]["n"] = X[w]["n"] + v["n"]
    if mask_days:
        blank = np.array([d in mask_days for d in days])
        for w in mask_windows:
            for k in ("RV", "R2"):
                X[w][k] = np.where(blank & np.isfinite(X[w][k]), -1.0, X[w][k])
    return {"days": days, "pos": {d: i for i, d in enumerate(days)}, "X": X, "nbars": nbars, "first_ms": first, "last_ms": last}


def panel(mask_days: set[str] | None = None, mask_windows: tuple[str, ...] = (), lk=None) -> dict:
    """The registered BTC 5m panel, read one year at a time."""
    lk = lk or _lake()
    days = day_grid()

    def gen():
        for y in C.YEARS:
            yield bars_year(y, "5m", lk)

    return panel_from_bars(gen(), days, mask_days, mask_windows)


def col(P: dict, w: str, k: str = "RV") -> np.ndarray:
    """n_days x 1 matrix for relgap.data.pairs_matrix."""
    return P["X"][w][k][:, None]


# ============================================================================ RB-1: 5m -> 1h aggregation vs the lake's 1h bars
def agg_check_year(year: int, lk=None) -> dict:
    t5, o5, c5 = bars_year(year, "5m", lk)
    t1, o1, c1 = bars_year(year, "1h", lk)
    if len(t5) == 0 or len(t1) == 0:
        return {"hours": 0, "complete": 0, "exact": 0, "max_rel_open": None, "max_rel_close": None}
    offs = np.arange(0, 60, 5, dtype=np.int64) * C.MIN
    tm = t1[:, None] + offs[None, :]
    i = np.searchsorted(t5, tm)
    ic = np.minimum(i, len(t5) - 1)
    hit = (i < len(t5)) & (t5[ic] == tm)
    full = hit.all(axis=1)
    ro = np.abs(o5[ic[:, 0]] / o1 - 1)
    rc = np.abs(c5[ic[:, -1]] / c1 - 1)
    ok = full & (ro < 1e-9) & (rc < 1e-9)
    return {"hours": int(len(t1)), "complete": int(full.sum()), "exact": int(ok.sum()),
            "max_rel_open": float(ro[full].max()) if full.any() else None, "max_rel_close": float(rc[full].max()) if full.any() else None,
            "first_mismatch": C.iso(int(t1[full & ~ok][0])) if (full & ~ok).any() else None,
            "mismatch_hours": [C.iso(int(x)) for x in t1[full & ~ok]]}


# ============================================================================ the later read's source: flow_1m -> 5m
def flow_bars(d0: str, d1: str, lk=None, as_of: datetime | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """5m (t, O, C) from the lake's flow_1m BTCUSDT rows with event_ts in [d0, d1) known before as_of."""
    lk = lk or _lake()
    as_of = as_of or datetime.now(UTC)
    b = lk.read_asof("flow_1m", as_of, symbols=[SYM], start=datetime.fromisoformat(d0).replace(tzinfo=UTC),
                     end=datetime.fromisoformat(d1).replace(tzinfo=UTC), filters={"venue": "bybit", "category": "linear"},
                     columns=["event_ts", "open", "close", "known_ts"])
    if b.height == 0:
        return np.zeros(0, np.int64), np.zeros(0), np.zeros(0)
    b = b.filter(pl.col("known_ts") < as_of).sort("event_ts").unique("event_ts", keep="last", maintain_order=True)
    t = b["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64) if b["event_ts"].dtype != pl.Int64 else b["event_ts"].to_numpy()
    return rollup_5m(t, b["open"].cast(pl.Float64).to_numpy(), b["close"].cast(pl.Float64).to_numpy())


def rollup_5m(t: np.ndarray, o: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1m -> 5m: a 5m bar exists iff its five 1m rows exist, the first open is finite > 0 and the last close finite > 0."""
    if len(t) == 0:
        return np.zeros(0, np.int64), np.zeros(0), np.zeros(0)
    step = 5 * C.MIN
    g = t // step * step
    out_t, out_o, out_c = [], [], []
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    ends = np.r_[starts[1:], len(t)]
    for a, b in zip(starts, ends, strict=True):
        if b - a != 5 or not np.array_equal(t[a:b] - g[a], np.arange(5, dtype=np.int64) * C.MIN):
            continue
        oo, cc = o[a], c[b - 1]
        if not (np.isfinite(oo) and oo > 0 and np.isfinite(cc) and cc > 0):
            continue
        out_t.append(g[a])
        out_o.append(oo)
        out_c.append(cc)
    return np.array(out_t, np.int64), np.array(out_o, float), np.array(out_c, float)
