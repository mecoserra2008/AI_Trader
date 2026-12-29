"""FWDREG shared definitions (block FWDREG, research/hypotheses_pending/FWDREG.yaml): start stamps, sample sizes,
backstops, the write guard, the read guards, the HAC t and Holm (copied verbatim from untested1.common so the read cannot
drift with that module), and the day-partition flow_1m reader.

Frozen at registration. Never writes to data/lake. Every lake read is Lake.read_asof (point in time).
"""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy import stats

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "fwdreg"
ALPHA = 0.05

# The registration commit must be made before 2026-12-30 00:00 UTC; every forward observation is at or after these stamps.
S3R_FROM = datetime(2026, 12, 30, 0, 0, tzinfo=UTC)   # shock bars (event_ts) on or after this
OFI_FROM = date(2026, 12, 30)                         # first decision day (UTC) of the OFI read
F3B_FROM = date(2027, 1, 1)                           # first decision day (UTC) of the H-F3 part-B read

N_S3R_CLUSTERS = 80          # low-cell shock hours with a complete 24h window
N_OFI_DAYS = 60              # valid days
N_F3B_DAYS = 120             # valid days
BACKSTOP = date(2028, 6, 30)  # if a count is not reached by then, read once on what exists (if >= the minimum below)
MIN_AT_BACKSTOP = {"H-FWDREG-S3R": 30, "H-FWDREG-OFI5": 20, "H-FWDREG-F3B": 40}

# Reproduction stamp: the UNTESTED-1 runs (2026-12-29 ~03:10-03:15 UTC) read the lake as it stood then. Every flow_1m row
# and every 1h bar they used was known by 03:05 UTC (flow_1m is written by the 08:20 daily job; the last 1h bar used,
# event_ts 02:00, closed at 03:00), and nothing they used was written after. A reproduction reads at this stamp.
REPRO_AS_OF = datetime(2026, 12, 29, 3, 5, tzinfo=UTC)


def guard(p: Path) -> Path:
    """Refuse any write outside data/research/fwdreg (never data/lake)."""
    p = Path(p).resolve()
    out = OUT.resolve()
    if (out not in p.parents and p != out) or (ROOT / "data" / "lake").resolve() in p.parents:
        raise PermissionError(f"FWDREG writes only under {OUT}: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def write_json(name: str, obj: Any) -> Path:
    p = guard(OUT / name)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(jsonable(obj), f, indent=1, default=str)
    return p


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (datetime, date)):
        return x.isoformat()
    return x


def today_utc(today: date | None = None) -> date:
    return today or datetime.now(UTC).date()


def refuse(hid: str, msg: str) -> None:
    raise SystemExit(f"{hid}: the read refuses: {msg}")


def count_gate(hid: str, have: int, need: int, today: date) -> int:
    """The stopping rule. Returns the sample size to use: `need` once reached; at or after the backstop, what exists if it
    is >= the backstop minimum. Otherwise refuses (no statistic is computed or returned)."""
    if have >= need:
        return need
    if today >= BACKSTOP:
        if have >= MIN_AT_BACKSTOP[hid]:
            return have
        refuse(hid, f"backstop {BACKSTOP} reached with {have} < {MIN_AT_BACKSTOP[hid]}; the id closes unread")
    refuse(hid, f"{have} of {need} required units so far (backstop {BACKSTOP})")
    return need  # unreachable


def check_repro(hid: str, got: dict[str, float], want: dict[str, float], tol: float) -> dict:
    """Reproduce before reading: every published lead number must come back within tol, or the read refuses."""
    bad = {k: (got.get(k), v) for k, v in want.items() if got.get(k) is None or not np.isfinite(got[k]) or abs(got[k] - v) > tol}
    if bad:
        refuse(hid, f"the pre-registration reproduction failed: {bad}")
    return {"ok": True, "checked": len(want), "tol": tol}


# ------------------------------------------------------------------ statistics (verbatim from untested1.common)
def nw_t(x, lag: int) -> dict:
    """Mean, Newey-West t (Bartlett, fixed lag), n, one-sided p (> 0 and < 0) from Student-t(n-1). iid t if n < 10."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return {"mean": float(x.mean()) if n else float("nan"), "t": float("nan"), "n": n, "p_gt": float("nan"), "p_lt": float("nan")}
    m = x.mean()
    e = x - m
    if n < 10:
        se = x.std(ddof=1) / np.sqrt(n)
    else:
        var = e @ e / n
        for k in range(1, min(lag, n - 1) + 1):
            var += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
        se = np.sqrt(max(var, 1e-300) / n)
    t = float(m / se) if se > 0 else float("nan")
    return {"mean": float(m), "t": t, "n": n, "p_gt": float(stats.t.sf(t, n - 1)), "p_lt": float(stats.t.cdf(t, n - 1))}


def ols_hac(y, X, lag: int) -> dict:
    """OLS with an intercept column already in X; HAC (Bartlett) covariance; returns beta, cov, r2, n."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X = y[ok], X[ok]
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    u = X * e[:, None]
    S = u.T @ u
    for j in range(1, lag + 1):
        G = u[j:].T @ u[:-j]
        S += (1 - j / (lag + 1)) * (G + G.T)
    cov = XtX_inv @ S @ XtX_inv
    ss = ((y - y.mean()) ** 2).sum()
    r2 = 1 - (e @ e) / ss if ss > 0 else float("nan")
    return {"beta": b, "cov": cov, "r2": float(r2), "n": int(n)}


def holm(p: dict[str, float]) -> dict[str, float]:
    items = sorted(((k, v) for k, v in p.items() if v is not None and np.isfinite(v)), key=lambda kv: kv[1])
    m = len(items)
    out, run = {}, 0.0
    for i, (k, v) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    return out


def seg_verdict(est: float, p_right: float, p_wrong: float, sign: int) -> str:
    """One-segment rule: supports iff the registered sign with one-sided p < 0.05; contradicts iff the opposite sign with
    one-sided p (opposite direction) < 0.05; else inconclusive."""
    if est is None or not np.isfinite(est):
        return "inconclusive"
    if sign * est > 0 and p_right < ALPHA:
        return "supports"
    if sign * est < 0 and p_wrong < ALPHA:
        return "contradicts"
    return "inconclusive"


# ------------------------------------------------------------------ flow_1m, one day partition at a time
def day_lake(day: date, category: str):
    """A Lake whose read_asof scans one flow_1m day partition only (same per-key point-in-time pick as the whole glob)."""
    from ai_trader.storage.lake import Lake

    class _DayLake(Lake):
        def _glob(self, table: str) -> str:
            return (self.root / table / "venue=bybit" / f"category={category}" / f"date={day.isoformat()}").as_posix() + "/*.parquet"

        def has_data(self, table: str) -> bool:
            d = self.root / table / "venue=bybit" / f"category={category}" / f"date={day.isoformat()}"
            return d.is_dir() and any(d.glob("*.parquet"))

    return _DayLake()


def partition_exists(day: date, category: str) -> bool:
    d = ROOT / "data" / "lake" / "flow_1m" / "venue=bybit" / f"category={category}" / f"date={day.isoformat()}"
    return d.is_dir() and any(d.glob("*.parquet"))


def read_flow(category: str, symbols: list[str], start: datetime, end: datetime, as_of: datetime, cols: list[str]) -> pl.DataFrame:
    """flow_1m rows with event_ts in [start, end) for `symbols`, read day partition by day partition at `as_of`."""
    parts = []
    d = (start - timedelta(days=1)).date()   # a minute can sit in the previous day's partition only if mis-filed; harmless
    while d <= end.date():
        if partition_exists(d, category):
            x = day_lake(d, category).read_asof("flow_1m", as_of, symbols=symbols, start=start, end=end,
                                                 filters={"category": category}, columns=cols)
            if x.height:
                parts.append(x)
        d += timedelta(days=1)
    if not parts:
        return pl.DataFrame(schema={c: pl.Float64 for c in cols})
    df = pl.concat(parts, how="diagonal_relaxed")
    df = df.with_columns(pl.col("event_ts").dt.replace_time_zone("UTC") if df["event_ts"].dtype.time_zone is None
                         else pl.col("event_ts").dt.convert_time_zone("UTC"))
    # a key can appear in two partitions only if mis-filed: keep the latest known_ts (the read_asof rule)
    if "known_ts" in df.columns:
        df = df.sort("known_ts").unique(subset=["symbol", "event_ts"], keep="last").drop("known_ts")
    return df


def grid(df: pl.DataFrame, symbols: list[str], start: datetime, end: datetime) -> pl.DataFrame:
    """Complete 1-minute grid per symbol over [start, end) with a `present` flag (as untested1.flow.grid)."""
    ts = pl.datetime_range(start, end - timedelta(minutes=1), "1m", time_zone="UTC", eager=True).alias("event_ts")
    out = []
    for s in symbols:
        sub = df.filter(pl.col("symbol") == s).drop("symbol") if df.height else df
        g = pl.DataFrame({"event_ts": ts}).with_columns(pl.lit(s).alias("symbol"))
        if sub.height:
            g = g.join(sub, on="event_ts", how="left").with_columns(pl.col("event_ts").is_in(sub["event_ts"].implode()).alias("present"))
        else:
            g = g.with_columns([pl.lit(None, dtype=pl.Float64).alias(c) for c in df.columns if c not in ("symbol", "event_ts")]
                               + [pl.lit(False).alias("present")])
        out.append(g)
    return pl.concat(out, how="diagonal_relaxed")


def minutes_present(day: date, category: str, symbols: list[str], as_of: datetime) -> dict[str, int]:
    """Minutes present per symbol on one UTC day (presence only; no values are read)."""
    if not partition_exists(day, category):
        return {}
    start = datetime(day.year, day.month, day.day, tzinfo=UTC)
    x = day_lake(day, category).read_asof("flow_1m", as_of, symbols=symbols, start=start, end=start + timedelta(days=1),
                                          filters={"category": category}, columns=["symbol", "event_ts", "known_ts"])
    if x.height == 0:
        return {}
    c = x.group_by("symbol").agg(pl.col("event_ts").n_unique().alias("n"))
    return dict(zip(c["symbol"].to_list(), c["n"].to_list(), strict=True))
