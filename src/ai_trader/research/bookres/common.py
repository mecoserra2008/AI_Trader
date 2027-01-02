"""BOOKRES common layer (IDEATION-27 2027-01-02f programme 4: MEC-LIQ-BOOKRES, MEC-LIQ-PERMIMP and their 2027 H1 later reads).

Data (read only, point in time): data/lake/flow_1m venue=bybit category=linear (one UTC day partition at a time, a batch of
symbols per read, latest known_ts per (symbol, event_ts), known_ts <= as_of) and data/lake/liquidations venue=bybit (primary
key de-duplicated, known_ts <= as_of). Timestamps are handled as integer epoch milliseconds UTC throughout (no DuckDB, so no
session time zone); every symbol lives on one fixed minute grid from the first flow day 00:00 UTC.

Events: symbol-minutes whose Bybit liquidation notional (sum size x price of prints whose event_ts falls in the minute) exceeds
the symbol's trailing-7-day p99 of minute liquidation notional (zeros included, minutes before the liquidation collector's
first print excluded, >= MIN_HIST minutes of history), declustered (>= 30 minutes apart per symbol, first minute of a burst).
Controls: minutes with no liquidation print of the symbol within +-30 minutes, matched on (hour-of-week, |1-min return| bin,
pre-depth decile) of the same symbol. Metrics are per-minute arrays (NaN where undefined); an event's control value is the
mean over its cell's eligible control minutes.

Pure numpy / polars / pandas; unit-tested offline (tests/test_bookres.py). Outputs only to data/research/bookres/.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[4]
FLOW_DIR = ROOT / "data" / "lake" / "flow_1m" / "venue=bybit" / "category=linear"
LIQ_DIR = ROOT / "data" / "lake" / "liquidations" / "venue=bybit"
DATA = ROOT / "data" / "research" / "bookres"

MS_M = 60_000
MS_H = 3_600_000
MS_D = 86_400_000
SEED = 20270102

FLOW_COLS = ["symbol", "event_ts", "mid", "depth_bid_25", "depth_ask_25", "depth_bid_100", "depth_ask_100", "spread_bps",
             "obi_l1", "book_cov", "book_span_bps", "known_ts"]
MAJORS = ("BTCUSDT", "ETHUSDT")
R_METRICS = ("R10", "R2", "R5", "R30", "RS10", "R100", "O10")   # event minus matched-control mean
P_PAIRS = {"P": ("mm", "m2"), "PH": ("mmh", "m2h")}            # permanence slopes: sum m1 m60 / sum m1^2


def ms(d) -> int:
    if isinstance(d, date) and not isinstance(d, datetime):
        d = datetime(d.year, d.month, d.day, tzinfo=UTC)
    return int(d.timestamp() * 1000)


@dataclass(frozen=True)
class Cfg:
    """The event / control design. Frozen at registration (premise decides MIN_N and RBIN, disclosed)."""
    q: float = 0.99
    win: int = 7 * 1440            # trailing p99 window (minutes, exclusive of the current minute)
    min_hist: int = 3 * 1440       # minutes of liquidation history needed for a threshold
    min_n: int = 1                 # minimum prints in the event minute (1 = the literal rule)
    decl: int = 30                 # declustering: events of a symbol >= 30 minutes apart
    noliq: int = 30                # controls: no print within +-30 minutes
    cov: float = 0.9               # book_cov floor on every minute used
    pre: tuple = (30, 5)           # D0 = median over minutes -30 .. -5
    pre_min: int = 20              # >= 20 of those 26 minutes valid
    drop: float = 0.9              # trough below 0.9 D0
    cap: float = 1.5               # R capped to [0, 1.5]
    rbin: tuple = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)   # |r| quantile edges (deciles)
    dbin: tuple = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)   # pre-depth D0 quantile edges (deciles)
    tod: int = 0                   # time match: 0 = hour-of-week; k > 0 = k-hour block of the UTC day x weekend flag


# The registered design: D-BOOKRES-P's three fixes (premise, on counts only, before registration): (a) 74 % of the literal
# rule's events were single prints (zeros-included p99 = 0 on thin books) -> >= 3 prints in the minute (flow_anomaly's cluster
# rule); (b) events' mean |r| was 1.95 x their decile-matched controls' -> |r| bins refined in the tail; (c) the spec's cell
# (hour-of-week x |r| bin x D0 decile) matched 200 of 4,127 R10 events -> 4-hour block x weekend, D0 quintiles, |r| edges to
# 0.995 / 0.999 (1,419 matched; |r| balance 1.13).
FROZEN = Cfg(min_n=3, rbin=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.995, 0.999),
             dbin=(0.2, 0.4, 0.6, 0.8), tod=4)


@dataclass(frozen=True)
class Window:
    flow_lo: date                  # first flow day on the grid
    flow_hi: date                  # last flow day (inclusive)
    ev_lo: date                    # events with t in [ev_lo, ev_hi)
    ev_hi: date
    parts: tuple                   # ((name, lo_date, hi_date), ...)
    as_of: datetime
    liq_lo: date | None = None     # liquidation history starts (None: first print in the lake)

    @property
    def t0(self) -> int:
        return ms(self.flow_lo)

    @property
    def n(self) -> int:
        return int((ms(self.flow_hi + timedelta(days=1)) - self.t0) // MS_M)


MAIN = Window(date(2026, 11, 7), date(2027, 1, 1), date(2026, 11, 8), date(2027, 1, 2),
              (("A", date(2026, 11, 8), date(2026, 12, 6)), ("B", date(2026, 12, 6), date(2027, 1, 2))),
              datetime(2027, 1, 2, 18, 0, tzinfo=UTC))
LATER = Window(date(2026, 12, 25), date(2027, 6, 30), date(2027, 1, 2), date(2027, 7, 1),
               (("Q1", date(2027, 1, 2), date(2027, 4, 1)), ("Q2", date(2027, 4, 1), date(2027, 7, 1))),
               datetime(2027, 7, 15, 0, 0, tzinfo=UTC), liq_lo=date(2026, 12, 25))


# ====================================================================== io
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s or "/data/research/options" in s or "config/" in s:
        raise PermissionError(f"refusing to write {p}")
    return Path(p)


def out(name: str) -> Path:
    DATA.mkdir(parents=True, exist_ok=True)
    return guard(DATA / name)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    return x


def save(name: str, obj) -> None:
    out(name).write_text(json.dumps(jsonable(obj), indent=1), encoding="utf-8")


def _to_ms(df: pl.DataFrame, col: str) -> pl.DataFrame:
    dt = df.schema[col]
    if dt.is_integer():
        return df.with_columns(pl.col(col).cast(pl.Int64))
    return df.with_columns(pl.col(col).dt.epoch("ms").cast(pl.Int64))


def days(lo: date, hi: date) -> list[date]:
    return [lo + timedelta(days=i) for i in range((hi - lo).days + 1)]


def day_files(d: date) -> list[Path]:
    p = FLOW_DIR / f"date={d:%Y-%m-%d}"
    return sorted(p.glob("*.parquet")) if p.exists() else []


def read_pq(f: Path, columns: list[str], syms: list[str] | None = None) -> pl.DataFrame:
    """One parquet file with pyarrow (whole file, projected columns), optional symbol filter, as polars."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    t = pq.ParquetFile(f).read(columns=columns)
    if syms is not None:
        t = t.filter(pc.is_in(t["symbol"], pa.array(list(syms))))
    g = pl.from_arrow(t)
    del t
    return g


def flow_symbols(win: Window) -> list[str]:
    s: set[str] = set()
    for d in days(win.ev_lo, win.flow_hi):
        for f in day_files(d):
            s.update(read_pq(f, ["symbol"])["symbol"].unique().to_list())
    return sorted(s)


def read_flow(syms: list[str], win: Window) -> pl.DataFrame:
    """flow_1m rows of some symbols over the window's flow days; ms ints; latest known_ts per key; known_ts <= as_of."""
    parts = []
    for d in days(win.flow_lo, win.flow_hi):
        for f in day_files(d):
            g = read_pq(f, FLOW_COLS, syms)
            if g.height:
                parts.append(g)
    if not parts:
        return pl.DataFrame()
    df = pl.concat(parts, how="vertical_relaxed")
    df = _to_ms(_to_ms(df, "event_ts"), "known_ts")
    df = df.filter(pl.col("known_ts") <= ms(win.as_of))
    df = df.sort("symbol", "event_ts", "known_ts").unique(["symbol", "event_ts"], keep="last", maintain_order=True)
    return df


def liq_raw(cols: list[str]) -> pl.DataFrame:
    """Every liquidation part file, one file at a time (a glob scan of ~6,000 small files commits too much memory)."""
    out = []
    for f in sorted(LIQ_DIR.glob("year=*/month=*/*.parquet")):
        g = read_pq(f, cols)
        out.append(_to_ms(_to_ms(g, "event_ts"), "known_ts") if "known_ts" in cols else _to_ms(g, "event_ts"))
    return pl.concat(out, how="vertical_relaxed")


def read_liq(win: Window) -> pl.DataFrame:
    """Per (symbol, minute) liquidation notional, print count and per-side notional; minute = floor(event_ts / 60 s)."""
    df = liq_raw(["symbol", "event_ts", "side", "price", "size", "known_ts"])
    df = df.filter(pl.col("known_ts") <= ms(win.as_of)).unique(["symbol", "event_ts", "side", "price", "size"])
    lo = ms(win.flow_lo) if win.liq_lo is None else ms(win.liq_lo)
    df = df.filter((pl.col("event_ts") >= lo) & (pl.col("event_ts") < ms(win.flow_hi + timedelta(days=1))))
    n = (pl.col("price") * pl.col("size")).cast(pl.Float64)
    return (df.with_columns((pl.col("event_ts") // MS_M * MS_M).alias("minute"))
            .group_by("symbol", "minute")
            .agg(n.sum().alias("liq"), pl.len().cast(pl.Int64).alias("liq_n"),
                 n.filter(pl.col("side") == "long").sum().alias("liq_long"),
                 n.filter(pl.col("side") == "short").sum().alias("liq_short"))
            .sort("symbol", "minute"))


# ====================================================================== per-symbol arrays
def shift(x: np.ndarray, k: int) -> np.ndarray:
    """y[i] = x[i - k] (k > 0: past; k < 0: future); NaN outside."""
    y = np.full_like(x, np.nan, dtype=float)
    if k > 0:
        y[k:] = x[:-k]
    elif k < 0:
        y[:k] = x[-k:]
    else:
        y[:] = x
    return y


def pre_median(x: np.ndarray, cfg: Cfg) -> np.ndarray:
    """Median of finite x over minutes i - pre[0] .. i - pre[1] (>= pre_min finite)."""
    w = cfg.pre[0] - cfg.pre[1] + 1
    r = pd.Series(x).rolling(w, min_periods=cfg.pre_min).median().to_numpy()
    return shift(r, cfg.pre[1])


def refill(d: np.ndarray, h: int, cfg: Cfg) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """R_h = (d[+h] - trough) / (D0 - trough) capped to [0, cap], trough = min d[0..+2] (all finite), on trough < drop * D0.
    Returns (R_h, D0, trough)."""
    D0 = pre_median(d, cfg)
    tr = np.minimum(np.minimum(d, shift(d, -1)), shift(d, -2))
    with np.errstate(invalid="ignore", divide="ignore"):
        elig = np.isfinite(D0) & np.isfinite(tr) & (tr < cfg.drop * D0)
        dh = shift(d, -h)
        R = np.where(elig & np.isfinite(dh), np.clip((dh - tr) / (D0 - tr), 0.0, cfg.cap), np.nan)
    return R, D0, tr


def zq(sorted_nz: np.ndarray, N: int, q: float) -> float:
    """Linear-interpolated q-quantile (numpy default) of N values = (N - k) zeros followed by the k sorted non-zero values."""
    k = len(sorted_nz)
    z = N - k
    pos = q * (N - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, N - 1)
    fr = pos - lo

    def v(i):
        return 0.0 if i < z else float(sorted_nz[i - z])

    return v(lo) + fr * (v(hi) - v(lo))


def thresholds(liq: np.ndarray, cand: np.ndarray, l0: int, cfg: Cfg) -> np.ndarray:
    """Trailing p99 (zeros included) at candidate minute indices; window [i - win, i - 1] clipped at l0; NaN if < min_hist."""
    nzi = np.flatnonzero(liq > 0)
    out = np.full(len(cand), np.nan)
    for j, i in enumerate(cand):
        a = max(i - cfg.win, l0)
        N = i - a
        if N < cfg.min_hist:
            continue
        s, e = np.searchsorted(nzi, a), np.searchsorted(nzi, i)
        out[j] = zq(np.sort(liq[nzi[s:e]]), N, cfg.q)
    return out


def decluster(idx: np.ndarray, gap: int) -> np.ndarray:
    keep, last = [], -10 ** 12
    for i in idx:
        if i - last >= gap:
            keep.append(i)
            last = i
    return np.array(keep, np.int64)


def hour_of_week(t: np.ndarray) -> np.ndarray:
    """Monday 00 UTC = 0 .. Sunday 23 UTC = 167 (1970-01-01 was a Thursday)."""
    return (((t // MS_D) + 3) % 7) * 24 + (t // MS_H) % 24


def time_cell(t: np.ndarray, tod: int) -> np.ndarray:
    """Hour-of-week (tod 0) or the tod-hour block of the UTC day, offset by 24 / tod on Saturday / Sunday."""
    if tod == 0:
        return hour_of_week(t)
    dow = ((t // MS_D) + 3) % 7
    return ((t // MS_H) % 24) // tod + (24 // tod) * (dow >= 5)


def qbins(x: np.ndarray, mask: np.ndarray, edges: tuple) -> np.ndarray:
    """Bin index by quantile edges of x over mask (finite); -1 where x is not finite."""
    v = x[mask & np.isfinite(x)]
    b = np.full(len(x), -1, np.int64)
    if len(v) < 50:
        return b
    e = np.quantile(v, edges)
    ok = np.isfinite(x)
    b[ok] = np.searchsorted(e, x[ok], side="right")
    return b


@dataclass
class Sym:
    sym: str
    t: np.ndarray
    M: dict = field(default_factory=dict)      # metric arrays
    cell: np.ndarray | None = None
    rbin: np.ndarray | None = None
    cand: np.ndarray | None = None             # control-candidate base mask
    inrange: np.ndarray | None = None
    ev: np.ndarray | None = None               # event minute indices
    side: np.ndarray | None = None
    info: dict = field(default_factory=dict)


def build_symbol(sym: str, g: pl.DataFrame, lq: pl.DataFrame | None, win: Window, cfg: Cfg, l0_ms: int,
                 btc_lm: np.ndarray | None) -> Sym:
    n, t0 = win.n, win.t0
    t = t0 + np.arange(n, dtype=np.int64) * MS_M
    idx = ((g["event_ts"].to_numpy() - t0) // MS_M).astype(np.int64)
    keep = (idx >= 0) & (idx < n)
    idx = idx[keep]

    def arr(c):
        a = np.full(n, np.nan)
        v = g[c].cast(pl.Float64).to_numpy()[keep]
        a[idx] = np.where(np.isfinite(v), v, np.nan)
        return a

    mid, cov, span = arr("mid"), arr("book_cov"), arr("book_span_bps")
    d25 = arr("depth_bid_25") + arr("depth_ask_25")
    d100 = arr("depth_bid_100") + arr("depth_ask_100")
    sp, obi = arr("spread_bps"), arr("obi_l1")
    present = np.zeros(n, bool)
    present[idx] = True
    good = present & (cov >= cfg.cov)
    d = np.where(good & (d25 > 0), d25, np.nan)
    R10, D0, tr = refill(d, 10, cfg)
    S = Sym(sym, t)
    S.M["R10"] = R10
    for h in (2, 5, 30):
        S.M[f"R{h}"] = refill(d, h, cfg)[0]
    # spread refill: widening peak in 0 .. +2 above S0 / drop, share of the excess gone by +10
    s = np.where(good & (sp > 0), sp, np.nan)
    S0 = pre_median(s, cfg)
    pk = np.maximum(np.maximum(s, shift(s, -1)), shift(s, -2))
    with np.errstate(invalid="ignore", divide="ignore"):
        es = np.isfinite(S0) & np.isfinite(pk) & (pk > S0 / cfg.drop)
        s10 = shift(s, -10)
        S.M["RS10"] = np.where(es & np.isfinite(s10), np.clip((pk - s10) / (pk - S0), 0.0, cfg.cap), np.nan)
    d1 = np.where(good & (span >= 100) & (d100 > 0), d100, np.nan)
    S.M["R100"] = refill(d1, 10, cfg)[0]
    a = np.where(good, np.abs(obi), np.nan)
    A0 = pre_median(a, cfg)
    with np.errstate(invalid="ignore"):
        S.M["O10"] = np.where(np.isfinite(R10), shift(a, -10) - A0, np.nan)   # on depth holes only
    # permanence
    with np.errstate(invalid="ignore", divide="ignore"):
        lm = np.where(mid > 0, np.log(mid), np.nan)
    m1 = lm - shift(lm, 1)
    m60 = shift(lm, -59) - shift(lm, 1)
    S.M["mm"], S.M["m2"] = m1 * m60, m1 * m1
    if btc_lm is not None and sym != "BTCUSDT":
        b1 = btc_lm - shift(btc_lm, 1)
        b60 = shift(btc_lm, -59) - shift(btc_lm, 1)
        h1, h60 = m1 - b1, m60 - b60
        S.M["mmh"], S.M["m2h"] = h1 * h60, h1 * h1
    else:
        S.M["mmh"], S.M["m2h"] = np.full(n, np.nan), np.full(n, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(np.isfinite(m1) & (m1 != 0) & np.isfinite(m60), m60 / m1, np.nan)
    fr = np.isfinite(ratio)
    if fr.sum() > 100:
        lo, hi = np.quantile(ratio[fr], [0.01, 0.99])
        ratio = np.where(fr & (ratio >= lo) & (ratio <= hi), ratio, np.nan)
    S.M["ratio"] = ratio
    absr = np.abs(m1)
    S.M["absr"] = absr
    S.M["absr_R"] = np.where(np.isfinite(R10), absr, np.nan)
    # liquidations on the grid
    liq = np.zeros(n)
    ln = np.zeros(n, np.int64)
    ll = np.zeros(n)
    ls = np.zeros(n)
    if lq is not None and lq.height:
        li = ((lq["minute"].to_numpy() - t0) // MS_M).astype(np.int64)
        k = (li >= 0) & (li < n)
        li = li[k]
        liq[li] = lq["liq"].to_numpy()[k]
        ln[li] = lq["liq_n"].to_numpy()[k]
        ll[li] = lq["liq_long"].fill_null(0.0).to_numpy()[k]
        ls[li] = lq["liq_short"].fill_null(0.0).to_numpy()[k]
    l0 = max(int((l0_ms - t0) // MS_M), 0)
    inr = (t >= ms(win.ev_lo)) & (t < ms(win.ev_hi))
    cand = np.flatnonzero((liq > 0) & inr)
    thr = thresholds(liq, cand, l0, cfg)
    with np.errstate(invalid="ignore"):
        hit = np.isfinite(thr) & (liq[cand] > thr) & (ln[cand] >= cfg.min_n)
    raw = cand[hit]
    ev = decluster(raw, cfg.decl)
    cs = np.r_[0, np.cumsum(liq > 0)]
    i = np.arange(n)
    lo_i, hi_i = np.clip(i - cfg.noliq, 0, n), np.clip(i + cfg.noliq + 1, 0, n)
    quiet = ((cs[hi_i] - cs[lo_i]) == 0) & (i - cfg.noliq >= l0)
    # cells
    how = time_cell(t, cfg.tod)
    rb = qbins(absr, inr, cfg.rbin)
    db = qbins(D0, inr, cfg.dbin)
    cell = np.where((rb >= 0) & (db >= 0), how * 1000 + rb * 20 + db, -1)
    isev = np.zeros(n, bool)
    isev[ev] = True
    S.cell, S.rbin, S.inrange = cell, rb, inr
    S.cand = inr & quiet & (cell >= 0) & ~isev
    S.ev = ev[cell[ev] >= 0]
    S.side = np.where(ll[S.ev] >= ls[S.ev], "long", "short")
    S.info = {"liq": liq, "liq_n": ln, "thr_hit": len(raw), "n_ev_raw": len(ev), "D0": D0, "trough": tr, "span": span,
              "present": present, "good": good, "thr": dict(zip(cand.tolist(), thr.tolist()))}
    return S


# ====================================================================== per-metric cell machinery
def valid_of(S: Sym, name: str) -> np.ndarray:
    if name in P_PAIRS:
        a, b = P_PAIRS[name]
        return np.isfinite(S.M[a]) & np.isfinite(S.M[b])
    return np.isfinite(S.M[name])


def cell_sums(S: Sym, name: str) -> tuple[np.ndarray, list[np.ndarray]]:
    """Per cell: count of eligible control minutes and the sums of the metric's component(s)."""
    v = S.cand & valid_of(S, name)
    c = S.cell[v]
    L = int(S.cell.max()) + 1 if S.cell.max() >= 0 else 1
    C = np.bincount(c, minlength=L).astype(float)
    comps = P_PAIRS[name] if name in P_PAIRS else (name,)
    return C, [np.bincount(c, weights=S.M[k][v], minlength=L) for k in comps]


def event_rows(S: Sym, win: Window) -> pl.DataFrame:
    ev = S.ev
    if len(ev) == 0:
        return pl.DataFrame()
    t = S.t[ev]
    part = np.full(len(ev), "", dtype=object)
    for nm, lo, hi in win.parts:
        part[(t >= ms(lo)) & (t < ms(hi))] = nm
    cols = {"symbol": [S.sym] * len(ev), "t": t, "part": part.astype(str), "day": (t // MS_D).astype(np.int64),
            "side": S.side, "liq": S.info["liq"][ev], "liq_n": S.info["liq_n"][ev],
            "thr": np.array([S.info["thr"][int(i)] for i in ev]), "absr": S.M["absr"][ev], "rbin": S.rbin[ev],
            "cell": S.cell[ev], "span": S.info["span"][ev],
            "hole": np.isfinite(S.info["trough"][ev]) & np.isfinite(S.info["D0"][ev])
            & (S.info["trough"][ev] < 0.9 * S.info["D0"][ev])}
    for name in (*R_METRICS, "absr", "absr_R", "ratio", *P_PAIRS):
        C, sums = cell_sums(S, name)
        ce = S.cell[ev]
        nc = C[ce]
        ok = valid_of(S, name)[ev] & (nc > 0)
        cols[f"{name}_nc"] = nc
        cols[f"{name}_v"] = valid_of(S, name)[ev]
        comps = P_PAIRS[name] if name in P_PAIRS else (name,)
        for k, sm in zip(comps, sums):
            cols[f"{k}_e"] = np.where(ok, S.M[k][ev], np.nan)
            with np.errstate(invalid="ignore", divide="ignore"):
                cols[f"{k}_c"] = np.where(ok, sm[ce] / np.maximum(nc, 1), np.nan)
    return pl.DataFrame(cols)


# ====================================================================== statistics
def delta_R(df: pl.DataFrame, name: str) -> tuple[float, int]:
    if df.height == 0:
        return float("nan"), 0
    e, c = df[f"{name}_e"].to_numpy(), df[f"{name}_c"].to_numpy()
    ok = np.isfinite(e) & np.isfinite(c)
    return (float(np.mean(e[ok] - c[ok])) if ok.any() else float("nan")), int(ok.sum())


def delta_P(df: pl.DataFrame, name: str = "P") -> tuple[float, int]:
    if df.height == 0:
        return float("nan"), 0
    a, b = P_PAIRS[name]
    ae, be, ac, bc = (df[f"{k}"].to_numpy() for k in (f"{a}_e", f"{b}_e", f"{a}_c", f"{b}_c"))
    ok = np.isfinite(ae) & np.isfinite(be) & np.isfinite(ac) & np.isfinite(bc)
    if ok.sum() < 3 or be[ok].sum() <= 0 or bc[ok].sum() <= 0:
        return float("nan"), int(ok.sum())
    return float(ae[ok].sum() / be[ok].sum() - ac[ok].sum() / bc[ok].sum()), int(ok.sum())


def by_part(df: pl.DataFrame, fn, name: str, parts: tuple) -> dict:
    o = {"pooled": fn(df, name)}
    for nm, _, _ in parts:
        o[nm] = fn(df.filter(pl.col("part") == nm), name)
    return o


# ====================================================================== null worlds (per-symbol sums)
# World sums: R metric -> [sum(x - cm), n]; P pair -> [sum a_p, sum b_p, sum a_c, sum b_c, n]
def _pseudo_vals(S: Sym, name: str, p: np.ndarray, C: np.ndarray, sums: list[np.ndarray]):
    """Values at pseudo-event minutes p and their cell means excluding the pseudo itself (if a control candidate)."""
    vd = valid_of(S, name)
    cp = S.cell[p]
    okc = (cp >= 0) & vd[p]
    cpc = np.where(okc, cp, 0)
    self_c = (S.cand[p] & vd[p]).astype(float)
    den = C[cpc] - self_c
    ok = okc & (den > 0)
    comps = P_PAIRS[name] if name in P_PAIRS else (name,)
    xs, cms = [], []
    for k, sm in zip(comps, sums):
        x = S.M[k][p]
        with np.errstate(invalid="ignore", divide="ignore"):
            cm = (sm[cpc] - np.where(self_c > 0, x, 0.0)) / np.maximum(den, 1)
        xs.append(np.where(ok, x, np.nan))
        cms.append(np.where(ok, cm, np.nan))
    return ok, xs, cms


def _acc(name: str, ok, xs, cms) -> np.ndarray:
    if name in P_PAIRS:
        return np.array([np.nansum(np.where(ok, xs[0], 0)), np.nansum(np.where(ok, xs[1], 0)),
                         np.nansum(np.where(ok, cms[0], 0)), np.nansum(np.where(ok, cms[1], 0)), ok.sum()], float)
    return np.array([np.nansum(np.where(ok, xs[0] - cms[0], 0)), ok.sum()], float)


def worlds_symbol(S: Sym, win: Window, names: tuple, W: dict, rng: np.random.Generator, keep_rows: bool = False):
    """Per family F1 (control-vs-control within the event's cell), F2 (event times shifted 1-7 days, same minute of day),
    F4 (labels redrawn among minutes of the same |r| bin): per-(world, part, metric) sums. keep_rows: F4 world 0 pseudo rows."""
    ev = S.ev
    npart = len(win.parts)
    t = S.t[ev]
    pidx = np.full(len(ev), -1)
    for j, (_, lo, hi) in enumerate(win.parts):
        pidx[(t >= ms(lo)) & (t < ms(hi))] = j
    out = {}
    rows = []
    n = len(S.t)
    for name in names:
        C, sums = cell_sums(S, name)
        k = 5 if name in P_PAIRS else 2
        vd = valid_of(S, name)
        # F1 pools: eligible candidates sorted by cell
        cidx = np.flatnonzero(S.cand & vd)
        o = np.argsort(S.cell[cidx], kind="stable")
        cs_sorted = S.cell[cidx][o]
        ce = S.cell[ev]
        starts = np.searchsorted(cs_sorted, ce, "left")
        cnts = C[ce] if len(ev) else np.zeros(0)
        # F4 pools by rbin: every in-range minute with a cell and a valid metric
        pool = np.flatnonzero(S.inrange & (S.cell >= 0) & vd)
        po = np.argsort(S.rbin[pool], kind="stable")
        pr_sorted = S.rbin[pool][po]
        rb = S.rbin[ev]
        ps = np.searchsorted(pr_sorted, rb, "left")
        pc = np.searchsorted(pr_sorted, rb, "right") - ps
        for fam in ("F1", "F2", "F4"):
            acc = np.zeros((W[fam], npart, k))
            for w in range(W[fam]):
                if len(ev) == 0:
                    break
                if fam == "F1":
                    can = cnts >= 2
                    p = cidx[o[np.minimum(starts + np.floor(rng.random(len(ev)) * cnts).astype(np.int64),
                                          len(cidx) - 1)]] if len(cidx) else np.zeros(len(ev), np.int64)
                elif fam == "F2":
                    kd = rng.integers(1, 8, len(ev)) * 1440
                    sg = np.where(rng.random(len(ev)) < 0.5, -1, 1)
                    p = ev + sg * kd
                    bad = (p < 0) | (p >= n) | ~S.inrange[np.clip(p, 0, n - 1)]
                    p = np.where(bad, ev - sg * kd, p)
                    can = (p >= 0) & (p < n)
                    can &= S.inrange[np.clip(p, 0, n - 1)]
                    p = np.clip(p, 0, n - 1)
                else:
                    can = pc > 0
                    p = pool[po[np.minimum(ps + np.floor(rng.random(len(ev)) * pc).astype(np.int64),
                                           len(pool) - 1)]] if len(pool) else np.zeros(len(ev), np.int64)
                ok, xs, cms = _pseudo_vals(S, name, p, C, sums)
                ok &= can
                for j in range(npart):
                    m = ok & (pidx == j)
                    acc[w, j] = _acc(name, m, xs, cms)
                if keep_rows and fam == "F4" and w == 0:
                    rows.append(pl.DataFrame({"symbol": [S.sym] * len(ev), "day": (t // MS_D).astype(np.int64),
                                              "part": [win.parts[j][0] if j >= 0 else "" for j in pidx], "metric": name,
                                              "ok": ok, "x0": xs[0], "c0": cms[0],
                                              "x1": xs[1] if len(xs) > 1 else np.full(len(ev), np.nan),
                                              "c1": cms[1] if len(cms) > 1 else np.full(len(ev), np.nan)}))
            out[(name, fam)] = acc
    return out, (pl.concat(rows) if rows else None)


def stat_from_sums(name: str, s: np.ndarray) -> np.ndarray:
    """s[..., k] -> statistic (R: mean diff; P: slope difference)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        if name in P_PAIRS:
            return s[..., 0] / s[..., 1] - s[..., 2] / s[..., 3]
        return s[..., 0] / s[..., 1]


def cluster_boot(df: pl.DataFrame, name: str, B: int, rng: np.random.Generator) -> np.ndarray:
    """Symbol-day block bootstrap of the event-level statistic, centred at the full-sample value."""
    if name in P_PAIRS:
        a, b = P_PAIRS[name]
        cols = [f"{a}_e", f"{b}_e", f"{a}_c", f"{b}_c"]
    else:
        cols = [f"{name}_e", f"{name}_c"]
    d = df.select("symbol", "day", *cols).drop_nans().drop_nulls()
    if d.height < 5:
        return np.full(B, np.nan)
    if name in P_PAIRS:
        g = d.group_by("symbol", "day").agg(*[pl.col(c).sum() for c in cols], pl.len().alias("n"))
        M = g.select(cols).to_numpy()
    else:
        g = d.group_by("symbol", "day").agg((pl.col(cols[0]) - pl.col(cols[1])).sum().alias("s"), pl.len().alias("n"))
        M = g.select("s", "n").to_numpy().astype(float)
    full = stat_from_sums(name, M.sum(0))
    K = M.shape[0]
    out = np.empty(B)
    for b in range(B):
        w = np.bincount(rng.integers(0, K, K), minlength=K).astype(float)
        out[b] = stat_from_sums(name, w @ M)
    return out - full


def lines(fams: dict) -> dict:
    """Widest centred q025 / q975 over the families (each family centred at its own mean)."""
    o = {}
    for f, x in fams.items():
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        if len(x) < 20:
            o[f] = None
            continue
        c = x - x.mean()
        o[f] = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "lo": float(np.quantile(c, 0.025)),
                "hi": float(np.quantile(c, 0.975)), "n": int(len(x))}
    ok = [v for v in o.values() if v is not None]
    return {"families": o, "lo": min(v["lo"] for v in ok) if ok else None, "hi": max(v["hi"] for v in ok) if ok else None}


def verdict(pooled: float, parts: list[float], lo: float, hi: float, sign: int) -> str:
    """sign +1 (BOOKRES: H1 above hi and every part > 0); -1 (PERMIMP: below lo and every part < 0)."""
    if not np.isfinite(pooled) or lo is None or hi is None:
        return "inconclusive"
    if sign > 0:
        if pooled > hi and all(np.isfinite(p) and p > 0 for p in parts):
            return "supports"
        return "contradicts" if pooled < lo else "inconclusive"
    if pooled < lo and all(np.isfinite(p) and p < 0 for p in parts):
        return "supports"
    return "contradicts" if pooled > hi else "inconclusive"


# ====================================================================== driver
def l0_of(liqm: pl.DataFrame, win: Window) -> int:
    if win.liq_lo is not None:
        return ms(win.liq_lo)
    return int(liqm["minute"].min())


def btc_logmid(win: Window) -> np.ndarray:
    g = read_flow(["BTCUSDT"], win)
    n, t0 = win.n, win.t0
    a = np.full(n, np.nan)
    idx = ((g["event_ts"].to_numpy() - t0) // MS_M).astype(np.int64)
    k = (idx >= 0) & (idx < n)
    v = g["mid"].cast(pl.Float64).to_numpy()[k]
    with np.errstate(invalid="ignore", divide="ignore"):
        a[idx[k]] = np.where(v > 0, np.log(v), np.nan)
    return a


def process(win: Window, cfg: Cfg, names=("R10", "P"), W=None, batch: int = 16, syms: list[str] | None = None,
            keep_rows: bool = False, on_symbol=None, log=print):
    """Stream symbol batches: event rows, null-world sums (if W), per-symbol coverage; on_symbol(S) hook for counts."""
    liqm = read_liq(win)
    l0 = l0_of(liqm, win)
    fsyms = flow_symbols(win) if syms is None else syms
    lsyms = set(liqm["symbol"].unique().to_list())
    use = [s for s in fsyms if s in lsyms]
    btc = btc_logmid(win)
    rows, cov, wrows = [], [], []
    wsum: dict = {}
    for bi in range(0, len(use), batch):
        bs = use[bi:bi + batch]
        fl = read_flow(bs, win)
        for s in bs:
            g = fl.filter(pl.col("symbol") == s)
            if g.height == 0:
                continue
            S = build_symbol(s, g, liqm.filter(pl.col("symbol") == s), win, cfg, l0, btc)
            er = event_rows(S, win)
            if er.height:
                rows.append(er)
            inr = S.inrange
            for nm, lo, hi in win.parts:
                m = (S.t >= ms(lo)) & (S.t < ms(hi))
                cov.append({"symbol": s, "part": nm, "minutes": int(m.sum()), "present": int((S.info["present"] & m).sum()),
                            "good": int((S.info["good"] & m).sum()), "n_ev": int(((S.t[S.ev] >= ms(lo)) & (S.t[S.ev] < ms(hi))).sum())})
            if on_symbol is not None:
                on_symbol(S)
            if W:
                rng = np.random.default_rng([SEED, use.index(s)])
                o, wr = worlds_symbol(S, win, names, W, rng, keep_rows)
                for key, a in o.items():
                    wsum[key] = wsum.get(key, 0) + a
                if wr is not None:
                    wrows.append(wr)
            del S, inr
        del fl
        log(f"batch {bi // batch + 1}/{(len(use) + batch - 1) // batch} done")
    ev = pl.concat(rows, how="vertical_relaxed") if rows else pl.DataFrame()
    return {"events": ev, "cov": pl.DataFrame(cov), "worlds": wsum,
            "wrows": pl.concat(wrows, how="vertical_relaxed") if wrows else None,
            "n_flow_syms": len(fsyms), "n_liq_syms": len(lsyms), "n_used": len(use), "l0_ms": l0,
            "liq_rows": int(liqm["liq_n"].sum())}
