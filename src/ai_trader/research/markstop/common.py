"""MARKSTOP shared pieces: paths, the window, the 25 coins, loaders (1m mark klines, the 3 s last-price extract, lake 1h
last bars, the trend stop sigma), first-crossing search and inference helpers.

Live comparator: config/settings.yaml:16 `stop_trigger_by: MarkPrice` (tp_trigger_by LastPrice, :17), passed as slTriggerBy
by crates/at-exec/src/bybit.rs:105 / :114 / :132 and crates/at-bybit/src/trading.rs:165-175 (set_trading_stop).

Data (read-only):
- data/research/markk/<SYM>.parquet: Bybit 1m mark-price klines (ts = minute open, ms), 2026-11-01 00:00 .. 12-29 11:19 UTC.
- data/archive/flow_3s/ (flow_3s day partitions, sha-verified copies of the lake's 3 s candles, 2026-11-07 .. 12-27):
  extracted once for the 25 coins into data/research/markstop/x3/<day>.parquet (symbol, ms, h, l, c); event_ts = candle open;
  open / high / low are null in candles without trades, close is carried forward through quiet candles.
- lake 1h last bars (Lake.read_asof, as of AS_OF) for sigma_1h and the entry price; the 4h market frame for sigma_4h.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "markstop"
X3 = OUT / "x3"
MARKK = ROOT / "data" / "research" / "markk"
ARCH = ROOT / "data" / "archive" / "flow_3s" / "venue=bybit" / "category=linear"
MSTAPE = ROOT / "data" / "research" / "mstape"
CAP = OUT / "append"
VERSION = "markstop.v1"
SEED = 20261229
B_BOOT = 2000

S3 = 3_000
MIN = 60_000
H1 = 3_600_000
H4 = 4 * H1
DAY = 86_400_000


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def utc(y: int, m: int, d: int, h: int = 0, mi: int = 0) -> datetime:
    return datetime(y, m, d, h, mi, tzinfo=UTC)


def iso(t) -> str | None:
    return None if t is None else datetime.fromtimestamp(int(t) / 1000, UTC).strftime("%Y-%m-%d %H:%M")


AS_OF = utc(2026, 12, 29, 12, 0)              # every lake read is point in time at this instant (rows long final)
DAY0 = utc(2026, 11, 7)                       # first flow_3s archive day
END3 = utc(2026, 12, 28)                      # archive ends with 2026-12-27
MARK0 = utc(2026, 11, 1)                      # first markk minute
MARK_END = utc(2026, 12, 29, 11, 20)          # markk's last minute (11:19) closes here
SPLIT = utc(2026, 12, 1)                      # Part A (November) < SPLIT <= Part B (December), by entry / event time
N3 = (ms(END3) - ms(DAY0)) // S3              # 3 s slots on the grid
NM = (ms(MARK_END) - ms(MARK0)) // MIN        # mark minutes on the grid
HZ = 24 * H1                                  # search horizon: 24 h
HZ3 = HZ // S3                                # 28,800 slots
LEVELS3 = 15                                  # sparse-table levels: 2^14 < 28,800 < 2^15
GAP_C = 10                                    # > 10 consecutive missing 3 s rows (30 s) = an outage (COSTAUD's rule)
TRADFI = ("TSLAUSDT", "XAUUSDT")


def coins() -> list[str]:
    return sorted(p.stem for p in MARKK.glob("*USDT.parquet"))


def crypto() -> list[str]:
    return [s for s in coins() if s not in TRADFI]


def cls_of(sym: str) -> str:
    return "tradfi" if sym in TRADFI else "crypto"


def part_of(t_ms) -> np.ndarray:
    t = np.asarray(t_ms, np.int64)
    return np.where(t < ms(SPLIT), "A", "B")


# ============================================================================ io helpers
def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return [jsonable(v) for v in x.tolist()]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return None if not math.isfinite(v) else v
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, datetime):
        return x.isoformat()
    return x


def guard(p: Path) -> Path:
    """Every write stays under data/research/markstop (never the lake, the archive or another programme's files)."""
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents and p != OUT.resolve():
        raise RuntimeError(f"refusing to write outside {OUT}: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1), encoding="utf-8")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


# ============================================================================ loaders
def mark_arrays(sym: str) -> dict[str, np.ndarray]:
    """1m mark OHLC on the minute grid from MARK0 (NaN where a minute is missing)."""
    d = pl.read_parquet(MARKK / f"{sym}.parquet").sort("ts")
    idx = ((d["ts"].to_numpy().astype(np.int64) - ms(MARK0)) // MIN).astype(np.int64)
    ok = (idx >= 0) & (idx < NM)
    out = {}
    for c in ("open", "high", "low", "close"):
        a = np.full(NM, np.nan)
        a[idx[ok]] = d[c].to_numpy().astype(float)[ok]
        out[c] = a
    return out


def x3_frame(sym: str) -> pl.DataFrame:
    fs = sorted(X3.glob("2026-*.parquet"))
    return pl.concat([pl.scan_parquet(f).filter(pl.col("symbol") == sym).select("ms", "h", "l", "c").collect() for f in fs]).sort("ms")


def last_arrays(sym: str) -> dict[str, np.ndarray]:
    """3 s last-price arrays on the slot grid from DAY0: h / l (NaN without trades or rows), c (close, carried forward;
    NaN before the first row), present (a row exists)."""
    d = x3_frame(sym)
    idx = ((d["ms"].to_numpy().astype(np.int64) - ms(DAY0)) // S3).astype(np.int64)
    ok = (idx >= 0) & (idx < N3)
    idx = idx[ok]
    h = np.full(N3, np.nan)
    lo = np.full(N3, np.nan)
    c = np.full(N3, np.nan)
    pres = np.zeros(N3, bool)
    h[idx] = d["h"].to_numpy().astype(float)[ok]
    lo[idx] = d["l"].to_numpy().astype(float)[ok]
    c[idx] = d["c"].to_numpy().astype(float)[ok]
    pres[idx] = True
    c = ffill(c)
    return {"h": h, "l": lo, "c": c, "present": pres}


def ffill(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, float)
    ok = np.isfinite(a)
    i = np.where(ok, np.arange(len(a)), 0)
    np.maximum.accumulate(i, out=i)
    out = a[i]
    out[: np.argmax(ok) if ok.any() else len(a)] = np.nan
    return out


def minute_last(la: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """1m last-price rollup of the 3 s arrays on the 3 s grid's minutes (minute m covers slots 20m .. 20m + 19): low / high
    of trade prices (NaN without trades), close = carried-forward close at the minute's last slot, first = the close of
    the minute's first slot (the earliest 3 s price in the minute)."""
    n = N3 // 20
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            low = np.nanmin(la["l"][: n * 20].reshape(n, 20), axis=1)
            high = np.nanmax(la["h"][: n * 20].reshape(n, 20), axis=1)
    return {"low": low, "high": high, "close": la["c"][19: n * 20: 20], "first": la["c"][0: n * 20: 20]}


def lake_last_1h(symbols: list[str], start: datetime) -> pl.DataFrame:
    from ai_trader.research.readaud import common as RC

    return RC.lake_bars("last", symbols, start, as_of=AS_OF)


def sigma1h_at(bars: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(close_time_ms, close, sigma_1h) per 1h bar: sigma_1h = sd of the previous 168 hourly last log returns ending with
    this bar (>= 120 finite), readaud.mark's / H-MEC-WICK's definition, on the hourly grid (missing hours stay NaN)."""
    from numpy.lib.stride_tricks import sliding_window_view as swv

    t = bars["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    lo_t = int(t.min())
    n = int((t.max() - lo_t) // H1) + 1
    idx = ((t - lo_t) // H1).astype(int)
    cl = np.full(n, np.nan)
    cl[idx] = bars["close"].to_numpy().astype(float)
    r = np.r_[np.nan, np.diff(np.log(cl))]
    sig = np.full(n, np.nan)
    if n >= 168:
        R = swv(r, 168)
        fin = np.isfinite(R)
        cnt = fin.sum(axis=1)
        mu = np.where(fin, R, 0).sum(axis=1) / np.maximum(cnt, 1)
        var = np.where(fin, (R - mu[:, None]) ** 2, 0).sum(axis=1) / np.maximum(cnt - 1, 1)
        sig[167:] = np.where(cnt >= 120, np.sqrt(var), np.nan)
    close_ms = lo_t + np.arange(n, dtype=np.int64) * H1 + H1
    return close_ms, cl, sig


def sigma4h(sym: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(close_ms, close, sigma4) of the 4h market frame at AS_OF: trend_sleeves.stop_sigma_4h (sigma_risk_next, robust_bc),
    the live trend stop's unit (stop = close x exp(-side x 4 x sigma4))."""
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.frame import market_frame

    f4 = market_frame(sym, "4h", AS_OF, funding=False, oi=False)
    return (f4["close_ts"].dt.epoch("ms").to_numpy().astype(np.int64), f4["close"].to_numpy().astype(float), TS.stop_sigma_4h(f4))


# ============================================================================ first crossing
def tables(x_low: np.ndarray, x_high: np.ndarray, levels: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    from ai_trader.research.costaud import common as CC

    lo = np.where(np.isfinite(x_low), x_low, np.inf)
    hi = np.where(np.isfinite(x_high), x_high, -np.inf)
    return CC.sparse_table(lo, levels, "min"), CC.sparse_table(hi, levels, "max")


def first_cross(tmin, tmax, start, level, side, horizon: int) -> np.ndarray:
    """First index j in [start, start + horizon) where the path crosses `level` against the position (long: low <= level;
    short: high >= level); -1 if none."""
    from ai_trader.research.costaud import common as CC

    start = np.asarray(start, np.int64)
    level = np.asarray(level, float)
    side = np.asarray(side)
    out = np.full(len(start), -1, np.int64)
    for sd, tab, below in ((1, tmin, True), (-1, tmax, False)):
        m = side == sd
        if m.any():
            out[m] = CC.first_hit(tab, start[m], level[m], below, horizon)
    return out


def next_gap_start(present: np.ndarray, gap: int = GAP_C) -> np.ndarray:
    from ai_trader.research.costaud import common as CC

    return CC.next_gap_start(present, gap)


# ============================================================================ inference
def cluster_ids(t_ms) -> np.ndarray:
    return (np.asarray(t_ms, np.int64) // DAY).astype(np.int64)


def boot_mean(y, g, B: int = B_BOOT, seed: int = SEED, block: int = 1) -> np.ndarray:
    """Cluster bootstrap of the mean of y over clusters g (integer days). block > 1: moving blocks of `block` consecutive
    days (sensitivity for overlapping 24 h windows)."""
    y = np.asarray(y, float)
    g = np.asarray(g, np.int64)
    days = np.arange(g.min(), g.max() + 1)
    G = len(days)
    ii = g - g.min()
    s = np.bincount(ii, weights=y, minlength=G)
    n = np.bincount(ii, minlength=G).astype(float)
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    nb = int(math.ceil(G / block))
    for b in range(B):
        st = rng.integers(0, G - block + 1, nb)
        pick = (st[:, None] + np.arange(block)[None, :]).ravel()[:G]
        w = np.bincount(pick, minlength=G).astype(float)
        den = w @ n
        out[b] = (w @ s) / den if den > 0 else np.nan
    return out


def cr1_mean(y, g) -> dict:
    """Mean with the CR1 cluster-robust SE (clusters g)."""
    y = np.asarray(y, float)
    g = np.asarray(g)
    n = len(y)
    mu = float(y.mean()) if n else float("nan")
    _, inv = np.unique(g, return_inverse=True)
    G = int(inv.max() + 1) if n else 0
    e = np.bincount(inv, weights=y - mu, minlength=G) if n else np.zeros(0)
    se = math.sqrt(G / (G - 1) * float((e * e).sum())) / n if G > 1 else float("nan")
    return {"n": n, "G": G, "mean": mu, "se": se}


def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def p_gt(draws, thr: float) -> float:
    """Bootstrap p for H1 stat > thr: (1 + #draws <= thr) / (1 + B) (floor 1 / 2001)."""
    d = np.asarray(draws, float)
    d = d[~np.isnan(d)]
    return float((1 + np.sum(d <= thr)) / (1 + len(d)))


def p_lt(draws, thr: float) -> float:
    d = np.asarray(draws, float)
    d = d[~np.isnan(d)]
    return float((1 + np.sum(d >= thr)) / (1 + len(d)))


def mean_test(y, t_ms, mu0: float, h1: str, B: int = B_BOOT, seed: int = SEED) -> dict:
    """Mean of y vs mu0 with the day-cluster bootstrap (registered) and the CR1 analytic companion; h1 'gt' or 'lt'.
    Also reports a 3-day moving-block bootstrap (sensitivity, not the verdict)."""
    y = np.asarray(y, float)
    if len(y) < 30:
        return {"n": int(len(y)), "data_short": True}
    g = cluster_ids(t_ms)
    d = boot_mean(y, g, B, seed)
    d3 = boot_mean(y, g, B, seed + 1, block=3)
    cr = cr1_mean(y, g)
    z = (cr["mean"] - mu0) / cr["se"] if cr["se"] and cr["se"] > 0 else float("nan")
    reg, opp = (p_gt, p_lt) if h1 == "gt" else (p_lt, p_gt)
    zz = z if h1 == "gt" else -z
    return {"n": int(len(y)), "days": cr["G"], "mean": cr["mean"], "mu0": mu0, "h1": h1,
            "lo5": float(np.nanquantile(d, 0.05)), "hi95": float(np.nanquantile(d, 0.95)),
            "p_reg": reg(d, mu0), "p_opp": opp(d, mu0), "se_cr1": cr["se"], "z_cr1": z,
            "p_analytic": norm_sf(zz) if np.isfinite(zz) else None, "p_analytic_opp": norm_sf(-zz) if np.isfinite(zz) else None,
            "p_reg_block3": reg(d3, mu0)}


def holm(p: dict) -> dict:
    items = sorted([(v, k) for k, v in p.items() if v is not None and np.isfinite(v)])
    m = len(items)
    o, run = {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        o[k] = run
    return {k: o.get(k) for k in p}


def sidak(p, n: int):
    if p is None or not np.isfinite(p):
        return None
    return float(1 - (1 - min(max(float(p), 0.0), 1.0)) ** max(int(n), 1))


def two_seg(pass_a: bool, fail_a: bool, pass_b: bool, fail_b: bool) -> tuple[str, str, str]:
    """Part A supports iff it passes, contradicts iff it fails; Part B supports iff A supports and B passes, contradicts
    iff B fails; overall supports iff both, contradicts iff either."""
    va = "supports" if pass_a else "contradicts" if fail_a else "inconclusive"
    vb = "supports" if (va == "supports" and pass_b) else "contradicts" if fail_b else "inconclusive"
    ov = "supports" if va == vb == "supports" else "contradicts" if "contradicts" in (va, vb) else "inconclusive"
    return va, vb, ov


# ============================================================================ shared-file appends (captured, staged as LF)
def _capture(path: Path, s0: int, name: str) -> None:
    with path.open("rb") as f:
        f.seek(s0)
        b = f.read()
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("MARKSTOP",)) -> dict:
    from ai_trader.core.time import now
    from ai_trader.research import diary as D

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    _capture(md, s_md, f"{md.name}.append")
    _capture(ix, s_ix, "index.jsonl.append")
    return row


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    from ai_trader.research import hypotheses as H

    p = ROOT / "research" / "hypotheses_results.jsonl"
    s0 = p.stat().st_size
    m = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("tier3a_eligible", False)
    m.setdefault("run", True)
    m.setdefault("programme", "MARKSTOP")
    m.setdefault("version", VERSION)
    row = H.record(hid, segment, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row
