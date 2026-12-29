"""XVTF shared pieces (IDEATION-9 2026-12-29i section 6 items 8, 14, 19; programme XVTF; charter v3).

Questions (measurement only, replications of two survivors on a new universe):
- REP-WICK-TF-X (primary): are Bybit TradFi-perp last-price wicks local to Bybit, i.e. does the external cTrader quote move
  less than a third as far in the same window? (source survivor H-MEC-WICK; comparator config/settings.yaml:16
  stop_trigger_by MarkPrice.)
- REP-RV4-TF-X: do Bybit TradFi-perp vs cTrader log-basis spikes close within the hour? (source survivor H-RV4 and its
  replication H-REP-RV4-XV.)
- MEC-XT-LEAD: does the external quote lead Bybit's TradFi perps by >= 1 s? Void unless the external quote has a cadence
  of 2 s or finer (launch row, ideation section 8).

Data, read-only. The ideation named data/research/xt/live (cTrader polls "from 11-28"); the premise (D-XVTF-P) found that
directory holds 6 polled quotes, all on Saturday 2026-11-28 with every CFD closed, and no FIX ticks. The only external
quote on disk inside the lake's flow window is the XT pilot's cTrader m1 trendbars (data/research/xt/ctrader_m1_BARS,
BID OHLC + tick count per minute, fetched 2026-11-28 14:39 UTC, covering 2026-11-15 23:00 .. 2026-11-27 ~21:00 UTC). The
launch row's fallback ("the two replications use the minute grid") applies; the Bybit leg is the lake's flow_1m (linear),
read with known_ts <= AS_OF, latest revision per minute. Outputs go to data/research/xvtf/ (guarded). Nothing is
downloaded or deleted; config/, the lake, the engine, crates, desk loops and recorders are never written or started.
SPYUSDT is refused.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.repl2b.common import holm, jsonable, overall, sidak, two_seg  # noqa: F401  (tested helpers)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "xvtf"
XT = ROOT / "data" / "research" / "xt"
M1 = XT / "ctrader_m1_BARS"
LIVE = XT / "live"
FLOW1M = ROOT / "data" / "lake" / "flow_1m" / "venue=bybit" / "category=linear"

MIN = 60_000
H1 = 3_600_000
DAY = 86_400_000
SEED = 20261229
N_BOOT = 2000
VERSION = "xvtf.v1"
REFUSED = frozenset({"SPYUSDT"})


def ms(y: int, m: int, d: int, h: int = 0, mi: int = 0) -> int:
    return int(datetime(y, m, d, h, mi, tzinfo=UTC).timestamp() * 1000)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


AS_OF = ms(2026, 12, 29)                 # every lake read: known_ts <= AS_OF
FLOW_START = ms(2026, 11, 7)             # sigma_1h needs 168 trailing hours of Bybit closes
START = ms(2026, 11, 15, 22)             # the m1 bars start 2026-11-15 23:00 UTC (Sunday open)
END = ms(2026, 11, 28)                   # the m1 bars end 2026-11-27 (fetched 11-28 14:39 UTC)
SPLIT = ms(2026, 11, 22)                 # Part A = week 1 (11-16 .. 11-20), Part B = week 2 (11-23 .. 11-27)
PARTS = ("A", "B")

# Pairs: Bybit TradFi perp -> candidate cTrader truths (same underlying, cash CFD first; futures CFDs roll, OILMM saw
# USOIL.F roll on 11-18). Proxies (SPXLUSDT vs US500: a 3x ETF) and tokens (XAUTUSDT) are excluded. QQQUSDT's truth is
# the same-ETF CFD with the most jointly fresh session minutes (premise count, data.pick_truth); NAS100 / USTEC.F are a
# different instrument (the index), not candidates.
CANDIDATES = {"XAUUSDT": ("XAUUSD",), "XAGUSDT": ("XAGUSD",), "BZUSDT": ("BRENT",), "CLUSDT": ("WTI",),
              "QQQUSDT": ("QQQ-24", "QQQ")}
# CLUSDT is descriptive only in REP-RV4-TF-X: OILMM (research/reports/oilmm_2026-12-10.md) already measured the WTI vs
# CLUSDT minute basis on this exact window (AR(1) half-life 4.3 min), so its closure was seen before registering.
RV4_DESCRIPTIVE_ONLY = frozenset({"CLUSDT"})

# ---- REP-WICK-TF-X
K_WICK = 2.0                             # the spec: Bybit one-minute last-price excursion >= 2 sigma_1h
K_GRID = (2.0, 1.5, 1.0, 0.75, 0.5)      # premise k_rule: the largest K whose unit COUNTS pass both parts' gates (no outcome)
SIG_W, SIG_MIN = 168, 120                # sigma_1h: sd of the previous 168 hourly last log returns (>= 120 finite), H-MEC-WICK's unit
SIG_T0 = FLOW_START - 8 * DAY            # lake 1h LAST bars from here (168 trailing hours before START)
REVERT_MIN = 10                          # reverts >= 50 % within 10 minutes (closes of minutes t .. t + 10)
REVERT_SHARE = 0.5
LOCAL_FRAC = 1.0 / 3.0                   # local iff the cTrader excursion < 1/3 of Bybit's
WICK_BAR = 0.6                           # H0 share <= 0.6
WICK_POINT = 0.7                         # pre-stated point share
MIN_WICKS, MIN_WICK_DAYS = 30, 3         # per part

# ---- REP-RV4-TF-X
RV4_W, RV4_WMIN = 60, 30                 # trailing 60-minute median / MAD of b, >= 30 valid
RV4_K, RV4_MIN_BP = 3.0, 5.0             # spike iff |b - med| >= 3 MAD and >= 5 bp
RV4_HZ = 60                              # closure measured 60 minutes later; events > 60 minutes apart (RV4)
RV4_BAR = 0.5                            # H0 mean closure <= 0.5
RV4_POINT = 0.6                          # pre-stated point
MIN_SPIKES, MIN_SPIKE_DAYS = 30, 3       # per part

# ---- MEC-XT-LEAD
LEAD_MAX_CADENCE_S = 2.0                 # void unless the external quote's cadence is 2 s or finer

PLACEBO_SHIFTS = (1440, -1440)           # pilot: the cTrader series shifted by +/- one day (minutes)


def part_of(t_ms) -> np.ndarray:
    return np.where(np.asarray(t_ms, np.int64) < SPLIT, "A", "B")


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents and p != OUT.resolve():
        raise SystemExit(f"XVTF refuses to write {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def out(name: str) -> Path:
    return guard(OUT / name)


def save(name: str, obj) -> Path:
    p = out(name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def exists(name: str) -> bool:
    return (OUT / name).exists()


def log(*a) -> None:
    print(*a, flush=True)


# ============================================================================ estimators (pure; unit-tested)
def roll_stats(x: np.ndarray, w: int, min_n: int) -> tuple[np.ndarray, np.ndarray]:
    """Trailing mean / sd over x[t-w .. t-1] (NaN ignored); NaN when fewer than min_n valid (untested2.flow3s.roll_stats)."""
    from ai_trader.research.untested2.flow3s import roll_stats as rs

    return rs(np.asarray(x, float), w, min_n)


def hourly_sigma(minute_ms: np.ndarray, close: np.ndarray, t0: int, t1: int) -> tuple[np.ndarray, np.ndarray]:
    """Hourly grid [t0, t1) and sigma_1h per hour H: sd of the 168 hourly log returns ending at hours H-168 .. H-1 (>= 120
    finite). Hourly close = the close of the last minute row inside the hour (NaN if the hour has none); a return needs
    both consecutive hourly closes. Uses data strictly before hour H."""
    hrs = np.arange(t0, t1, H1, dtype=np.int64)
    m = np.asarray(minute_ms, np.int64)
    c = np.asarray(close, float)
    ok = np.isfinite(c) & (c > 0)
    hc = np.full(len(hrs), np.nan)
    if ok.any():
        hi = (m[ok] - t0) // H1
        keep = (hi >= 0) & (hi < len(hrs))
        hi, cc, mm = hi[keep], c[ok][keep], m[ok][keep]
        order = np.lexsort((mm, hi))
        hi, cc = hi[order], cc[order]
        last = np.r_[hi[1:] != hi[:-1], True] if len(hi) else np.array([], bool)
        hc[hi[last]] = cc[last]
    r = np.full(len(hrs), np.nan)
    with np.errstate(all="ignore"):
        r[1:] = np.log(hc[1:] / hc[:-1])
    _, sd = roll_stats(r, SIG_W, SIG_MIN)
    return hrs, sd


def wick_events(t: np.ndarray, hi: np.ndarray, lo: np.ndarray, cl: np.ndarray, ntr: np.ndarray, sig: np.ndarray,
                chi: np.ndarray, clo: np.ndarray, ccl: np.ndarray, cfresh: np.ndarray, k: float = K_WICK) -> list[dict]:
    """REP-WICK-TF-X units on a complete minute grid t (ms, step 1 min; NaN where a leg is missing).

    Bybit side (defines the unit): minute i with trades (ntr > 0, finite hi / lo) and a finite close at i-1 (the reference
    c0); x_up = ln(hi_i / c0), x_dn = ln(c0 / lo_i); x = the larger, dir = its sign. Candidate iff x >= k sigma_1h(i)
    (sig finite > 0) AND some Bybit close c_u, u in [i, i + 10], gives back at least half: dir ln(c_u / c0) <= 0.5 x.
    Candidates closer than 10 minutes after the previous candidate are skipped (Bybit-only dedupe).
    Truth (cTrader BID m1 bars, conservative window): requires cfresh at i-2 .. i+1; y = the cTrader excursion in dir over
    minutes i-1 .. i+1 relative to its close at i-2; local iff y < x / 3. Units without a fresh truth are counted, not used."""
    n = len(t)
    out, last = [], -10**9
    for i in range(1, n):
        if not (ntr[i] > 0 and np.isfinite(hi[i]) and np.isfinite(lo[i]) and np.isfinite(cl[i - 1]) and cl[i - 1] > 0):
            continue
        s = sig[i]
        if not (np.isfinite(s) and s > 0):
            continue
        c0 = cl[i - 1]
        xu, xd = math.log(hi[i] / c0), math.log(c0 / lo[i])
        x, d = (xu, 1.0) if xu >= xd else (xd, -1.0)
        if x < k * s:
            continue
        path = cl[i:min(i + REVERT_MIN + 1, n)]
        path = path[np.isfinite(path) & (path > 0)]
        if not len(path) or np.min(d * np.log(path / c0)) > REVERT_SHARE * x:
            continue
        if i - last <= REVERT_MIN:
            continue
        last = i
        ev = {"t": int(t[i]), "x_bp": 1e4 * x, "sig_bp": 1e4 * s, "k": x / s, "dir": int(d), "truth": False,
              "y_bp": float("nan"), "local": False}
        if i >= 2 and i + 1 < n and bool(np.all(cfresh[i - 2:i + 2])) and ccl[i - 2] > 0:
            ref = ccl[i - 2]
            y = math.log(np.max(chi[i - 1:i + 2]) / ref) if d > 0 else math.log(ref / np.min(clo[i - 1:i + 2]))
            ev.update({"truth": True, "y_bp": 1e4 * y, "local": bool(y < LOCAL_FRAC * x)})
        out.append(ev)
    return out


def trailing_med_mad(b: np.ndarray, w: int = RV4_W, wmin: int = RV4_WMIN) -> tuple[np.ndarray, np.ndarray]:
    """Trailing median and raw MAD of b over b[t-w .. t-1] (NaN ignored); NaN when fewer than wmin valid."""
    b = np.asarray(b, float)
    n = len(b)
    med, mad = np.full(n, np.nan), np.full(n, np.nan)
    if n <= 1:
        return med, mad
    pad = np.r_[np.full(w, np.nan), b]
    win = np.lib.stride_tricks.sliding_window_view(pad, w)[:n]          # row t = b[t-w .. t-1]
    cnt = np.isfinite(win).sum(1)
    ok = cnt >= wmin
    if ok.any():
        with np.errstate(all="ignore"):
            m = np.nanmedian(win[ok], axis=1)
            med[ok] = m
            mad[ok] = np.nanmedian(np.abs(win[ok] - m[:, None]), axis=1)
    return med, mad


def rv4_events(t: np.ndarray, b: np.ndarray, k: float = RV4_K, min_bp: float = RV4_MIN_BP, hz: int = RV4_HZ) -> tuple[list[dict], int]:
    """REP-RV4-TF-X spikes on a complete minute grid; b in bp (NaN where a leg is stale or missing). Flag i iff b_i, med_i
    finite, MAD_i > 0, |b_i - med_i| >= k MAD_i and >= min_bp. As RV4: a flag is accepted iff i - last > hz (last updated
    at every accepted flag); the event needs b_{i+hz} finite (else dropped and counted). R = (b_i - b_{i+hz}) / (b_i - med_i);
    the registered unit value is clip(R, -1, 1)."""
    b = np.asarray(b, float)
    med, mad = trailing_med_mad(b)
    n = len(b)
    with np.errstate(all="ignore"):
        dev = b - med
        flag = np.flatnonzero(np.isfinite(dev) & (mad > 0) & (np.abs(dev) >= k * mad) & (np.abs(dev) >= min_bp))
    out, last, dropped = [], -10**9, 0
    for i in flag:
        if i - last <= hz:
            continue
        last = i
        j = i + hz
        if j >= n or not np.isfinite(b[j]):
            dropped += 1
            continue
        exc = dev[i]
        path = b[i + 1:j + 1]
        best = float(np.nanmax((b[i] - path) / exc)) if np.isfinite(path).any() else float("nan")
        R = float((b[i] - b[j]) / exc)
        out.append({"t": int(t[i]), "exc_bp": float(exc), "mad_bp": float(mad[i]), "R": R, "Rc": float(min(max(R, -1.0), 1.0)),
                    "R_best": best})
    return out, dropped


# ============================================================================ inference helpers
def draw_index(groups: np.ndarray, B: int = N_BOOT, seed: int = SEED):
    """Yields B index arrays: clusters drawn with replacement (all rows of each drawn cluster)."""
    g = np.asarray(groups)
    if len(g) == 0:
        return
    u, inv = np.unique(g, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(inv, minlength=len(u)))]
    rng = np.random.default_rng(seed)
    for _ in range(B):
        pick = rng.integers(len(u), size=len(u))
        yield np.concatenate([order[bounds[k]:bounds[k + 1]] for k in pick])


def boot_mean(x: np.ndarray, groups: np.ndarray, B: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    x = np.asarray(x, float)
    return np.array([float(np.mean(x[i])) for i in draw_index(groups, B, seed)], float)


def q05_q95(draws) -> tuple[float | None, float | None]:
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    if not len(d):
        return None, None
    return float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95))


def p_gt(draws, thr: float) -> float | None:
    """H1 stat > thr: (1 + #draws <= thr) / (1 + B); floors at 1 / (B + 1)."""
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    return float((1 + np.sum(d <= thr)) / (1 + len(d))) if len(d) else None


def p_lt(draws, thr: float) -> float | None:
    """Stat < thr: (1 + #draws >= thr) / (1 + B)."""
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    return float((1 + np.sum(d >= thr)) / (1 + len(d))) if len(d) else None


def cluster_mean_test(x: np.ndarray, groups: np.ndarray, thr: float) -> dict:
    """Analytic companion: mean of x with a cluster-robust SE (CR1 over clusters), t = (mean - thr) / SE, one-sided p of
    mean > thr with t(G - 1); for a 0/1 x the design effect = SE^2 / (p (1 - p) / n)."""
    from scipy.stats import t as tt

    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return {"mean": float(np.mean(x)) if n else None, "se": None, "t": None, "p_gt": None, "p_lt": None, "G": 0, "n": n, "deff": None}
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    G = int(inv.max() + 1)
    m = float(x.mean())
    s = np.bincount(inv, weights=x - m, minlength=G)
    se = math.sqrt((G / max(G - 1, 1)) * float(np.sum(s * s))) / n if G > 1 else float("nan")
    tv = (m - thr) / se if se and np.isfinite(se) and se > 0 else float("nan")
    df = max(G - 1, 1)
    pg = float(tt.sf(tv, df)) if np.isfinite(tv) else None
    pl_ = float(tt.cdf(tv, df)) if np.isfinite(tv) else None
    binv = m * (1 - m) / n if set(np.unique(x)) <= {0.0, 1.0} else float(np.var(x, ddof=1)) / n
    deff = (se * se) / binv if binv > 0 and np.isfinite(se) else None
    return {"mean": m, "se": se, "t": tv, "p_gt": pg, "p_lt": pl_, "G": G, "n": n, "deff": deff}


def share_cell(local: np.ndarray, groups: np.ndarray, days: np.ndarray, seed: int, bar: float = WICK_BAR,
               point: float = WICK_POINT, min_n: int = MIN_WICKS, min_days: int = MIN_WICK_DAYS) -> dict:
    """One part of REP-WICK-TF-X: share of local wicks; cluster bootstrap (B 2,000) lb95 / ub95 (5th / 95th pct), p of
    share > bar, p_contra of share < bar; analytic companion cluster_mean_test. Gate: >= min_n units on >= min_days days.
    Pass iff gate, lb95 > bar and share >= point; fail iff gate and ub95 < bar."""
    x = np.asarray(local, float)
    n, nd = len(x), int(len(np.unique(np.asarray(days)))) if len(x) else 0
    r = {"n": n, "days": nd, "clusters": int(len(np.unique(np.asarray(groups)))) if n else 0,
         "share": float(x.mean()) if n else None, "gate_ok": n >= min_n and nd >= min_days}
    if not r["gate_ok"]:
        r.update({"pass": False, "fail": False, "p": 1.0, "p_contra": 1.0, "p_an": 1.0, "lb95": None, "ub95": None})
        return r
    dr = boot_mean(x, groups, N_BOOT, seed)
    r["lb95"], r["ub95"] = q05_q95(dr)
    r["boot_sd"] = float(np.nanstd(dr))
    r["p"], r["p_contra"] = p_gt(dr, bar), p_lt(dr, bar)
    an = cluster_mean_test(x, groups, bar)
    r["analytic"] = an
    r["p_an"] = an["p_gt"] if an["p_gt"] is not None else 1.0
    r["pass"] = bool(r["lb95"] is not None and r["lb95"] > bar and r["share"] >= point)
    r["fail"] = bool(r["ub95"] is not None and r["ub95"] < bar)
    return r


def mean_cell(x: np.ndarray, groups: np.ndarray, days: np.ndarray, seed: int) -> dict:
    """One part of REP-RV4-TF-X on Rc: same rule with bar 0.5, point 0.6, gate >= 30 spikes on >= 3 days."""
    return share_cell(x, groups, days, seed, RV4_BAR, RV4_POINT, MIN_SPIKES, MIN_SPIKE_DAYS)


# ============================================================================ shared-file appends (captured, staged as LF)
CAP = OUT / "append"


def _capture(path: Path, s0: int, name: str) -> None:
    with path.open("rb") as f:
        f.seek(s0)
        b = f.read()
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("XVTF",)) -> dict:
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
    m.setdefault("programme", "XVTF")
    m.setdefault("version", VERSION)
    row = H.record(hid, segment, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row
