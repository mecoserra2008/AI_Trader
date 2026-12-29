"""TRENDCOST shared pieces (IDEATION-11 2026-12-29k programme 6, charter v3): constants, guarded writes, the pure statistics
(TOST on cluster bootstraps, the per-trade funding forecast and its flat comparator, the Diebold-Mariano style MAE
comparison), power helpers and the captured appends to the shared research files.

Ids: D-TRENDCOST-0 (premise outputs of D-TRENDCOST-P), AUD-LATCOST (primary), OSA-ERFUND-FC (secondary) and the IP-1
later reads registered with the block.

Measurement only. Inputs are read-only: PKTAUD's frozen WS16 stream trades (data/research/pktaud/er_trades.parquet),
V1CCOST's frozen per-trade funding (data/research/v1ccost/er_fund.parquet, rebuilt in the premise), the Bybit lake (bars
last 1h, funding, flow_1m) through Lake.read_asof at a fixed read time, RELX's stored Binance USDT-M 1m klines
(data/research/relx/binance_klines_1m, the named sub-hour proxy) and the session journal data/sessions (timestamps only).
Derived data go to data/research/trendcost/ (guarded). Nothing is downloaded or deleted. config/, crates/, the engine,
trend_sleeves, desk loops, janrep and the pinned functions are imported at most, never edited.

Principle 1: no LLM decision is evaluated. The programme measures what the deterministic stream R leaves out (the entry
lag of the trend sleeves) and the form of a funding term the user may add to E[R].
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "trendcost"
CAP = OUT / "append"
PKT = ROOT / "data" / "research" / "pktaud"
V1C = ROOT / "data" / "research" / "v1ccost"
I11 = ROOT / "data" / "research" / "ideation11"
KL = ROOT / "data" / "research" / "relx" / "binance_klines_1m"
SESS_DIR = ROOT / "data" / "sessions"
VERSION = "trendcost.v1"
PROGRAMME = "TRENDCOST"
SEED = 20261230
N_BOOT = 2000
MIN = 60_000
H1 = 3_600_000
H4 = 4 * H1
DAY = 86_400_000
WEEK = 7 * DAY

AS_OF = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)          # PKTAUD's walk time and V1CCOST's lake read time
CUT = datetime(2026, 7, 1, tzinfo=UTC)                     # research.knowledge_cutoff
IS_START = datetime(2021, 7, 1, tzinfo=UTC)                # AUD-LATCOST llm_in_sample 2021-07 .. 2026-06 (IDEATION-11 6.9)

# ---- AUD-LATCOST (IDEATION-11 section 6.9; round 6 kept; posting times corrected by COSTSESS's premise)
STOP_K = 4.0                     # trend_sleeves.walk's default stop_k_ (stop = close x exp(-side 4 sigma_4h)), so sigma = |ln(stop / entry)| / 4
LAG_PRIMARY = 13                 # minutes: the median hand-over (submitted.json decided_at) 13.2 min after the 4h close, floored to the minute grid
LAG_ARMS = (9, 24, 38, 90)       # as_of median 9.2; decided_at p90 23.6; the round-6 '38-90' offsets (continuity)
LAG_PAPER = 60                   # the paper book: intents fill at the next 1h open (exec_intents.rs effective_ts) = close + 60 min
TOST_R = 0.02                    # registered equivalence bound in R (the E[R] materiality the ideation names; about 0.084 sigma_4h and 12 bp at the median trade)
TOST_SIGMA = 0.02                # arm: round 6's literal bound in sigma_4h units (about 0.005 R and 3 bp at the median trade; the premise found 1 R = 4.19 sigma_4h)
ALPHA = 0.05

# ---- OSA-ERFUND-FC (IDEATION-11 section 6.12)
FC_DAYS = 7                      # the coin's trailing 7-day mean funding rate
HIST_DAYS = 365                  # trailing window of the flat per-side term and of the sleeve's median hold
MIN_HIST = 30                    # closed trades needed in the trailing window (else the trade has no forecast; counted)
MAT_RATIO = 0.10                 # MAE(flat) - MAE(forecast) >= 10 % of MAE(flat)
HUBER_DELTA = 0.05               # R (arm); V1CCOST: 18-23 % of trades have |F_R| > 0.05 R
BASE_RATE_8H = 0.0001            # Bybit's fixed interest leg, 0.01 % per 8 h, interval-scaled (D-FUND-BASE)
BLOCK_WEEKS = 4.0                # stationary bootstrap of entry weeks, as AUD-ER-FUND
C_RT = (2.0 + 1.3 + 5.5 + 2.0) / 1e4   # net_r's round trip (peg entry), as v1ccost.common.C_RT

FAMILY = {"D-TRENDCOST-0": "OTHER", "AUD-LATCOST": "execution", "OSA-ERFUND-FC": "DESKAUD",
          "AUD-LATCOST-L": "execution", "OSA-ERFUND-FC-L": "DESKAUD"}
PRIMARY = "AUD-LATCOST"
SECONDARIES = ("OSA-ERFUND-FC",)


def universe_l() -> tuple[str, ...]:
    from ai_trader.agent.trend_sleeves import UNIVERSE_L

    return tuple(UNIVERSE_L)


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/trendcost" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/trendcost/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, datetime):
        return x.isoformat()
    return x


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1), encoding="utf-8")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def gate(keys=("all_pass",)) -> dict:
    """RB-1: refuse to run a test before the premise output exists with every gating check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("TRENDCOST: premise.json missing (run the premise step D-TRENDCOST-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    for k in keys:
        if not pr.get(k):
            raise SystemExit(f"TRENDCOST: premise check {k} did not pass (RB-1)")
    return pr


# ============================================================================ AUD-LATCOST primitives (unit-tested)
def sigma_from_stop(entry, stop, k: float = STOP_K) -> np.ndarray:
    """The 4h stop sigma at entry, recovered from walk()'s stop = entry x exp(-side k sigma)."""
    return np.abs(np.log(np.asarray(stop, float) / np.asarray(entry, float))) / k


def lag_move(side, p0, p1, sigma) -> np.ndarray:
    """Signed log move from the close to the entry time in the signal's direction, in sigma_4h units (> 0 = the price ran
    away from the signal's side, so a late entry is dearer)."""
    return np.asarray(side, float) * np.log(np.asarray(p1, float) / np.asarray(p0, float)) / np.asarray(sigma, float)


def lag_move_r(side, entry, stop, p1, c_rt: float = C_RT) -> np.ndarray:
    """The same move in R: side x (p1 - entry) / (|entry - stop| + entry x c_rt), net_r's own denominator (the change in a
    trade's net R if it entered at p1 with the same stop distance)."""
    e = np.asarray(entry, float)
    return np.asarray(side, float) * (np.asarray(p1, float) - e) / (np.abs(e - np.asarray(stop, float)) + e * c_rt)


def cluster_boot_means(y, g, reps: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Means of y under a cluster bootstrap over groups g (clusters drawn with replacement; mean = sum / count)."""
    y = np.asarray(y, float)
    g = np.asarray(g)
    if len(y) == 0:
        return np.full(reps, np.nan)
    keys, inv = np.unique(g, return_inverse=True)
    G = len(keys)
    s = np.bincount(inv, weights=y, minlength=G)
    n = np.bincount(inv, minlength=G).astype(float)
    rng = np.random.default_rng(seed)
    out = np.empty(reps)
    for b in range(reps):
        k = np.bincount(rng.integers(0, G, G), minlength=G)
        out[b] = (k @ s) / max(k @ n, 1.0)
    return out


def cr1_mean(y, g) -> dict:
    """Mean with a one-way cluster-robust (CR1) SE and df = G - 1."""
    y = np.asarray(y, float)
    g = np.asarray(g)
    n = len(y)
    if n == 0:
        return {"n": 0, "G": 0, "mean": None, "se": None, "df": 0}
    m = float(y.mean())
    keys, inv = np.unique(g, return_inverse=True)
    G = len(keys)
    e = np.bincount(inv, weights=y - m, minlength=G)
    v = (e @ e) / n**2 * (G / max(G - 1, 1))
    return {"n": n, "G": G, "mean": m, "se": float(math.sqrt(v)), "df": G - 1}


def t_sf(t: float, df: int) -> float:
    from scipy.stats import t as tdist

    return float(tdist.sf(t, max(df, 1)))


def tost(y, g, bound: float, reps: int = N_BOOT, seed: int = SEED) -> dict:
    """Two one-sided tests of |mean| < bound on a day-cluster bootstrap of the mean (floor 1 / (B + 1)), with the CR1
    analytic companion t(G - 1). pass = both one-sided p < 0.05 (TOST p = the larger); contra = the mean is beyond the
    bound on one side at 5 % (p of 'mean < bound' or of 'mean > -bound' below 0.05)."""
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    y, g = y[ok], np.asarray(g)[ok]
    if len(y) < 2:
        return {"n": int(len(y)), "pass": False, "contra": False, "p_tost": None, "p_tost_analytic": None}
    d = cluster_boot_means(y, g, reps, seed)
    B = len(d)
    c = cr1_mean(y, g)
    m, se, df = c["mean"], c["se"], c["df"]
    p_lo = float((1 + np.sum(d <= -bound)) / (1 + B))      # H1: mean > -bound
    p_hi = float((1 + np.sum(d >= bound)) / (1 + B))       # H1: mean < bound
    c_hi = float((1 + np.sum(d <= bound)) / (1 + B))       # H1: mean > bound (contradiction, positive side)
    c_lo = float((1 + np.sum(d >= -bound)) / (1 + B))      # H1: mean < -bound (contradiction, negative side)
    if se and se > 0:
        a_lo, a_hi = t_sf((m + bound) / se, df), t_sf((bound - m) / se, df)
        a_chi, a_clo = t_sf((m - bound) / se, df), t_sf((-bound - m) / se, df)
    else:
        a_lo = a_hi = 0.0 if abs(m) < bound else 1.0
        a_chi = a_clo = 1.0
    return {"n": int(len(y)), "G": c["G"], "mean": m, "se_cr1": se, "boot_sd": float(np.std(d, ddof=1)),
            "lo90": float(np.percentile(d, 5)), "hi90": float(np.percentile(d, 95)), "bound": bound,
            "p_lo": p_lo, "p_hi": p_hi, "p_tost": max(p_lo, p_hi), "p_lo_analytic": a_lo, "p_hi_analytic": a_hi,
            "p_tost_analytic": max(a_lo, a_hi), "p_contra": min(c_hi, c_lo), "p_contra_analytic": min(a_chi, a_clo),
            "pass": bool(max(p_lo, p_hi) < ALPHA), "contra": bool(min(c_hi, c_lo) < ALPHA)}


def power_tost(se: float, true: float = 0.0, bound: float = TOST_SIGMA, alpha: float = ALPHA) -> float:
    """P(TOST passes) with mean_hat ~ N(true, se): P(-bound + z se < mean_hat < bound - z se)."""
    from scipy.stats import norm

    if not se or se <= 0:
        return float("nan")
    z = norm.isf(alpha)
    lo, hi = -bound + z * se, bound - z * se
    if hi <= lo:
        return 0.0
    return float(norm.cdf((hi - true) / se) - norm.cdf((lo - true) / se))


# ============================================================================ OSA-ERFUND-FC primitives (unit-tested)
def trailing_mean_rate(settle_ms: np.ndarray, rates: np.ndarray, t_ms: int, days: int = FC_DAYS) -> tuple[float, int]:
    """Mean of the settled rates in (t - days, t] (sorted settlement times; known at their settlement). (nan, 0) if none."""
    a = int(np.searchsorted(settle_ms, int(t_ms) - days * DAY, "right"))
    b = int(np.searchsorted(settle_ms, int(t_ms), "right"))
    if b <= a:
        return float("nan"), 0
    return float(np.mean(rates[a:b])), b - a


def interval_at(settle_ms: np.ndarray, t_ms: int) -> float:
    """Funding interval (hours) in force at t: the gap between the last two settlements at or before t (nan if < 2)."""
    b = int(np.searchsorted(settle_ms, int(t_ms), "right"))
    if b < 2:
        return float("nan")
    return float((settle_ms[b - 1] - settle_ms[b - 2]) / H1)


def trailing_stat(exit_ms: np.ndarray, vals: np.ndarray, t_ms: int, days: int = HIST_DAYS, how: str = "mean",
                  min_n: int = MIN_HIST) -> tuple[float, int]:
    """Mean (or median) of vals over trades whose exit (when the value became known) lies in (t - days, t]; nan if fewer
    than min_n. exit_ms need not be sorted."""
    e = np.asarray(exit_ms, np.int64)
    m = (e > int(t_ms) - days * DAY) & (e <= int(t_ms))
    n = int(m.sum())
    if n < min_n:
        return float("nan"), n
    v = np.asarray(vals, float)[m]
    return (float(np.median(v)) if how == "median" else float(np.mean(v))), n


def forecast_r(side: int, rbar: float, hold_h: float, interval_h: float, entry: float, stop: float, c_rt: float = C_RT) -> float:
    """Per-trade funding forecast in R known at entry: side x trailing mean rate x expected settlements over the sleeve's
    median hold (hold / interval) x entry / (|entry - stop| + entry x c_rt) (F_R at a constant price)."""
    if not (np.isfinite(rbar) and np.isfinite(hold_h) and np.isfinite(interval_h) and interval_h > 0):
        return float("nan")
    den = abs(entry - stop) + entry * c_rt
    return float(side * rbar * (hold_h / interval_h) * entry / den)


def huber(e, delta: float = HUBER_DELTA) -> np.ndarray:
    a = np.abs(np.asarray(e, float))
    return np.where(a <= delta, 0.5 * a**2, delta * (a - 0.5 * delta))


def stationary_boot_ratio(num_s, den_s, reps: int = N_BOOT, mean_block: float = BLOCK_WEEKS, seed: int = SEED) -> np.ndarray:
    """Politis-Romano stationary bootstrap over ordered clusters (weeks, empties included): each draw's ratio = sum of drawn
    numerator sums / sum of drawn denominator sums (a ratio of means over the same trades)."""
    s = np.asarray(num_s, float)
    n = np.asarray(den_s, float)
    W = len(s)
    if W == 0:
        return np.full(reps, np.nan)
    rng = np.random.default_rng(seed)
    p = 1.0 / max(mean_block, 1.0)
    idx = rng.integers(0, W, reps)
    S, N = s[idx].copy(), n[idx].copy()
    for _ in range(1, W):
        new = rng.random(reps) < p
        idx = np.where(new, rng.integers(0, W, reps), (idx + 1) % W)
        S += s[idx]
        N += n[idx]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(N != 0, S / N, np.nan)


def week_sums(v, week, w0: int | None = None, w1: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    week = np.asarray(week, np.int64)
    v = np.asarray(v, float)
    w0 = int(week.min()) if w0 is None else int(w0)
    w1 = int(week.max()) if w1 is None else int(w1)
    L = w1 - w0 + 1
    return np.arange(w0, w1 + 1), np.bincount(week - w0, weights=v, minlength=L)[:L]


def mae_compare(loss_flat, loss_fc, week, mat: float = MAT_RATIO, reps: int = N_BOOT, seed: int = SEED) -> dict:
    """OSA-ERFUND-FC per segment: d = loss(flat) - loss(forecast) per trade; ratio = mean d / mean loss(flat). Stationary
    bootstrap of entry weeks (mean block 4, empty weeks kept) of mean d (ratio of sums over trade counts) and of the
    ratio. pass = ratio >= mat and p(mean d <= 0) < 0.05; contra = p(ratio >= mat) < 0.05 (the 95 % upper bound of the
    improvement is below 10 %). Analytic companion (Diebold-Mariano with entry-week CR1 SEs, t(G - 1)): p of mean d > 0 and,
    by the linearisation u = d - mat x loss(flat), p of ratio < mat."""
    lf, lc = np.asarray(loss_flat, float), np.asarray(loss_fc, float)
    week = np.asarray(week, np.int64)
    ok = np.isfinite(lf) & np.isfinite(lc)
    lf, lc, week = lf[ok], lc[ok], week[ok]
    n = len(lf)
    if n < 2:
        return {"n": n, "pass": False, "contra": False}
    d = lf - lc
    ws, sd = week_sums(d, week)
    _, sf = week_sums(lf, week)
    _, cnt = week_sums(np.ones(n), week)
    dm = stationary_boot_ratio(sd, cnt, reps, seed=seed)
    rr = stationary_boot_ratio(sd, sf, reps, seed=seed)          # same seed: the same week draws
    B = len(dm)
    ratio = float(d.mean() / lf.mean()) if lf.mean() != 0 else float("nan")
    p_gt0 = float((1 + np.sum(dm <= 0)) / (1 + B))
    p_lt_mat = float((1 + np.sum(rr >= mat)) / (1 + B))
    c = cr1_mean(d, week)
    u = d - mat * lf
    cu = cr1_mean(u, week)
    a_gt0 = t_sf(c["mean"] / c["se"], c["df"]) if c["se"] else (0.0 if c["mean"] > 0 else 1.0)
    a_lt = t_sf(-cu["mean"] / cu["se"], cu["df"]) if cu["se"] else (0.0 if cu["mean"] < 0 else 1.0)
    return {"n": n, "weeks_calendar": len(ws), "G": c["G"], "mae_flat": float(lf.mean()), "mae_fc": float(lc.mean()), "mean_d": float(d.mean()),
            "ratio": ratio, "ratio_lo95": float(np.nanpercentile(rr, 5)), "ratio_hi95": float(np.nanpercentile(rr, 95)),
            "ratio_boot_sd": float(np.nanstd(rr, ddof=1)), "p_gt0": p_gt0, "p_lt_mat": p_lt_mat, "p_gt0_analytic": a_gt0, "p_lt_mat_analytic": a_lt,
            "se_d_cr1": c["se"], "pass": bool(ratio >= mat and p_gt0 < ALPHA), "contra": bool(p_lt_mat < ALPHA)}


def power_ratio(se: float, true: float = 0.15, mat: float = MAT_RATIO, alpha: float = ALPHA) -> float:
    """P(ratio_hat >= mat and the one-sided test of ratio > 0 rejects) with ratio_hat ~ N(true, se)."""
    from scipy.stats import norm

    if not se or se <= 0:
        return float("nan")
    thr = max(mat, norm.isf(alpha) * se)
    return float(norm.sf((thr - true) / se))


# ============================================================================ multiple testing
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


# ============================================================================ origin's registry (record() patch) and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import subprocess

    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("TRENDCOST",)) -> dict:
    """ai_trader.research.diary.entry, then the bytes it appended are captured (LF) for the commit on origin's blob."""
    from ai_trader.core.time import now
    from ai_trader.research import diary as D

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    with md.open("rb") as f:
        f.seek(s_md)
        b_md = f.read()
    with ix.open("rb") as f:
        f.seek(s_ix)
        b_ix = f.read()
    if b_md.count(b"\n## ") + b_md.startswith(b"## ") != 1 or b_ix.count(b"\n") != 1:
        raise RuntimeError("diary capture picked up another writer's bytes; stop and rebuild by hand")
    _append(f"{md.name}.append", b_md)
    _append("index.jsonl.append", b_ix)
    return row


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "", registry: dict | None = None) -> dict:
    """hypotheses.record with the registry patched in memory to origin's; the exact line it wrote is captured."""
    from ai_trader.research import hypotheses as H

    m = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("tier3a_eligible", False)
    m.setdefault("programme", PROGRAMME)
    m.setdefault("version", VERSION)
    reg = registry if registry is not None else origin_registry()
    old = H.registry
    H.registry = lambda: reg
    try:
        row = H.record(hid, segment, verdict, m, note=note, data=data)
    finally:
        H.registry = old
    _append("results.append", (json.dumps(row, default=float) + "\n").encode("utf-8"))
    return row
