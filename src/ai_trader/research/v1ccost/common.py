"""V1CCOST shared pieces (IDEATION-10 2026-12-29j programme 3, charter v3): constants, guarded writes, the funding
primitives (pure functions, unit-tested), inference helpers and the captured appends to the shared research files.

Ids: D-V1CCOST-0 (premise outputs; D-ER-FUNDSIGN is folded into the premise step D-V1CCOST-P), AUD-ER-FUND (primary),
TRT-TRENDFUND (secondary).

Measurement only. Inputs are read-only: the Bybit lake (funding, bars last / mark / index 1h) through Lake.read_asof,
PKTAUD's frozen trade file data/research/pktaud/er_trades.parquet (the 4,941 WS16 stream trades) and er_pilot.parquet,
the allperp broad panel (data/research/allperp: funding, kline_1d, universe.json), WS10's saved stress trades
(data/research/stress/trades) and its reprice.json. Derived data go to data/research/v1ccost/ (guarded). Nothing is
downloaded or deleted. config/, crates/, the lake, the engine, the packet, trend_sleeves (net_r, walk, PRIOR_NET_R),
desk loops and the pinned functions are imported at most, never edited.

Principle 1: no LLM decision is evaluated. The programme measures a cost that the deterministic stream R, the paper R and
the engine's E[R] prior leave out.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "v1ccost"
CAP = OUT / "append"
PKT = ROOT / "data" / "research" / "pktaud"
ALLP = ROOT / "data" / "research" / "allperp"
VERSION = "v1ccost.v1"
PROGRAMME = "V1CCOST"
SEED = 20261229
N_BOOT = 2000
H1 = 3_600_000
DAY = 86_400_000
WEEK = 7 * DAY

AS_OF = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)          # fixed lake read time (PKTAUD's trade walk used the same)
CUT = datetime(2026, 7, 1, tzinfo=UTC)                     # research.knowledge_cutoff

# ---- engine comparators (config/risk.yaml; reproduced in the premise step)
ENGINE = {"maker": 2.0, "taker": 5.5, "slip": 2.0, "peg_slip": 1.3}
C_RT = (ENGINE["maker"] + ENGINE["peg_slip"] + ENGINE["taker"] + ENGINE["slip"]) / 1e4   # net_r's round trip (peg entry)
PRIOR_NET_R = 0.10
LIVE_MIN_NET_ER = 0.10

# ---- AUD-ER-FUND (fixed in IDEATION-10 section 6.1)
MATERIAL_R = 0.02           # point estimate needed per segment; also the contradiction bound
BLOCK_WEEKS = 4.0           # mean block of the stationary bootstrap over entry weeks
H_WS10_4_R = 0.03726751252822548   # data/research/ws10/results/reprice.json units.zoo_ensemble.funding_R_mean (the comparator)

# ---- TRT-TRENDFUND (fixed in IDEATION-10 section 6.13; halves and eligibility fixed here, before any outcome)
RHO_MIN = 0.20
TREND_DAYS = 30
CRYPTO_TYPES = ("", "innovation")          # allperp universe 'type'; TradFi (stock, ETF, commodity, forex) excluded
PANEL_START = datetime(2024, 12, 1, tzinfo=UTC)
HALVES = {"IS": ((datetime(2024, 12, 1, tzinfo=UTC), datetime(2025, 9, 15, tzinfo=UTC)), (datetime(2025, 9, 15, tzinfo=UTC), datetime(2026, 7, 1, tzinfo=UTC))),
          "HO": ((datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 10, 1, tzinfo=UTC)), (datetime(2026, 10, 1, tzinfo=UTC), datetime(2026, 12, 29, tzinfo=UTC)))}
MIN_DAY_SHARE = 0.5                         # a coin needs eligible days >= 50 % of each half's calendar days

FAMILY_ER, FAMILY_TF = "DESKAUD", "TRAIT"
PRIMARY, SECONDARY = "AUD-ER-FUND", "TRT-TRENDFUND"
PILOT_SYMBOLS = ("PAXGUSDT", "XAUTUSDT", "XAUUSDT", "XAGUSDT")   # PKTAUD's pilot trades (outside universe L; never in the test)


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/v1ccost" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/v1ccost/)")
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


# ============================================================================ funding primitives (unit-tested)
def window_end(exit_ms: int, why: str) -> int:
    """Last instant the position is held. Signal exits: the 4h close exit_ms (the taker exit is sent after it, so a
    settlement at exit_ms is paid). Stop exits: walk() records exit_ms = the END of the 1h bar in which the stop
    triggered; the position was held at that bar's open (a settlement there is paid, also on a gap fill at the open) and
    closed before the bar's end, so the window ends at exit_ms - 1h."""
    return int(exit_ms) - (H1 if why == "stop" else 0)


def settle_slice(settle_ms: np.ndarray, entry_ms: int, end_ms: int) -> tuple[int, int]:
    """Index range [a, b) of the sorted settlement times in (entry_ms, end_ms]."""
    a = int(np.searchsorted(settle_ms, int(entry_ms), "right"))
    b = int(np.searchsorted(settle_ms, int(end_ms), "right"))
    return a, max(a, b)


def funding_cost_frac(side: int, rates: np.ndarray, px: np.ndarray, entry: float) -> float:
    """F = sum of side x rate_s x P_s / entry over the trade's settlements (share of the entry notional PAID; positive =
    the position paid: a long pays a positive rate, a short receives it). qty = notional / entry, payment = qty x P_s x rate."""
    if len(rates) == 0:
        return 0.0
    return float(side * np.sum(np.asarray(rates, float) * np.asarray(px, float)) / float(entry))


def funding_r(side: int, entry: float, stop: float, rates: np.ndarray, px: np.ndarray, c_rt: float = C_RT) -> float:
    """Funding paid in R: F x entry / (|entry - stop| + entry x c_rt), net_r's own denominator."""
    den = abs(float(entry) - float(stop)) + float(entry) * c_rt
    return funding_cost_frac(side, rates, px, entry) * float(entry) / den


def price_at(settle_ms: np.ndarray, bar_close_ms: np.ndarray, bar_close_px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Price of each settlement: the close of the latest 1h bar closing at or before it (bars given by close time, sorted).
    Returns (price, exact) where exact = the bar closes exactly at the settlement; NaN where no bar closes before it."""
    j = np.searchsorted(bar_close_ms, settle_ms, side="right") - 1
    ok = j >= 0
    px = np.full(len(settle_ms), np.nan)
    px[ok] = bar_close_px[j[ok]]
    exact = np.zeros(len(settle_ms), bool)
    exact[ok] = bar_close_ms[j[ok]] == settle_ms[ok]
    return px, exact


def trend_side_daily(day_ms: np.ndarray, close: np.ndarray, settle_ms: np.ndarray, rates: np.ndarray, lag_days: int = TREND_DAYS) -> dict:
    """TRT-TRENDFUND daily series for one coin. day_ms = kline_1d open times (UTC midnight), close = that day's close.
    For day t (open D_t): sign s_t = sign(ln C_{t-1} / C_{t-1-lag}) from closes known at D_t (the 1d bars that END at D_t
    and lag days earlier, matched by calendar day); funding_t = sum of rates settled in (D_t, D_t + 1 day]; paid_t =
    s_t x funding_t (positive = a trend-side position paid). A day is eligible iff both closes exist, s_t != 0 and the day
    has at least one settlement. Returns arrays over eligible days: day, sign, funding, paid."""
    day_ms = np.asarray(day_ms, np.int64)
    close = np.asarray(close, float)
    o = np.argsort(day_ms)
    day_ms, close = day_ms[o], close[o]
    pos = {int(d): i for i, d in enumerate(day_ms)}
    settle_ms = np.asarray(settle_ms, np.int64)
    rates = np.asarray(rates, float)
    so = np.argsort(settle_ms)
    settle_ms, rates = settle_ms[so], rates[so]
    cr = np.concatenate([[0.0], np.cumsum(np.nan_to_num(rates))])
    out_d, out_s, out_f = [], [], []
    for d in day_ms:
        i1 = pos.get(int(d) - DAY)
        i0 = pos.get(int(d) - DAY * (1 + lag_days))
        if i1 is None or i0 is None:
            continue
        c1, c0 = close[i1], close[i0]
        if not (np.isfinite(c1) and np.isfinite(c0) and c1 > 0 and c0 > 0):
            continue
        s = float(np.sign(math.log(c1 / c0)))
        if s == 0:
            continue
        a = np.searchsorted(settle_ms, int(d), "right")
        b = np.searchsorted(settle_ms, int(d) + DAY, "right")
        if b <= a:
            continue
        out_d.append(int(d))
        out_s.append(s)
        out_f.append(float(cr[b] - cr[a]))
    d_, s_, f_ = np.array(out_d, np.int64), np.array(out_s, float), np.array(out_f, float)
    return {"day": d_, "sign": s_, "funding": f_, "paid": s_ * f_}


# ============================================================================ inference helpers (unit-tested)
def stationary_boot_means(sums: np.ndarray, counts: np.ndarray, reps: int = N_BOOT, mean_block: float = BLOCK_WEEKS, seed: int = SEED) -> np.ndarray:
    """Politis-Romano stationary bootstrap over an ordered sequence of clusters (weeks, empties included): each draw
    concatenates blocks with geometric lengths (mean `mean_block`, circular wrap) to the sequence length; the draw's
    mean = sum of drawn sums / sum of drawn counts."""
    s = np.asarray(sums, float)
    n = np.asarray(counts, float)
    W = len(s)
    if W == 0 or n.sum() <= 0:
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
        return np.where(N > 0, S / np.maximum(N, 1.0), np.nan)


def p_ge_boot(draws, thr: float) -> float:
    """Bootstrap p for H1 'stat > thr': (1 + #draws <= thr) / (1 + B); floor 1 / (B + 1)."""
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    return float((1 + np.sum(d <= thr)) / (1 + len(d)))


def p_le_boot(draws, thr: float) -> float:
    """Bootstrap p for H1 'stat < thr'."""
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    return float((1 + np.sum(d >= thr)) / (1 + len(d)))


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


def week_series(y: np.ndarray, week: np.ndarray, w0: int | None = None, w1: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per calendar week from w0 to w1 inclusive (defaults: the data's range): (weeks, sum of y, count); empty weeks kept."""
    week = np.asarray(week, np.int64)
    y = np.asarray(y, float)
    if len(y) == 0:
        return np.zeros(0, np.int64), np.zeros(0), np.zeros(0)
    w0 = int(week.min()) if w0 is None else int(w0)
    w1 = int(week.max()) if w1 is None else int(w1)
    ws = np.arange(w0, w1 + 1)
    s = np.bincount(week - w0, weights=y, minlength=len(ws))[: len(ws)]
    n = np.bincount(week - w0, minlength=len(ws))[: len(ws)].astype(float)
    return ws, s, n


def er_segment_test(y, week, w0: int | None = None, w1: int | None = None, seed: int = SEED, material: float = MATERIAL_R) -> dict:
    """AUD-ER-FUND per segment: stationary bootstrap over entry weeks (mean block 4), p of mean > 0 and p of mean <
    material; CR1 week-clustered analytic companions t(G - 1). pass = p_gt0 < 0.05 and mean >= material; contra =
    p_lt_material < 0.05 (the 95 % upper bound is below the materiality margin)."""
    y = np.asarray(y, float)
    if len(y) == 0:
        return {"n": 0, "pass": False, "contra": False, "p_gt0": None, "p_lt_mat": None}
    ws, s, n = week_series(y, week, w0, w1)
    d = stationary_boot_means(s, n, seed=seed)
    c = cr1_mean(y, week)
    m = c["mean"]
    if c["se"] and c["se"] > 0:
        pa_gt0 = t_sf(m / c["se"], c["df"])
        pa_lt = t_sf((material - m) / c["se"], c["df"])
    else:
        pa_gt0 = 0.0 if m > 0 else 1.0
        pa_lt = 0.0 if m < material else 1.0
    p_gt0, p_lt = p_ge_boot(d, 0.0), p_le_boot(d, material)
    return {"n": len(y), "weeks_calendar": len(ws), "weeks_with_trades": int((n > 0).sum()), "G": c["G"], "mean": m, "se_cr1": c["se"],
            "boot_sd": float(np.nanstd(d, ddof=1)), "lb95": float(np.nanpercentile(d, 5)), "ub95": float(np.nanpercentile(d, 95)),
            "p_gt0": p_gt0, "p_lt_mat": p_lt, "p_gt0_analytic": pa_gt0, "p_lt_mat_analytic": pa_lt,
            "pass": bool(p_gt0 < 0.05 and m >= material), "contra": bool(p_lt < 0.05)}


def _rank(x: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata

    return rankdata(np.asarray(x, float))


def partial_spearman(x, y, z) -> float | None:
    """Spearman partial correlation of x and y given the columns of z: Pearson correlation of the residuals of rank(x)
    and rank(y) each regressed (OLS with an intercept) on the ranks of z's columns. None when n < k + 4 or a residual is
    constant."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    z = np.asarray(z, float).reshape(len(x), -1) if z is not None and np.size(z) else np.zeros((len(x), 0))
    n, k = len(x), z.shape[1]
    if n < k + 4:
        return None
    Z = np.column_stack([np.ones(n)] + [_rank(z[:, j]) for j in range(k)])
    rx, ry = _rank(x), _rank(y)
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    if ex.std() < 1e-12 or ey.std() < 1e-12:
        return None
    return float(np.corrcoef(ex, ey)[0, 1])


def residuals_rank(v, z) -> np.ndarray:
    n = len(v)
    z = np.asarray(z, float).reshape(n, -1)
    Z = np.column_stack([np.ones(n)] + [_rank(z[:, j]) for j in range(z.shape[1])])
    r = _rank(v)
    return r - Z @ np.linalg.lstsq(Z, r, rcond=None)[0]


def trait_test(d1, d2, m1, m2, reps: int = N_BOOT, seed: int = SEED, rho_min: float = RHO_MIN) -> dict:
    """TRT-TRENDFUND per segment: partial Spearman of the half-1 and half-2 trend-side funding d (controls: the ranks of
    mean |funding| in both halves). Permutation p (the half-2 residuals permuted across coins; floor 1 / (B + 1)) and a
    Fisher z companion with SE 1 / sqrt(n - 3 - 2). pass = p_perm < 0.05 and rho >= rho_min; contra = the Fisher one-sided p
    of rho < rho_min is < 0.05. Raw Spearman (no control) reported."""
    from scipy.stats import norm, spearmanr

    d1, d2, m1, m2 = (np.asarray(v, float) for v in (d1, d2, m1, m2))
    n = len(d1)
    z = np.column_stack([m1, m2]) if n else np.zeros((0, 2))
    rho = partial_spearman(d1, d2, z) if n else None
    if rho is None:
        return {"n": n, "rho": None, "pass": False, "contra": False, "p_perm": None, "p_fisher": None}
    e1, e2 = residuals_rank(d1, z), residuals_rank(d2, z)
    rng = np.random.default_rng(seed)
    e1c = (e1 - e1.mean()) / e1.std()
    e2c = (e2 - e2.mean()) / e2.std()
    perm = np.array([float(np.mean(e1c * e2c[rng.permutation(n)])) for _ in range(reps)])
    obs = float(np.mean(e1c * e2c))
    p_perm = float((1 + np.sum(perm >= obs)) / (1 + reps))
    se = 1.0 / math.sqrt(max(n - 5, 1))
    zr = math.atanh(max(min(rho, 0.999999), -0.999999))
    p_f = float(norm.sf(zr / se))
    p_lt = float(norm.cdf((zr - math.atanh(rho_min)) / se))
    raw = spearmanr(d1, d2).statistic if n >= 3 else None
    return {"n": n, "rho": rho, "rho_raw_spearman": float(raw) if raw is not None else None, "p_perm": p_perm, "p_fisher": p_f,
            "p_lt_rho_min_fisher": p_lt, "fisher_lo95": math.tanh(zr - 1.6448536269514722 * se), "fisher_hi95": math.tanh(zr + 1.6448536269514722 * se),
            "pass": bool(p_perm < 0.05 and rho >= rho_min), "contra": bool(p_lt < 0.05)}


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


def diary(kind: str, title: str, body: str, hyps=(), tags=("V1CCOST",)) -> dict:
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
    """hypotheses.record with the registry patched in memory to origin's (the working-tree file may lag); the exact line it
    wrote is re-serialised and captured for the commit."""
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
