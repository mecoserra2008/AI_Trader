"""STOPTAPE shared pieces (IDEATION-8 2026-12-29h section 6.1 / 6.6 / 6.11-6.14 and 7.3, charter v3).

Ids: AUD-STOPB-MID (primary; its deliverable is the pre-fixed budget rule), AUD-STOPB-IL, AUD-STOPB-TF, MEC-3SCAL,
MEC-STOPK, MEC-STOPLAT (secondaries, Holm), D-STOPTAPE-0 (reproductions). Premise step D-STOPTAPE-P is committed before
the registration.

Measurement only. Inputs are read-only: MSTAPE's per-event tape aggregates (data/research/mstape/events), COSTAUD's
measurement files (data/research/costaud/meas/full/{taker,stop}) and 3 s cache (data/research/costaud/c3, built from the
flow_3s archive), the 1m mark klines (data/research/markk) and H-WS10-3's day files (data/research/ws10/day). Derived data
go to data/research/stoptape/ (guarded). Nothing is downloaded or deleted; config/, the lake, the risk tiers, the engine and
the desk loops are not written. SPYUSDT is refused.

Slip convention (bp beyond the stop level, side-signed, > 0 = worse than the level): side +1 is a long with a sell stop
below (slip = 1e4 ln(level / px)), side -1 a short with a buy stop above (slip = 1e4 ln(px / level)).
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "stoptape"
MSTAPE = ROOT / "data" / "research" / "mstape" / "events"
MEAS = ROOT / "data" / "research" / "costaud" / "meas" / "full"
C3 = ROOT / "data" / "research" / "costaud" / "c3"
MARKK = ROOT / "data" / "research" / "markk"
WS10 = ROOT / "data" / "research" / "ws10"

VERSION = "stoptape.v1"
SEED = 20261229
N_BOOT = 2000
DAY = 86_400_000
MIN = 60_000
S3 = 3_000
DAY0_MS = 1794009600000                  # 2026-11-07 00:00 UTC (COSTAUD / MSTAPE candle grid origin)
SPLIT_MS = int(datetime(2026, 12, 1, tzinfo=UTC).timestamp() * 1000)   # Part A (November) < SPLIT <= Part B (December)
PARTS = ("A", "B")
MID, ILL = 1, 2
TIER_NAME = {MID: "mid", ILL: "illiquid"}
BUDGET = {MID: 25.0, ILL: 60.0}          # config/risk.yaml live_small.tiers stop_slip_bps (read in the premise)
TIER_Q = {MID: 100.0, ILL: 50.0}         # tier notional caps (USD): the walk size
GRID = (25.0, 35.0, 45.0, 60.0)          # AUD-STOPB-MID decision grid (fixed in IDEATION-8)
P99 = 0.99
CALIB = 2.8                              # COSTAUD's liquid-tier factor (3 s p99 69.2 vs H-WS10-3's <= 25)
REFUSED = frozenset({"SPYUSDT"})


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def part_of(t_ms) -> np.ndarray:
    return np.where(np.asarray(t_ms, np.int64) < SPLIT_MS, "A", "B")


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents and p != OUT.resolve():
        raise SystemExit(f"STOPTAPE refuses to write {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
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
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def exists(name: str) -> bool:
    return (OUT / name).exists()


def log(*a) -> None:
    print(*a, flush=True)


# ============================================================================ the slip statistic
def slip_bp(px, level, side) -> np.ndarray:
    """bp beyond the level, > 0 = worse (side +1: sell stop below; -1: buy stop above). NaN px gives NaN."""
    px = np.asarray(px, float)
    lv = np.asarray(level, float)
    sd = np.asarray(side, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = 1e4 * np.log(lv / px)
    return np.where(sd > 0, r, -r)


def tape_slip(px_q, worst_3000, beyond_300, level, side) -> np.ndarray:
    """Registered per-event slip S: max(slip of px_q, beyond_300) where px_q (exit-side VWAP for the tier notional from the
    first through-print) exists; else max(slip of worst_3000, beyond_300) (the window's worst print). NaN only if every
    input is NaN."""
    sq = slip_bp(px_q, level, side)
    sw = slip_bp(worst_3000, level, side)
    b3 = np.asarray(beyond_300, float)
    first = np.where(np.isfinite(sq), sq, sw)
    with np.errstate(invalid="ignore"):
        return np.fmax(first, b3)


# ============================================================================ day-block bootstrap
def day_index_draws(groups, reps: int = N_BOOT, seed: int = SEED):
    """Yields `reps` index arrays: days (blocks) drawn with replacement, all events of each drawn day."""
    g = np.asarray(groups)
    if len(g) == 0:
        return
    u, inv = np.unique(g, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(inv, minlength=len(u)))]
    rng = np.random.default_rng(seed)
    for _ in range(reps):
        pick = rng.integers(len(u), size=len(u))
        yield np.concatenate([order[bounds[k]:bounds[k + 1]] for k in pick])


def boot(groups, fn, reps: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Draws of fn(idx) over day-block resamples."""
    return np.array([fn(idx) for idx in day_index_draws(groups, reps, seed)], float)


def q_of(x: np.ndarray, q: float) -> float:
    x = x[np.isfinite(x)]
    return float(np.quantile(x, q)) if len(x) else float("nan")


def p_gt_boot(draws, thr: float) -> float | None:
    """H0 stat <= thr vs H1 stat > thr: (1 + #draws <= thr) / (1 + B). Floors at 1 / (B + 1)."""
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    if not len(d):
        return None
    return float((1 + np.sum(d <= thr)) / (1 + len(d)))


def p_lt_boot(draws, thr: float) -> float | None:
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    if not len(d):
        return None
    return float((1 + np.sum(d >= thr)) / (1 + len(d)))


# ============================================================================ analytic companion (Woodruff, day-clustered)
def cr_share(ind, groups) -> tuple[float, float, int]:
    """Share of ind and its CR1 day-clustered SE (G / (G - 1) small-sample factor)."""
    ind = np.asarray(ind, float)
    n = len(ind)
    if n == 0:
        return float("nan"), float("nan"), 0
    F = float(ind.mean())
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    s = np.bincount(inv, weights=ind - F)
    G = len(s)
    if G < 2:
        return F, float("nan"), G
    return F, float(math.sqrt(G / (G - 1) * float(s @ s) / n**2)), G


def _tcrit(G: int, alpha: float = 0.05) -> float:
    from scipy.stats import t as tt

    return float(tt.ppf(1 - alpha, max(G - 1, 1)))


def woodruff(x, groups, p: float = P99) -> dict:
    """Quantile p with a Woodruff order-statistic interval whose F-hat SE is day-clustered (CR1) and floored at the iid
    binomial SE: one-sided 95 % bounds lo / hi, and se_q (half the +-1 se_F quantile span) for delta-method companions."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    x, g = x[ok], np.asarray(groups)[ok]
    n = len(x)
    if n < 20:
        return {"n": int(n), "point": None, "lo": None, "hi": None, "se_q": None, "se_F": None, "G": None}
    Q = float(np.quantile(x, p))
    _, se, G = cr_share(x <= Q, g)
    se = max(se if np.isfinite(se) else 0.0, math.sqrt(p * (1 - p) / n))
    t = _tcrit(G)
    hi = float(np.quantile(x, min(1.0, p + t * se)))
    lo = float(np.quantile(x, max(0.0, p - t * se)))
    se_q = (float(np.quantile(x, min(1.0, p + se))) - float(np.quantile(x, max(0.0, p - se)))) / 2
    return {"n": int(n), "point": Q, "lo": lo, "hi": hi, "se_q": se_q, "se_F": se, "G": int(G)}


def analytic_q_p(x, groups, b: float, p: float = P99) -> dict:
    """One-sided analytic p of quantile_p > b (p_gt) and < b (p_lt): Q_p > b iff F(b) < p; t(G - 1) on the day-clustered
    share F-hat(b) with its SE floored at the iid binomial SE at p."""
    from scipy.stats import t as tt

    x = np.asarray(x, float)
    ok = np.isfinite(x)
    x, g = x[ok], np.asarray(groups)[ok]
    n = len(x)
    if n < 20:
        return {"p_gt": None, "p_lt": None, "F_b": None}
    F, se, G = cr_share(x <= b, g)
    se = max(se if np.isfinite(se) else 0.0, math.sqrt(p * (1 - p) / n))
    z = (F - p) / se
    df = max(G - 1, 1)
    return {"p_gt": float(tt.cdf(z, df)), "p_lt": float(tt.sf(z, df)), "F_b": F, "se_F": se, "G": int(G)}


def z_p(est: float | None, se: float | None, thr: float, upper: bool) -> float | None:
    """Normal one-sided p of est > thr (upper) or est < thr from a delta-method SE."""
    if est is None or se is None or not np.isfinite(est) or not np.isfinite(se) or se <= 0:
        return None
    z = (est - thr) / se
    v = 0.5 * math.erfc((z if upper else -z) / math.sqrt(2.0))
    return float(v)


# ============================================================================ the pre-fixed budget rule
def budget_from_bounds(hi_by_part: dict, grid=GRID) -> float | None:
    """Smallest grid value B with the one-sided 95 % upper bound <= B in every part; None ('above the grid') if a bound
    exceeds the largest grid value or is missing."""
    hs = list(hi_by_part.values())
    if not hs or any(h is None or not np.isfinite(h) for h in hs):
        return None
    worst = max(hs)
    for b in grid:
        if worst <= b:
            return float(b)
    return None


def step_up(b: float | None, grid=GRID) -> float | None:
    """One grid step up (60 -> None = above the grid)."""
    if b is None:
        return None
    gs = list(grid)
    i = gs.index(b)
    return float(gs[i + 1]) if i + 1 < len(gs) else None


def apply_rule(hi_by_part: dict, mark_hi_by_part: dict | None, grid=GRID) -> dict:
    """AUD-STOPB-MID's rule: B = budget_from_bounds(tape bounds); then, if the mark bracket's upper-bracket bound exceeds B
    in any part, one step up."""
    b0 = budget_from_bounds(hi_by_part, grid)
    stepped = False
    b = b0
    if b0 is not None and mark_hi_by_part:
        mh = [h for h in mark_hi_by_part.values() if h is not None and np.isfinite(h)]
        if mh and max(mh) > b0:
            b = step_up(b0, grid)
            stepped = True
    return {"budget_tape": b0, "mark_step_up": stepped, "budget": b, "above_grid": b is None}


# ============================================================================ multiple testing / verdict helpers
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


def part_verdict(p_dir, p_opp, alpha: float = 0.05) -> str:
    if p_dir is not None and p_dir < alpha:
        return "supports"
    if p_opp is not None and p_opp < alpha:
        return "contradicts"
    return "inconclusive"


def overall(*vs: str) -> str:
    if vs and all(v == "supports" for v in vs):
        return "supports"
    if "contradicts" in vs:
        return "contradicts"
    return "inconclusive"


# ============================================================================ shared-file appends (captured, staged as LF)
CAP = OUT / "append"


def _capture(path: Path, s0: int, name: str) -> None:
    with path.open("rb") as f:
        f.seek(s0)
        b = f.read()
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("STOPTAPE",)) -> dict:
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
    m.setdefault("programme", "STOPTAPE")
    m.setdefault("version", VERSION)
    row = H.record(hid, segment, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row
