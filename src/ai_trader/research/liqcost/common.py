"""LIQCOST shared pieces (IDEATION-9 2026-12-29i section 6 items 6, 11, 17; programme LIQCOST; charter v3).

Questions (measurement only):
- MEC-LQ-STOPSLIP (primary): is the p99 stop slip (STOPTAPE's S on MSTAPE's ms-tape stop events) inside own-coin R-FLOW-2
  cluster windows materially larger than outside them? Comparator: config/risk.yaml:82-83 stop_slip_bps (mid 25, illiquid
  60), crates/at-risk/src/live.rs:10 and :608-609 (max_loss with the tier's stop_slip_bps).
- MEC-LQ-PEGCOST: do COSTAUD's simulated pegged entries (costaud/measure.py:207 peg_rows) cost more in the hour after an
  own-coin cluster minute than the same tier's other entries?
- MEC-LQPX: is Bybit's allLiquidation print price p the bankruptcy price (beyond the mid), not a traded level?

Data, read-only: MSTAPE events via STOPTAPE (data/research/mstape/events, data/research/stoptape/events_slim.parquet),
COSTAUD's measurement files (data/research/costaud/meas/full/{peg,taker}) and 3 s cache (data/research/costaud/c3, built
from flow_3s), lake liquidations, LIQGATE's flow_1m slim cache (data/research/liqgate/flow1m_slim.parquet; minute counts
reproduced in the premise). Outputs go to data/research/liqcost/ (guarded). Nothing is downloaded or deleted; config/, the
lake, the engine, crates and desk loops are never written. SPYUSDT is refused.

COVERAGE RULE (LIQGATE's, registered a85cc69): a (symbol, minute) is covered iff the symbol has a flow_1m row in that minute
AND at least one liquidation print on any symbol has event_ts in that UTC hour. Uncovered minutes are unknown, never zero.
PRINTS: LIQGATE's dedupe (one row per (symbol, event_ts, side, price, size), the earliest known revision).
CLUSTER MINUTES: R-FLOW-2 (live.gates.liquidation_flags through liqgate.data.cluster_minutes) on covered minutes.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.repl2b.common import holm, jsonable, overall, sidak, two_seg  # noqa: F401  (tested helpers)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "liqcost"
LIQ = ROOT / "data" / "lake" / "liquidations" / "venue=bybit"
LIQGATE = ROOT / "data" / "research" / "liqgate"
STOPTAPE = ROOT / "data" / "research" / "stoptape"
COSTAUD = ROOT / "data" / "research" / "costaud"
C3 = COSTAUD / "c3"
MEAS = COSTAUD / "meas" / "full"

MIN = 60_000
H1 = 3_600_000
DAY = 86_400_000
S3 = 3_000
SEED = 20261229
N_BOOT = 2000
VERSION = "liqcost.v1"
REFUSED = frozenset({"SPYUSDT"})


def ms(y: int, m: int, d: int, h: int = 0, mi: int = 0) -> int:
    return int(datetime(y, m, d, h, mi, tzinfo=UTC).timestamp() * 1000)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


AS_OF = ms(2026, 12, 29)                 # every lake read ends here (LIQGATE's AS_OF)
LIQ_START = ms(2026, 11, 8)
SPLIT = ms(2026, 12, 1)                  # Part A = November, Part B = December (internal split, one Nov-Dec regime)
PARTS = ("A", "B")

# ---- MEC-LQ-STOPSLIP
STOP_WIN = 5                             # inside iff some own-coin cluster minute c has c <= trigger minute <= c + 5
STOP_RATIO = 1.5                         # pre-stated point ratio
STOP_CONTRA = 1.25                       # contradicts iff ub95 of the ratio < 1.25 (any excess immaterial)
P99 = 0.99
MID, ILL = 1, 2
TIER_NAME = {0: "liquid", 1: "mid", 2: "illiquid"}
BUDGET = {MID: 25.0, ILL: 60.0}          # config/risk.yaml:82-83 stop_slip_bps
GRID = (25.0, 35.0, 45.0, 60.0)          # STOPTAPE's budget grid
MIN_IN_EVENTS = 200                      # per tier-part: fewer inside events (or < 5 days) -> inconclusive (not run)
MIN_IN_DAYS = 5

# ---- MEC-LQ-PEGCOST
PEG_AFTER = 60                           # post iff some own-coin cluster minute c ended within 60 min before the decision
PEG_DIFF = 2.0                           # pre-stated point difference (bp)
MIN_POST_ROWS = 200
MIN_POST_DAYS = 5

# ---- MEC-LQPX
PX_THR = 20.0                            # bp: long medians below -20, short medians above +20
MIN_PRINTS = 1000                        # per side-part


def part_of(t_ms) -> np.ndarray:
    return np.where(np.asarray(t_ms, np.int64) < SPLIT, "A", "B")


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents and p != OUT.resolve():
        raise SystemExit(f"LIQCOST refuses to write {p}")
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


# ============================================================================ window labels (pure; unit-tested)
def count_in(sorted_x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Number of elements of sorted_x in [lo, hi] (inclusive), vectorised over lo / hi."""
    x = np.asarray(sorted_x, np.int64)
    return np.searchsorted(x, np.asarray(hi, np.int64), "right") - np.searchsorted(x, np.asarray(lo, np.int64), "left")


def window_label(lo: np.ndarray, hi: np.ndarray, clusters: np.ndarray, covered: np.ndarray) -> np.ndarray:
    """Per window [lo, hi] (minutes, inclusive): 'in' if it holds a known cluster minute; else 'out' if every minute of it
    is covered; else 'unknown' (an uncovered minute could hide a cluster)."""
    lo, hi = np.asarray(lo, np.int64), np.asarray(hi, np.int64)
    ncl = count_in(np.sort(np.asarray(clusters, np.int64)), lo, hi)
    ncov = count_in(np.sort(np.unique(np.asarray(covered, np.int64))), lo, hi)
    full = ncov == (hi - lo + 1)
    return np.where(ncl > 0, "in", np.where(full, "out", "unknown"))


# ============================================================================ inference helpers
def day_draw_index(days: np.ndarray, B: int = N_BOOT, seed: int = SEED):
    """Yields B index arrays: UTC days drawn with replacement (all rows of each drawn day)."""
    g = np.asarray(days)
    if len(g) == 0:
        return
    u, inv = np.unique(g, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(inv, minlength=len(u)))]
    rng = np.random.default_rng(seed)
    for _ in range(B):
        pick = rng.integers(len(u), size=len(u))
        yield np.concatenate([order[bounds[k]:bounds[k + 1]] for k in pick])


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
    """H1 stat < thr: (1 + #draws >= thr) / (1 + B)."""
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    return float((1 + np.sum(d >= thr)) / (1 + len(d))) if len(d) else None


def q99(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.quantile(x, P99)) if len(x) else float("nan")


def ratio_q99(s: np.ndarray, inside: np.ndarray) -> float:
    """p99(S | inside) / p99(S | outside); NaN if either side is empty or the outside p99 is not positive."""
    s = np.asarray(s, float)
    m = np.asarray(inside, bool)
    if m.sum() == 0 or (~m).sum() == 0:
        return float("nan")
    a, b = q99(s[m]), q99(s[~m])
    return a / b if np.isfinite(a) and np.isfinite(b) and b > 0 else float("nan")


def norm_p_upper(est: float | None, se: float | None, thr: float = 0.0) -> float | None:
    """Normal one-sided p of est > thr."""
    if est is None or se is None or not np.isfinite(est) or not np.isfinite(se) or se <= 0:
        return None
    return float(0.5 * math.erfc(((est - thr) / se) / math.sqrt(2.0)))


def cluster_ols(y: np.ndarray, X: np.ndarray, groups: np.ndarray, j: int = 0) -> dict:
    """OLS of y on X (X carries its own intercept / fixed-effect dummies); CR1 cluster-robust SE of coefficient j; one-sided
    p of beta_j > 0 with t(G - 1)."""
    from scipy.stats import t as tt

    y = np.asarray(y, float)
    X = np.asarray(X, float)
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    e = y - X @ beta
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    G = int(inv.max() + 1) if n else 0
    S = np.zeros((G, k))
    np.add.at(S, inv, X * e[:, None])
    meat = S.T @ S
    c = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
    V = c * XtX_inv @ meat @ XtX_inv
    se = float(math.sqrt(max(V[j, j], 0.0)))
    b = float(beta[j])
    tval = b / se if se > 0 else float("nan")
    p = float(tt.sf(tval, max(G - 1, 1))) if np.isfinite(tval) else None
    return {"beta": b, "se": se, "t": tval, "p_gt0": p, "G": G, "n": int(n)}


def offset_bp(price, mid) -> np.ndarray:
    """o = 1e4 ln(price / mid); NaN where either is not positive."""
    p = np.asarray(price, float)
    m = np.asarray(mid, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((p > 0) & (m > 0), 1e4 * np.log(p / m), np.nan)


def conservative_offset(o_pre, o_post, side_long) -> np.ndarray:
    """The registered offset: the one of (pre, post) closer to zero in the H1 direction: max for long liquidations (H1 o
    below -20), min for short liquidations (H1 o above +20). NaN if either is NaN."""
    a, b = np.asarray(o_pre, float), np.asarray(o_post, float)
    lg = np.asarray(side_long, bool)
    r = np.where(lg, np.fmax(a, b), np.fmin(a, b))
    return np.where(np.isfinite(a) & np.isfinite(b), r, np.nan)


# ============================================================================ shared-file appends (captured, staged as LF)
CAP = OUT / "append"


def _capture(path: Path, s0: int, name: str) -> None:
    with path.open("rb") as f:
        f.seek(s0)
        b = f.read()
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("LIQCOST",)) -> dict:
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
    m.setdefault("programme", "LIQCOST")
    m.setdefault("version", VERSION)
    row = H.record(hid, segment, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row
