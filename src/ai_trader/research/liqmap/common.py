"""LIQMAP shared pieces (IDEATION-9 2026-12-29i section 6, programme LIQMAP; charter v3).

Question: the desk prints two liquidation maps. (1) geometry.json liq_map (src/ai_trader/desk/geometry.py:195-236): 7 days
of 1h OI increases at the bar's typical price, 50 / 50 sides, 10 / 25 / 50x equal weights, mmr 0.5 %, 0.25 % bins relative
to the price, OI decreases never netted (:217), top 3 bins per side with est_usd; printed every cycle (geometry.md) and as
the challenge card's oi_model_7d (challenge.py:971-975). (2) the LQ3 map on the challenge card (challenge.py:360-395 lq_card,
:739-759 lq_map: the newest data/research/lq2/site*/index.json at or before as_of; frozen at 2026-12-09 15:00). How much does
the printed est_usd overstate what is liquidated when price trades into a bin, how fast does the LQ3 map go stale, would a
netted map be closer, and how much of an OI decrease is forced?

Data, read-only: the archived desk snapshots research/desk/<date>/<HHMM>/geometry.json and tape.json (first-seen), lake
liquidations (Bybit allLiquidation, from 2026-11-08), lake flow_1m, lake bars 1h / 4h, lake open_interest 1h (BTC only) and
4h (92 symbols), the LQ2 cache (data/research/lq2/cache: REST 1h OHLC + OI to 2026-12-09 14:00) and the two LQ3 maps.
Every lake read ends at AS_OF (2026-12-29 00:00 UTC, as LIQGATE). Outputs go to data/research/liqmap/ (guarded). Nothing
is downloaded; config/, the lake, the desk code, desk loops and crates are never written.

COVERAGE RULE (LIQGATE's, registered a85cc69, research/reports/liqgate_2026-12-29.md): a (symbol, minute) is covered iff
the symbol has a flow_1m row in that minute AND at least one liquidation print on any symbol has event_ts in that UTC hour.
Uncovered minutes are unknown, never zero. DEDUPE (LIQGATE's liqgate.data.build_liq): one row per (symbol, event_ts, side,
price, size), the earliest known revision (DCHK9: 23 % of lake rows are repeated ingestions).
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.repl2b.common import holm, jsonable, norm_sf, overall, sidak, two_seg  # noqa: F401  (tested helpers)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "liqmap"
DESK = ROOT / "research" / "desk"
LQ2 = ROOT / "data" / "research" / "lq2"
MIN = 60_000
H1 = 3_600_000
H4 = 4 * H1
DAY = 86_400_000
SEED = 20261229
N_BOOT = 2000
VERSION = "liqmap.v1"


def ms(y: int, m: int, d: int, h: int = 0, mi: int = 0) -> int:
    return int(datetime(y, m, d, h, mi, tzinfo=UTC).timestamp() * 1000)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


AS_OF = ms(2026, 12, 29)                 # every lake read ends here (flow_1m ends 2026-12-28 23:59 UTC)
LIQ_START = ms(2026, 11, 8)
STEP = math.log1p(0.0025)                # geometry.LIQ_BIN_FRAC
SNAP_HORIZON_MIN = 60                    # a printed bin is an event if the path enters it within 60 min after the snapshot
REAL_WIN_MIN = 15                        # realised = same-side liquidation USD in [touch minute, touch + 15 min)
CAL_THR = math.log(0.25)                 # AUD-LQMAP-CAL: median log ratio < ln 0.25 (the map overstates > 4x)

# Internal splits (post-cutoff only, one Nov-Dec regime).
#  - Month split (OIDROP, D-LQ-SIDE): Part A = November (11-08 .. 11-30), Part B = December (12-01 .. 12-28).
#  - Snapshot split (CAL, NET, D-LQM-*, D-LQ-CARD): November holds 6 snapshots on one day (2026-11-15), so a month split
#    leaves Part A empty; the premise fixed a day-balanced split at 2026-12-19 00:00 UTC (11 snapshot days / 10).
#  - DECAY: the two LQ3 maps are the parts (site 2026-11-29 14:00 = A; site_lq3 2026-12-09 15:00 = B).
MONTH_PARTS = {"A": (LIQ_START, ms(2026, 12, 1)), "B": (ms(2026, 12, 1), AS_OF)}
SNAP_SPLIT = ms(2026, 12, 19)
SNAP_PARTS = {"A": (ms(2026, 11, 1), SNAP_SPLIT), "B": (SNAP_SPLIT, AS_OF)}


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents and p != OUT.resolve():
        raise SystemExit(f"LIQMAP refuses to write {p}")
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


def log(*a) -> None:
    print(*a, flush=True)


def part_of(t_ms, parts: dict) -> np.ndarray:
    t = np.asarray(t_ms, np.int64)
    o = np.full(t.shape, "", dtype=object)
    for k, (lo, hi) in parts.items():
        o[(t >= lo) & (t < hi)] = k
    return o


def lr(x_usd, y_usd) -> np.ndarray:
    """ln((1 + x / 1000) / (1 + y / 1000)), the registered unit (REP-LQ4F's ln(1 + USD / 1000))."""
    return np.log1p(np.asarray(x_usd, float) / 1000.0) - np.log1p(np.asarray(y_usd, float) / 1000.0)


# ============================================================================ inference helpers
def _clusters(g):
    ug, inv = np.unique(np.asarray(g), return_inverse=True)
    return ug, inv


def boot_median(y: np.ndarray, g: np.ndarray, B: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Cluster (UTC-day) bootstrap draws of the median of y."""
    y = np.asarray(y, float)
    if len(y) == 0:
        return np.array([])
    ug, inv = _clusters(g)
    order = np.argsort(inv, kind="stable")
    ys = y[order]
    starts = np.r_[0, np.cumsum(np.bincount(inv, minlength=len(ug)))]
    rng = np.random.default_rng(seed)
    outb = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, len(ug), len(ug))
        outb[b] = np.median(np.concatenate([ys[starts[k]:starts[k + 1]] for k in pick]))
    return outb


def boot_ratio(num: np.ndarray, den: np.ndarray, g: np.ndarray, B: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Cluster bootstrap draws of sum(num) / sum(den) (a mean when den = 1)."""
    if len(num) == 0:
        return np.array([])
    ug, inv = _clusters(g)
    sn = np.bincount(inv, weights=np.asarray(num, float), minlength=len(ug))
    sd = np.bincount(inv, weights=np.asarray(den, float), minlength=len(ug))
    rng = np.random.default_rng(seed)
    w = np.stack([np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug)) for _ in range(B)])
    d = w @ sd
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(d > 0, (w @ sn) / d, np.nan)


def p_le(draws: np.ndarray, thr: float) -> float:
    d = draws[np.isfinite(draws)]
    return float((1 + np.sum(d <= thr)) / (len(d) + 1))


def p_ge(draws: np.ndarray, thr: float) -> float:
    d = draws[np.isfinite(draws)]
    return float((1 + np.sum(d >= thr)) / (len(d) + 1))


def q05_q95(draws: np.ndarray) -> tuple[float | None, float | None]:
    d = draws[np.isfinite(draws)]
    if len(d) == 0:
        return None, None
    return float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95))


def sign_test_de(y: np.ndarray, g: np.ndarray, thr: float, B: int = N_BOOT, seed: int = SEED) -> dict:
    """Analytic companion of a median test (H1: median < thr): the share s of units below thr against 1/2, with the
    UTC-day cluster design effect DE = var_cluster(s) / (1/4n) (cluster sandwich of the share), p = P(Z > z),
    z = (s - 1/2) / sqrt(DE / 4n). Not floored."""
    y = np.asarray(y, float)
    n = len(y)
    if n < 2:
        return {"n": n, "share_below": None, "de": None, "z": None, "p": None}
    x = (y < thr).astype(float)
    s = float(x.mean())
    ug, inv = _clusters(g)
    G = len(ug)
    e = np.bincount(inv, weights=x - s, minlength=G)
    v_cl = float((e @ e) / n ** 2 * (G / max(G - 1, 1)))
    v_iid = 0.25 / n
    de = max(v_cl / v_iid, 1.0) if v_cl > 0 else 1.0
    z = (s - 0.5) / math.sqrt(de * v_iid)
    return {"n": n, "share_below": s, "de": de, "z": z, "p": norm_sf(z)}


def mean_cluster_se(x: np.ndarray, g: np.ndarray) -> tuple[float, float]:
    """Mean and its UTC-day cluster-robust SE (CR1)."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return (float(x.mean()) if n else float("nan")), float("nan")
    m = float(x.mean())
    ug, inv = _clusters(g)
    G = len(ug)
    e = np.bincount(inv, weights=x - m, minlength=G)
    v = float((e @ e) / n ** 2 * (G / max(G - 1, 1)))
    return m, math.sqrt(v)


# ============================================================================ shared-file appends (captured, staged as LF)
CAP = OUT / "append"


def _capture(path: Path, s0: int, name: str) -> None:
    with path.open("rb") as f:
        f.seek(s0)
        b = f.read()
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("LIQMAP",)) -> dict:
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
    m.setdefault("programme", "LIQMAP")
    m.setdefault("version", VERSION)
    row = H.record(hid, segment, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row
