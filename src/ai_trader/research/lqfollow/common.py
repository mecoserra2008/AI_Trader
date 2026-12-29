"""LQFOLLOW shared pieces (IDEATION-10 2026-12-29j section 6 item 20, programme LQFOLLOW; charter v3).

Question (AUD-LQMAP-MMR): the desk's geometry.json liquidation map (src/ai_trader/desk/geometry.py liq_map) places every
modelled position's liquidation price at E (1 - 1/L + mmr) / E (1 + 1/L - mmr) with ONE maintenance margin, LIQ_MMR = 0.005,
for every symbol, although Bybit's tier-1 MMR runs from 0.33 % (150x) to 5 % (10x). Would the map locate liquidations
better (a larger REP-LQ4F event-minus-placebo d) with each symbol's own margin?

The LQ2 / LQ3 model (src/ai_trader/research/lq2.py:6, :86-89) already uses each symbol's lowest risk tier (`mmr`, from
Bybit's risk-limit endpoint at build time) and caps leverage at the symbol's maximum (lev_eff, :187-188). Only the geometry
map is flat. No per-symbol risk-limit table is downloaded here (IDEATION-10 data gap 6 is the user's call): margins come
from what is on disk, namely the `mmr` field of the LQ2 site snapshots (data/research/lq2/site*/data/*.json, fetched at
each build) and the lake instruments' max_leverage (proxy 1 / (2 max_leverage), D-LQPX-MMR).

Read-only on everything operational: the archived desk snapshots (geometry.json), the LQ2 cache (copied once into
data/research/lqfollow/inputs/ with sha256, because the LQ2 site refresh rewrites it), LIQMAP's frozen derived files
(data/research/liqmap: deduplicated prints, flow_1m minute paths; sha256 checked), lake bars / OI / instruments. Outputs
go to data/research/lqfollow/ only (guarded, < 30 MB). Nothing is downloaded, deleted, started or stopped; config/, crates/,
risk.yaml, the engine, desk loops, the LQ2 fit, the map builder, the published LQ2 site and pinned functions are never
written. The live geometry.liq_map is imported read-only and called with its own keyword arguments (mmr, leverage).
"""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ai_trader.research.dchk9.common import origin_text  # noqa: F401  (origin reads, AC-1 / PS-1)
from ai_trader.research.tfrisk.stats import holm, sidak, two_part  # noqa: F401  (tested helpers, re-exported)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "lqfollow"
LIQMAP_OUT = ROOT / "data" / "research" / "liqmap"
LQ2 = ROOT / "data" / "research" / "lq2"
DESK = ROOT / "research" / "desk"
VERSION = "lqfollow.v1"
SEED = 20261229
N_BOOT = 2000
MIN = 60_000
H1 = 3_600_000
DAY = 86_400_000


def ms(y: int, m: int, d: int, h: int = 0, mi: int = 0) -> int:
    return int(datetime(y, m, d, h, mi, tzinfo=UTC).timestamp() * 1000)


def dt(t_ms: int) -> datetime:
    return datetime.fromtimestamp(int(t_ms) / 1000, UTC)


def iso(t_ms) -> str | None:
    return None if t_ms is None else dt(t_ms).strftime("%Y-%m-%dT%H:%M:%SZ")


AS_OF = ms(2026, 12, 29)                 # LIQMAP's AS_OF: every hour, print and snapshot ends before 2026-12-29 00:00 UTC
SNAP_SPLIT = ms(2026, 12, 19)            # LIQMAP's snapshot split: Part A = snapshots before 12-19 00:00 UTC, Part B = from it
PARTS = {"A": (ms(2026, 11, 1), SNAP_SPLIT), "B": (SNAP_SPLIT, AS_OF)}
FLAT_MMR = 0.005                         # geometry.LIQ_MMR (the printed map)
LEVERAGE = (10.0, 25.0, 50.0)            # geometry.LIQ_LEVERAGE
STEP = math.log1p(0.0025)                # geometry.LIQ_BIN_FRAC
MAP_MAX_AGE_MS = 60 * MIN                # REP-LQ4F map_for: the latest map at or before the hour's open, at most 60 min old
MIN_EXC = 0.001                          # REP-LQ4F: hours with ln excursion < 0.001 dropped
CALIPER = 0.25                           # REP-LQ4F placebo caliper on ln(excursion)
MATERIAL = 0.10                          # materiality margin in ln units (LIQMAP's NET margin for a geometry version)

# map versions replayed per (symbol, snapshot); "flat" must reproduce the printed bins exactly
VERSIONS = ("flat", "own", "proxy", "own_cap")
PRIMARY = ("own", "flat")                # AUD-LQMAP-MMR primary: d(own) - d(flat)


def part_of(t_ms) -> np.ndarray:
    t = np.asarray(t_ms, np.int64)
    o = np.full(t.shape, "", dtype=object)
    for k, (lo, hi) in PARTS.items():
        o[(t >= lo) & (t < hi)] = k
    return o


def proxy_mmr(max_leverage) -> float | None:
    """Bybit tier-1 MMR proxy 1 / (2 max_leverage) (D-LQPX-MMR); None if max_leverage is missing or not positive."""
    if max_leverage is None or not np.isfinite(max_leverage) or max_leverage <= 0:
        return None
    return 1.0 / (2.0 * float(max_leverage))


def capped_leverage(max_leverage, grid=LEVERAGE) -> tuple[float, ...]:
    """lq2.lev_eff on the geometry grid: each leverage layer capped at the symbol's max_leverage (equal weights kept)."""
    m = float(max_leverage) if max_leverage and np.isfinite(max_leverage) and max_leverage > 0 else max(grid)
    return tuple(min(L, max(1.0, m)) for L in grid)


def jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (datetime, date)):
        return x.isoformat()
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):
        try:
            return jsonable(x.item())
        except (ValueError, AttributeError):
            pass
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents and p != OUT.resolve():
        raise SystemExit(f"LQFOLLOW refuses to write {p}")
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
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


# ============================================================================ the paired statistic
def _cluster_index(day) -> tuple[np.ndarray, int]:
    ug, inv = np.unique(np.asarray(day), return_inverse=True)
    return inv, len(ug)


def paired_diff(d1: np.ndarray, day1: np.ndarray, d0: np.ndarray, day0: np.ndarray, B: int = N_BOOT, seed: int = SEED,
                material: float = MATERIAL) -> dict:
    """Delta = mean d (version 1) - mean d (version 0) on the same hours' days. UTC-day cluster bootstrap that resamples
    days JOINTLY for both versions (B draws; lb95 / ub95 = 5th / 95th percentiles; p = (1 + #{Delta* <= 0}) / (B + 1)).
    Pass iff lb95 > 0, p < 0.05 and Delta >= `material`; fail iff ub95 < `material` (any gain is immaterial).
    Needs >= 30 matched events per version and >= 5 days, else no verdict (inconclusive).
    Analytic companion: Delta over its linearised day-cluster SE (influence functions of both ratio means, CR1), one-sided
    p from Student-t with G - 1 degrees of freedom. Reported: paired t on per-day differences (days with both versions)."""
    from scipy import stats as st

    d1, d0 = np.asarray(d1, float), np.asarray(d0, float)
    day1, day0 = np.asarray(day1, np.int64), np.asarray(day0, np.int64)
    n1, n0 = len(d1), len(d0)
    days = np.unique(np.r_[day1, day0])
    base = {"n1": n1, "n0": n0, "days": int(len(days)), "material": material}
    if n1 < 30 or n0 < 30 or len(days) < 5:
        return {**base, "delta": None, "lb95": None, "ub95": None, "p": 1.0, "pass": False, "fail": False,
                "analytic": {"p": None}, "note": "fewer than 30 matched events per version or 5 days"}
    G = len(days)
    i1, i0 = np.searchsorted(days, day1), np.searchsorted(days, day0)
    s1 = np.bincount(i1, weights=d1, minlength=G)
    c1 = np.bincount(i1, minlength=G).astype(float)
    s0 = np.bincount(i0, weights=d0, minlength=G)
    c0 = np.bincount(i0, minlength=G).astype(float)
    m1, m0 = float(s1.sum() / c1.sum()), float(s0.sum() / c0.sum())
    delta = m1 - m0
    rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(B)]).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        D = (W @ s1) / (W @ c1) - (W @ s0) / (W @ c0)
    D = D[np.isfinite(D)]
    lb, ub = float(np.quantile(D, 0.05)), float(np.quantile(D, 0.95))
    p = float((1 + np.sum(D <= 0)) / (len(D) + 1))
    infl = (s1 - m1 * c1) / c1.sum() - (s0 - m0 * c0) / c0.sum()
    se = math.sqrt(float(infl @ infl) * G / max(G - 1, 1))
    t = delta / se if se > 0 else None
    p_an = float(st.t.sf(t, df=G - 1)) if t is not None else None
    both = (c1 > 0) & (c0 > 0)
    dd = s1[both] / c1[both] - s0[both] / c0[both]
    pt = None
    if len(dd) >= 3 and np.std(dd, ddof=1) > 0:
        tt = float(dd.mean() / (np.std(dd, ddof=1) / math.sqrt(len(dd))))
        pt = {"days": int(len(dd)), "mean": float(dd.mean()), "t": tt, "p": float(st.t.sf(tt, df=len(dd) - 1))}
    return {**base, "mean_d1": m1, "mean_d0": m0, "delta": delta, "lb95": lb, "ub95": ub, "p": p,
            "pass": bool(lb > 0 and p < 0.05 and delta >= material), "fail": bool(ub < material),
            "analytic": {"se": se, "t": t, "df": G - 1, "p": p_an}, "paired_t_days": pt}


def mean_day_boot(d: np.ndarray, day: np.ndarray, B: int = N_BOOT, seed: int = SEED) -> dict:
    """Mean of d with UTC-day bootstrap 5th / 95th percentiles (descriptive: each version's own d)."""
    d = np.asarray(d, float)
    if len(d) < 2:
        return {"n": len(d), "mean": float(d.mean()) if len(d) else None, "lb95": None, "ub95": None}
    inv, G = _cluster_index(day)
    s = np.bincount(inv, weights=d, minlength=G)
    c = np.bincount(inv, minlength=G).astype(float)
    rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(B)]).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = (W @ s) / (W @ c)
    m = m[np.isfinite(m)]
    return {"n": int(len(d)), "days": int(G), "mean": float(d.mean()), "lb95": float(np.quantile(m, 0.05)), "ub95": float(np.quantile(m, 0.95))}


# ============================================================================ captured appends to shared files (AC-1)
CAP = OUT / "append"


def _capture(path: Path, s0: int, name: str) -> None:
    with path.open("rb") as f:
        f.seek(s0)
        b = f.read()
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("LQFOLLOW",)) -> dict:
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


def registry_patch() -> dict:
    """Origin's registry in memory (the working-tree research/hypotheses.yaml lags origin; it is never edited here)."""
    import yaml

    from ai_trader.research import hypotheses as H

    reg = yaml.safe_load(origin_text("research/hypotheses.yaml"))["hypotheses"]
    H.registry = lambda: reg
    return reg


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    from ai_trader.research import hypotheses as H

    p = ROOT / "research" / "hypotheses_results.jsonl"
    s0 = p.stat().st_size
    m = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("tier3a_eligible", False)
    m.setdefault("run", True)
    m.setdefault("programme", "LQFOLLOW")
    m.setdefault("version", VERSION)
    row = H.record(hid, segment, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row


# ============================================================================ RB-1
PREMISE_STEPS = ("comparator", "repro", "counts", "pit", "sanity")


def gate(steps=PREMISE_STEPS) -> dict:
    """RB-1: refuse to run any test unless every premise output exists with all its checks passed."""
    res = {}
    for s in steps:
        name = f"premise_{s}.json"
        if not exists(name):
            raise SystemExit(f"LQFOLLOW RB-1: {name} missing (run the premise D-LQFOLLOW-P first)")
        r = load(name)
        bad = [k for k, v in (r.get("checks") or {}).items() if not v]
        if bad or not r.get("checks"):
            raise SystemExit(f"LQFOLLOW RB-1: {name} has failed or missing checks {bad}")
        res[s] = r
    return res
