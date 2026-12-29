"""RULELIVE shared pieces (IDEATION-7 2026-12-29g section 6.3 / 6.5 / 6.6 / 6.9 and section 7, charter v3).

Ids: RL-RB1-1H (primary), RL-RB2-1H, REP-RB1-BN, RL-PX2-TREND (secondaries, Holm), D-RULELIVE-P (premise), D-RULELIVE-0
(reproductions) and the 13 exact checks D-RL-PKT-1..5, D-RL-RULE-1..8 (descriptive).

Measurement only. Inputs are read-only: Binance USDT-M 1m klines and 5m metrics (data/research/relx) after REPL-2's
registered filler rule (repl2.common.filler_mask), the Bybit lake (Lake.read_asof / market_frame), journaled decision
sessions (data/sessions), research/rules.yaml, the bias-ledger vetoes. Derived data go to data/research/rulelive/
(guarded). Nothing is downloaded; config/, the lake, rules.yaml, playbook.py, the packet, the gate and desk code are not
written. Pinned functions (regimes.label, research.biases, risk.sigma_shadow.realised, scripts/meta_study.py) are
imported, never edited.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.repl2b.common import holm, jsonable, norm_sf, overall, sidak, two_seg  # noqa: F401

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "rulelive"
BN = OUT / "bn"                        # Binance 1h cache (one parquet per symbol) + 4h OI
H1 = 3_600_000
H4 = 4 * H1
MIN = 60_000
DAY = 86_400_000
SEED = 20261229
N_BOOT = 2000
VERSION = "rulelive.v1"


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


def utc(y: int, m: int, d: int, h: int = 0) -> datetime:
    return datetime(y, m, d, h, tzinfo=UTC)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


CUT = ms(2026, 7, 1)                   # research.knowledge_cutoff
BN_END = ms(2026, 12, 20)              # Binance 1m klines end 2026-12-19 23:59 UTC (first minute not on disk)
BYBIT_AS_OF = utc(2026, 12, 29, 12)    # fixed lake read time for the Bybit arms (reproducible)
SEG_NAMES = {"IS": "llm_in_sample", "HO": "clean_holdout"}


def seg_of_ms(t_ms: int) -> str:
    return "IS" if int(t_ms) < CUT else "HO"


def week_of_ms(t_ms: int) -> str:
    return datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%G-%V")


def month_of_ms(t_ms: int) -> str:
    return datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m")


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents and p != OUT.resolve():
        raise SystemExit(f"RULELIVE refuses to write {p}")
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


# ============================================================================ inference helpers
def cluster_mean_t(x: np.ndarray, g: np.ndarray) -> dict:
    """Mean with a cluster-robust (CR1) SE over groups g; z = mean / se; p_lt = P(Z < z) (H1: mean < 0),
    p_gt = P(Z > z)."""
    x = np.asarray(x, float)
    g = np.asarray(g)
    n = len(x)
    if n < 2:
        return {"n": n, "mean": float(x.mean()) if n else None, "se": None, "z": None, "p_lt": None, "p_gt": None, "clusters": 0}
    m = float(x.mean())
    _, inv = np.unique(g, return_inverse=True)
    G = int(inv.max()) + 1
    s = np.bincount(inv, weights=x - m, minlength=G)
    var = G / (G - 1) * float(np.sum(s * s)) / n ** 2 if G > 1 else float("nan")
    se = math.sqrt(var) if var > 0 else float("nan")
    z = m / se if se and np.isfinite(se) and se > 0 else float("nan")
    return {"n": n, "clusters": G, "mean": m, "se": se, "z": z, "p_lt": norm_sf(-z) if np.isfinite(z) else None,
            "p_gt": norm_sf(z) if np.isfinite(z) else None}


def cluster_boot_means(x: np.ndarray, g: np.ndarray, B: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Bootstrap draws of the mean of x, resampling whole clusters g with replacement."""
    x = np.asarray(x, float)
    _, inv = np.unique(np.asarray(g), return_inverse=True)
    G = int(inv.max()) + 1 if len(inv) else 0
    if G == 0:
        return np.full(B, np.nan)
    S = np.bincount(inv, weights=x, minlength=G)
    C = np.bincount(inv, minlength=G).astype(float)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(G, np.full(G, 1.0 / G), size=B).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (w @ S) / (w @ C)


def p_lt0(draws: np.ndarray, thr: float = 0.0) -> float:
    """Bootstrap p for H1 'stat < thr': (1 + #draws >= thr) / (1 + B) (floor 1 / 2001)."""
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    return float((1 + np.sum(d >= thr)) / (1 + len(d)))


def p_gt0(draws: np.ndarray, thr: float = 0.0) -> float:
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    return float((1 + np.sum(d <= thr)) / (1 + len(d)))


def ci(draws: np.ndarray) -> tuple[float | None, float | None]:
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    if not len(d):
        return None, None
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def cluster_boot_quantile(x: np.ndarray, g: np.ndarray, q: float = 0.5, B: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Bootstrap draws of the q-quantile of x, resampling whole clusters g."""
    x = np.asarray(x, float)
    _, inv = np.unique(np.asarray(g), return_inverse=True)
    G = int(inv.max()) + 1 if len(inv) else 0
    if G == 0:
        return np.full(B, np.nan)
    order = np.argsort(inv, kind="stable")
    xs, gs = x[order], inv[order]
    starts = np.r_[0, np.flatnonzero(np.diff(gs)) + 1]
    groups = [xs[a:b] for a, b in zip(starts, np.r_[starts[1:], len(xs)], strict=True)]
    rng = np.random.default_rng(seed)
    out_ = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, G, G)
        out_[b] = np.quantile(np.concatenate([groups[i] for i in pick]), q)
    return out_


def cluster_prop_z(ind: np.ndarray, g: np.ndarray, p0: float = 0.5) -> dict:
    """Analytic companion for a median claim: share of ind (0/1) vs p0 with a CR1 cluster SE; p_gt = P(Z > z)."""
    r = cluster_mean_t(np.asarray(ind, float) - p0, g)
    return {"share": None if r["mean"] is None else r["mean"] + p0, "se": r["se"], "z": r["z"], "p_gt": r["p_gt"], "n": r["n"],
            "clusters": r["clusters"]}


# ============================================================================ shared-file appends (captured, staged as LF)
CAP = OUT / "append"


def _capture(path: Path, s0: int, name: str) -> None:
    with path.open("rb") as f:
        f.seek(s0)
        b = f.read()
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("RULELIVE",)) -> dict:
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
    m.setdefault("programme", "RULELIVE")
    m.setdefault("version", VERSION)
    row = H.record(hid, segment, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row
