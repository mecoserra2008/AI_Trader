"""PKTAUD shared pieces (IDEATION-8 2026-12-29h programme 3, charter v3): constants, the measured-cost table and its
sources, guarded writes, inference helpers, and the captured appends to the shared research files.

Ids: D-PKTAUD-0 (reproductions and counts), AUD-ER-MEAS (primary), AUD-PAPERFILL (secondary), and the exact checks
D-PK8-1..5, D-ER-1..3 (descriptive). Premise step D-PKTAUD-P is committed before the registration.

Principle 1: PKTAUD audits only the deterministic inputs the decision packet and the engine use (the rules shown, the card
numbers, the E[R] cost inputs, the paper fill model). It never evaluates an LLM decision.

Measurement only. Inputs are read-only: the Bybit lake (Lake.read_asof / market_frame), COSTAUD's 3 s cache
(data/research/costaud/c3) and turnover table, STOPTAPE's result files, journaled sessions (data/sessions), the paper book
(data/exec/paper_book), the live state (data/live/state.json, data/live/intents), research/rules.yaml. Derived data go to
data/research/pktaud/ (guarded). Nothing is downloaded or deleted. config/, crates/, the lake, the packet (decision.py),
playbook.py, the engine, desk loops and the pinned functions (regimes.label, research.biases, risk.sigma_shadow.realised,
scripts/meta_study.py) are imported at most, never edited.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "pktaud"
CAP = OUT / "append"
SESS = ROOT / "data" / "sessions"
VERSION = "pktaud.v1"
SEED = 20261229
N_BOOT = 2000
H1 = 3_600_000
DAY = 86_400_000
WEEK = 7 * DAY

AS_OF = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)          # fixed lake read time (reproducible)
CUT = datetime(2026, 7, 1, tzinfo=UTC)                     # research.knowledge_cutoff
C3_DAY0 = datetime(2026, 11, 7, tzinfo=UTC)
C3_END = datetime(2026, 12, 29, tzinfo=UTC)                # c3 cache covers [11-07, 12-29)
MONTH_SPLIT = datetime(2026, 12, 1, tzinfo=UTC)            # AUD-PAPERFILL Part A November < split <= Part B December

# ---- engine comparators (config/risk.yaml costs / paper_entry; reproduced in the premise step)
ENGINE = {"maker": 2.0, "taker": 5.5, "slip": 2.0, "peg_slip": 1.3}
PRIOR_NET_R = 0.10
LIVE_MIN_NET_ER = 0.10

# ---- measured costs (bp), with their sources (frozen at registration)
TIERS = ("liquid", "mid", "illiquid")
PEG_SLIP = {"liquid": 2.0, "mid": 3.5, "illiquid": 4.5}          # COSTAUD section 6 recommended peg slip in E[R]
TAKER_SLIP = {"liquid": 0.5, "mid": 2.0, "illiquid": 3.5}        # COSTAUD section 6 recommended market-leg slippage
OVERRIDE_MIN_BP = 5.0                                            # per-symbol override where the trailing month's mean > 5 bp
# tape-calibrated mean stop slip beyond the level (bp): liquid = mean of H-WS10-3's 5 coins (300 ms tape); mid / illiquid =
# STOPTAPE's pooled per-event mean of S over both months (data/research/stoptape/res_mid.json, res_il.json 'desc')
STOP_MEAN = {"liquid": (0.7934713980442228 + 0.8561910336256764 + 1.4833307746771505 + 0.8776951920670503 + 1.5790506782212215) / 5,
             "mid": (21167 * 3.255698320377072 + 134734 * 4.777748622372409) / 155901,
             "illiquid": (36608 * 3.896752501050648 + 364810 * 5.733159721778357) / 401418}
# measured mean peg cost per tier (COSTAUD section 3, pegged entry table) and the tape p99 stop slip (D-ER-2)
PEG_COST_MEAS = {"liquid": 1.75, "mid": 3.32, "illiquid": 4.17}
STOP_P99_TAPE = {"liquid": 17.90, "mid": 52.04, "illiquid": 51.59}   # liquid: max of H-WS10-3's 5 coin p99s; mid / illiquid: STOPTAPE December p99
STOP_P99_TRADFI = 21.0                                               # STOPTAPE TradFi p99 in US cash hours (the larger session figure)
TIER_RULES = (                                                      # config/risk.yaml live_small.tiers (spread not available historically)
    ("liquid", 10, 100e6), ("mid", 50, 20e6), ("illiquid", None, 3e6))
LIVE_CAPS = {"liquid": 200.0, "mid": 100.0, "illiquid": 50.0}
RISK_TO_STOP_USD = 1.30
MAX_LOSS_USD = 2.00

# ---- AUD-ER-MEAS / AUD-PAPERFILL margins (fixed in IDEATION-8)
ER_MARGIN = 0.02            # TOST margin, R per trade
PF_MARGIN = 0.5             # bp

FAMILY = "DESKAUD"
PRIMARY = "AUD-ER-MEAS"
SECONDARIES = ("AUD-PAPERFILL",)              # IDEATION-8's secondary
SECONDARIES_ALL = ("AUD-PAPERFILL", "AUD-PAPERSLIP")   # Holm set as registered (AUD-PAPERSLIP added from the premise)
D_IDS = ("D-PK8-1", "D-PK8-2", "D-PK8-3", "D-PK8-4", "D-PK8-5", "D-ER-1", "D-ER-2", "D-ER-3")
PILOT_SYMBOLS = ("PAXGUSDT", "XAUTUSDT", "XAUUSDT", "XAGUSDT")   # outside universe L with >= 295 days of lake history: the AUD-ER-MEAS SE pilot (never in the test)


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def week_of(t_ms: int) -> int:
    return int(t_ms) // WEEK


def day_of(t_ms: int) -> int:
    return int(t_ms) // DAY


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    bad = ("/data/lake", "/data/research/options", "deribit_ticks", "/config/", "/crates/", "/data/live/", "/data/exec/", "/data/sessions/",
           "/data/research/costaud/", "/data/research/stoptape/")
    if any(b in s for b in bad):
        raise PermissionError(f"refusing to write {p}")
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


# ============================================================================ cost primitives (unit-tested)
def tier_from(rank, turnover) -> str | None:
    """at-risk tier_for without the spread condition: first tier whose rank and turnover conditions hold (None: none)."""
    if rank is None or turnover is None or not np.isfinite(rank) or not np.isfinite(turnover):
        return None
    for name, max_rank, min_tv in TIER_RULES:
        if (max_rank is None or rank <= max_rank) and turnover >= min_tv:
            return name
    return None


def r_engine(side: int, entry: float, stop: float, exit_: float) -> float:
    """trend_sleeves.net_r with the engine's costs (peg entry), written out (the premise checks it equals the live function)."""
    c_in = (ENGINE["maker"] + ENGINE["peg_slip"]) / 1e4
    c_out = (ENGINE["taker"] + ENGINE["slip"]) / 1e4
    return (side * (exit_ - entry) - c_in * entry - c_out * exit_) / (abs(entry - stop) + entry * (c_in + c_out))


def r_measured(side: int, entry: float, stop: float, exit_: float, why: str, tier: str, slip_override: float | None = None) -> float:
    """Net R with the measured costs: entry maker + PEG_SLIP[tier]; exit taker + X, X = the tape-calibrated mean stop slip
    for stop exits, else the tier's taker slip (or the per-symbol override); the sizing denominator uses the engine's plan
    form (|entry - stop| + entry x (entry leg + taker + taker slip)) with the measured values."""
    sl = TAKER_SLIP[tier] if slip_override is None else float(slip_override)
    c_in = (ENGINE["maker"] + PEG_SLIP[tier]) / 1e4
    x = STOP_MEAN[tier] if why == "stop" else sl
    c_out_x = (ENGINE["taker"] + x) / 1e4
    c_out_p = (ENGINE["taker"] + sl) / 1e4
    return (side * (exit_ - entry) - c_in * entry - c_out_x * exit_) / (abs(entry - stop) + entry * (c_in + c_out_p))


def net_er_bracket(p: float, entry: float, stop: float, tp: float, entry_bps: float, exit_bps: float) -> float:
    """session.net_er for a bracket candidate with given leg costs (bp): p (td - cost) / (sd + cost) - (1 - p)."""
    cost = entry * (entry_bps + exit_bps) / 1e4
    sd, td = abs(entry - stop), abs(tp - entry)
    return p * (td - cost) / (sd + cost) - (1 - p)


def max_loss_usd(qty: float, entry: float, stop: float, maker: float, peg_slip: float, taker: float, stop_slip: float) -> float:
    """at-risk live.rs max_loss_usd = qty x (|e - s| + e (maker + peg slip) / 1e4 + s (taker + stop slip) / 1e4)."""
    return qty * (abs(entry - stop) + entry * (maker + peg_slip) / 1e4 + stop * (taker + stop_slip) / 1e4)


# ============================================================================ inference helpers (unit-tested)
def p_ge_boot(draws, thr: float) -> float:
    """Bootstrap p for H1 'stat > thr' ((1 + #draws <= thr) / (1 + B)); floor 1 / (B + 1)."""
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    return float((1 + np.sum(d <= thr)) / (1 + len(d)))


def p_le_boot(draws, thr: float) -> float:
    """Bootstrap p for H1 'stat < thr'."""
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    return float((1 + np.sum(d >= thr)) / (1 + len(d)))


def cluster_boot_means(y, g, reps: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Means of y under a cluster bootstrap over groups g (clusters drawn with replacement; mean = sum / count)."""
    y = np.asarray(y, float)
    g = np.asarray(g)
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


def tost(y, g, margin: float, reps: int = N_BOOT, seed: int = SEED) -> dict:
    """Equivalence test of |mean| < margin: cluster-bootstrap p = max(p of mean < margin, p of mean > -margin) and the
    analytic companion (CR1, t(G - 1)). Fail flag: the 5-95 % band lies entirely outside (-margin, margin)."""
    y = np.asarray(y, float)
    if len(y) == 0:
        return {"n": 0, "pass": False, "fail": False, "p": None, "p_analytic": None}
    d = cluster_boot_means(y, g, reps, seed)
    p_hi, p_lo = p_le_boot(d, margin), p_ge_boot(d, -margin)
    c = cr1_mean(y, g)
    if c["se"] and c["se"] > 0:
        pa_hi, pa_lo = t_sf((margin - c["mean"]) / c["se"], c["df"]), t_sf((c["mean"] + margin) / c["se"], c["df"])
    else:
        pa_hi = pa_lo = 0.0 if abs(c["mean"]) < margin else 1.0
    lo5, hi95 = float(np.percentile(d, 5)), float(np.percentile(d, 95))
    p = max(p_hi, p_lo)
    return {"n": int(len(y)), "G": c["G"], "mean": c["mean"], "se_cr1": c["se"], "boot_sd": float(d.std(ddof=1)), "lo5": lo5, "hi95": hi95,
            "p_upper": p_hi, "p_lower": p_lo, "p": p, "p_analytic": max(pa_hi, pa_lo), "pass": p < 0.05,
            "fail": (lo5 >= margin) or (hi95 <= -margin)}


def one_sided_gt(y, g, thr: float, reps: int = N_BOOT, seed: int = SEED) -> dict:
    """H1 mean > thr: cluster-bootstrap p (floor 1 / (B + 1)), p of mean < thr, CR1 analytic companion."""
    y = np.asarray(y, float)
    if len(y) == 0:
        return {"n": 0, "p_gt": None, "p_lt": None}
    d = cluster_boot_means(y, g, reps, seed)
    c = cr1_mean(y, g)
    pa = t_sf((c["mean"] - thr) / c["se"], c["df"]) if c["se"] else (0.0 if c["mean"] > thr else 1.0)
    return {"n": int(len(y)), "G": c["G"], "mean": c["mean"], "se_cr1": c["se"], "boot_sd": float(d.std(ddof=1)),
            "lo5": float(np.percentile(d, 5)), "hi95": float(np.percentile(d, 95)), "p_gt": p_ge_boot(d, thr), "p_lt": p_le_boot(d, thr),
            "p_gt_analytic": pa, "p_lt_analytic": 1.0 - pa}


# ============================================================================ origin's registry (record() patch) and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import subprocess

    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("PKTAUD",)) -> dict:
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
    m.setdefault("programme", "PKTAUD")
    m.setdefault("version", VERSION)
    reg = registry if registry is not None else origin_registry()
    old = H.registry
    H.registry = lambda: reg  # noqa: E731
    try:
        row = H.record(hid, segment, verdict, m, note=note, data=data)
    finally:
        H.registry = old
    _append("results.append", (json.dumps(row, default=float) + "\n").encode("utf-8"))
    return row
