"""LIQPIT common layer (block LIQPIT, registered b7f37f4): constants, paths, universes, inference helpers (Newey-West DM,
Clark-West, Holm, the block verdict rule), and diary capture. Pure numpy / polars; unit-tested offline (tests/test_liqpit.py).

Derived data go to data/research/liqpit/ (minute cache, hourly panel) and machine outputs to scratchpad/liqpit/out/;
the guard refuses data/lake and the irreplaceable option / tick history.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "data" / "research" / "liqpit"
MIN_DIR = DATA / "min"
OUT = ROOT / "scratchpad" / "liqpit" / "out"

AS_OF = datetime(2026, 12, 29, 2, 0, tzinfo=UTC)          # registered read time
DAY0 = datetime(2026, 11, 7, tzinfo=UTC)                  # first partition day
END = datetime(2026, 12, 29, tzinfo=UTC)                  # event_ts < END (last day 2026-12-28)
SPLIT = datetime(2026, 12, 1, tzinfo=UTC)                 # Part A < SPLIT <= Part B
DUP0, DUP1 = datetime(2026, 12, 9, tzinfo=UTC), datetime(2026, 12, 19, tzinfo=UTC)   # duplicate-collector window 12-09 .. 12-18
MS_H = 3_600_000
MS_M = 60_000
SEED = 20261229
FLOW_FILTERS = {"category": "linear", "venue": "bybit"}
MAX_LAG_S = 60.0                                          # fa.MAX_LAG_S (OF-CHUNK convention)

SECONDARIES = ("H-LIQ-3a", "H-LIQ-4", "H-LIQ-4f", "H-LIQ-5")

TIER_A = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "HYPEUSDT", "NEARUSDT", "1000PEPEUSDT", "ENAUSDT", "DOGEUSDT", "SUIUSDT",
          "TRUMPUSDT", "WLDUSDT", "UNIUSDT", "LINKUSDT", "BNBUSDT", "AAVEUSDT", "LITUSDT", "XAUTUSDT", "BEAMUSDT", "PUMPFUNUSDT")
_U66 = ("BTC ETH SOL XRP HYPE NEAR 1000PEPE ENA DOGE SUI TRUMP WLD UNI LINK BNB AAVE LIT BEAM PUMPFUN ADA AVAX LTC BCH DOT TRX "
        "ATOM ETC FIL XLM ZEC XMR ONDO INJ ARB TAO ZRO GRAM MON CARV MAVIA RENDER VIRTUAL WIF 1000BONK SHIB1000 CRV PENDLE LDO "
        "ETHFI OP STRK MNT TIA APT SEI KAS HBAR ALGO ICP PLUME GALA JUP PYTH RUNE ASTER WLFI")
U66 = tuple(f"{s}USDT" for s in _U66.split())
assert len(U66) == 66 and len(set(U66)) == 66


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def part_of(t_ms: np.ndarray) -> np.ndarray:
    """'A' for times before SPLIT, 'B' from SPLIT on."""
    return np.where(np.asarray(t_ms, np.int64) < ms(SPLIT), "A", "B")


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s or "/data/research/options" in s or "deribit_ticks" in s or "config/schema" in s:
        raise PermissionError(f"refusing to write {p}")
    return Path(p)


def out(name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    return guard(OUT / name)


def data(name: str) -> Path:
    DATA.mkdir(parents=True, exist_ok=True)
    return guard(DATA / name)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    return x


def save(name: str, obj) -> None:
    out(name).write_text(json.dumps(jsonable(obj), indent=1), encoding="utf-8")


def load(name: str):
    return json.loads(out(name).read_text(encoding="utf-8"))


# ====================================================================== inference
def nw_var(x: np.ndarray, lag: int) -> float:
    """Bartlett long-run variance (the FUNDR / POSFAC convention, divisor n)."""
    x = np.asarray(x, float)
    n = len(x)
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(v)


def dm(d: np.ndarray, lag: int) -> dict:
    """One-sided test of mean(d) > 0 with a Newey-West SE (normal p); HLN-corrected t with t(n-1) p reported.
    d = loss(baseline) - loss(challenger): positive = the challenger is better."""
    from scipy.stats import norm
    from scipy.stats import t as tdist

    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10:
        return {"n": int(n), "mean": None, "t": None, "p_one": None, "p_neg": None}
    v = nw_var(d, lag)
    t = float(d.mean() / math.sqrt(v / n)) if v > 0 else float("nan")
    h = lag + 1
    hln = math.sqrt(max((n + 1 - 2 * h + h * (h - 1) / n) / n, 1e-12))
    th = t * hln
    return {"n": int(n), "mean": float(d.mean()), "sd": float(d.std(ddof=1)), "t": t, "p_one": float(1 - norm.cdf(t)),
            "p_neg": float(norm.cdf(t)), "t_hln": th, "p_hln": float(1 - tdist.cdf(th, n - 1)), "lag": lag}


def clark_west(e_base: np.ndarray, e_big: np.ndarray, f_base: np.ndarray, f_big: np.ndarray, tid: np.ndarray, lag: int) -> dict:
    """Clark-West (2007) adjusted MSE difference for nested models, averaged per time id, NW one-sided t.
    e = realised - forecast; adj_i = e_base^2 - (e_big^2 - (f_base - f_big)^2)."""
    adj = e_base ** 2 - (e_big ** 2 - (f_base - f_big) ** 2)
    _, inv = np.unique(tid, return_inverse=True)
    s = np.bincount(inv, adj) / np.bincount(inv)
    return dm(s, lag)


def holm(p: dict) -> dict:
    """Holm step-down adjusted p values (monotone, capped at 1); None stays None."""
    items = sorted([(v, k) for k, v in p.items() if v is not None])
    m = len(items)
    o, run = {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        o[k] = run
    return {k: o.get(k) for k in p}


def part_verdict(mean, p_one, p_neg, p_adj=None) -> str:
    """Block rule per part: supports iff registered sign (mean > 0) with (adjusted) one-sided p < 0.05; contradicts iff the
    opposite sign with raw one-sided p < 0.05."""
    if mean is None or p_one is None:
        return "inconclusive"
    pa = p_one if p_adj is None else p_adj
    if mean > 0 and pa < 0.05:
        return "supports"
    if mean < 0 and p_neg is not None and p_neg < 0.05:
        return "contradicts"
    return "inconclusive"


def overall(va: str, vb: str) -> str:
    """Recorded verdict: supports iff both parts support; contradicts iff either part contradicts."""
    if va == "supports" and vb == "supports":
        return "supports"
    if "contradicts" in (va, vb):
        return "contradicts"
    return "inconclusive"


def sidak(p: float | None, n: int) -> float | None:
    if p is None:
        return None
    return float(1 - (1 - p) ** n)


def ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Minimum-norm least squares (registered: np.linalg.lstsq, rcond None)."""
    return np.linalg.lstsq(X, y, rcond=None)[0]


def qlike(rv: np.ndarray, h: np.ndarray) -> np.ndarray:
    r = rv / h
    return r - np.log(r) - 1.0


# ====================================================================== diary (own appended bytes captured for the commit)
def diary(kind: str, title: str, body: str, hyps=(), tags=("LIQPIT",)) -> dict:
    """ai_trader.research.diary.entry plus a copy of exactly the appended bytes under scratchpad/liqpit/diary/, so the commit
    appends them to the HEAD blobs without sweeping other agents' lines."""
    from ai_trader.core.time import now
    from ai_trader.research import diary as D

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    cap = guard(ROOT / "scratchpad" / "liqpit" / "diary")
    cap.mkdir(parents=True, exist_ok=True)
    with md.open("rb") as f:
        f.seek(s_md)
        with (cap / f"{md.name}.append").open("ab") as g:
            g.write(f.read())
    with ix.open("rb") as f:
        f.seek(s_ix)
        with (cap / "index.jsonl.append").open("ab") as g:
            g.write(f.read())
    return row
