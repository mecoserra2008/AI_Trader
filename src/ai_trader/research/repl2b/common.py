"""REPL-2b shared pieces: the remainder of programme REPL-2 (IDEATION-5 2026-12-29e section 6.1, charter v3).

Ids: H-REP-FREAD-BN (+ -24H arm), H-REP-RSF-BN, H-REP-LQ4F-X, H-MEC-WICK (historical / clean-only), H-REP-PEGF (+ -RK) and
H-REP-BASIS-F (forward only), plus D-REPL2B-0 (reproductions, PIT and timing checks).

Measurement only. Inputs are read-only: Binance funding / 1m klines / bn1h (data/research/relx, data/research/casclong),
the lake (Lake.read_asof), recorded desk snapshots (research/desk), READAUD / COSTAUD derived files. Outputs go to
data/research/repl2b/ (guarded). Nothing is downloaded; config/, the lake, desk loops and crates are never written.

Binance filler rule: REPL-2's (repl2.common.filler_mask, registered in REPL2.yaml, fixed before any outcome). A 1m kline
row is filler when it lies in a run of >= 30 consecutive flat zero-volume zero-trade rows, or after the file's last row
with quote_vol > 0 (post-delisting tail). Here it is applied to every Binance file used:
  - bn1h: an hour is dropped when any of its 60 minutes is a filler row (its close may be stale);
  - Binance funding: a print is dropped when its settlement minute is a filler row or lies after the dead-tail start.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "repl2b"
BNF = ROOT / "data" / "research" / "relx" / "binance_funding"
BNK = ROOT / "data" / "research" / "relx" / "binance_klines_1m"
BN1H = ROOT / "data" / "research" / "casclong" / "bn1h"
DESK = ROOT / "research" / "desk"
MIN = 60_000
H1 = 3_600_000
DAY = 86_400_000
SEED = 20261229
VERSION = "repl2b.v1"


def ms(y: int, m: int, d: int, h: int = 0, mi: int = 0) -> int:
    return int(datetime(y, m, d, h, mi, tzinfo=UTC).timestamp() * 1000)


def utc(y: int, m: int, d: int, h: int = 0, mi: int = 0) -> datetime:
    return datetime(y, m, d, h, mi, tzinfo=UTC)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


CUT = ms(2026, 7, 1)                       # research.knowledge_cutoff

# ---- H-REP-FREAD-BN: Binance funding ends 2026-11-30 16:00 UTC (last settlement on disk); 7 d outcome => last HO origin 11-23
BNF_LAST_ORIGIN = ms(2026, 11, 23)
# ---- H-REP-RSF-BN: bn1h / klines end 2026-12-19 23:59 UTC
RSF_IS = (ms(2021, 7, 1), CUT)
RSF_HO = (CUT, ms(2026, 12, 20))


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents and p != OUT.resolve():
        raise SystemExit(f"REPL-2b refuses to write {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def out(name: str) -> Path:
    return guard(OUT / name)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, datetime):
        return x.isoformat()
    return x


def save(name: str, obj) -> Path:
    p = out(name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def log(*a) -> None:
    print(*a, flush=True)


# ============================================================================ Binance filler intervals (REPL-2's rule)
def filler_info(sym: str) -> dict:
    """Filler minutes of one Binance symbol under repl2.common.filler_mask: sorted filler minute indices (ms // 60000) of
    the run rows, the dead-tail start minute (None if no tail) and counts."""
    from ai_trader.research.repl2 import common as R2

    d = R2.read_raw(sym)
    if d.height == 0:
        return {"symbol": sym, "rows": 0, "run_minutes": np.array([], np.int64), "dead_from": None, "counts": {"rows": 0}}
    ts = d["ts"].to_numpy()
    mask, cnt = R2.filler_mask(ts, d["open"].to_numpy(), d["high"].to_numpy(), d["low"].to_numpy(), d["close"].to_numpy(),
                               d["volume"].to_numpy(), d["n_trades"].to_numpy(), d["quote_vol"].to_numpy())
    act = np.flatnonzero(d["quote_vol"].to_numpy() > 0)
    dead_from = int(ts[act[-1]] // MIN + 1) if len(act) and act[-1] < len(ts) - 1 else (None if len(act) else int(ts[0] // MIN))
    run_rows, _ = R2.filler_mask(ts, d["open"].to_numpy(), d["high"].to_numpy(), d["low"].to_numpy(), d["close"].to_numpy(),
                                 d["volume"].to_numpy(), d["n_trades"].to_numpy(), None)
    return {"symbol": sym, "rows": int(len(ts)), "run_minutes": (ts[run_rows] // MIN).astype(np.int64), "dead_from": dead_from,
            "first_minute": int(ts[0] // MIN), "last_minute": int(ts[-1] // MIN), "counts": cnt}


def drop_mask_minutes(minutes: np.ndarray, info: dict) -> np.ndarray:
    """True where a minute index is a filler run row or at / after the dead-tail start."""
    m = np.asarray(minutes, np.int64)
    bad = np.isin(m, info["run_minutes"])
    if info.get("dead_from") is not None:
        bad |= m >= info["dead_from"]
    return bad


def drop_mask_hours(hour_ms: np.ndarray, info: dict) -> np.ndarray:
    """True where a 1h bar (open ms) holds any filler minute or lies at / after the dead-tail start."""
    h = np.asarray(hour_ms, np.int64) // H1
    bad_h = np.unique(info["run_minutes"] * MIN // H1)
    bad = np.isin(h, bad_h)
    if info.get("dead_from") is not None:
        bad |= (np.asarray(hour_ms, np.int64) + H1) > info["dead_from"] * MIN
    return bad


# ============================================================================ inference helpers
def p_ge_boot(draws: np.ndarray, thr: float) -> float:
    """Bootstrap p for H0 'stat <= thr' vs H1 'stat > thr' ((1 + #draws <= thr) / (1 + B))."""
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    return float((1 + np.sum(d <= thr)) / (1 + len(d)))


def p_le_boot(draws: np.ndarray, thr: float) -> float:
    """Bootstrap p for H0 'stat >= thr' vs H1 'stat < thr'."""
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    return float((1 + np.sum(d >= thr)) / (1 + len(d)))


def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def binom_sf(k: int, n: int, p: float = 0.5) -> float:
    """P(X >= k) for X ~ Binomial(n, p) (exact)."""
    from scipy.stats import binom

    return float(binom.sf(k - 1, n, p)) if n > 0 else 1.0


def fisher_z_p(rho: float, n: int, rho0: float) -> float:
    """Analytic one-sided p of rho > rho0 (Fisher z, SE 1 / sqrt(n - 3))."""
    if rho is None or n is None or n < 5 or not np.isfinite(rho):
        return float("nan")
    r = min(max(rho, -0.999999), 0.999999)
    z = (math.atanh(r) - math.atanh(rho0)) * math.sqrt(n - 3)
    return norm_sf(z)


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


def overall(v_a: str, v_b: str) -> str:
    if v_a == "supports" and v_b == "supports":
        return "supports"
    if "contradicts" in (v_a, v_b):
        return "contradicts"
    return "inconclusive"


def two_seg(pass_a: bool, fail_a: bool, pass_b: bool, fail_b: bool) -> tuple[str, str, str]:
    """IS / Part A supports iff it passes, contradicts iff it fails; HO / Part B supports iff A supports and B passes,
    contradicts iff B fails; overall supports iff both, contradicts iff either."""
    va = "supports" if pass_a else "contradicts" if fail_a else "inconclusive"
    vb = "supports" if (va == "supports" and pass_b) else "contradicts" if fail_b else "inconclusive"
    return va, vb, overall(va, vb)


# ============================================================================ shared-file appends (captured, staged as LF)
CAP = OUT / "append"


def _capture(path: Path, s0: int, name: str) -> None:
    with path.open("rb") as f:
        f.seek(s0)
        b = f.read()
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("REPL2B",)) -> dict:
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
    m.setdefault("programme", "REPL-2b")
    m.setdefault("version", VERSION)
    row = H.record(hid, segment, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row
