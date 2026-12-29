"""DESKAUD-2 common layer: paths, guarded writes, time helpers, the live sector map and tier rule (Python ports of the live
code, cited by file:line), the shared statistics (Newey-West, two-way cluster SE, Holm, Sidak) and the record / diary
helpers that capture the appended bytes for the AC-1 commit. Unit-tested offline (tests/test_deskaud2.py).
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "data" / "research" / "deskaud2"
OUT = DATA / "out"
CAP = DATA / "append"

H1 = 3_600_000
DAY = 86_400_000
WEEK = 7 * DAY
SEED = 20261229


def ms(*a) -> int:
    return int(datetime(*a, tzinfo=UTC).timestamp() * 1000)


def dt(t_ms: int) -> datetime:
    return datetime.fromtimestamp(int(t_ms) / 1000, UTC)


def iso(t_ms) -> str | None:
    return None if t_ms is None else dt(t_ms).strftime("%Y-%m-%dT%H:%M:%SZ")


CUT = ms(2026, 7, 1)                                    # research.knowledge_cutoff
AS_OF = datetime(2026, 12, 29, 0, 0, tzinfo=UTC)        # lake reads for the historical arms (data end 2026-12-28 24:00)
DATA_END = ms(2026, 12, 29)

FAMILY = {"D-DESKAUD2-0": "OTHER", "H-AUD-SECT": "FORECAST", "H-AUD-FLD": "FORECAST", "H-AUD-TIERFLAP": "FORECAST",
          "H-AUD-DECAY": "FORECAST"}
PRIMARY = "H-AUD-SECT"
SECONDARIES = ("H-AUD-FLD", "H-AUD-TIERFLAP", "H-AUD-DECAY")


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    bad = ("/data/lake", "/data/research/options", "deribit_ticks", "/config/", "/data/research/costaud", "/data/research/dcx",
           "/data/research/relx", "/data/journal", "/data/live", "/data/models", "/data/desk", "/crates/", "/src/ai_trader/desk",
           "/src/ai_trader/live", "/src/ai_trader/field", "/src/ai_trader/risk")
    if any(b in s for b in bad):
        raise PermissionError(f"refusing to write {p}")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if math.isfinite(v) else None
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


def mondays(lo: int, hi: int) -> np.ndarray:
    """Monday 00:00 UTC instants in [lo, hi)."""
    d = dt(lo).replace(hour=0, minute=0, second=0, microsecond=0)
    d = d + timedelta(days=(7 - d.weekday()) % 7)
    out, t = [], int(d.timestamp() * 1000)
    while t < hi:
        if t >= lo:
            out.append(t)
        t += WEEK
    return np.asarray(out, np.int64)


def week_of(t_ms) -> np.ndarray:
    """Monday-anchored UTC week index (1970-01-05 was a Monday)."""
    return (np.asarray(t_ms, np.int64) - ms(1970, 1, 5)) // WEEK


# ====================================================================== live code ports
def effective_sectors(path: Path | None = None) -> dict[str, str]:
    """The live engine's sector map: crates/atx/src/live.rs:976-990 inserts config/sectors.yaml `sectors`, then
    `overrides` (later inserts win), so overrides > sectors (crates/at-risk/src/live.rs:97 documents it)."""
    import yaml

    y = yaml.safe_load((path or ROOT / "config" / "sectors.yaml").read_text(encoding="utf-8")) or {}
    m: dict[str, str] = {}
    for key in ("sectors", "overrides"):
        for k, v in (y.get(key) or {}).items():
            if isinstance(k, str) and isinstance(v, str):
                m[k] = v
    return m


def base_sectors(path: Path | None = None) -> dict[str, str]:
    import yaml

    y = yaml.safe_load((path or ROOT / "config" / "sectors.yaml").read_text(encoding="utf-8")) or {}
    return {k: v for k, v in (y.get("sectors") or {}).items() if isinstance(k, str) and isinstance(v, str)}


IGNORE_SECTORS = ("other",)                              # config/risk.yaml live_small.correlation.ignore_sectors
BTC = "BTCUSDT"
CORR_THR = 0.7                                           # risk.yaml correlation.threshold
CORR_W = 720                                             # window_hours
CORR_MIN_OBS = 300                                       # min_obs (fewer: unknown -> btc_beta, fail closed)


def clusters_of(symbol: str, sector: str | None, btc_corr: float | None) -> list[str]:
    """crates/at-risk/src/live.rs:645-655: 'sector:<s>' unless empty or ignored, plus 'btc_beta' when the symbol is BTC,
    the correlation is unknown, or it is above the threshold."""
    out = []
    if sector and sector not in IGNORE_SECTORS:
        out.append(f"sector:{sector}")
    if symbol == BTC or btc_corr is None or not math.isfinite(btc_corr) or btc_corr > CORR_THR:
        out.append("btc_beta")
    return out


TIERS = (  # config/risk.yaml:80-83 live_small.tiers (first tier whose every condition holds)
    {"name": "liquid", "max_rank": 10, "min_turnover_usd": 100e6, "max_spread_bps": 3.0},
    {"name": "mid", "max_rank": 50, "min_turnover_usd": 20e6, "max_spread_bps": 10.0},
    {"name": "illiquid", "max_rank": None, "min_turnover_usd": 3e6, "max_spread_bps": 30.0},
)
TIER_CODE = {"liquid": 0, "mid": 1, "illiquid": 2}       # -1 = none (refused: TooIlliquid)


def tier_for(rank, turnover, spread) -> np.ndarray:
    """Vectorised crates/at-risk/src/live.rs:240-241 tier_for: code of the first tier whose rank, turnover and spread
    conditions all hold; -1 = below every tier. NaN spread fails every spread condition (as a NaN comparison in Rust)."""
    r, tv, sp = (np.asarray(v, float) for v in (rank, turnover, spread))
    out = np.full(np.broadcast(r, tv, sp).shape, -1, np.int8)
    for i in range(len(TIERS) - 1, -1, -1):
        t = TIERS[i]
        ok = (tv >= t["min_turnover_usd"]) & (sp <= t["max_spread_bps"])
        if t["max_rank"] is not None:
            ok &= r <= t["max_rank"]
        out = np.where(ok, i, out).astype(np.int8)
    return out


def tier_rt(rank, turnover) -> np.ndarray:
    """Best tier allowed by the rank and turnover conditions alone (spread ignored); -1 if none."""
    return tier_for(rank, turnover, np.zeros(np.shape(np.asarray(rank, float))))


# ====================================================================== statistics
def nw_lrv(x: np.ndarray, lag: int) -> float:
    """Newey-West (Bartlett) long-run variance of x (demeaned)."""
    x = np.asarray(x, float)
    x = x - x.mean()
    T = len(x)
    v = float(x @ x) / T
    for k in range(1, min(lag, T - 1) + 1):
        v += 2.0 * (1.0 - k / (lag + 1.0)) * float(x[k:] @ x[:-k]) / T
    return v


def nw_mean(x: np.ndarray, lag: int) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return {"mean": float(x.mean()) if len(x) else float("nan"), "se": float("nan"), "n": int(len(x))}
    return {"mean": float(x.mean()), "se": math.sqrt(max(nw_lrv(x, lag), 0.0) / len(x)), "n": int(len(x))}


def norm_sf(z: float) -> float:
    return float(0.5 * math.erfc(z / math.sqrt(2.0)))


def t_sf(z: float, df: float) -> float:
    from scipy import stats

    return float(stats.t.sf(z, df)) if df and df > 0 else norm_sf(z)


def cluster2_mean(y, g1, g2) -> dict:
    """Mean of y with the Cameron-Gelbach-Miller two-way cluster-robust SE (V1 + V2 - V12, floored at max(V1, V2)
    if negative); df = min(G1, G2) - 1."""
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    y, g1, g2 = y[ok], np.asarray(g1)[ok], np.asarray(g2)[ok]
    n = len(y)
    if n < 3:
        return {"mean": float("nan"), "se": float("nan"), "n": int(n), "G1": 0, "G2": 0, "df": 0}
    m = float(y.mean())
    e = y - m

    def v(groups):
        _, inv = np.unique(groups, return_inverse=True)
        s = np.bincount(inv, weights=e)
        G = len(s)
        c = G / (G - 1) if G > 1 else 1.0
        return c * float(s @ s) / n ** 2, G

    v1, G1 = v(g1)
    v2, G2 = v(g2)
    pair = np.char.add(np.char.add(np.asarray(g1).astype(str), "|"), np.asarray(g2).astype(str))
    v12, _ = v(pair)
    var = v1 + v2 - v12
    if var <= 0:
        var = max(v1, v2)
    return {"mean": m, "se": math.sqrt(var), "n": int(n), "G1": int(G1), "G2": int(G2), "df": int(min(G1, G2) - 1)}


def holm(p: dict) -> dict:
    items = sorted([(v, k) for k, v in p.items() if v is not None])
    m = len(items)
    o, run = {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        o[k] = run
    return {k: o.get(k) for k in p}


def sidak(p: float | None, n: int) -> float | None:
    if p is None:
        return None
    p = min(max(float(p), 0.0), 1.0)
    return float(-math.expm1(n * math.log1p(-p))) if p < 1 else 1.0


def overall(*vs: str) -> str:
    """STD rule across segments: supports iff every segment supports; contradicts iff every segment contradicts."""
    if vs and all(v == "supports" for v in vs):
        return "supports"
    if vs and all(v == "contradicts" for v in vs):
        return "contradicts"
    return "inconclusive"


# ====================================================================== record / diary with captured appended bytes
def _capture(path: Path, s0: int, name: str) -> None:
    CAP.mkdir(parents=True, exist_ok=True)
    with path.open("rb") as f:
        f.seek(s0)
        with (CAP / name).open("ab") as g:
            g.write(f.read())


def diary(kind: str, title: str, body: str, hyps=(), tags=("DESKAUD2",)) -> dict:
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
    m.setdefault("programme", "DESKAUD-2")
    row = H.record(hid, segment, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row
