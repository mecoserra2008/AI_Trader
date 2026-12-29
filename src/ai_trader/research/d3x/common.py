"""D3X shared pieces (IDEATION-6 2026-12-29f section 6.3, charter v3).

Question: the live D3 jump gate gives every symbol outside its 23-coin pool BTC's state (crates/at-risk/src/live.rs:449-452
falls back to GATE_FALLBACK_SYMBOL BTCUSDT; src/ai_trader/live/gates.py writes proxy entries = BTC self / release + the
symbol's own liquidation term). Does BTC's elevated state lift 5m jump rates in non-pool alts?

Ids: H-REP-D3PX-BN (primary; replication of H-AUD-D3 / H-REP-D3SE-BN on the fallback path), secondaries H-REP-D3PX-BN-CAL,
-RR and -LIQ (Holm), D-D3X-0 (reproductions, PIT and timing checks).

Data, read-only: Binance USDT-M 1m klines (data/research/relx/binance_klines_1m, end 2026-12-19 23:59 UTC) after REPL-2's
registered filler rule (repl2.common.filler_mask / read_klines, applied to every Binance file read), the release calendar,
and for the comparator reproduction only the live gate cache (data/live/gates_cache) and lake liquidations. Outputs go to
data/research/d3x/ (guarded). Nothing is downloaded; config/, the lake, the live gate, desk loops and crates are not written.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.repl2b.common import holm, jsonable, norm_sf, overall, sidak, two_seg  # noqa: F401

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "d3x"
COIN = OUT / "coin"
MIN = 60_000
H1 = 3_600_000
DAY = 86_400_000
SEED = 20261229
N_BOOT = 2000
VERSION = "d3x.v1"


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


CUT = ms(2026, 7, 1)                    # research.knowledge_cutoff
BN_END = ms(2026, 12, 20)               # Binance 1m klines end 2026-12-19 23:59 UTC
SERIES_LO = ms(2021, 1, 1)              # first day the state builder is asked for (it skips days with < 1 day of window rows)
SEG = {"IS": (ms(2022, 1, 1), CUT), "HO": (CUT, BN_END)}       # REPL-2's split
R21 = (ms(2021, 1, 1), ms(2022, 1, 1))  # descriptive robustness arm (a year REPL-2 never used)
PRESTATED = {"R_el": 2.0, "CAL": 0.75, "RR": 1.5, "LIQ": 1.75}


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents and p != OUT.resolve():
        raise SystemExit(f"D3X refuses to write {p}")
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


def universe() -> list[str]:
    """Non-pool, non-TradFi Binance perps with klines on disk (repl2.common.jmp_universe: 160 at the premise)."""
    from ai_trader.research.repl2 import common as R2

    return R2.jmp_universe()


# ============================================================================ inference helpers
def delta_ratio(num: np.ndarray, den: np.ndarray, theta0: float = 1.0) -> dict:
    """Analytic companion of R = sum(num) / sum(den) over day clusters (rows = days): delta method on ln R with the
    cluster sandwich (G / (G - 1) small-sample factor). z = (ln R - ln theta0) / se; p_gt = P(Z > z) (H1: R > theta0),
    p_lt = P(Z < z) (H1: R < theta0)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    G = len(num)
    a, b = num.sum(), den.sum()
    if G < 2 or a <= 0 or b <= 0:
        return {"se_ln": None, "z": None, "p_gt": None, "p_lt": None}
    e = num / a - den / b
    se = math.sqrt(G / (G - 1) * float(np.sum(e * e)))
    z = (math.log(a / b) - math.log(theta0)) / se if se > 0 else float("nan")
    return {"se_ln": se, "z": z, "p_gt": norm_sf(z), "p_lt": norm_sf(-z)}


def delta_rr(ye: np.ndarray, me: np.ndarray, yn: np.ndarray, mn: np.ndarray) -> dict:
    """Analytic companion of RR = (sum ye / sum me) / (sum yn / sum mn) over day clusters (rows = days)."""
    ye, me, yn, mn = (np.asarray(x, float) for x in (ye, me, yn, mn))
    G = len(ye)
    A, B, Cn, D = ye.sum(), me.sum(), yn.sum(), mn.sum()
    if G < 2 or min(A, B, Cn, D) <= 0:
        return {"se_ln": None, "z": None, "p_gt": None}
    e = ye / A - me / B - yn / Cn + mn / D
    se = math.sqrt(G / (G - 1) * float(np.sum(e * e)))
    z = math.log((A / B) / (Cn / D)) / se if se > 0 else float("nan")
    return {"se_ln": se, "z": z, "p_gt": norm_sf(z)}


def boot_rr(ye: np.ndarray, me: np.ndarray, yn: np.ndarray, mn: np.ndarray, B: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Day-cluster bootstrap draws of RR (rows = days holding any ok bin)."""
    ye, me, yn, mn = (np.asarray(x, float) for x in (ye, me, yn, mn))
    G = len(ye)
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for b in range(B):
        w = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
        a, bb, c, d = w @ ye, w @ me, w @ yn, w @ mn
        out[b] = (a / bb) / (c / d) if bb > 0 and c > 0 and d > 0 else np.nan
    return out


# ============================================================================ shared-file appends (captured, staged as LF)
CAP = OUT / "append"


def _capture(path: Path, s0: int, name: str) -> None:
    with path.open("rb") as f:
        f.seek(s0)
        b = f.read()
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("D3X",)) -> dict:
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
    m.setdefault("programme", "D3X")
    m.setdefault("version", VERSION)
    row = H.record(hid, segment, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row
