"""MODELRISK shared pieces (IDEATION-6 2026-12-29f section 6.1, charter v3).

Ids: MRA-SIG-2 (primary) with MRA-SIG-2-CARD / -HOD / -QL, MRA-NN-3, MRA-NN-2, MRA-NNV2, MRA-REG-2 (historical or clean-only
internal split), MRA-TZ-3F, MRA-NN-3-L, MRA-NN-2-L (forward / later reads) and D-MODELRISK-0 (reproductions and PIT checks).

Measurement only. Inputs are read-only: lake bars (Lake.read_asof / Lake.bars via research.frame.market_frame), the live NN
journals (data/journal/live_nn, live_nn_v2), the sigma-shadow journal, the challenge-card records, session packets. Outputs go
to data/research/modelrisk/ (guarded). Nothing is downloaded or deleted; config/, the lake, desk loops, the packet, crates and
the DESKCAL-pinned functions (research.regimes.label, research.biases, risk.sigma_shadow.realised, scripts/meta_study.py) are
never written; regimes.label is imported read-only.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.repl2b.common import (  # noqa: F401  (shared, unit-tested helpers)
    DAY, H1, MIN, ROOT, binom_sf, holm, iso, jsonable, ms, norm_sf, overall, p_ge_boot, p_le_boot, sidak, two_seg, utc,
)

OUT = ROOT / "data" / "research" / "modelrisk"
CAP = OUT / "append"
VERSION = "modelrisk.v1"
SEED = 20261229
B_BOOT = 2000

UNIVERSE_L = ("BTCUSDT ETHUSDT SOLUSDT XRPUSDT DOGEUSDT ADAUSDT LINKUSDT LTCUSDT BCHUSDT AVAXUSDT DOTUSDT BNBUSDT "
              "TRXUSDT NEARUSDT ATOMUSDT ETCUSDT FILUSDT UNIUSDT AAVEUSDT XLMUSDT SUIUSDT ENAUSDT HYPEUSDT").split()

CUT = datetime(2026, 7, 1, tzinfo=UTC)                 # research.knowledge_cutoff
IS_START = datetime(2021, 7, 1, tzinfo=UTC)
READ_AS_OF = datetime(2026, 12, 29, 0, 0, tzinfo=UTC)  # lake read time of every historical test (origins need t + 24 h <= this)
REG_IS_START = datetime(2022, 1, 1, tzinfo=UTC)

# NN internal split (clean-only, live logs)
NN_A = (datetime(2026, 11, 13, tzinfo=UTC), datetime(2026, 12, 5, tzinfo=UTC))
NN_B = (datetime(2026, 12, 5, tzinfo=UTC), datetime(2026, 12, 29, 12, 0, tzinfo=UTC))
NN_LATER = (datetime(2027, 1, 1, tzinfo=UTC), datetime(2027, 4, 1, tzinfo=UTC))
NN_V1 = ROOT / "data" / "journal" / "live_nn"
NN_V2 = ROOT / "data" / "journal" / "live_nn_v2"


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents and p != OUT.resolve():
        raise SystemExit(f"MODELRISK refuses to write {p}")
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


def to_ms(t: datetime) -> int:
    return int(t.timestamp() * 1000)


# ============================================================================ inference helpers (MODELRISK-specific)
def block_weights(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Moving-block bootstrap multiplicities over n ordered units (blocks of `block` consecutive units, wrapped)."""
    if n <= 0:
        return np.zeros(0)
    k = int(math.ceil(n / block))
    starts = rng.integers(0, n, size=k)
    idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n] % n
    return np.bincount(idx, minlength=n).astype(float)


def sym_weights(n: int, rng: np.random.Generator) -> np.ndarray:
    return np.bincount(rng.integers(0, n, size=n), minlength=n).astype(float)


def nw_var_mean(x: np.ndarray, lag: int) -> float:
    """Newey-West (Bartlett) variance of the sample mean of x."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return float("nan")
    e = x - x.mean()
    g0 = float(e @ e) / n
    s = g0
    for k in range(1, min(lag, n - 1) + 1):
        s += 2.0 * (1.0 - k / (lag + 1.0)) * float(e[k:] @ e[:-k]) / n
    return s / n


def t_sf(t: float, df: int) -> float:
    from scipy.stats import t as T

    return float(T.sf(t, df))


def chi2_sf(x: float, df: int) -> float:
    from scipy.stats import chi2

    return float(chi2.sf(x, df))


# ============================================================================ shared-file appends (captured, staged as LF)
def _capture(path: Path, s0: int, name: str) -> None:
    with path.open("rb") as f:
        f.seek(s0)
        b = f.read()
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("MODELRISK",)) -> dict:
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
    m.setdefault("programme", "MODELRISK")
    m.setdefault("version", VERSION)
    row = H.record(hid, segment, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row
