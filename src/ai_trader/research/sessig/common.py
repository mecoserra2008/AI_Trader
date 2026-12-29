"""SESSIG shared pieces: paths, the write guard (data/research/sessig/ only), JSON helpers, the session map, frozen
session factors (TFRISK's published ratios, cross-fitted between segments), captured appends to shared files (results,
diary) for AC-1 commits.

Read-only on everything operational: data/lake (Lake.read_asof), data/research/tfrisk outputs, JANREP's frozen
session_factors.json (sha256-checked, never written). Nothing is downloaded, deleted, started or stopped. SPYUSDT is
excluded from every universe here."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ai_trader.research.dchk9.common import cited, origin_text  # noqa: F401  (origin reads for PS-1)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "sessig"
HERE = Path(__file__).resolve().parent
VERSION = "sessig.v1"
PROGRAMME = "SESSIG"
MIN = 60_000
H1 = 3_600_000
DAY = 86_400_000
WEEK = 7 * DAY
SEED = 20261230
N_BOOT = 2000
EXCLUDED = frozenset({"SPYUSDT"})
TRADFI_TYPES = ("stock", "ETF", "commodity", "forex")
COMMODITY = ("XAUUSDT", "XAGUSDT", "CLUSDT", "BZUSDT")
CLASSES = ("us_cash", "extended", "closed_weekday", "weekend")

# frozen inputs: JANREP's factor file (TFRISK clean-holdout ratios) and SESSIG's own copy of TFRISK's IS ratios
JANREP_FACTORS = ROOT / "src" / "ai_trader" / "research" / "janrep" / "session_factors.json"
JANREP_FACTORS_SHA256 = "1378aa882b2ad15f142af58bf52a30110abf664834bd4d41c7387cd7f99972b9"
FACTORS_FILE = HERE / "factors_crossfit.json"


def ms(y: int, m: int, d: int, h: int = 0, mi: int = 0) -> int:
    return int(datetime(y, m, d, h, mi, tzinfo=UTC).timestamp() * 1000)


def dt(t_ms: int) -> datetime:
    return datetime.fromtimestamp(int(t_ms) / 1000, UTC)


def iso(t_ms) -> str | None:
    return None if t_ms is None else dt(t_ms).strftime("%Y-%m-%dT%H:%M:%SZ")


# data cut (TFRISK's, so its ratios reproduce exactly): bars with event_ts < 2026-12-29 00:00 UTC known at 01:00 UTC
END = ms(2026, 12, 29)
READ_AS_OF = ms(2026, 12, 29, 1)
IS = (ms(2026, 3, 9), ms(2026, 7, 1))
HO = (ms(2026, 7, 1), END)
SEGMENTS = {"IS": IS, "HO": HO}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}
# TRT-TFSESS parts (clean holdout only) and the mark-trigger arm window (mark 1h bars from 2026-11-04 23:00 UTC)
TRT_A = (ms(2026, 11, 5), ms(2026, 12, 2))
TRT_B = (ms(2026, 12, 2), END)
MARK_FROM = ms(2026, 11, 5)


def jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return [jsonable(v) for v in x.tolist()]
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
        raise SystemExit(f"SESSIG refuses to write {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def exists(name: str) -> bool:
    return (OUT / name).exists()


def log(*a) -> None:
    print(*a, flush=True)


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ sessions
def session_of(t_ms) -> np.ndarray:
    """janrep.common.session_of (= tfrisk.common.session_of on 2026 timestamps, plus the 2027 Jan-Feb NYSE closures
    01-01, 01-18, 02-15), reused read-only."""
    from ai_trader.research.janrep.common import session_of as s

    return s(t_ms)


def tradfi_types(as_of_ms: int = READ_AS_OF) -> dict[str, str]:
    from ai_trader.research.tfrisk.common import tradfi_types as tt

    return {k: v for k, v in tt(as_of_ms).items() if k not in EXCLUDED}


def arm_of(sym: str, tf: dict) -> str:
    if sym in COMMODITY:
        return "commodity"
    if tf.get(sym) == "forex":
        return "forex"
    return "stock_etf"


# ------------------------------------------------------------------------------------------------ frozen factors
def janrep_factors() -> dict:
    got = sha_file(JANREP_FACTORS)
    if got != JANREP_FACTORS_SHA256:
        raise SystemExit(f"SESSIG: JANREP session_factors.json changed ({got})")
    return json.loads(JANREP_FACTORS.read_text(encoding="utf-8"))


def factors() -> dict:
    """Cross-fit factors frozen at the premise: {'IS': {arm: {class: f}}, 'HO': {...}} = TFRISK's published per-segment
    ratios exp(L). Cross-fitting: origins in segment s use the factors of the OTHER segment (crossfit_for(s))."""
    d = json.loads(FACTORS_FILE.read_text(encoding="utf-8"))
    return d


def crossfit_for(seg: str, fac: dict | None = None) -> dict:
    fac = fac or factors()
    return fac["factors"]["HO" if seg == "IS" else "IS"]


# ----------------------------------------------------------------------- captured appends to shared files (AC-1)
CAP = OUT / "append"


def _capture(path: Path, s0: int, name: str) -> None:
    with path.open("rb") as f:
        f.seek(s0)
        b = f.read()
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("SESSIG",)) -> dict:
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
    m.setdefault("programme", PROGRAMME)
    m.setdefault("version", VERSION)
    row = H.record(hid, segment, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row
