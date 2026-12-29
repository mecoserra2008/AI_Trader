"""TFREP shared pieces (IDEATION-10 2026-12-29j section 6 items 11, 14, 18, 19; programme TFREP; charter v3).

Question: do the day's mechanical survivors hold on Bybit's TradFi perps?
  REP-AS1-TF       H-AS1 (30 s mid markout after |OFI z| >= 2 candles is positive) on the TradFi books;
  REP-WS05-10-TF   H-REP-WS05-10-NP (a symbol's own R-FLOW-2 liquidation cluster raises its own 5m jump hazard over the
                   next hour) on TradFi liquidations, with a session-matched baseline added;
  MEC-TFOPEN-SLIP  stock / ETF perp stop slip in the first 5 minutes of the US cash session vs the rest of cash hours;
  REP-LQPX-TF      MEC-LQPX (the liquidation print is a bankruptcy price, beyond 20 bp of the 3 s mid) on TradFi prints.

Read-only on everything operational: data/lake (Lake.read_asof, one flow_3s day partition at a time), the frozen outputs
of UNTESTED-2 (data/research/untested2/f3), LIQGATE (data/research/liqgate), LIQCOST (data/research/liqcost), STOPTAPE
(data/research/stoptape, MSTAPE events) and COSTAUD (c3). Outputs go to data/research/tfrep/ only (guarded, < 50 MB).
Nothing is downloaded, deleted, started or stopped; config/, crates/, risk.yaml, the engine, desk loops and pinned
functions are never written. SPYUSDT is excluded from every universe here.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ai_trader.research.dchk9.common import origin_text  # noqa: F401  (origin reads, AC-1 / PS-1)
from ai_trader.research.tfrisk.common import HOLIDAYS, EARLY, NY  # noqa: F401  (2026 NYSE tables)
from ai_trader.research.tfrisk.stats import holm, sidak, two_part  # noqa: F401  (tested helpers, re-exported)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "tfrep"
LAKE = ROOT / "data" / "lake"
ARCHIVE = ROOT / "data" / "archive"
VERSION = "tfrep.v1"
SEED = 20261229
N_BOOT = 2000
MIN = 60_000
H1 = 3_600_000
DAY = 86_400_000
EXCLUDED = frozenset({"SPYUSDT"})


def ms(y: int, m: int, d: int, h: int = 0, mi: int = 0) -> int:
    return int(datetime(y, m, d, h, mi, tzinfo=UTC).timestamp() * 1000)


def dt(t_ms: int) -> datetime:
    return datetime.fromtimestamp(int(t_ms) / 1000, UTC)


def iso(t_ms) -> str | None:
    return None if t_ms is None else dt(t_ms).strftime("%Y-%m-%dT%H:%M:%SZ")


READ_AS_OF = ms(2026, 12, 29, 20)        # lake rows known by 2026-12-29 20:00 UTC (every target window ends at 12-29 00:00)

# The 36 TradFi perps the flow collector records (LIQGATE's flow_1m universe intersected with instruments symbol_type in
# {stock, ETF, commodity, forex}; the premise checks the list). SPYUSDT is not among them and is refused anyway.
TF_ALL = ("AAPLUSDT", "AMDSTOCKUSDT", "AVGOUSDT", "BZUSDT", "CLUSDT", "COINUSDT", "CORZUSDT", "CRCLUSDT", "CRWVUSDT",
          "EURUSDUSDT", "GDXUSDT", "GOOGLUSDT", "HOODUSDT", "IBITUSDT", "INTCUSDT", "IRENUSDT", "IWMUSDT", "MARAUSDT",
          "METAUSDT", "MSFTUSDT", "MSTRUSDT", "MUUSDT", "NVDAUSDT", "ORCLUSDT", "QQQUSDT", "SMHUSDT", "SOXLUSDT",
          "SPCXUSDT", "TLTUSDT", "TSLAUSDT", "TSMUSDT", "USDJPYUSDT", "UVXYUSDT", "XAGUSDT", "XAUUSDT", "XLEUSDT")
DEAD_BOOKS = ("CORZUSDT", "MARAUSDT")    # COSTAUD: untradeable books (excluded from REP-AS1-TF only, as the spec says)
TF_AS1 = tuple(s for s in TF_ALL if s not in DEAD_BOOKS)
COMMODITY = ("BZUSDT", "CLUSDT", "XAGUSDT", "XAUUSDT")
FOREX = ("EURUSDUSDT", "USDJPYUSDT")
assert not (set(TF_ALL) & EXCLUDED)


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
        raise SystemExit(f"TFREP refuses to write {p}")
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
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------------------------------------- sessions (vectorised)
SLOT = 30 * MIN                          # every session boundary (04:00, 09:30, 13:00, 16:00, 17:00, 18:00, 20:00 ET) is on a 30-min slot


def _session_one(t: int) -> str:
    """tfrisk.common.session_of for one instant (the same rule, kept local so the slot cache below can call it)."""
    d = datetime.fromtimestamp(int(t) / 1000, UTC).astimezone(NY)
    wd, mins = d.isoweekday(), d.hour * 60 + d.minute
    if (wd == 5 and mins >= 17 * 60) or wd == 6 or (wd == 7 and mins < 18 * 60):
        return "weekend"
    day = d.date().isoformat()
    if wd >= 6 or day in HOLIDAYS:
        return "closed_weekday"
    close = 13 * 60 if day in EARLY else 16 * 60
    if 9 * 60 + 30 <= mins < close:
        return "us_cash"
    if 4 * 60 <= mins < 9 * 60 + 30 or close <= mins < 20 * 60:
        return "extended"
    return "closed_weekday"


def session_of(t_ms) -> np.ndarray:
    """tfrisk.common.session_of, evaluated once per 30-minute UTC slot (all boundaries fall on slot edges; ET offsets are
    whole hours) and mapped back; equal to the per-instant rule (tests/test_tfrep.py)."""
    t = np.asarray(t_ms, np.int64).ravel()
    if len(t) == 0:
        return np.array([], dtype=object)
    slot = t // SLOT
    u, inv = np.unique(slot, return_inverse=True)
    lab = np.array([_session_one(int(s) * SLOT) for s in u], dtype=object)
    return lab[inv]


def et_minutes(t_ms) -> np.ndarray:
    """Minutes after midnight New York time (vectorised per 30-min slot, exact within the slot)."""
    t = np.asarray(t_ms, np.int64).ravel()
    if len(t) == 0:
        return np.array([], dtype=np.int64)
    slot = t // SLOT
    u, inv = np.unique(slot, return_inverse=True)
    base = np.array([(lambda d: d.hour * 60 + d.minute)(datetime.fromtimestamp(int(s) * SLOT / 1000, UTC).astimezone(NY)) for s in u],
                    dtype=np.int64)
    return base[inv] + (t - slot * SLOT) // MIN


# ----------------------------------------------------------------------- captured appends to shared files (AC-1)
CAP = OUT / "append"


def _capture(path: Path, s0: int, name: str) -> None:
    with path.open("rb") as f:
        f.seek(s0)
        b = f.read()
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("TFREP",)) -> dict:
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
    m.setdefault("programme", "TFREP")
    m.setdefault("version", VERSION)
    row = H.record(hid, segment, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row


# ---------------------------------------------------------------------------------------------- RB-1
def gate(steps=("repro", "counts", "sanity", "power")) -> dict:
    """RB-1: refuse to run any test unless every premise output exists with all its checks passed."""
    out = {}
    for s in steps:
        name = f"premise_{s}.json"
        if not exists(name):
            raise SystemExit(f"TFREP RB-1: {name} missing (run the premise D-TFREP-P first)")
        r = load(name)
        bad = [k for k, v in (r.get("checks") or {}).items() if not v]
        if bad or not r.get("checks"):
            raise SystemExit(f"TFREP RB-1: {name} has failed or missing checks {bad}")
        out[s] = r
    return out
