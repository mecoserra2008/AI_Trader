"""FWDREP shared definitions (block FWDREP, research/hypotheses_pending/FWDREP.yaml): forward windows, read dates, the
frozen symbol lists, the write guard, the read guards (date, pinned files, reproduction passed) and Holm.

Frozen at registration. Never writes to data/lake (the guard refuses it). Every lake read is Lake.read_asof (point in
time). Derived data: data/research/fwdrep/ (git-ignored). Committed reference data: research/hypotheses_pending/
FWDREP_frozen.json (written once by fwdrep.repro on pre-registration data) and FWDREP_pins.json (sha256 of every file the
reads execute, LF-normalised, plus the sha256 of FWDREP_frozen.json).
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "fwdrep"
TF3 = OUT / "tf3"                      # flow_3s LINEAR, the 35 TradFi perps, COSTAUD's c3 format, one file per UTC day
S3 = OUT / "s3"                        # flow_3s SPOT, the 20 pairs, COSTAUD's c3 format, one file per UTC day
PENDING = ROOT / "research" / "hypotheses_pending"
FROZEN_JSON = PENDING / "FWDREP_frozen.json"
PINS_JSON = PENDING / "FWDREP_pins.json"
ALPHA = 0.05
SEED = 20261229

HID_WICK = "H-FWDREP-WICK"
HID_MARKGAP = "H-FWDREP-MARKGAP"
HID_TFPEG = "H-FWDREP-TFPEG"
HID_CSPOT = "H-FWDREP-CSPOT"
IDS = (HID_WICK, HID_MARKGAP, HID_TFPEG, HID_CSPOT)

# ---------------------------------------------------------------- forward windows (every outcome is at or after JAN1)
JAN1 = datetime(2027, 1, 1, tzinfo=UTC)
FEB1 = datetime(2027, 2, 1, tzinfo=UTC)
MAR1 = datetime(2027, 3, 1, tzinfo=UTC)
COST_SPLIT = datetime(2027, 1, 16, tzinfo=UTC)      # TFPEG / CSPOT halves: A = Jan 1-15, B = Jan 16-31 (decision time t)
WICK_PARTS = {"jan": (JAN1, FEB1), "feb": (FEB1, MAR1)}   # entry time of the 1h stop units
WICK_LAST_BAR = datetime(2027, 3, 4, 3, tzinfo=UTC)  # last path bar (open time) of the last entry (Feb 28 23:00 + 76 h)
WICK_READ = date(2027, 3, 5)                         # H-FWDREP-WICK and H-FWDREP-MARKGAP read on or after
COST_READ = date(2027, 2, 3)                         # H-FWDREP-TFPEG and H-FWDREP-CSPOT read on or after

# ---------------------------------------------------------------- extraction (the daily loop the desk adds)
EXTRACT_FIRST = date(2027, 1, 1)
EXTRACT_LAST = date(2027, 1, 31)
EXTRACT_BACKSTOP = date(2027, 2, 15)                 # the loop stops trying after this day
READY_LAG = timedelta(hours=2)                       # a UTC day is extracted once now >= day end + 2 h

# ---------------------------------------------------------------- frozen symbol lists (COSTREP c4e1aa2 / 091d01a)
# H-REP-TFPEG's 35 TradFi perps: COSTAUD's TradFi set (cls tradfi in its frozen taker file) minus CORZUSDT, MARAUSDT.
TF_SYMBOLS = (
    "AAPLUSDT", "AMDSTOCKUSDT", "AVGOUSDT", "BZUSDT", "CLUSDT", "COINUSDT", "CRCLUSDT", "CRWVUSDT", "EURUSDUSDT", "GDXUSDT",
    "GOOGLUSDT", "HOODUSDT", "IBITUSDT", "INTCUSDT", "IRENUSDT", "IWMUSDT", "METAUSDT", "MSFTUSDT", "MSTRUSDT", "MUUSDT",
    "NVDAUSDT", "ORCLUSDT", "QQQUSDT", "SMHUSDT", "SOXLUSDT", "SPCXUSDT", "SPYUSDT", "TLTUSDT", "TSLAUSDT", "TSMUSDT",
    "USDJPYUSDT", "UVXYUSDT", "XAGUSDT", "XAUUSDT", "XLEUSDT",
)
TF_EXCLUDE = ("CORZUSDT", "MARAUSDT")
# H-REP-COST-SPOT's 20 spot pairs (lake flow_3s spot, the collector's Tier-A spot streams).
SPOT_PAIRS = (
    "AAVEUSDT", "BEAMUSDT", "BNBUSDT", "BTCUSDT", "DOGEUSDT", "ENAUSDT", "ETHUSDT", "HYPEUSDT", "LINKUSDT", "LITUSDT",
    "NEARUSDT", "PEPEUSDT", "PUMPUSDT", "SOLUSDT", "SUIUSDT", "TRUMPUSDT", "UNIUSDT", "WLDUSDT", "XAUTUSDT", "XRPUSDT",
)

# Every file the reads execute. The read refuses if any differs (LF-normalised sha256) from FWDREP_pins.json.
FROZEN_FILES = (
    "src/ai_trader/research/fwdrep/common.py",
    "src/ai_trader/research/fwdrep/wick.py",
    "src/ai_trader/research/fwdrep/cost.py",
    "src/ai_trader/research/fwdrep/extract.py",
    "src/ai_trader/research/fwdrep/repro.py",
    "src/ai_trader/research/repl2b/wick.py",
    "src/ai_trader/research/repl2b/common.py",
    "src/ai_trader/research/readaud/mark.py",
    "src/ai_trader/research/readaud/common.py",
    "src/ai_trader/research/risktrt/markgap.py",
    "src/ai_trader/research/risktrt/common.py",
    "src/ai_trader/research/costaud/measure.py",
    "src/ai_trader/research/costaud/common.py",
    "src/ai_trader/research/costaud/build.py",
    "src/ai_trader/research/costtrt/common.py",
    "src/ai_trader/research/costrep/common.py",
    "src/ai_trader/research/costrep/build.py",
    "src/ai_trader/research/repl2b/pegf.py",
)


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def guard(p: Path) -> Path:
    """Refuse any write outside data/research/fwdrep (never data/lake, never another programme's folder)."""
    p = Path(p).resolve()
    out = OUT.resolve()
    if (out not in p.parents and p != out) or (ROOT / "data" / "lake").resolve() in p.parents:
        raise PermissionError(f"FWDREP writes only under {OUT}: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (datetime, date)):
        return x.isoformat()
    return x


def write_json(name: str, obj: Any) -> Path:
    p = guard(OUT / name)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(jsonable(obj), f, indent=1, default=str)
    return p


def load_json(name: str) -> Any:
    p = OUT / name
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def today_utc(today: date | None = None) -> date:
    return today or datetime.now(UTC).date()


def refuse(hid: str, msg: str) -> None:
    raise SystemExit(f"{hid}: the read refuses: {msg}")


def file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def current_pins() -> dict:
    return {"files": {rel: file_hash(ROOT / rel) for rel in FROZEN_FILES}, "frozen_json": file_hash(FROZEN_JSON) if FROZEN_JSON.is_file() else None}


def check_pins(hid: str, pins_path: Path = PINS_JSON) -> None:
    """The read refuses if any pinned file (or the frozen reference data) changed since the registration."""
    if not pins_path.is_file():
        refuse(hid, f"{pins_path.name} is missing")
    want = json.loads(pins_path.read_text(encoding="utf-8"))
    got = current_pins()
    bad = [rel for rel, h in want["files"].items() if got["files"].get(rel) != h]
    if want.get("frozen_json") != got["frozen_json"]:
        bad.append(FROZEN_JSON.name)
    if bad:
        refuse(hid, f"changed since the registration (restore them from the registration commit): {bad}")


def frozen() -> dict:
    return json.loads(FROZEN_JSON.read_text(encoding="utf-8"))


def check_date(hid: str, earliest: date, today: date | None = None) -> date:
    t = today_utc(today)
    if t < earliest:
        refuse(hid, f"it reads on or after {earliest}; today is {t}")
    return t


def check_repro(hid: str, key: str) -> None:
    """RB-1: the read refuses unless fwdrep.repro ran on pre-registration data and the id's reproduction passed."""
    r = load_json("repro.json")
    if not r or not (r.get(key) or {}).get("pass"):
        refuse(hid, f"the pre-registration reproduction '{key}' has not passed (run python -m ai_trader.research.fwdrep.repro)")


# ---------------------------------------------------------------- statistics
def holm(p: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p values (verbatim from fwdreg.common)."""
    items = sorted(((k, v) for k, v in p.items() if v is not None and np.isfinite(v)), key=lambda kv: kv[1])
    m = len(items)
    out, run = {}, 0.0
    for i, (k, v) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    return out


def fisher_p_gt(rho: float | None, n: int, bar: float) -> float | None:
    """Analytic one-sided p of Spearman > bar: Fisher z with the Bonett-Wright SE sqrt((1 + rho^2 / 2) / (n - 3))."""
    from scipy.stats import norm

    if rho is None or not np.isfinite(rho) or n < 5:
        return None
    r = min(max(rho, -0.999999), 0.999999)
    se = math.sqrt((1 + r * r / 2) / max(n - 3, 1))
    return float(norm.sf((math.atanh(r) - math.atanh(bar)) / se))
