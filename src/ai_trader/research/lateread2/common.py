"""LATEREAD2 (IDEATION-12 2026-12-30a, programme 2): later reads registered before any 2027 data exists. Constants, read
dates and windows, the write guard (data/research/ideation12/lateread2/ only), JSON and hash helpers.

Frozen at the LATEREAD2 premise commit. Read-only on every input: data/lake (Lake.read_asof), data/archive/flow_3s,
research/desk/<date>/<HHMM>/xs.json, data/journal/xvenue, data/sessions, data/research/{microrep, xvbasis, costaud,
costsess, tfrep, mstape} outputs and scratchpad/surf/out (SURF's stored forecasts). data/research/options* and
deribit_ticks are never read. Nothing is downloaded, deleted, started or stopped; nothing live is touched."""

from __future__ import annotations

import hashlib
import inspect
import json
from datetime import UTC, datetime
from pathlib import Path

from ai_trader.research.ideation11.common import jsonable  # noqa: F401  (re-exported)

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "data" / "research" / "ideation12" / "lateread2"
VERSION = "lateread2.v1"
PROGRAMME = "LATEREAD2"
SEED = 20261230
N_BOOT = 2000
MIN, H1, DAY = 60_000, 3_600_000, 86_400_000

# ---- read dates (IDEATION-12 section 6, ids 3, 8, 13, 15, 16, 20); a read refuses before its date
READ = {"MEC-RV4-LEG-L": datetime(2027, 2, 3, tzinfo=UTC), "TRT-BASISCTR-L": datetime(2027, 2, 3, tzinfo=UTC),
        "REP-AS1-SPOT-L": datetime(2027, 2, 3, tzinfo=UTC), "AUD-PEGT-L": datetime(2027, 2, 3, tzinfo=UTC),
        "MEC-TFOPEN-SLIP-L": datetime(2027, 3, 2, tzinfo=UTC), "SURF-POOL-L": datetime(2027, 7, 2, tzinfo=UTC)}
PRIOR = {"MEC-RV4-LEG-L": 0.20, "TRT-BASISCTR-L": 0.20, "REP-AS1-SPOT-L": 0.20, "AUD-PEGT-L": 0.03, "MEC-TFOPEN-SLIP-L": 0.03, "SURF-POOL-L": 0.03}
FAMILY = {"MEC-RV4-LEG-L": "relative_value", "TRT-BASISCTR-L": "TRAIT", "REP-AS1-SPOT-L": "adverse_selection", "AUD-PEGT-L": "execution",
          "MEC-TFOPEN-SLIP-L": "DESKAUD", "SURF-POOL-L": "SURF"}

# ---- windows (UTC, [lo, hi))
JAN = (datetime(2027, 1, 1, tzinfo=UTC), datetime(2027, 2, 1, tzinfo=UTC))
XV_EXTRACT = (datetime(2026, 12, 31, 0, 0, tzinfo=UTC), datetime(2027, 2, 1, 1, 1, tzinfo=UTC))    # 24 h warm-up; t + 60 legs of 01-31 23:59
XV_DAYS = ["2026-12-31"] + [f"2027-01-{d:02d}" for d in range(1, 32)] + ["2027-02-01"]
BASIS_BASE = (datetime(2026, 12, 1, tzinfo=UTC), datetime(2027, 1, 1, tzinfo=UTC))
BASIS_TARGET = JAN
AS1_DAYS = (datetime(2026, 12, 31, tzinfo=UTC), datetime(2027, 2, 2, tzinfo=UTC))                  # 12-31 warm-up, 02-01 tail
PEGT_BUILD = (datetime(2026, 12, 31, tzinfo=UTC), datetime(2027, 2, 2, tzinfo=UTC))                # c3 days built (window overrun)
PEGT_LAG_MIN = 13                                                                                  # the measured median decided_at lag
TF_WIN = (datetime(2027, 1, 1, tzinfo=UTC), datetime(2027, 3, 1, tzinfo=UTC))
SURF_WIN = (datetime(2027, 1, 1, tzinfo=UTC), datetime(2027, 7, 1, tzinfo=UTC))                    # 08:00 UTC origins in the window
SURF_AS_OF = datetime(2027, 7, 2, tzinfo=UTC)

# ---- decision constants (inherited from the parents; TW-1: nothing tuned)
RV4_H0, RV4_MAT = 1.0, 2.0                   # MEC-RV4-LEG: p(mean > 1 bp) < 0.05 and mean >= 2 bp; contradicts iff p(mean < 2) < 0.05
AS1_H0, AS1_MAT = 0.0, 0.2                   # REP-AS1-SPOT: p(mean > 0) < 0.05 and mean >= 0.2 bp; contradicts iff p(mean < 0.2) < 0.05
PEGT_FILL_BAR, PEGT_COST_BAR = 0.03, 0.5     # AUD-PEGT: y_fill >= 0.03 or y_cost >= 0.5 bp
TF_OPEN, TF_RATIO_MIN, TF_CONTRA = (570, 575), 2.0, 1.25
TICK_BOUND = ("DOGE", "KAVA", "RARE", "SOL", "SOPH", "SUI", "XRP")   # D-XV-TICK (420b5c0) = XVBASIS's tick-bound list

MSTAPE_2027 = ROOT / "data" / "research" / "mstape" / "events_2027"   # the user's Jan-Feb 2027 extraction (data gap 4)
SURF_FC = ROOT / "scratchpad" / "surf" / "out"
SURF_PARAMS_FILE = HERE / "surf_params_1d.json"
SURF_PARAMS_SHA256 = "bb0a3f63a04b60a63698079a3b665acb30fcb66f9164643e486c884be3581209"   # frozen fitted 1d parameters (SURF results.json)


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def src_sha(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents and p != OUT.resolve():
        raise SystemExit(f"LATEREAD2 refuses to write {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def log(*a) -> None:
    print(*a, flush=True)
