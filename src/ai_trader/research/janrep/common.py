"""JANREP (IDEATION-11 programme 2): later reads registered before any January 2027 data exists. Constants, frozen inputs
(session factors, the RV4HL base table, pinned source hashes), the 2026-2027 US-equity session map, the write guard.

Frozen at the JANREP premise commit. Outputs go to data/research/ideation11/janrep/ (guarded). Read-only on every input:
data/lake (Lake.read_asof), research/desk/<date>/<HHMM>/xs.json, data/journal/xvenue, data/research/{tfrisk, microrep,
pktaud, v1ccost} outputs. Nothing is downloaded, deleted, started or stopped; nothing live is touched."""

from __future__ import annotations

import hashlib
import inspect
import json
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from ai_trader.research.ideation11 import common as I

ROOT = I.ROOT
HERE = Path(__file__).resolve().parent
OUT = I.OUT / "janrep"
VERSION = "janrep.v1"
PROGRAMME = "JANREP"
SEED = 20261229
H1, DAY, MIN = 3_600_000, 86_400_000, 60_000
WEEK = 7 * DAY
NY = ZoneInfo("America/New_York")

FACTORS_FILE = HERE / "session_factors.json"
RV4HL_BASE_FILE = HERE / "rv4hl_base.json"
FACTORS_SHA256 = "1378aa882b2ad15f142af58bf52a30110abf664834bd4d41c7387cd7f99972b9"
RV4HL_BASE_SHA256 = "aed8b01e8fed38ca3acbc24901e6316b5358b3cc4c559fb18be7f3fc42574b31"

# ---- read dates and windows (IDEATION-11 2026-12-29k section 6, ids 2, 5, 16, 17)
READ = {"AUD-TFSIG-SESS-L": datetime(2027, 3, 2, tzinfo=UTC), "AUD-ER-FUND-L": datetime(2027, 8, 1, tzinfo=UTC),
        "TRT-BASISSD-L": datetime(2027, 2, 3, tzinfo=UTC), "TRT-RV4HL-L": datetime(2027, 2, 3, tzinfo=UTC)}
TFSIG_WIN = (datetime(2027, 1, 1, tzinfo=UTC), datetime(2027, 3, 1, tzinfo=UTC))
ER_WIN = (datetime(2027, 1, 1, tzinfo=UTC), datetime(2027, 7, 1, tzinfo=UTC))
ER_AS_OF = datetime(2027, 8, 1, tzinfo=UTC)               # lake read time of the AUD-ER-FUND-L walk; trades closed by then
BS_BASE = (datetime(2026, 12, 1, tzinfo=UTC), datetime(2027, 1, 1, tzinfo=UTC))
BS_TARGET = (datetime(2027, 1, 1, tzinfo=UTC), datetime(2027, 2, 1, tzinfo=UTC))
XV_JAN = (datetime(2027, 1, 1, tzinfo=UTC), datetime(2027, 2, 1, tzinfo=UTC))
XV_JAN_WARM = datetime(2026, 12, 31, 22, 0, tzinfo=UTC)   # 2 h of minutes before the window (trailing 60-min median, min 30)

# ---- decision constants (fixed here; TW-1: nothing tuned)
QLIKE_MATERIAL = 0.05                                     # nats per bar (AUD-TFSIG-SESS-L point condition)
CAL_BAND = (float(np.log(0.8)), float(np.log(1.25)))      # cash-hour realised / sigma_s^2 log ratio band
ER_MATERIAL = 0.02                                        # R per trade (AUD-ER-FUND's registered margin)
TRAIT_RHO_POINT, TRAIT_RHO_MIN = 0.5, 0.3                 # TRT-*-L: rho >= 0.5 with Fisher lb90 > 0.3; contra p(rho < 0.3) < 0.05
XV_TICK_BOUND = ("DOGE", "KAVA", "RARE", "SOL", "SOPH", "SUI", "XRP")   # D-XV-TICK (420b5c0), frozen arm list
N_BOOT = 2000

# ---- NYSE closures / early closes. 2026: tfrisk.common (NYSE press release). 2027 (Jan-Feb read window): New Year's Day
# Fri 01-01, Martin Luther King Jr. Day Mon 01-18, Washington's Birthday Mon 02-15 (the third Mondays of 2027; IDEATION-11's
# '01-19 / 02-16' are the 2026 dates). No early close falls in January-February 2027.
HOLIDAYS = frozenset({"2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03",
                      "2026-09-07", "2026-11-26", "2026-12-25", "2027-01-01", "2027-01-18", "2027-02-15"})
EARLY = frozenset({"2026-11-27", "2026-12-24"})


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def session_of(t_ms) -> np.ndarray:
    """tfrisk.common.session_of with the 2027 January-February NYSE closures added (identical on 2026 timestamps)."""
    out = []
    for t in np.asarray(t_ms, np.int64).ravel():
        d = datetime.fromtimestamp(int(t) / 1000, UTC).astimezone(NY)
        wd, mins = d.isoweekday(), d.hour * 60 + d.minute
        if (wd == 5 and mins >= 17 * 60) or wd == 6 or (wd == 7 and mins < 18 * 60):
            out.append("weekend")
            continue
        day = d.date().isoformat()
        if wd >= 6 or day in HOLIDAYS:
            out.append("closed_weekday")
            continue
        close = 13 * 60 if day in EARLY else 16 * 60
        if 9 * 60 + 30 <= mins < close:
            out.append("us_cash")
        elif 4 * 60 <= mins < 9 * 60 + 30 or close <= mins < 20 * 60:
            out.append("extended")
        else:
            out.append("closed_weekday")
    return np.array(out, dtype=object)


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def factors() -> dict:
    got = sha_file(FACTORS_FILE)
    if got != FACTORS_SHA256:
        raise SystemExit(f"JANREP: session_factors.json changed since registration ({got})")
    return json.loads(FACTORS_FILE.read_text(encoding="utf-8"))


def rv4hl_base() -> dict:
    got = sha_file(RV4HL_BASE_FILE)
    if got != RV4HL_BASE_SHA256:
        raise SystemExit(f"JANREP: rv4hl_base.json changed since registration ({got})")
    return json.loads(RV4HL_BASE_FILE.read_text(encoding="utf-8"))


def src_sha(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents and p != OUT.resolve():
        raise SystemExit(f"JANREP refuses to write {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(I.jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def log(*a) -> None:
    print(*a, flush=True)
