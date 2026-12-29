"""STOPTAIL shared pieces (block STOPTAIL in research/hypotheses.yaml; charter v3, META2 rule 2).

The lead (post hoc, STOPTAPE section 4, research/reports/stoptape_2026-12-29.md): December's mid-tier stop-slip tail sits
in a few coins (BTWUSDT, RIVERUSDT, INITUSDT, WLDUSDT, ICNTUSDT); on the 17 markk coins p99 is about 20 bp, on the other mid
coins about 89 bp. STOPTAIL re-tests it on NEW data only (trigger days from 2027-01-01), with this code frozen at
registration:

    AUD-STL-AGE  (primary)    p99(S | listed < 730 days at the event) - p99(S | listed >= 730 days) > 10 bp
    AUD-STL-EST35 (secondary) p99(S | listed >= 730 days) < 35 bp

Event design = COSTAUD's stop events (costaud.measure: 15-min decisions, live_small tiers from the previous UTC day's
turnover rank and the decision spread, stops at k = 1 / 2 / 4 trailing-1h sigma, first 3 s trade low / high through the
level within 24 h), mid tier (1), crypto ('' symbol type) only; tape facts per event = MSTAPE's (mstape._event_rows on the
Bybit public trade dumps); S = STOPTAPE's registered slip (stoptape.common.tape_slip). Built forward by
stoptail.extract (daily loop), read once by stoptail.read.

Writes only under data/research/stoptail/ and the temp download folder data/raw/stoptail_tmp/ (guarded). Never writes
data/lake or config/. SPYUSDT is refused.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "stoptail"
C3 = OUT / "c3"                       # rolling 3 s cache (own temp; the last 2 built days are kept)
TURN = OUT / "turnover"               # per-day turnover / rank (kept, small)
EVENTS = OUT / "events"               # per trigger day: mid-tier crypto stop events (kept)
TAPE = OUT / "tape"                   # per processing day (window-end day): MSTAPE event rows (kept)
PARTS = OUT / "tape_parts"            # per processing day and symbol, merged into TAPE then removed (own temp)
TAIL = OUT / "tail"                   # last seconds of prints of a processing day, for the next day's first events (own temp)
STATUS = OUT / "status"               # per day: build / tape status (counts and coverage only)
RAW_TMP = ROOT / "data" / "raw" / "stoptail_tmp"   # one raw trade dump at a time per worker (own temp, deleted)
LOG = OUT / "log.jsonl"

VERSION = "stoptail.v1"
SEED = 20261230
N_BOOT = 2000
DAY = 86_400_000
S3 = 3_000
DAY0_MS = 1794009600000               # 2026-11-07 00:00 UTC: COSTAUD / MSTAPE candle-grid origin (i, j are indices on it)
MID = 1
TIER_Q_MID = 100.0                    # mid-tier notional cap (USD): the walk size
P99 = 0.99
REFUSED = frozenset({"SPYUSDT"})

# ---- registered constants (block STOPTAIL)
START_DAY = datetime(2027, 1, 1, tzinfo=UTC)          # first trigger day of the window
LAST_DAY = datetime(2027, 2, 28, tzinfo=UTC)          # last trigger day that can enter the sample (backstop)
N_QUAL = 30                                          # the sample = the first 30 qualifying trigger days from START_DAY
MIN_QUAL_BACKSTOP = 20                               # at the backstop, read only with >= 20 qualifying days, else void
READ_BACKSTOP = datetime(2027, 3, 4, tzinfo=UTC)      # the read runs at the latest on this date (UTC)
AGE_N_DAYS = 730                                     # recent listing: launch < 730 days before the event (post hoc N)
MARGIN_BP = 10.0                                     # AUD-STL-AGE margin
EST_BUDGET_BP = 35.0                                 # AUD-STL-EST35 threshold
GATE_MIN_EVENTS, GATE_MIN_DAYS, GATE_MIN_SYMBOLS = 1000, 10, 3   # per group, else AUD-STL-AGE does not run
ALPHA = 0.05

# ---- extraction timing / qualifying rules (registered; outcome-blind)
AS_OF_LAG = timedelta(hours=4)                       # flow_3s of day D is read as of D + 1 day + 4 h
DUMP_LAG = timedelta(hours=2)                        # a trade dump of day P is first requested at P + 1 day + 2 h
MISSING_AFTER = timedelta(days=3)                    # a dump still 404 at P + 3 days is recorded missing
COV_MIN = 0.50                                       # flow_3s coverage of D (rows / (symbols x 28,800)); D - 1 reported
MISS_TAPE_MAX = 0.01                                 # share of D's events on symbol-days with a missing dump
MIN_FREE_BYTES = 20e9                                # free disk floor (mstape._download enforces it per file too)

# The 17 markk crypto coins with mid-tier events in STOPTAPE (its 'established' post hoc split; reported, not scored)
MARKK17 = ("AAVEUSDT", "ADAUSDT", "AVAXUSDT", "BCHUSDT", "BNBUSDT", "DOGEUSDT", "DOTUSDT", "ENAUSDT", "HYPEUSDT", "LINKUSDT",
           "LTCUSDT", "NEARUSDT", "SUIUSDT", "TRXUSDT", "UNIUSDT", "XLMUSDT", "XRPUSDT")


# ============================================================================ time helpers
def day_of(ms) -> np.ndarray:
    return np.asarray(ms, np.int64) // DAY


def day_str(di: int) -> str:
    return datetime.fromtimestamp(int(di) * 86400, UTC).strftime("%Y-%m-%d")


def day_dt(di: int) -> datetime:
    return datetime.fromtimestamp(int(di) * 86400, UTC)


def di_of(dt: datetime) -> int:
    return int(dt.timestamp()) // 86400


def ms_of(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def as_of_for(di: int) -> datetime:
    """The point-in-time read time of flow_3s day di (and of the instruments snapshot used for it)."""
    return day_dt(di + 1) + AS_OF_LAG


# ============================================================================ guarded writes
def guard(p: Path) -> Path:
    p = Path(p).resolve()
    s = str(p).replace("\\", "/")
    if "/data/lake" in s or "/config/" in s:
        raise SystemExit(f"STOPTAIL refuses to write {p}")
    ok = (OUT.resolve() in p.parents or p == OUT.resolve() or RAW_TMP.resolve() in p.parents or p == RAW_TMP.resolve())
    if not ok:
        raise SystemExit(f"STOPTAIL refuses to write {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, datetime):
        return x.isoformat()
    return x


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    tmp.replace(p)
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def log(obj: dict) -> None:
    line = json.dumps(jsonable({"ts": datetime.now(UTC).isoformat(timespec="seconds"), **obj}))
    print(line, flush=True)
    with guard(LOG).open("a", encoding="utf-8") as f:
        f.write(line + "\n")


# ============================================================================ listing age
def age_days(ms_event, launch_ms) -> np.ndarray:
    """Listing age at the event in days (NaN where the launch time is unknown)."""
    e = np.asarray(ms_event, float)
    lch = np.asarray(launch_ms, float)
    return (e - lch) / DAY


def age_group(age) -> np.ndarray:
    """'recent' (age < AGE_N_DAYS), 'established' (age >= AGE_N_DAYS), 'unknown' (NaN age)."""
    a = np.asarray(age, float)
    out = np.full(len(a), "unknown", dtype=object)
    with np.errstate(invalid="ignore"):
        out[a < AGE_N_DAYS] = "recent"
        out[a >= AGE_N_DAYS] = "established"
    return out


def launch_sources(symbols, as_of: datetime, lake=None) -> dict[str, tuple[int | None, str]]:
    """Listing time per symbol, point in time: launch_ts of the latest Bybit linear instruments snapshot in the lake with
    known_ts <= as_of; else data/research/allperp/universe.json launch_ms; else the first Bybit 'listing_perp'
    announcement (occur_ts) in data/research/wmn/events_refresh.parquet known at as_of; else (None, 'missing')."""
    import polars as pl

    syms = sorted(set(symbols))
    out: dict[str, tuple[int | None, str]] = {s: (None, "missing") for s in syms}
    if not syms:
        return out
    if lake is None:
        from ai_trader.storage.lake import Lake

        lake = Lake()
        lake.con.execute("SET threads = 1")
    inst = lake.read_asof("instruments", as_of, symbols=syms, filters={"venue": "bybit", "category": "linear"},
                          columns=["symbol", "launch_ts", "known_ts"])
    if inst.height and inst["known_ts"].max() > as_of:
        raise RuntimeError("look-ahead: instruments known_ts > as_of")
    for s, lt in inst.select("symbol", pl.col("launch_ts").dt.epoch("ms")).iter_rows():
        if lt is not None:
            out[s] = (int(lt), "lake_instruments")
    miss = [s for s in syms if out[s][0] is None]
    if miss:
        u = ROOT / "data" / "research" / "allperp" / "universe.json"
        if u.exists():
            uu = json.loads(u.read_text(encoding="utf-8"))
            if datetime.fromisoformat(uu["as_of"]) <= as_of:
                for s in miss:
                    lm = (uu.get("symbols", {}).get(s) or {}).get("launch_ms")
                    if lm is not None:
                        out[s] = (int(lm), "allperp_universe")
    miss = [s for s in syms if out[s][0] is None]
    if miss:
        f = ROOT / "data" / "research" / "wmn" / "events_refresh.parquet"
        if f.exists():
            e = (pl.read_parquet(f, columns=["source", "category", "symbols", "known_ts", "occur_ts"])
                 .filter((pl.col("source") == "bybit_ann") & (pl.col("category") == "listing_perp")
                         & (pl.col("known_ts") <= ms_of(as_of))).explode("symbols"))
            for s in miss:
                h = e.filter(pl.col("symbols") == s)
                if h.height:
                    out[s] = (int(h["occur_ts"].min()), "bybit_listing_announcement")
    return out
