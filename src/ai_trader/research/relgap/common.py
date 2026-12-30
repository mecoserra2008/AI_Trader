"""RELGAP shared pieces (IDEATION-17 2026-12-30f programme 1, charter v4): constants, the release calendar, guarded writes,
the RB-1 gate, cluster bootstraps and the captured appends to the shared files.

Ids: D-RELGAP-P (premise outputs), D-RELCAL (premise exact check: the release calendars against the data), MEC-RELGAP-ETF
(primary), AUD-D2-RELHR, MEC-REL0830-ES, MEC-RELGAP-ETF-L and MEC-REL0830-ES-L (later reads).

Measurement only. Inputs are read-only: the release calendar data/research/news/events/events.parquet, the adjusted ETF dailies
data/research/cotx/raw (through tflong.data, frozen at 76bfa6a), the ext ES / NQ 1h bars data/raw/ext (TFSESSX's D-EXT1H-QA
rules, rebuilt here on the 2000-2027 NYSE calendar and checked equal to tfsessx.data on 2024-2026), the Binance 1h perps
data/research/casclong/bn1h (+ bn1h_refresh; vovrep.data.bn_bars: filler runs of >= 3 h removed) and, for the RB-1
reproductions only, data/research/d2gate/bins.parquet and the TFLONG / TFSESSX code. Derived data go to data/research/relgap/
(guarded, < 20 MB). Nothing is downloaded or deleted. config/, crates/, the lake, desk loops, the engine, the live gates and
pinned / frozen functions (tflong, tfsessx, d2gate, vovrep, stresscorr, xregcry) are imported at most, never edited. SPY /
SPYUSDT is excluded everywhere.

Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import subprocess
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "relgap"
CAP = OUT / "append"
EVENTS = ROOT / "data" / "research" / "news" / "events" / "events.parquet"
EXT = ROOT / "data" / "raw" / "ext"
COTX = ROOT / "data" / "research" / "cotx" / "raw"
VERSION = "relgap.v1"
PROGRAMME = "RELGAP"
SEED = 20261730
H1 = 3_600_000
MIN = 60_000
DAY = 86_400_000
WEEK = 7 * DAY
NY = ZoneInfo("America/New_York")
EXCLUDED = frozenset({"SPY", "SPYUSDT"})
REL_KINDS = ("cpi", "nfp")


def ms(y: int, m: int, d: int, h: int = 0, mi: int = 0) -> int:
    return int(datetime(y, m, d, h, mi, tzinfo=UTC).timestamp() * 1000)


CUT = ms(2026, 7, 1)                           # research.knowledge_cutoff

# ----------------------------------------------------------------------------------------------------------- MEC-RELGAP-ETF
ETFS = ("IVV", "QQQ", "DIA", "IWM")            # the registered pool (IVV, never SPY)
ETF_ARMS = ("TLT", "GLD")                      # VAR R36 arm
ETF_SEGS = {"A": ("2020-01-01", "2023-01-01"), "B": ("2023-01-01", "2025-07-01"),      # llm_in_sample eras (row dates [lo, hi))
            "gap": ("2025-07-01", "2026-07-01"),                                       # reported, no verdict weight
            "HO": ("2026-07-01", "2026-12-22")}                                        # clean_holdout (cotx/raw ends 2026-12-21)
Q_BAR = 1.0                                    # H0 Q <= 1
Q_EFFECT = 1.5                                 # pre-stated
N_BOOT_Q = 2000
MIN_REL_DAYS = 12                              # fewer release mornings in a segment -> inconclusive

# ----------------------------------------------------------------------------------------------------------- AUD-D2-RELHR
BN_SEGS = {"E1": (ms(2021, 1, 1), ms(2023, 1, 1)), "E2": (ms(2023, 1, 1), ms(2024, 7, 1)), "E3": (ms(2024, 7, 1), CUT),
           "HO": (CUT, ms(2026, 12, 28))}      # by release time; bn1h's grid ends with the bar opening 2026-12-27 23:00 UTC
BN_END = ms(2026, 12, 28)
BN_MIN_BARS = 2000                             # a coin is a unit of an era with >= 2,000 valid bars opening in the era
RR_H0_BN, RR_H1_BN = 1.2, 1.5                  # D2GATE's rule: pass iff RR >= 1.5 and lb95 > 1.2; fail iff ub95 < 1.2
N_BOOT_RR = 10_000
N_BASE = 8                                     # the 8 previous same-weekday event-free days (d2gate.common.baseline_days)
MIN_BASE_VALID = 4                             # a pair needs >= 4 of its 8 baseline bars valid
WARMUP_DAYS = 30                               # earliest baseline day >= the coin's first bar day + 30 days (D2GATE's)
MIN_RELEASES = 8                               # fewer releases in a segment -> inconclusive
CAP_K = 50.0                                   # bar r^2 winsorised at 50 x the unit's trailing median (crypto and futures)
MED_WINDOW, MED_MIN = 56, 20                   # trailing median over the 56 grid days before the release (>= 20 values)
N_REF = 2000                                   # placebo draws of the registered reference distribution
P_ALPHA = 0.05

# ----------------------------------------------------------------------------------------------------------- MEC-REL0830-ES
FUTURES = ("ES_F", "NQ_F")
ES_SEGS = {"IS": (ms(2024, 8, 1), CUT), "HO": (CUT, ms(2026, 12, 23))}
RR_H0_ES, RR_H1_ES = 1.5, 2.0                  # pass iff RR >= 2 and lb95 > 1.5; fail iff ub95 < 1.5
ES_HOUR, ES_HOUR_AFTER = 8, 9                  # ET hour of the bar containing 08:30 ET; the bar after (arm)
FETCHED = {"ES_F": "2026-12-22T18:32:42", "NQ_F": "2026-12-22T18:32:40"}   # = tfsessx.common.FETCHED (manifest.json, UTC)
DEFECT_GAP = 0.0025                            # = tfsessx.data.DEFECT_GAP

# ----------------------------------------------------------------------------------------------------------- later reads
LE_LO, LE_HI = "2027-01-01", "2028-01-01"      # MEC-RELGAP-ETF-L rows [lo, hi)
LE_READ = "2028-01-05"
LE_LATEST = "2027-12-30"                       # data-failed (run false) if an ETF file has no row on or after this
LS_LO, LS_HI = ms(2027, 1, 1), ms(2027, 7, 1)  # MEC-REL0830-ES-L releases [lo, hi)
LS_READ = "2027-07-06"
LS_LATEST = ms(2027, 6, 30)                    # data-failed if ES or NQ has no bar opening on or after this

IDS = ("D-RELGAP-P", "D-RELCAL", "MEC-RELGAP-ETF", "AUD-D2-RELHR", "MEC-REL0830-ES", "MEC-RELGAP-ETF-L", "MEC-REL0830-ES-L")
FAMILY = {"D-RELGAP-P": "data_quality", "D-RELCAL": "data_quality", "MEC-RELGAP-ETF": "DESKAUD", "AUD-D2-RELHR": "DESKAUD",
          "MEC-REL0830-ES": "DESKAUD", "MEC-RELGAP-ETF-L": "DESKAUD", "MEC-REL0830-ES-L": "DESKAUD"}
PRIOR = {"MEC-RELGAP-ETF": 0.260, "AUD-D2-RELHR": 0.300, "MEC-REL0830-ES": 0.260, "MEC-RELGAP-ETF-L": 0.260, "MEC-REL0830-ES-L": 0.260}


# ============================================================================ io
def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def et_date(t_ms: int) -> str:
    return datetime.fromtimestamp(int(t_ms) / 1000, UTC).astimezone(NY).date().isoformat()


def et_ms(ds: str, hh: int, mm: int = 0) -> int:
    """UTC ms of the ET wall-clock time hh:mm on the ET date ds (DST-correct)."""
    d = date.fromisoformat(ds)
    return int(datetime(d.year, d.month, d.day, hh, mm, tzinfo=NY).timestamp() * 1000)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    return x


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/relgap/" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/relgap/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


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


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def src_sha(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()


def gate() -> dict:
    """RB-1: refuse to run a test before premise.json exists with every check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("RELGAP: premise.json missing (run the premise step D-RELGAP-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"RELGAP: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    return pr


def sidak(p, n: int):
    if p is None or not np.isfinite(p):
        return None
    return float(1 - (1 - min(max(float(p), 0.0), 1.0)) ** max(int(n), 1))


def holm(p: dict) -> dict:
    items = sorted((v, k) for k, v in p.items() if v is not None)
    m, out, run = len(items), {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    return out


def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2))


# ============================================================================ the release calendar
def events_all():
    import polars as pl

    return pl.read_parquet(EVENTS)


def releases(kinds=REL_KINDS):
    """CPI / NFP (or other kinds) rows whose schedule was known before the release: kind, release_ms, ds (ET date), hm (ET)."""
    import polars as pl

    ev = events_all()
    r = ev.filter(pl.col("kind").is_in(list(kinds)) & (pl.col("schedule_known_ts") <= pl.col("scheduled_ts")))
    r = r.select("kind", pl.col("scheduled_ts").dt.epoch("ms").alias("release_ms")).sort("release_ms")
    t = r["release_ms"].to_list()
    return r.with_columns(pl.Series("ds", [et_date(x) for x in t]),
                          pl.Series("hm", [datetime.fromtimestamp(x / 1000, UTC).astimezone(NY).strftime("%H:%M") for x in t]))


def event_days() -> set[int]:
    """UTC days (ms of 00:00) holding ANY row of the event calendar (d2gate.common.event_days: never a baseline day)."""
    from ai_trader.research.d2gate.common import event_days as _e

    return _e()


def baseline_ks(t_ms: int, evd: set[int]) -> list[int]:
    """D2GATE's matching (d2gate.common.baseline_days): the 8 previous same-weekday days without any calendar event, nearest
    first (at most 16 weeks back); returned as week offsets k."""
    from ai_trader.research.d2gate.common import baseline_days

    return baseline_days(t_ms, evd)


def release_day_sets(kinds=REL_KINDS) -> dict[str, set[str]]:
    r = releases(kinds)
    out: dict[str, set[str]] = {}
    for k, ds in zip(r["kind"].to_list(), r["ds"].to_list(), strict=True):
        out.setdefault(k, set()).add(ds)
    return out


def month_of(ds: str) -> int:
    return int(ds[:4]) * 100 + int(ds[5:7])


def add_days(ds: str, n: int) -> str:
    return (date.fromisoformat(ds) + timedelta(days=n)).isoformat()


# ============================================================================ bootstraps (unit-tested)
def q(boot: np.ndarray, a: float) -> float | None:
    b = np.asarray(boot, float)
    b = b[np.isfinite(b)]
    return float(np.quantile(b, a)) if len(b) else None


def cluster_counts(n: int, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot x n) multiplicities of an iid resample of n clusters."""
    rng = np.random.default_rng(seed)
    w = np.empty((n_boot, n))
    for i in range(n_boot):
        w[i] = np.bincount(rng.integers(0, n, n), minlength=n)
    return w


# ============================================================================ origin + captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("RELGAP",)) -> dict:
    """ai_trader.research.diary.entry, then the bytes it appended are captured (LF) for the commit on origin's blob."""
    from ai_trader.core.time import now
    from ai_trader.research import diary as D

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    with md.open("rb") as f:
        f.seek(s_md)
        b_md = f.read()
    with ix.open("rb") as f:
        f.seek(s_ix)
        b_ix = f.read()
    if b_md.count(b"\n## ") + b_md.startswith(b"## ") != 1 or b_ix.count(b"\n") != 1 or b_md.startswith(b"# Diary"):
        raise RuntimeError("diary capture picked up another writer's bytes (or a new file header); stop and rebuild by hand")
    _append(f"{md.name}.append", b_md)
    _append("index.jsonl.append", b_ix)
    return row


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "", registry: dict | None = None) -> dict:
    """hypotheses.record with the registry patched in memory to origin's; the exact line it wrote is captured."""
    from ai_trader.research import hypotheses as H

    m = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("tier3a_eligible", False)
    m.setdefault("programme", PROGRAMME)
    m.setdefault("version", VERSION)
    reg = registry if registry is not None else origin_registry()
    old = H.registry
    H.registry = lambda: reg
    try:
        row = H.record(hid, segment, verdict, m, note=note, data=data)
    finally:
        H.registry = old
    _append("results.append", (json.dumps(row, default=float) + "\n").encode("utf-8"))
    return row
