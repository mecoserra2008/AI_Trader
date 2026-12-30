"""FOMCX shared pieces (IDEATION-17 2026-12-30f programme 2, charter v4): constants, the event calendar, guarded writes, the
RB-1 gate and the captured appends to the shared files.

Ids: D-FOMCX-P (premise), REP-D2FOMC-ES (primary), MEC-FOMCDAY-ETF, REP-IEV-CPI, REP-D2FOMC-ES-L (IP-1 later read).

Measurement only. Inputs are read-only:
  * data/raw/ext/{ES_F,NQ_F,IVV,QQQ}_1h.parquet (yfinance, fetched 2026-12-22; TFSESSX's reader and D-EXT1H-QA flags);
  * data/research/cotx/raw/{IVV,QQQ,DIA,IWM,TLT}.parquet (TFLONG's adjusted daily rows);
  * data/research/o6fomc/days_{BTC,ETH}.parquet (O6F's point-in-time ATM rows; the option history under
    data/research/options* and deribit_ticks is NEVER opened, read, written, moved or deleted);
  * data/research/news/events/events.parquet (the release calendar: FOMC from 2017-02, CPI / NFP from 2020-01);
  * for the RB-1 reproductions only, data/research/d2gate/bins.parquet and res_d2gate.json, data/research/tfsessx/premise_b.json,
    data/research/tflong/premise_*.json.
Derived data go to data/research/fomcx/ (guarded, < 20 MB). Nothing is downloaded or deleted. config/, crates/, the lake, desk
loops, the engine, gates code and pinned / frozen functions (d2gate, o6fomc, tfsessx, tflong) are imported at most, never
edited. SPY / SPYUSDT is excluded everywhere. Principle 1: no LLM decision is evaluated.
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
OUT = ROOT / "data" / "research" / "fomcx"
CAP = OUT / "append"
EXT = ROOT / "data" / "raw" / "ext"
COTX = ROOT / "data" / "research" / "cotx" / "raw"
O6F = ROOT / "data" / "research" / "o6fomc"
EVENTS = ROOT / "data" / "research" / "news" / "events" / "events.parquet"
VERSION = "fomcx.v1"
PROGRAMME = "FOMCX"
SEED = 20261730
N_BOOT = 10_000
NY = ZoneInfo("America/New_York")
H1 = 3_600_000
DAY = 86_400_000
EXCLUDED = frozenset({"SPY", "SPYUSDT"})
FORBIDDEN = ("data/research/options", "data/research/deribit_ticks")   # irreplaceable: never opened by this programme

# ---------------------------------------------------------------------------------------------- registered constants
CUT = "2026-07-01"                               # research.knowledge_cutoff (llm_in_sample < CUT <= clean_holdout)

# REP-D2FOMC-ES
FUT = ("ES_F", "NQ_F")
FUT_HOURS = (14, 15)                             # bars opening 14:00 and 15:00 ET: 14:00-16:00 ET
ES_SEG = {"IS": ("2024-08-01", CUT), "HO": (CUT, "2026-12-23")}   # by FOMC ET date; ext 1h ends 2026-12-22
N_BASE = 8                                       # D2GATE's matching: the 8 previous same-weekday days with no calendar event
MAX_BACK_WEEKS = 16
MIN_BASE = 4                                     # an (event, instrument) pair needs >= 4 usable baseline days
RR_H0, RR_H1 = 1.2, 1.5
SCALE_HOURS = (10, 11, 12, 13, 14, 15)          # PS-1(d) amendment: day values divided by the trailing cash-bar variance
SCALE_DAYS = 5                                   # ... of the previous 5 NYSE days (known before the day)
ETF1H = ("IVV", "QQQ")                           # arm: cash bars opening 13:30, 14:30, 15:30 ET (13:30-16:00)
ETF1H_SLOTS = ((13, 30), (14, 30), (15, 30))

# MEC-FOMCDAY-ETF
ETFS = ("IVV", "QQQ", "DIA", "IWM")              # TFLONG's pool (IVV, never SPY)
ETF_ARM = ("TLT",)
ETF_ERAS = {"E1": ("2017-01-01", "2022-01-01"), "E2": ("2022-01-01", "2025-07-01")}   # llm_in_sample verdict eras
ETF_GAP = ("2025-07-01", CUT)                    # 2025H2-2026H1: reported, no verdict weight
ETF_HO = (CUT, "2026-12-22")                     # cotx/raw ends 2026-12-21
ETF_NBASE = 4                                    # the same weekday's previous 4 event-free NYSE weeks
ETF_MAX_BACK = 10
ETF_MIN_BASE = 2
ETF_SCALE_DAYS = 20                              # PS-1(d) amendment: oc^2 divided by the trailing 20-row mean of oc^2
Q_H0 = 1.0
Q_EFFECT = 1.4                                   # pre-stated

# REP-IEV-CPI
COINS = ("BTC", "ETH")
IEV_ERAS = {"E1": (date(2022, 1, 1), date(2024, 1, 1)), "E2": (date(2024, 1, 1), date(2026, 7, 1))}
IEV_ARM_ERA = (date(2020, 1, 1), date(2022, 1, 1))
IEV_HO = (date(2026, 7, 1), date(2027, 1, 1))
IEV_MATCH_WEEKS = (-4, -3, -2, -1, 1, 2, 3, 4)  # O6F's MATCH_WEEKS
IEV_EXCL_DAYS = 3                                # O6F's: no matched day within 3 calendar days of any FOMC statement
IEV_MIN_MATCHED = 2
IEV_EFFECT = 0.15                                # pre-stated

# later read REP-D2FOMC-ES-L
LATER_SEG = ("2027-01-01", "2027-07-01")
LATER_READ = "2027-07-06"

FAMILY = {"D-FOMCX-P": "DESKAUD", "REP-D2FOMC-ES": "DESKAUD", "MEC-FOMCDAY-ETF": "DESKAUD", "REP-IEV-CPI": "O6FOMC",
          "REP-D2FOMC-ES-L": "DESKAUD"}
LEDGER = {"DESKAUD": "FORECAST", "O6FOMC": "OPTIONS"}
PRIOR = {"REP-D2FOMC-ES": 0.467, "MEC-FOMCDAY-ETF": 0.260, "REP-IEV-CPI": 0.433, "REP-D2FOMC-ES-L": 0.467}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}


# ============================================================================ calendar (unit-tested)
def et_date(t) -> str:
    """ET calendar date of a UTC datetime or ms."""
    if isinstance(t, (int, np.integer)):
        t = datetime.fromtimestamp(int(t) / 1000, UTC)
    return t.astimezone(NY).date().isoformat()


def calendar():
    """(fomc, every_et, every_utc, cpi_utc):
    fomc = [(ET date, ms)] of scheduled FOMC statements whose schedule was known before the statement (PIT);
    every_et = ET dates of every calendar row of every kind (never a baseline day);
    every_fomc_utc = UTC dates of every FOMC statement incl. unscheduled (O6F's exclusion list);
    cpi_utc = UTC dates of the CPI releases (PIT)."""
    import polars as pl

    ev = pl.read_parquet(EVENTS)
    fomc, every_et, every_fomc_utc, cpi = [], set(), [], []
    for k, ts, kn in zip(ev["kind"].to_list(), ev["scheduled_ts"].to_list(), ev["schedule_known_ts"].to_list(), strict=True):
        every_et.add(et_date(ts))
        if k in ("fomc", "fomc_unscheduled"):
            every_fomc_utc.append(ts.astimezone(UTC).date())
        if k == "fomc" and kn <= ts:
            fomc.append((et_date(ts), int(ts.timestamp() * 1000)))
        if k == "cpi" and kn <= ts:
            cpi.append(ts.astimezone(UTC).date())
    return sorted(fomc), every_et, sorted(every_fomc_utc), sorted(cpi)


def prev_same_weekday(ds: str, usable, excluded: set, n: int, max_back: int) -> list[str]:
    """The n previous same-weekday dates (nearest first, k = 1..max_back weeks back) that are usable(ds) and not excluded."""
    d0 = date.fromisoformat(ds)
    out = []
    for k in range(1, max_back + 1):
        x = (d0 - timedelta(days=7 * k)).isoformat()
        if x in excluded or not usable(x):
            continue
        out.append(x)
        if len(out) == n:
            break
    return out


def o6f_matched(D: date, every_fomc: list[date], extra_excl: set, weeks=IEV_MATCH_WEEKS, excl: int = IEV_EXCL_DAYS) -> list[date]:
    """o6fomc.events.matched_days (same weekday at the week offsets, no FOMC statement within 3 days) minus extra_excl dates."""
    out = []
    for k in weeks:
        m = D + timedelta(days=7 * k)
        if all(abs((m - x).days) > excl for x in every_fomc) and m not in extra_excl:
            out.append(m)
    return out


def seg_es(ds: str) -> str | None:
    for s, (a, b) in ES_SEG.items():
        if a <= ds < b:
            return s
    return None


def era_etf(ds: str) -> str | None:
    for e, (a, b) in ETF_ERAS.items():
        if a <= ds < b:
            return e
    if ETF_GAP[0] <= ds < ETF_GAP[1]:
        return "GAP"
    if ETF_HO[0] <= ds < ETF_HO[1]:
        return "HO"
    return None


def era_iev(d: date) -> str | None:
    for e, (a, b) in IEV_ERAS.items():
        if a <= d < b:
            return e
    if IEV_ARM_ERA[0] <= d < IEV_ARM_ERA[1]:
        return "A2020"
    if IEV_HO[0] <= d < IEV_HO[1]:
        return "HO"
    return None


# ============================================================================ IO, hashes, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/fomcx" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/fomcx/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def check_read(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if any(f in s for f in FORBIDDEN):
        raise PermissionError(f"FOMCX never opens the option history ({p})")
    if any(x in Path(p).name.upper() for x in EXCLUDED):
        raise PermissionError(f"{p} is excluded (SPY)")
    return Path(p)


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
    if isinstance(x, (datetime, date)):
        return x.isoformat()
    return x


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
    """RB-1: refuse to run a test before premise.json exists with every check passed and the input files unchanged."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("FOMCX: premise.json missing (run the premise step D-FOMCX-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        bad = [k for k, v in pr.get("checks", {}).items() if not v]
        raise SystemExit(f"FOMCX: premise checks did not pass (RB-1): {bad}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"FOMCX: input {rel} changed since the premise (RB-1)")
    return pr


def holm(p: dict) -> dict:
    items = sorted((v, k) for k, v in p.items() if v is not None and np.isfinite(v))
    out, run = {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (len(items) - i) * v))
        out[k] = run
    return {k: out.get(k) for k in p}


def sidak(p, n: int):
    if p is None or not np.isfinite(p):
        return None
    return float(1 - (1 - min(max(p, 0.0), 1.0)) ** max(int(n), 1))


def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


# ============================================================================ origin's registry and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("FOMCX",)) -> dict:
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


# ----------------------------------------------------------------------- origin ledger N (never the stale working tree)
def origin_text(rel: str, rev: str = "origin/main") -> str:
    return subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")


def ledger_root() -> Path:
    root = OUT / "ledger_root"
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml"):
        p = guard(root / rel)
        p.write_text(origin_text(rel), encoding="utf-8", newline="\n")
    return root


def n_trials(family: str, as_of: str = "2026-12-30") -> int:
    from ai_trader.research import ledger as L

    return L.n_trials(family, as_of=as_of, root=ledger_root())


def ledger_family(label: str) -> str:
    from ai_trader.research import ledger as L

    return L.family_of(label, root=ledger_root())
