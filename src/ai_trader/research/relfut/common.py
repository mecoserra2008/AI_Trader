"""RELFUT shared pieces (IDEATION-18 2026-12-30g programme 2, charter v4): constants, the event calendar, guarded writes, the
RB-1 gate and the captured appends to the shared files.

Ids: D-RELFUT-P (premise), MEC-RELDAY-ZN (primary), REP-FOMCDAY-ZN, MEC-RELDAY-FXM, MEC-RELDAY-ES, MEC-RELDAY-ZN-L (IP-1 later
read).

Measurement only. Inputs are read-only:
  * data/research/cotx/raw/<SYM>.parquet (yfinance continuous front-month futures daily and ETF daily rows, fetched by cotx_data;
    the files end 2026-12-22, an intraday snapshot row);
  * data/research/news/events/events.parquet (the release calendar: FOMC from 2017-02, CPI / NFP from 2020-01; RELGAP D-RELCAL);
  * for the roll-day arm only, cotx_data.clean_returns (its roll_conf flags, with the proxy ETFs it reads);
  * for the RB-1 reproduction only, data/research/fomcx/res_fomcx.json and FOMCX's frozen code (fomcx.design / fomcx.stats);
  * for the settle-time check only, data/raw/ext/ES_F_1h.parquet through tfsessx.data.raw.
Derived data go to data/research/relfut/ (guarded, < 20 MB). Nothing is downloaded or deleted. config/, crates/, the lake, desk
loops, the engine, gates code and pinned / frozen functions (fomcx, tflong, tfsessx, cotx_data) are imported at most, never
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
OUT = ROOT / "data" / "research" / "relfut"
CAP = OUT / "append"
COTX = ROOT / "data" / "research" / "cotx" / "raw"
EXT = ROOT / "data" / "raw" / "ext"
EVENTS = ROOT / "data" / "research" / "news" / "events" / "events.parquet"
VERSION = "relfut.v1"
PROGRAMME = "RELFUT"
SEED = 20261830
N_BOOT = 2000                                    # month-block bootstrap draws (the ideation's 2,000)
REPS_CAL = 20_000                                # design-null draws for the calibrated thresholds (FOMCX's)
NY = ZoneInfo("America/New_York")
EXCLUDED = frozenset({"SPY", "SPYUSDT"})
FORBIDDEN = ("data/research/options", "data/research/deribit_ticks")   # irreplaceable: never opened by this programme

# ---------------------------------------------------------------------------------------------- registered constants
CUT = "2026-07-01"                               # research.knowledge_cutoff (llm_in_sample < CUT <= clean_holdout)
FILE_END = "2026-12-22"                          # every cotx/raw file's last row is an intraday snapshot on this date: invalid

RATES = ("ZT_F", "ZF_F", "ZN_F", "ZB_F")
FXM = ("6E_F", "6J_F", "6B_F", "GC_F", "SI_F")
FX_ONLY = ("6E_F", "6J_F", "6B_F")
METALS = ("GC_F", "SI_F")
EQUITY = ("ES_F", "NQ_F", "YM_F", "RTY_F")
ENERGY = ("CL_F",)
CASH_BONDS = ("TLT", "IEF")                      # arm of MEC-RELDAY-ZN: ETF adjusted close-to-close (tflong.data rows)
FUTURES = RATES + FXM + EQUITY + ENERGY
PROXY = {"ZT_F": "SHY", "ZF_F": "IEI", "ZN_F": "IEF", "ZB_F": "TLT", "6E_F": "FXE", "6J_F": "FXY", "6B_F": "FXB", "GC_F": "GLD",
         "SI_F": "SLV", "ES_F": "IVV", "NQ_F": "QQQ", "YM_F": "DIA", "RTY_F": "IWM", "CL_F": "USO"}   # cotx_data.UNIVERSE (roll arm)
TICKER = {s: s.replace("_F", "=F") for s in FUTURES}

EWMA_SPAN = 60                                   # z = r_t / sigma_{t-1}; sigma^2 EWMA of r^2 with span 60 (lam = 59 / 61)
EWMA_LAM = 1.0 - 2.0 / (EWMA_SPAN + 1.0)
EWMA_INIT = 20                                   # initial variance = mean of the first 20 valid r^2
EWMA_WARM = 60                                   # sigma usable after 60 valid returns
N_BASE = 8                                       # D2GATE's matching: the 8 previous same-weekday days with no calendar event
MAX_BACK_WEEKS = 16
MIN_BASE = 4                                     # an (event, instrument) pair needs >= 4 usable baseline days
RR_H0 = 1.0
EFFECT = {"MEC-RELDAY-ZN": 1.5, "REP-FOMCDAY-ZN": 1.4, "MEC-RELDAY-FXM": 1.4, "MEC-RELDAY-ES": 1.3, "MEC-RELDAY-ZN-L": 1.5}

REL_ERAS = {"E1": ("2020-01-01", "2023-01-01"), "E2": ("2023-01-01", "2025-07-01")}               # llm_in_sample verdict eras
FOMC_ERAS = {"F1": ("2017-01-01", "2020-01-01"), "F2": ("2020-01-01", "2023-01-01"), "F3": ("2023-01-01", "2025-07-01")}
GAP = ("2025-07-01", CUT)                        # 2025H2-2026H1: reported, no verdict weight
HO = (CUT, FILE_END)                             # clean holdout: 2026-07-01 .. 2026-12-21 (the last valid row)

# later read MEC-RELDAY-ZN-L
LATER_SEG = ("2027-01-01", "2027-07-01")
LATER_READ = "2027-07-06"
LATER_LATEST = "2027-06-25"                      # data-failed (run false) when no valid rates row on or after this date
LATER_MIN_EVENTS = 6

IDS = ("MEC-RELDAY-ZN", "REP-FOMCDAY-ZN", "MEC-RELDAY-FXM", "MEC-RELDAY-ES")
SPEC = {"MEC-RELDAY-ZN": {"insts": RATES, "kinds": ("cpi", "nfp"), "eras": REL_ERAS},
        "REP-FOMCDAY-ZN": {"insts": RATES, "kinds": ("fomc",), "eras": FOMC_ERAS},
        "MEC-RELDAY-FXM": {"insts": FXM, "kinds": ("cpi", "nfp"), "eras": REL_ERAS},
        "MEC-RELDAY-ES": {"insts": EQUITY, "kinds": ("cpi", "nfp"), "eras": REL_ERAS}}
FAMILY = {k: "DESKAUD" for k in ("D-RELFUT-P", *IDS, "MEC-RELDAY-ZN-L")}
LEDGER = {"DESKAUD": "FORECAST"}
PRIOR = {"MEC-RELDAY-ZN": 0.260, "REP-FOMCDAY-ZN": 0.260, "MEC-RELDAY-FXM": 0.260, "MEC-RELDAY-ES": 0.260, "MEC-RELDAY-ZN-L": 0.260}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}
# CME settlement times (contract specs; documentation, not measured): every 08:30 ET release lies inside the daily bar of every
# class; the 14:00 ET FOMC statement lies inside the rates (15:00 ET), FX (15:00 ET) and equity (16:00 ET) bars, not gold's (13:30 ET)
SETTLE_ET = {"rates": "15:00", "fx": "15:00", "metals_gc_si": "13:30", "equity": "16:00", "energy_cl": "14:30"}


# ============================================================================ calendar (unit-tested)
def et_date(t) -> str:
    """ET calendar date of a UTC datetime or ms."""
    if isinstance(t, (int, np.integer)):
        t = datetime.fromtimestamp(int(t) / 1000, UTC)
    return t.astimezone(NY).date().isoformat()


def calendar() -> tuple[dict[str, list[str]], set[str]]:
    """(by_kind, every_et): by_kind[k] = sorted ET dates of the PIT rows (schedule known at or before the release) of kind k in
    cpi / nfp / fomc (scheduled statements only; fomc_unscheduled never an event); every_et = ET dates of every calendar row of
    every kind (never a baseline day) -- FOMCX's every_et."""
    import polars as pl

    ev = pl.read_parquet(check_read(EVENTS))
    by: dict[str, list[str]] = {"cpi": [], "nfp": [], "fomc": []}
    every: set[str] = set()
    for k, ts, kn in zip(ev["kind"].to_list(), ev["scheduled_ts"].to_list(), ev["schedule_known_ts"].to_list(), strict=True):
        every.add(et_date(ts))
        if k in by and kn <= ts:
            by[k].append(et_date(ts))
    return {k: sorted(set(v)) for k, v in by.items()}, every


def unscheduled_bars() -> list[str]:
    """Arm of REP-FOMCDAY-ZN: each unscheduled FOMC statement mapped to the first NYSE daily bar that contains it (ET date if the
    statement is before 15:00 ET on an NYSE day, else the next NYSE day): 2019-10-04 17:00 -> 2019-10-07, 2020-03-03 10:00 ->
    2020-03-03, 2020-03-15 17:00 (Sunday) -> 2020-03-16."""
    import polars as pl

    from ai_trader.research.tflong import common as LC

    ev = pl.read_parquet(check_read(EVENTS)).filter(pl.col("kind") == "fomc_unscheduled")
    out = []
    for ts in ev["scheduled_ts"].to_list():
        t = ts.astimezone(NY)
        d = t.date()
        if not (LC.nyse_day(d.isoformat()) and t.hour < 15):
            d += timedelta(days=1)
            while not LC.nyse_day(d.isoformat()):
                d += timedelta(days=1)
        out.append(d.isoformat())
    return sorted(out)


def events_of(kinds, by_kind: dict[str, list[str]]) -> list[str]:
    return sorted({d for k in kinds for d in by_kind[k]})


def prev_same_weekday(ds: str, usable, excluded: set, n: int = N_BASE, max_back: int = MAX_BACK_WEEKS) -> list[str]:
    """The n previous same-weekday dates (nearest first, k = 1..max_back weeks back) that are usable(ds) and not excluded
    (identical to fomcx.common.prev_same_weekday; premise check)."""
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


def era_of(ds: str, eras: dict) -> str | None:
    for e, (a, b) in eras.items():
        if a <= ds < b:
            return e
    if GAP[0] <= ds < GAP[1]:
        return "GAP"
    if HO[0] <= ds < HO[1]:
        return "HO"
    return None


def month_of(ds: str) -> str:
    return ds[:7]


# ============================================================================ IO, hashes, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/relfut" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/relfut/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def check_read(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if any(f in s for f in FORBIDDEN):
        raise PermissionError(f"RELFUT never opens the option history ({p})")
    if Path(p).stem.upper() in EXCLUDED:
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
        raise SystemExit("RELFUT: premise.json missing (run the premise step D-RELFUT-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        bad = [k for k, v in pr.get("checks", {}).items() if not v]
        raise SystemExit(f"RELFUT: premise checks did not pass (RB-1): {bad}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"RELFUT: input {rel} changed since the premise (RB-1)")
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
def origin_text(rel: str, rev: str = "origin/main") -> str:
    return subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")


def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev)).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("RELFUT",)) -> dict:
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
