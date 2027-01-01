"""ETHOPT shared pieces (IDEATION-20 2026-12-30i programme 5, charter v4): constants, guarded writes, the release calendar with
the scheduled FOMC statements, OPTREL's matched-day rule and event construction applied to ETH, the RB-1 gate and the captured
appends to the shared files.

Ids: D-ETHOPT-P (premise outputs, descriptive), MEC-IEV-ETH-CPI (primary, mechanical), MEC-IEV-ETH-NFP (mechanical),
MEC-IEV-ETH-FOMC (re-test of a quantity O6F already printed per coin; disclosed and priced as a seen re-test) and the IP-1
later reads MEC-IEV-ETH-CPI-L / -NFP-L / -FOMC-L (2027 events).

Measurement only. Inputs are read-only: the release calendar data/research/news/events/events.parquet; O6F's estimator
(o6fomc.build.price_day on optw3.common.Ctx3("ETH") + o6fomc.build.fix_ext: the D+1-expiry ATM total implied variance at
D 08:00 UTC from the OPTW2 svi smiles fitted on the ETH option history's hour-07 trades); OPTREL's frozen event construction
(optrel.common.matched / events / ok_rows) and rows (data/research/optrel/days_BTC.parquet, res.json) for RB-1 and the ETH / BTC
arm; O6F's data/research/o6fomc/days_ETH.parquet for RB-1. The irreplaceable option files (data/research/options*, opx,
deribit_ticks) are NOT opened by this programme: O6F's estimator reads the fits derived from them (OPTW2 rows / smiles).
Derived data go to data/research/ethopt/ (guarded, < 20 MB). Nothing is downloaded or deleted.

Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.optrel import common as OC
from ai_trader.research.relgap.common import holm, jsonable, sidak  # noqa: F401  (frozen helpers, re-exported)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "ethopt"
CAP = OUT / "append"
EVENTS = OC.EVENTS
O6F_DAYS_ETH = ROOT / "data" / "research" / "o6fomc" / "days_ETH.parquet"
OPTREL_ROWS = ROOT / "data" / "research" / "optrel" / "days_BTC.parquet"
OPTREL_RES = ROOT / "data" / "research" / "optrel" / "res.json"
ROWS = OUT / "days_ETH.parquet"
VERSION = "ethopt.v1"
PROGRAMME = "ETHOPT"
SEED = 20270105
COIN = "ETH"
CUT = date(2026, 7, 1)                       # research.knowledge_cutoff
FIRST = date(2024, 11, 21)                   # options_eth / OPTW2 ETH surface start (Deribit retention edge)
IS = (FIRST, CUT)
HO = (CUT, date(2027, 1, 1))
SEGS = {"IS": IS, "HO": HO}

MIN_MATCHED = OC.MIN_MATCHED                 # 2
N_BOOT = 10_000
REPS_CAL = 20_000
MIN_EV_IS = 5
MIN_EV_HO = 2

KINDS = {"MEC-IEV-ETH-CPI": "cpi", "MEC-IEV-ETH-NFP": "nfp", "MEC-IEV-ETH-FOMC": "fomc"}
IDS_L = {"MEC-IEV-ETH-CPI-L": "cpi", "MEC-IEV-ETH-NFP-L": "nfp", "MEC-IEV-ETH-FOMC-L": "fomc"}
IDS = ("D-ETHOPT-P",) + tuple(KINDS) + tuple(IDS_L)
FAMILY = "O6FOMC"                            # ledger.family_of -> OPTIONS (checked in the premise on origin's trials.yaml)
LATER_READ = "2028-01-10"
LATER = (date(2027, 1, 1), date(2028, 1, 1))


# ============================================================================ io
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if ("/data/research/ethopt/" not in s or "/data/research/options" in s or "/data/lake" in s or "/deribit_ticks" in s
            or "/opx/" in s):
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/ethopt/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def gate() -> dict:
    """RB-1: refuse to run a test before premise.json exists with every check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("ETHOPT: premise.json missing (run the premise step D-ETHOPT-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"ETHOPT: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    return pr


def seg_of(d: date) -> str | None:
    for s, (a, b) in SEGS.items():
        if a <= d < b:
            return s
    return None


# ============================================================================ calendar and events
def calendar(path: Path = EVENTS) -> dict:
    """OPTREL's calendar (cpi / nfp with the schedule known before the release, fomc_all incl. unscheduled, every) plus 'fomc':
    the UTC dates of the SCHEDULED FOMC statements whose schedule was known before the statement (the 14:00 ET statement falls
    on the same UTC date)."""
    import polars as pl

    cal = OC.calendar(path)
    ev = pl.read_parquet(path)
    f = []
    for k, ts, kn in zip(ev["kind"].to_list(), ev["scheduled_ts"].to_list(), ev["schedule_known_ts"].to_list(), strict=True):
        if k == "fomc" and kn <= ts:
            f.append(ts.astimezone(UTC).date())
    cal["fomc"] = sorted(set(f))
    return cal


def matched(D: date, cal: dict, strict: bool = False) -> list[date]:
    """OPTREL's frozen rule (optrel.common.matched): same weekday, weeks -4..-1, +1..+4, no FOMC statement within 3 days, no
    calendar event of any kind on the day; strict (arm): no calendar event of any kind within 3 days."""
    return OC.matched(D, cal, strict)


def events(kind: str, rows: dict, cal: dict | None = None, strict: bool = False, with_event: bool = True,
           metric_key: str = "w1", lo: date = FIRST, hi: date = HO[1]) -> dict:
    """optrel.common.events (frozen) on the ETH rows, events restricted to [lo, hi), segments relabelled IS / HO."""
    cal = cal or calendar()
    r = OC.events(kind, rows, cal, strict=strict, with_event=with_event, metric_key=metric_key)
    ev = [x | {"seg": seg_of(x["event"])} for x in r["events"] if lo <= x["event"] < hi]
    miss = [m for m in r["missing"] if lo <= date.fromisoformat(m["event"]) < hi]
    return {"events": ev, "missing": miss}


def ok_rows(path: Path = ROWS) -> dict:
    return OC.ok_rows(path)


def finite(x) -> bool:
    return x is not None and bool(np.isfinite(x))


# ============================================================================ captured appends
def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def origin_registry(rev: str = "origin/main") -> dict:
    from ai_trader.research.relgap.common import origin_registry as _o

    return _o(rev)


def diary(kind: str, title: str, body: str, hyps=(), tags=("ETHOPT",)) -> dict:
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
