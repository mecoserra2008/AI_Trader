"""EUHOL shared pieces (IDEATION-22 2027-01-02a programme 4, charter v4; frozen at the premise commit).

Ids: D-EUHOL-P (premise, descriptive), MEC-EUHOL-CRY (primary, mechanical 0.26: BTC UTC-day RV24 on European bank holidays
with a NYSE session vs matched days), MEC-IEV-EUHOL (mechanical 0.20: BTC D+1 ATM implied variance w1 on the same days) and
the IP-1 later reads MEC-EUHOL-CRY-L / MEC-IEV-EUHOL-L (the 2027 days, read on or after 2028-01-10).

Calendar. The ideation hand-built its list from the Easter date (Easter Monday, Ascension, Whit Monday, 1 May, UK early-May
and summer bank holidays, 26 December). The registered calendar is the union of three published calendars:
  * TARGET2 closing days (ECB): 1 January, Good Friday, Easter Monday, 1 May, 25 and 26 December (no substitute days);
  * England-and-Wales bank holidays (gov.uk list, typed below as UK_PUBLISHED 2018-2027: the statutory rules with substitute
    days plus the proclaimed changes of 2020, 2022 and 2023; uk_rule_days reproduces the list from the rules + UK_PROCLAIMED);
  * German nationwide public holidays: 1 January, Good Friday, Easter Monday, 1 May, Ascension (Easter + 39), Whit Monday
    (Easter + 50), 3 October, 25 and 26 December;
restricted to weekdays with a NYSE session (a QQQ row; ushol.data.qqq_dates; up to QQQ's last row 2026-12-21). The premise
(part a) lists every difference between the hand list and the registered calendar.

Inputs (read-only): ushol.data (QQQ dates, release calendar, FOMCX frozen matched rule, rv_daily on DESKXR's bn1h frame),
OPTREL's day rows data/research/optrel/days_BTC.parquet (w1; the option files are NOT opened), holopt.stats (HOLOPT's frozen
real-design null: weekday x month pseudo-holiday sets and cluster-shift placebo worlds), holmm.data (bn1h quote volume arm).
Outputs data/research/euhol/ (guarded, < 20 MB). Nothing is downloaded, deleted, started or stopped. Principle 1: no LLM
decision is evaluated.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np

from ai_trader.research.relgap.common import holm, jsonable, sidak  # noqa: F401  (frozen helpers, re-exported)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "euhol"
CAP = OUT / "append"
ROWS_BTC = ROOT / "data" / "research" / "optrel" / "days_BTC.parquet"
USHOL_RES = ROOT / "data" / "research" / "ushol" / "res.json"
HOLOPT_RES = ROOT / "data" / "research" / "holopt" / "res.json"
VERSION = "euhol.v1"
PROGRAMME = "EUHOL"
SEED = 20270102
CUT = date(2026, 7, 1)                        # research.knowledge_cutoff
LAST_W1 = date(2026, 12, 17)                  # O6F's LAST (HOLOPT)
QQQ_LAST = date(2026, 12, 21)                 # QQQ's last row; days after it are never classified
RULE = "frozen"                               # USHOL's registered matched rule

IS_SEGS_ID = {"MEC-EUHOL-CRY": ("E1", "E2", "E3"), "MEC-IEV-EUHOL": ("P2020", "E1", "E2", "E3")}
MIN_CELL = 3
SIZE_TOL = 0.06
N_NULL = 20_000
N_PLACEBO = 4_000

IDS = ("D-EUHOL-P", "MEC-EUHOL-CRY", "MEC-IEV-EUHOL", "MEC-EUHOL-CRY-L", "MEC-IEV-EUHOL-L")
PRIOR = {"MEC-EUHOL-CRY": 0.26, "MEC-IEV-EUHOL": 0.20, "MEC-EUHOL-CRY-L": 0.26, "MEC-IEV-EUHOL-L": 0.20}
FAMILY = {"D-EUHOL-P": "TRAIT", "MEC-EUHOL-CRY": "TRAIT", "MEC-EUHOL-CRY-L": "TRAIT",
          "MEC-IEV-EUHOL": "O6FOMC", "MEC-IEV-EUHOL-L": "O6FOMC"}   # USHOL's (-> FORECAST) and OPTREL's (-> OPTIONS) labels
LATER_READ = "2028-01-10"
LATER = (date(2027, 1, 1), date(2028, 1, 1))


def seg_of(d: date) -> str | None:
    from ai_trader.research.holopt import common as HC

    return HC.seg_of(d)


def finite(x) -> bool:
    return x is not None and bool(np.isfinite(x))


# ============================================================================ calendars
def easter(y: int) -> date:
    from ai_trader.research.ushol import data as UD

    return UD._easter(y)


def _first_monday(y: int, mo: int) -> date:
    d = date(y, mo, 1)
    return d + timedelta(days=(0 - d.weekday()) % 7)


def _last_monday(y: int, mo: int) -> date:
    d = date(y + (mo == 12), mo % 12 + 1, 1) - timedelta(days=1)
    return d - timedelta(days=d.weekday() % 7)


def target2_days(y: int) -> dict[date, str]:
    e = easter(y)
    return {date(y, 1, 1): "new_year", e - timedelta(days=2): "good_friday", e + timedelta(days=1): "easter_monday",
            date(y, 5, 1): "may_1", date(y, 12, 25): "christmas", date(y, 12, 26): "dec_26"}


def de_days(y: int) -> dict[date, str]:
    e = easter(y)
    out = target2_days(y)
    out |= {e + timedelta(days=39): "ascension", e + timedelta(days=50): "whit_monday", date(y, 10, 3): "german_unity"}
    return out


def uk_statutory(y: int) -> dict[date, str]:
    """England and Wales bank holidays from the statutory rules with substitute days (before proclaimed changes)."""
    e = easter(y)
    out: dict[date, str] = {}
    ny = date(y, 1, 1)
    out[ny + timedelta(days={5: 2, 6: 1}.get(ny.weekday(), 0))] = "new_year" + ("_sub" if ny.weekday() >= 5 else "")
    out[e - timedelta(days=2)] = "good_friday"
    out[e + timedelta(days=1)] = "easter_monday"
    out[_first_monday(y, 5)] = "uk_early_may"
    out[_last_monday(y, 5)] = "uk_spring"
    out[_last_monday(y, 8)] = "uk_summer"
    c = date(y, 12, 25)
    wd = c.weekday()
    if wd == 5:                                     # Sat 25 / Sun 26 -> Mon 27, Tue 28
        out[date(y, 12, 27)] = "christmas_sub"
        out[date(y, 12, 28)] = "dec_26_sub"
    elif wd == 6:                                   # Sun 25 / Mon 26 -> Mon 26 (Boxing), Tue 27 (Christmas substitute)
        out[date(y, 12, 26)] = "dec_26"
        out[date(y, 12, 27)] = "christmas_sub"
    elif wd == 4:                                   # Fri 25 / Sat 26 -> Mon 28
        out[c] = "christmas"
        out[date(y, 12, 28)] = "dec_26_sub"
    else:
        out[c] = "christmas"
        out[date(y, 12, 26)] = "dec_26"
    return out


# Proclaimed changes to the statutory England-and-Wales list (Royal Proclamations).
UK_PROCLAIMED = {
    2020: {"drop": [date(2020, 5, 4)], "add": {date(2020, 5, 8): "uk_early_may_ve_day"}},
    2022: {"drop": [date(2022, 5, 30)], "add": {date(2022, 6, 2): "uk_spring_moved", date(2022, 6, 3): "uk_platinum_jubilee",
                                                 date(2022, 9, 19): "uk_state_funeral"}},
    2023: {"add": {date(2023, 5, 8): "uk_coronation"}},
}

# The published gov.uk list for England and Wales, typed from the list (not generated): the check compares it with the rules.
UK_PUBLISHED = {
    2018: ("01-01", "03-30", "04-02", "05-07", "05-28", "08-27", "12-25", "12-26"),
    2019: ("01-01", "04-19", "04-22", "05-06", "05-27", "08-26", "12-25", "12-26"),
    2020: ("01-01", "04-10", "04-13", "05-08", "05-25", "08-31", "12-25", "12-28"),
    2021: ("01-01", "04-02", "04-05", "05-03", "05-31", "08-30", "12-27", "12-28"),
    2022: ("01-03", "04-15", "04-18", "05-02", "06-02", "06-03", "08-29", "09-19", "12-26", "12-27"),
    2023: ("01-02", "04-07", "04-10", "05-01", "05-08", "05-29", "08-28", "12-25", "12-26"),
    2024: ("01-01", "03-29", "04-01", "05-06", "05-27", "08-26", "12-25", "12-26"),
    2025: ("01-01", "04-18", "04-21", "05-05", "05-26", "08-25", "12-25", "12-26"),
    2026: ("01-01", "04-03", "04-06", "05-04", "05-25", "08-31", "12-25", "12-28"),
    2027: ("01-01", "03-26", "03-29", "05-03", "05-31", "08-30", "12-27", "12-28"),
}


def uk_rule_days(y: int) -> dict[date, str]:
    out = uk_statutory(y)
    p = UK_PROCLAIMED.get(y, {})
    for d in p.get("drop", []):
        out.pop(d, None)
    out |= p.get("add", {})
    return dict(sorted(out.items()))


def uk_published(y: int) -> list[date]:
    return [date.fromisoformat(f"{y}-{s}") for s in UK_PUBLISHED[y]]


def eu_calendar(y0: int, y1: int) -> dict[date, dict]:
    """{date: {"sources": [T2 / UK / DE], "names": [...]}} of the union (all days, weekends included)."""
    out: dict[date, dict] = {}
    for y in range(y0, y1 + 1):
        for src, f in (("T2", target2_days), ("UK", uk_rule_days), ("DE", de_days)):
            for d, n in f(y).items():
                e = out.setdefault(d, {"sources": [], "names": []})
                if src not in e["sources"]:
                    e["sources"].append(src)
                if n not in e["names"]:
                    e["names"].append(n)
    return dict(sorted(out.items()))


def hand_days(y0: int, y1: int) -> dict[date, str]:
    """The ideation's hand list: Easter Monday, Ascension, Whit Monday, 1 May, first Monday of May, last Monday of August,
    26 December (fixed date), weekdays only."""
    out: dict[date, str] = {}
    for y in range(y0, y1 + 1):
        e = easter(y)
        for d, n in ((e + timedelta(days=1), "easter_monday"), (e + timedelta(days=39), "ascension"),
                     (e + timedelta(days=50), "whit_monday"), (date(y, 5, 1), "may_1"), (_first_monday(y, 5), "uk_early_may"),
                     (_last_monday(y, 8), "uk_summer"), (date(y, 12, 26), "dec_26")):
            if d.weekday() < 5:
                out.setdefault(d, n)
    return dict(sorted(out.items()))


def category(info: dict) -> str:
    """Arm categories: 'both' (a UK holiday that is also TARGET2 / German: Easter Monday, 26 December, 1 May on an early-May
    Monday), 'uk_only' (early May, summer, substitutes, proclaimed days) and 'continental_only' (Ascension, Whit Monday, 1 May,
    3 October)."""
    s = set(info["sources"])
    if "UK" in s and s & {"T2", "DE"}:
        return "both"
    return "uk_only" if s == {"UK"} else "continental_only"


def nyse_dates() -> list[date]:
    from ai_trader.research.ushol import data as UD

    return UD.qqq_dates()


def nyse_holidays(start: date = date(2015, 1, 1)) -> list[date]:
    """USHOL's frozen gap list (weekdays without a QQQ row up to QQQ's last row); HOLOPT drops the 12-22 artefact."""
    from ai_trader.research.holopt import common as HC

    return HC.holidays(start)


def eu_holidays(start: date = date(2018, 1, 1), end: date = QQQ_LAST) -> dict[date, dict]:
    """The registered day list: weekdays of the union calendar with a QQQ row, start <= d <= min(end, QQQ's last row)."""
    have = set(nyse_dates())
    cal = eu_calendar(start.year, end.year)
    return {d: v for d, v in cal.items() if start <= d <= min(end, QQQ_LAST) and d.weekday() < 5 and d in have}


def release_calendar() -> dict:
    from ai_trader.research.ushol import data as UD

    return UD.calendar()


def rows(path: Path = ROWS_BTC, key: str = "w1", last: date = LAST_W1) -> dict:
    from ai_trader.research.holopt import common as HC

    return HC.rows(path, key, last)


def rv24(sym: str = "BTCUSDT") -> dict:
    from ai_trader.research.ushol import data as UD

    return UD.rv_daily(sym)[0]


def rv_hours(sym: str, h0: int, h1: int) -> dict:
    """{date: sum of squared bn1h log returns of the bars opening at h0 .. h1 - 1 UTC} (all h1 - h0 bars present)."""
    from ai_trader.research.deskxr import data as DXD

    f, _ = DXD.bn_bars_frame(sym)
    ts = f["close_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    r = f["ret"].to_numpy().astype(float)
    acc: dict = {}
    for t, v in zip(ts, r, strict=True):
        o = t - 3_600_000
        h = (o // 3_600_000) % 24
        if h0 <= h < h1 and np.isfinite(v):
            dd = datetime.fromtimestamp(int(o) / 1000, UTC).date()
            a = acc.setdefault(dd, [0.0, 0])
            a[0] += v * v
            a[1] += 1
    return {d: s for d, (s, n) in acc.items() if n == h1 - h0 and s > 0}


# ============================================================================ io
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/euhol/" not in s + "/" or "/data/lake" in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/euhol/)")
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
    """RB-1: refuse to run before premise.json exists with every check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("EUHOL: premise.json missing (run D-EUHOL-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"EUHOL: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    return pr


# ============================================================================ origin registry, ledger root, captured appends
def origin_text(rel: str, rev: str = "origin/main") -> bytes:
    import subprocess

    return subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout


def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev).decode("utf-8")).get("hypotheses", {})


def ledger_root() -> Path:
    """Origin copies of the ledger inputs in scratch (env EUHOL_SCRATCH, else the system temp dir), never the repo."""
    import os
    import subprocess
    import tempfile

    root = Path(os.environ.get("EUHOL_SCRATCH") or tempfile.gettempdir()) / "euhol_ledger_root"
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml",
                "research/ledger/forward_reads.yaml", "scripts/ops/desk_start.sh"):
        r = subprocess.run(["git", "show", f"origin/main:{rel}"], cwd=ROOT, capture_output=True)
        if r.returncode != 0:
            continue
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(r.stdout)
    return root


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("EUHOL",)) -> dict:
    """ai_trader.research.diary.entry, then the bytes it appended are captured (LF) for the commit on origin's blob."""
    from ai_trader.core.time import now
    from ai_trader.research import diary as DY

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = DY.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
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
