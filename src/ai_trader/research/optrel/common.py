"""OPTREL shared pieces (IDEATION-19 2026-12-30h programme 6, charter v4): constants, guarded writes, the release calendar,
O6F's matched-day rule generalised to CPI / NFP, the RB-1 gate and the captured appends to the shared files.

Ids: D-OPTREL-P (premise outputs, descriptive), MEC-IEV-NFP (primary, mechanical, prior 0.26), MEC-IEV-CPI-ALL (mechanical,
prior 0.26) and the IP-1 later reads MEC-IEV-NFP-L / MEC-IEV-CPI-ALL-L (2027 releases).

Measurement only. Inputs are read-only: the release calendar data/research/news/events/events.parquet; O6F's estimator
(o6fomc.build.price_day on optw3.common.Ctx3 + o6fomc.build.fix_ext: the D+1-expiry ATM total implied variance at D 08:00 UTC
from the OPTW2 svi smiles fitted on the option history's hour-07 trades, then the SVIX tick-built fits after the OPTW2 end);
O6F's rows data/research/o6fomc/days_BTC.parquet and FOMCX's res_fomcx.json for RB-1. The irreplaceable option history
(data/research/options) is NOT opened by this programme: O6F's estimator reads the fits derived from it. Derived data go to
data/research/optrel/ (guarded, < 20 MB). Nothing is downloaded or deleted. config/, crates/, the lake, desk loops, the engine,
the live gates and pinned / frozen functions (o6fomc, optw2, optw3, fomcx, relgap) are imported at most, never edited.

Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np

from ai_trader.research.relgap.common import holm, jsonable, sidak  # noqa: F401  (frozen helpers, re-exported)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "optrel"
CAP = OUT / "append"
EVENTS = ROOT / "data" / "research" / "news" / "events" / "events.parquet"
O6F_DAYS = ROOT / "data" / "research" / "o6fomc" / "days_BTC.parquet"
FOMCX_RES = ROOT / "data" / "research" / "fomcx" / "res_fomcx.json"
VERSION = "optrel.v1"
PROGRAMME = "OPTREL"
SEED = 20261931
COIN = "BTC"
CUT = date(2026, 7, 1)                       # research.knowledge_cutoff
FIRST = date(2020, 1, 1)

ERAS = {"E1": (date(2021, 1, 1), date(2023, 1, 1)), "E2": (date(2023, 1, 1), date(2024, 7, 1)),
        "E3": (date(2024, 7, 1), CUT)}
IS_ERAS = ("E1", "E2", "E3")
A2020 = (date(2020, 1, 1), date(2021, 1, 1))
HO = (CUT, date(2027, 1, 1))
SEGS = ERAS | {"A2020": A2020, "HO": HO}

MATCH_WEEKS = (-4, -3, -2, -1, 1, 2, 3, 4)   # O6F's MATCH_WEEKS
EXCL_FOMC = 3                                # O6F's: no matched day within 3 calendar days of any FOMC statement
EXCL_ANY_STRICT = 3                          # the ideation's literal wording (arm): no calendar event of any kind within 3 days
MIN_MATCHED = 2                              # FOMCX's IEV_MIN_MATCHED
N_BOOT = 10_000
REPS_CAL = 20_000                            # FOMCX's REPS_CAL
MIN_EV_ERA = 5                               # fewer events in an IS era -> that era cannot pass (inconclusive)
MIN_EV_HO = 2

KINDS = {"MEC-IEV-NFP": "nfp", "MEC-IEV-CPI-ALL": "cpi"}
IDS = ("D-OPTREL-P", "MEC-IEV-NFP", "MEC-IEV-CPI-ALL", "MEC-IEV-NFP-L", "MEC-IEV-CPI-ALL-L")
FAMILY = "O6FOMC"                            # ledger.family_of -> OPTIONS (checked in the premise on origin's trials.yaml)
PRIOR = {"MEC-IEV-NFP": 0.26, "MEC-IEV-CPI-ALL": 0.26, "MEC-IEV-NFP-L": 0.26, "MEC-IEV-CPI-ALL-L": 0.26}
LATER_READ = "2028-01-10"
LATER = (date(2027, 1, 1), date(2028, 1, 1))


# ============================================================================ io
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/optrel/" not in s or "/data/research/options" in s or "/data/lake" in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/optrel/)")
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
        raise SystemExit("OPTREL: premise.json missing (run the premise step D-OPTREL-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"OPTREL: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    return pr


def seg_of(d: date) -> str | None:
    for s, (a, b) in SEGS.items():
        if a <= d < b:
            return s
    return None


# ============================================================================ calendar and matched days
def calendar(path: Path = EVENTS) -> dict:
    """{'cpi': [UTC dates], 'nfp': [...], 'fomc_all': [UTC dates of every FOMC statement incl. unscheduled], 'every': set of
    UTC dates of every calendar row of any kind}. CPI / NFP rows count only when the schedule was known before the release (PIT),
    as FOMCX's calendar()."""
    import polars as pl

    ev = pl.read_parquet(path)
    out: dict = {"cpi": [], "nfp": [], "fomc_all": [], "every": set()}
    for k, ts, kn in zip(ev["kind"].to_list(), ev["scheduled_ts"].to_list(), ev["schedule_known_ts"].to_list(), strict=True):
        d = ts.astimezone(UTC).date()
        out["every"].add(d)
        if k in ("fomc", "fomc_unscheduled"):
            out["fomc_all"].append(d)
        if k in ("cpi", "nfp") and kn <= ts:
            out[k].append(d)
    for k in ("cpi", "nfp", "fomc_all"):
        out[k] = sorted(set(out[k]))
    return out


def matched(D: date, cal: dict, strict: bool = False, weeks=MATCH_WEEKS) -> list[date]:
    """FOMCX's frozen REP-IEV-CPI rule (fomcx.common.o6f_matched with extra_excl = every calendar date but D): same weekday as D
    at weeks -4..-1, +1..+4; no FOMC statement within 3 calendar days; no calendar event of any kind on the day.
    strict (arm): no calendar event of any kind within 3 calendar days (the ideation's literal wording)."""
    out = []
    for k in weeks:
        m = D + timedelta(days=7 * k)
        if any(abs((m - x).days) <= EXCL_FOMC for x in cal["fomc_all"]):
            continue
        if m in cal["every"] and m != D:
            continue
        if strict and any(abs((m - x).days) <= EXCL_ANY_STRICT for x in cal["every"] if x != D):
            continue
        out.append(m)
    return out


def events(kind: str, rows: dict, cal: dict | None = None, strict: bool = False, with_event: bool = True,
           metric_key: str = "w1") -> dict:
    """Events of one kind: release dates holding an ok row (finite w1 > 0) with >= 2 matched days holding an ok row with finite rv1
    (FOMCX's iev_events). lev = ln w(D) - mean ln w(matched); iev = w(D) / mean w(matched) - 1 (O6F's metric, arm).
    with_event False: the event day's w is not read (premise)."""
    cal = cal or calendar()
    out, missing = [], []
    for D in cal[kind]:
        if D not in rows:
            missing.append({"event": str(D), "why": "no ok row"})
            continue
        m = [x for x in matched(D, cal, strict) if x in rows and _finite(rows[x].get("rv1")) and _finite(rows[x].get(metric_key))]
        if len(m) < MIN_MATCHED:
            missing.append({"event": str(D), "why": f"{len(m)} matched days"})
            continue
        e = {"event": D, "seg": seg_of(D), "kind": kind, "wm": [float(rows[x][metric_key]) for x in m], "matched": m}
        if with_event:
            w = rows[D].get(metric_key)
            if not _finite(w):
                missing.append({"event": str(D), "why": f"no {metric_key}"})
                continue
            e["w_e"] = float(w)
            e["lev"] = float(np.log(e["w_e"]) - np.mean(np.log(e["wm"])))
            e["iev"] = e["w_e"] / float(np.mean(e["wm"])) - 1.0
        out.append(e)
    return {"events": out, "missing": missing}


def _finite(x) -> bool:
    return x is not None and bool(np.isfinite(x))


def ok_rows(path: Path) -> dict:
    """{date: row} of ok rows with finite positive w1 (FOMCX's o6f_days rule)."""
    import polars as pl

    d = pl.read_parquet(path).filter(pl.col("ok").fill_null(False))
    out = {}
    for r in d.iter_rows(named=True):
        w = r.get("w1")
        if w is not None and np.isfinite(w) and w > 0:
            out[r["day"]] = r
    return out


# ============================================================================ captured appends
def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def origin_registry(rev: str = "origin/main") -> dict:
    from ai_trader.research.relgap.common import origin_registry as _o

    return _o(rev)


def diary(kind: str, title: str, body: str, hyps=(), tags=("OPTREL",)) -> dict:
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
