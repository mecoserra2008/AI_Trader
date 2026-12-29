"""Forward-read and trial ledger (LEDGER, 2026-12-27).

Two hand-maintained files, validated against the registry so drift is caught by the tests:

- ``research/ledger/forward_reads.yaml``: every registered forward read (start, read date, feeding loop, post hoc flag,
  status, P(success | no effect)); ids the text detector flags but that are not forward reads sit in ``not_forward``.
- ``research/ledger/trials.yaml``: research families (regexes over the registry ``family`` label), the declared trial
  counts (components) that sit on top of one-trial-per-tested-id, the N each program used, and the inconsistencies.

A program that needs a deflated Sharpe calls ``n_trials(family, as_of)`` (or ``n_trials("PROGRAM", as_of)``).
Bookkeeping only: nothing here reads market data or changes a registration.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import yaml

ROOT = Path(__file__).resolve().parents[3]
READS_PATH = Path("research/ledger/forward_reads.yaml")
TRIALS_PATH = Path("research/ledger/trials.yaml")
REGISTRY_PATH = Path("research/hypotheses.yaml")
RESULTS_PATH = Path("research/hypotheses_results.jsonl")
DESK_START_PATH = Path("scripts/ops/desk_start.sh")

STATUSES = ("running", "running_passive", "stalled", "blocked", "window_closed_unread", "not_started", "not_tracked",
            "read", "conditional_resolved", "conditional_void")
LIVE_STATUSES = ("running", "running_passive")
POST_HOC = ("yes", "selection", "no")
READ_BASES = ("stated", "derived", "count", "at_other_read", "conditional")
FEEDS = ("loop", "desk_sessions", "weekend_mm_runner", "passive", "none")
PROGRAM = "PROGRAM"

_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_ID_LINE = re.compile(r"^  ([A-Za-z][A-Za-z0-9_.+-]*):\s*$")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Text detector for forward reads. "walk-forward", "forward return" and similar historical uses are stripped first.
_STRIP = re.compile(r"walk[- ]forward|forward[- ](return|returns|curve|points|rate|rates|price|prices|vol|variance|looking|fill|fills|"
                    r"start|starting|test block|filter|filtered|filtering|pass|selection|chain|contract)s?\b|filtered forward|"
                    r"forward (in time|-?fill)", re.I)
_PHRASE = re.compile(r"\bforward[- ](only|paper|read|reads|shadow|window|sample|test|check|confirm\w*|scor\w*|run|runner|data|"
                     r"continuation|period|log\w*|marks?|book|calibration|stream|days|weeks|weekends|trial)\b|^forward\b|"
                     r"post-termination|\(forward\)|forward,", re.I | re.M)
_ID_PATTERN = re.compile(r"-F\d*[a-zA-Z]?$|-F\d+[a-z]?$|FWD|-FG\d+$|F$")
# IP-1 later reads are titled "Later read of ..." and say "read once, on or after <date>" without the word "forward"
# (DCHK-6 D-FRH-1: the detector missed them). "Later read" counts in the title only; the read-once phrase in any text field.
_LATER_TITLE = re.compile(r"\blater[- ]reads?\b", re.I)
_READ_ONCE = re.compile(r"\bread once,? on or after\b", re.I)
_TEXT_FIELDS = ("title", "statement", "test", "success", "notes", "segment", "segment_note", "test_from")


def _p(root: Path | None, rel: Path) -> Path:
    return (root or ROOT) / rel


def _as_date(x) -> date | None:
    if x is None:
        return None
    if isinstance(x, date):
        return x
    return date.fromisoformat(str(x)[:10])


# ------------------------------------------------------------------------------------------------------------- loaders
def load_reads(root: Path | None = None) -> dict:
    return yaml.load(_p(root, READS_PATH).read_text(encoding="utf-8"), Loader=_LOADER)


def load_trials(root: Path | None = None) -> dict:
    return yaml.load(_p(root, TRIALS_PATH).read_text(encoding="utf-8"), Loader=_LOADER)


@lru_cache(maxsize=4)
def _registry_cached(path: str, mtime: float) -> tuple[dict, list[str]]:
    text = Path(path).read_text(encoding="utf-8")
    return yaml.load(text, Loader=_LOADER)["hypotheses"], text.split("\n")


def load_registry(root: Path | None = None) -> dict:
    p = _p(root, REGISTRY_PATH)
    return _registry_cached(str(p), p.stat().st_mtime)[0]


def _registry_lines(root: Path | None = None) -> list[str]:
    p = _p(root, REGISTRY_PATH)
    return _registry_cached(str(p), p.stat().st_mtime)[1]


def first_result_dates(root: Path | None = None) -> dict[str, date]:
    """id -> date of its first row in the results file (the id counts as tested from then on)."""
    out: dict[str, date] = {}
    with _p(root, RESULTS_PATH).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            d = _as_date(r.get("ts"))
            if d is not None and (r["id"] not in out or d < out[r["id"]]):
                out[r["id"]] = d
    return out


def desk_loops(root: Path | None = None) -> set[str]:
    """Process names started by scripts/ops/desk_start.sh (`start <name> '...'`)."""
    text = _p(root, DESK_START_PATH).read_text(encoding="utf-8")
    return set(re.findall(r"^start\s+([A-Za-z0-9_]+)\s", text, flags=re.M))


def desk_ids(root: Path | None = None) -> set[str]:
    """Hypothesis ids named in desk_start.sh comments, with ranges expanded (H-IN1F-01..03, H-XT-1..8, H-TSX-7/8,
    H-BOOKX-F1/F1-P/F2: the sub-read F1-P maps to H-BOOKX-F1)."""
    text = _p(root, DESK_START_PATH).read_text(encoding="utf-8")
    out: set[str] = set()
    for m in re.finditer(r"\b([HD]-[A-Z0-9]+(?:-[A-Za-z0-9]+)*?)(-?)([A-Za-z]*)(\d+)((?:\.\.\d+|/[A-Za-z0-9-]+)*)\b", text):
        head, dash, letters, num, tail = m.groups()
        base = f"{head}{dash}{letters}"
        width = len(num)
        out.add(f"{base}{num}")
        for part in re.findall(r"(\.\.\d+|/[A-Za-z0-9-]+)", tail):
            if part.startswith(".."):
                for i in range(int(num) + 1, int(part[2:]) + 1):
                    out.add(f"{base}{str(i).zfill(width)}")
            else:
                sub = part[1:]
                if re.fullmatch(r"\d+", sub):
                    out.add(f"{base}{sub.zfill(width)}")
                elif sub.startswith(letters) and letters:
                    out.add(f"{head}{dash}{sub}")
    out = {i.replace("-F1-P", "-F1") for i in out}
    return out


# ------------------------------------------------------------------------------------------------------------ detector
def _text(v: dict) -> str:
    return " \n".join(str(v.get(f, "")) for f in _TEXT_FIELDS)


def detect_forward_candidates(registry: dict | None = None, root: Path | None = None) -> dict[str, list[str]]:
    """Registry ids that look like forward reads (id pattern, forward_only flag, forward phrasing, or later-read phrasing)."""
    registry = registry if registry is not None else load_registry(root)
    hits: dict[str, list[str]] = {}
    for k, v in registry.items():
        why = []
        if _ID_PATTERN.search(k):
            why.append("id")
        if v.get("forward_only"):
            why.append("forward_only")
        title = str(v.get("title", ""))
        if _PHRASE.search(_STRIP.sub(" ", title)) or _LATER_TITLE.search(title):
            why.append("title")
        elif _PHRASE.search(_STRIP.sub(" ", _text(v))) or _READ_ONCE.search(_text(v)):
            why.append("text")
        if why:
            hits[k] = why
    return hits


def registry_block_text(hid: str, root: Path | None = None) -> str:
    """The id's registry entry plus the comment block it belongs to (back to the previous block separator)."""
    lines = _registry_lines(root)
    starts = [(i, m.group(1)) for i, l in enumerate(lines) if (m := _ID_LINE.match(l))]
    idx = {k: n for n, (_, k) in enumerate(starts)}
    if hid not in idx:
        return ""
    n = idx[hid]
    a = starts[n][0]
    b = starts[n + 1][0] if n + 1 < len(starts) else len(lines)
    j = a - 1
    while j > 0 and (lines[j].strip().startswith("#") or not lines[j].strip()):
        j -= 1  # the leading comment block of this id (it may hold both separators of a block header)
    lead = j + 1
    if any(re.match(r"#\s*(-{10,}|(Block|BLOCK)\b)", lines[i].strip()) for i in range(lead, a)):
        return "\n".join(lines[lead:b])
    head = a
    while j > 0:
        s = lines[j].strip()
        if re.match(r"#\s*-{10,}", s) or re.match(r"#\s*(Block|BLOCK)\b", s) or re.match(r"#\s*-+\s*block\b", s):
            head = j
            break
        if n > 0 and j <= starts[max(n - 60, 0)][0]:
            head = j
            break
        j -= 1
    return "\n".join(lines[head:b])


# ------------------------------------------------------------------------------------------------------------ families
@dataclass(frozen=True)
class Family:
    name: str
    regex: re.Pattern
    components: tuple


def families(root: Path | None = None) -> dict[str, Family]:
    t = load_trials(root)
    return {name: Family(name, re.compile(f["regex"]), tuple(f.get("components") or ())) for name, f in t["families"].items()}


def family_of(label: str, fams: dict[str, Family] | None = None, root: Path | None = None) -> str:
    """Ledger family of a registry `family` label ('OTHER' if no family regex matches)."""
    fams = fams or families(root)
    hits = [n for n, f in fams.items() if f.regex.fullmatch(label)]
    return hits[0] if hits else "OTHER"


def n_trials_breakdown(family: str, as_of=None, root: Path | None = None) -> dict:
    """Trial count of a family (or PROGRAM) at as_of, with its parts. See research/ledger/trials.yaml."""
    as_of = _as_date(as_of) or date.today()
    fams = families(root)
    reg = load_registry(root)
    tested = {k: d for k, d in first_result_dates(root).items() if d <= as_of and k in reg}

    def one(name: str) -> dict:
        f = fams[name]
        comps = [c for c in f.components if _as_date(c["date"]) <= as_of]
        declared = sum(int(c["k"]) for c in comps if c.get("k") is not None)
        covers = [re.compile(c["covers"]) for c in comps if c.get("k") is not None and c.get("covers")]
        ids = [k for k in tested if f.regex.fullmatch(str(reg[k]["family"]))]
        extra = [k for k in ids if not any(c.fullmatch(str(reg[k]["family"])) for c in covers)]
        return {"family": name, "as_of": as_of.isoformat(), "declared": declared, "tested_ids": len(ids),
                "uncovered_ids": len(extra), "n": declared + len(extra),
                "components": [(c["program"], c.get("k")) for c in comps]}

    if family == PROGRAM:
        parts = {n: one(n) for n in fams}
        other = [k for k in tested if family_of(str(reg[k]["family"]), fams) == "OTHER"]
        total = sum(p["n"] for p in parts.values()) + len(other)
        return {"family": PROGRAM, "as_of": as_of.isoformat(), "n": total, "other_ids": len(other),
                "tested_ids": len(tested), "families": {n: p["n"] for n, p in parts.items()}}
    if family == "OTHER":
        other = [k for k in tested if family_of(str(reg[k]["family"]), fams) == "OTHER"]
        return {"family": "OTHER", "as_of": as_of.isoformat(), "declared": 0, "tested_ids": len(other),
                "uncovered_ids": len(other), "n": len(other), "components": []}
    if family not in fams:
        raise KeyError(f"unknown family {family!r}; known: {sorted(fams)} + OTHER, PROGRAM")
    return one(family)


def n_trials(family: str, as_of=None, root: Path | None = None) -> int:
    """The DSR trial count N for `family` (a key of trials.yaml, 'OTHER' or 'PROGRAM') at `as_of` (default today)."""
    return int(n_trials_breakdown(family, as_of, root)["n"])


# --------------------------------------------------------------------------------------------------------------- reads
def forward_reads(status: Iterable[str] | None = None, root: Path | None = None) -> list[dict]:
    reads = load_reads(root)["reads"]
    if status is None:
        return list(reads)
    st = set(status)
    return [r for r in reads if r["status"] in st]


def live_reads(root: Path | None = None) -> list[dict]:
    return forward_reads(LIVE_STATUSES, root)


def read_calendar(year: int, root: Path | None = None) -> list[dict]:
    """Live reads with a read date in `year`, sorted by date."""
    out = [r for r in live_reads(root) if r.get("read_date") and _as_date(r["read_date"]).year == year]
    return sorted(out, key=lambda r: (str(r["read_date"]), r["id"]))


def false_success_budget(reads: Iterable[dict]) -> dict:
    """Expected number of false successes if every listed read has no effect: sum of P(success | null) (exact under any
    dependence, by linearity), with the bounds on P(at least one): max p <= P <= min(1, sum p), and the independent
    value 1 - prod(1 - p). Reads without a p (calibration, descriptive, non-inferiority, ...) are skipped."""
    ps = [float(r["p_success_null"]) for r in reads if r.get("p_success_null") is not None]
    prod = 1.0
    for p in ps:
        prod *= 1.0 - p
    return {"n_reads": len(ps), "expected": sum(ps), "p_any_lower": max(ps) if ps else 0.0,
            "p_any_upper": min(1.0, sum(ps)), "p_any_independent": 1.0 - prod}


# ----------------------------------------------------------------------------------------------------------- validator
def validate(root: Path | None = None) -> list[str]:
    """Problems found (empty list = consistent). Checks the ledger files against the registry, the results file and
    desk_start.sh; see tests/test_ledger.py."""
    problems: list[str] = []
    reg = load_registry(root)
    reads_doc = load_reads(root)
    reads = reads_doc.get("reads") or []
    notf = reads_doc.get("not_forward") or []
    fams = families(root)
    loops = desk_loops(root)
    tested = first_result_dates(root)

    ids = [r["id"] for r in reads]
    nf_ids = [r["id"] for r in notf]
    for dup in {i for i in ids if ids.count(i) > 1} | {i for i in nf_ids if nf_ids.count(i) > 1}:
        problems.append(f"duplicate ledger id {dup}")
    for both in set(ids) & set(nf_ids):
        problems.append(f"{both} is both a forward read and not_forward")
    for i in set(ids) | set(nf_ids):
        if i not in reg:
            problems.append(f"{i} is in the ledger but not in the registry")

    # registry -> ledger: every detected forward candidate and every id named in desk_start.sh is classified
    known = set(ids) | set(nf_ids)
    for k, why in detect_forward_candidates(reg).items():
        if k not in known:
            problems.append(f"{k} looks like a forward read ({','.join(why)}) but is not in the ledger (add it to reads or not_forward)")
    for k in desk_ids(root):
        if k in reg and k not in known:
            problems.append(f"{k} is named in desk_start.sh but not in the ledger")

    for r in reads:
        k = r["id"]
        if k not in reg:
            continue
        if r.get("status") not in STATUSES:
            problems.append(f"{k}: bad status {r.get('status')!r}")
        if r.get("post_hoc") not in POST_HOC:
            problems.append(f"{k}: bad post_hoc {r.get('post_hoc')!r}")
        if r.get("read_basis") not in READ_BASES:
            problems.append(f"{k}: bad read_basis {r.get('read_basis')!r}")
        if r.get("feed") not in FEEDS:
            problems.append(f"{k}: bad feed {r.get('feed')!r}")
        if r.get("registry_family") != reg[k]["family"]:
            problems.append(f"{k}: registry_family {r.get('registry_family')!r} != registry {reg[k]['family']!r}")
        fam = family_of(str(reg[k]["family"]), fams)
        if r.get("ledger_family") != fam:
            problems.append(f"{k}: ledger_family {r.get('ledger_family')!r} != {fam!r} from trials.yaml")
        for fld in ("start", "read_date"):
            v = r.get(fld)
            if v is not None and not _DATE.match(str(v)):
                problems.append(f"{k}: {fld} {v!r} is not YYYY-MM-DD")
        if r.get("read_basis") == "stated":
            if not r.get("read_date"):
                problems.append(f"{k}: read_basis stated without a read_date")
            elif str(r["read_date"]) not in registry_block_text(k, root):
                problems.append(f"{k}: stated read_date {r['read_date']} not found in its registry entry / block")
        if r.get("feed") == "loop":
            if not r.get("loop"):
                problems.append(f"{k}: feed loop without a loop name")
            elif r["loop"] not in loops:
                problems.append(f"{k}: loop {r['loop']!r} is not started by scripts/ops/desk_start.sh")
        elif r.get("loop"):
            problems.append(f"{k}: loop named but feed is {r.get('feed')!r}")
        p = r.get("p_success_null")
        if p is not None and not (0.0 < float(p) < 1.0):
            problems.append(f"{k}: p_success_null {p} outside (0, 1)")
        if r.get("status") in LIVE_STATUSES and p is None and r.get("kind") in ("strategy", "book", "forecast", "gate", "execution", "decision_layer"):
            problems.append(f"{k}: live {r.get('kind')} read without p_success_null")
        if r.get("status") == "read" and k not in tested:
            problems.append(f"{k}: status read but no row in the results file")
        reg_c = (r.get("registered") or {}).get("commit")
        if not reg_c or not re.fullmatch(r"[0-9a-f]{7,40}", str(reg_c)):
            problems.append(f"{k}: registered commit missing or malformed")

    # trials.yaml: disjoint family regexes over the registry labels; components well formed
    labels = sorted({str(v["family"]) for v in reg.values()})
    for lab in labels:
        hit = [n for n, f in fams.items() if f.regex.fullmatch(lab)]
        if len(hit) > 1:
            problems.append(f"registry family label {lab!r} matches several ledger families {hit}")
    for n, f in fams.items():
        for c in f.components:
            if c.get("k") is not None and (not isinstance(c["k"], int) or c["k"] <= 0):
                problems.append(f"{n}/{c.get('program')}: k must be a positive int or null")
            if _as_date(c.get("date")) is None:
                problems.append(f"{n}/{c.get('program')}: component date missing")
            cov = c.get("covers")
            if cov:
                try:
                    cre = re.compile(cov)
                except re.error as e:
                    problems.append(f"{n}/{c.get('program')}: bad covers regex ({e})")
                    continue
                if not any(cre.fullmatch(lab) and f.regex.fullmatch(lab) for lab in labels):
                    problems.append(f"{n}/{c.get('program')}: covers {cov!r} matches no registry label of the family")
    return problems
