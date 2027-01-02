"""WKDGAP shared pieces (IDEATION-23 2027-01-02b programme WKDGAP, charter v4; frozen at the premise commit).

Ids: D-WKDGAP-P (premise, descriptive), MEC-IEV-SUNGAP (primary, mechanical 0.26: is Sunday's BTC D+1 option priced rich or
cheap against Sunday's realised, relative to midweek?), MEC-IEV-FRIGAP (mechanical 0.26: the same for Friday, release Fridays
excluded), MEC-IEV-WKLEARN (mechanical 0.233: does the Saturday discount follow trailing realised Saturdays more than the
coming ones?) and IP-1 later reads (-L) when the premise's holdout power is below 0.5.

Inputs (read-only): OPTREL's day rows data/research/optrel/days_BTC.parquet (w1 = D+1-expiry ATM total implied variance at D
08:00 UTC), ETHOPT's data/research/ethopt/days_ETH.parquet (ETH arm), bn1h realised variance over D 08:00 -> D+1 08:00 UTC
(holopt.common.rv08, 24 complete hours), WKIEV's frozen Saturday matched rule, anchors and level lines (wkiev.common,
wkiev.stats; read-only imports) and HOLOPT's holiday list / release calendar. THE OPTION FILES (data/research/options*, opx,
deribit_ticks) ARE NOT OPENED. Outputs go to data/research/wkdgap/ (guarded, < 20 MB). Nothing is downloaded, deleted,
started or stopped.

Gap rows (the claim of SUNGAP / FRIGAP): for an anchor day a with anchor Saturday s(a) (Sunday s = a - 1, Friday s = a + 1,
Monday arm s = a - 2, relabel Tuesday s = a + 4) g(a) = ln(RV_08(a) / w1(a)) - mean over matched(s(a)) minus a of
ln(RV_08 / w1), matched = WKIEV's Tuesday-Thursday rule (wkiev.common.sat_matched) on days holding both values.

Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.relgap.common import holm, jsonable, sidak  # noqa: F401  (frozen helpers, re-exported)
from ai_trader.research.wkiev import common as WC

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "wkdgap"
CAP = OUT / "append"
ROWS_BTC = WC.ROWS_BTC
ROWS_ETH = WC.ROWS_ETH
WKIEV_RES = ROOT / "data" / "research" / "wkiev" / "res.json"
HOLOPT_RES = WC.HOLOPT_RES
VERSION = "wkdgap.v1"
PROGRAMME = "WKDGAP"
SEED = 20270103
CUT = WC.CUT
LAST = WC.LAST
ETH_START = date(2024, 11, 21)
GAP_SEGS = ("E1", "E2", "E3")                 # realised needs bn1h (2021 on)
SEGS = WC.SEGS
SEGS_ALL = ("P2020", "E1", "E2", "E3", "HO")
MIN_CELL = 3
BLOCK_LEVEL = WC.BLOCK_LEVEL                  # 4-week blocks
BLOCK_WORLD = WC.BLOCK_TREND                  # 13-week worlds
N_BOOT = 4_000
N_WORLD = 1_000
N_BOOT_WORLD = 400
SIZE_TOL = 0.06
HO_Q = 0.025                                  # HO gap lines at 0.025 / 0.975 (premise fix: ~20 HO rows, 0.05 lines liberal)
# WKLEARN
WIN = 13                                      # weeks back / forward (TW-1)
MIN_WIN = 8                                   # >= 8 of the 13 weeks hold a realised Saturday ratio
LEARN_START = date(2021, 1, 1)
N_SURR = 2_000
MIN_WEEKS_HO = 12

IDS = ("D-WKDGAP-P", "MEC-IEV-SUNGAP", "MEC-IEV-FRIGAP", "MEC-IEV-WKLEARN")
PRIOR = {"MEC-IEV-SUNGAP": 0.26, "MEC-IEV-FRIGAP": 0.26, "MEC-IEV-WKLEARN": 0.233}
FAMILY = "O6FOMC"                             # WKIEV's / HOLOPT's registry label; ledger.family_of -> OPTIONS (checked in the premise)
LATER_READ = "2028-01-10"

seg_of = WC.seg_of
side = WC.side
finite = WC.finite


# ============================================================================ io
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/wkdgap/" not in s + "/" or "/data/research/options" in s or "/data/lake" in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/wkdgap/)")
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
        raise SystemExit("WKDGAP: premise.json missing (run D-WKDGAP-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"WKDGAP: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    return pr


# ============================================================================ inputs
def base(sym_rows: Path = ROWS_BTC, sym: str = "BTCUSDT", last: date = LAST):
    hol = set(WC.holidays())
    cal = WC.calendar()
    near = WC.near_rel(cal)
    rel = WC.rel_days(cal)
    w1 = WC.rows(sym_rows, "w1", last)
    rv = WC.rv08(sym)
    ratio = {d: rv[d] / w1[d] for d in w1 if d in rv}
    return {"hol": hol, "cal": cal, "near": near, "rel": rel, "w1": w1, "rv": rv, "ratio": ratio}


# ============================================================================ origin registry, ledger root, captured appends
origin_text = WC.origin_text
origin_registry = WC.origin_registry


def ledger_root() -> Path:
    os.environ.setdefault("WKIEV_SCRATCH", os.environ.get("WKDGAP_SCRATCH", ""))
    return WC.ledger_root()


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("WKDGAP",)) -> dict:
    """ai_trader.research.diary.entry, then only the bytes it appended are captured (LF) for the commit on origin's blob."""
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
    if b_md.startswith(b"# Diary"):
        b_md = b_md[b_md.index(b"\n## ") + 1:] if b"\n## " in b_md else b_md
    if b_md.count(b"\n## ") + b_md.startswith(b"## ") != 1 or b_ix.count(b"\n") != 1:
        raise RuntimeError("diary capture picked up another writer's bytes; stop and rebuild by hand")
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


def years(d: date) -> float:
    return WC.years(d)


def arr(x) -> np.ndarray:
    return np.asarray(x, float)
