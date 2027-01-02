"""DESC25 (IDEATION-25 2027-01-02d, d9ee6dd, section 7 rows 10-12; registered db640d4, ledger fad0718): three descriptive
checks with no programme.

- D-BOOKCAND-CENSUS (desc25.census): the book-tier (section 3a, p < 0.15) candidates and whether each has a clean
  out-of-sample read registered.
- D-COTCROWD-WIN (desc25.cotcrowd): share of V11's winning trend legs with COT |z156| >= 1.5 on the position's side at
  least once, and the median days from entry.
- D-STOCKHIST (desc25.stockhist): per Bybit stock / ETF perp underlying, the history on disk and what a 2010-26 daily
  test would need (data gap 2).

Outputs go to data/research/desc25/ (guarded, < 5 MB). Nothing is downloaded; no network call; no lake write. Result rows
and the diary entry are written through hypotheses.record / diary.entry and the appended bytes captured (bystream.common's
helpers) so the commit is built on origin's current blobs.
"""

from __future__ import annotations

import json
from pathlib import Path

from ai_trader.research.bystream import common as BS

ROOT = BS.ROOT
OUT = ROOT / "data" / "research" / "desc25"
CAP = OUT / "append"
VERSION = "desc25.v1"
PROGRAMME = "DESC25"
IDS = ("D-BOOKCAND-CENSUS", "D-COTCROWD-WIN", "D-STOCKHIST")
FAM = "DESKAUD"

log, jsonable, origin_text = BS.log, BS.jsonable, BS.origin_text


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s or "/data/raw" in s:
        raise PermissionError("never write to the lake or raw")
    if "/data/research/desc25/" not in s + "/":
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/desc25/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def save_csv(name: str, df) -> Path:
    p = guard(OUT / name)
    df.to_csv(p, index=False, lineterminator="\n")
    return p


def diary(kind: str, title: str, body: str, hyps=()) -> dict:
    return BS.diary(kind, title, body, hyps=hyps, tags=(PROGRAMME,), cap_dir=CAP)


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    m = jsonable(metrics)
    m.setdefault("tier3a_eligible", False)
    m.setdefault("descriptive", True)
    return BS.record(hid, segment, verdict, m, note, data=data, programme=PROGRAMME, version=VERSION, cap_dir=CAP)
