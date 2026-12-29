"""TFRISK shared pieces: paths, the write guard (data/research/tfrisk/ only), JSON helpers, origin reads (PS-1), the
TradFi universe, US-equity sessions with the full 2026 NYSE tables, captured appends to the shared files (results, diary)
for AC-1 commits.

Read-only on everything operational: data/lake, data/live, data/journal, research/desk archives, data/research inputs.
Nothing is downloaded, deleted, started or stopped. SPYUSDT is excluded from every universe here."""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

from ai_trader.research.dchk9.common import cited, origin_text, premise  # noqa: F401  (origin reads for PS-1)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "tfrisk"
LAKE = ROOT / "data" / "lake"
VERSION = "tfrisk.v1"
MIN = 60_000
H1 = 3_600_000
DAY = 86_400_000
EXCLUDED = frozenset({"SPYUSDT"})
TRADFI_TYPES = ("stock", "ETF", "commodity", "forex")
NY = ZoneInfo("America/New_York")
# NYSE 2026 full closures and 13:00 ET early closes (research/tradfi_session_study.py NYSE_HOLIDAYS / NYSE_EARLY_CLOSES,
# from the NYSE press release); costaud.premise.session_of only lists the Nov-Dec ones, Part A needs the rest.
HOLIDAYS = frozenset({"2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03",
                      "2026-09-07", "2026-11-26", "2026-12-25"})
EARLY = frozenset({"2026-11-27", "2026-12-24"})


def ms(y: int, m: int, d: int, h: int = 0, mi: int = 0) -> int:
    return int(datetime(y, m, d, h, mi, tzinfo=UTC).timestamp() * 1000)


def dt(t_ms: int) -> datetime:
    return datetime.fromtimestamp(int(t_ms) / 1000, UTC)


def iso(t_ms) -> str | None:
    return None if t_ms is None else dt(t_ms).strftime("%Y-%m-%dT%H:%M:%SZ")


AS_OF = ms(2026, 12, 29, 20)       # data cut of the exact checks (lake rows with known_ts < AS_OF)


def jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in x]
    if isinstance(x, (datetime, date)):
        return x.isoformat()
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):
        try:
            return jsonable(x.item())
        except (ValueError, AttributeError):
            pass
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents and p != OUT.resolve():
        raise SystemExit(f"TFRISK refuses to write {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def exists(name: str) -> bool:
    return (OUT / name).exists()


def log(*a) -> None:
    print(*a, flush=True)


def read_json(p: Path, default: Any = None) -> Any:
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return default


def jsonl(p: Path) -> list[dict]:
    out = []
    if not Path(p).is_file():
        return out
    with Path(p).open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out


def duck(mem: str = "350MB"):
    import duckdb

    c = duckdb.connect(":memory:")
    c.execute(f"SET memory_limit = '{mem}'")
    c.execute("SET threads = 1")
    c.execute("SET TimeZone = 'UTC'")
    return c


def q(p: Path) -> str:
    return str(p).replace("\\", "/")


# ---------------------------------------------------------------------------------------------- universe and sessions
def instruments(as_of_ms: int = AS_OF):
    """Latest linear instrument row per symbol known at as_of (symbol, symbol_type, max_leverage, launch_ts)."""
    from ai_trader.storage.lake import Lake

    df = Lake().read_asof("instruments", dt(as_of_ms), columns=["symbol", "category", "symbol_type", "max_leverage", "launch_ts", "tick_size"])
    import polars as pl

    return df.filter(pl.col("category") == "linear")


def tradfi_types(as_of_ms: int = AS_OF) -> dict[str, str]:
    import polars as pl

    d = instruments(as_of_ms).filter(pl.col("symbol_type").is_in(list(TRADFI_TYPES)) & ~pl.col("symbol").is_in(list(EXCLUDED)))
    return dict(zip(d["symbol"].to_list(), d["symbol_type"].to_list(), strict=True))


def session_of(t_ms) -> np.ndarray:
    """costaud.premise.session_of with the full 2026 NYSE closure / early-close tables: weekend (Fri 17:00 ET -> Sun
    18:00 ET) first; on NYSE trading days us_cash 09:30-16:00 ET (13:00 on early closes), extended 04:00-09:30 and
    close-20:00 ET; everything else (incl. holidays) closed_weekday."""
    out = []
    for t in np.asarray(t_ms, np.int64).ravel():
        d = datetime.fromtimestamp(int(t) / 1000, UTC).astimezone(NY)
        wd, mins = d.isoweekday(), d.hour * 60 + d.minute
        if (wd == 5 and mins >= 17 * 60) or wd == 6 or (wd == 7 and mins < 18 * 60):
            out.append("weekend")
            continue
        day = d.date().isoformat()
        if wd >= 6 or day in HOLIDAYS:
            out.append("closed_weekday")
            continue
        close = 13 * 60 if day in EARLY else 16 * 60
        if 9 * 60 + 30 <= mins < close:
            out.append("us_cash")
        elif 4 * 60 <= mins < 9 * 60 + 30 or close <= mins < 20 * 60:
            out.append("extended")
        else:
            out.append("closed_weekday")
    return np.array(out, dtype=object)


# ----------------------------------------------------------------------- captured appends to shared files (AC-1)
CAP = OUT / "append"


def _capture(path: Path, s0: int, name: str) -> None:
    with path.open("rb") as f:
        f.seek(s0)
        b = f.read()
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("TFRISK",)) -> dict:
    from ai_trader.core.time import now
    from ai_trader.research import diary as D

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    _capture(md, s_md, f"{md.name}.append")
    _capture(ix, s_ix, "index.jsonl.append")
    return row


def registry_patch() -> dict:
    """Origin's registry in memory (the working-tree research/hypotheses.yaml lags origin; it is never edited here)."""
    import yaml

    from ai_trader.research import hypotheses as H

    reg = yaml.safe_load(origin_text("research/hypotheses.yaml"))["hypotheses"]
    H.registry = lambda: reg
    return reg


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    from ai_trader.research import hypotheses as H

    p = ROOT / "research" / "hypotheses_results.jsonl"
    s0 = p.stat().st_size
    m = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("tier3a_eligible", False)
    m.setdefault("run", True)
    m.setdefault("programme", "TFRISK")
    m.setdefault("version", VERSION)
    row = H.record(hid, segment, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row
