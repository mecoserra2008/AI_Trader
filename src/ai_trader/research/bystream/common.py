"""BYSTREAM shared pieces (IDEATION-22 2027-01-02a, commit f450e59, section 7 row 2, D-BYSTREAM-P; charter v4): constants,
guarded writes, the frozen stream reader with its sha gate, and the captured appends to the shared files.

D-BYSTREAM-P (registered 46da24d) rebuilds spec A's Bybit-only stream from frozen code (TSTOP's by walk on CAPTRUE's 595
coins: captrue.data.coin_stream + tstop.core.walk_symbol at trend_sleeves.stop_k(4.0) = 3.96 from 2024-07-01) and freezes it as
data/research/bystream/stream.parquet for BYBOOK and TSTOPBY. Frozen / pinned code is imported, never edited. Outputs go to
data/research/bystream/ (guarded, < 20 MB). Nothing is downloaded or deleted; no lake write. Principle 1: no LLM decision.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "bystream"
CAP = OUT / "append"
VERSION = "bystream.v1"
PROGRAMME = "BYSTREAM"
SEED = 20270102
DAY = 86_400_000
H1 = 3_600_000
H4 = 4 * H1


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


def iso(t: int | None) -> str | None:
    return None if t is None else datetime.fromtimestamp(int(t) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


CUT = ms(2026, 7, 1)
BY_START = ms(2024, 7, 1)                       # the walk start (TSTOP / CAPTRUE)
BY_END = ms(2026, 12, 29)                       # by1h bars opening before this instant (CAPTRUE)
SEGS = {"IS": (BY_START, CUT), "HO": (CUT, BY_END)}
K_STOP = 3.96                                   # trend_sleeves.stop_k(4.0)
TS_HOURS = (24.0, 72.0, 120.0, 1200.0)          # edge20.book.time_stop_r horizons stored in the artefact
CLUS_ORIGIN_RB1 = ms(2025, 6, 1)                # the one CLUSX by1h origin rebuilt for RB-1 (iii)
PARTS = ("unlab", "all")
N_RELABEL = 200                                 # persistent relabels for the budget-matched random-pair count
SLOT_ARMS = (3, 5, 10)
RB1_TSTOP = {"IS": {"winners": 2402, "closed_winners": 2300, "losers": 6953, "open_at_end": 118, "open_added_by_rule": 102},
             "HO": {"winners": 669, "closed_winners": 459, "losers": 1681, "open_at_end": 235, "open_added_by_rule": 210}}
RB1_CAPTRUE = {"coins": 595, "warm": 553, "n_closed": 11393, "n_open": 353, "six_sigma": {"IS": 2660, "HO": 528}}
FAMILY = {"D-BYSTREAM-P": "DESKAUD"}
STREAM = OUT / "stream.parquet"
FROZEN_MODULES = ("src/ai_trader/research/tstop/core.py", "src/ai_trader/research/tstop/data.py", "src/ai_trader/research/captrue/data.py",
                  "src/ai_trader/research/captrue/common.py", "src/ai_trader/research/edge20/book.py", "src/ai_trader/research/clusx/frozen.py",
                  "src/ai_trader/research/clusrisk/common.py", "src/ai_trader/research/bystream/build.py", "src/ai_trader/research/bystream/common.py")


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [jsonable(v) for v in o.tolist()]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_lf(p: Path) -> str:
    """sha256 of a text file with CRLF normalised to LF (what git stores)."""
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s:
        raise PermissionError("never write to the lake")
    if "/data/research/bystream" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/bystream/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def origin_text(rel: str, rev: str = "origin/main") -> str:
    return subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")


# ============================================================================ the frozen stream (reader + gate)
def gate() -> dict:
    """RB-1 for every consumer (BYBOOK, TSTOPBY): premise.json all_pass and the stream parquet's sha256 unchanged."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("BYSTREAM: premise.json missing (run bystream.build first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"BYSTREAM: checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    if sha_file(STREAM) != pr["stream_sha256"]:
        raise SystemExit("BYSTREAM: stream.parquet changed since the premise (RB-1)")
    return pr


def read_stream() -> dict:
    """The frozen stream as numpy columns (closed and open trades; exit_ms INF and net_r NaN for open trades)."""
    import polars as pl

    df = pl.read_parquet(STREAM)
    inf = np.iinfo(np.int64).max
    out = {c: df[c].to_numpy() for c in df.columns}
    out["exit_i"] = np.where(df["exit_ms"].is_null().to_numpy(), inf, df["exit_ms"].fill_null(inf).to_numpy()).astype(np.int64)
    out["R"] = df["net_r"].fill_null(np.nan).to_numpy().astype(float)
    out["symbol"] = np.asarray(df["symbol"].to_list(), dtype=object)
    out["why"] = np.asarray(df["why"].to_list(), dtype=object)
    return out


# ============================================================================ captured appends to the shared files
def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("BYSTREAM",), cap_dir: Path | None = None) -> dict:
    """ai_trader.research.diary.entry, then only this entry's block and index line are captured (LF) for the commit on origin's
    blob (another programme may append in the same instant)."""
    from ai_trader.core.time import now
    from ai_trader.research import diary as D

    d = ROOT / "research" / "diary"
    md0 = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md0.stat().st_size if md0.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    md = d / f"{datetime.fromisoformat(row['ts']):%Y-%m-%d}.md"
    with md.open("rb") as f:
        f.seek(s_md if md.name == md0.name else 0)
        b_md = f.read()
    with ix.open("rb") as f:
        f.seek(s_ix)
        b_ix = f.read()
    head = f"## {row['ts'][11:16]} UTC [{kind}] {title}".encode("utf-8")
    i = b_md.find(head)
    if i < 0:
        raise RuntimeError("diary capture: own entry not found; stop and rebuild by hand")
    j = b_md.find(b"\n## ", i + 1)
    blk = b_md[i:] if j < 0 else b_md[i:j + 1]
    lines = [ln for ln in b_ix.splitlines(keepends=True) if json.loads(ln).get("ts") == row["ts"] and json.loads(ln).get("title") == title]
    if len(lines) != 1:
        raise RuntimeError("diary capture: own index line not found exactly once; stop and rebuild by hand")
    cap = cap_dir or CAP
    cap.mkdir(parents=True, exist_ok=True)
    with (cap / f"{md.name}.append").open("ab") as g:
        g.write(blk.replace(b"\r\n", b"\n"))
    with (cap / "index.jsonl.append").open("ab") as g:
        g.write(lines[0].replace(b"\r\n", b"\n"))
    return row


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "", programme: str = PROGRAMME,
           version: str = VERSION, cap_dir: Path | None = None) -> dict:
    """hypotheses.record with the registry patched in memory to origin's; the exact line it wrote is captured."""
    import yaml

    from ai_trader.research import hypotheses as H

    m = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("programme", programme)
    m.setdefault("version", version)
    reg = yaml.safe_load(origin_text("research/hypotheses.yaml")).get("hypotheses", {})
    old = H.registry
    H.registry = lambda: reg
    try:
        row = H.record(hid, segment, verdict, m, note=note, data=data)
    finally:
        H.registry = old
    cap = cap_dir or CAP
    cap.mkdir(parents=True, exist_ok=True)
    with (cap / "results.append").open("ab") as g:
        g.write((json.dumps(row, default=float) + "\n").encode("utf-8"))
    return row
