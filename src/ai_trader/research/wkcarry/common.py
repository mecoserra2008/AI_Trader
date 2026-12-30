"""WKCARRY shared pieces: constants, guarded writes, captured appends to the shared files (diary, results) and the gate.

Measurement only. Inputs are read-only: yfinance daily OHLC of continuous futures (data/research/cotx/raw, trendsr/raw through
trendsr.data.load_px / roll_frame), IDEATION-13's D-FUT-ROLL output (data/research/ideation13/D-FUT-ROLL.json: missed-window
candidate sessions), ES / NQ futures 1h and 5m (data/raw/ext; D-FUTOPEN-QA and the exact equity arm), SESSIG's cached lake
panel (data/research/sessig/panel_1h.parquet; RB-1 of MEC-TFWKND-GAP) and, for the 2027 later read only, the lake through
sessig.data.panel_1h. Derived data go to data/research/wkcarry/ (guarded). Nothing is downloaded or deleted; config/, crates/,
the lake, desk loops, the engine and pinned / frozen functions (trendsr, sessig, tfrisk, janrep, ideation13) are imported at
most, never edited. SPY / SPYUSDT is excluded everywhere (no file of it is read).

Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "wkcarry"
CAP = OUT / "append"
VERSION = "wkcarry.v1"
PROGRAMME = "WKCARRY"
SEED = 20261530
N_BOOT = 2000
H1 = 3_600_000
DAY = 86_400_000
EXCLUDED = frozenset({"SPY", "SPYUSDT"})

# ----------------------------------------------------------------------------------------------- REP-SUNGAP-FUT design
PRIMARY_MARKETS = ("CL", "BRN", "NG", "GC", "SI", "HG")          # trendsr.data codes (BRN = BZ=F, ICE Brent on yfinance)
ARMS = {"equity_index": ("ES", "NQ", "YM", "RTY"), "fx": ("6E", "6J", "6B", "6A", "6C", "6S"), "rates": ("ZT", "ZF", "ZN", "ZB")}
YM_SPEC = ("YM=F", "Equity", "F", "USD", 5, 1.0, "HMUZ", 15)      # as futpanel.data.YM (YM is not a V11 market)
HOURS_PER_DAY = 23                                               # Globex day 18:00 -> 17:00 ET
W_BAR = 4.0                                                      # weekend gap >= 4 house hours (ideation)
W_EFFECT = 6.0                                                   # smaller effect of interest (ideation)
NET_BAR = 3.0                                                    # W - W_weekday >= 3 hours (premise: the Friday close is a settlement)
ERAS = {"A": ("2005-01-01", "2016-01-01"), "B": ("2016-01-01", "2025-07-01")}
PROXY_BREAK = "2025-07-01"                                       # D-FUTOPEN-QA: Monday-row open != Sunday 18:00 ET open from here
HO = ("2026-07-01", "2026-12-23")                                # clean holdout window (void: proxy fails, D-FUTOPEN-QA)
MIN_WEEKENDS = 100                                               # per market and era to enter the pooled statistic
MIN_MARKETS = 4                                                  # per era (else inconclusive)
PIT_SHARE = 0.25                                                 # market-year flagged when weekday-gap share of daily r^2 > 0.25

# ----------------------------------------------------------------------------------------------- REP-SUNGAP-TF-L design
TF_COMMODITY = ("XAUUSDT", "XAGUSDT", "CLUSDT", "BZUSDT")         # sessig.common.COMMODITY (frozen)
TF_LO, TF_HI = "2027-01-03", "2027-06-28"                        # Sunday 18:00 ET bars with New York date in [lo, hi)
TF_READ = "2027-07-06"                                           # refuses before 2027-07-06 00:00 UTC
TF_AS_OF = "2027-07-06T01:00:00"                                 # Lake.read_asof time (UTC)
TF_BAR = 3.0                                                     # reopen bar variance > 3x the house hourly variance
TF_MIN_WEEKS = 15                                                # fewer week clusters -> inconclusive (run true)
TF_LATEST = "2027-06-20"                                         # data-failed (run false) if no commodity bar at / after this

IDS = ("D-WKCARRY-0", "D-FUTOPEN-QA", "REP-SUNGAP-FUT", "REP-SUNGAP-TF-L")
FAMILY = {"D-WKCARRY-0": "data_quality", "D-FUTOPEN-QA": "data_quality", "REP-SUNGAP-FUT": "DESKAUD", "REP-SUNGAP-TF-L": "DESKAUD"}
PRIOR = {"REP-SUNGAP-FUT": 0.500, "REP-SUNGAP-TF-L": 0.500}


def ms_of(s: str) -> int:
    d = datetime.fromisoformat(s)
    d = d if d.tzinfo else d.replace(tzinfo=UTC)
    return int(d.timestamp() * 1000)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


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
    return x


ALLOWED = ("/data/research/wkcarry/", "/data/research/tflate2/")


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if not any(a in s for a in ALLOWED):
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/wkcarry/ or data/research/tflate2/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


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
    """RB-1: refuse to run a test before premise.json exists with every check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("WKCARRY: premise.json missing (run the premise step D-WKCARRY-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        bad = [k for k, v in pr.get("checks", {}).items() if not v]
        raise SystemExit(f"WKCARRY: premise checks did not pass (RB-1): {bad}")
    return pr


def holm(p: dict) -> dict:
    from ai_trader.research.v1ccost.common import holm as _h

    return _h(p)


def sidak(p, n: int):
    from ai_trader.research.v1ccost.common import sidak as _s

    return _s(p, n)


# ----------------------------------------------------------------------------------------------- origin + captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(cap: Path, name: str, b: bytes) -> None:
    with guard(cap / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("WKCARRY",), cap: Path = CAP) -> dict:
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
    _append(cap, f"{md.name}.append", b_md)
    _append(cap, "index.jsonl.append", b_ix)
    return row


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "", registry: dict | None = None,
           programme: str = PROGRAMME, version: str = VERSION, cap: Path = CAP) -> dict:
    """hypotheses.record with the registry patched in memory to origin's; the exact line it wrote is captured."""
    from ai_trader.research import hypotheses as H

    m = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("tier3a_eligible", False)
    m.setdefault("programme", programme)
    m.setdefault("version", version)
    reg = registry if registry is not None else origin_registry()
    old = H.registry
    H.registry = lambda: reg
    try:
        row = H.record(hid, segment, verdict, m, note=note, data=data)
    finally:
        H.registry = old
    _append(cap, "results.append", (json.dumps(row, default=float) + "\n").encode("utf-8"))
    return row
