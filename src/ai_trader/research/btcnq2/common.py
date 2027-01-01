"""BTCNQ2 shared pieces (IDEATION-22 2027-01-02a programme 3, charter v4; frozen at the premise commit).

Ids: D-BTCNQ2-P (premise, descriptive), MEC-BTCNQ-TAILBETA (primary, mechanical 0.26: BTC_F's daily beta to NQ_F on NQ days
with |z| > 2 against days with |z| <= 1, 2018-26), OSA-NQVAR-TAG (own structural 0.20: an NQ-variance tag against the fixed
10:00-15:00 ET cash tag for joint BTC-NQ 1h moves) and, when the premise's holdout power is < 0.5, the IP-1 later reads
MEC-BTCNQ-TAILBETA-L / OSA-NQVAR-TAG-L.

Inputs (read-only): data/research/cotx/raw BTC_F / NQ_F / ES_F daily closes (yfinance continuous front month, CME trade
dates), data/raw/ext/IDX_VIX_1d and IDX_NDX_1d (QA cross-check), data/raw/ext/NQ_F_1h with TFSESSX's QA (through BTCEQ's
frozen btceq.data), casclong/bn1h BTCUSDT (vovrep.data.bn_bars). Outputs go to data/research/btcnq2/ (guarded, < 20 MB).
Nothing is downloaded, deleted, started or stopped; SPY / SPYUSDT is excluded (never read).

Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.relgap.common import holm, jsonable, sidak  # noqa: F401  (frozen helpers, re-exported)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "btcnq2"
CAP = OUT / "append"
VERSION = "btcnq2.v1"
PROGRAMME = "BTCNQ2"
SEED = 20270103
DAY = 86_400_000
H1 = 3_600_000
EXCLUDED = frozenset({"SPY", "SPYUSDT"})
CUT = "2026-07-01"                             # research.knowledge_cutoff

# ---------------------------------------------------------------------------------------------------- MEC-BTCNQ-TAILBETA
BTCF, NQF, ESF = "BTC_F", "NQ_F", "ES_F"
PERIODS = {"P1": ("2018-01-01", "2021-01-01"), "P2": ("2021-01-01", "2023-01-01"), "P3": ("2023-01-01", "2024-07-01"),
           "P4": ("2024-07-01", CUT)}
PERIOD_NAMES = {"P1": "2018-20", "P2": "2021-22", "P3": "2023-24H1", "P4": "2024H2-26H1"}
IS = ("2018-01-01", CUT)
HO = (CUT, "2026-12-22")                       # the 2026-12-22 rows were fetched intraday (partial): out
YWIN = ("2025-07-01", CUT)                     # one-year window whose worlds give the later read's lines
TAIL, BODY = 2.0, 1.0                          # |z_N| > 2 tail, |z_N| <= 1 body (fixed in the ideation, TW-1)
SD_N = 60                                      # trailing returns for the vol standardisation
SD_MIN = 50                                    # finite returns required among the previous SD_N rows
SHIFT_MIN_W = 8                                # shift worlds: BTC shifted by k whole weeks, k in [8, span - 8]
N_WORLDS = 400                                 # per family and b0
B0_GRID = (0.0, 0.15, 0.30, 0.45)              # common z-beta planted in the null worlds (no real beta is computed)
DELTAS = (0.10, 0.20, 0.30)                    # planted tail - body differences (power)
POWER_B0 = 0.30
SIZE_TOL = 0.06
MIN_TAIL = {"IS": 60, "P": 8, "HO": 5, "L": 8}  # fewer tail days -> inconclusive (data)
LATER_TB = ("2027-01-01", "2028-01-01")
LATER_TB_READ = "2028-01-10"

# ---------------------------------------------------------------------------------------------------- OSA-NQVAR-TAG
SEGS1H = {"IS": ("2024-08-01", CUT), "HO": (CUT, "2026-12-23")}
JZ = 2.0                                       # joint move: |z_B| > 2 and |z_N| > 2, same sign
FAC_DAYS = 60                                  # hour-of-week factor window (calendar days before the trade date start)
FAC_MIN_DAYS = 56                              # the factor needs data back at least this far
HAR_MIN = 500                                  # deseasonalised rows before the first HAR fit
HAR_LAGS = (1, 23, 115)                        # last hour, ~one Globex day, ~one week of kept bars
HAR_EPS = 0.05                                 # log(u + eps), u = r^2 / (factor x trailing mean r^2)
THR_DAYS = 20                                  # trade days of past panel forecasts for B's trailing quantile
THR_MIN = 300
N_FLIP = 20000                                 # day-cluster sign flips (paired recall test)
ALPHA = 0.05
LATER_TAG = ("2027-01-04", "2027-07-01")
LATER_TAG_READ = "2027-07-12"

IDS = ("D-BTCNQ2-P", "MEC-BTCNQ-TAILBETA", "OSA-NQVAR-TAG", "MEC-BTCNQ-TAILBETA-L", "OSA-NQVAR-TAG-L")
PRIOR = {"MEC-BTCNQ-TAILBETA": 0.26, "OSA-NQVAR-TAG": 0.20, "MEC-BTCNQ-TAILBETA-L": 0.26, "OSA-NQVAR-TAG-L": 0.20}
FAMILY = "DESKAUD"                             # BTCEQ's registry label; ledger.family_of -> FORECAST (checked in the premise)


def period_of(ds: str) -> str | None:
    for p, (a, b) in PERIODS.items():
        if a <= ds < b:
            return p
    return None


# ============================================================================ io
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/btcnq2/" not in s + "/" or "/data/lake" in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/btcnq2/)")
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
        raise SystemExit("BTCNQ2: premise.json missing (run D-BTCNQ2-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"BTCNQ2: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    return pr


def today() -> date:
    return datetime.now(UTC).date()


# ============================================================================ origin registry, ledger root, captured appends
def origin_text(rel: str, rev: str = "origin/main") -> bytes:
    import subprocess

    return subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout


def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev).decode("utf-8")).get("hypotheses", {})


def ledger_root() -> Path:
    """Origin copies of the ledger inputs in scratch (env BTCNQ2_SCRATCH, else the system temp dir), never the repo."""
    import os
    import subprocess
    import tempfile

    root = Path(os.environ.get("BTCNQ2_SCRATCH") or tempfile.gettempdir()) / "btcnq2_ledger_root"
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


def diary(kind: str, title: str, body: str, hyps=(), tags=("BTCNQ2",)) -> dict:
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


def finite(x) -> bool:
    return x is not None and bool(np.isfinite(x))
