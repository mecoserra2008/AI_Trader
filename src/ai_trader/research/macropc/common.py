"""MACROPC shared pieces (IDEATION-21 2027-01-01a programme MACROPC, charter v4; frozen at the premise commit).

Ids: D-MACROPC-P (premise, descriptive), OSA-MACROPCA-RV (X beyond Y 0.02: three walk-forward PCA factors of the
cluster-compressed macro panel improve the out-of-sample QLIKE of next-month BTC realised variance over HAR-RV alone) and, where
the premise's holdout power is < 0.5, its later read OSA-MACROPCA-RV-L.

Inputs (read-only): data/research/macro/<SERIES>.parquet (FRED CSV, effective_ts = min(rule_ts, first_seen_ts) per row, the
known_ts of narrative.macro); the lake's FRED / ALFRED vintages (data/lake/alt_series/source=fred) through
macro_models.Vintages for the four revised monthly series; data/research/cotx/raw/BTC-USD.parquet (yfinance daily) before
2021-01-01 and casclong/bn1h BTCUSDT (stresscorr.data.read_bn1h + valid_bars, close of the 23:00 UTC bar) from it; for
RB-1 only data/research/macro_models/m1_res.pkl / m1_eval.json. Outputs go to data/research/macropc/ (guarded, < 20 MB).
Nothing is downloaded, deleted, started or stopped.

Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.relgap.common import holm, jsonable, sidak  # noqa: F401  (frozen helpers, re-exported)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "macropc"
CAP = OUT / "append"
MACRO = ROOT / "data" / "research" / "macro"
COTX = ROOT / "data" / "research" / "cotx" / "raw"
VERSION = "macropc.v1"
PROGRAMME = "MACROPC"
SEED = 20270102
CUT = "2026-07-01"                             # research.knowledge_cutoff
BN_FROM = "2021-01-01"                         # daily closes from bn1h from here, yfinance BTC-USD before (OSA-COTR-BTC's series)
END_MS = 1_798_416_000_000                     # 2026-12-28 00:00 UTC: bars opening before this (vovrep BN_END, OSA-COTR-BTC)

# ---------------------------------------------------------------------------------------------------- macro panel
PANEL_FROM = "2009-01-01"                      # first panel origin month (DFEDTARU / L start 2008-12-16)
PANEL_END = "2026-12-01"                       # panel origins [PANEL_FROM, PANEL_END): the last is 2026-11-01 (HO's last target)
SPEC_TO = "2015-01-01"                         # stationarity transforms chosen on origins before this (no BTC origin is later)
EXCLUDED = {"BAMLH0A0HYM2": "first obs 2023-12-05 (FRED keeps 3 years of ICE indices)",
            "BAMLC0A0CM": "first obs 2023-12-05 (FRED keeps 3 years of ICE indices)",
            "BAMLC0A4CBBB": "first obs 2023-12-05 (FRED keeps 3 years of ICE indices)",
            "SP500": "first obs 2016-12-05 (FRED keeps 10 years of the S&P 500); NASDAQCOM / NASDAQ100 carry equities"}
ALFRED = ("CPILFESL", "PCEPILFE", "UNRATE", "SAHMREALTIME")   # revised monthly series: real-time vintages from the lake
# candidate transforms in order (the first passing ADF p < 0.05 and KPSS p > 0.05 on SPEC window is used, else the last)
CANDS = {
    **{s: ("lvl", "d") for s in ("DGS2", "DGS10", "DGS3MO", "DTB3", "DFF", "DFEDTARU", "DFEDTARL", "ECBDFR", "DFII10",
                                 "T10YIE", "THREEFYTP10", "T10Y3M", "BAA10Y", "UNRATE", "SAHMREALTIME")},
    "VIXCLS": ("llvl", "dlog"),
    **{s: ("dlog",) for s in ("NASDAQCOM", "NASDAQ100", "DTWEXBGS", "DCOILWTICO")},
    "CPILFESL": ("yoy", "dyoy"), "PCEPILFE": ("yoy", "dyoy"),
}
SERIES = tuple(sorted(CANDS))                  # 22 series
STALE_DAYS = {"daily": 20, "monthly": 75}      # a snapshot's last obs older than this at the origin -> missing
ADF_P, KPSS_P = 0.05, 0.05
CORR_CUT = 0.7                                 # hierarchical clustering (average linkage) on 1 - |corr|, cut at 1 - 0.7
N_FAC = 3                                      # PCA factors (fixed before fitting)
MIN_SD = 1e-9
MIN_MACRO_ROWS = 36

# ---------------------------------------------------------------------------------------------------- BTC target and design
TARGET_FROM = "2015-01-01"                     # first target month (HAR terms need Oct-Dec 2014; BTC-USD from 2014-09-17)
N_MIN = 24                                     # training rows before the first forecast
ERAS = {"E1": ("2017-01-01", "2021-01-01"), "E2": ("2021-01-01", CUT)}   # by target month [lo, hi)
HO = (CUT, "2026-12-01")                       # target months Jul .. Nov 2026 (December is incomplete at END_MS)
NW_LAG = 3                                     # Bartlett lag for the DM t on monthly loss differences (IS segments)
NW_LAG_HO = 1
RV_FLOOR = 1e-7
MIN_N = {"pooled": 80, "era": 36, "HO": 5, "later": 10}

# ---------------------------------------------------------------------------------------------------- PS-1(d) / IP-1
SHIFT_MIN = 24                                 # circular shifts of the macro panel rows by >= 24 months
N_AAFT = 400
ARM_SHIFT_STEP = 4                             # arms: every 4th circular shift (their lines carry no verdict weight)
SIZE_TOL = 0.06
RHOS = (0.2, 0.3, 0.4)                         # planted partial correlations (power)
N_POWER = 200
LATER_N = 12                                   # 2027 target months

# ---------------------------------------------------------------------------------------------------- models (arms)
RIDGE_ALPHAS = tuple(float(a) for a in np.logspace(-2, 3, 21))
PLS_K = 2
GBT = {"n_estimators": 100, "max_depth": 2, "learning_rate": 0.05, "subsample": 0.8}
LB_LAGS = (6, 12)

# ---------------------------------------------------------------------------------------------------- later read
LATER = ("2027-01-01", "2028-01-01")
LATER_READ = "2028-01-10"

IDS = ("D-MACROPC-P", "OSA-MACROPCA-RV", "OSA-MACROPCA-RV-L")
PRIOR = {"OSA-MACROPCA-RV": 0.02, "OSA-MACROPCA-RV-L": 0.02}
FAMILY = "macro_models"                        # H-MAC3..9's registry label; ledger.family_of -> FORECAST (premise checks)
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}


def era_of(ds: str) -> str | None:
    for s, (a, b) in ERAS.items():
        if a <= ds < b:
            return s
    if HO[0] <= ds < HO[1]:
        return "HO"
    return None


# ============================================================================ io
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/macropc/" not in s + "/" or "/data/lake" in s or "/data/raw" in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/macropc/)")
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


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def sha_src(p: Path) -> str:
    """sha256[:16] of a source file's LF bytes (the code pins)."""
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]


PINNED = ("common.py", "data.py", "models.py", "run.py", "later.py")
INPUTS = tuple(f"data/research/macro/{s}.parquet" for s in SERIES) + ("data/research/cotx/raw/BTC-USD.parquet",
                                                                      "data/research/casclong/bn1h/BTCUSDT.parquet",
                                                                      "data/research/casclong/bn1h_refresh/BTCUSDT.parquet")


def pins() -> dict:
    here = Path(__file__).resolve().parent
    return {f: sha_src(here / f) for f in PINNED}


def input_hashes() -> dict:
    return {rel: sha_file(ROOT / rel) for rel in INPUTS if (ROOT / rel).is_file()}


def gate(check_inputs: bool = True) -> dict:
    """RB-1: refuse to run before premise.json exists with every check passed, the code pins and input hashes unchanged."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("MACROPC: premise.json missing (run D-MACROPC-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"MACROPC: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    now_p = pins()
    bad = [k for k, v in (pr.get("pins") or {}).items() if now_p.get(k) != v]
    if bad:
        raise SystemExit(f"MACROPC: pinned code changed since the premise (RB-1): {bad}")
    if check_inputs:
        now_h = input_hashes()
        badh = [k for k, v in (pr.get("inputs") or {}).items() if now_h.get(k) != v]
        if badh:
            raise SystemExit(f"MACROPC: inputs changed since the premise (RB-1): {badh}")
    return pr


def today() -> date:
    return datetime.now(UTC).date()


def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def p_cal(t: float | None, line: float) -> float | None:
    """Calibrated one-sided p: norm_sf(t x 1.645 / pass line) (TFFBTC's convention)."""
    if t is None or not np.isfinite(t):
        return None
    return float(norm_sf(t * 1.645 / line))


# ============================================================================ origin registry, ledger root, captured appends
def origin_text(rel: str, rev: str = "origin/main") -> bytes:
    import subprocess

    return subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout


def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev).decode("utf-8")).get("hypotheses", {})


def ledger_root() -> Path:
    """Origin copies of the ledger inputs in scratch (env MACROPC_SCRATCH, else the system temp dir), never the repo."""
    import os
    import subprocess
    import tempfile

    root = Path(os.environ.get("MACROPC_SCRATCH") or tempfile.gettempdir()) / "macropc_ledger_root"
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml",
                "research/ledger/forward_reads.yaml", "scripts/ops/desk_start.sh"):
        r = subprocess.run(["git", "show", f"origin/main:{rel}"], cwd=ROOT, capture_output=True, check=False)
        if r.returncode != 0:
            continue
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(r.stdout)
    return root


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("MACROPC",)) -> dict:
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
