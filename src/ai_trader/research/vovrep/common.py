"""VOVREP shared pieces (IDEATION-14 2026-12-30c programme 4, charter v3): constants, guarded writes, the RB-1 gate, the
frozen trait rule and the captured appends to the shared files.

Ids: D-VOVREP-0 (premise outputs), REP-VOV-ALLPERP (primary), REP-VOV-BN and, when the premise's holdout power is below 0.5,
the IP-1 later read REP-VOV-ALLPERP-L.

Measurement only. Inputs are read-only: CRYTRAIT's frozen allperp crypto daily panel (data/research/crytrait/panel_daily.parquet,
sha256-pinned), data/research/allperp/kline_1d (OHLC for the panel's rows, checked against the panel's returns and then frozen
here), data/research/casclong/bn1h and bn1h_refresh (Binance USD-M 1h), SIGAUD's daily table and res_sigbias.json (RB-1),
data/research/casclong/by1h (RB-1 of the house path), the lake (instruments; listing times only). Derived data go to
data/research/vovrep/ (guarded). Nothing is downloaded or deleted. config/, crates/, the lake, desk loops, the engine and
pinned / frozen functions (sigaud, tailx, tftrait, stresscorr, crytrait) are imported at most, never edited.

Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "vovrep"
CAP = OUT / "append"
VERSION = "vovrep.v1"
PROGRAMME = "VOVREP"
SEED = 20261341
N_BOOT = 2000
N_PERM = 10_000
H1 = 3_600_000
DAY = 86_400_000

PANEL = ROOT / "data" / "research" / "crytrait" / "panel_daily.parquet"
PANEL_SHA = "daa3908ae6e7f179"                 # sha256 prefix of CRYTRAIT's frozen panel (premise.json holds the full hash)
ALLPERP = ROOT / "data" / "research" / "allperp"
BY1H = ROOT / "data" / "research" / "casclong" / "by1h"
BN1H = ROOT / "data" / "research" / "casclong" / "bn1h"
BN1H_REF = ROOT / "data" / "research" / "casclong" / "bn1h_refresh"
SIGAUD_OUT = ROOT / "data" / "research" / "sigaud"


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


CUT = ms(2026, 7, 1)                       # research.knowledge_cutoff
SEGMENTS = {"IS": "llm_in_sample", "HO": "clean_holdout"}

# ---- universe rules (fixed before any statistic)
# pegged tokens: gold-backed (CRYTRAIT's lesson) and USD stablecoins; their price is tied to an outside asset, so their
# return shape is mechanical. Excluded from both panels; the allperp arm 'with pegged' keeps them (CRYTRAIT's panel as is).
PEGGED = frozenset({"PAXGUSDT", "XAUTUSDT", "USDCUSDT", "USDEUSDT", "FDUSDUSDT"})
FLOOR_B = 0.01                             # SIGAUD's floor: b = mean ln(RV / s^2 + 0.01)

# ---- REP-VOV-ALLPERP (daily; halves by bar open time, CRYTRAIT's D_HALVES)
A_HALVES = {"IS": ((ms(2024, 12, 1), ms(2025, 9, 1)), (ms(2025, 9, 1), CUT)),
            "HO": ((CUT, ms(2026, 10, 1)), (ms(2026, 10, 1), ms(2026, 12, 29)))}
A_SPEC_FLOOR = 90                          # scored days per half: min(90, ceil(0.75 x the half's calendar days))
A_FLOOR_SHARE = 0.75
YOUNG_D = 180                              # arm: age below 180 days at half 1's start

# ---- REP-VOV-BN (Binance 1h; SIGAUD's daily origins, windows inside the half)
BN_END = ms(2026, 12, 28)                  # the bn1h grid ends with the bar opening 2026-12-27 23:00 (refresh files reach 12-28)
# IS halves (lo, split) .. CUT: candidates fixed in the premise from counts (the ideation's long-history splits, later starts with
# the split at the midpoint month, and D-BN1H-QA's pilot halves 2024-07 / 2025-07, the desk's recommendation of 2026-12-30 05:01);
# the premise picks the candidate with the highest IS pilot power (ties: the earlier start, then the earlier split)
BN_IS_CANDIDATES = ((ms(2021, 1, 1), ms(2023, 1, 1)), (ms(2021, 1, 1), ms(2023, 7, 1)), (ms(2021, 1, 1), ms(2024, 1, 1)),
                    (ms(2022, 1, 1), ms(2024, 4, 1)), (ms(2023, 1, 1), ms(2024, 10, 1)), (ms(2024, 1, 1), ms(2025, 4, 1)),
                    (ms(2024, 7, 1), ms(2025, 7, 1)))
BN_HO = ((CUT, ms(2026, 10, 1)), (ms(2026, 10, 1), BN_END))
BN_BYBIT_HALVES = ((ms(2025, 1, 1), ms(2025, 10, 1)), (ms(2025, 10, 1), CUT))   # arm: SIGAUD's own IS halves on Binance
MIN_ORIGINS_HALF = 30                      # SIGAUD's floor (full origins per half)
FILLER_RUN = 3                             # bn1h: bars in runs of >= 3 filler hours (qv == 0, O == H == L == C) are removed

# ---- verdict rule (the ideation's H1 / contradiction bars, REP-VOV-TF's target)
TARGET, LB_BAR, CONTRA = 0.3, 0.1, 0.1
LEVEL = 0.10                               # pass iff rho >= 0.3 and coin-bootstrap P*(rho* <= 0.1) < 0.10 (lower 90 % bound above 0.1)
PRIMARY = "REP-VOV-ALLPERP"
SECONDARIES = ("REP-VOV-BN",)
IDS = (PRIMARY,) + SECONDARIES
FAMILY = {"D-VOVREP-0": "data_quality", "REP-VOV-ALLPERP": "TRAIT", "REP-VOV-BN": "TRAIT", "REP-VOV-ALLPERP-L": "TRAIT"}

# ---- IP-1 later read (registered only if REP-VOV-ALLPERP's holdout power is below 0.5)
L_WINDOWS = (ms(2025, 7, 1), ms(2027, 1, 1), ms(2027, 7, 1))
L_READ = ms(2027, 7, 8)
L_FLOOR = 90


# ============================================================================ IO
def dt(t_ms: int) -> datetime:
    return datetime.fromtimestamp(int(t_ms) / 1000, UTC)


def iso(t_ms) -> str | None:
    return None if t_ms is None else dt(t_ms).strftime("%Y-%m-%dT%H:%M:%SZ")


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
    if isinstance(x, datetime):
        return x.isoformat()
    return x


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/vovrep" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/vovrep/)")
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
        raise SystemExit("VOVREP: premise.json missing (run the premise step D-VOVREP-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        bad = [k for k, v in pr.get("checks", {}).items() if not v]
        raise SystemExit(f"VOVREP: premise checks did not pass (RB-1): {bad}")
    return pr


def a_floor(lo: int, hi: int) -> int:
    """REP-VOV-ALLPERP's scored-day floor for a half: min(90, ceil(0.75 x calendar days))."""
    return int(min(A_SPEC_FLOOR, math.ceil(A_FLOOR_SHARE * ((hi - lo) // DAY))))


# ============================================================================ the trait test and the rule (frozen)
def trait_test(b1, X1, b2, X2, reps: int = N_BOOT, n_perm: int = N_PERM, seed: int = SEED) -> dict:
    """tftrait.common.halves_trait (SIGAUD's partial Spearman of the within-half OLS residuals on [1, controls]; coin
    bootstrap with residuals recomputed per draw; residual permutation p; Fisher companions with SE sqrt(1.06 / (n - 3 - k)))
    at target 0.3, lower bar 0.1, contradiction bar 0.1, then the registered rule."""
    from ai_trader.research.tftrait.common import halves_trait

    t = halves_trait(b1, X1, b2, X2, TARGET, CONTRA, lb_bar=LB_BAR, reps=reps, n_perm=n_perm, seed=seed)
    return t | rule(t)


def rule(t: dict) -> dict:
    """Segment rule: passes iff rho >= 0.3 and the coin-bootstrap P*(rho* <= 0.1) < 0.10; fails iff the bootstrap 95th
    percentile and the Fisher one-sided 95 % upper bound are both below 0.1. Decisive p = the bootstrap P*(rho* <= 0.1);
    analytic companion = Fisher P(rho <= 0.1)."""
    rho = t.get("rho")
    if rho is None or not np.isfinite(rho):
        return {"pass": False, "fail": False, "decisive_p": None, "decisive_p_analytic": None}
    bs, fl, fc = t.get("boot", {}), t.get("fisher_lb", {}), t.get("fisher_contra", {})
    dp, da = bs.get("p_le_bar"), fl.get("p_le_bar")
    ok = bool(rho >= TARGET and dp is not None and dp < LEVEL)
    fail = bool(bs.get("p95") is not None and bs["p95"] < CONTRA and fc.get("ub95") is not None and fc["ub95"] < CONTRA)
    return {"pass": ok, "fail": fail, "decisive_p": dp, "decisive_p_analytic": da}


def two_part(a_pass: bool, a_fail: bool, b_pass: bool, b_fail: bool) -> tuple[str, str, str]:
    """SIGAUD's segment logic: llm_in_sample supports iff it passes, contradicts iff it fails; clean_holdout supports iff
    llm_in_sample supports and clean_holdout passes, contradicts iff it fails; overall supports iff both support,
    contradicts iff either contradicts, else inconclusive."""
    va = "supports" if a_pass else ("contradicts" if a_fail else "inconclusive")
    vb = "supports" if (a_pass and b_pass) else ("contradicts" if b_fail else "inconclusive")
    ov = "supports" if va == vb == "supports" else ("contradicts" if "contradicts" in (va, vb) else "inconclusive")
    return va, vb, ov


def holm(p: dict) -> dict:
    items = sorted((v, k) for k, v in p.items() if v is not None and np.isfinite(v))
    m, o, run = len(items), {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        o[k] = run
    return {k: o.get(k) for k in p}


def sidak(p, n: int):
    if p is None or not np.isfinite(p):
        return None
    return float(1 - (1 - min(max(float(p), 0.0), 1.0)) ** max(int(n), 1))


# ============================================================================ origin's registry and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("VOVREP",)) -> dict:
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
