"""CRYSESS shared pieces (IDEATION-14 2026-12-30c programme 5, charter v3): constants, the NYSE calendar and ET bar labels,
guarded writes, the RB-1 gate, the frozen trait rule and the captured appends to the shared files.

Ids: D-CRYSESS-0 (premise outputs), TRT-USOPEN-CRY (primary), TRT-USHRVAR-CRY and the IP-1 later read TRT-USOPEN-CRY-L.

Measurement only. Inputs are read-only: data/research/casclong/by1h (Bybit 1h perps incl. stopped ones; SIGAUD's frame),
SIGAUD's daily table and res_sigbias.json (RB-1 and the b / turnover / sigma / age controls), TFTRAIT's stored TradFi tables and
res_gap.json (RB-1 of TRT-TFGAP), data/research/casclong/bn1h + bn1h_refresh and VOVREP's frozen bn_daily.parquet (the Binance
arm), the lake (instruments; the later read's 2027 bars). Derived data go to data/research/crysess/ (guarded). Nothing is
downloaded or deleted. config/, crates/, the lake, desk loops, the engine and pinned / frozen functions (sigaud, tailx,
tftrait, vovrep, stresscorr, janrep, tflate, costaud) are imported at most, never edited.

Why this is not a clock / calendar trading rule (META2 E1, exhausted for liquid perps): nothing here times an entry or claims
a return. The quantities are magnitudes (mean |z| of one hour, a share of daily variance) used only to decide whether a stop
or sigma needs a per-coin session term. A supported trait changes a risk input; it is not a trade.

Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "crysess"
CAP = OUT / "append"
VERSION = "crysess.v1"
PROGRAMME = "CRYSESS"
SEED = 20261351
N_BOOT = 2000
N_PERM = 10_000
H1 = 3_600_000
DAY = 86_400_000
NY = ZoneInfo("America/New_York")

BY1H = ROOT / "data" / "research" / "casclong" / "by1h"
SIGAUD_OUT = ROOT / "data" / "research" / "sigaud"
TFTRAIT_OUT = ROOT / "data" / "research" / "tftrait"
VOVREP_OUT = ROOT / "data" / "research" / "vovrep"


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


CUT = ms(2026, 7, 1)                       # research.knowledge_cutoff
SEGMENTS = {"IS": "llm_in_sample", "HO": "clean_holdout"}
# SIGAUD's halves (TRT-SIGBIAS), so the b / turnover / sigma / age controls are SIGAUD's own half tables. A bar belongs to a
# half iff its open is in [lo, hi); an ET day (for the variance share) iff all its bars are.
HALVES = {"IS": ((ms(2025, 1, 1), ms(2025, 10, 1)), (ms(2025, 10, 1), CUT)),
          "HO": ((CUT, ms(2026, 9, 24)), (ms(2026, 9, 24), ms(2026, 12, 18)))}
BY1H_END = ms(2026, 12, 18, 21)            # by1h's last bar opens 2026-12-18 20:00 UTC
EXCLUDED = frozenset({"SPYUSDT"})
# pegged tokens (CRYTRAIT's lesson): gold-backed and USD stablecoins; excluded everywhere (none is in by1h; checked)
PEGGED = frozenset({"PAXGUSDT", "XAUTUSDT", "USDCUSDT", "USDEUSDT", "FDUSDUSDT"})

# ---- NYSE calendar (fixed before any statistic). Full closures: features.seasonality.NYSE_HOLIDAYS in 2024-07 .. 2027-12
# (includes the 2025-01-09 national day of mourning); the premise checks equality with that list and with tflate's
# 2026-2027H1 list. Early closes (13:00 ET; NYSE published schedules): the day before Independence Day when a weekday,
# the day after Thanksgiving, Christmas Eve when a weekday. None falls in 2027-01 .. 06.
HOLIDAYS = frozenset({"2024-07-04", "2024-09-02", "2024-11-28", "2024-12-25",
                      "2025-01-01", "2025-01-09", "2025-01-20", "2025-02-17", "2025-04-18", "2025-05-26", "2025-06-19", "2025-07-04",
                      "2025-09-01", "2025-11-27", "2025-12-25",
                      "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03", "2026-09-07",
                      "2026-11-26", "2026-12-25",
                      "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18", "2027-07-05", "2027-09-06",
                      "2027-11-25", "2027-12-24"})
EARLY = frozenset({"2024-07-03", "2024-11-29", "2024-12-24", "2025-07-03", "2025-11-28", "2025-12-24", "2026-11-27", "2026-12-24",
                   "2027-11-26"})
SESS = ("us_cash", "extended", "closed_weekday", "weekend")
OPEN_ET_HOUR = 9                           # the 1h bar opening 09:00 ET contains the 09:30 ET open (TRT-TFGAP's open bar)
PLACEBO_ET_HOUR = 3                        # power pilot only: the bar opening 03:00 ET on the same NYSE days
PLACEBO_BLOCK = (0, 6)                     # power pilot only: bars opening 00:00 .. 05:00 ET (6 bars, Asia session) on full days
ASIA_UTC_HOUR = 1                          # TRT-USHRVAR-CRY arm: the bar opening 01:00 UTC (contains the 09:30 HKT / CST open)

# ---- floors (fixed before any statistic; premise counts)
MIN_ORIGINS_HALF = 30                      # SIGAUD's full daily origins per half (the b control)
MIN_OPENS = 30                             # valid open bars per half
MIN_DAYS = 30                              # full NYSE days (all 24 bars valid, not an early close) per half
MIN_MONDAYS = 8                            # arm: Monday opens per half
MIN_ASIA = 30                              # arm: weekday 01:00 UTC bars per half
YOUNG_D = 180                              # arm: mean age below 180 days in half 1

# ---- verdict rule (the ideation's bars for both ids)
TARGET, LB_BAR, CONTRA = 0.2, 0.1, 0.1
LEVEL = 0.10                               # passes iff rho >= 0.2 and the coin-bootstrap P*(rho* <= 0.1) < 0.10
BREAKEVEN_OPEN = 0.5                       # TRT-USOPEN-CRY: matters iff the top half-1 quintile's half-2 open |z| exceeds the pooled by >= 0.5
BREAKEVEN_STOP = 0.25                      # TRT-USHRVAR-CRY: matters iff a 4-sigma stop held through the cash hours moves >= 0.25 sigma
PRIMARY = "TRT-USOPEN-CRY"
SECONDARIES = ("TRT-USHRVAR-CRY",)
IDS = (PRIMARY,) + SECONDARIES
FAMILY = {"D-CRYSESS-0": "data_quality", "TRT-USOPEN-CRY": "TRAIT", "TRT-USHRVAR-CRY": "TRAIT", "TRT-USOPEN-CRY-L": "TRAIT"}

# ---- IP-1 later read TRT-USOPEN-CRY-L (registered with the block)
L_W1 = (ms(2025, 7, 1), ms(2026, 12, 18))  # predictor window: by1h as stored (SIGAUD's daily table ends with the 12-17 origin)
L_W2 = (ms(2027, 1, 4), ms(2027, 6, 26))   # target window: bar opens 2027-01-04 .. 06-25 from the lake
L_LAKE_START = ms(2026, 11, 1)             # lake bars read from here (the house 30-day burn-in ends before W2)
L_READ = ms(2027, 7, 6)                    # refuses before 2027-07-06 00:00 UTC
L_AS_OF = ms(2027, 7, 6, 1)                # Lake.read_asof time
L_LAST_BAR = ms(2027, 6, 25)               # data-failed (run false) unless some universe symbol has a bar opening at or after this


# ============================================================================ calendar and ET labels (unit-tested)
def _hour_label(k: int) -> tuple[int, int, int, str]:
    d = datetime.fromtimestamp(k * 3600, UTC).astimezone(NY)
    return d.hour, d.isoweekday(), (d.date() - datetime(1970, 1, 1).date()).days, d.date().isoformat()


def labels(ev) -> dict[str, np.ndarray]:
    """Per bar open (ms UTC, whole hours): et_hour, wd (ISO weekday in ET), eday (ET date as days since 1970-01-01), nyse (an
    NYSE trading day), early (an early-close day), open (the bar opening 09:00 ET on an NYSE day), cash (session_of == us_cash),
    sess (index into SESS), utc_hour, utc_wd (ISO weekday in UTC)."""
    ev = np.asarray(ev, np.int64).ravel()
    k = ev // H1
    u, inv = np.unique(k, return_inverse=True)
    lab = [_hour_label(int(x)) for x in u]
    hr = np.array([x[0] for x in lab], np.int16)[inv] if len(u) else np.array([], np.int16)
    wd = np.array([x[1] for x in lab], np.int8)[inv] if len(u) else np.array([], np.int8)
    ed = np.array([x[2] for x in lab], np.int64)[inv] if len(u) else np.array([], np.int64)
    ds = np.array([x[3] for x in lab], dtype=object)[inv] if len(u) else np.array([], dtype=object)
    hol = np.isin(ds, sorted(HOLIDAYS))
    early = np.isin(ds, sorted(EARLY))
    nyse = (wd <= 5) & ~hol
    mins = hr.astype(np.int64) * 60
    weekend = ((wd == 5) & (mins >= 17 * 60)) | (wd == 6) | ((wd == 7) & (mins < 18 * 60))
    close = np.where(early, 13 * 60, 16 * 60)
    cash = ~weekend & nyse & (mins >= 9 * 60 + 30) & (mins < close)
    ext = ~weekend & nyse & ~cash & (((mins >= 4 * 60) & (mins < 9 * 60 + 30)) | ((mins >= close) & (mins < 20 * 60)))
    sess = np.where(weekend, 3, np.where(cash, 0, np.where(ext, 1, 2))).astype(np.int8)
    return {"et_hour": hr, "wd": wd, "eday": ed, "nyse": nyse, "early": early, "open": nyse & (hr == OPEN_ET_HOUR), "cash": cash,
            "sess": sess, "utc_hour": ((ev // H1) % 24).astype(np.int8), "utc_wd": (((ev // DAY) + 3) % 7 + 1).astype(np.int8)}


def session_of(ev) -> np.ndarray:
    """costaud / janrep / tflate session_of on this module's calendar (one label per bar open)."""
    s = labels(ev)["sess"]
    return np.array([SESS[int(x)] for x in s], dtype=object)


def eday_start_ms(eday: int) -> int:
    """UTC ms of 00:00 ET on the ET date eday (days since 1970-01-01)."""
    d = datetime(1970, 1, 1) + timedelta(days=int(eday))
    return int(datetime(d.year, d.month, d.day, tzinfo=NY).timestamp() * 1000)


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
    if "/data/research/crysess" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/crysess/)")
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


def manifest(folder: Path) -> str:
    man = "\n".join(f"{p.name}\t{p.stat().st_size}" for p in sorted(Path(folder).glob("*.parquet")))
    return hashlib.sha256(man.encode()).hexdigest()


def gate() -> dict:
    """RB-1: refuse to run a test before premise.json exists with every check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("CRYSESS: premise.json missing (run the premise step D-CRYSESS-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        bad = [k for k, v in pr.get("checks", {}).items() if not v]
        raise SystemExit(f"CRYSESS: premise checks did not pass (RB-1): {bad}")
    return pr


# ============================================================================ the trait test and the rule (frozen)
def trait_test(g1, X1, g2, X2, reps: int = N_BOOT, n_perm: int = N_PERM, seed: int = SEED) -> dict:
    """tftrait.common.halves_trait (SIGAUD's partial Spearman of the within-half OLS residuals on [1, controls]; coin bootstrap
    with residuals recomputed per draw; residual permutation p; Fisher companions with SE sqrt(1.06 / (n - 3 - k))) at target
    0.2, lower bar 0.1, contradiction bar 0.1, then the registered rule."""
    from ai_trader.research.tftrait.common import halves_trait

    t = halves_trait(g1, X1, g2, X2, TARGET, CONTRA, lb_bar=LB_BAR, reps=reps, n_perm=n_perm, seed=seed)
    return t | rule(t)


def rule(t: dict) -> dict:
    """Segment rule: passes iff rho >= 0.2 and the coin-bootstrap P*(rho* <= 0.1) < 0.10; fails iff the bootstrap 95th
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


def power_trait(rho: float, n: int, k: int) -> float:
    """P(rho_hat >= 0.2 and the Fisher one-sided 90 % lower bound above 0.1) at a true observed rho (Spearman SE
    sqrt(1.06 / (n - 3 - k))); the bootstrap rule is approximated by the Fisher bound."""
    from scipy.stats import norm

    if n - 3 - k < 1 or rho is None or not np.isfinite(rho):
        return float("nan")
    se = math.sqrt(1.06 / (n - 3 - k))
    cut = max(math.atanh(TARGET), math.atanh(LB_BAR) + 1.2815516 * se)
    return float(norm.sf((cut - math.atanh(rho)) / se))


# ============================================================================ origin's registry and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("CRYSESS",)) -> dict:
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
