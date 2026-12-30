"""XREGCRY shared pieces (IDEATION-15 2026-12-30d programme 6, charter v4): constants, the NYSE calendar extended to
2020-2027, ET bar labels, guarded writes, the RB-1 gate, the frozen rules (imported from CRYSESS and STRESSCORR) and the
captured appends to the shared files.

Ids: D-XREGCRY-0 (premise outputs), REP-USHRVAR-XR (programme primary: TRT-USHRVAR-CRY's cash-hour variance share across
regimes on Binance 1h), OSA-CORR-2160 (post hoc re-test: a 2,160 h all-hour correlation window against the live 720 h rule on
Binance 1h) and the IP-1 later read named in the block. D-COSTOP-ERA, listed under XREGCRY in the ideation, was registered
and run by KILLFUT (7aadd27) and is not part of this block.

Measurement only. Inputs are read-only: data/research/casclong/bn1h + bn1h_refresh (Binance USD-M 1h, 2021-01 .. 2026-12-27;
vovrep.data.bn_bars / stresscorr.data.read_bn1h merge rule, filler runs removed), VOVREP's frozen bn_daily.parquet (controls),
CRYSESS's stored tables and results (RB-1), STRESSCORR's stored rows and results (RB-1), GATEAUD's stored H-AUD-CORR rows
(RB-1), the lake (Lake.read_asof; Bybit LAST 1h for the lake-coin arm and the later reads, instruments for
listing times), data/live/corr_cache.json (RB-1 of the live same-bet rule). Derived data go to data/research/xregcry/
(guarded, < 30 MB). Nothing is downloaded or deleted. config/, crates/, the lake, desk loops, the engine and pinned / frozen
functions (crysess, stresscorr, vovrep, sigaud, tailx, tftrait, gateaud) are imported at most, never edited.

Neither id is a trading rule. REP-USHRVAR-XR is a magnitude (a share of daily variance) used only to decide whether a per-coin
session term could ever be licensed; OSA-CORR-2160 compares two estimators of an input to the same-bet risk rule. A change to
the same-bet window or to stops is a user decision; nothing is applied here.

Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import subprocess
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "xregcry"
CAP = OUT / "append"
VERSION = "xregcry.v1"
PROGRAMME = "XREGCRY"
SEED = 20261660
N_BOOT = 2000
N_PERM = 10_000
H1 = 3_600_000
DAY = 86_400_000
NY = ZoneInfo("America/New_York")
BTC = "BTCUSDT"

BN1H = ROOT / "data" / "research" / "casclong" / "bn1h"
BN1H_REF = ROOT / "data" / "research" / "casclong" / "bn1h_refresh"
CRYSESS_OUT = ROOT / "data" / "research" / "crysess"
STRESSCORR_OUT = ROOT / "data" / "research" / "stresscorr"
VOVREP_OUT = ROOT / "data" / "research" / "vovrep"
GATEAUD_OUT = ROOT / "data" / "research" / "gateaud"


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


CUT = ms(2026, 7, 1)                       # research.knowledge_cutoff
BN_END = ms(2026, 12, 28)                  # = vovrep.common.BN_END = stresscorr.common.BN_DATA_END (last bar opens 12-27 23:00)
SEGMENTS = {"R1": "llm_in_sample", "R2": "clean_holdout"}

# ---- REP-USHRVAR-XR rows (the ideation's design: an earlier block predicts a later block). A bar belongs to a block iff its
# open is in [lo, hi); an ET day (for the variance share) iff all its bars are.
ROWS = {"R1": ((ms(2021, 1, 1), ms(2023, 1, 1)), (ms(2024, 7, 1), CUT)),     # llm_in_sample: 2021-22 -> 2024-07 .. 2026-06
        "R2": ((ms(2025, 7, 1), CUT), (CUT, BN_END))}                         # clean_holdout: 2025-07 .. 2026-06 -> 2026-07 .. 12-27
MIN_BARS = {"R1": 2000, "R2": 1000}        # valid 1h bars per block (the ideation's pilot floors)
MIN_ORIGINS = 30                           # SIGAUD's full daily origins per block (bn_daily; the controls)
MIN_OPENS = 30                             # valid open bars per block (the g control)
MIN_DAYS = 30                              # full NYSE days per block (all 24 bars valid, not an early close)
MIN_ASIA = 30                              # arm: weekday 01:00 UTC bars per block
# D-BN1H-QA's filler coins (VOVREP / STRESSCORR: 12,617 bars in filler runs, mostly these six): excluded from REP-USHRVAR-XR
FILLER_COINS = frozenset({"LITUSDT", "ICPUSDT", "AIAUSDT", "PUMPFUNUSDT", "AERGOUSDT", "BNXUSDT"})
PEGGED = frozenset({"PAXGUSDT", "XAUTUSDT", "USDCUSDT", "USDEUSDT", "FDUSDUSDT"})
EXCLUDED = frozenset({"SPYUSDT"})
# primary controls: TRT-USHRVAR-CRY's [mean ln s24, ln turnover, ln age, open-hour mean |z|] plus the coin-block's mean |z| over
# its other valid bars ('other': the coin's general |z| scale; CRYSESS's lesson and the PS-1(d) tail null)
SHARE_COLS = ("lsig", "lqv", "lage", "g", "other")
PARENT_COLS = ("lsig", "lqv", "lage", "g")
TARGET, LB_BAR, CONTRA, LEVEL = 0.2, 0.1, 0.1, 0.10   # = crysess.common (TRT-USHRVAR-CRY's rule); the ideation's bars
BREAKEVEN_STOP = 0.25                      # matters iff a 4-sigma stop held through the cash hours moves >= 0.25 sigma (parent's)

# ---- OSA-CORR-2160 (Binance bn1h; Monday 00:00 UTC origins; H-AUD-CORR's stress clock and outcome)
CORR_W = 720                               # the live same-bet window (config/risk.yaml live_small.correlation; = stresscorr)
CORR_MIN_OBS = 300
CORR_THR = 0.70
L_LONG = 2160                              # the candidate window (bars opening in [o - 2160 h, o), >= 300 pairs)
L_ARM = 1440                               # arm
MIN_STRESS_Y = 30                          # outcome: >= 30 stress-hour pairs in [o, o + 720 h) (gateaud CORR_MIN_STRESS)
MIN_COINS = 20                             # coins per origin for a cross-sectional Spearman (STRESSCORR)
OSA_SEG = {"IS": (ms(2021, 7, 5), ms(2026, 5, 26)),     # the ideation's IS Monday origins 2021-07 .. 2026-05 (window ends 06-24)
           "HO": (ms(2026, 7, 6), ms(2026, 11, 17))}    # the ideation's HO origins 2026-07 .. 11-16
OSA_LEVEL = 0.05
BREAKEVEN_SWITCH = 0.10                    # matters iff >= 10 % of coin-origins change same-bet status at 0.7
ERAS_OSA = {"2021-07..2022": (ms(2021, 7, 5), ms(2023, 1, 1)), "2023-2024": (ms(2023, 1, 1), ms(2025, 1, 1)),
            "2025-2026H1": (ms(2025, 1, 1), ms(2026, 5, 26))}

# ---- REP-CORRST-BN's segments (RB-1 reproduction only; D-COSTOP-ERA was registered and run by KILLFUT, 7aadd27)
REP_IS = (ms(2021, 4, 5), ms(2026, 5, 26))     # = stresscorr.common.REP_IS
REP_HO = (ms(2026, 7, 6), ms(2026, 11, 24))    # = stresscorr.common.REP_HO

FAMILY = {"D-XREGCRY-0": "data_quality", "REP-USHRVAR-XR": "TRAIT", "OSA-CORR-2160": "DESKAUD",
          "REP-USHRVAR-XR-L": "TRAIT", "OSA-CORR-2160-L": "DESKAUD"}
PRIMARY = "REP-USHRVAR-XR"
SECONDARIES = ("OSA-CORR-2160",)

# ---- NYSE calendar 2020-2027 (fixed before any statistic). Full closures = features.seasonality.NYSE_HOLIDAYS (2020-2027; the
# premise checks equality, and equality with crysess.common.HOLIDAYS on 2024-07 .. 2027-12). Early closes (13:00 ET; NYSE
# published schedules): the day after Thanksgiving; the day before Independence Day and Christmas Eve when a weekday and not
# themselves a holiday or observed holiday. 2021: 11-26 (07-02 no: 07-05 is the observed holiday; 12-24 is the observed
# Christmas). 2022: 11-25 (07-01 and 12-23 no early close). 2023: 07-03, 11-24 (12-24 is a Sunday). 2024-2027 = crysess.
HOLIDAYS = frozenset({
    "2020-01-01", "2020-01-20", "2020-02-17", "2020-04-10", "2020-05-25", "2020-07-03", "2020-09-07", "2020-11-26", "2020-12-25",
    "2021-01-01", "2021-01-18", "2021-02-15", "2021-04-02", "2021-05-31", "2021-07-05", "2021-09-06", "2021-11-25", "2021-12-24",
    "2022-01-17", "2022-02-21", "2022-04-15", "2022-05-30", "2022-06-20", "2022-07-04", "2022-09-05", "2022-11-24", "2022-12-26",
    "2023-01-02", "2023-01-16", "2023-02-20", "2023-04-07", "2023-05-29", "2023-06-19", "2023-07-04", "2023-09-04", "2023-11-23",
    "2023-12-25",
    "2024-01-01", "2024-01-15", "2024-02-19", "2024-03-29", "2024-05-27", "2024-06-19", "2024-07-04", "2024-09-02", "2024-11-28",
    "2024-12-25",
    "2025-01-01", "2025-01-09", "2025-01-20", "2025-02-17", "2025-04-18", "2025-05-26", "2025-06-19", "2025-07-04", "2025-09-01",
    "2025-11-27", "2025-12-25",
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26",
    "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25",
    "2027-12-24"})
EARLY = frozenset({"2020-11-27", "2020-12-24", "2021-11-26", "2022-11-25", "2023-07-03", "2023-11-24",
                   "2024-07-03", "2024-11-29", "2024-12-24", "2025-07-03", "2025-11-28", "2025-12-24", "2026-11-27", "2026-12-24",
                   "2027-11-26"})
SESS = ("us_cash", "extended", "closed_weekday", "weekend")
OPEN_ET_HOUR = 9                           # the 1h bar opening 09:00 ET contains the 09:30 ET open
ASIA_BLOCK = (0, 6)                        # arm: bars opening 00:00 .. 05:00 ET (CRYSESS's placebo block)
ASIA_UTC_HOUR = 1                          # arm: the bar opening 01:00 UTC (contains the 09:30 HKT / CST open)


# ============================================================================ calendar and ET labels (unit-tested)
def _hour_label(k: int) -> tuple[int, int, int, str]:
    d = datetime.fromtimestamp(k * 3600, UTC).astimezone(NY)
    return d.hour, d.isoweekday(), (d.date() - date(1970, 1, 1)).days, d.date().isoformat()


def labels(ev) -> dict[str, np.ndarray]:
    """crysess.common.labels on this module's 2020-2027 calendar. Per bar open (ms UTC, whole hours): et_hour, wd (ISO weekday
    in ET), eday (ET date as days since 1970-01-01), nyse, early, open (the bar opening 09:00 ET on an NYSE day), cash
    (session_of == us_cash), sess (index into SESS), utc_hour, utc_wd."""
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
    if "/data/research/xregcry" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/xregcry/)")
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
        raise SystemExit("XREGCRY: premise.json missing (run the premise step D-XREGCRY-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        bad = [k for k, v in pr.get("checks", {}).items() if not v]
        raise SystemExit(f"XREGCRY: premise checks did not pass (RB-1): {bad}")
    return pr


# ============================================================================ rules (frozen; the parents' code)
def share_test(g1, X1, g2, X2, reps: int = N_BOOT, n_perm: int = N_PERM, seed: int = SEED) -> dict:
    """crysess.common.trait_test (TRT-USHRVAR-CRY's partial Spearman of the within-block OLS residuals, coin bootstrap with
    residuals recomputed per draw, residual permutation p, Fisher companions; rule: passes iff rho >= 0.2 and the bootstrap
    P*(rho* <= 0.1) < 0.10, fails iff the bootstrap p95 and the Fisher ub95 are both below 0.1)."""
    from ai_trader.research.crysess.common import trait_test

    return trait_test(g1, X1, g2, X2, reps=reps, n_perm=n_perm, seed=seed)


def two_part(a_pass: bool, a_fail: bool, b_pass: bool, b_fail: bool) -> tuple[str, str, str]:
    """SIGAUD's segment logic (crysess.common.two_part)."""
    from ai_trader.research.crysess.common import two_part as _t

    return _t(a_pass, a_fail, b_pass, b_fail)


def mean_test(d, reps: int = N_BOOT, seed: int = SEED) -> dict:
    """stresscorr.common.mean_test: circular block bootstrap over origins in time order (block min(8, n // 4)), Newey-West t
    companion; decisive p = the larger of the two; contradiction iff the larger one-sided 95 % upper bound is below 0; the iid
    week (origin) bootstrap p is reported."""
    from ai_trader.research.stresscorr.common import mean_test as _m

    return _m(np.asarray(d, float), reps=reps, seed=seed)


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
    """crysess.common.power_trait: P(rho_hat >= 0.2 and the Fisher one-sided 90 % lower bound above 0.1) at a true observed rho."""
    from ai_trader.research.crysess.common import power_trait as _p

    return _p(rho, n, k)


def power_mean(delta: float, se: float, level: float = OSA_LEVEL) -> float:
    """P(one-sided z test of mean > 0 rejects at `level`) at true mean delta with standard error se."""
    from scipy.stats import norm

    if se is None or not se > 0:
        return float("nan")
    return float(norm.sf(norm.isf(level) - delta / se))


# ============================================================================ origin's registry and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("XREGCRY",)) -> dict:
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


def fisher_ci(rho: float, n: int, k: int, z: float = 1.6449) -> tuple[float, float]:
    """Spearman Fisher interval with SE sqrt(1.06 / (n - 3 - k)) (reporting helper)."""
    if rho is None or not np.isfinite(rho) or n - 3 - k < 1:
        return (float("nan"), float("nan"))
    se = math.sqrt(1.06 / (n - 3 - k))
    zr = math.atanh(max(min(rho, 0.999999), -0.999999))
    return (math.tanh(zr - z * se), math.tanh(zr + z * se))
