"""FRAGIL shared pieces (IDEATION-24 2027-01-02c, commit 53d0c0d, programme 6 FRAGIL; charter v4; frozen at the premise commit).

Ids: D-FRAGIL-P (premise, descriptive), OSA-FUNDBR-TAIL ('X beyond Y' 0.02: funding-crowding breadth B_f improves the out-of-sample
QLIKE of the alt basket's next-72 h downside semivariance over HAR-RS), OSA-ABSORB-TAIL ('X beyond Y' 0.02: the absorption ratio
does) and, where the premise's holdout power is below 0.5, their IP-1 later reads (-L, calendar 2027 on the lake's Bybit bars).

DESIGN (stated before any statistic of B_f or AR against the target was computed):
  grid      8 h stamps t = 00 / 08 / 16 UTC (the funding print times).
  basket    the equal-weight non-BTC universe-L basket on bn1h (stopbn.data.bn_bars_1h, screened; SIDEH's coin_returns: consecutive
            bars, first 24 returns dropped, |r| > 1 dropped); constituents in hour h = coins whose first bar opened >= 30 days
            before that hour (point in time); an hour with < 5 present constituents contributes 0 (sideh.common.basket_mean).
            'Leave-one-out' (SIDEH) has no coin to leave out at market level: every non-BTC universe-L coin is in the basket.
  target    y(t) = log RS-(t, t + 72 h] = log sum of squared negative basket hourly returns over the 72 bars closing in (t, t + 72 h].
  HAR-RS    x(t) = [1, log RS-_24h, log RS+_24h, log RV_168h / 7, log RV_720h / 30] over bars closing in (t - w, t] (Patton-Sheppard:
            daily semivariances, weekly and monthly total variance; all in logs, per-day units).
  B_f(t)    share of universe-L coins (23; those with a print) whose card funding percentile (fcrowd.common.pct_at: last 200 prints
            known at t, event_ts within 90 days, >= 5 prints; a print is known at its known_ts, i.e. after settlement) is >= 0.90
            (challenge.FUND_PCT_HI); prints from the lake's Bybit funding table (Lake.read_asof, venue bybit: the card's own venue,
            accrues passively); NaN with fewer than 8 coins. Arms: p10 breadth (pct <= 0.10); Binance funding (FCROWD's proxy).
  AR(t)     share of the trailing 60-day correlation matrix's eigenvalue sum in the first k = 1 (primary) / 3 (arm) components; daily
            log returns of the universe-L coins on bn1h (UTC days, close of the 23:00 bar), the 60 complete days before t's UTC
            day (day D is known at 00:00 UTC of D + 1), coins complete on the window, >= 8 coins. Arms: cross-asset AR1 on the
            cotx daily_r futures (dates strictly before t's UTC day, >= 15 complete columns), the effective number of clusters
            (average linkage on 1 - |corr| cut at 0.3, MACROPC's cut), AR3.
  walk      monthly origins O (first day of the month, 00:00 UTC); training rows t >= TRAIN_FROM with t + 72 h <= O (purged), >=
            N_MIN rows; OLS; forecast the rows t in [O, next origin); h = exp(yhat + s2 / 2), s2 = RSS / (n - p); QLIKE (macropc.models).
            d(t) = QLIKE(HAR) - QLIKE(HAR + X); DM t = mean d / Newey-West se (Bartlett lag NW_LAG).
  rows      common rows: target, HAR terms, B_f and AR1 finite (both ids and the baseline on the same rows).

Inputs (read-only): casclong/bn1h (through stopbn.data / vovrep.data), the lake's Bybit funding (Lake.read_asof), relx Binance
funding (fcrowd.common.load_funding; arm), data/research/cotx/daily_r.parquet (arm); RB-1 code checks: macropc.run's stored
res.json (HAR losses) and btcnq2.data.daily (roll rows). Outputs go to data/research/fragil/ (guarded, < 20 MB). Nothing is
downloaded, deleted, started or stopped. Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "fragil"
CAP = OUT / "append"
VERSION = "fragil.v1"
PROGRAMME = "FRAGIL"
SEED = 20270126
DAY, H1, H8 = 86_400_000, 3_600_000, 8 * 3_600_000


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


def iso(t) -> str | None:
    return None if t is None else datetime.fromtimestamp(int(t) / 1000, UTC).strftime("%Y-%m-%d %H:%M")


GRID0 = ms(2020, 1, 1)                          # hour grid start (bn1h)
BN_END = ms(2026, 12, 28)                       # bn1h: bars opening before 2026-12-28 (STOPBN / EDGE20)
STAMP0 = ms(2020, 3, 1)                         # first 8 h stamp built (HAR needs 30 days)
TRAIN_FROM = ms(2021, 4, 1)                     # first training row (B_f has >= 8 coins from 2021-03-20)
OOS_FROM = ms(2021, 10, 1)                      # first forecast origin (6 months of training rows)
CUT = ms(2026, 7, 1)                            # research.knowledge_cutoff
HORIZON_H = 72
ERAS = {"E1": (OOS_FROM, ms(2023, 1, 1)), "E2": (ms(2023, 1, 1), ms(2024, 7, 1)), "E3": (ms(2024, 7, 1), CUT)}
HO = (CUT, BN_END)                              # rows with t + 72 h <= BN_END
IS_ERAS = ("E1", "E2", "E3")
N_MIN = 360                                     # training rows before a forecast (120 days of 8 h rows)
NW_LAG = 24                                     # Bartlett lag (8 days of 8 h rows; the 72 h targets overlap 8 rows)
MIN_N = {"pooled": 2000, "era": 500, "HO": 300, "later": 600}
BURN_H, RET_CAP, MIN_BASKET, ELIG_D = 24, 1.0, 5, 30
RS_FLOOR = 1e-10
W_D, W_W, W_M = 24, 168, 720
FUND_HI, FUND_LO = 0.90, 0.10                   # challenge.FUND_PCT_HI / LO (checked in the premise)
MIN_FUND_COINS = 8
AR_WIN_D = 60
AR_MIN_COINS = 8
XA_MIN_COLS = 15
CLUS_CUT = 0.7                                  # |corr| cut for the cluster-count arm (MACROPC's CORR_CUT)
AR_K = (1, 3)

# ---------------------------------------------------------------------------------------------------- PS-1(d) / IP-1
SHIFT_MIN_ROWS = 3 * 365                        # circular shifts by >= 1 year (8 h rows)
SHIFT_STEP = 30                                 # every 10 days
N_AAFT = 300
N_SHUF = 200
N_FR = 100                                      # Forbes-Rigobon constant-correlation worlds (ABSORB)
FR_DF = 4.0
FR_LAM = 0.94
RHOS = (0.05, 0.10, 0.20)                       # planted partial correlations (power)
N_POWER = 100
HAIRCUT = 0.5                                   # DCHK22's power haircut (era clause; overlapping targets)
LATER = (ms(2027, 1, 1), ms(2027, 12, 29))      # later-read rows: t in 2027 with t + 72 h <= 2027-12-31 (checked at the read)
LATER_READ = "2028-01-10"
LATER_TRAIN_FROM = TRAIN_FROM

IDS = ("D-FRAGIL-P", "OSA-FUNDBR-TAIL", "OSA-ABSORB-TAIL", "OSA-FUNDBR-TAIL-L", "OSA-ABSORB-TAIL-L")
XCOL = {"OSA-FUNDBR-TAIL": "bf", "OSA-ABSORB-TAIL": "ar1"}
PRIOR = {"OSA-FUNDBR-TAIL": 0.02, "OSA-ABSORB-TAIL": 0.02, "OSA-FUNDBR-TAIL-L": 0.02, "OSA-ABSORB-TAIL-L": 0.02}
FAMILY = {"D-FRAGIL-P": "DESKAUD", "OSA-FUNDBR-TAIL": "macro_models", "OSA-ABSORB-TAIL": "macro_models",
          "OSA-FUNDBR-TAIL-L": "macro_models", "OSA-ABSORB-TAIL-L": "macro_models"}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}
RB1_MACROPC = {"loss_har_pooled": 0.326, "n_pooled": 114}      # MACROPC report (printed, 3 dp)
RB1_BTCNQ2 = {"roll_rows_a": 217, "roll_rows_b": 72, "rows_pairs": 2267}   # BTCNQ2 premise (printed)


def era_of(t: int) -> str | None:
    for s, (a, b) in ERAS.items():
        if a <= t < b:
            return s
    if HO[0] <= t < HO[1]:
        return "HO"
    return None


# ============================================================================ io
def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [jsonable(v) for v in o.tolist()]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s or "/data/raw" in s:
        raise PermissionError("never write to the lake or raw")
    if "/data/research/fragil/" not in s + "/":
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/fragil/)")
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
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]


PINNED = ("common.py", "data.py", "models.py", "run.py", "later.py")


def pins() -> dict:
    here = Path(__file__).resolve().parent
    return {f: sha_src(here / f) for f in PINNED}


def gate() -> dict:
    """RB-1: refuse before premise.json exists with every check passed and the code pins unchanged; the panel's sha unchanged."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("FRAGIL: premise.json missing (run D-FRAGIL-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"FRAGIL: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    now_p = pins()
    bad = [k for k, v in (pr.get("pins") or {}).items() if now_p.get(k) != v]
    if bad:
        raise SystemExit(f"FRAGIL: pinned code changed since the premise (RB-1): {bad}")
    if sha_file(OUT / "panel.parquet") != pr.get("panel_sha"):
        raise SystemExit("FRAGIL: panel.parquet changed since the premise (RB-1)")
    return pr


def origin_text(rel: str, rev: str = "origin/main") -> str:
    return subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")


def diary(kind: str, title: str, body: str, hyps=()) -> dict:
    from ai_trader.research.bystream import common as BS

    return BS.diary(kind, title, body, hyps=hyps, tags=(PROGRAMME,), cap_dir=CAP)


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    from ai_trader.research.bystream import common as BS

    m = jsonable(metrics)
    m.setdefault("tier3a_eligible", False)
    return BS.record(hid, segment, verdict, m, note, data=data, programme=PROGRAMME, version=VERSION, cap_dir=CAP)


def ledger_root() -> Path:
    root = Path(os.environ.get("FRAGIL_LEDGER_ROOT") or (Path(tempfile.gettempdir()) / "fragil_ledger_root"))
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml",
                "research/ledger/forward_reads.yaml"):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(origin_text(rel), encoding="utf-8", newline="\n")
    return root


def n_trials(family: str, as_of: str = "2027-01-02") -> int:
    from ai_trader.research import ledger as L

    return L.n_trials(family, as_of=as_of, root=ledger_root())


def ledger_family(label: str) -> str:
    from ai_trader.research import ledger as L

    return L.family_of(label, root=ledger_root())


def finite(x) -> bool:
    return x is not None and bool(np.isfinite(x))
