"""DESKXR shared pieces (IDEATION-16 2026-12-30e programme 2, charter v4): two desk numbers re-read across regimes.

Ids: D-DESKXR-P (premise outputs), REP-MRASIG-BN (primary: MRA-SIG-2's printed-daily-sigma bias on Binance 1h perps),
AUD-STOPGAP-XR (mid-tier stop gap-through share > 35 bp by era on the WS16 trades' 1h-bar fills), REP-MRASIG-BN-L and
AUD-STOPGAP-XR-L (IP-1 later reads on 2027 H1).

Measurement only. Inputs are read-only: data/research/casclong/bn1h and bn1h_refresh (Binance USD-M 1h; READAUD / STRESSCORR's
filler rule through vovrep.data.bn_bars), the lake's Bybit LAST 1h bars (research.frame.market_frame / Lake.bars; RB-1 and the
Bybit arm), data/research/v1ccost/er_fund.parquet (PKTAUD's 4,941 WS16 trades), data/research/stoptape/events_slim.parquet and
res_*.json (RB-1 tier tables). Derived data go to data/research/deskxr/ (guarded, < 30 MB). Nothing is downloaded or deleted.
config/, crates/, the lake, desk loops, the engine and pinned / frozen functions (modelrisk.sig, vovrep, stresscorr,
stoptape, pktaud, agent.trend_sleeves) are imported at most, never edited.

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
OUT = ROOT / "data" / "research" / "deskxr"
CAP = OUT / "append"
VERSION = "deskxr.v1"
PROGRAMME = "DESKXR"
SEED = 20261630
N_BOOT = 2000
H1 = 3_600_000
DAY = 86_400_000
WEEK = 7 * DAY

CUT = datetime(2026, 7, 1, tzinfo=UTC)                  # research.knowledge_cutoff
READ_AS_OF = datetime(2026, 12, 29, 0, 0, tzinfo=UTC)   # MRA-SIG-2's lake read time (RB-1 reproduction and the Bybit arm)
BN_FILE_START = datetime(2021, 1, 1, tzinfo=UTC)        # first bar of every early bn1h file (no listing burn-in for these)

# ----------------------------------------------------------------------------------------------- REP-MRASIG-BN
MRASIG_IS = (datetime(2021, 1, 1, tzinfo=UTC), CUT)                     # origins t in [lo, hi)
MRASIG_ARM_2122 = (datetime(2021, 1, 1, tzinfo=UTC), datetime(2023, 1, 1, tzinfo=UTC))
MRASIG_ARM_IS_PARENT = (datetime(2021, 7, 1, tzinfo=UTC), CUT)          # MRA-SIG-2's own IS start
SIGN_D = 1                                                              # sign of MRA-SIG-2's IS B (0.2889), fixed
BAR = 0.10
NULL_EDGE = 0.05
FILLER_COINS = ("LITUSDT", "ICPUSDT", "AIAUSDT", "PUMPFUNUSDT", "AERGOUSDT", "BNXUSDT")   # D-BN1H-QA: the only coins with
#                                                                        filler runs (>= 3 h flat, qv 0): excluded (arm: kept)
MRASIG2_PUB = {"IS": {"B": 0.2888562897516404, "n": 902321, "days": 1826, "symbols": 23, "ci95": [0.23601701339170553, 0.3518964763763277],
                      "se_analytic": 0.02635740129013196, "se_boot": 0.03005893458710011},
               "HO": {"B": 0.30754052925641584, "n": 99360, "days": 180, "symbols": 23, "ci95": [0.15927484915030662, 0.5209658028575946],
                      "se_analytic": 0.06900806890128094, "se_boot": 0.08934861878831353}}
MODELRISK_SIG_SHA16 = "a798bee0784f6c1c"

# ----------------------------------------------------------------------------------------------- AUD-STOPGAP-XR
ERAS = {"E2122": (datetime(2021, 1, 1, tzinfo=UTC), datetime(2023, 1, 1, tzinfo=UTC)),
        "E2324": (datetime(2023, 1, 1, tzinfo=UTC), datetime(2025, 1, 1, tzinfo=UTC)),
        "E2526": (datetime(2025, 1, 1, tzinfo=UTC), CUT)}               # by ENTRY time (the ideation's counts)
HO = (CUT, datetime(2027, 1, 1, tzinfo=UTC))
SHARE_BAR = 0.01                                                        # H0 share <= 1 %
TIER_THR = {"mid": 35.0, "liquid": 10.0, "illiquid": 60.0}              # primary mid 35 bp; arms liquid 10, illiquid 60
MID_ARM_THR = (25.0, 45.0, 60.0)                                        # reported: today's mid budget and the grid
STOPGAP_COUNTS = {"mid": {"E2122": 222, "E2324": 400, "E2526": 350, "HO": 71},
                  "liquid": {"E2122": 130, "E2324": 208, "E2526": 249, "HO": 43},
                  "illiquid": {"E2122": 251, "E2324": 260, "E2526": 150, "HO": 73}}
ER_FUND = ROOT / "data" / "research" / "v1ccost" / "er_fund.parquet"
STOPTAPE = ROOT / "data" / "research" / "stoptape"

# ----------------------------------------------------------------------------------------------- later reads
L_LO = datetime(2027, 1, 1, tzinfo=UTC)
L_HI = datetime(2027, 7, 1, tzinfo=UTC)
L_READ = datetime(2027, 7, 8, tzinfo=UTC)                               # both refuse before 2027-07-08 00:00 UTC

IDS = ("D-DESKXR-P", "REP-MRASIG-BN", "AUD-STOPGAP-XR", "REP-MRASIG-BN-L", "AUD-STOPGAP-XR-L")
FAMILY = {"D-DESKXR-P": "data_quality", "REP-MRASIG-BN": "DESKAUD", "AUD-STOPGAP-XR": "DESKAUD", "REP-MRASIG-BN-L": "DESKAUD",
          "AUD-STOPGAP-XR-L": "DESKAUD"}
PRIOR = {"REP-MRASIG-BN": 0.467, "AUD-STOPGAP-XR": 0.300, "REP-MRASIG-BN-L": 0.467, "AUD-STOPGAP-XR-L": 0.300}


# ============================================================================ io
def ms(t: datetime) -> int:
    return int(t.timestamp() * 1000)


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
    if isinstance(x, datetime):
        return x.isoformat()
    return x


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/deskxr/" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/deskxr/)")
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


def sha_lf(p: Path) -> str:
    """sha256 of a text file's LF bytes (the convention MODELRISK used for its frozen-code pins)."""
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def src_sha(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()


def gate() -> dict:
    """RB-1: refuse to run a test before premise.json exists with every check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("DESKXR: premise.json missing (run the premise step D-DESKXR-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"DESKXR: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    return pr


def sidak(p, n: int):
    if p is None or not np.isfinite(p):
        return None
    return float(1 - (1 - min(max(float(p), 0.0), 1.0)) ** max(int(n), 1))


def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2))


def norm_cdf(z: float) -> float:
    return 1.0 - norm_sf(z)


# ============================================================================ AUD-STOPGAP-XR statistic pieces (unit-tested)
def gap_slip_bp(side: np.ndarray, stop: np.ndarray, exit_: np.ndarray) -> np.ndarray:
    """Adverse fill distance beyond the stop in bp: side x (stop - exit) / stop x 1e4 (0 for a fill at the stop)."""
    side, stop, exit_ = (np.asarray(a, float) for a in (side, stop, exit_))
    return side * (stop - exit_) / stop * 1e4


def cluster_share_boot(e: np.ndarray, cl: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Cluster (iid over clusters) bootstrap draws of the share sum(e) / n: clusters resampled with replacement."""
    e = np.asarray(e, float)
    u, inv = np.unique(np.asarray(cl), return_inverse=True)
    g = len(u)
    se = np.bincount(inv, weights=e, minlength=g)
    sn = np.bincount(inv, minlength=g).astype(float)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, g, g), minlength=g).astype(float)
        den = float(w @ sn)
        out[b] = float(w @ se) / den if den > 0 else np.nan
    return out


def cr1_share(e: np.ndarray, cl: np.ndarray, h0: float) -> dict:
    """Cluster-robust (CR1) SE of a share and the one-sided t(G - 1) p of share > h0 (and of share < h0)."""
    from scipy.stats import t as T

    e = np.asarray(e, float)
    n = len(e)
    if n == 0:
        return {"se": None, "p_gt": None, "p_lt": None, "G": 0}
    m = float(e.mean())
    u, inv = np.unique(np.asarray(cl), return_inverse=True)
    g = len(u)
    s = np.bincount(inv, weights=e - m, minlength=g)
    v = g / (g - 1) * float(s @ s) / n**2 if g > 1 else float("nan")
    se = math.sqrt(v) if v > 0 else 0.0
    if se == 0.0:
        return {"se": 0.0, "p_gt": 1.0 if m <= h0 else 0.0, "p_lt": 1.0 if m >= h0 else 0.0, "G": g}
    tt = (m - h0) / se
    return {"se": se, "p_gt": float(T.sf(tt, g - 1)), "p_lt": float(T.cdf(tt, g - 1)), "G": g}


def share_rule(e: np.ndarray, cl: np.ndarray, seed: int, h0: float = SHARE_BAR, n_boot: int = N_BOOT) -> dict:
    """One era: share, week-cluster bootstrap lb90 (5th pct) / ub95 (97.5th pct), p = (1 + #{share* <= h0}) / (B + 1).
    Passes iff share > h0 and lb90 > h0; fails (contradicts) iff ub95 < h0."""
    e = np.asarray(e, float)
    n = len(e)
    if n == 0:
        return {"n": 0, "share": None, "pass": False, "fail": False}
    dr = cluster_share_boot(e, cl, n_boot, seed)
    d = dr[np.isfinite(dr)]
    share = float(e.mean())
    lb90, ub95 = float(np.quantile(d, 0.05)), float(np.quantile(d, 0.975))
    p = float((1 + np.sum(d <= h0)) / (len(d) + 1))
    an = cr1_share(e, cl, h0)
    from scipy.stats import binom

    k = int(e.sum())
    return {"n": n, "k": k, "share": share, "lb90": lb90, "ub95": ub95, "ci90": [lb90, float(np.quantile(d, 0.95))], "p": p,
            "p_analytic": an["p_gt"], "p_lt_analytic": an["p_lt"], "se_cr1": an["se"], "weeks": an["G"],
            "p_binom_iid": float(binom.sf(k - 1, n, h0)) if k > 0 else 1.0,
            "pass": bool(share > h0 and lb90 > h0), "fail": bool(ub95 < h0)}


# ============================================================================ origin + captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("DESKXR",)) -> dict:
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
