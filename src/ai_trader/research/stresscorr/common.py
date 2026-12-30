"""STRESSCORR shared pieces (IDEATION-14 2026-12-30c programme 3, charter v3): constants, guarded writes, the RB-1 gate,
the frozen statistics and the captured appends to the shared files.

Ids: D-STRESSCORR-0 (premise outputs, incl. D-STRESS-HRS), OSA-CORR-STRESS (primary), TRT-STRESSCORR, REP-CORRST-BN.

Measurement only. Inputs are read-only: data/research/casclong/by1h (Bybit 1h perps incl. stopped, 2024-12-01 .. 2026-12-18),
data/research/casclong/bn1h and bn1h_refresh (Binance USD-M 1h, 2021-01-01 .. 2026-12-28), the lake (Lake.read_asof; bybit
LAST 1h bars for BTC's stress clock and the RB-1 reproduction of H-AUD-CORR; instruments for listing times),
data/live/corr_cache.json, data/research/gateaud/{res_corr.json, corr_rows.parquet} (RB-1), config/sectors.yaml (read
only, an arm). Derived data go to data/research/stresscorr/ (guarded). Nothing is downloaded or deleted. config/, crates/,
the lake, desk loops, the engine and pinned / frozen functions (gateaud.corr, sigaud, tftrait) are imported at most, never
edited. SPYUSDT and TradFi perps are excluded (sigaud.data.universe on Bybit; Binance's files are all crypto).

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
OUT = ROOT / "data" / "research" / "stresscorr"
CAP = OUT / "append"
VERSION = "stresscorr.v1"
PROGRAMME = "STRESSCORR"
SEED = 20261333
N_BOOT = 2000
N_PERM = 10_000
H1 = 3_600_000
DAY = 86_400_000
BTC = "BTCUSDT"

BY1H = ROOT / "data" / "research" / "casclong" / "by1h"
BN1H = ROOT / "data" / "research" / "casclong" / "bn1h"
BN1H_REF = ROOT / "data" / "research" / "casclong" / "bn1h_refresh"
GATEAUD_OUT = ROOT / "data" / "research" / "gateaud"


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


CUT = ms(2026, 7, 1)                       # research.knowledge_cutoff
LAKE_AS_OF = datetime(2026, 12, 29, 0, 0, tzinfo=UTC)   # = gateaud.common.AS_OF (H-AUD-CORR's lake reads)

# ---- the live same-bet rule (config/risk.yaml live_small.correlation; crates/at-risk live.rs; = gateaud.common)
CORR_W = 720                               # trailing hours (bars opening in [t - 720 h, t))
CORR_MIN_OBS = 300                         # fewer aligned returns -> unknown (counted btc_beta by the live rule)
CORR_THR = 0.70
# ---- H-AUD-CORR's stress clock and outcome (gateaud.corr.stress_flags / outcomes, unchanged)
STRESS_LOOKBACK = 2160                     # BTC hour h is a stress hour iff |r_btc,h| >= q90 of |r_btc| over the previous 2160 h
MIN_STRESS_Y = 30                          # outcome: >= 30 stress-hour pairs in [o, o + 720 h) (gateaud CORR_MIN_STRESS)
# ---- the ideation's proxy (reported in D-STRESS-HRS only): |r_btc,h| > 2 x sd of the previous 720 h of r_btc
PROXY_K, PROXY_W = 2.0, 720

# ---- OSA-CORR-STRESS (Bybit by1h; Monday 00:00 UTC origins)
S_W = 2160                                 # stress-hour predictor: the stress hours among bars opening in [o - 2160 h, o)
MIN_STRESS_S = 60                          # >= 60 stress-hour pairs (PS-1 metric sanity: >= 60 stress hours)
OSA_IS = (ms(2025, 3, 3), ms(2026, 5, 26))     # first origin after the 2,160 h burn-in from 2024-12-01; last 2026-05-25 (window ends 06-24)
OSA_HO = (ms(2026, 7, 6), ms(2026, 11, 17))    # last origin 2026-11-16 (window ends 12-16 <= by1h end 12-18 21:00)
MIN_COINS = 20                             # coins per origin for a cross-sectional Spearman
MISCLASS_CUT = 0.25                        # the stress label's 0.7-cut misclassification must be >= 25 % lower
BREAKEVEN_SWITCH = 0.10                    # cost break-even: >= 10 % of coin-origins change same-bet status at 0.7
ARM_S1440 = 1440                           # arm: the stress predictor over 1,440 h
ARM_L2160 = 2160                           # arm: the all-hour estimator over the stress predictor's 2,160 h (window-length control)
DELTA_DECLARED = 0.05                      # power is stated at a true mean Spearman gain of 0.05 (fixed a priori; arms 0.03 / 0.10)

# ---- TRT-STRESSCORR (Bybit by1h halves)
TRT_HALVES = {"IS": ((ms(2024, 12, 1), ms(2025, 7, 1)), (ms(2025, 7, 1), CUT)),
              "HO": ((CUT, ms(2026, 10, 1)), (ms(2026, 10, 1), ms(2026, 12, 18, 21)))}
TRT_MIN_BARS = {"IS": 2000, "HO": 1000}    # valid bars per half (the ideation's pilot floors)
TRT_MIN_STRESS = 60                        # stress-hour pairs per coin-half
U_FLOOR = 0.02                             # u(x) = ln(x / sqrt(1 - x^2)) needs x > 0: coin-halves with s or a <= 0.02 are dropped
TRT_TARGET, TRT_LB, TRT_CONTRA = 0.2, 0.1, 0.1
TRT_LEVEL = 0.10                           # bootstrap P*(rho* <= 0.1) < 0.10 (lower 10 % bound above 0.1)

# ---- REP-CORRST-BN (Binance bn1h; H-AUD-CORR's statistic unchanged)
REP_IS = (ms(2021, 4, 5), ms(2026, 5, 26))     # parent's IS (2021-01-04 ..) starts after Binance BTC's 2,160 h stress burn-in
REP_HO = (ms(2026, 7, 6), ms(2026, 11, 24))    # = parent's HO (last origin 2026-11-23, window ends 12-23)
REP_BAR, REP_LB = 0.30, 0.15
REP_LEVEL = 0.05
BN_DATA_END = ms(2026, 12, 28)             # bn1h grid ends at the last bar opening before 2026-12-28 00:00 (refresh files end 12-28)
BN_IS_HALVES = ((ms(2021, 4, 1), ms(2023, 10, 1)), (ms(2023, 10, 1), CUT))   # Binance arm of TRT-STRESSCORR

# ---- shared inference settings (fixed a priori)
BLOCK_MAX = 8                              # block length / HAC lag over origins = min(8, n_origins // 4)
FILLER_RUN = 3                             # filler bars (qv == 0 and O == H == L == C) in runs >= 3 h are invalid

FAMILY = {"D-STRESSCORR-0": "data_quality", "OSA-CORR-STRESS": "DESKAUD", "TRT-STRESSCORR": "TRAIT", "REP-CORRST-BN": "DESKAUD"}
PRIMARY = "OSA-CORR-STRESS"
SECONDARIES = ("TRT-STRESSCORR", "REP-CORRST-BN")
LEVEL = {"TRT-STRESSCORR": TRT_LEVEL, "REP-CORRST-BN": REP_LEVEL, "OSA-CORR-STRESS": 0.05}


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
    if "/data/research/stresscorr" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/stresscorr/)")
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
        raise SystemExit("STRESSCORR: premise.json missing (run the premise step D-STRESSCORR-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        bad = [k for k, v in pr.get("checks", {}).items() if not v]
        raise SystemExit(f"STRESSCORR: premise checks did not pass (RB-1): {bad}")
    return pr


# ============================================================================ statistics (frozen at the premise commit)
def u_tr(x) -> np.ndarray:
    """u(x) = ln(x / sqrt(1 - x^2)) for x > U_FLOOR, else NaN. Under a constant beta and a common stress inflation k of BTC's
    variance (Forbes-Rigobon), u(stress corr) = u(all-hour corr) + ln(k) / 2 exactly (idiosyncratic variance unchanged), so a
    linear control on u(all-hour corr) removes the mechanical part within a half."""
    x = np.asarray(x, float)
    out = np.full(x.shape, np.nan)
    m = np.isfinite(x) & (x > U_FLOOR) & (x < 0.999999)
    out[m] = np.log(x[m] / np.sqrt(1.0 - x[m] ** 2))
    return out


def fr_adjust(rho, k) -> np.ndarray:
    """Forbes-Rigobon: rho* = rho / sqrt(1 + (k - 1)(1 - rho^2)), k = BTC's variance in the subset / over the whole window."""
    rho, k = np.asarray(rho, float), np.asarray(k, float)
    with np.errstate(invalid="ignore"):
        return rho / np.sqrt(1.0 + (k - 1.0) * (1.0 - rho ** 2))


def rank(x: np.ndarray) -> np.ndarray:
    from ai_trader.research.tftrait.common import rank as _r

    return _r(np.asarray(x, float))


def spearman(a, b) -> float:
    from ai_trader.research.tftrait.common import spearman as _s

    return _s(a, b)


def block_len(n: int) -> int:
    return int(max(1, min(BLOCK_MAX, n // 4)))


def circ_block_index(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """One circular block bootstrap draw of n indices (blocks of `block` consecutive origins, wrapping)."""
    nb = int(math.ceil(n / block))
    starts = rng.integers(0, n, nb)
    return (np.concatenate([np.arange(s, s + block) for s in starts])[:n]) % n


def hac_se_mean(x: np.ndarray, lag: int) -> float | None:
    """Newey-West (Bartlett) SE of the mean."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return None
    e = x - x.mean()
    s = float(e @ e) / n
    for j in range(1, min(lag, n - 1) + 1):
        s += 2 * (1 - j / (lag + 1)) * float(e[j:] @ e[:-j]) / n
    return math.sqrt(max(s, 0.0) / n)


def mean_test(d: np.ndarray, reps: int = N_BOOT, seed: int = SEED) -> dict:
    """OSA-CORR-STRESS's test of mean(d_o) > 0 over origins in time order: circular block bootstrap (block = min(8, n // 4)
    origins; centred p = (1 + #{m* - m >= m}) / (B + 1); one-sided upper bound = 95th percentile of m*); analytic companion:
    Newey-West t with lag = block, t(n - 1); the iid week-cluster bootstrap (origins resampled) is reported. Decisive p = the
    larger of the block-bootstrap and HAC p; contradiction uses the larger of the two upper bounds."""
    from scipy import stats

    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 5:
        return {"n_origins": n, "mean": None, "decisive_p": None, "pass_mean": False, "contra": False}
    m = float(d.mean())
    L = block_len(n)
    rng = np.random.default_rng(seed)
    bb = np.array([d[circ_block_index(n, L, rng)].mean() for _ in range(reps)])
    rng2 = np.random.default_rng(seed + 1)
    bi = np.array([d[rng2.integers(0, n, n)].mean() for _ in range(reps)])
    p_b = float((1 + np.sum(bb - m >= m)) / (1 + reps))
    p_i = float((1 + np.sum(bi - m >= m)) / (1 + reps))
    se = hac_se_mean(d, L)
    p_h = float(stats.t.sf(m / se, n - 1)) if se and se > 0 else None
    ub_h = float(m + stats.t.ppf(0.95, n - 1) * se) if se else None
    ub_b = float(np.percentile(bb, 95))
    dec = max(p_b, p_h) if p_h is not None else None
    ubs = [u for u in (ub_b, ub_h) if u is not None]
    return {"n_origins": n, "block": L, "mean": m, "median": float(np.median(d)), "sd": float(d.std(ddof=1)), "p_block_boot": p_b,
            "p_week_boot": p_i, "se_hac": se, "p_hac": p_h, "decisive_p": dec, "ub95_boot": ub_b, "ub95_hac": ub_h,
            "lb05_boot": float(np.percentile(bb, 5)), "ci90_block": [float(np.percentile(bb, 5)), float(np.percentile(bb, 95))],
            "pass_mean": bool(dec is not None and m > 0 and dec < 0.05), "contra": bool(ubs and max(ubs) < 0)}


def misclass(pred: np.ndarray, y: np.ndarray, cut: float = CORR_THR) -> float | None:
    pred, y = np.asarray(pred, float), np.asarray(y, float)
    m = np.isfinite(pred) & np.isfinite(y)
    if m.sum() == 0:
        return None
    return float(np.mean((pred[m] > cut) != (y[m] > cut)))


def two_part(a_pass: bool, a_fail: bool, b_pass: bool, b_fail: bool) -> tuple[str, str, str]:
    """SIGAUD's segment logic: A (llm_in_sample) supports iff it passes, contradicts iff it fails; B (clean_holdout)
    supports iff A supports and B passes, contradicts iff B fails; overall supports iff both support, contradicts iff
    either contradicts, else inconclusive."""
    va = "supports" if a_pass else ("contradicts" if a_fail else "inconclusive")
    vb = "supports" if (a_pass and b_pass) else ("contradicts" if b_fail else "inconclusive")
    ov = "supports" if va == vb == "supports" else ("contradicts" if "contradicts" in (va, vb) else "inconclusive")
    return va, vb, ov


def trait_rule(t: dict) -> dict:
    """TRT-STRESSCORR's segment rule: passes iff rho >= 0.2 and the symbol-bootstrap P*(rho* <= 0.1) < 0.10; fails iff the
    Fisher one-sided 95 % upper bound and the bootstrap 95th percentile are both below 0.1."""
    if t.get("rho") is None or not np.isfinite(t["rho"]):
        return {"pass": False, "fail": False, "decisive_p": None, "decisive_p_analytic": None}
    dec = t["boot"]["p_le_bar"]
    ok = bool(t["rho"] >= TRT_TARGET and dec is not None and dec < TRT_LEVEL)
    fail = bool(t["fisher_contra"]["ub95"] is not None and t["fisher_contra"]["ub95"] < TRT_CONTRA and t["boot"]["p95"] < TRT_CONTRA)
    return {"pass": ok, "fail": fail, "decisive_p": dec, "decisive_p_analytic": t["fisher_lb"]["p_le_bar"]}


def ratio_block_boot(c: np.ndarray, n: np.ndarray, reps: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Circular block bootstrap (block = min(8, T // 4) origins) of the pooled share sum(c) / sum(n) over origins in time order."""
    c, n = np.asarray(c, float), np.asarray(n, float)
    T = len(c)
    if T < 5:
        return np.array([])
    L = block_len(T)
    rng = np.random.default_rng(seed)
    out = np.empty(reps)
    for b in range(reps):
        ix = circ_block_index(T, L, rng)
        out[b] = c[ix].sum() / n[ix].sum() if n[ix].sum() > 0 else np.nan
    return out[np.isfinite(out)]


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


def diary(kind: str, title: str, body: str, hyps=(), tags=("STRESSCORR",)) -> dict:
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
