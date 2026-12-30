"""TFTRAIT shared pieces (IDEATION-13 2026-12-30b programme 1, charter v3): constants, guarded writes, the TradFi panel rules,
trait / log-score estimators and the captured appends to the shared files.

Ids: D-TFTRAIT-0 (premise outputs), REP-TAILX-TF (primary), REP-VOV-TF, REP-SWEEP-TF, TRT-TFGAP and the IP-1 later read
REP-TAILX-TF-L.

Measurement only. Inputs are read-only: Bybit TradFi 1h klines (data/research/eq/klines/1h, instruments_info.csv), the lake
(Lake.read_asof, bybit LAST 1h), TAILX's stored tables (data/research/tailx), SIGAUD's daily table (data/research/sigaud),
SWEEP's frame and EXECCOST's peg tables (data/research/sweep, execcost) and JANREP's frozen session_factors.json. Derived
data go to data/research/tftrait/ (guarded). Nothing is downloaded or deleted. config/, crates/, the lake, the archive, desk
loops, the engine and pinned / frozen functions (tailx, sigaud, tfrisk, sessig, janrep, sweep, execcost) are imported at
most, never edited. SPYUSDT is excluded everywhere (and BTCUSDT, the crypto reference file in the klines folder).

Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "tftrait"
CAP = OUT / "append"
KL = ROOT / "data" / "research" / "eq" / "klines" / "1h"
INFO = ROOT / "data" / "research" / "eq" / "instruments_info.csv"
VERSION = "tftrait.v1"
PROGRAMME = "TFTRAIT"
SEED = 20261241
N_BOOT = 2000
N_PERM = 10_000
H1 = 3_600_000
DAY = 86_400_000
WEEK = 7 * DAY


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


CUT = ms(2026, 7, 1)                       # research.knowledge_cutoff
DATA_END = ms(2026, 12, 1, 21)             # the klines' last bar opens 2026-12-01 20:00 UTC (closes 21:00)
EXCLUDED = frozenset({"SPYUSDT", "BTCUSDT"})
TYPES = ("stock", "ETF")                   # the klines folder holds no commodity / forex perps (premise count)

# ---- panel rules (D-TF-1H-QA definitions; fixed before any statistic)
FILLER_RUN = 3                             # a run of >= 3 consecutive filler bars (O = H = L = C, v = 0) is removed
DEAD_SHARE = 0.20                          # a symbol-part whose removed-hour share exceeds this is 'dead' (excluded)

# ---- REP-TAILX-TF (TAILX's model; window 60 d forced by the data start, horizon one week)
K = 4.0
OWN_D, TGT_D = 60, 7
OWN_MIN, TGT_MIN = 720, 84                 # valid bars (half of the window's hours)
OWN_MIN_4H, TGT_MIN_4H = 180, 21
Z_CAP = 1000                               # systematic z subsample per symbol for the pooled Student-t
NB_LAG = 0                                 # DM Newey-West lag: TAILX's lag 4 = the overlap of 30-day targets on weekly origins; 7-day targets do not overlap
MIN_TRAIN = 30                             # TAILX: a refit needs >= 30 training rows

# ---- REP-VOV-TF (SIGAUD's frozen statistic) and TRT-TFGAP
MIN_ORIGINS_HALF = 30
FLOOR = 0.01
VOV_TARGET, CONTRA_BAR = 0.3, 0.1
MIN_CASH_BARS = 30                         # cash-hour bars for L_cash in a half
MIN_OPENS = 15                             # open bars per half (TRT-TFGAP)
GAP_TARGET, GAP_LB = 0.3, 0.1
SPLITS = (ms(2026, 9, 1), ms(2026, 9, 16), ms(2026, 10, 1), ms(2026, 10, 16), ms(2026, 11, 1))
HO_LO, HO_HI = CUT, ms(2026, 12, 1)        # daily windows [t, t + 24 h) inside [HO_LO, HO_HI)

# ---- REP-SWEEP-TF (TRT-SWEEP-SHARE's rule)
MIN_FILLS = 30
RHO_BAR, LOW_BAR, LEVEL_TRAIT, PARTIAL_BAR = 0.5, 0.3, 0.10, 0.3
MIN_UNITS_SWEEP = 20

# ---- later read
LATER_FIRST, LATER_LAST = ms(2027, 1, 4), ms(2027, 6, 28)
LATER_READ = ms(2027, 7, 6)

FAMILY = {"D-TFTRAIT-0": "data_quality", "REP-TAILX-TF": "TAILX", "REP-VOV-TF": "TRAIT", "REP-SWEEP-TF": "TRAIT", "TRT-TFGAP": "TRAIT",
          "REP-TAILX-TF-L": "TAILX"}
PRIMARY = "REP-TAILX-TF"
SECONDARIES = ("REP-VOV-TF", "REP-SWEEP-TF", "TRT-TFGAP")
LEVEL = {"REP-TAILX-TF": 0.05, "REP-VOV-TF": 0.05, "REP-SWEEP-TF": 0.10, "TRT-TFGAP": 0.10}


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/tftrait" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/tftrait/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, datetime):
        return x.isoformat()
    return x


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def exists(name: str) -> bool:
    return (OUT / name).exists()


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def gate() -> dict:
    """RB-1: refuse to run a test before premise.json exists with every check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("TFTRAIT: premise.json missing (run the premise step D-TFTRAIT-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        bad = [k for k, v in pr.get("checks", {}).items() if not v]
        raise SystemExit(f"TFTRAIT: premise checks did not pass (RB-1): {bad}")
    return pr


# ============================================================================ panel rules (unit-tested)
def filler_flags(o, h, lo, c, v) -> np.ndarray:
    """Filler bar: v == 0 and O == H == L == C (Bybit's kline for an hour without a trade)."""
    o, h, lo, c, v = (np.asarray(x, float) for x in (o, h, lo, c, v))
    return (v == 0) & (o == h) & (h == lo) & (lo == c)


def run_removal(t: np.ndarray, flag: np.ndarray, min_run: int = FILLER_RUN, step: int = H1) -> np.ndarray:
    """True for bars inside a maximal run of >= min_run consecutive (step-spaced) filler bars."""
    t, flag = np.asarray(t, np.int64), np.asarray(flag, bool)
    n = len(t)
    out = np.zeros(n, bool)
    i = 0
    while i < n:
        if not flag[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and flag[j + 1] and t[j + 1] - t[j] == step:
            j += 1
        if j - i + 1 >= min_run:
            out[i:j + 1] = True
        i = j + 1
    return out


def mondays(lo: int, hi: int) -> np.ndarray:
    """Monday 00:00 UTC origins in [lo, hi] (ms)."""
    d0 = -(-lo // DAY)
    wd = (d0 + 3) % 7
    first = d0 + ((7 - wd) % 7)
    return np.arange(first, hi // DAY + 1, 7, dtype=np.int64) * DAY


# ============================================================================ trait statistics (unit-tested)
def rank(x) -> np.ndarray:
    from scipy.stats import rankdata

    return rankdata(np.asarray(x, float))


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    k = np.isfinite(a) & np.isfinite(b)
    if k.sum() < 5:
        return float("nan")
    ra, rb = rank(a[k]), rank(b[k])
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def resid(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    A = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ beta


def partial_halves(b1, X1, b2, X2) -> float:
    """SIGAUD's partial Spearman: Spearman of the half-1 and half-2 residuals of b on [1, that half's controls] (OLS)."""
    b1, b2 = np.asarray(b1, float), np.asarray(b2, float)
    if len(b1) < 10:
        return float("nan")
    return spearman(resid(b1, X1), resid(b2, X2))


def partial_ranks(a, b, Z) -> float:
    """Spearman of a and b with both ranks residualised on [1, ranks of the columns of Z] (OLS)."""
    a, b, Z = np.asarray(a, float), np.asarray(b, float), np.asarray(Z, float)
    if Z.ndim == 1:
        Z = Z[:, None]
    k = np.isfinite(a) & np.isfinite(b) & np.isfinite(Z).all(1)
    if k.sum() < 8:
        return float("nan")
    R = np.column_stack([rank(Z[k, j]) for j in range(Z.shape[1])])
    ea, eb = resid(rank(a[k]), R), resid(rank(b[k]), R)
    if ea.std() < 1e-12 or eb.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ea, eb)[0, 1])


def fisher(r: float, n: int, k: int, bar: float) -> dict:
    """Fisher companions with the Spearman SE sqrt(1.06 / (n - 3 - k)): p_pos = P(rho <= 0), p_le_bar = P(rho <= bar)
    (one-sided evidence above the bar), p_lt = P(rho >= bar) (evidence below the bar), lb90 / lb95 / ub95."""
    from scipy.stats import norm

    if r is None or not np.isfinite(r) or n - 3 - k <= 0:
        return {"se_z": None, "p_pos": None, "p_le_bar": None, "p_lt": None, "lb90": None, "lb95": None, "ub95": None}
    se = math.sqrt(1.06 / (n - 3 - k))
    z = math.atanh(max(min(r, 0.999999), -0.999999))
    return {"se_z": se, "p_pos": float(norm.sf(z / se)), "p_le_bar": float(norm.sf((z - math.atanh(bar)) / se)),
            "p_lt": float(norm.sf((math.atanh(bar) - z) / se)), "lb90": math.tanh(z - 1.2816 * se), "lb95": math.tanh(z - 1.6449 * se),
            "ub95": math.tanh(z + 1.6449 * se)}


def boot_summary(draws, bar: float) -> dict:
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return {"n_draws": 0, "p_le_bar": None, "p05": None, "p10": None, "p95": None}
    return {"n_draws": int(len(d)), "bar": bar, "p_le_bar": float((1 + np.sum(d <= bar)) / (1 + len(d))),
            "p_le_0": float((1 + np.sum(d <= 0)) / (1 + len(d))), "p05": float(np.percentile(d, 5)), "p10": float(np.percentile(d, 10)),
            "p95": float(np.percentile(d, 95)), "sd": float(np.std(d, ddof=1)) if len(d) > 1 else None}


def perm_p(a, b, rho: float, n_perm: int = N_PERM, seed: int = SEED) -> float:
    """One-sided p of rho > 0 by permuting b's ranks: (1 + #{rho* >= rho}) / (n_perm + 1)."""
    rng = np.random.default_rng(seed)
    ra, rb = rank(a), rank(b)
    ra = (ra - ra.mean()) / ra.std()
    rb = (rb - rb.mean()) / rb.std()
    n = len(ra)
    ge = sum(1 for _ in range(n_perm) if float(np.dot(ra, rb[rng.permutation(n)]) / n) >= rho - 1e-12)
    return (1 + ge) / (n_perm + 1)


def halves_trait(b1, X1, b2, X2, target: float, contra_bar: float, lb_bar: float | None = None, reps: int = N_BOOT,
                 n_perm: int = N_PERM, seed: int = SEED) -> dict:
    """Partial Spearman across symbols (residuals within each half), with the residual-permutation p (rho > 0), the symbol
    bootstrap (residuals recomputed per draw) and Fisher companions. Returned keys are read by the verdict rules."""
    b1, b2, X1, X2 = (np.asarray(v, float) for v in (b1, b2, X1, X2))
    n = len(b1)
    out = {"n": n, "k": int(X1.shape[1])}
    if n < 10:
        return out | {"rho": None}
    r1, r2 = resid(b1, X1), resid(b2, X2)
    rho = spearman(r1, r2)
    out["rho"] = rho
    out["raw_rho"] = spearman(b1, b2)
    out["p_perm"] = perm_p(r1, r2, rho, n_perm, seed) if np.isfinite(rho) else None
    rng = np.random.default_rng(seed + 1)
    bs = np.empty(reps)
    for i in range(reps):
        k = rng.integers(0, n, n)
        if len(np.unique(k)) < X1.shape[1] + 3:
            bs[i] = np.nan
            continue
        bs[i] = spearman(resid(b1[k], X1[k]), resid(b2[k], X2[k]))
    out["boot"] = boot_summary(bs, lb_bar if lb_bar is not None else 0.0)
    out["fisher"] = fisher(rho, n, X1.shape[1], target)
    out["fisher_contra"] = fisher(rho, n, X1.shape[1], contra_bar)
    if lb_bar is not None:
        out["fisher_lb"] = fisher(rho, n, X1.shape[1], lb_bar)
    return out


# ============================================================================ log-score helpers (unit-tested)
def cluster_t(x: np.ndarray, g: np.ndarray) -> dict:
    from ai_trader.research.life.common import cluster_mean

    return cluster_mean(np.asarray(x, float), np.asarray(g))


def dm(d: np.ndarray, lag: int = NB_LAG) -> dict:
    from ai_trader.research.life.common import dm as _dm

    return _dm(np.asarray(d, float), lag)


def holm(p: dict) -> dict:
    from ai_trader.research.v1ccost.common import holm as _h

    return _h(p)


def sidak(p, n: int):
    from ai_trader.research.v1ccost.common import sidak as _s

    return _s(p, n)


def power_trait(rho: float, n: int, target: float, lb_bar: float | None, z_lb: float = 1.6449, k: int = 0) -> float:
    """P(rho_hat >= target and the Fisher lower bound (z_lb) above lb_bar), Spearman SE sqrt(1.06 / (n - 3 - k))."""
    from scipy.stats import norm

    if n - 3 - k < 1:
        return float("nan")
    se = math.sqrt(1.06 / (n - 3 - k))
    cut = max(math.atanh(target), math.atanh(lb_bar if lb_bar is not None else 0.0) + z_lb * se)
    return float(norm.sf((cut - math.atanh(rho)) / se))


# ============================================================================ origin's registry and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import subprocess

    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("TFTRAIT",)) -> dict:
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


def read_json(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def read_json_tailx(name: str):
    return read_json(ROOT / "data" / "research" / "tailx" / name)
