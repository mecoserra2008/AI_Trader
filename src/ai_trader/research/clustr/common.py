"""CLUSTR shared pieces (IDEATION-19 2026-12-30h programme 4, charter v4): constants, guarded writes, the RB-1 gate, the
statistics helpers shared by the crypto and futures tests, and the captured appends to the shared files.

Ids: D-CLUS-P (premise, descriptive), OSA-CLUS-SECT (primary, own structural vs alternative, prior 0.200), OSA-FUTCLUS-CAP
(own structural vs alternative, 0.200), and the IP-1 later reads OSA-CLUS-SECT-L / OSA-FUTCLUS-L when the premise's holdout
power is below 0.5.

Measurement only. Inputs are read-only: data/research/casclong/bn1h and bn1h_refresh (through redata.sect.load_panel, i.e.
vovrep.data.bn_bars with REDATA's screen), config/sectors.yaml (the live effective map through deskaud2.common, read only),
data/research/cotx/raw futures files (through cotx_data.clean_returns, roll-cleaned) and, for the RB-1 reproduction, the
frozen REDATA / deskaud2 code. Derived data go to data/research/clustr/ (guarded, < 20 MB). Nothing is downloaded or
deleted. config/, crates/, the lake, desk loops, the engine and pinned / frozen functions are imported at most, never edited.
Gold / pegged tokens are excluded (REDATA's lists). SPY / SPYUSDT are never read.

Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "clustr"
CAP = OUT / "append"
VERSION = "clustr.v1"
PROGRAMME = "CLUSTR"
SEED = 20261904
H1 = 3_600_000
DAY = 86_400_000


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


CUT = ms(2026, 7, 1)   # research.knowledge_cutoff

# ------------------------------------------------------------------------------------------------------------ OSA-CLUS-SECT
CLUS_ERAS = {"E1": (ms(2021, 1, 1), ms(2023, 1, 1)),       # reported (36 units), no verdict weight
             "E2": (ms(2023, 1, 1), ms(2024, 7, 1)),       # llm_in_sample (verdict era)
             "E3": (ms(2024, 7, 1), ms(2026, 7, 1)),       # llm_in_sample (verdict era)
             "HO": (ms(2026, 7, 1), ms(2026, 12, 28))}     # clean_holdout (bn1h grid ends with the bar opening 12-27 23:00)
CLUS_IS = ("E2", "E3")
K_CLUS = 12            # live label count (fixed, TW-1)
K_ARMS = (8, 16)
W_CLUS = 720           # trailing window for the clusters (hours); the classification / beta window of deskaud2 (720)
W_ARM = 2160           # 2,160 h arm (clusters only; classification and beta stay on 720 h)
CLUS_LAG = 2           # NW lag in monthly origins (720 h outcome windows; Feb origins overlap the next window by 2 days)
MIN_PAIR = 300
N_SIM = 60             # PS-1(d) draws per alternative scenario
N_NULL = 240           # PS-1(d) null draws (calibration of the multipliers)

# ------------------------------------------------------------------------------------------------------------ OSA-FUTCLUS-CAP
FUT_CLASS = {   # 25 futures files with data before 2005 (cotx/raw *_F; DX-Y.NYB is an index, not a futures file)
    "ZT=F": "rates", "ZF=F": "rates", "ZN=F": "rates", "ZB=F": "rates",
    "6E=F": "fx", "6J=F": "fx", "6B=F": "fx", "6A=F": "fx", "6C=F": "fx", "6S=F": "fx",
    "GC=F": "metals", "SI=F": "metals", "HG=F": "metals", "PL=F": "metals",
    "CL=F": "energy", "NG=F": "energy",
    "ES=F": "equity", "NQ=F": "equity", "YM=F": "equity",
    "ZC=F": "ags", "ZS=F": "ags", "ZW=F": "ags", "KC=F": "ags", "SB=F": "ags", "LE=F": "ags"}
FUT_ERAS = {"F1": (2006, 2016), "F2": (2016, 2026.5), "HO": (2026.5, 2027)}   # quarters whose start falls in [lo, hi)
FUT_IS = ("F1", "F2")
K_FUT = 6
W_FUT = 252
FUT_LAG = 4            # NW lag in quarters (the four quarters of a year share the year's clusters)
MIN_FUT_TRAIL = 150
MIN_FUT_Q = 40
FUT_END = "2026-12-22"

IDS = ("D-CLUS-P", "OSA-CLUS-SECT", "OSA-FUTCLUS-CAP")
REG_FAMILY = "DESKAUD"   # registry label; ledger.family_of maps it to FORECAST
PRIOR = {"OSA-CLUS-SECT": 0.200, "OSA-FUTCLUS-CAP": 0.200}


# ============================================================================ io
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


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/clustr/" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/clustr/)")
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


def src_sha(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()


def gate() -> dict:
    """RB-1: refuse to run a test before premise.json exists with every check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("CLUSTR: premise.json missing (run the premise step D-CLUS-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"CLUSTR: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    return pr


# ============================================================================ statistics (unit-tested)
def nw_lrv(x: np.ndarray, lag: int) -> float:
    """Newey-West (Bartlett) long-run variance of x (demeaned), gamma_k = mean of products."""
    x = np.asarray(x, float)
    x = x - x.mean()
    T = len(x)
    v = float(x @ x) / T
    for k in range(1, min(lag, T - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * float(x[k:] @ x[:-k]) / T
    return v


def t_q(df: int, q: float = 0.95) -> float:
    from scipy import stats

    return float(stats.t.ppf(q, df)) if df > 0 else 1.645


def t_sf(z: float, df: int) -> float:
    from scipy import stats

    return float(stats.t.sf(z, df)) if df > 0 else 0.5 * math.erfc(z / math.sqrt(2))


def sums(r: np.ndarray, within: np.ndarray) -> tuple[float, float, float, float]:
    """Per-origin sums for the pooled within-minus-cross mean: (sum r within, n within, sum r cross, n cross)."""
    w = np.asarray(within, bool)
    return float(r[w].sum()), float(w.sum()), float(r[~w].sum()), float((~w).sum())


def pooled_delta(S: np.ndarray) -> tuple[float, np.ndarray]:
    """S rows = origins, columns (aW, nW, aC, nC). Pooled Delta = sum aW / sum nW - sum aC / sum nC and its per-origin
    linearised influence terms u_t (sum u_t = 0)."""
    aW, nW, aC, nC = (S[:, k] for k in range(4))
    if nW.sum() <= 0 or nC.sum() <= 0:
        return float("nan"), np.full(len(S), np.nan)
    mW, mC = aW.sum() / nW.sum(), aC.sum() / nC.sum()
    u = (aW - mW * nW) / nW.sum() - (aC - mC * nC) / nC.sum()
    return float(mW - mC), u


def diff_stat(SA: np.ndarray, SB: np.ndarray, lag: int, mult: float | None = None) -> dict:
    """D = Delta_A - Delta_B over the same origins (A = clusters, B = labels / classes), NW SE on u_A - u_B, Student-t
    T - 1 df. Rule: supports iff D > 0 and the one-sided 95 % lower bound > 0; contradicts iff the one-sided 95 % upper
    bound < 0 (mult, when given, replaces the t quantile: the premise's calibrated multiplier)."""
    SA, SB = np.asarray(SA, float), np.asarray(SB, float)
    T = len(SA)
    if T < 3:
        return {"verdict": "inconclusive", "origins": T, "D": None, "p": 1.0}
    dA, uA = pooled_delta(SA)
    dB, uB = pooled_delta(SB)
    D = dA - dB
    u = uA - uB
    se = math.sqrt(max(nw_lrv(u, lag), 0.0) * T) if np.all(np.isfinite(u)) else float("nan")
    df = T - 1
    q = mult if mult is not None else t_q(df)
    if not (np.isfinite(D) and np.isfinite(se) and se > 0):
        return {"verdict": "inconclusive", "origins": T, "D": D, "delta_A": dA, "delta_B": dB, "se": se, "p": 1.0}
    lb, ub = D - q * se, D + q * se
    v = "supports" if (D > 0 and lb > 0) else ("contradicts" if ub < 0 else "inconclusive")
    return {"verdict": v, "origins": T, "D": float(D), "delta_A": float(dA), "delta_B": float(dB), "se": float(se), "df": df, "q": q,
            "lb95": float(lb), "ub95": float(ub), "p": float(t_sf(D / se, df)), "p_opp": float(t_sf(-D / se, df)),
            "pairs_within_A": float(SA[:, 1].sum()), "pairs_within_B": float(SB[:, 1].sum()), "pairs": float(SA[:, 1].sum() + SA[:, 3].sum())}


def single_stat(S: np.ndarray, lag: int) -> dict:
    """One partition's pooled Delta with its NW SE (descriptive)."""
    S = np.asarray(S, float)
    T = len(S)
    d, u = pooled_delta(S)
    se = math.sqrt(max(nw_lrv(u, lag), 0.0) * T) if T >= 3 and np.all(np.isfinite(u)) else float("nan")
    return {"delta": d, "se": se, "origins": T}


def cut_tree(corr: np.ndarray, k: int, method: str = "average") -> np.ndarray:
    """Hierarchical clustering on d = 1 - corr (NaN correlations -> 0, i.e. d = 1), cut at k clusters (maxclust)."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    n = corr.shape[0]
    if n <= k:
        return np.arange(1, n + 1)
    c = np.where(np.isfinite(corr), corr, 0.0)
    c = (c + c.T) / 2
    d = np.clip(1.0 - c, 0.0, 2.0)
    np.fill_diagonal(d, 0.0)
    if method == "ward":   # Ward on the correlation distance sqrt(2 (1 - rho)) (Euclidean-consistent)
        Z = linkage(squareform(np.sqrt(2.0 * d), checks=False), method="ward")
    else:
        Z = linkage(squareform(d, checks=False), method=method)
    return fcluster(Z, t=k, criterion="maxclust")


def _linkage(corr: np.ndarray, method: str):
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform

    c = np.where(np.isfinite(corr), corr, 0.0)
    c = (c + c.T) / 2
    d = np.clip(1.0 - c, 0.0, 2.0)
    np.fill_diagonal(d, 0.0)
    if method == "ward":
        return linkage(squareform(np.sqrt(2.0 * d), checks=False), method="ward")
    return linkage(squareform(d, checks=False), method=method)


def within_pairs(lab) -> int:
    _, n = np.unique(np.asarray(lab), return_counts=True)
    return int((n * (n - 1) // 2).sum())


def cut_matched(corr: np.ndarray, target: int, method: str = "average") -> tuple[np.ndarray, int]:
    """PREMISE AMENDMENT (budget-matched cut): the same hierarchical tree cut at the k (2 .. n) whose within-cluster pair
    count is closest to target (the labels' within-pair count at that origin, known at the origin); ties -> the larger k
    (fewer blocked pairs). Returns (labels, k)."""
    from scipy.cluster.hierarchy import fcluster

    n = corr.shape[0]
    if n < 3:
        return np.arange(1, n + 1), n
    Z = _linkage(corr, method)
    best, bk, bl = None, None, None
    for k in range(2, n + 1):
        lab = fcluster(Z, t=k, criterion="maxclust")
        gap = abs(within_pairs(lab) - target)
        if best is None or gap <= best:
            best, bk, bl = gap, k, lab
    return bl, bk


def ari(a, b) -> float:
    from sklearn.metrics import adjusted_rand_score

    return float(adjusted_rand_score(np.asarray(a).astype(str), np.asarray(b).astype(str)))


def sidak(p, n: int):
    if p is None or not np.isfinite(p):
        return None
    return float(1 - (1 - min(max(float(p), 0.0), 1.0)) ** max(int(n), 1))


def holm(p: dict) -> dict:
    ks = sorted((k for k in p if p[k] is not None), key=lambda k: p[k])
    m, out, run = len(ks), {}, 0.0
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (m - i) * float(p[k])))
        out[k] = run
    return out


def era_verdicts(vs: dict, is_keys) -> str:
    v = [vs[k] for k in is_keys]
    if any(x == "contradicts" for x in v):
        return "contradicts"
    if all(x == "supports" for x in v):
        return "supports"
    return "inconclusive"


# ============================================================================ captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import subprocess

    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("CLUSTR",)) -> dict:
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
