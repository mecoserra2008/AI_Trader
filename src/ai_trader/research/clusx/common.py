"""CLUSX shared pieces (IDEATION-20 2026-12-30i programme 2, charter v4): constants, guarded writes, the RB-1 gate, the fast
budget-matched tree cut, and the captured appends to the shared files (results, diary).

Ids: D-CLUSX-P (premise, descriptive), D-CLUS-VENUE (descriptive), MEC-CLUS-UNMAP (primary, mechanical, prior 0.260),
OSA-ALTBETA-CLAUSE (own structural vs alternative, 0.200), MEC-FUTCLUS-BTC (mechanical, 0.260), and the IP-1 later reads when
the premise's holdout power is below 0.5.

Measurement only. Inputs are read-only: data/research/casclong/by1h (streamed one symbol at a time), bn1h + bn1h_refresh
(through CLUSTR's / REDATA's frozen loaders), config/sectors.yaml (the live effective map, read only), data/research/cotx/raw
(through cotx_data.clean_returns), and the frozen CLUSTR code (imported, never edited). Derived data go to
data/research/clusx/ (guarded, < 20 MB). Nothing is downloaded or deleted. config/, crates/, the lake, desk loops, the engine
and pinned / frozen functions are imported at most, never edited. Pegged / gold tokens are excluded. SPY / SPYUSDT are never
read.

Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "clusx"
CAP = OUT / "append"
VERSION = "clusx.v1"
PROGRAMME = "CLUSX"
SEED = 20270101
H1 = 3_600_000
DAY = 86_400_000


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


CUT = ms(2026, 7, 1)   # research.knowledge_cutoff

# ------------------------------------------------------------------------------------------------------------ by1h (UNMAP)
BY_T0 = ms(2024, 12, 1)          # first bar of every early by1h file
BY_END = ms(2026, 12, 29)        # by1h bars opening before this instant (files end 2026-12-19 .. 12-28)
UNMAP_ERAS = {"IS": (ms(2024, 7, 1), CUT), "HO": (CUT, BY_END)}   # one regime (by1h has no coin before 2024-12)
W = 720                          # trailing / outcome window (hours)
MIN_PAIR = 300                   # pairwise-complete hours (trailing and outcome), deskaud2's min
CORR_THR = 0.7                   # risk.yaml correlation.threshold (btc_beta)
BUDGET_PER_COIN = 2.151          # CLUSTR E3 label within pairs per eligible coin (premise_a, pooled: 1,604 / 746 ... counts only)
BUDGET_SHARE = 0.122             # CLUSTR E3 label within-pair share of all pairs (arm)
MIN_UNIT_BARS = 2000
YOUNG_D = 180
UNMAP_LAG = 2
N_RANDOM = 20                    # random budget-matched partitions per origin (the comparator's sums are their mean)
PEGGED = frozenset({"PAXGUSDT", "XAUTUSDT", "USDCUSDT", "USDEUSDT", "FDUSDUSDT"})

# ------------------------------------------------------------------------------------------------------------ bn1h (ALTBETA)
ALT_ERAS = ("E2", "E3", "HO")    # CLUSTR's eras (clustr.common.CLUS_ERAS); E1 reported
ALT_IS = ("E2", "E3")
ETH = "ETHUSDT"

# ------------------------------------------------------------------------------------------------------------ futures
BTCF = "BTC=F"
EQ_TICKERS = ("ES=F", "NQ=F")
FUT_ORIGINS = tuple(range(2019, 2027))   # Jan-1 origins whose trailing 252 rows cover calendar 2018 .. 2025
FUT_PARTIAL = 2027                       # trailing rows of 2026 (to 12-22): reported only
N_PERM = 20000

IDS = ("D-CLUSX-P", "D-CLUS-VENUE", "MEC-CLUS-UNMAP", "OSA-ALTBETA-CLAUSE", "MEC-FUTCLUS-BTC")
REG_FAMILY = "DESKAUD"   # registry label (CLUSTR's); ledger.family_of maps it to FORECAST
PRIOR = {"MEC-CLUS-UNMAP": 0.260, "OSA-ALTBETA-CLAUSE": 0.200, "MEC-FUTCLUS-BTC": 0.260}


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
    if "/data/research/clusx/" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/clusx/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj, indent: int | None = 1) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=indent, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def exists(name: str) -> bool:
    return (OUT / name).exists()


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def gate() -> dict:
    """RB-1: refuse to run a test before premise.json exists with every check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("CLUSX: premise.json missing (run the premise step D-CLUSX-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"CLUSX: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    return pr


def month_starts(lo: int, hi: int, need_h: int = W) -> list[int]:
    """Month-start origins o (the 1st, 00:00 UTC) with lo <= o and o + need_h hours <= hi."""
    d = datetime.fromtimestamp(lo / 1000, UTC)
    y, m = d.year, d.month
    if d.day != 1 or d.hour != 0:
        m += 1
    out = []
    while True:
        if m > 12:
            y, m = y + 1, 1
        o = ms(y, m, 1)
        if o >= hi:
            break
        if o + need_h * H1 <= hi:
            out.append(o)
        m += 1
    return out


# ============================================================================ clustering helpers (unit-tested)
def linkage_of(corr: np.ndarray, method: str = "average"):
    """clustr.common._linkage's tree (1 - rho, NaN -> rho 0; Ward on sqrt(2 (1 - rho)))."""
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


def cut_budget(corr: np.ndarray, target: float, method: str = "average") -> tuple[np.ndarray, int]:
    """clustr.common.cut_matched's rule (the tree cut at the k in 2 .. n whose within-cluster pair count is closest to target;
    ties -> the larger k), computed in O(n) from the merge sequence instead of n fcluster calls: after m merges the within
    count is the running sum of size_a x size_b, and for a monotone linkage (average, Ward) fcluster(maxclust = k) equals the
    partition after n - k merges when merge heights are distinct (tests/test_clusx.py checks equality with cut_matched)."""
    from scipy.cluster.hierarchy import fcluster

    n = corr.shape[0]
    if n < 3:
        return np.arange(1, n + 1), n
    Z = linkage_of(corr, method)
    sz = Z[:, 3]
    size = np.ones(2 * n - 1)
    size[n:] = sz
    prod = size[Z[:, 0].astype(int)] * size[Z[:, 1].astype(int)]
    cum = np.concatenate([[0.0], np.cumsum(prod)])   # cum[m] = within pairs after m merges (k = n - m clusters)
    best, bk = None, None
    for k in range(2, n + 1):                         # ascending k; '<=' keeps the larger k on ties (cut_matched's rule)
        gap = abs(cum[n - k] - target)
        if best is None or gap <= best:
            best, bk = gap, k
    return fcluster(Z, t=bk, criterion="maxclust"), int(bk)


def top_block(score: np.ndarray, target: float) -> tuple[np.ndarray, int]:
    """A one-block clause: the m highest-scoring coins form one group (everyone else a singleton), m in 2 .. n with C(m, 2)
    closest to target (ties -> the smaller m, fewer blocked pairs). NaN scores never enter the block."""
    n = len(score)
    s = np.where(np.isfinite(score), score, -np.inf)
    order = np.argsort(-s, kind="stable")
    nfin = int(np.isfinite(score).sum())
    best, bm = None, 2
    for m in range(2, max(nfin, 2) + 1):
        gap = abs(m * (m - 1) / 2 - target)
        if best is None or gap < best:
            best, bm = gap, m
    lab = np.arange(2, n + 2)
    lab[order[:bm]] = 1
    return lab, bm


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


def calib(z, df: int) -> dict:
    """Calibrated multipliers from null-world z = D / SE (CLUSTR's premise.calib): pass = max(t_0.95(df), q95(z)), contradict
    = max(t_0.95(df), q95(-z)), rounded up to 0.01."""
    from ai_trader.research.clustr.common import t_q

    z = np.asarray([x for x in z if x is not None and np.isfinite(x)], float)
    q = t_q(max(int(df), 1))
    if len(z) < 20:
        return {"pass": round(q, 2), "contra": round(q, 2), "nominal": q, "n_null": int(len(z))}
    mp = max(q, float(np.quantile(z, 0.95)))
    mc = max(q, float(np.quantile(-z, 0.95)))
    return {"pass": math.ceil(mp * 100) / 100, "contra": math.ceil(mc * 100) / 100, "nominal": q, "n_null": int(len(z)),
            "null_q95_z": float(np.quantile(z, 0.95)), "null_q05_z": float(np.quantile(z, 0.05))}


def cal_stat(st: dict, mp: float, mc: float) -> dict:
    """The registered rule with separate pass / contradict multipliers: supports iff D - mp SE > 0; contradicts iff
    D + mc SE < 0 (clustr.run._stat_cal's rule)."""
    from ai_trader.research.clustr.common import t_sf

    if st.get("D") is None or not st.get("se"):
        return {**st, "verdict": "inconclusive"}
    D, se = st["D"], st["se"]
    v = "supports" if D - mp * se > 0 else ("contradicts" if D + mc * se < 0 else "inconclusive")
    return {**st, "verdict": v, "mult_pass": mp, "mult_contra": mc, "lb_cal": D - mp * se, "ub_cal": D + mc * se,
            "p_cal": t_sf(D / se, st["df"]) if D > 0 else 1.0, "verdict_nominal": st["verdict"]}


# ============================================================================ captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import subprocess

    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("CLUSX",)) -> dict:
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
