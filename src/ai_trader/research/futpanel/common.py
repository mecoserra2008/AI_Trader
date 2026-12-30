"""FUTPANEL shared pieces (IDEATION-13 2026-12-30b programme 2, charter v3): constants, guarded writes, inference helpers
(Clark-West pooling, clustered / Newey-West t, bootstraps, Holm, Sidak), and the captured appends to the shared files.

Ids: D-FUTPANEL-0 (premise outputs), OSA-FUTRV-AR (primary), TRT-FUTRV-HL, REP-SIGBIAS-FUT, OSA-FUTVOL-RANGE, MON-FUTRV,
and the IP-1 later reads OSA-FUTRV-AR-L, TRT-FUTRV-HL-L, REP-SIGBIAS-FUT-L, OSA-FUTVOL-RANGE-L.

Measurement only. Inputs are read-only: TRENDSR's frozen futures raw cache (trendsr.data.raw_path: data/research/trendsr/raw,
cotx/raw; ends 2026-12-22), the forward producer's merged cache data/research/trendsr/forward/raw (premise feed check and
the later reads only), IDEATION-13's D-FUTRV-LIST.json / D-FUT-OHLC.json, and the BOOKX / bookv1 streams (MON-FUTRV's book
arm). Derived data go to data/research/futpanel/ (guarded). Nothing is downloaded or deleted. config/, crates/, the lake,
desk loops, the engine (trendsr.engine), fastv11, bookv1, the forward producer and pinned / frozen functions are imported
at most, never edited. Principle 1: no LLM decision is evaluated.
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
OUT = ROOT / "data" / "research" / "futpanel"
CAP = OUT / "append"
VERSION = "futpanel.v1"
PROGRAMME = "FUTPANEL"
SEED = 20261230
N_BOOT = 2000
PPY = 252.0

# ---- segments (registered). IS starts 2005-01-04 (data from 2000 are used for training only)
IS0, IS1 = "2005-01-04", "2026-06-30"
HO0 = "2026-07-01"
DATA_END = "2026-12-22"                      # frozen raw cache end
H1 = ("2005-01-04", "2015-12-31")
H2 = ("2016-01-01", "2026-06-30")
HO_H1 = ("2026-07-01", "2026-09-30")         # HO halves (traits)
HO_H2 = ("2026-10-01", "2026-12-31")
LATER = ("2027-01-04", "2027-12-31")         # later reads (forward producer's merged cache); traits: IS full period vs LATER
LATER_READ = "2028-01-10"
LATEST_FIRST_BAR = "2027-12-24"

TRAIN0 = "2002-03-01"                        # every fit uses data from here on: the 2000-2001 splices hold two bad prints
                                             # (6J 2001-12-17 close 0.000783; PL 2000-04-25/26 +0.32 / -0.57; premise check h)

# ---- OSA-FUTRV-AR / MON-FUTRV constants (fixed before any statistic)
H = 20                                       # forecast horizon (sessions)
MIN_TRAIN = 500                              # daily training pairs before the first forecast
MIN_ORIG_IS = 60                             # IS origins per spread
MIN_ORIG_HO = 3
MIN_SPREADS = 10
BETA_WIN, BETA_MIN = 252, 126                # curve spreads: trailing OLS beta of daily log index changes
TAR_C = 1.0                                  # TAR band of inaction: |x - mu| < 1 stationary sd -> forecast 0
KAL_DELTA, KAL_R = 1e-4, 1e-3                # Kalman hedge-ratio arm (Chan's defaults)
PCA_K, PCA_WIN = 8, 1260                     # Ward clusters cut at 8; trailing 5-year window
ZIN, ZOUT, ZSTOP = 2.0, 0.0, 4.0             # MON-FUTRV z band
SIG_WIN, SIG_MIN = 60, 40                    # MON-FUTRV spread sd (rolling, lagged)
TAU = 0.10 / math.sqrt(PPY) / math.sqrt(19)  # MON-FUTRV daily risk per spread (19 spreads ~ 10 % book vol)
COST_BE = 1.5                                # MON-FUTRV: net IS mean must stay > 0 at 1.5x base costs
P3A = 0.15                                   # book-candidate tier (protocol 3a)
BREAK_EVEN_SIGMA = 0.15                      # OSA-FUTRV-AR cost note: mean |forecast| >= 0.15 sd of the 20-day change

# ---- traits
MIN_SESS_HALF = 504                          # TRT-FUTRV-HL: overlapping sessions per IS half
MIN_SESS_HO_HALF = 40                        # per HO half (3 months)
MIN_SESS_LATER = 200                         # common sessions in the later window
MIN_ORIG_SIG_HALF = 504                      # REP-SIGBIAS-FUT: origins per IS half
MIN_ORIG_SIG_HO = 25                         # per HO half
MIN_ORIG_SIG_LATER = 160                     # origins in the later window
SIG_FLOOR = 0.01                             # b = mean ln(RV / F + 0.01) (SIGAUD's floor)
MIN_UNITS = 20
PART_BAR, LB_BAR, CONTRA_BAR = 0.3, 0.1, 0.1
LEVEL = 0.05

# ---- OSA-FUTVOL-RANGE
VOL_H = 5
VOL_MIN_TRAIN = 750
MIN_ORIG_VOL_LATER = 150                     # origins per market in the later window
GAIN_BAR = 0.02

GROUP = {"FX": "FX", "STIR": "Rates", "Bond": "Rates", "Equity": "Equity", "Vol": "Equity", "OilGas": "Energy", "Carbon": "Energy",
         "Metals": "Metals", "Ags": "Ags", "Crypto": "Crypto"}
FAMILY = {"D-FUTPANEL-0": "data_quality", "OSA-FUTRV-AR": "relative_value", "OSA-FUTRV-AR-L": "relative_value", "MON-FUTRV": "relative_value",
          "TRT-FUTRV-HL": "TRAIT", "TRT-FUTRV-HL-L": "TRAIT", "REP-SIGBIAS-FUT": "TRAIT", "REP-SIGBIAS-FUT-L": "TRAIT", "OSA-FUTVOL-RANGE": "vol_model",
          "OSA-FUTVOL-RANGE-L": "vol_model"}
PRIMARY = "OSA-FUTRV-AR"
SECONDARY = ("TRT-FUTRV-HL", "REP-SIGBIAS-FUT", "OSA-FUTVOL-RANGE", "MON-FUTRV")


def iso_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/futpanel" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/futpanel/)")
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
        raise SystemExit("FUTPANEL: premise.json missing (run the premise step D-FUTPANEL-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        bad = [k for k, v in pr.get("checks", {}).items() if not v]
        raise SystemExit(f"FUTPANEL: premise checks did not pass (RB-1): {bad}")
    return pr


# ============================================================================ inference helpers (unit-tested)
def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def t_sf(t: float, df: int) -> float:
    from scipy.stats import t as T

    return float(T.sf(t, max(int(df), 1)))


def nw_lag(n: int) -> int:
    return int(math.floor(4 * (max(n, 1) / 100.0) ** (2.0 / 9.0)))


def nw_se_mean(x, lag: int | None = None) -> float | None:
    """Newey-West (Bartlett) SE of the mean of x."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return None
    lag = nw_lag(n) if lag is None else min(int(lag), n - 1)
    e = x - x.mean()
    s = float(e @ e) / n
    for k in range(1, lag + 1):
        s += 2.0 * (1.0 - k / (lag + 1.0)) * float(e[k:] @ e[:-k]) / n
    return math.sqrt(max(s, 0.0) / n)


def nw_test(x, lag: int | None = None, small: bool = True) -> dict:
    """One-sided test of mean(x) > 0 with the NW SE; Student t with n - 1 df when small (else normal)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    se = nw_se_mean(x, lag)
    if se is None or se <= 0:
        return {"n": n, "mean": float(x.mean()) if n else None, "se": se, "t": None, "p": None, "ub95": None, "lb95": None}
    t = float(x.mean() / se)
    p = t_sf(t, n - 1) if small else norm_sf(t)
    from scipy.stats import t as T

    q = float(T.ppf(0.95, max(n - 1, 1))) if small else 1.6449
    return {"n": n, "mean": float(x.mean()), "se": se, "t": t, "p": p, "ub95": float(x.mean() + q * se), "lb95": float(x.mean() - q * se)}


def cluster_test(values: np.ndarray, clusters: np.ndarray) -> dict:
    """One-sided test of the pooled mean > 0 with CR1 cluster-robust SE; Student t with G - 1 df."""
    v = np.asarray(values, float)
    g = np.asarray(clusters)
    k = np.isfinite(v)
    v, g = v[k], g[k]
    n = len(v)
    lev = np.unique(g)
    G = len(lev)
    if n < 3 or G < 3:
        return {"n": n, "G": G, "mean": float(v.mean()) if n else None, "se": None, "t": None, "p": None, "ub95": None}
    m = v.mean()
    s = np.array([np.sum(v[g == c] - m) for c in lev])
    var = float(s @ s) / n ** 2 * G / (G - 1)
    se = math.sqrt(max(var, 0.0))
    if se <= 0:
        return {"n": n, "G": G, "mean": float(m), "se": se, "t": None, "p": None, "ub95": None}
    from scipy.stats import t as T

    t = float(m / se)
    return {"n": n, "G": G, "mean": float(m), "se": se, "t": t, "p": t_sf(t, G - 1), "ub95": float(m + T.ppf(0.95, G - 1) * se),
            "lb95": float(m - T.ppf(0.95, G - 1) * se)}


def stationary_index(n: int, mean_block: float, rng) -> np.ndarray:
    """Politis-Romano stationary bootstrap indices (geometric blocks, wrap-around)."""
    out = np.empty(n, np.int64)
    p = 1.0 / max(mean_block, 1.0)
    i = int(rng.integers(0, n))
    for t in range(n):
        if t > 0 and rng.random() < p:
            i = int(rng.integers(0, n))
        out[t] = i
        i = (i + 1) % n
    return out


def boot_p_le0(draws) -> dict:
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return {"n_draws": 0, "p_le_0": None, "p05": None, "p10": None, "p95": None}
    return {"n_draws": int(len(d)), "p_le_0": float((1 + np.sum(d <= 0)) / (1 + len(d))), "p05": float(np.percentile(d, 5)),
            "p10": float(np.percentile(d, 10)), "p95": float(np.percentile(d, 95)), "sd": float(np.std(d, ddof=1)) if len(d) > 1 else None}


def holm(p: dict) -> dict:
    """Holm-adjusted p for {name: p} (None kept as None)."""
    items = sorted(((k, v) for k, v in p.items() if v is not None and np.isfinite(v)), key=lambda kv: kv[1])
    m = len(items)
    out, run = {}, 0.0
    for i, (k, v) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    for k, v in p.items():
        out.setdefault(k, None)
    return out


def sidak(p, n: int):
    if p is None or not np.isfinite(p):
        return None
    return float(1 - (1 - min(max(float(p), 0.0), 1.0)) ** max(int(n), 1))


def pmax(*ps) -> float | None:
    v = [float(p) for p in ps if p is not None and np.isfinite(p)]
    return max(v) if v else None


# ============================================================================ origin's registry and captured appends
def origin_text(rel: str, rev: str = "origin/main") -> bytes:
    import subprocess

    return subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout


def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev).decode("utf-8")).get("hypotheses", {})


def origin_ledger_root() -> Path:
    """A snapshot root under data/research/futpanel/ holding origin's registry, results and ledger files."""
    root = OUT / "ledger_root"
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml",
                "research/ledger/forward_reads.yaml"):
        p = guard(root / rel)
        p.write_bytes(origin_text(rel))
    return root


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("FUTPANEL",)) -> dict:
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
    from ai_trader.research import hypotheses as Hy

    m = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("tier3a_eligible", hid == "MON-FUTRV")
    m.setdefault("run", True)
    m.setdefault("programme", PROGRAMME)
    m.setdefault("version", VERSION)
    reg = registry if registry is not None else origin_registry()
    old = Hy.registry
    Hy.registry = lambda: reg
    try:
        row = Hy.record(hid, segment, verdict, m, note=note, data=data)
    finally:
        Hy.registry = old
    _append("results.append", (json.dumps(row, default=float) + "\n").encode("utf-8"))
    return row
