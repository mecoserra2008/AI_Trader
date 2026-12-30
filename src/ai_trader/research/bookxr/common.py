"""BOOKXR shared pieces (IDEATION-16 2026-12-30e programme 6, charter v4): constants, guarded writes, the registered statistics
(correlation equivalence with a HAC and a block-bootstrap interval; the vol ratio with a month-block bootstrap), verdict rules
and the captured appends to the shared files.

Ids: D-BOOKXR-0 (premise outputs), REP-V1CP-CORR17 (programme primary), AUD-V1CP-VOLX (secondary), REP-V1CP-CORR17-L (IP-1
later read), D-DDMETH-LONG, D-FUTCOST-AR and D-V11-PRE05-QA (exact checks). REP-V11-PRE05 was voided by its gate in the premise
(no V11 return exists before 2005-01-04) and is not registered.

Measurement only. Inputs are read-only: the lake (Lake.read_asof; Binance ETHUSDT spot 1h, Bybit ETHUSDT 1h), the BOOKX / CMP
caches (compare_cache/specs, bookx/streams), TRENDSR's daily_futures / inst_net_V0 / raw frames, bookv1's book_daily_v1c, the
ideation13 / ideation14 / killfut outputs, data/raw/ext index dailies and cotx/raw. Derived data go to data/research/bookxr/
(guarded). Nothing is downloaded or deleted; config/, crates/, the lake, desk code, desk loops, the engine, bookv1 and the frozen
comparator code are imported at most.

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
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "bookxr"
CAP = OUT / "append"
R = ROOT / "data" / "research"
VERSION = "bookxr.v1"
PROGRAMME = "BOOKXR"
SEED = 20261900
N_BOOT = 2000

# ---- REP-V1CP-CORR17 (fixed before any statistic)
WARMUP_D = 60                                                        # spec A signal warm-up after a series' first bar (premise part b)
IS17_STATED = (pd.Timestamp("2017-09-01"), pd.Timestamp("2020-12-31"))
IS17 = (pd.Timestamp("2017-10-16"), pd.Timestamp("2020-12-31"))     # Binance ETHUSDT spot first bar 2017-08-17 + WARMUP_D
HO17 = (pd.Timestamp("2026-07-01"), pd.Timestamp("2026-12-12"))    # the CMP spec A cache ends 2026-12-12 (AS_OF 2026-12-13)
BRIDGE = (pd.Timestamp("2021-01-01"), pd.Timestamp("2026-06-30"))  # descriptive bridge arm (seen era of D-V1CP-STRESS)
BAND_R = 0.15
BLOCK_R = 10
VIX_BAR = 30.0
SPOT_AS_OF = datetime(2026, 12, 13, tzinfo=UTC)                     # = compare_build.AS_OF (Binance spot lake ends 2026-07-31)
OVERLAP_STATED = (pd.Timestamp("2021-04-01"), pd.Timestamp("2021-12-31"))  # first form (fails at 0.898: the perp's own warm-up)
OVERLAP = (pd.Timestamp("2021-05-28"), pd.Timestamp("2021-12-31"))  # perp signal first bar 2021-03-29 + WARMUP_D (disclosed)
TOL_SIGN, TOL_CORR = 0.90, 0.90                                      # stated tolerance for the spot proxy (PS-1 (b))

# ---- AUD-V1CP-VOLX
ERA_A = (pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31"))
ERA_B = (pd.Timestamp("2024-01-01"), pd.Timestamp("2026-06-30"))
HO_V = (pd.Timestamp("2026-07-01"), pd.Timestamp("2026-12-22"))
TGT = 0.10
ANN = math.sqrt(365)
BAND_V = (0.8, 1.25)

# ---- REP-V1CP-CORR17-L (IP-1 later read on the bookv1_prime producer's first-seen rows)
L_WINDOW = ("2027-01-04", "2027-06-26")
L_MIN_DAYS = 157
L_READ = datetime(2027, 7, 1, tzinfo=UTC)

FAMILY = {"D-BOOKXR-0": "data_quality", "REP-V1CP-CORR17": "BOOKV1-AUD", "AUD-V1CP-VOLX": "BOOKV1-AUD", "REP-V1CP-CORR17-L": "BOOKV1-AUD",
          "D-DDMETH-LONG": "DESKAUD", "D-FUTCOST-AR": "DESKAUD", "D-V11-PRE05-QA": "DESKAUD"}
PRIMARY = "REP-V1CP-CORR17"
SECONDARIES = ("AUD-V1CP-VOLX",)


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/bookxr" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/bookxr/)")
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
    if isinstance(x, (datetime, pd.Timestamp)):
        return x.isoformat()
    return x


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def src_sha(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode("utf-8")).hexdigest()


def file_sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gate() -> dict:
    """RB-1: refuse to run a test before premise.json exists with every check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("BOOKXR: premise.json missing (run the premise step D-BOOKXR-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        bad = [k for k, v in pr.get("checks", {}).items() if not v]
        raise SystemExit(f"BOOKXR: premise checks did not pass (RB-1): {bad}")
    return pr


def load_ref_stress() -> float:
    """D-V1CP-STRESS's published IS daily all-days r (primary v1cP)."""
    d = json.loads((R / "ideation14" / "D-V1CP-STRESS.json").read_text(encoding="utf-8"))
    return float(d["primary_v1cP"]["IS"]["daily"]["all"]["r"])


def load_ref_v11() -> float:
    """D-V11-PARAM's official V11 IS Sharpe (2005-01-04 .. 2026-06-30)."""
    d = json.loads((R / "ideation13" / "D-V11-PARAM.json").read_text(encoding="utf-8"))
    return float(d["official"]["IS"])


def norm_cdf(x: float) -> float:
    return float(0.5 * math.erfc(-x / math.sqrt(2.0)))


# ============================================================================ statistics (unit-tested)
def nw_lag(n: int) -> int:
    return int(math.floor(4 * (n / 100) ** (2 / 9)))


def nw_var_mean(u: np.ndarray, lag: int | None = None) -> float:
    """Newey-West (Bartlett) variance of the mean of u (= bookfwd.common.nw_var_mean)."""
    u = np.asarray(u, float) - np.mean(u)
    n = len(u)
    lag = nw_lag(n) if lag is None else lag
    s = float(np.dot(u, u) / n)
    for j in range(1, lag + 1):
        s += 2 * (1 - j / (lag + 1)) * float(np.dot(u[j:], u[:-j]) / n)
    return s / n


def cbb_index(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Circular block bootstrap indices of length n (= bookfwd.common.cbb_index)."""
    k = -(-n // block)
    starts = rng.integers(0, n, k)
    return ((starts[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]


def corr_hac_se(a: np.ndarray, b: np.ndarray) -> float:
    """HAC standard error of the Pearson correlation: Newey-West variance of the mean of its influence function
    psi = za zb - r (za^2 + zb^2) / 2 (za, zb standardised)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    za, zb = (a - a.mean()) / a.std(), (b - b.mean()) / b.std()
    r = float(np.mean(za * zb))
    psi = za * zb - 0.5 * r * (za**2 + zb**2)
    return math.sqrt(max(nw_var_mean(psi), 0.0))


def corr_equiv(a, b, band: float = BAND_R, block: int = BLOCK_R, reps: int = N_BOOT, seed: int = SEED) -> dict:
    """Equivalence of a daily correlation to 0 within (-band, band). r = Pearson; (i) HAC interval r +- 1.6449 SE (corr_hac_se);
    (ii) paired circular block bootstrap 5 / 95 % percentiles (block days, reps draws). Pass iff |r| < band and both 90 %
    intervals lie inside (-band, band); contradicts iff both intervals lie wholly outside on the same side. Decisive p = max(TOST
    p with the HAC SE, bootstrap p = max(P*(r* >= band), P*(r* <= -band))); analytic companion = the TOST p."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    if n < 30 or np.std(a) == 0 or np.std(b) == 0:
        return {"n": n, "r": None, "pass": False, "contra": False, "decisive_p": None, "decisive_p_analytic": None}
    r = float(np.corrcoef(a, b)[0, 1])
    se = corr_hac_se(a, b)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(reps):
        k = cbb_index(n, block, rng)
        if np.std(a[k]) > 0 and np.std(b[k]) > 0:
            d.append(np.corrcoef(a[k], b[k])[0, 1])
    d = np.asarray(d)
    hac = [r - 1.6449 * se, r + 1.6449 * se]
    boot = [float(np.percentile(d, 5)), float(np.percentile(d, 95))]
    p_tost = max(1 - norm_cdf((r + band) / se), norm_cdf((r - band) / se)) if se > 0 else 1.0
    p_boot = max(float(np.mean(d >= band)), float(np.mean(d <= -band)))
    inside = all(-band < x < band for x in hac + boot)
    above = hac[0] > band and boot[0] > band
    below = hac[1] < -band and boot[1] < -band
    fz = math.atanh(max(min(r, 0.999999), -0.999999))
    fse = 1 / math.sqrt(n - 3)
    return {"n": n, "r": r, "hac_se": se, "nw_lag": nw_lag(n), "ci90_hac": hac, "ci90_boot": boot, "boot_sd": float(np.std(d)), "reps": int(len(d)),
            "fisher90": [math.tanh(fz - 1.6449 * fse), math.tanh(fz + 1.6449 * fse)], "p_tost_hac": p_tost, "p_boot": p_boot,
            "pass": bool(abs(r) < band and inside), "contra": bool(above or below), "side": "above" if above else ("below" if below else None),
            "decisive_p": max(p_tost, p_boot), "decisive_p_analytic": p_tost}


def month_blocks(dates: pd.DatetimeIndex) -> np.ndarray:
    d = pd.DatetimeIndex(dates)
    return (d.year * 12 + d.month).to_numpy()


def vol_ratio_test(x, dates, band=BAND_V, reps: int = N_BOOT, seed: int = SEED) -> dict:
    """ratio = sd(x, ddof 1) x sqrt(365) / 10 %. 90 % interval from an iid bootstrap of calendar-month blocks (months drawn with
    replacement, as many as the segment holds, concatenated) and a HAC delta-method interval (Newey-West variance of the squared
    demeaned returns). Pass iff band[0] <= ratio <= band[1] and BOTH 90 % intervals lie inside the band (premise: the month-block
    bootstrap alone under-covers on a heavy-tailed GARCH-t stream); contradicts iff both lie wholly outside on one side. Decisive p = max(P*(ratio* <= band[0]), P*(ratio* >= band[1])); analytic companion = TOST on ln ratio
    with the HAC SE."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 60:
        return {"n": n, "ratio": None, "pass": False, "contra": False, "decisive_p": None, "decisive_p_analytic": None}
    ratio = float(np.std(x, ddof=1) * ANN / TGT)
    mb = month_blocks(dates)
    ids = np.unique(mb)
    groups = [np.flatnonzero(mb == m) for m in ids]
    rng = np.random.default_rng(seed)
    d = np.empty(reps)
    for i in range(reps):
        pick = rng.integers(0, len(groups), len(groups))
        k = np.concatenate([groups[j] for j in pick])
        d[i] = np.std(x[k], ddof=1) * ANN / TGT
    p05, p95 = float(np.percentile(d, 5)), float(np.percentile(d, 95))
    s2 = float(np.var(x, ddof=1))
    se_s2 = math.sqrt(nw_var_mean((x - x.mean()) ** 2))
    se_r = 0.5 * ratio * se_s2 / s2 if s2 > 0 else float("nan")
    se_l = se_r / ratio if ratio > 0 else float("nan")
    lr, lo, hi = math.log(ratio), math.log(band[0]), math.log(band[1])
    p_an = max(1 - norm_cdf((lr - lo) / se_l), norm_cdf((lr - hi) / se_l)) if se_l > 0 else 1.0
    p_b = max(float(np.mean(d <= band[0])), float(np.mean(d >= band[1])))
    hac = [ratio - 1.6449 * se_r, ratio + 1.6449 * se_r]
    ok = bool(band[0] <= ratio <= band[1] and band[0] <= p05 and p95 <= band[1] and band[0] <= hac[0] and hac[1] <= band[1])
    below, above = p95 < band[0] and hac[1] < band[0], p05 > band[1] and hac[0] > band[1]
    return {"n": n, "months": int(len(groups)), "ratio": ratio, "ci90_boot": [p05, p95], "hac_se": se_r, "ci90_hac": hac,
            "pass": ok, "contra": bool(below or above), "side": "below" if below else ("above" if above else None), "decisive_p": max(p_b, p_an), "decisive_p_analytic": p_an}


def std_verdict(is_pass: bool, is_contra: bool, ho_pass: bool, ho_contra: bool) -> tuple[str, str, str]:
    """STD rule: llm_in_sample supports iff it passes, contradicts iff it contradicts; clean_holdout supports iff llm_in_sample
    supports and the holdout passes, contradicts iff the holdout contradicts; overall supports iff both support, contradicts iff
    either contradicts, else inconclusive."""
    vi = "supports" if is_pass else ("contradicts" if is_contra else "inconclusive")
    vh = "supports" if (is_pass and ho_pass) else ("contradicts" if ho_contra else "inconclusive")
    ov = "supports" if (vi == "supports" and vh == "supports") else ("contradicts" if "contradicts" in (vi, vh) else "inconclusive")
    return vi, vh, ov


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
    import subprocess

    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("BOOKXR",)) -> dict:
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


def record(hid: str, segment_: str, verdict: str, metrics: dict, note: str, data: str = "", registry: dict | None = None) -> dict:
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
        row = H.record(hid, segment_, verdict, m, note=note, data=data)
    finally:
        H.registry = old
    _append("results.append", (json.dumps(row, default=float) + "\n").encode("utf-8"))
    return row
