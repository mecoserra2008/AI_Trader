"""COSTSESS shared pieces (IDEATION-11 2026-12-29k programme 5, charter v3): constants, guarded writes, session labels, the
rank statistics, the two-way (symbol x day) pigeonhole bootstrap, power helpers and the captured appends.

Ids: D-COSTSESS-0 (premise outputs), COST-SESS (primary), AUD-PEGT (secondary).

Measurement only. Inputs are read-only: COSTAUD's per-decision files (data/research/costaud/meas/full/{taker,peg,peg4h,stop})
and its derived 3 s cache (data/research/costaud/c3, outside the lake), COSTTRT's unit tables (data/research/costtrt; checked
against a rebuild), the session journal data/sessions/S2026*/{session,submitted}.json, MICRO's instruments history. No
flow_3s or lake read. Derived data go to data/research/costsess/ (guarded). Nothing is downloaded or deleted. config/,
crates/, the engine, desk loops and pinned functions are imported at most, never edited.

Principle 1: no LLM decision is evaluated (the session journal is read for its timestamps only).
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.costaud import common as CA

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "costsess"
CAP = OUT / "append"
SESS_DIR = ROOT / "data" / "sessions"
COSTAUD_OUT = ROOT / "scratchpad" / "costaud" / "out"
COSTTRT_OUT = ROOT / "scratchpad" / "costtrt" / "out"
COSTTRT_DATA = ROOT / "data" / "research" / "costtrt"
VERSION = "costsess.v1"
PROGRAMME = "COSTSESS"
SEED = 20261231
N_BOOT = 2000
MS_H = CA.MS_H
MS_D = CA.MS_D
MS_MIN = 60_000
S3 = CA.S3

DAY0, END, SPLIT = CA.DAY0, CA.END, CA.SPLIT                # COSTAUD's window [11-07, 12-29); Part A < 12-01 <= Part B

# ---- COST-SESS (IDEATION-11 section 6.7; round 6 C03)
ASIA_H = (0, 8)                                             # UTC hours [0, 8)
US_H = (13, 21)                                             # UTC hours [13, 21)
TF_CASH = ("us_cash",)
TF_OFF = ("extended", "closed_weekday", "weekend")
TF_CLOSED = ("closed_weekday", "weekend")                  # arm: closed hours only
RHO_MAT, RHO_LOW = 0.5, 0.3                                 # H-TRT-PEG's rule: rho >= 0.5 and 10th percentile > 0.3
TRAIT_LEVEL = 0.10                                          # the 10th percentile rule as a level

# ---- AUD-PEGT (section 6.13; round 6 E14)
FILL_BAR = 0.03                                             # 3 points of 15-minute fill rate
COST_BAR = 0.5                                              # bp
SYNTH_MIN = (9, 39)                                         # synthetic posting offsets (registered arms)
PAPER_MIN = 60                                              # the paper book's fill at the next 1h open (descriptive arm)
PEG_Q = 100.0                                               # COSTAUD peg4h notional (USD)

FAMILY = {"D-COSTSESS-0": "OTHER", "COST-SESS": "TRAIT", "AUD-PEGT": "execution"}
PRIMARY = "COST-SESS"
SECONDARIES = ("AUD-PEGT",)


def universe_l() -> tuple[str, ...]:
    from ai_trader.agent.trend_sleeves import UNIVERSE_L

    return tuple(UNIVERSE_L)


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/costsess" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/costsess/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


jsonable = CA.jsonable


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def gate(keys=("all_pass",)) -> dict:
    """RB-1: refuse to run a test before the premise output exists with every gating check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("COSTSESS: premise.json missing (run the premise step D-COSTSESS-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    for k in keys:
        if not pr.get(k):
            raise SystemExit(f"COSTSESS: premise check {k} did not pass (RB-1)")
    return pr


def part_of(t_ms) -> np.ndarray:
    return CA.part_of(t_ms)


# ============================================================================ sessions (unit-tested)
def crypto_session(t_ms) -> np.ndarray:
    """'asia' for UTC hours [0, 8), 'us' for [13, 21), else 'other' (decision time = the 15-minute candle close)."""
    h = (np.asarray(t_ms, np.int64) // MS_H) % 24
    return np.where((h >= ASIA_H[0]) & (h < ASIA_H[1]), "asia", np.where((h >= US_H[0]) & (h < US_H[1]), "us", "other"))


def tf_session(t_ms) -> np.ndarray:
    """costaud.premise.session_of (the comparator COSTAUD's TradFi tables were built with)."""
    from ai_trader.research.costaud.premise import session_of

    return np.asarray(session_of(np.asarray(t_ms, np.int64)), dtype=object)


def cash_off(sess: np.ndarray, off=TF_OFF) -> np.ndarray:
    s = np.asarray(sess, dtype=object)
    return np.where(np.isin(s, list(TF_CASH)), "cash", np.where(np.isin(s, list(off)), "off", "other"))


# ============================================================================ rank statistics (unit-tested)
def rank_rho(x, y) -> float:
    from scipy.stats import rankdata

    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return float("nan")
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def unit_boot(x, y, reps: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Spearman under unit (symbol) resampling with replacement; non-finite draws dropped."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    if n < 3:
        return np.array([])
    rng = np.random.default_rng(seed)
    out = np.array([rank_rho(x[k], y[k]) for k in (rng.integers(n, size=n) for _ in range(reps))])
    return out[np.isfinite(out)]


def fisher_p(rho: float, n: int, bar: float) -> dict:
    """Analytic companion (not floored): Fisher z with the Fieller-Hartley-Pearson SE for Spearman, sqrt(1.06 / (n - 3)).
    p_gt = one-sided p of rho > bar; p_lt = one-sided p of rho < bar; 90 % two-sided band."""
    from scipy.stats import norm

    if rho is None or not np.isfinite(rho) or n < 5:
        return {"se_z": None, "p_gt": None, "p_lt": None, "lb90": None, "ub90": None}
    r = min(max(rho, -0.999999), 0.999999)
    se = math.sqrt(1.06 / (n - 3))
    z = (math.atanh(r) - math.atanh(bar)) / se
    return {"se_z": se, "p_gt": float(norm.sf(z)), "p_lt": float(norm.cdf(z)),
            "lb90": float(math.tanh(math.atanh(r) - 1.6448536269514722 * se)),
            "ub90": float(math.tanh(math.atanh(r) + 1.6448536269514722 * se))}


def trait_part(xa, xb, reps: int = N_BOOT, seed: int = SEED) -> dict:
    """One part of the COST-SESS rule on per-unit values in session 1 (xa) and session 2 (xb): Spearman, the unit-bootstrap
    10th / 5th / 95th percentiles and the floored bootstrap p of rho* <= 0.3; the Fisher companion. pass = rho >= 0.5 and
    p10 > 0.3; contra = p95 < 0.3."""
    xa, xb = np.asarray(xa, float), np.asarray(xb, float)
    ok = np.isfinite(xa) & np.isfinite(xb)
    xa, xb = xa[ok], xb[ok]
    n = len(xa)
    rho = rank_rho(xa, xb)
    d = unit_boot(xa, xb, reps, seed)
    if not np.isfinite(rho) or len(d) == 0:
        return {"n": int(n), "rho": None, "p10": None, "p5": None, "p95": None, "p_le03": None, "pass": False, "contra": False,
                "fisher": fisher_p(float("nan"), n, RHO_LOW)}
    p10, p5, p95 = (float(np.quantile(d, q)) for q in (0.10, 0.05, 0.95))
    p_le = float((1 + (d <= RHO_LOW).sum()) / (1 + len(d)))
    return {"n": int(n), "rho": float(rho), "p10": p10, "p5": p5, "p95": p95, "p_le03": p_le, "reps": int(len(d)),
            "pass": bool(rho >= RHO_MAT and p10 > RHO_LOW), "contra": bool(p95 < RHO_LOW), "fisher": fisher_p(rho, n, RHO_LOW)}


# ============================================================================ two-way (symbol x day) inference (unit-tested)
def sum_matrix(y, g1, g2) -> tuple[np.ndarray, np.ndarray, list, list]:
    """(S, N, keys1, keys2): G1 x G2 sums and counts of finite y."""
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    y, g1, g2 = y[ok], np.asarray(g1)[ok], np.asarray(g2)[ok]
    k1, i1 = np.unique(g1, return_inverse=True)
    k2, i2 = np.unique(g2, return_inverse=True)
    S = np.zeros((len(k1), len(k2)))
    N = np.zeros((len(k1), len(k2)))
    np.add.at(S, (i1, i2), y)
    np.add.at(N, (i1, i2), 1.0)
    return S, N, list(k1), list(k2)


def pigeonhole_draws(S: np.ndarray, N: np.ndarray, reps: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Two-way (pigeonhole) bootstrap of a ratio mean: rows and columns resampled independently with replacement, each cell
    weighted by (row multiplicity x column multiplicity) (Owen 2007; McCullagh 2000)."""
    rng = np.random.default_rng(seed)
    G1, G2 = S.shape
    out = np.empty(reps)
    for b in range(reps):
        a = np.bincount(rng.integers(G1, size=G1), minlength=G1).astype(float)
        c = np.bincount(rng.integers(G2, size=G2), minlength=G2).astype(float)
        den = a @ N @ c
        out[b] = (a @ S @ c) / den if den > 0 else np.nan
    return out[np.isfinite(out)]


def mean_vs_bar(y, sym, day, bar: float, reps: int = N_BOOT, seed: int = SEED) -> dict:
    """Mean of paired differences y against a bar: pigeonhole bootstrap p of mean > bar ((1 + #draws <= bar) / (B + 1)) and of
    mean < bar ((1 + #draws >= bar) / (B + 1)), 5th / 95th percentiles; analytic companion: Cameron-Gelbach-Miller two-way
    clustered SE (costaud.common.cluster2_mean), t(min(G) - 1)."""
    from scipy.stats import t as tdist

    S, N, _, _ = sum_matrix(y, sym, day)
    if N.sum() < 5:
        return {"n": int(N.sum()), "mean": None, "p_gt": None, "p_lt": None, "pass": False, "contra": False}
    m = float(S.sum() / N.sum())
    d = pigeonhole_draws(S, N, reps, seed)
    c = CA.cluster2_mean(y, sym, day)
    out = {"n": int(N.sum()), "G_sym": int(S.shape[0]), "G_day": int(S.shape[1]), "mean": m, "bar": bar,
           "lb95": float(np.percentile(d, 5)), "ub95": float(np.percentile(d, 95)), "boot_sd": float(np.std(d, ddof=1)),
           "p_gt": float((1 + (d <= bar).sum()) / (1 + len(d))), "p_lt": float((1 + (d >= bar).sum()) / (1 + len(d))),
           "se_cgm": c.get("se"), "df": c.get("df")}
    if c.get("se"):
        t = (m - bar) / c["se"]
        out["p_gt_analytic"] = float(tdist.sf(t, c["df"]))
        out["p_lt_analytic"] = float(tdist.cdf(t, c["df"]))
        out["p_ne0_analytic"] = float(2 * tdist.sf(abs(m / c["se"]), c["df"]))
    else:
        out["p_gt_analytic"] = out["p_lt_analytic"] = out["p_ne0_analytic"] = None
    out["pass"] = bool(out["p_gt"] < 0.05)
    out["contra"] = bool(out["p_lt"] < 0.05)
    return out


def holm(p: dict) -> dict:
    return CA.holm(p)


def sidak(p, n: int):
    return CA.sidak(p, n)


# ============================================================================ power (premise statements)
def power_trait(rho: float, n: int, rho_mat: float = RHO_MAT, rho_low: float = RHO_LOW, level: float = TRAIT_LEVEL) -> float:
    """P(rho_hat >= rho_mat and the one-sided (1 - level) lower bound > rho_low), atanh(rho_hat) ~ N(atanh(rho), SE_FHP)."""
    from scipy.stats import norm

    if n < 6:
        return float("nan")
    se = math.sqrt(1.06 / (n - 3))
    cut = max(math.atanh(rho_mat), math.atanh(rho_low) + norm.isf(level) * se)
    return float(norm.sf((cut - math.atanh(rho)) / se))


def power_bar(true: float, se: float, bar: float, alpha: float = 0.05) -> float:
    """P(one-sided test of mean > bar rejects) with mean_hat ~ N(true, se)."""
    from scipy.stats import norm

    if not se or se <= 0:
        return float("nan")
    return float(norm.sf(norm.isf(alpha) - (true - bar) / se))


# ============================================================================ origin's registry (record() patch) and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import subprocess

    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("COSTSESS",)) -> dict:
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
    if b_md.count(b"\n## ") + b_md.startswith(b"## ") != 1 or b_ix.count(b"\n") != 1:
        raise RuntimeError("diary capture picked up another writer's bytes; stop and rebuild by hand")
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
