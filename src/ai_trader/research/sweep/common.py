"""SWEEP shared pieces (IDEATION-12 2026-12-30a programme 1, charter v3): constants, guarded writes, the sweep flag, pre-posting
event counts, trait / odds-ratio / rate-ratio / forecast estimators and the captured appends to the shared files.

Ids: D-SWEEP-0 (premise outputs), TRT-SWEEP-SHARE (primary), MEC-SWEEP-LIQ, MEC-AS1-CLUSTER, OSA-SWEEP-OWN, MEC-SWEEP-D3,
MON-SWEEP-TAKE (+ IP-1 later reads registered with the block when the premise's power is below 0.5).

Measurement only, on stored tables (no new flow pass). Inputs are read-only: EXECCOST's peg tables (data/research/execcost:
peg_flags, pegx, events_peg_symbols, res.json), COSTAUD's taker measurement files (data/research/costaud/meas/full/taker),
LIQCOST's cluster minutes and prints (data/research/liqcost: clusters, liq_prints), XVBASIS's replayed D3 states
(data/research/xvbasis/d3_states.parquet) and the IDEATION-12 exact checks (data/research/ideation12: D-SWEEP-RULE,
D-LIQ-COV-PEG). RB-1 rebuilds read LIQGATE's flow_1m slim cache and the live gate's 1m cache (data/live/gates_cache) with
lake liquidations through the parents' own readers. Derived data go to data/research/sweep/ (guarded). Nothing is
downloaded or deleted. config/, crates/, the lake, the archive, desk loops, the engine and pinned / frozen functions
(execcost, lateread2, janrep) are imported at most, never edited.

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
OUT = ROOT / "data" / "research" / "sweep"
CAP = OUT / "append"
EX = ROOT / "data" / "research" / "execcost"
LQ = ROOT / "data" / "research" / "liqcost"
XVB = ROOT / "data" / "research" / "xvbasis"
CA = ROOT / "data" / "research" / "costaud"
TAKER = CA / "meas" / "full" / "taker"
I12 = ROOT / "data" / "research" / "ideation12"
VERSION = "sweep.v1"
PROGRAMME = "SWEEP"
SEED = 20261240
N_BOOT = 2000
S3 = 3_000
MIN = 60_000
H1 = 3_600_000
DAY = 86_400_000

CUT = datetime(2026, 7, 1, tzinfo=UTC)                     # research.knowledge_cutoff (every sample is after it)
START = datetime(2026, 11, 7, tzinfo=UTC)                  # COSTAUD's DAY0 = grid index 0 of f / i / events g
PART_B = datetime(2026, 12, 3, tzinfo=UTC)                 # H-AS1's split (peg_flags.part): A < 2026-12-03 <= B
END = datetime(2026, 12, 29, tzinfo=UTC)

# ---- the sweep flag (every id): an AS1 event at the fill candle f whose OFI sign runs against the peg's side
PRE_LO, PRE_HI = 100, 1                                    # MEC-AS1-CLUSTER: candles i - 100 .. i - 1 (5 minutes before posting)
LAST30 = 10                                                # arm: candles i - 9 .. i (the 30 s ending at posting)

# ---- TRT-SWEEP-SHARE (IDEATION-12 section 6.4; COSTTRT's trait rule)
MIN_FILLS = 30                                             # fills per part and symbol
RHO_BAR, LOW_BAR, LEVEL_TRAIT = 0.5, 0.3, 0.10             # rho >= 0.5 and the lower 10 % bound > 0.3
PARTIAL_BAR = 0.3                                          # partial Spearman given Part A cost level and tier >= 0.3, lower 10 % bound > 0
FLAG_SPREAD = 0.10                                         # MON-SWEEP-TAKE flag arm: Part A share >= tier share + 10 points

# ---- MEC-SWEEP-LIQ (section 6.5)
H0_LIQ, MAT_LIQ = -0.3, -1.0                               # bp
LIQ_AFTER = 60                                             # arm: R-FLOW-2's 60 minutes after a cluster minute
LIQ_START = datetime(2026, 11, 8, tzinfo=UTC)              # LIQCOST's window [LIQ_START, LIQ_END)
LIQ_END = datetime(2026, 12, 29, tzinfo=UTC)

# ---- MEC-AS1-CLUSTER (section 6.9)
H0_OR, MAT_OR = 1.1, 1.5

# ---- OSA-SWEEP-OWN (section 6.12)
TRAIL = 3                                                  # calendar days d - 3 .. d - 1 inside the target's part
TRAIL_ARMS = (1, 7)
MIN_DAY_FILLS = 10                                         # target symbol-day fills
MIN_TRAIL_FILLS = 10                                       # fills in the trailing window
H0_MAE, MAT_MAE = 1.0, 0.8

# ---- MEC-SWEEP-D3 (section 6.14)
H0_RR, MAT_RR = 1.05, 1.3
D3_START = datetime(2026, 11, 20, tzinfo=UTC)              # XVBASIS's first scored minute
D3_END = datetime(2026, 12, 29, tzinfo=UTC)
D3_SPLIT = datetime(2026, 12, 15, tzinfo=UTC)              # MEC-SWEEP-D3's own split (premise counts: H-AS1's Part A holds 3 D3-valid peg days)
PROXY_BACK = 420                                           # gates.build: proxy entry iff a >= 3-print minute in [m - 420, m)

# ---- MON-SWEEP-TAKE (section 6.17)
H0_TAKE, MAT_TAKE = 0.0, 0.2                               # bp saving per decision on switched symbols
MIN_RULE_DEC = 200                                         # Part A decision-sides per symbol for the rule (COSTTRT's MIN_PEG)
TAKE_MIN_SWITCH, TAKE_MIN_POWER = 3, 0.5                   # run gate (premise): >= 3 switched symbols and Part B power >= 0.5 at 0.5 bp

FAMILY = {"D-SWEEP-0": "OTHER", "TRT-SWEEP-SHARE": "TRAIT", "MEC-SWEEP-LIQ": "adverse_selection", "MEC-AS1-CLUSTER": "adverse_selection",
          "OSA-SWEEP-OWN": "adverse_selection", "MEC-SWEEP-D3": "adverse_selection", "MON-SWEEP-TAKE": "execution"}
PRIMARY = "TRT-SWEEP-SHARE"
SECONDARIES = ("MEC-SWEEP-LIQ", "MEC-AS1-CLUSTER", "OSA-SWEEP-OWN", "MEC-SWEEP-D3", "MON-SWEEP-TAKE")
TIER_NAMES = ("liquid", "mid", "illiquid")


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


DAY0_MS = ms(START)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/sweep" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/sweep/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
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


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def gate(keys=("all_pass",)) -> dict:
    """RB-1: refuse to run a test before the premise output exists with every gating check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("SWEEP: premise.json missing (run the premise step D-SWEEP-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    for k in keys:
        if not pr.get(k):
            raise SystemExit(f"SWEEP: premise check {k} did not pass (RB-1)")
    return pr


# ============================================================================ flags (unit-tested)
def count_in(g: np.ndarray, lo, hi) -> np.ndarray:
    """Number of sorted indices g inside [lo, hi] (inclusive), vectorised over lo / hi."""
    return np.searchsorted(g, np.asarray(hi), "right") - np.searchsorted(g, np.asarray(lo), "left")


def sweep_flag(ev_g: np.ndarray, ev_s: np.ndarray, side: np.ndarray, f: np.ndarray) -> np.ndarray:
    """The SWEEP FLAG of a peg row: filled (f >= 0) and the fill candle f is itself an AS1 event against the side (a buy peg
    rests on the bid, so selling flow, sign -1, is adverse; the reverse for a sell peg). ev_g sorted with signs ev_s."""
    gp, gn = ev_g[ev_s > 0], ev_g[ev_s < 0]
    f, side = np.asarray(f, np.int64), np.asarray(side)
    filled = f >= 0
    fc = np.where(filled, f, -10)
    pos, neg = count_in(gp, fc, fc) > 0, count_in(gn, fc, fc) > 0
    return filled & np.where(side > 0, neg, pos)


def count_side(ev_g: np.ndarray, ev_s: np.ndarray, side: np.ndarray, i: np.ndarray, lo: int, hi: int, adverse: bool = True) -> np.ndarray:
    """Per row: the number of AS1 events in candles [i - lo, i - hi] whose sign runs against (adverse=True) or with the side."""
    gp, gn = ev_g[ev_s > 0], ev_g[ev_s < 0]
    i, side = np.asarray(i, np.int64), np.asarray(side)
    a, b = i - lo, i - hi
    npos, nneg = count_in(gp, a, b), count_in(gn, a, b)
    if adverse:
        return np.where(side > 0, nneg, npos)
    return np.where(side > 0, npos, nneg)


def fill_minute(f: np.ndarray) -> np.ndarray:
    """Epoch minute of the fill candle f (grid index from START); -1 where unfilled."""
    f = np.asarray(f, np.int64)
    return np.where(f >= 0, (DAY0_MS + S3 * f) // MIN, -1)


def in_sorted(x: np.ndarray, sorted_set: np.ndarray) -> np.ndarray:
    """Membership of x in a sorted int array."""
    if len(sorted_set) == 0:
        return np.zeros(len(x), bool)
    j = np.searchsorted(sorted_set, x)
    jc = np.minimum(j, len(sorted_set) - 1)
    return (j < len(sorted_set)) & (sorted_set[jc] == x)


def after_window(x: np.ndarray, sorted_set: np.ndarray, w: int) -> np.ndarray:
    """True where some element c of sorted_set has c < x <= c + w (x strictly after a set minute, within w)."""
    if len(sorted_set) == 0:
        return np.zeros(len(x), bool)
    x = np.asarray(x, np.int64)
    return (np.searchsorted(sorted_set, x - 1, "right") - np.searchsorted(sorted_set, x - w, "left")) > 0


def recent_capable(cap_sorted: np.ndarray, grid: np.ndarray, back: int = PROXY_BACK) -> np.ndarray:
    """Per grid minute m: some >= 3-print minute in [m - back, m) (gates.build's proxy-entry condition)."""
    if len(cap_sorted) == 0:
        return np.zeros(len(grid), bool)
    return (np.searchsorted(cap_sorted, grid, "left") - np.searchsorted(cap_sorted, grid - back, "left")) > 0


# ============================================================================ trait (unit-tested)
def _rank(x):
    from scipy.stats import rankdata

    return rankdata(np.asarray(x, float))


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    k = np.isfinite(a) & np.isfinite(b)
    if k.sum() < 5:
        return float("nan")
    ra, rb = _rank(a[k]), _rank(b[k])
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def partial_spearman(a, b, cost, tier) -> float:
    """Spearman of a and b with the ranks residualised on [1, rank(cost), tier dummies] (OLS)."""
    a, b, cost, tier = (np.asarray(v) for v in (a, b, cost, tier))
    k = np.isfinite(a.astype(float)) & np.isfinite(b.astype(float)) & np.isfinite(cost.astype(float))
    if k.sum() < 8:
        return float("nan")
    ra, rb, rc = _rank(a[k]), _rank(b[k]), _rank(cost[k])
    t = tier[k]
    levels = sorted(set(t.tolist()))
    Z = np.column_stack([np.ones(len(ra)), rc] + [(t == v).astype(float) for v in levels[1:]])
    ea = ra - Z @ np.linalg.lstsq(Z, ra, rcond=None)[0]
    eb = rb - Z @ np.linalg.lstsq(Z, rb, rcond=None)[0]
    if ea.std() < 1e-12 or eb.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ea, eb)[0, 1])


def boot_summary(draws, bar: float) -> dict:
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return {"n_draws": 0, "p_le_bar": None, "p05": None, "p10": None, "p95": None}
    return {"n_draws": int(len(d)), "bar": bar, "p_le_bar": float((1 + np.sum(d <= bar)) / (1 + len(d))), "p_ge_bar": float((1 + np.sum(d >= bar)) / (1 + len(d))),
            "p05": float(np.percentile(d, 5)), "p10": float(np.percentile(d, 10)), "p95": float(np.percentile(d, 95)), "sd": float(np.std(d, ddof=1)) if len(d) > 1 else None}


def fisher_p_le(r: float, bar: float, n: int, k: int = 0) -> float | None:
    """Analytic companion: P(rho <= bar) one-sided, Fisher z with the Spearman SE 1.06 / sqrt(n - 3 - k)."""
    from scipy.stats import norm

    if r is None or not np.isfinite(r) or n - 3 - k < 1:
        return None
    se = 1.06 / math.sqrt(n - 3 - k)
    z = math.atanh(max(min(r, 0.999999), -0.999999))
    return float(norm.sf((z - math.atanh(bar)) / se))


def trait_test(shA, shB, costA, tierA, SA, NA, SB, NB, CsA, CnA, reps: int = N_BOOT, seed: int = SEED) -> dict:
    """TRT-SWEEP-SHARE's statistic on U units (symbols): rho = Spearman(shA, shB); partial = partial_spearman(shA, shB | costA,
    tierA). Unit bootstrap (units resampled) and day bootstrap (days resampled within each part: SA / NA = U x D_A sweep and
    fill counts, SB / NB for Part B, CsA / CnA = Part A cost sums and counts; shares and costs recomputed per draw). Decisive p
    per statistic = max(p_unit, p_day) of the draws <= its bar (rho 0.3, partial 0); 5th / 10th / 95th percentiles; Fisher
    companions. Permutation p of rho (Part B shares permuted)."""
    shA, shB, costA, tierA = (np.asarray(v) for v in (shA, shB, costA, tierA))
    U = len(shA)
    rho = spearman(shA, shB)
    par = partial_spearman(shA, shB, costA, tierA)
    rng = np.random.default_rng(seed)
    ru, pu = np.empty(reps), np.empty(reps)
    for b in range(reps):
        k = rng.integers(0, U, U)
        ru[b] = spearman(shA[k], shB[k])
        pu[b] = partial_spearman(shA[k], shB[k], costA[k], tierA[k])
    rd, pd = np.empty(reps), np.empty(reps)
    DA, DB = SA.shape[1], SB.shape[1]
    for b in range(reps):
        mA = np.bincount(rng.integers(DA, size=DA), minlength=DA).astype(float)
        mB = np.bincount(rng.integers(DB, size=DB), minlength=DB).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            a, bb, c = (SA @ mA) / (NA @ mA), (SB @ mB) / (NB @ mB), (CsA @ mA) / (CnA @ mA)
        rd[b] = spearman(a, bb)
        pd[b] = partial_spearman(a, bb, c, tierA)
    ra_, rb_ = _rank(shA), _rank(shB)
    ea, eb = (ra_ - ra_.mean()) / ra_.std(), (rb_ - rb_.mean()) / rb_.std()
    perm = np.array([float(np.mean(ea * eb[rng.permutation(U)])) for _ in range(reps)])
    out = {"n": U, "rho": rho, "partial": par,
           "rho_unit": boot_summary(ru, LOW_BAR), "rho_day": boot_summary(rd, LOW_BAR),
           "partial_unit": boot_summary(pu, 0.0), "partial_day": boot_summary(pd, 0.0),
           "p_perm": float((1 + np.sum(perm >= rho)) / (1 + reps)) if np.isfinite(rho) else None,
           "rho_fisher_p_le_bar": fisher_p_le(rho, LOW_BAR, U), "partial_fisher_p_le_0": fisher_p_le(par, 0.0, U, 1 + len(set(tierA.tolist())) - 1)}
    for s in ("rho", "partial"):
        ps = [out[f"{s}_unit"]["p_le_bar"], out[f"{s}_day"]["p_le_bar"]]
        out[f"{s}_p_decisive"] = max(ps) if all(p is not None for p in ps) else None
    # contradiction: every bootstrap's 95th percentile below the material bar (rho 0.3; partial 0.3)
    pp_hi = [np.percentile(x[np.isfinite(x)], 95) if np.isfinite(x).any() else np.nan for x in (pu, pd)]
    out["partial_unit"]["p95"], out["partial_day"]["p95"] = float(pp_hi[0]), float(pp_hi[1])
    out["rho_contra"] = all(out[f"rho_{w}"]["p95"] is not None and out[f"rho_{w}"]["p95"] < LOW_BAR for w in ("unit", "day"))
    out["partial_contra"] = all(np.isfinite(h) and h < PARTIAL_BAR for h in pp_hi)
    return out


def trait_verdict(t: dict, holm_fn=None) -> dict:
    """Primary rule: Holm over {rho, partial} decisive p at level 0.10 (the lower 10 % bounds); supports iff rho >= 0.5 and
    partial >= 0.3 and both Holm-adjusted p < 0.10; contradicts iff rho or partial contradicts (every bootstrap's 95th
    percentile below 0.3); else inconclusive."""
    hf = holm_fn or holm
    h = hf({"rho": t["rho_p_decisive"], "partial": t["partial_p_decisive"]})
    ok_r = t["rho"] is not None and np.isfinite(t["rho"]) and t["rho"] >= RHO_BAR and h["rho"] is not None and h["rho"] < LEVEL_TRAIT
    ok_p = t["partial"] is not None and np.isfinite(t["partial"]) and t["partial"] >= PARTIAL_BAR and h["partial"] is not None and h["partial"] < LEVEL_TRAIT
    contra = bool(t["rho_contra"] or t["partial_contra"])
    v = "supports" if (ok_r and ok_p) else "contradicts" if contra else "inconclusive"
    ps = [t["rho_p_decisive"], t["partial_p_decisive"]]
    return {"verdict": v, "holm": h, "rho_ok": bool(ok_r), "partial_ok": bool(ok_p), "contra": contra, "pass_": bool(ok_r and ok_p),
            "decisive_p": max(h.values()) if all(x is not None for x in h.values()) else None,
            "decisive_p_iut": max(ps) if all(p is not None for p in ps) else None}


def mae_ratio_units(xa, xb, ref, reps: int = N_BOOT, seed: int = SEED) -> dict:
    """COSTTRT's forecast arm: MAE(x_B vs x_A) / MAE(x_B vs ref); unit bootstrap of the ratio."""
    xa, xb, ref = (np.asarray(v, float) for v in (xa, xb, ref))
    k = np.isfinite(xa) & np.isfinite(xb) & np.isfinite(ref)
    xa, xb, ref = xa[k], xb[k], ref[k]
    n = len(xa)
    if n < 3:
        return {"n": int(n), "ratio": None}
    e1, e0 = np.abs(xb - xa), np.abs(xb - ref)
    r = float(e1.mean() / e0.mean()) if e0.mean() > 0 else float("nan")
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(reps):
        j = rng.integers(0, n, n)
        if e0[j].mean() > 0:
            d.append(e1[j].mean() / e0[j].mean())
    d = np.asarray(d)
    return {"n": int(n), "ratio": r, "p_ge_1": float((1 + np.sum(d >= 1)) / (1 + len(d))), "p05": float(np.percentile(d, 5)), "p95": float(np.percentile(d, 95))}


# ============================================================================ odds / rate ratios (unit-tested)
def mh_or(a, b, c, d) -> dict:
    """Mantel-Haenszel odds ratio over strata (a exposed cases, b exposed non-cases, c unexposed cases, d unexposed
    non-cases) with the Robins-Breslow-Greenland variance of ln OR. Strata without both exposure groups drop out."""
    a, b, c, d = (np.asarray(x, float) for x in (a, b, c, d))
    n = a + b + c + d
    k = ((a + b) > 0) & ((c + d) > 0) & (n > 0)
    a, b, c, d, n = a[k], b[k], c[k], d[k], n[k]
    R, S = a * d / n, b * c / n
    sR, sS = R.sum(), S.sum()
    if sR <= 0 or sS <= 0:
        return {"or": None, "se_ln": None, "strata": int(k.sum())}
    P, Q = (a + d) / n, (b + c) / n
    var = (P * R).sum() / (2 * sR**2) + ((P * S).sum() + (Q * R).sum()) / (2 * sR * sS) + (Q * S).sum() / (2 * sS**2)
    return {"or": float(sR / sS), "se_ln": float(math.sqrt(var)), "strata": int(k.sum())}


def cl_or(a, n1, n0, m, iters: int = 50) -> dict:
    """Conditional logit (conditional maximum likelihood) odds ratio of a binary exposure with strata: per stratum, a exposed
    cases among m cases, n1 exposed and n0 unexposed units; a | m ~ Fisher noncentral hypergeometric(psi). Newton on
    ln psi; SE from the conditional information. Strata with a degenerate support drop out."""
    from scipy.special import gammaln

    a, n1, n0, m = (np.asarray(x, np.int64) for x in (a, n1, n0, m))
    lo, hi = np.maximum(0, m - n0), np.minimum(n1, m)
    k = hi > lo
    a, n1, n0, m, lo, hi = a[k], n1[k], n0[k], m[k], lo[k], hi[k]
    if len(a) == 0:
        return {"or": None, "se_ln": None, "strata": 0}
    sz = hi - lo + 1
    st = np.repeat(np.arange(len(a)), sz)
    off = np.cumsum(sz) - sz
    x = lo[st] + (np.arange(sz.sum()) - off[st])
    lw = (gammaln(n1[st] + 1) - gammaln(x + 1) - gammaln(n1[st] - x + 1)
          + gammaln(n0[st] + 1) - gammaln(m[st] - x + 1) - gammaln(n0[st] - m[st] + x + 1))
    starts = off
    beta = 0.0
    obs = a.sum()
    info = None
    for _ in range(iters):
        w = lw + beta * x
        mx = np.maximum.reduceat(w, starts)
        e = np.exp(w - mx[st])
        z = np.add.reduceat(e, starts)
        ex = np.add.reduceat(e * x, starts) / z
        ex2 = np.add.reduceat(e * x * x, starts) / z
        info = float(np.sum(ex2 - ex**2))
        score = float(obs - ex.sum())
        if info <= 0:
            break
        step = score / info
        beta += max(min(step, 2.0), -2.0)
        if abs(step) < 1e-10:
            break
    return {"or": float(math.exp(beta)), "se_ln": float(1 / math.sqrt(info)) if info and info > 0 else None, "strata": int(len(a))}


def draw_test(point, draws, h0: float, mat: float, up: bool, se_ln: float | None = None, log_scale: bool = True) -> dict:
    """One part of a ratio claim from bootstrap draws. up: claim point >= mat > h0 (p_h0 = share of draws <= h0, p_mat = share
    >= mat); down: claim point <= mat < h0 (p_h0 = share >= h0, p_mat = share <= mat); floors (1 + k) / (B + 1). pass = p_h0 <
    0.05 and the point on the claim side of mat; contra = p_mat < 0.05. Analytic companions from se_ln on the log scale (or
    on the natural scale with log_scale False)."""
    from scipy.stats import norm

    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    if point is None or not np.isfinite(point) or len(d) == 0:
        return {"point": point, "pass": False, "contra": False, "p_h0": None, "p_mat": None, "n_draws": int(len(d))}
    B = len(d)
    if up:
        p0, p1 = (1 + np.sum(d <= h0)) / (B + 1), (1 + np.sum(d >= mat)) / (B + 1)
        ok = point >= mat
    else:
        p0, p1 = (1 + np.sum(d >= h0)) / (B + 1), (1 + np.sum(d <= mat)) / (B + 1)
        ok = point <= mat
    pa0 = pa1 = None
    if se_ln and se_ln > 0 and (not log_scale or point > 0):
        f = (lambda v: math.log(v)) if log_scale else (lambda v: v)
        z0, z1 = (f(point) - f(h0)) / se_ln, (f(point) - f(mat)) / se_ln
        pa0, pa1 = (float(norm.sf(z0)), float(norm.cdf(z1))) if up else (float(norm.cdf(z0)), float(norm.sf(z1)))
    return {"point": float(point), "lb95": float(np.percentile(d, 5)), "ub95": float(np.percentile(d, 95)), "boot_sd": float(np.std(d, ddof=1)) if B > 1 else None,
            "h0": h0, "material": mat, "p_h0": float(p0), "p_mat": float(p1), "p_h0_analytic": pa0, "p_mat_analytic": pa1, "se_analytic": se_ln,
            "n_draws": int(B), "pass": bool(p0 < 0.05 and ok), "contra": bool(p1 < 0.05)}


def boot_or_strata(a, b, c, d, reps: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Cluster bootstrap of the MH odds ratio when strata are the clusters (strata resampled with replacement)."""
    a, b, c, d = (np.asarray(x, float) for x in (a, b, c, d))
    n = a + b + c + d
    k = ((a + b) > 0) & ((c + d) > 0) & (n > 0)
    R, S = (a * d / np.where(n > 0, n, 1))[k], (b * c / np.where(n > 0, n, 1))[k]
    G = len(R)
    if G == 0:
        return np.full(reps, np.nan)
    rng = np.random.default_rng(seed)
    out = np.empty(reps)
    for s in range(0, reps, 250):
        q = min(250, reps - s)
        idx = rng.integers(0, G, size=(q, G))
        with np.errstate(divide="ignore", invalid="ignore"):
            out[s:s + q] = R[idx].sum(axis=1) / S[idx].sum(axis=1)
    return out


def mh_rr_cells(a, n1, c, n0) -> float:
    """Mantel-Haenszel risk ratio over strata: a cases among n1 exposed, c among n0 unexposed."""
    a, n1, c, n0 = (np.asarray(x, float) for x in (a, n1, c, n0))
    T = n1 + n0
    k = (n1 > 0) & (n0 > 0)
    R, S = (a * n0 / np.where(T > 0, T, 1))[k].sum(), (c * n1 / np.where(T > 0, T, 1))[k].sum()
    return float(R / S) if R > 0 and S > 0 else float("nan")


def boot_rr_daymatrix(A, N1, Cc, N0, reps: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Day-cluster bootstrap of the MH risk ratio over unit strata: A / N1 / Cc / N0 are U x D matrices of the cell counts per
    unit (stratum) and day (cluster); a draw resamples days and aggregates each unit's cells with the day multiplicities."""
    rng = np.random.default_rng(seed)
    D = A.shape[1]
    out = np.empty(reps)
    for b in range(reps):
        m = np.bincount(rng.integers(D, size=D), minlength=D).astype(float)
        out[b] = mh_rr_cells(A @ m, N1 @ m, Cc @ m, N0 @ m)
    return out


def boot_rr_cells(a, n1, c, n0, strata, reps: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Cluster bootstrap of the MH risk ratio with cluster cells (each cluster belongs to one stratum): clusters resampled,
    cells summed per stratum, MH over strata."""
    a, n1, c, n0 = (np.asarray(x, float) for x in (a, n1, c, n0))
    s = np.asarray(strata)
    u, inv = np.unique(s, return_inverse=True)
    G = len(a)
    rng = np.random.default_rng(seed)
    out = np.empty(reps)
    for b in range(reps):
        w = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
        out[b] = mh_rr_cells(*(np.bincount(inv, weights=x * w, minlength=len(u)) for x in (a, n1, c, n0)))
    return out


# ============================================================================ forecasts (unit-tested)
def trailing_share(days: np.ndarray, s: np.ndarray, n: np.ndarray, k: int, lo_day: int) -> tuple[np.ndarray, np.ndarray]:
    """For one symbol's sorted day series (epoch days, sweeps s, fills n): per day d the pooled share over calendar days
    [max(d - k, lo_day), d - 1] and the fill count in that window (NaN share when no fill)."""
    days, s, n = (np.asarray(v) for v in (days, s, n))
    cs, cn = np.r_[0, np.cumsum(s)], np.r_[0, np.cumsum(n)]
    a = np.searchsorted(days, np.maximum(days - k, lo_day), "left")
    b = np.searchsorted(days, days, "left")
    ss, nn = cs[b] - cs[a], cn[b] - cn[a]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(nn > 0, ss / np.where(nn > 0, nn, 1), np.nan), nn


def mae_ratio_days(e1, e0, day, reps: int = N_BOOT, seed: int = SEED) -> tuple[float, np.ndarray, dict]:
    """MAE ratio sum|e1| / sum|e0| with a day-cluster bootstrap (target days resampled) and the delta-method day-cluster SE
    of the ratio (natural scale) plus a Diebold-Mariano t on the daily mean loss differential."""
    e1, e0, day = np.abs(np.asarray(e1, float)), np.abs(np.asarray(e0, float)), np.asarray(day)
    u, inv = np.unique(day, return_inverse=True)
    E1, E0, Nd = (np.bincount(inv, weights=w, minlength=len(u)) for w in (e1, e0, np.ones(len(e1))))
    r = float(E1.sum() / E0.sum()) if E0.sum() > 0 else float("nan")
    rng = np.random.default_rng(seed)
    D = len(u)
    d = np.empty(reps)
    for b in range(reps):
        m = np.bincount(rng.integers(D, size=D), minlength=D).astype(float)
        d[b] = (E1 @ m) / (E0 @ m) if (E0 @ m) > 0 else np.nan
    psi = (E1 - r * E0) / E0.sum()
    se = float(math.sqrt(D / max(D - 1, 1) * psi @ psi)) if D > 1 else None
    dd = (E1 - E0) / Nd
    dm_t = float(dd.mean() / (dd.std(ddof=1) / math.sqrt(D))) if D > 2 and dd.std(ddof=1) > 0 else None
    return r, d, {"days": int(D), "n": int(len(e1)), "se_delta": se, "dm_t": dm_t, "mae_own": float(e1.mean()) if len(e1) else None,
                  "mae_ref": float(e0.mean()) if len(e0) else None}


# ============================================================================ inference re-exports (imported, not edited)
def within_parts(y, adv, g):
    from ai_trader.research.execcost.common import within_parts as _w

    return _w(y, adv, g)


def test_lower(sums, counts, h0: float, material: float, seed: int = SEED) -> dict:
    from ai_trader.research.execcost.common import test_lower as _t

    return _t(sums, counts, h0, material, seed=seed)


def test_upper(sums, counts, h0: float, material: float, seed: int = SEED) -> dict:
    from ai_trader.research.execcost.common import test_upper as _t

    return _t(sums, counts, h0, material, seed=seed)


def holm(p: dict) -> dict:
    from ai_trader.research.v1ccost.common import holm as _h

    return _h(p)


def sidak(p, n: int):
    from ai_trader.research.v1ccost.common import sidak as _s

    return _s(p, n)


def overall(parts: dict) -> tuple[str, dict]:
    """Supports iff both parts pass; contradicts iff either part contradicts; else inconclusive."""
    seg = {k: ("supports" if v.get("pass") else "contradicts" if v.get("contra") else "inconclusive") for k, v in parts.items()}
    if seg and all(v == "supports" for v in seg.values()):
        return "supports", seg
    if any(v == "contradicts" for v in seg.values()):
        return "contradicts", seg
    return "inconclusive", seg


def power_z(effect: float, se: float, h0: float, material: float, up: bool = True, alpha: float = 0.05) -> float:
    """P(one-sided test of h0 rejects and the point is on the claim side of material) with est ~ N(effect, se)."""
    from scipy.stats import norm

    if not se or se <= 0 or not np.isfinite(se):
        return float("nan")
    if up:
        cut = max(material, h0 + norm.isf(alpha) * se)
        return float(norm.sf((cut - effect) / se))
    cut = min(material, h0 - norm.isf(alpha) * se)
    return float(norm.cdf((cut - effect) / se))


def power_trait(rho: float, n: int, bar_hi: float = RHO_BAR, bar_lo: float = LOW_BAR, z10: float = 1.2815515655446004, k: int = 0) -> float:
    """P(rho_hat >= bar_hi and the lower 10 % Fisher bound > bar_lo), Spearman SE 1.06 / sqrt(n - 3 - k)."""
    from scipy.stats import norm

    if n - 3 - k < 1:
        return float("nan")
    se = 1.06 / math.sqrt(n - 3 - k)
    cut = max(math.atanh(bar_hi), math.atanh(bar_lo) + z10 * se)
    return float(norm.sf((cut - math.atanh(rho)) / se))


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float | None, float | None]:
    if n <= 0:
        return None, None
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(c - h), float(c + h)


# ============================================================================ origin's registry (record() patch) and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import subprocess

    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("SWEEP",)) -> dict:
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
