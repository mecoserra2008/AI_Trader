"""FUNDDECAY shared pieces (IDEATION-14 2026-12-30c programme 2, charter v3): constants, guarded writes, the decay sum,
the fixed scored set S, the phi refit, the paired cluster bootstrap, the registered verdict rules and the captured appends.

Ids: D-FUNDDECAY-0 (premise outputs), OSA-FPHI-REFIT (programme primary), REP-DECAY-DBT (replication of H-AUD-DECAY on
Deribit) and the later reads OSA-FPHI-REFIT-L and REP-DECAY-DBT-L.

Measurement only. Inputs are read-only: data/research/allperp (Bybit funding, closed perps included), READAUD's / DESKAUD-2's /
DBTFUND's stored outputs (reproductions, pilot), Binance funding (data/research/relx/binance_funding, H-AUD-DECAY rebuild),
DBTFUND's frozen Deribit F8 inputs (checked against the lake) and, for the later reads only, the lake (Lake.read_asof).
Derived data go to data/research/funddecay/ (guarded). Nothing is downloaded or deleted. config/, crates/, the lake, desk
code (desk/xs.py is imported, never edited), desk loops, the engine and the frozen comparator code (readaud.fread,
deskaud2.decay, dbtfund) are imported at most.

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
OUT = ROOT / "data" / "research" / "funddecay"
CAP = OUT / "append"
VERSION = "funddecay.v1"
PROGRAMME = "FUNDDECAY"
SEED = 20261245
N_BOOT = 2000
MIN = 60_000
H1 = 3_600_000
DAY = 86_400_000
WEEK = 7 * DAY


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


# ---- data cut and segments (fixed before any statistic)
CUT = ms(2026, 7, 1)                       # research.knowledge_cutoff: llm_in_sample < CUT <= clean_holdout
FP_CUT = ms(2026, 12, 30)                  # allperp prints with ts < FP_CUT (D-FPHI-QA's cut)
IS_FIRST = ms(2025, 3, 1)                  # first IS origin (allperp starts 2024-12-01; 90-day history)
IS_LAST = CUT - WEEK                       # last IS origin 2026-06-24: t + 7 d <= CUT (no outcome after the cutoff)
HO_FIRST = CUT
HO_LAST = ms(2026, 12, 21)                 # last HO origin: t + 7 d = 12-28 <= the data cut
WIN90 = 90 * DAY
WIN30 = 30 * DAY
TRADFI = ("stock", "ETF", "etf", "commodity", "forex")   # zero-funding TradFi perps (D-FPHI-QA); innovation = crypto
PHI_DESK = 0.85
PHI_GRID = np.round(np.arange(1, 100) / 100.0, 2)        # 0.01 .. 0.99
LO, HI = math.log(0.8), math.log(1.25)
BREAK_EVEN = math.log(1 / 0.8)                           # a refit matters if it moves the 24 h cost by >= 20 %

# ---- later reads
REFIT_L = (ms(2027, 1, 4), ms(2027, 6, 23))              # 00:00 origins; t + 7 d <= 2027-06-30
REFIT_L_READ = ms(2027, 7, 1)
REFIT_L_AS_OF = datetime(2027, 7, 1, 0, 0, tzinfo=UTC)
DBT_L = (ms(2027, 1, 4), ms(2027, 6, 30))                # 00:00 origins; t + 7 d <= DBT_L_TEND
DBT_L_TEND = ms(2027, 7, 7)
DBT_L_READ = ms(2027, 7, 8)
DBT_L_AS_OF = datetime(2027, 7, 8, 0, 0, tzinfo=UTC)
MIN_ROWS_L = 300
MIN_DAYS_L = 60
MIN_ALLPERP_L = 300                                      # crypto allperp perps reaching 2027-06-30 for the refreshed source

FAMILY = {"D-FUNDDECAY-0": "data_quality", "OSA-FPHI-REFIT": "DESKAUD", "REP-DECAY-DBT": "DESKAUD", "OSA-FPHI-REFIT-L": "DESKAUD",
          "REP-DECAY-DBT-L": "DESKAUD"}
PRIMARY = "OSA-FPHI-REFIT"
SECONDARIES = ("REP-DECAY-DBT",)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/funddecay" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/funddecay/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else (None if np.isnan(x) else ("inf" if x > 0 else "-inf"))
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


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def src_sha(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode("utf-8")).hexdigest()


def gate() -> dict:
    """RB-1: refuse to run a test before premise.json exists with every check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("FUNDDECAY: premise.json missing (run the premise step D-FUNDDECAY-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        bad = [k for k, v in pr.get("checks", {}).items() if not v]
        raise SystemExit(f"FUNDDECAY: premise checks did not pass (RB-1): {bad}")
    return pr


# ============================================================================ decay sum, scored set, segments (unit-tested)
def decay_sum(last, mu, iv, hours: float, phi) -> np.ndarray:
    """Vectorised desk.xs.decay_cost(last, mu, iv, hours, phi): sum_{j=1..n} mu + phi^(j iv / 8) (last - mu), n = round(hours / iv)
    (Python round, half to even, as xs.decay_cost). phi is a scalar or one value per row."""
    last, mu, iv = (np.atleast_1d(np.asarray(a, float)) for a in (last, mu, iv))
    phi = np.broadcast_to(np.asarray(phi, float), last.shape)
    n = np.array([round(hours / v) for v in iv], dtype=np.int64)
    out = np.empty(len(last))
    for k in np.unique(n):
        m = n == k
        steps = np.arange(1, k + 1)[None, :] * iv[m][:, None] / 8.0
        out[m] = (mu[m][:, None] + phi[m][:, None] ** steps * (last[m] - mu[m])[:, None]).sum(axis=1)
    return out


def in_scored_set(last, mu, iv, hours: float = 24.0) -> np.ndarray:
    """S: rows whose payer-side expected cost s x decay_sum(phi) is > 0 for every phi on PHI_GRID. The sum is monotone in phi
    (its phi part is (last - mu) x a sum of increasing powers), so the two grid ends decide."""
    s = np.sign(np.asarray(last, float))
    a = s * decay_sum(last, mu, iv, hours, PHI_GRID[0])
    b = s * decay_sum(last, mu, iv, hours, PHI_GRID[-1])
    return (a > 0) & (b > 0) & (s != 0)


def log_ratio(real, expected) -> np.ndarray:
    """ln(realised / expected) for payer-side values; realised <= 0 -> -inf (lowest rank); expected must be > 0."""
    real, expected = np.asarray(real, float), np.asarray(expected, float)
    y = np.full(len(real), -np.inf)
    pos = real > 0
    y[pos] = np.log(real[pos] / expected[pos])
    return y


def segment(t, is_first=IS_FIRST, is_last=IS_LAST, ho_first=HO_FIRST, ho_last=HO_LAST) -> np.ndarray:
    t = np.asarray(t, np.int64)
    return np.where((t >= is_first) & (t <= is_last), "IS", np.where((t >= ho_first) & (t <= ho_last), "HO", ""))


def eligibility_ts(ts: np.ndarray, idx: np.ndarray) -> dict[str, np.ndarray]:
    """Timestamp-only copy of readaud.fread.origin_features' eligibility mechanics (no rate after t is read): switch = more
    than one spacing among the prints in [t - 7 d (one print earlier), t + 7 d], n7_exp = round(168 / iv), n7_act / n24_act =
    prints in (t, t + 7 d] / (t, t + 24 h]. Equal to fread's values (unit test; checked in the run)."""
    ts = np.asarray(ts, np.int64)
    out = {k: np.full(len(idx), np.nan) for k in ("interval_h", "switch", "n7_exp", "n7_act", "n24_act", "n24_exp")}
    for j, i in enumerate(idx):
        t = ts[i]
        iv = (ts[i] - ts[i - 1]) / H1 if i > 0 else np.nan
        j7 = np.searchsorted(ts, t - WEEK, "right")
        k7 = np.searchsorted(ts, t + WEEK, "right")
        k24 = np.searchsorted(ts, t + DAY, "right")
        sp = np.diff(ts[max(j7 - 1, 0):k7])
        out["interval_h"][j] = iv
        out["switch"][j] = float(len(np.unique(sp)) > 1) if len(sp) else 1.0
        out["n7_exp"][j] = round(168 / iv) if iv > 0 else np.nan
        out["n24_exp"][j] = round(24 / iv) if iv > 0 else np.nan
        out["n7_act"][j] = k7 - i - 1
        out["n24_act"][j] = k24 - i - 1
    return out


def window_mean(ts: np.ndarray, r: np.ndarray, idx: np.ndarray, win: int) -> np.ndarray:
    """Mean of the prints with ts in (t - win, t] at each origin index (the 30-day decay target arm)."""
    out = np.full(len(idx), np.nan)
    for j, i in enumerate(idx):
        lo = np.searchsorted(ts, ts[i] - win, "right")
        out[j] = float(np.mean(r[lo:i + 1]))
    return out


# ============================================================================ the refit (unit-tested)
def cost_matrix(last, mu, iv, hours: float = 24.0, grid=PHI_GRID) -> np.ndarray:
    """rows x grid matrix of the payer-side expected cost s x decay_sum(phi)."""
    s = np.sign(np.asarray(last, float))
    return np.column_stack([s * decay_sum(last, mu, iv, hours, p) for p in grid])


def in_pop(e085: np.ndarray, e_phi: np.ndarray) -> np.ndarray:
    """D(phi): rows whose payer-side cost is > 0 under the desk's 0.85 (H-AUD-DECAY's population) and under phi."""
    return (np.asarray(e085, float) > 0) & (np.asarray(e_phi, float) > 0)


def fit_phi(real, last, mu, iv, hours: float = 24.0, grid=PHI_GRID, rule: str = "median") -> dict:
    """Pooled phi on the grid over D(phi). rule 'median' (registered): argmin |median y(phi)| over D(phi) (median calibration
    of the printed cost); arms: 'lms' (the ideation's wording) argmin median |y(phi)|; 'mean' argmin |mean signed error| in
    run-rate units, mean((s real - E) / (|last| n)) (mean calibration). y = ln(s real / s E(phi)), -inf when the payer
    received. Ties go to the phi nearest 0.85, then the smaller. edge = a grid end (TW-1: a failed tuning)."""
    last = np.asarray(last, float)
    if len(last) == 0:
        return {"phi": None, "edge": None, "objective": None, "n": 0}
    s = np.sign(last)
    R = s * np.asarray(real, float)
    E = cost_matrix(last, mu, iv, hours, grid)
    e085 = s * decay_sum(last, mu, iv, hours, PHI_DESK)
    nn = np.abs(last) * np.array([round(hours / v) for v in np.asarray(iv, float)], dtype=float)
    obj = np.full(len(grid), np.nan)
    npop = np.zeros(len(grid), np.int64)
    for k in range(len(grid)):
        m = in_pop(e085, E[:, k])
        npop[k] = int(m.sum())
        if npop[k] < 30:
            continue
        if rule == "mean":
            v = abs(float(np.mean((R[m] - E[m, k]) / nn[m])))
        else:
            y = log_ratio(R[m], E[m, k])
            with np.errstate(invalid="ignore"):
                v = abs(float(np.median(y))) if rule == "median" else float(np.median(np.abs(y)))
        obj[k] = v if np.isfinite(v) else np.nan
    if not np.isfinite(obj).any():
        return {"phi": None, "edge": None, "objective": None, "n": int(len(last))}
    best = np.nanmin(obj)
    cand = [k for k in range(len(grid)) if np.isfinite(obj[k]) and obj[k] <= best + 1e-15]
    k = min(cand, key=lambda q: (abs(grid[q] - PHI_DESK), grid[q]))
    return {"phi": float(grid[k]), "edge": bool(k in (0, len(grid) - 1)), "objective": float(obj[k]), "n": int(len(last)), "n_pop": int(npop[k]),
            "curve": [float(v) if np.isfinite(v) else None for v in obj], "n_pop_curve": npop.tolist()}


def nae(real, e, last, iv, hours: float = 24.0) -> np.ndarray:
    """Absolute error of the payer-side cost in units of the last-print run-rate: |s real - e| / (|last| n), n = round(hours / iv)
    (H-TRT-FPHI's NAE). Mean absolute error is the consistent scoring function for a median forecast; the paired difference of
    two forecasts is bounded by |e0 - e1| / (|last| n), so funding spikes cannot dominate it."""
    last, iv = np.asarray(last, float), np.asarray(iv, float)
    n = np.array([round(hours / v) for v in iv], dtype=float)
    return np.abs(np.sign(last) * np.asarray(real, float) - np.asarray(e, float)) / (np.abs(last) * n)


# ============================================================================ paired cluster bootstrap (unit-tested)
def _median_from_weights(vs: np.ndarray, cw: np.ndarray) -> float:
    """Median of the sample that repeats sorted value vs[i] w_i times (cw = cumsum of the weights): np.median's convention,
    the mean of the elements at 0-based positions (N - 1) // 2 and N // 2."""
    n = int(cw[-1])
    i1 = int(np.searchsorted(cw, (n - 1) // 2 + 1, "left"))
    i2 = int(np.searchsorted(cw, n // 2 + 1, "left"))
    a, b = vs[i1], vs[i2]
    if a == b:
        return float(a)
    return float((a + b) / 2.0)


def cluster_boot(vals: list[np.ndarray], g: np.ndarray, B: int = N_BOOT, seed: int = SEED, means: list[np.ndarray] | None = None):
    """Medians of each array in vals (B x len(vals)) and, if given, means of each array in means (B x len(means)) over the
    same cluster resamples (whole clusters drawn with replacement; identical to concatenating the drawn clusters)."""
    g = np.asarray(g)
    _, inv = np.unique(g, return_inverse=True)
    G = int(inv.max()) + 1
    orders = [np.argsort(v, kind="stable") for v in vals]
    svals = [v[o] for v, o in zip(vals, orders, strict=True)]
    sinv = [inv[o] for o in orders]
    cnt = np.bincount(inv, minlength=G).astype(float)
    sums = [np.bincount(inv, weights=np.asarray(m, float), minlength=G) for m in (means or [])]
    rng = np.random.default_rng(seed)
    out = np.empty((B, len(vals)))
    mo = np.empty((B, len(sums)))
    for b in range(B):
        w = np.bincount(rng.integers(0, G, G), minlength=G)
        for j in range(len(vals)):
            out[b, j] = _median_from_weights(svals[j], np.cumsum(w[sinv[j]]))
        for j, sm in enumerate(sums):
            mo[b, j] = float(w @ sm) / float(w @ cnt)
    return (out, mo) if means is not None else out


def share_p(ind: np.ndarray, g: np.ndarray, p0: float = 0.5, greater: bool = True) -> dict:
    """Cluster-robust one-sided z test of a share against p0 (H1 share > p0 if greater else share < p0)."""
    ind = np.asarray(ind, float)
    n = len(ind)
    if n < 2:
        return {"share": float(ind.mean()) if n else None, "se": None, "z": None, "p": None}
    _, inv = np.unique(np.asarray(g), return_inverse=True)
    e = ind - ind.mean()
    s = np.bincount(inv, weights=e)
    G = len(s)
    se = math.sqrt(G / (G - 1) * float(s @ s)) / n if G > 1 else float("nan")
    z = ((ind.mean() - p0) if greater else (p0 - ind.mean())) / se if se > 0 else float("nan")
    return {"share": float(ind.mean()), "se": se, "z": z, "p": float(0.5 * math.erfc(z / math.sqrt(2.0))) if math.isfinite(z) else None}


def mean_p(d: np.ndarray, g: np.ndarray) -> dict:
    """Cluster-robust one-sided z test of mean d > 0 (normal)."""
    d = np.asarray(d, float)
    n = len(d)
    if n < 2:
        return {"mean": float(d.mean()) if n else None, "se": None, "z": None, "p": None}
    _, inv = np.unique(np.asarray(g), return_inverse=True)
    s = np.bincount(inv, weights=d - d.mean())
    G = len(s)
    se = math.sqrt(G / (G - 1) * float(s @ s)) / n if G > 1 else float("nan")
    z = d.mean() / se if se > 0 else float("nan")
    return {"mean": float(d.mean()), "se": se, "z": z, "p": float(0.5 * math.erfc(z / math.sqrt(2.0))) if math.isfinite(z) else None}


def band_gain(y0: np.ndarray, y1: np.ndarray, n0: np.ndarray, n1: np.ndarray, g: np.ndarray, B: int = N_BOOT, seed: int = SEED) -> dict:
    """One clustering of the registered OSA test on D(phi) rows. y0 / y1 = ln ratio under 0.85 / the refit; n0 / n1 = NAE.
    Band: median(y1) inside [ln 0.8, ln 1.25]; bootstrap ci90 = 5 / 95 % quantiles of median*(y1); p_band = max(p_lo, p_hi),
    p_lo = (1 + #{m* <= ln 0.8}) / (B + 1), p_hi = (1 + #{m* >= ln 1.25}) / (B + 1) (two one-sided tests).
    Calibration gain (registered): G = |median y0| - |median y1|, paired (the same resamples); p_gain = (1 + #{G* <= 0}) / (B + 1).
    Analytic companions (cluster z, normal): band = max of share(y1 <= ln 0.8) < 0.5 and share(y1 >= ln 1.25) < 0.5; gain =
    the share distance from calibration, |share(y0 < 0) - 0.5| - |share(y1 < 0) - 0.5| > 0 (signs fixed at the estimate).
    Descriptive (accuracy, not calibration): the mean NAE gain mean(n0 - n1) with its bootstrap p, and median |y| under both."""
    y0, y1, n0, n1 = (np.asarray(a, float) for a in (y0, y1, n0, n1))
    n = len(y1)
    if n < 30:
        return {"n": n, "median": float(np.median(y1)) if n else None, "p_band": None, "p_gain": None, "ok": False}
    med1, med0 = float(np.median(y1)), float(np.median(y0))
    d = n0 - n1
    G0 = abs(med0) - abs(med1)
    Dm, Mm = cluster_boot([y1, y0], g, B, seed, means=[d])
    m1, gnae = Dm[:, 0], Mm[:, 0]
    gstar = np.abs(Dm[:, 1]) - np.abs(m1)
    gstar = np.where(np.isfinite(gstar), gstar, -np.inf)
    p_lo = (1 + int(np.sum(m1 <= LO))) / (B + 1)
    p_hi = (1 + int(np.sum(m1 >= HI))) / (B + 1)
    p_gain = (1 + int(np.sum(gstar <= 0))) / (B + 1) if np.isfinite(G0) else None
    an_lo = share_p((y1 <= LO).astype(float), g, greater=False)
    an_hi = share_p((y1 >= HI).astype(float), g, greater=False)
    q0, q1 = float(np.mean(y0 < 0)), float(np.mean(y1 < 0))
    s0, s1 = (1.0 if q0 >= 0.5 else -1.0), (1.0 if q1 >= 0.5 else -1.0)
    an_g = mean_p(s0 * (y0 < 0) - s1 * (y1 < 0) - 0.5 * (s0 - s1), g)
    an_g |= {"share_below_085": q0, "share_below_refit": q1}
    pa = [an_lo["p"], an_hi["p"], an_g["p"]]
    fm = np.isfinite(m1)
    return {"n": n, "clusters": int(len(np.unique(g))), "median": med1, "ratio_median": math.exp(med1) if np.isfinite(med1) else 0.0,
            "median_085": med0, "ratio_median_085": math.exp(med0) if np.isfinite(med0) else 0.0,
            "ci90": [float(np.quantile(m1, 0.05)), float(np.quantile(m1, 0.95))], "boot_se": float(np.std(m1[fm], ddof=1)) if fm.sum() > 2 else None,
            "ci90_085": [float(np.quantile(Dm[:, 1], 0.05)), float(np.quantile(Dm[:, 1], 0.95))],
            "gain": G0, "gain_ci90": [float(np.quantile(gstar, 0.05)), float(np.quantile(gstar, 0.95))],
            "gain_se": float(np.std(gstar[np.isfinite(gstar)], ddof=1)) if np.isfinite(gstar).sum() > 2 else None,
            "nae_085": float(n0.mean()), "nae_refit": float(n1.mean()), "nae_gain": float(d.mean()),
            "nae_gain_ci90": [float(np.quantile(gnae, 0.05)), float(np.quantile(gnae, 0.95))], "nae_gain_p": (1 + int(np.sum(gnae <= 0))) / (B + 1),
            "mae_log_085": float(np.median(np.abs(y0))), "mae_log_refit": float(np.median(np.abs(y1))),
            "p_lo": p_lo, "p_hi": p_hi, "p_band": max(p_lo, p_hi), "p_gain": p_gain,
            "share_payer_received": float(np.mean(~np.isfinite(y1))),
            "analytic": {"band_lo": an_lo, "band_hi": an_hi, "gain_mean": an_g,
                         "p": None if any(p is None for p in pa) else max(pa)}, "ok": True}


def osa_part(day: dict, sym: dict, edge: bool | None) -> dict:
    """OSA-FPHI-REFIT per segment (registered): pass iff the refit is not a grid end, median(y1) is inside [ln 0.8, ln 1.25],
    the calibration gain G > 0 and decisive p = max(p_band, p_gain) over the day- and symbol-cluster bootstraps < 0.05.
    Contradicts iff the 90 % intervals of median(y1) under both clusterings lie wholly outside the band on the same side.
    Fewer than 30 rows: neither."""
    if not (day.get("ok") and sym.get("ok")):
        return {"pass": False, "contra": False, "decisive_p": None, "decisive_p_analytic": None, "side": None}
    ps = [day["p_band"], day["p_gain"], sym["p_band"], sym["p_gain"]]
    dec = None if any(p is None for p in ps) else max(ps)
    pa = [day["analytic"]["p"], sym["analytic"]["p"]]
    dec_a = None if any(p is None for p in pa) else max(pa)
    med = day["median"]
    inside = med is not None and np.isfinite(med) and LO < med < HI
    gain_pos = day["gain"] is not None and day["gain"] > 0
    below = day["ci90"][1] < LO and sym["ci90"][1] < LO
    above = day["ci90"][0] > HI and sym["ci90"][0] > HI
    ok = bool(inside and gain_pos and dec is not None and dec < 0.05 and edge is False)
    return {"pass": ok, "contra": bool(below or above), "side": "below" if below else ("above" if above else None), "decisive_p": dec,
            "decisive_p_analytic": dec_a, "median": med, "inside_band": bool(inside), "gain_positive": bool(gain_pos), "edge": edge}


def dbt_part(t: dict) -> dict:
    """REP-DECAY-DBT per segment (H-AUD-DECAY's rule, deskaud2.decay.test): pass iff median < ln 0.8 and p_reg < 0.05;
    contradicts iff the 90 % bootstrap interval lies inside [ln 0.8, ln 1.25]; fewer than 30 rows: neither."""
    n = t.get("n", 0)
    if n < 30 or t.get("p_reg") is None:
        return {"n": n, "pass": False, "contra": False, "median": t.get("median"), "p_reg": None, "p_companion": None}
    ci = t["ci90"]
    return {"n": n, "median": t["median"], "ratio_median": t.get("ratio_median"), "p_reg": t["p_reg"], "p_companion": t.get("p_companion"),
            "ci90": ci, "pass": bool(t["median"] < LO and t["p_reg"] < 0.05), "contra": bool(ci[0] > LO and ci[1] < HI)}


def std_verdict(is_pass: bool, is_contra: bool, ho_pass: bool, ho_contra: bool) -> tuple[str, str, str]:
    """REPL's STD rule: IS supports iff it passes, contradicts iff its fail condition holds; HO supports iff IS supports and
    HO passes, contradicts iff HO's fail condition holds; overall supports iff both support, contradicts iff either
    contradicts, else inconclusive."""
    vi = "supports" if is_pass else ("contradicts" if is_contra else "inconclusive")
    vh = "supports" if (is_pass and ho_pass) else ("contradicts" if ho_contra else "inconclusive")
    ov = "supports" if (vi == "supports" and vh == "supports") else ("contradicts" if "contradicts" in (vi, vh) else "inconclusive")
    return vi, vh, ov


def one_read_verdict(part: dict, enough: bool) -> str:
    if not enough:
        return "inconclusive"
    return "supports" if part["pass"] else ("contradicts" if part["contra"] else "inconclusive")


def holm(p: dict) -> dict:
    items = sorted([(v, k) for k, v in p.items() if v is not None and np.isfinite(v)])
    m = len(items)
    o, run = {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        o[k] = run
    return {k: o.get(k) for k in p}


def sidak(p, n: int):
    if p is None or not np.isfinite(p):
        return None
    return float(1 - (1 - min(max(float(p), 0.0), 1.0)) ** max(int(n), 1))


def norm_cdf(x: float) -> float:
    return float(0.5 * math.erfc(-x / math.sqrt(2.0)))


def power_band(delta: float, se: float, z: float = 1.6449) -> float:
    """P(the 90 % interval est +- z se lies inside [ln 0.8, ln 1.25] and est inside) for est ~ N(delta, se)."""
    if se is None or not se > 0:
        return float("nan")
    lo, hi = LO + z * se, HI - z * se
    if hi <= lo:
        return 0.0
    return norm_cdf((hi - delta) / se) - norm_cdf((lo - delta) / se)


def power_one_sided(delta: float, se: float, z: float = 1.6449) -> float:
    """P(est - z se > 0) for est ~ N(delta, se)."""
    if se is None or not se > 0:
        return float("nan")
    return norm_cdf(delta / se - z)


# ============================================================================ origin's registry and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import subprocess

    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("FUNDDECAY",)) -> dict:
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
