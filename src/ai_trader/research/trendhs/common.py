"""TRENDHS shared pieces (IDEATION-13 2026-12-30b programme 4, charter v3): constants, guarded writes, the per-market
table (Sharpe, active sessions, controls), the trait statistics and the captured appends to the shared files.

Ids: D-TRENDHS-0 (premise outputs), TRT-V11-MKT (primary) and its IP-1 later read TRT-V11-MKT-L.

Measurement only. Inputs are read-only: TRENDSR's frozen futures raw cache (trendsr.data.raw_path), the forward producer's
merged cache data/research/trendsr/forward/raw (later read and premise check only), trendsr/daily_futures.parquet and
results.json (RB-1), TRENDSR's stored V0 per-instrument tables, IDEATION-13's D-FUT-ROLL.json and v11_official.npz.
Derived data go to data/research/trendhs/ (guarded). Nothing is downloaded or deleted. config/, crates/, the lake, desk
loops, the engine (trendsr.engine), fastv11, the forward producer and pinned / frozen functions are imported at most,
never edited. Principle 1: no LLM decision is evaluated.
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
OUT = ROOT / "data" / "research" / "trendhs"
CAP = OUT / "append"
VERSION = "trendhs.v1"
PROGRAMME = "TRENDHS"
SEED = 20261244
N_BOOT = 2000
N_PERM = 10_000
PPY = 252.0

# ---- segments (registered; the decades split is in-sample history, the HO and the later read are clean)
IS0, IS1 = "2005-01-04", "2026-06-30"
H1 = ("2005-01-04", "2015-12-31")
H2 = ("2016-01-01", "2026-06-30")
HO = ("2026-07-01", "2026-12-31")            # frozen raw cache ends 2026-12-22 (125 sessions)
LATER = ("2026-07-01", "2027-12-31")         # TRT-V11-MKT-L window (forward producer's merged cache)
LATER_READ = "2028-01-07"                    # read on or after (UTC date)

# ---- eligibility and rule constants (fixed before any statistic)
MIN_ACTIVE_HALF = 504                        # >= 2 years of sessions with a position held into the session, in each half
MIN_ACTIVE_HO = 60                           # of the HO's 125 sessions
MIN_ACTIVE_LATER = 250                       # of the later window's ~380 sessions
MIN_UNITS = 20                               # fewer eligible markets -> inconclusive (not run)
RHO_BAR, PARTIAL_BAR, CONTRA_BAR = 0.3, 0.2, 0.1
LEVEL = 0.05
VOV_BLOCK, VOV_MIN_RET, VOV_MIN_BLOCKS = 21, 15, 8
ROLL_EXCLUDE = ("BRN", "6M", "6N", "ETH")    # D-FUT-ROLL's per-market rule fired (BRN the material case); roll arm
# class groups for the dummies (trendsr.data UNIVERSE classes -> 6 groups + crypto)
GROUP = {"FX": "FX", "STIR": "Rates", "Bond": "Rates", "Equity": "Equity", "Vol": "Equity", "OilGas": "Energy", "Carbon": "Energy",
         "Metals": "Metals", "Ags": "Ags", "Crypto": "Crypto"}

FAMILY = {"D-TRENDHS-0": "data_quality", "TRT-V11-MKT": "TRENDSR-T", "TRT-V11-MKT-L": "TRENDSR-T"}
PRIMARY = "TRT-V11-MKT"


def iso_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/trendhs" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/trendhs/)")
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
        raise SystemExit("TRENDHS: premise.json missing (run the premise step D-TRENDHS-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        bad = [k for k, v in pr.get("checks", {}).items() if not v]
        raise SystemExit(f"TRENDHS: premise checks did not pass (RB-1): {bad}")
    return pr


# ============================================================================ per-market table (unit-tested)
def sharpe(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return float("nan")
    s = x.std(ddof=1)
    return float(x.mean() / s * math.sqrt(PPY)) if s > 0 else float("nan")


def market_rows(dates, held_prev: np.ndarray, last_bar: int, lo: str, hi: str) -> np.ndarray:
    """Rows of one market inside [lo, hi]: from the first session with a position held into it (global), to its last bar."""
    import pandas as pd

    d = pd.DatetimeIndex(dates)
    act = np.flatnonzero(held_prev)
    if len(act) == 0:
        return np.zeros(0, np.int64)
    first = int(act[0])
    m = (d >= pd.Timestamp(lo)) & (d <= pd.Timestamp(hi))
    idx = np.arange(len(d))
    return idx[m & (idx >= first) & (idx <= last_bar)]


def vov(ret: np.ndarray) -> float:
    """Vol-of-vol: sd (ddof 1) of ln(sd of daily returns) over consecutive non-overlapping 21-return blocks of the market's
    own bars (blocks with >= 15 finite returns and sd > 0; >= 8 blocks, else NaN)."""
    r = np.asarray(ret, float)
    r = r[np.isfinite(r)]
    ls = []
    for i in range(0, len(r) - VOV_BLOCK + 1, VOV_BLOCK):
        b = r[i:i + VOV_BLOCK]
        if len(b) >= VOV_MIN_RET and b.std(ddof=1) > 0:
            ls.append(math.log(b.std(ddof=1)))
    return float(np.std(ls, ddof=1)) if len(ls) >= VOV_MIN_BLOCKS else float("nan")


def table(dates, names, inst: np.ndarray, N: np.ndarray, has_bar: np.ndarray, ret: np.ndarray, signal: np.ndarray,
          tradable: np.ndarray, lo: str, hi: str, outcome: bool = True) -> dict:
    """Per market in [lo, hi]: Sharpe of the daily net contribution (NAV fraction, zeros kept), sessions, active sessions
    (a position held into the session), mean |forecast| (bar sessions with a finite forecast while tradable) and vov.
    outcome=False (the premise) leaves the Sharpe out (counts and controls only)."""
    T, K = inst.shape
    held_prev = np.zeros((T, K), bool)
    held_prev[1:] = N[:-1] != 0
    out = {}
    for k, n in enumerate(names):
        hb = np.flatnonzero(has_bar[:, k])
        last = int(hb[-1]) if len(hb) else -1
        rows = market_rows(dates, held_prev[:, k], last, lo, hi)
        if len(rows) == 0:
            out[n] = {"n": 0, "active": 0, "sharpe": None, "mean_abs_fc": None, "vov": None}
            continue
        x = inst[rows, k]
        b = rows[has_bar[rows, k]]
        fc = signal[b, k]
        fc = fc[np.isfinite(fc) & tradable[b, k]]
        out[n] = {"n": int(len(rows)), "active": int(held_prev[rows, k].sum()), "sharpe": sharpe(x) if outcome else None,
                  "mean_abs_fc": float(np.mean(np.abs(fc))) if len(fc) else None, "vov": vov(ret[b, k]),
                  "first": str(np.datetime_as_string(np.asarray(dates)[rows[0]], unit="D")),
                  "last": str(np.datetime_as_string(np.asarray(dates)[rows[-1]], unit="D"))}
    return out


def eligible(tabs: dict, outcome: bool = True) -> list[str]:
    """TRT-V11-MKT units: markets with >= 504 active sessions in each half and finite controls (vov, mean |forecast|) in
    each half (and, with outcome, a finite Sharpe in each half). Sorted by name."""
    out = []
    for n in sorted(tabs["H1"]):
        a, b = tabs["H1"][n], tabs["H2"][n]
        ok = a["active"] >= MIN_ACTIVE_HALF and b["active"] >= MIN_ACTIVE_HALF
        ok = ok and all(v is not None and np.isfinite(v) for v in (a["vov"], b["vov"], a["mean_abs_fc"], b["mean_abs_fc"]))
        if outcome:
            ok = ok and all(v is not None and np.isfinite(v) for v in (a["sharpe"], b["sharpe"]))
        if ok:
            out.append(n)
    return out


def controls(tabs: dict, units: list[str], groups: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """X1, X2 = [group dummies, vov, mean |forecast|] per half; and the group labels."""
    g = np.array([groups[n] for n in units])
    Dm = dummies(g)
    X = []
    for h in ("H1", "H2"):
        v = np.array([tabs[h][n]["vov"] for n in units], float)
        f = np.array([tabs[h][n]["mean_abs_fc"] for n in units], float)
        X.append(np.column_stack([Dm, v, f]))
    return X[0], X[1], g


def weekly_sharpe(dates, x: np.ndarray) -> float:
    """Sharpe of non-overlapping W-FRI sums of the daily contributions, annualised by sqrt(52)."""
    import pandas as pd

    s = pd.Series(np.asarray(x, float), index=pd.DatetimeIndex(dates)).resample("W-FRI").sum(min_count=1).dropna()
    v = s.to_numpy()
    if len(v) < 3 or v.std(ddof=1) <= 0:
        return float("nan")
    return float(v.mean() / v.std(ddof=1) * math.sqrt(52))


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
    A = np.column_stack([np.ones(len(y)), X]) if X.size else np.ones((len(y), 1))
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ beta


def partial(s1, X1, s2, X2) -> float:
    """Spearman of the half-1 and half-2 residuals of the per-market Sharpe on [1, that half's controls] (OLS)."""
    s1, s2 = np.asarray(s1, float), np.asarray(s2, float)
    if len(s1) < 10:
        return float("nan")
    return spearman(resid(s1, X1), resid(s2, X2))


def dummies(groups) -> np.ndarray:
    """Group dummies (reference = the first group in sorted order); groups absent from `groups` contribute nothing."""
    g = np.asarray(groups)
    lev = sorted(set(g.tolist()))
    if len(lev) < 2:
        return np.zeros((len(g), 0))
    return np.column_stack([(g == v).astype(float) for v in lev[1:]])


def fisher(r: float, n: int, k: int, bar: float = 0.0) -> dict:
    """Fisher companions with the Spearman SE sqrt(1.06 / (n - 3 - k)): p_pos = P(rho <= 0), p_le_bar = P(rho <= bar),
    lb90 / lb95 / ub95 (one-sided bounds)."""
    from scipy.stats import norm

    if r is None or not np.isfinite(r) or n - 3 - k <= 0:
        return {"se_z": None, "p_pos": None, "p_le_bar": None, "lb90": None, "lb95": None, "ub95": None}
    se = math.sqrt(1.06 / (n - 3 - k))
    z = math.atanh(max(min(r, 0.999999), -0.999999))
    return {"se_z": se, "p_pos": float(norm.sf(z / se)), "p_le_bar": float(norm.sf((z - math.atanh(bar)) / se)),
            "lb90": math.tanh(z - 1.2816 * se), "lb95": math.tanh(z - 1.6449 * se), "ub95": math.tanh(z + 1.6449 * se)}


def boot_summary(draws) -> dict:
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return {"n_draws": 0, "p_le_0": None, "p10": None, "p05": None, "p95": None, "sd": None}
    return {"n_draws": int(len(d)), "p_le_0": float((1 + np.sum(d <= 0)) / (1 + len(d))), "p05": float(np.percentile(d, 5)),
            "p10": float(np.percentile(d, 10)), "p95": float(np.percentile(d, 95)), "sd": float(np.std(d, ddof=1)) if len(d) > 1 else None}


def perm_p(a, b, n_perm: int = N_PERM, seed: int = SEED) -> float | None:
    """One-sided p of Spearman(a, b) > 0 by permuting b's ranks: (1 + #{rho* >= rho}) / (n_perm + 1)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    k = np.isfinite(a) & np.isfinite(b)
    a, b = a[k], b[k]
    if len(a) < 5:
        return None
    rng = np.random.default_rng(seed)
    ra, rb = rank(a), rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return None
    ra = (ra - ra.mean()) / ra.std()
    rb = (rb - rb.mean()) / rb.std()
    n = len(ra)
    rho = float(np.dot(ra, rb) / n)
    ge = sum(1 for _ in range(n_perm) if float(np.dot(ra, rb[rng.permutation(n)]) / n) >= rho - 1e-12)
    return (1 + ge) / (n_perm + 1)


def _draws(units: np.ndarray, groups: np.ndarray, mode: str, rng) -> np.ndarray:
    n = len(units)
    if mode == "market":
        return rng.integers(0, n, n)
    lev = np.array(sorted(set(groups.tolist())))
    pick = lev[rng.integers(0, len(lev), len(lev))]
    return np.concatenate([np.flatnonzero(groups == g) for g in pick])


def halves_test(s1, s2, X1, X2, groups, reps: int = N_BOOT, n_perm: int = N_PERM, seed: int = SEED) -> dict:
    """TRT-V11-MKT's IS statistic: raw Spearman rho of half-1 vs half-2 per-market Sharpe and the partial (residuals on
    [group dummies, vov, mean |forecast|] within each half); market and class-block bootstraps (2,000 each; residuals
    refitted per draw); permutation p; Fisher companions (k = 0 for rho, k = number of controls for the partial)."""
    s1, s2, X1, X2, groups = (np.asarray(v) for v in (s1, s2, X1, X2, groups))
    s1, s2, X1, X2 = (v.astype(float) for v in (s1, s2, X1, X2))
    n, k = len(s1), X1.shape[1]
    out = {"n": n, "k": k, "groups": {g: int((groups == g).sum()) for g in sorted(set(groups.tolist()))}}
    if n < 10:
        return out | {"rho": None, "partial": None}
    rho, par = spearman(s1, s2), partial(s1, X1, s2, X2)
    out |= {"rho": rho, "partial": par, "p_perm_rho": perm_p(s1, s2, n_perm, seed),
            "p_perm_partial": perm_p(resid(s1, X1), resid(s2, X2), n_perm, seed + 1)}
    for j, mode in enumerate(("market", "class")):
        rng = np.random.default_rng(seed + 10 + j)
        br, bp = np.empty(reps), np.empty(reps)
        for i in range(reps):
            ix = _draws(np.arange(n), groups, mode, rng)
            if len(np.unique(ix)) < k + 4:
                br[i] = bp[i] = np.nan
                continue
            br[i] = spearman(s1[ix], s2[ix])
            Xa, Xb = X1[ix], X2[ix]
            bp[i] = spearman(resid(s1[ix], Xa), resid(s2[ix], Xb))
        out[f"boot_{mode}_rho"] = boot_summary(br)
        out[f"boot_{mode}_partial"] = boot_summary(bp)
    out["fisher_rho"] = fisher(rho, n, 0, RHO_BAR)
    out["fisher_partial"] = fisher(par, n, k, PARTIAL_BAR)
    return out


def is_rule(t: dict) -> dict:
    """Supports iff rho >= 0.3 and partial >= 0.2, each with lb90 > 0 (lb90 = the smaller of the market and class-block
    bootstrap 10th percentiles); contradicts iff the larger of the two bootstraps' 95th percentiles of rho is below 0.1.
    Decisive p = max over (rho, partial) of max(market, class) bootstrap P*(stat <= 0); analytic = max Fisher P(rho <= 0)."""
    if t.get("rho") is None or not np.isfinite(t["rho"]) or t["n"] < MIN_UNITS:
        return {"pass": False, "contra": False, "verdict": "inconclusive", "enough": False}

    def g(key, f):
        v = t.get(key, {}).get(f)
        return v if v is not None else float("nan")

    lb_r = min(g("boot_market_rho", "p10"), g("boot_class_rho", "p10"))
    lb_p = min(g("boot_market_partial", "p10"), g("boot_class_partial", "p10"))
    ub_r = max(g("boot_market_rho", "p95"), g("boot_class_rho", "p95"))
    ok = bool(t["rho"] >= RHO_BAR and t["partial"] is not None and t["partial"] >= PARTIAL_BAR and lb_r > 0 and lb_p > 0)
    contra = bool(np.isfinite(ub_r) and ub_r < CONTRA_BAR)
    p_dec = max(g("boot_market_rho", "p_le_0"), g("boot_class_rho", "p_le_0"), g("boot_market_partial", "p_le_0"), g("boot_class_partial", "p_le_0"))
    p_an = max(t["fisher_rho"].get("p_pos") or float("nan"), t["fisher_partial"].get("p_pos") or float("nan"))
    return {"pass": ok, "contra": contra and not ok, "verdict": "supports" if ok else "contradicts" if contra else "inconclusive", "enough": True,
            "lb90_rho": lb_r, "lb90_partial": lb_p, "ub95_rho": ub_r, "decisive_p": p_dec, "decisive_p_analytic": p_an}


def rank_test(a, b, reps: int = N_BOOT, n_perm: int = N_PERM, seed: int = SEED) -> dict:
    """HO / later-read statistic: Spearman of IS full-period per-market Sharpe (a) vs the new window's (b); one-sided
    permutation p and market-bootstrap P*(rho <= 0); decisive p = the larger; Fisher companion. Supports iff rho > 0 and
    decisive p < 0.05; contradicts iff the Fisher one-sided 95 % upper bound and the bootstrap 95th percentile are both < 0."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    out = {"n": n}
    if n < MIN_UNITS:
        return out | {"rho": None, "pass": False, "contra": False, "verdict": "inconclusive", "enough": False}
    rho = spearman(a, b)
    pp = perm_p(a, b, n_perm, seed)
    rng = np.random.default_rng(seed + 20)
    bs = np.empty(reps)
    for i in range(reps):
        ix = rng.integers(0, n, n)
        bs[i] = spearman(a[ix], b[ix]) if len(np.unique(ix)) >= 5 else np.nan
    bt = boot_summary(bs)
    fi = fisher(rho, n, 0, 0.0)
    p_dec = max(pp if pp is not None else 1.0, bt["p_le_0"] if bt["p_le_0"] is not None else 1.0)
    ok = bool(np.isfinite(rho) and rho > 0 and p_dec < LEVEL)
    contra = bool(fi["ub95"] is not None and fi["ub95"] < 0 and bt["p95"] is not None and bt["p95"] < 0)
    return out | {"rho": rho, "p_perm": pp, "boot": bt, "fisher": fi, "decisive_p": p_dec, "decisive_p_analytic": fi["p_pos"],
                  "pass": ok, "contra": contra, "verdict": "supports" if ok else "contradicts" if contra else "inconclusive", "enough": True}


def sidak(p, n: int):
    if p is None or not np.isfinite(p):
        return None
    return float(1 - (1 - min(max(float(p), 0.0), 1.0)) ** max(int(n), 1))


def power_sim(n_sess1, n_sess2, n_ho, tau: float, phi: float, reps: int = 400, seed: int = SEED) -> dict:
    """Pilot power of the registered rules on synthetic per-market Sharpes: true Sharpe = tau-scaled persistent part (share
    phi of the variance) + independent per-half parts; estimates add the Sharpe sampling error sqrt((1 + S^2 / 2) / years).
    Controls are ignored (partial ~ rho), so the IS power is an upper bound; bootstraps replaced by Fisher bounds (k = 0)."""
    from scipy.stats import norm

    rng = np.random.default_rng(seed)
    n1, n2, nh = (np.asarray(v, float) for v in (n_sess1, n_sess2, n_ho))
    n = len(n1)
    pis = pho = 0
    for _ in range(reps):
        c = rng.normal(0, tau * math.sqrt(phi), n)
        e1, e2, eh = (rng.normal(0, tau * math.sqrt(1 - phi), n) for _ in range(3))
        S1, S2, SH = 0.3 + c + e1, 0.3 + c + e2, 0.3 + c + eh
        h1 = S1 + rng.normal(0, 1, n) * np.sqrt((1 + S1 ** 2 / 2) / (n1 / PPY))
        h2 = S2 + rng.normal(0, 1, n) * np.sqrt((1 + S2 ** 2 / 2) / (n2 / PPY))
        hh = SH + rng.normal(0, 1, n) * np.sqrt((1 + SH ** 2 / 2) / (nh / PPY))
        r = spearman(h1, h2)
        f = fisher(r, n, 0)
        if r >= RHO_BAR and f["lb90"] is not None and f["lb90"] > 0:
            pis += 1
        full = (h1 * n1 + h2 * n2) / (n1 + n2)
        rh = spearman(full, hh)
        fh = fisher(rh, n, 0)
        if rh > 0 and fh["p_pos"] is not None and fh["p_pos"] < LEVEL:
            pho += 1
    return {"tau": tau, "phi": phi, "n": n, "power_IS_upper": pis / reps, "power_new_window": pho / reps, "reps": reps,
            "z": float(norm.ppf(0.95))}


# ============================================================================ origin's registry and captured appends
def origin_text(rel: str, rev: str = "origin/main") -> bytes:
    import subprocess

    return subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout


def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev).decode("utf-8")).get("hypotheses", {})


def origin_ledger_root() -> Path:
    """A snapshot root under data/research/trendhs/ holding origin's registry, results and ledger files."""
    root = OUT / "ledger_root"
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml",
                "research/ledger/forward_reads.yaml"):
        p = guard(root / rel)
        p.write_bytes(origin_text(rel))
    return root


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("TRENDHS",)) -> dict:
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
    m.setdefault("run", True)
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
