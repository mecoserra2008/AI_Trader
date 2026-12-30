"""FUTCARRY shared pieces (IDEATION-17 2026-12-30f programme 8, charter v4): constants, the pure carry / roll / effective-number
helpers (unit-tested in tests/test_futcarry.py), guarded writes, the RB-1 gate and the captured appends to the shared files.

Ids: D-FUTCARRY-P (premise, which contains the exact check D-CME-ROLL), MEC-CMEPERP-CARRY (primary, mechanical), D-FUT-NEFF
(exact check, descriptive) and, when the premise's holdout power is below 0.5, the IP-1 later read MEC-CMEPERP-CARRY-L.

This is a COST measurement for the book (which venue is cheaper to hold long BTC through: the CME front month or the Bybit
perp), not a carry strategy: nothing is long one venue and short the other, no position is sized on the basis, and the answer
only prices a holding cost that a server-package trend sleeve would pay on either venue.

Measurement only. Inputs are read-only:
  * data/research/cotx/raw/BTC_F.parquet (yfinance BTC=F, the continuous CME front month, daily; the only CME BTC price series
    on disk: no contract-level settlements, no open interest, no intraday CME bars; trendsr/forward/raw/BTC_F.parquet is the
    daily-refreshed copy of the same series used by the later read);
  * the lake (Lake.read_asof, as of AS_OF): Bybit BTCUSDT LAST 1h and 5m bars and Bybit BTCUSDT funding; Deribit BTC perp
    funding (alt_series deribit perp_funding_1h; arm);
  * data/research/xfund/ (XFUND's CME observations, read for the RB-1 reproduction), data/research/v1ccost/er_fund.parquet;
  * data/research/trendsr/{inst_net_V0,nav_V0,daily_futures}.parquet, TRENDSR's roll frames and data/raw/ext/IDX_VIX*_1d
    (D-FUT-NEFF); data/research/bookx streams (the RB-1 reproduction of D-BOOKX-FAM's eigen numbers).
Derived data go to data/research/futcarry/ (guarded, < 20 MB). Nothing is downloaded or deleted. config/, crates/, the lake,
desk loops, the engine and pinned / frozen functions (xfund, v1ccost, dbtfund, ideation14.book, trendsr) are imported at most,
never edited. The option history is never opened.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import subprocess
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "futcarry"
CAP = OUT / "append"
BTC_F = ROOT / "data" / "research" / "cotx" / "raw" / "BTC_F.parquet"
BTC_F_FWD = ROOT / "data" / "research" / "trendsr" / "forward" / "raw" / "BTC_F.parquet"
VERSION = "futcarry.v1"
PROGRAMME = "FUTCARRY"
SEED = 20261880
CT = ZoneInfo("America/Chicago")
LON = ZoneInfo("Europe/London")
H1 = 3_600_000
M5 = 300_000
DAY = 86_400_000
AS_OF = datetime(2026, 12, 30, 0, 0, tzinfo=UTC)          # every lake read of this programme (rows known by then)
FORBIDDEN = ("data/research/options", "data/research/deribit_ticks", "data/lake/")
CUT = "2026-07-01"                                          # research.knowledge_cutoff

# ---------------------------------------------------------------------------------------------- MEC-CMEPERP-CARRY
PERP = "BTCUSDT"
ERAS = {"E1": ("2020-04-01", "2023-01-01"), "E2": ("2023-01-01", "2025-07-01")}
GAP = ("2025-07-01", CUT)                                   # reported, no verdict weight
HO = (CUT, "2026-12-23")                                    # cotx/raw BTC_F ends 2026-12-22
THRESH = 0.02                                               # H1: CME costs more than the perp by > 2 %/yr
EFFECT = 0.04                                               # pre-stated effect for IP-1 power (twice the threshold)
N_BOOT = 10_000
BAD = 0.10                                                  # |ln(F / P)| > 10 %: bad print (XFUND's guard)
MINUTES_CT = tuple((h, m) for h in range(12, 17) for m in range(0, 60, 5)) + ((17, 0),)   # D-CME-ROLL candidate settle minutes
ROLL_K = tuple(range(-6, 5))                                # trading-day offsets around the CME last trading day examined
LATER = ("2027-01-01", "2028-01-01")                        # MEC-CMEPERP-CARRY-L (if registered)
LATER_READ = "2028-01-10"

# ---------------------------------------------------------------------------------------------- D-FUT-NEFF
NEFF_ERAS = {"N1": ("2005-01-01", "2013-01-01"), "N2": ("2013-01-01", "2025-07-01"), "NGAP": ("2025-07-01", CUT),
             "NHO": (CUT, "2026-12-23")}
VIX_FROM = "2006-07-17"                                     # IDX_VIX3M starts here
MIN_ACTIVE_W = {"N1": 104, "N2": 104, "NGAP": 26, "NHO": 15}   # weeks with a nonzero P&L inside the era

FAMILY = {"D-FUTCARRY-P": "DESKAUD", "MEC-CMEPERP-CARRY": "DESKAUD", "D-FUT-NEFF": "DESKAUD", "MEC-CMEPERP-CARRY-L": "DESKAUD"}
LEDGER = {"DESKAUD": "FORECAST"}
SEG_NAME = {"IS": "llm_in_sample", "HO": "clean_holdout"}


# ============================================================================ calendar helpers (unit-tested)
def easter(y: int) -> date:
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    mo = (h + l_ - 7 * m + 114) // 31
    da = ((h + l_ - 7 * m + 114) % 31) + 1
    return date(y, mo, da)


def cme_ltd(y: int, m: int) -> date:
    """CME BTC last trading day: last Friday of the month, moved to the preceding business day if it is Good Friday, Dec 25 or
    Jan 1 (strange1.common.cme_last_trading_day's registered rule, restated so the frozen copy is pinned here)."""
    nxt = date(y + (m == 12), m % 12 + 1, 1)
    d = nxt - timedelta(days=1)
    while d.weekday() != 4:
        d -= timedelta(days=1)
    hol = {easter(y) - timedelta(days=2), date(y, 12, 25), date(y, 1, 1)}
    while d in hol or d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def front_expiry(d: date, strict: bool = True) -> date:
    """First CME last trading day after d (strictly after if strict, else on or after)."""
    y, m = d.year, d.month
    for _ in range(3):
        e = cme_ltd(y, m)
        if e > d or (not strict and e == d):
            return e
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    raise ValueError(d)


def settle_ms(d: date, hm: tuple[int, int]) -> int:
    """UTC epoch ms of the CT wall-clock minute hm on trade date d (DST handled by zoneinfo)."""
    return int(datetime.combine(d, time(*hm), CT).astimezone(UTC).timestamp() * 1000)


def era_of(ds: str, eras: dict | None = None) -> str | None:
    for e, (a, b) in (eras or ERAS).items():
        if a <= ds < b:
            return e
    if eras is None:
        if GAP[0] <= ds < GAP[1]:
            return "GAP"
        if HO[0] <= ds < HO[1]:
            return "HO"
    return None


# ============================================================================ the carry metric (pure, unit-tested)
def interval_funding(ft: np.ndarray, fr: np.ndarray, t0: np.ndarray, t1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sum and count of funding settlements with t0 < ts <= t1 (positive rate = longs pay)."""
    cs = np.concatenate([[0.0], np.cumsum(fr)])
    i0 = np.searchsorted(ft, t0, side="right")
    i1 = np.searchsorted(ft, t1, side="right")
    return cs[i1] - cs[i0], (i1 - i0).astype(np.int64)


def carry_intervals(t: np.ndarray, x: np.ndarray, contract: np.ndarray, valid: np.ndarray, ft: np.ndarray, fr: np.ndarray) -> dict:
    """Consecutive valid observations (t[i-1], t[i]] on the same contract: c = -(x[i] - x[i-1]) - funding in the interval, the
    extra cost of holding long BTC through the CME front month instead of the perp (fraction of notional), x = ln(F / P).
    Elapsed calendar days e. Intervals that cross a contract change, or touch an invalid row, are dropped."""
    i = np.arange(1, len(t))
    keep = valid[i] & valid[i - 1] & (contract[i] == contract[i - 1])
    i = i[keep]
    f, n = interval_funding(ft, fr, t[i - 1], t[i])
    return {"i": i, "t0": t[i - 1], "t1": t[i], "dx": x[i] - x[i - 1], "fund": f, "n_fund": n,
            "c": -(x[i] - x[i - 1]) - f, "e": (t[i] - t[i - 1]) / DAY}


def ann_rate(c: np.ndarray, e: np.ndarray) -> float:
    """Annualised ratio of sums: 365 x sum(c) / sum(e) (fraction per year)."""
    s = float(np.sum(e))
    return 365.0 * float(np.sum(c)) / s if s > 0 else float("nan")


def month_key(t_ms: np.ndarray) -> np.ndarray:
    d = (np.asarray(t_ms, dtype=np.int64) // DAY).astype("datetime64[D]")
    return d.astype("datetime64[M]").astype(np.int64)


def cluster_boot(c: np.ndarray, e: np.ndarray, cl: np.ndarray, B: int, seed: int) -> np.ndarray:
    """Cluster (month) bootstrap of ann_rate: resample clusters with replacement, B draws."""
    u, inv = np.unique(cl, return_inverse=True)
    G = len(u)
    if G < 2:
        return np.full(B, np.nan)
    sc = np.bincount(inv, weights=c, minlength=G)
    se = np.bincount(inv, weights=e, minlength=G)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(B, G))
    num = sc[idx].sum(1)
    den = se[idx].sum(1)
    return 365.0 * num / den


def nw_se_ratio(c: np.ndarray, e: np.ndarray, lag: int = 10) -> float:
    """Newey-West (Bartlett) SE of ann_rate by the delta method on z = c - m e (time order kept)."""
    n = len(c)
    if n < 10:
        return float("nan")
    m = np.sum(c) / np.sum(e)
    z = c - m * e
    g0 = float(z @ z) / n
    s = g0
    for k in range(1, min(lag, n - 1) + 1):
        s += 2 * (1 - k / (lag + 1)) * float(z[k:] @ z[:-k]) / n
    se_m = math.sqrt(max(s, 0.0) * n) / np.sum(e)
    return 365.0 * se_m


def cr1_interval(c: np.ndarray, e: np.ndarray, cl: np.ndarray, level: float = 0.90) -> tuple[float, float, float, int]:
    """Cluster-robust (CR1) SE of ann_rate by the delta method, with a t(G - 1) two-sided interval at `level`."""
    from scipy.stats import t as tdist

    u, inv = np.unique(cl, return_inverse=True)
    G = len(u)
    if G < 2:
        return float("nan"), float("nan"), float("nan"), G
    m = np.sum(c) / np.sum(e)
    zg = np.bincount(inv, weights=c - m * e, minlength=G)
    se = 365.0 * math.sqrt(G / (G - 1) * float(zg @ zg)) / float(np.sum(e))
    q = float(tdist.ppf(0.5 + level / 2, G - 1))
    return se, 365.0 * m - q * se, 365.0 * m + q * se, G


def cell(c: np.ndarray, e: np.ndarray, t1: np.ndarray, seed: int, B: int = N_BOOT, thresh: float = THRESH) -> dict:
    """Era cell: annualised mean; month-cluster bootstrap 90 % interval (5th / 95th percentiles) and the CR1 t(G - 1) 90 %
    interval (both month clusters; the t interval guards the bootstrap's small-G undercoverage, premise PS-1(d)); NW companion.
    pass iff mean > thresh and both lower bounds > 0; contra iff both upper bounds < 0."""
    if len(c) < 20:
        return {"n": int(len(c)), "pass": False, "contra": False, "mean": None}
    m = ann_rate(c, e)
    mk = month_key(t1)
    bs = cluster_boot(c, e, mk, B, seed)
    lb, ub = float(np.nanpercentile(bs, 5)), float(np.nanpercentile(bs, 95))
    se_c, lbt, ubt, G = cr1_interval(c, e, mk)
    se = nw_se_ratio(c, e)
    return {"n": int(len(c)), "months": int(G), "days": float(np.sum(e)), "mean": m, "lb90": lb, "ub90": ub,
            "cr1_se": se_c, "lb90_t": lbt, "ub90_t": ubt,
            "boot_sd": float(np.nanstd(bs, ddof=1)), "p_boot_gt0": float((np.sum(bs <= 0) + 1) / (B + 1)),
            "p_boot_gt_thresh": float((np.sum(bs <= thresh) + 1) / (B + 1)), "nw_se": se,
            "nw_t": m / se if se and se > 0 else None, "pass": bool(m > thresh and lb > 0 and lbt > 0), "contra": bool(ub < 0 and ubt < 0)}


def verdicts(cells: dict, is_eras=("E1", "E2")) -> dict:
    """Registered rule: IS supports iff every IS era passes (mean > 2 %/yr and lb90 > 0); contradicts iff some IS era has
    ub90 < 0; else inconclusive. HO supports iff IS supports and HO passes; contradicts iff HO's ub90 < 0; else inconclusive."""
    isc = [cells.get(e) or {} for e in is_eras]
    v_is = "supports" if all(x.get("pass") for x in isc) else ("contradicts" if any(x.get("contra") for x in isc) else "inconclusive")
    h = cells.get("HO") or {}
    v_ho = "supports" if (v_is == "supports" and h.get("pass")) else ("contradicts" if h.get("contra") else "inconclusive")
    return {"llm_in_sample": v_is, "clean_holdout": v_ho}


# ============================================================================ effective number (pure; ideation14.book._eig_neff's definitions)
def eig_neff(rho: np.ndarray) -> dict:
    """Participation ratio (sum lam)^2 / sum lam^2, entropy exp(H(lam / sum lam)) and n / (1 + (n - 1) mean rho) of a correlation
    matrix made positive semi-definite by eigenvalue clipping (as D-BOOKX-FAM)."""
    w, v = np.linalg.eigh(rho)
    w = np.clip(w, 1e-6, None)
    R = (v * w) @ v.T
    d = np.sqrt(np.diag(R))
    R = R / np.outer(d, d)
    lam = np.clip(np.linalg.eigvalsh(R), 0, None)
    p = lam / lam.sum()
    n = rho.shape[0]
    mo = float(rho[np.triu_indices_from(rho, 1)].mean()) if n > 1 else 0.0
    return {"n": int(n), "participation_ratio": float(lam.sum() ** 2 / (lam ** 2).sum()), "entropy_neff": float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum())),
            "avg_corr_neff": float(n / (1 + (n - 1) * mo)), "mean_offdiag_rho": mo, "top_eig_share": float(lam.max() / lam.sum())}


# ============================================================================ IO, hashes, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/futcarry" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/futcarry/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def check_read(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "data/research/options" in s or "deribit_ticks" in s:
        raise PermissionError(f"FUTCARRY never opens the option history ({p})")
    return Path(p)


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
    if isinstance(x, (datetime, date)):
        return x.isoformat()
    return x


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
    """RB-1: refuse to run a test before premise.json exists with every check passed and the input files unchanged."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("FUTCARRY: premise.json missing (run the premise step D-FUTCARRY-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        bad = [k for k, v in pr.get("checks", {}).items() if not v]
        raise SystemExit(f"FUTCARRY: premise checks did not pass (RB-1): {bad}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"FUTCARRY: input {rel} changed since the premise (RB-1)")
    return pr


def holm(p: dict) -> dict:
    items = sorted((v, k) for k, v in p.items() if v is not None and np.isfinite(v))
    out, run = {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (len(items) - i) * v))
        out[k] = run
    return {k: out.get(k) for k in p}


def sidak(p, n: int):
    if p is None or not np.isfinite(p):
        return None
    return float(1 - (1 - min(max(p, 0.0), 1.0)) ** max(int(n), 1))


def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


# ============================================================================ origin's registry and captured appends
def origin_text(rel: str, rev: str = "origin/main") -> str:
    return subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")


def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev)).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("FUTCARRY",)) -> dict:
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


def ledger_root() -> Path:
    root = OUT / "ledger_root"
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml"):
        p = guard(root / rel)
        p.write_text(origin_text(rel), encoding="utf-8", newline="\n")
    return root


def n_trials(family: str, as_of: str = "2026-12-30") -> int:
    from ai_trader.research import ledger as L

    return L.n_trials(family, as_of=as_of, root=ledger_root())


def ledger_family(label: str) -> str:
    from ai_trader.research import ledger as L

    return L.family_of(label, root=ledger_root())
