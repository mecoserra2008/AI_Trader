"""COSTOPX shared pieces (IDEATION-16 2026-12-30e programme 4, charter v4): constants, guarded writes, the per-origin co-stop
aggregates, the trailing / expanding / block ratios, the forecast-error interval, verdict rules and the captured appends.

Ids: D-COSTOPX-0 (premise outputs), MEC-COSTOP-TRAIL (programme primary), TRT-COSTOP-XR (secondary), REP-COSTOP-L (later read),
D-COSTOP-FIXSET and D-COSTOP-CAP (exact checks). D-COSTOP-ERA belongs to KILLFUT (7aadd27) and is not registered here.

Measurement only. Inputs are read-only: REP-CORRST-BN's data/research/stresscorr/rep_rows.parquet (Binance bn1h), H-AUD-CORR's
data/research/gateaud/corr_rows.parquet (Bybit lake), VOVREP's data/research/vovrep/bn_daily.parquet (controls), V1CCOST's
data/research/v1ccost/er_fund.parquet (D-COSTOP-CAP) and the lake (Lake.read_asof; BTC stress clock and the later read). Derived
data go to data/research/costopx/ (guarded). Nothing is downloaded or deleted; config/, crates/, the lake, desk code, desk loops,
the engine and the frozen comparator code (gateaud, stresscorr, killfut, tftrait, crysess) are imported at most.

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
OUT = ROOT / "data" / "research" / "costopx"
CAP = OUT / "append"
R = ROOT / "data" / "research"
VERSION = "costopx.v1"
PROGRAMME = "COSTOPX"
SEED = 20261600
N_BOOT = 2000
H1 = 3_600_000
DAY = 86_400_000
WEEK = 7 * DAY


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


# ---- segments (fixed before any statistic)
CUT = ms(2026, 7, 1)
W_OUT = 720 * H1                            # an origin's outcome window (bars opening in [o, o + 720 h))
TRAIL_W = 52 * WEEK                         # trailing window: origins o with o + 720 h <= t and o > t - 720 h - 52 weeks
BLOCK = 13 * WEEK
GRID0 = ms(2022, 2, 7)                      # block grid anchor (Monday); blocks start GRID0 + k x 13 weeks
MIN_BLOCK_ORIGINS = 8
SEG_SPLIT = ms(2024, 1, 1)                  # era A = blocks starting before 2024-01-01 ("2022-2023"), era B after ("2024-2026H1")
BN_IS = (ms(2021, 4, 5), ms(2026, 5, 26))   # = stresscorr.common.REP_IS
BN_HO = (ms(2026, 7, 6), ms(2026, 11, 24))  # = stresscorr.common.REP_HO
BY_IS = (ms(2021, 1, 4), ms(2026, 5, 26))   # = gateaud.common.CORR_IS
BY_HO = (ms(2026, 7, 6), ms(2026, 11, 24))  # = gateaud.common.CORR_HO
LO, HI = math.log(0.8), math.log(1.25)
NW_LAG = 1                                  # Newey-West lag over 13-week blocks (adjacent trailing windows overlap)

# ---- TRT-COSTOP-XR (Binance)
TRT_R1 = ((ms(2021, 4, 5), ms(2023, 1, 1)), (ms(2023, 1, 1), ms(2025, 1, 1)))
TRT_R2 = ((ms(2025, 7, 7), ms(2026, 5, 26)), (ms(2026, 7, 6), ms(2026, 11, 24)))
TRT_MIN_ORIG = {"R1": (26, 26), "R2": (26, 15)}
TRT_MIN_DOWN = 100                          # BTC down hours summed over the coin-block's scored windows
TRT_TARGET, TRT_LB, TRT_CONTRA, TRT_LEVEL = 0.30, 0.10, 0.10, 0.10

# ---- REP-COSTOP-L (Bybit lake)
L_ORIGINS = (ms(2027, 1, 4), ms(2027, 6, 29))     # Monday origins 2027-01-04 .. 06-28 (= gateaud.common.CORR_L)
L_READ = ms(2027, 7, 30)                          # the last origin's 720 h window closes 2027-07-28
L_AS_OF = datetime(2027, 7, 30, 0, 0, tzinfo=UTC)
L_BAR = 0.86                                      # the 2021-22 level (D-COSTOP-ERA Binance 0.8614 / Bybit 0.8852)
L_MIN_ORIGINS = 20
L_MIN_COINS = 15

FAMILY = {"D-COSTOPX-0": "data_quality", "MEC-COSTOP-TRAIL": "DESKAUD", "TRT-COSTOP-XR": "TRAIT", "REP-COSTOP-L": "DESKAUD",
          "D-COSTOP-FIXSET": "DESKAUD", "D-COSTOP-CAP": "DESKAUD"}
PRIMARY = "MEC-COSTOP-TRAIL"
SECONDARIES = ("TRT-COSTOP-XR",)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def dt(t_ms: int) -> datetime:
    return datetime.fromtimestamp(int(t_ms) / 1000, UTC)


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/costopx" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/costopx/)")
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
        raise SystemExit("COSTOPX: premise.json missing (run the premise step D-COSTOPX-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        bad = [k for k, v in pr.get("checks", {}).items() if not v]
        raise SystemExit(f"COSTOPX: premise checks did not pass (RB-1): {bad}")
    return pr


# ============================================================================ co-stop arithmetic (unit-tested)
def ratio_of(cn, dn, cb, db) -> float:
    """Pooled co-stop ratio (sum cn / sum dn) / (sum cb / sum db); nan unless every sum is > 0 (killfut.costop.ratio_boot's
    point estimate)."""
    a, b, c, d = (float(np.sum(x)) for x in (cn, dn, cb, db))
    if b <= 0 or d <= 0 or c <= 0:
        return float("nan")
    return (a / b) / (c / d)


def window_ratio(o, cn, dn, cb, db, lo: int, hi: int) -> tuple[float, int]:
    """Pooled ratio over origins in [lo, hi) and the origin count."""
    o = np.asarray(o, np.int64)
    m = (o >= lo) & (o < hi)
    return ratio_of(cn[m], dn[m], cb[m], db[m]), int(m.sum())


def trailing(o, cn, dn, cb, db, t: int, weeks: int | None = 52) -> tuple[float, int]:
    """The forecast known at t: origins whose 720 h outcome window has closed (o + 720 h <= t); trailing = the last 52 weeks of
    such origins (o > t - 720 h - 52 weeks); weeks None = expanding (every closed origin)."""
    hi = t - W_OUT + 1
    lo = -(2 ** 62) if weeks is None else t - W_OUT - weeks * WEEK + 1
    return window_ratio(o, cn, dn, cb, db, lo, hi)


def blocks(first_origin: int, lo: int, hi: int) -> list[tuple[int, int]]:
    """13-week blocks [s, min(s + 13 w, hi)) on the grid GRID0 + k x 13 weeks, the first one starting once a full 52-week
    trailing window of closed origins exists (s >= first_origin + 52 w + 720 h), clipped to [lo, hi)."""
    out = []
    s = GRID0
    while s < hi:
        if s >= max(lo, first_origin + TRAIL_W + W_OUT):
            out.append((s, min(s + BLOCK, hi)))
        s += BLOCK
    return out


def t_ppf95(df: int) -> float:
    from scipy import stats

    return float(stats.t.ppf(0.95, df))


def hac_se(x: np.ndarray, lag: int = NW_LAG) -> float:
    x = np.asarray(x, float)
    n = len(x)
    if n < 3:
        return float("nan")
    e = x - x.mean()
    s = float(e @ e) / n
    for j in range(1, min(lag, n - 1) + 1):
        s += 2 * (1 - j / (lag + 1)) * float(e[j:] @ e[:-j]) / n
    return math.sqrt(max(s, 0.0) / n)


def band_interval(e: np.ndarray, seed: int, B: int = N_BOOT, lo: float = LO, hi: float = HI) -> dict:
    """MEC-COSTOP-TRAIL's interval for the mean log forecast error over blocks: (i) mean +- t(0.95, n - 1) x Newey-West SE (lag 1);
    (ii) the 5 / 95 % quantiles of the block-resampled mean (iid over blocks, B draws). inside iff both intervals lie inside
    [lo, hi]; outside iff both lie wholly outside on the same side. p_band (analytic companion) = TOST with the HAC SE and t(n-1)."""
    from scipy import stats

    e = np.asarray(e, float)
    e = e[np.isfinite(e)]
    n = len(e)
    if n < 3:
        return {"n": n, "mean": float(e.mean()) if n else None, "inside": False, "outside": False, "side": None}
    m, se = float(e.mean()), hac_se(e)
    tq = t_ppf95(n - 1)
    ci_t = [m - tq * se, m + tq * se]
    rng = np.random.default_rng(seed)
    bm = np.array([e[rng.integers(0, n, n)].mean() for _ in range(B)])
    ci_b = [float(np.quantile(bm, 0.05)), float(np.quantile(bm, 0.95))]
    inside = bool(ci_t[0] > lo and ci_t[1] < hi and ci_b[0] > lo and ci_b[1] < hi)
    below = bool(ci_t[1] < lo and ci_b[1] < lo)
    above = bool(ci_t[0] > hi and ci_b[0] > hi)
    p_band = None
    if se > 0:
        p_band = float(max(stats.t.sf((m - lo) / se, n - 1), stats.t.sf((hi - m) / se, n - 1)))
    p_boot = float(max((1 + np.sum(bm <= lo)) / (B + 1), (1 + np.sum(bm >= hi)) / (B + 1)))
    return {"n": n, "mean": m, "sd": float(e.std(ddof=1)), "hac_se": se, "ci90_t": ci_t, "ci90_boot": ci_b, "p_band_t": p_band, "p_band_boot": p_boot,
            "decisive_p": None if p_band is None else max(p_band, p_boot), "inside": inside, "outside": bool(below or above),
            "side": "below" if below else ("above" if above else None)}


def dm_test(e_a: np.ndarray, e_b: np.ndarray) -> dict:
    """Diebold-Mariano on absolute log errors: d = |e_b| - |e_a| (> 0: a is better); Newey-West lag 1, t(n - 1), one-sided."""
    from scipy import stats

    d = np.abs(np.asarray(e_b, float)) - np.abs(np.asarray(e_a, float))
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 3:
        return {"n": n, "mean_d": float(d.mean()) if n else None, "p_a_better": None, "p_b_better": None}
    se = hac_se(d)
    t = float(d.mean() / se) if se > 0 else float("inf") * np.sign(d.mean())
    return {"n": n, "mean_d": float(d.mean()), "se": se, "t": t, "p_a_better": float(stats.t.sf(t, n - 1)), "p_b_better": float(stats.t.cdf(t, n - 1))}


def trail_cell(o, cn, dn, cb, db, blks: list[tuple[int, int]], seed: int) -> dict:
    """One venue x era cell of MEC-COSTOP-TRAIL. Per block: F (trailing 52 w), X (expanding), Y (block ratio); e = ln F / Y,
    ex = ln X / Y. pass iff the mean-error interval is inside the band and MAE(e) < MAE(ex) (point); contradicts iff the interval
    lies wholly outside the band on one side; fewer than 3 scored blocks: neither."""
    rows = []
    for s, t in blks:
        Y, ny = window_ratio(o, cn, dn, cb, db, s, t)
        if ny < MIN_BLOCK_ORIGINS:
            continue
        F, nf = trailing(o, cn, dn, cb, db, s, 52)
        X, nx = trailing(o, cn, dn, cb, db, s, None)
        rows.append({"start": iso(s), "end": iso(t), "origins": ny, "Y": Y, "F_trail": F, "n_trail": nf, "F_exp": X, "n_exp": nx,
                     "e_trail": math.log(F / Y) if F > 0 and Y > 0 else float("nan"), "e_exp": math.log(X / Y) if X > 0 and Y > 0 else float("nan")})
    e = np.array([r["e_trail"] for r in rows], float)
    ex = np.array([r["e_exp"] for r in rows], float)
    ok = np.isfinite(e) & np.isfinite(ex)
    bi = band_interval(e[ok], seed)
    mae_t, mae_x = (float(np.mean(np.abs(e[ok]))) if ok.any() else None), (float(np.mean(np.abs(ex[ok]))) if ok.any() else None)
    dm = dm_test(e[ok], ex[ok])
    n = int(ok.sum())
    passed = bool(n >= 3 and bi["inside"] and mae_t is not None and mae_t < mae_x)
    return {"blocks": rows, "n_blocks": n, "interval": bi, "mae_trail": mae_t, "mae_exp": mae_x, "dm": dm, "pass": passed,
            "contra": bool(n >= 3 and bi["outside"]), "decisive_p": bi.get("decisive_p")}


def ho_cell(o, cn, dn, cb, db, lo: int, hi: int, seed: int, B: int = N_BOOT) -> dict:
    """MEC-COSTOP-TRAIL's clean_holdout cell: F (trailing 52 w) and X (expanding) at the first HO origin against the pooled HO ratio
    Y; interval of e = ln F / Y from the circular block bootstrap of the HO origins (stresscorr.common.circ_block_index, block
    min(8, T // 4); F fixed). pass iff the 90 % interval lies inside the band and |e| < |ex|; contradicts iff wholly outside."""
    from ai_trader.research.stresscorr import common as SC

    o = np.asarray(o, np.int64)
    m = (o >= lo) & (o < hi)
    F, nf = trailing(o, cn, dn, cb, db, lo, 52)
    X, nx = trailing(o, cn, dn, cb, db, lo, None)
    a, b, c, d = cn[m], dn[m], cb[m], db[m]
    T = int(m.sum())
    Y = ratio_of(a, b, c, d)
    if T < 5 or not (F > 0 and Y > 0):
        return {"origins": T, "pass": False, "contra": False, "decisive_p": None}
    L = SC.block_len(T)
    rng = np.random.default_rng(seed)
    ys = np.full(B, np.nan)
    for k in range(B):
        ix = SC.circ_block_index(T, L, rng)
        ys[k] = ratio_of(a[ix], b[ix], c[ix], d[ix])
    ys = ys[np.isfinite(ys) & (ys > 0)]
    es = np.log(F / ys)
    ci = [float(np.quantile(es, 0.05)), float(np.quantile(es, 0.95))]
    e, ex = math.log(F / Y), math.log(X / Y)
    p_band = float(max((1 + np.sum(es <= LO)) / (len(es) + 1), (1 + np.sum(es >= HI)) / (len(es) + 1)))
    inside = bool(ci[0] > LO and ci[1] < HI)
    below, above = ci[1] < LO, ci[0] > HI
    return {"origins": T, "block": L, "Y": Y, "F_trail": F, "n_trail": nf, "F_exp": X, "n_exp": nx, "e_trail": e, "e_exp": ex, "ci90": ci,
            "p_band": p_band, "pass": bool(inside and abs(e) < abs(ex)), "contra": bool(below or above),
            "side": "below" if below else ("above" if above else None), "decisive_p": p_band}


def std_verdict(is_pass: bool, is_contra: bool, ho_pass: bool, ho_contra: bool) -> tuple[str, str, str]:
    """STD rule: llm_in_sample supports iff it passes, contradicts iff it contradicts; clean_holdout supports iff llm_in_sample
    supports and the holdout passes, contradicts iff the holdout contradicts; overall supports iff both support, contradicts iff
    either contradicts, else inconclusive."""
    vi = "supports" if is_pass else ("contradicts" if is_contra else "inconclusive")
    vh = "supports" if (is_pass and ho_pass) else ("contradicts" if ho_contra else "inconclusive")
    ov = "supports" if (vi == "supports" and vh == "supports") else ("contradicts" if "contradicts" in (vi, vh) else "inconclusive")
    return vi, vh, ov


def trt_rule(t: dict) -> dict:
    """TRT-COSTOP-XR per row: pass iff rho >= 0.3 and the coin-bootstrap P*(rho* <= 0.1) < 0.10; fail iff the bootstrap 95th
    percentile and the Fisher one-sided ub95 are both below 0.1; fewer than 10 units: neither. Decisive p = the bootstrap
    P*(rho* <= 0.1); analytic companion = Fisher P(rho <= 0.1)."""
    rho = t.get("rho")
    if rho is None or not np.isfinite(rho):
        return {"pass": False, "fail": False, "decisive_p": None, "decisive_p_analytic": None}
    bs, fl, fc = t.get("boot", {}), t.get("fisher_lb", {}), t.get("fisher_contra", {})
    dp, da = bs.get("p_le_bar"), fl.get("p_le_bar")
    ok = bool(rho >= TRT_TARGET and dp is not None and dp < TRT_LEVEL)
    fail = bool(bs.get("p95") is not None and bs["p95"] < TRT_CONTRA and fc.get("ub95") is not None and fc["ub95"] < TRT_CONTRA)
    return {"pass": ok, "fail": fail, "decisive_p": dp, "decisive_p_analytic": da}


def trt_test(g1, X1, g2, X2, seed: int, reps: int = N_BOOT, n_perm: int = 10_000) -> dict:
    """tftrait.common.halves_trait (SIGAUD's partial Spearman of within-block OLS residuals on [1, controls]; coin bootstrap with
    residuals recomputed per draw; residual permutation p; Fisher companions SE sqrt(1.06 / (n - 3 - k))) at target 0.3, lower
    bar 0.1, contradiction bar 0.1; then trt_rule."""
    from ai_trader.research.tftrait.common import halves_trait

    t = halves_trait(g1, X1, g2, X2, TRT_TARGET, TRT_CONTRA, lb_bar=TRT_LB, reps=reps, n_perm=n_perm, seed=seed)
    return t | trt_rule(t)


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


def norm_cdf(x: float) -> float:
    return float(0.5 * math.erfc(-x / math.sqrt(2.0)))


# ============================================================================ origin's registry and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import subprocess

    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("COSTOPX",)) -> dict:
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
