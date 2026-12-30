"""FUNDTOT shared pieces (IDEATION-15 2026-12-30d programme 4, charter v4): constants, guarded writes, the total-calibration
fit, the ratio-of-sums cluster bootstrap and band rule, the rolling funding term's statistic, verdict rules and the captured
appends.

Ids: D-FUNDTOT-0 (premise outputs), D-BNFUND21-QA (Binance 2021-22 funding QA), OSA-FPHI-TOTAL (programme primary),
OSA-ERFUND-ROLL (secondary) and the later read OSA-FPHI-TOTAL-L.

Measurement only. Inputs are read-only: FUNDDECAY's stored Bybit allperp panel (data/research/funddecay/eligible.parquet,
checked against the allperp manifest and partly rebuilt from raw), REPL-2b's Binance origins
(data/research/repl2b/fread_bn_origins.parquet, partly rebuilt from raw), FUNDDECAY's Deribit rows (dbt_rows.parquet),
V1CCOST's per-trade funding (data/research/v1ccost/er_fund.parquet) and TRENDCOST's erfc table (reproduction only); for the
later read only, the lake (Lake.read_asof) or a refreshed allperp. Derived data go to data/research/fundtot/ (guarded).
Nothing is downloaded or deleted. config/, crates/, the lake, desk code (desk/xs.py is imported, never edited), desk loops,
the engine and the frozen comparator code (readaud.fread, funddecay, repl2b, trendcost, deskaud2) are imported at most.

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
OUT = ROOT / "data" / "research" / "fundtot"
CAP = OUT / "append"
VERSION = "fundtot.v1"
PROGRAMME = "FUNDTOT"
SEED = 20261400
N_BOOT = 2000
H1 = 3_600_000
DAY = 86_400_000
WEEK = 7 * DAY


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


# ---- segments (fixed before any statistic)
CUT = ms(2026, 7, 1)                        # research.knowledge_cutoff: llm_in_sample < CUT <= clean_holdout
# OSA-FPHI-TOTAL: fit on FUNDDECAY's Bybit IS segment (origins 2025-03-01 .. 2026-06-24); verdict segments on Binance
BN_EARLY = (ms(2021, 4, 1), ms(2022, 12, 31))   # llm_in_sample: Binance's 2021-04 .. 2022 mania-and-bear regime (00:00 origins)
BN_MID = (ms(2023, 1, 1), ms(2026, 6, 24))      # arm (information): H-AUD-DECAY's sample period, t + 7 d <= CUT
BN_HO = (CUT, ms(2026, 11, 23))                 # clean_holdout: repl2b's last Binance origin with a full 7 d of prints
PHI_DESK = 0.85
PHI_MED = 0.40                                  # OSA-FPHI-REFIT's median-calibrated phi (comparator)
PHI_GRID = np.round(np.arange(1, 100) / 100.0, 2)
LO, HI = math.log(0.8), math.log(1.25)
BREAK_EVEN = math.log(1 / 0.8)                  # the funding term in E[R] moving by >= 20 %
MIN_ROWS = 30

# ---- OSA-ERFUND-ROLL
ROLL_DAYS = 365
MIN_HIST = 30                                   # closed same-side trades needed in a window (else no forecast; counted)
LO_R, HI_R = math.log(0.67), math.log(1.5)
ERA1 = (ms(2021, 1, 1), ms(2024, 1, 1))         # llm_in_sample era 1: entries 2021-01-01 .. 2023-12-31
ERA2 = (ms(2024, 1, 1), CUT)                    # llm_in_sample era 2: entries 2024-01-01 .. 2026-06-30
HO_R = (CUT, ms(2027, 1, 1))                    # clean_holdout: entries from 2026-07-01 (er_fund ends 2026-12-27)
BLOCK_WEEKS = 4.0                               # stationary bootstrap of entry weeks (AUD-ER-FUND / OSA-ERFUND-FC); 13 is an arm

# ---- later read OSA-FPHI-TOTAL-L
TOTAL_L = (ms(2027, 1, 4), ms(2027, 6, 23))     # 00:00 origins; t + 7 d <= 2027-06-30
TOTAL_L_READ = ms(2027, 7, 1)
TOTAL_L_AS_OF = datetime(2027, 7, 1, 0, 0, tzinfo=UTC)
LAKE_FROM = ms(2026, 9, 1)                      # lake prints read from (90-day windows for the first origin)
MIN_ROWS_L = 300
MIN_DAYS_L = 60
MIN_ALLPERP_L = 300

FAMILY = {"D-FUNDTOT-0": "data_quality", "D-BNFUND21-QA": "data_quality", "OSA-FPHI-TOTAL": "DESKAUD", "OSA-ERFUND-ROLL": "DESKAUD",
          "OSA-FPHI-TOTAL-L": "DESKAUD"}
PRIMARY = "OSA-FPHI-TOTAL"
SECONDARIES = ("OSA-ERFUND-ROLL",)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/fundtot" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/fundtot/)")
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


def file_sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gate() -> dict:
    """RB-1: refuse to run a test before premise.json exists with every check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("FUNDTOT: premise.json missing (run the premise step D-FUNDTOT-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        bad = [k for k, v in pr.get("checks", {}).items() if not v]
        raise SystemExit(f"FUNDTOT: premise checks did not pass (RB-1): {bad}")
    return pr


# ============================================================================ total calibration (unit-tested)
def cost(last, mu, iv, hours: float, phi) -> np.ndarray:
    """Payer-side printed cost s x desk.xs.decay_cost(last, mu, iv, hours, phi) (funddecay.common.decay_sum, reproduced)."""
    from ai_trader.research.funddecay.common import decay_sum

    last = np.asarray(last, float)
    return np.sign(last) * decay_sum(last, mu, iv, hours, phi)


def log_total(real_payer, e) -> float:
    """ln(sum realised payer funding / sum printed cost); nan unless both sums are > 0."""
    a, b = float(np.sum(real_payer)), float(np.sum(e))
    return math.log(a / b) if a > 0 and b > 0 else float("nan")


def total_fit(real, last, mu, iv, hours: float = 24.0, grid=PHI_GRID) -> dict:
    """Total calibration on a fixed population (the rows given; registered: D(0.85)): phi_T = argmin over the grid of
    |ln(sum s real / sum E(phi))|, E(phi) = s x decay_sum(phi), rows whose cost is <= 0 under phi kept (they enter the sum
    with their sign). Ties go to the phi nearest 0.85, then the smaller. edge = a grid end (TW-1: a failed tuning)."""
    last = np.asarray(last, float)
    if len(last) < MIN_ROWS:
        return {"phi": None, "edge": None, "objective": None, "n": int(len(last))}
    s = np.sign(last)
    R = float(np.sum(s * np.asarray(real, float)))
    tot = np.array([float(np.sum(cost(last, mu, iv, hours, p))) for p in grid])
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.where((tot > 0) & (R > 0), np.log(np.where(R > 0, R, 1.0) / np.where(tot > 0, tot, 1.0)), np.nan)
    obj = np.abs(lr)
    if not np.isfinite(obj).any():
        return {"phi": None, "edge": None, "objective": None, "n": int(len(last)), "curve": [None] * len(grid)}
    best = np.nanmin(obj)
    cand = [k for k in range(len(grid)) if np.isfinite(obj[k]) and obj[k] <= best + 1e-15]
    k = min(cand, key=lambda q: (abs(grid[q] - PHI_DESK), grid[q]))
    return {"phi": float(grid[k]), "edge": bool(k in (0, len(grid) - 1)), "objective": float(obj[k]), "log_total": float(lr[k]), "n": int(len(last)),
            "curve": [float(v) if np.isfinite(v) else None for v in lr]}


def cluster_sums(v, g) -> tuple[np.ndarray, np.ndarray]:
    _, inv = np.unique(np.asarray(g), return_inverse=True)
    G = int(inv.max()) + 1 if len(inv) else 0
    return inv, np.bincount(inv, weights=np.asarray(v, float), minlength=G)


def ratio_boot(num, den, g, B: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Cluster bootstrap (whole clusters with replacement) of ln(sum num / sum den); nan where a draw's sums are not > 0."""
    _, sn = cluster_sums(num, g)
    _, sd = cluster_sums(den, g)
    G = len(sn)
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for b in range(B):
        w = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
        a, c = float(w @ sn), float(w @ sd)
        out[b] = math.log(a / c) if a > 0 and c > 0 else np.nan
    return out


def delta_se(num, den, g) -> float:
    """Cluster-robust (CR1) delta-method SE of ln(sum num / sum den): u_c = num_c / sum num - den_c / sum den."""
    _, sn = cluster_sums(num, g)
    _, sd = cluster_sums(den, g)
    G = len(sn)
    SN, SD = sn.sum(), sd.sum()
    if G < 2 or SN <= 0 or SD <= 0:
        return float("nan")
    u = sn / SN - sd / SD
    return float(math.sqrt(G / (G - 1) * float(u @ u)))


def norm_sf(z: float) -> float:
    return float(0.5 * math.erfc(z / math.sqrt(2.0)))


def band_test(num, den, g, lo: float = LO, hi: float = HI, B: int = N_BOOT, seed: int = SEED) -> dict:
    """Equivalence of L = ln(sum num / sum den) to the band [lo, hi] under one clustering. Bootstrap: ci90 = 5 / 95 %
    quantiles of L*; p_lo = (1 + #{L* <= lo or undefined}) / (B + 1), p_hi = (1 + #{L* >= hi or undefined}) / (B + 1),
    p_band = max (two one-sided tests; an undefined draw counts against both sides). Analytic companion: the CR1 delta SE,
    p = max(P(Z >= (L - lo) / se), P(Z >= (hi - L) / se)) complemented, i.e. TOST z."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    n = len(num)
    L = log_total(num, den)
    if n < MIN_ROWS or not np.isfinite(L):
        return {"n": n, "L": L, "ok": False, "p_band": None, "ci90": None}
    Ls = ratio_boot(num, den, g, B, seed)
    bad = ~np.isfinite(Ls)
    p_lo = (1 + int(np.sum(bad | (Ls <= lo)))) / (B + 1)
    p_hi = (1 + int(np.sum(bad | (Ls >= hi)))) / (B + 1)
    q = np.where(bad, np.nan, Ls)
    fin = q[np.isfinite(q)]
    ci = [float(np.quantile(fin, 0.05)), float(np.quantile(fin, 0.95))] if len(fin) == B else \
        [float(np.quantile(np.where(bad, -np.inf, Ls), 0.05)), float(np.quantile(np.where(bad, np.inf, Ls), 0.95))]
    se = delta_se(num, den, g)
    pa = None
    if np.isfinite(se) and se > 0:
        pa = max(norm_sf((L - lo) / se), norm_sf((hi - L) / se))
    return {"n": n, "clusters": int(len(np.unique(g))), "L": L, "ratio": math.exp(L), "ci90": ci, "boot_se": float(np.std(fin, ddof=1)) if len(fin) > 2 else None,
            "delta_se": se, "undefined_draws": int(bad.sum()), "p_lo": p_lo, "p_hi": p_hi, "p_band": max(p_lo, p_hi), "p_analytic": pa,
            "sum_num": float(num.sum()), "sum_den": float(den.sum()), "ok": True}


def total_part(day: dict, sym: dict, edge: bool | None, lo: float = LO, hi: float = HI) -> dict:
    """OSA-FPHI-TOTAL per segment (registered): pass iff phi_T is not a grid end, L is inside (lo, hi) and decisive p =
    max(p_band day, p_band symbol) < 0.05 (both 90 % intervals inside the band); contradicts iff the 90 % intervals under
    both clusterings lie wholly outside the band on the same side; fewer than 30 rows: neither."""
    if not (day.get("ok") and sym.get("ok")):
        return {"pass": False, "contra": False, "decisive_p": None, "decisive_p_analytic": None, "side": None, "L": day.get("L")}
    dec = max(day["p_band"], sym["p_band"])
    pa = None if day["p_analytic"] is None or sym["p_analytic"] is None else max(day["p_analytic"], sym["p_analytic"])
    L = day["L"]
    inside = bool(np.isfinite(L) and lo < L < hi)
    below = day["ci90"][1] < lo and sym["ci90"][1] < lo
    above = day["ci90"][0] > hi and sym["ci90"][0] > hi
    ok = bool(inside and dec < 0.05 and edge is False)
    return {"pass": ok, "contra": bool(below or above), "side": "below" if below else ("above" if above else None), "decisive_p": dec,
            "decisive_p_analytic": pa, "L": L, "ratio": math.exp(L) if np.isfinite(L) else None, "inside_band": inside, "edge": edge}


def std_verdict(is_pass: bool, is_contra: bool, ho_pass: bool, ho_contra: bool) -> tuple[str, str, str]:
    """REPL's STD rule (as funddecay.common.std_verdict)."""
    vi = "supports" if is_pass else ("contradicts" if is_contra else "inconclusive")
    vh = "supports" if (is_pass and ho_pass) else ("contradicts" if ho_contra else "inconclusive")
    ov = "supports" if (vi == "supports" and vh == "supports") else ("contradicts" if "contradicts" in (vi, vh) else "inconclusive")
    return vi, vh, ov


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


def power_band(delta: float, se: float, lo: float = LO, hi: float = HI, z: float = 1.6449) -> float:
    """P(est +- z se inside [lo, hi]) for est ~ N(delta, se)."""
    if se is None or not se > 0:
        return float("nan")
    a, b = lo + z * se, hi - z * se
    if b <= a:
        return 0.0
    return norm_cdf((b - delta) / se) - norm_cdf((a - delta) / se)


def power_contra(delta: float, se: float, lo: float = LO, hi: float = HI, z: float = 1.6449) -> float:
    """P(the 90 % interval lies wholly outside [lo, hi] on one side) for est ~ N(delta, se)."""
    if se is None or not se > 0:
        return float("nan")
    return norm_cdf((lo - z * se - delta) / se) + 1 - norm_cdf((hi + z * se - delta) / se)


# ============================================================================ OSA-ERFUND-ROLL (unit-tested)
def side_windows(side, entry_ms, exit_ms, F, days: int | None, min_n: int = MIN_HIST) -> tuple[np.ndarray, np.ndarray]:
    """Per trade: the mean F of the same side's trades (both specs) with exit_ms in (entry - days, entry] (days None: all
    exits <= entry, the expanding full-history mean) and the count; nan where fewer than min_n."""
    side, entry_ms, exit_ms = (np.asarray(a, np.int64) for a in (side, entry_ms, exit_ms))
    F = np.asarray(F, float)
    out, cnt = np.full(len(F), np.nan), np.zeros(len(F), np.int64)
    for sd in np.unique(side):
        m = side == sd
        o = np.argsort(exit_ms[m], kind="stable")
        ex = exit_ms[m][o]
        cs = np.r_[0.0, np.cumsum(F[m][o])]
        idx = np.flatnonzero(side == sd)
        hi = np.searchsorted(ex, entry_ms[idx], "right")
        lo = np.zeros(len(idx), np.int64) if days is None else np.searchsorted(ex, entry_ms[idx] - days * DAY, "right")
        n = hi - lo
        with np.errstate(invalid="ignore", divide="ignore"):
            v = (cs[hi] - cs[lo]) / n
        v[n < min_n] = np.nan
        out[idx], cnt[idx] = v, n
    return out, cnt


def roll_segment(F, roll, flat, week, seed: int, block: float = BLOCK_WEEKS, B: int = N_BOOT, lo: float = LO_R, hi: float = HI_R) -> dict:
    """OSA-ERFUND-ROLL per segment. Calibration: L = ln(sum F / sum roll) (each trade's own side's rolling term), stationary
    bootstrap of entry weeks (Politis-Romano, mean block `block`, empty weeks kept, B draws): ci90 over the defined draws,
    p_band = max(p_lo, p_hi) as band_test (undefined draws count against both sides; reported, not decisive). Gain (mean loss,
    squared error): d = (F - flat)^2 - (F - roll)^2; p_gain = (1 + #{mean d* <= 0}) / (B + 1), p_worse = (1 + #{mean d* >= 0}) /
    (B + 1), the same week draws. pass iff L inside (lo, hi) (point estimate), mean d > 0 and p_gain < 0.05 (decisive p =
    p_gain); contradicts iff the 90 % interval of L lies wholly outside the band on one side or p_worse < 0.05. pass_strict_band
    (the ideation's wording, the interval inside the band) is reported. Analytic companions (entry-week CR1, t(G - 1)): TOST on
    u_lo = F - e^lo roll and u_hi = e^hi roll - F (means > 0), Diebold-Mariano on d."""
    from ai_trader.research.trendcost.common import cr1_mean, stationary_boot_ratio, t_sf, week_sums

    F, roll, flat, week = (np.asarray(a, float) for a in (F, roll, flat, week))
    week = week.astype(np.int64)
    n = len(F)
    if n < MIN_ROWS:
        return {"n": n, "pass": False, "contra": False, "decisive_p": None, "decisive_p_analytic": None}
    L = log_total(F, roll)
    d = (F - flat) ** 2 - (F - roll) ** 2
    _, sF = week_sums(F, week)
    _, sR = week_sums(roll, week)
    _, sd = week_sums(d, week)
    ws, cnt = week_sums(np.ones(n), week)
    rr = stationary_boot_ratio(sF, sR, B, block, seed)
    dm = stationary_boot_ratio(sd, cnt, B, block, seed)
    with np.errstate(invalid="ignore", divide="ignore"):
        Ls = np.where((rr > 0) & np.isfinite(rr), np.log(np.where(rr > 0, rr, 1.0)), np.nan)
    bad = ~np.isfinite(Ls)
    fin = Ls[~bad]
    if np.isfinite(L) and len(fin) > 2:
        p_lo = (1 + int(np.sum(bad | (Ls <= lo)))) / (B + 1)
        p_hi = (1 + int(np.sum(bad | (Ls >= hi)))) / (B + 1)
        ci = [float(np.quantile(fin, 0.05)), float(np.quantile(fin, 0.95))]       # over the defined draws (undefined counted above)
    else:
        p_lo = p_hi = 1.0
        ci = [float("-inf"), float("inf")]
    p_band = max(p_lo, p_hi)
    p_gain = (1 + int(np.sum(dm <= 0))) / (B + 1)
    p_worse = (1 + int(np.sum(dm >= 0))) / (B + 1)
    cl, ch, cd = cr1_mean(F - math.exp(lo) * roll, week), cr1_mean(math.exp(hi) * roll - F, week), cr1_mean(d, week)

    def _p(c):
        return t_sf(c["mean"] / c["se"], c["df"]) if c["se"] else (0.0 if c["mean"] > 0 else 1.0)

    pa_band = max(_p(cl), _p(ch))
    pa_gain = _p(cd)
    inside = bool(np.isfinite(L) and lo < L < hi)
    below, above = ci[1] < lo, ci[0] > hi
    dec = p_gain
    ok = bool(inside and float(d.mean()) > 0 and dec < 0.05)
    mse_flat, mse_roll = float(np.mean((F - flat) ** 2)), float(np.mean((F - roll) ** 2))
    return {"n": n, "weeks_calendar": int(len(ws)), "weeks_with_trades": int((cnt > 0).sum()), "L": L, "ratio": math.exp(L) if np.isfinite(L) else None,
            "ci90": ci, "p_lo": p_lo, "p_hi": p_hi, "p_band": p_band, "undefined_draws": int(bad.sum()),
            "L_flat": log_total(F, flat), "mean_F": float(F.mean()), "mean_roll": float(roll.mean()), "mean_flat": float(flat.mean()),
            "mse_flat": mse_flat, "mse_roll": mse_roll, "mean_d": float(d.mean()), "mse_gain_share": float(d.mean() / mse_flat) if mse_flat > 0 else None,
            "d_ci90": [float(np.nanquantile(dm, 0.05)), float(np.nanquantile(dm, 0.95))], "p_gain": p_gain, "p_worse": p_worse,
            "p_band_analytic": pa_band, "p_gain_analytic": pa_gain, "p_worse_analytic": 1 - pa_gain,
            "mae_flat": float(np.mean(np.abs(F - flat))), "mae_roll": float(np.mean(np.abs(F - roll))),
            "inside_band": inside, "pass": ok, "contra": bool(below or above or p_worse < 0.05),
            "contra_reason": ("ratio below" if below else "ratio above" if above else "") + (" rolling worse" if p_worse < 0.05 else ""),
            "pass_strict_band": bool(ok and p_band < 0.05), "decisive_p": dec, "decisive_p_analytic": pa_gain}


def roll_verdict(e1: dict, e2: dict, ho: dict) -> tuple[str, str, str]:
    """llm_in_sample passes iff both eras pass, contradicts iff either era contradicts; then the STD rule with the holdout."""
    ip = bool(e1.get("pass") and e2.get("pass"))
    ic = bool(e1.get("contra") or e2.get("contra"))
    return std_verdict(ip, ic, bool(ho.get("pass")), bool(ho.get("contra")))


# ============================================================================ origin's registry and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import subprocess

    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("FUNDTOT",)) -> dict:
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
