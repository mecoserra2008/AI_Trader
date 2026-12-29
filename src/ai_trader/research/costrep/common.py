"""COSTREP common layer: constants, paths, guarded writes, the minute-proxy cost primitives (taker, REPEG peg, stop) on a
1-minute grid, the agreement statistics (Spearman and MAE with a unit bootstrap plus analytic companions), and the record /
diary helpers with captured appended bytes (AC-1). Pure numpy / polars; unit-tested offline (tests/test_costrep.py).

Reads: COSTAUD's frozen per-decision files (data/research/costaud/meas/full), COSTAUD's 3 s cache (c3, spot checks only),
the lake's flow_1m (linear) and flow_3s (spot) through Lake.read_asof. Derived data: data/research/costrep/; machine
outputs: scratchpad/costrep/out/. The guard refuses data/lake, config/, COSTAUD's and COSTTRT's folders and the
irreplaceable option / tick history.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.costaud import common as CA

ROOT = CA.ROOT
DATA = ROOT / "data" / "research" / "costrep"
M1 = DATA / "m1"                                            # flow_1m linear compact cache (per day)
S3C = DATA / "s3"                                           # flow_3s spot compact cache (per day, COSTAUD c3 format)
C1M = DATA / "c1m"                                          # per-symbol minute proxies
SPOT = DATA / "spot"                                        # per-coin spot measurements (COSTAUD definitions)
OUT = ROOT / "scratchpad" / "costrep" / "out"
CAP = ROOT / "scratchpad" / "costrep" / "append"
MEAS = CA.MEAS / "full"

AS_OF_C3 = CA.AS_OF                                         # COSTAUD's read time 2026-12-29 06:30 UTC (frozen files)
AS_OF = datetime(2026, 12, 29, 9, 0, tzinfo=UTC)            # COSTREP's read time for flow_1m linear and flow_3s spot
DAY0, END, SPLIT = CA.DAY0, CA.END, CA.SPLIT                # [2026-11-07, 2026-12-29); Part A < 2026-12-01 <= Part B
MS_M = 60_000
MS_D = CA.MS_D
S3 = CA.S3
SEED = 20261229
REPS = 10_000
N_MIN = (END - DAY0).days * 1440                            # minutes on the grid

# ---- MEC-C1M bars (IDEATION-6, fixed a priori)
RHO_BAR = 0.90                                              # point Spearman bar
RHO_LOW = 0.85                                              # bootstrap 10th-percentile bar (p = share of rho* <= 0.85)
MAE_BAR = 0.5                                               # bp, taker and peg arms
MARE_BAR = 0.20                                             # stop arm: mean |p95_proxy - p95_truth| / max(|p95_truth|, 5 bp)
MARE_FLOOR = 5.0
LEVEL_C1M = 0.10                                            # one-sided 90 % bounds (IDEATION-6 'bootstrap 10th percentile')
MIN_DEC = 200                                               # matched decisions per unit and part (taker, peg)
MIN_TRIG = 100                                              # finite stop triggers per unit and part (each method)
PEG_W_M = 15                                                # minutes
STOP_H_M = 1440                                             # 24 h of minutes
STOP_LEVELS_M = 11                                          # 2^10 = 1,024 < 1,440 < 2,048
SIG_M = 60                                                  # trailing minutes for sigma_1h
SIG_MIN = 30

# ---- REP-TFPEG / REP-COST-SPOT
PEG_SLIP = CA.PEG_SLIP_BPS                                  # 1.3 bp (risk.yaml live_small.entry.slip_bps)
TF_EXCLUDE = ("CORZUSDT", "MARAUSDT")                       # COSTAUD's 'untradeable at 2 bp' (taker), named before any peg value
SPOT_NOTIONAL = 100.0
SPOT_FEE_GAP = 5.5 - 2.0                                    # fees.yaml default_class crypto (no spot class exists): taker - maker
MIN_TF_PEG = 200
MIN_SPOT = 200
TRAIT_RHO, TRAIT_LOW, LEVEL_TRAIT = 0.5, 0.3, 0.10

FAMILY = {"D-COSTREP-0": "OTHER", "H-MEC-C1M": "TREND_OVERLAY", "H-REP-TFPEG": "TREND_OVERLAY",
          "H-REP-COST-SPOT": "FORECAST", "H-REP-COST-SPOT-P": "TREND_OVERLAY"}

ms = CA.ms
jsonable = CA.jsonable
holm = CA.holm
sidak = CA.sidak
cluster2_mean = CA.cluster2_mean
t_test = CA.t_test
touch_arrays = CA.touch_arrays
walk_bp = CA.walk_bp


def part_of(t_ms) -> np.ndarray:
    return np.where(np.asarray(t_ms, np.int64) < ms(SPLIT), "A", "B")


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    bad = ("/data/lake", "/data/research/options", "deribit_ticks", "/config/", "/data/research/costaud", "/data/research/costtrt")
    if any(b in s for b in bad):
        raise PermissionError(f"refusing to write {p}")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1), encoding="utf-8")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


# ====================================================================== minute grid
def minute_index(t_ms) -> np.ndarray:
    """Index on the minute grid (minute starting at t) for times on minute boundaries."""
    return (np.asarray(t_ms, np.int64) - ms(DAY0)) // MS_M


def minute_usable(mid, spread, cov) -> np.ndarray:
    mid, spread, cov = (np.asarray(x, float) for x in (mid, spread, cov))
    with np.errstate(invalid="ignore"):
        return np.isfinite(mid) & (mid > 0) & (np.nan_to_num(cov) >= 0.5) & np.isfinite(spread) & (spread >= 0)


def sigma_1h_minutes(mid: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """sigma_1h (bp) known at the START of each minute k: sqrt(mean r^2 x 60) over the minute log-mid returns of minutes
    k - 60 .. k - 1 (both minutes usable); NaN with fewer than 30 valid returns. Minute analogue of COSTAUD's 3 s
    sigma_1h (sqrt(mean r^2 x 1200) over the previous 1,200 candles)."""
    lm = np.where(usable, np.log(np.where(mid > 0, mid, 1.0)), np.nan)
    r = np.r_[np.nan, np.diff(lm)] * 1e4                     # r[k] = return over minute k (close k-1 -> close k)
    ok = np.isfinite(r)
    c = np.r_[0.0, np.cumsum(np.where(ok, r * r, 0.0))]
    cn = np.r_[0, np.cumsum(ok)]
    n = len(r)
    k = np.arange(n)
    a = np.maximum(k - SIG_M, 0)                              # returns a .. k-1
    cnt = cn[k] - cn[a]
    s = c[k] - c[a]
    with np.errstate(all="ignore"):
        sg = np.sqrt(s / cnt * SIG_M)
    return np.where(cnt >= SIG_MIN, sg, np.nan)


# ====================================================================== minute proxies
def taker_proxy(spread, da25, db25, k, q) -> np.ndarray:
    """Two-sided taker slip proxy (bp) at minute k: half the minute's time-weighted spread plus the mean of the buy and
    sell walks at notional q through the minute's mean 25 bp depth (COSTAUD's uniform-book walk 12.5 q / D)."""
    k = np.asarray(k, np.int64)
    n = len(spread)
    ok = (k >= 0) & (k < n)
    kc = np.clip(k, 0, n - 1)
    q = np.asarray(q, float)
    v = np.asarray(spread, float)[kc] / 2 + 0.5 * (walk_bp(1.0, np.asarray(da25, float)[kc]) * q + walk_bp(1.0, np.asarray(db25, float)[kc]) * q)
    return np.where(ok, v, np.nan)


def peg_proxy(a: dict, k0: np.ndarray, tick: np.ndarray, q: np.ndarray, fee_gap: float, W: int = PEG_W_M) -> dict:
    """Minute REPEG entry from decisions at the start of minute k0 (decision time t = start of k0 = close of k0 - 1).
    m0 = mid at the close of k0 - 1. For w = 0 .. W-1 the limit in minute k0 + w is the touch (costaud touch rule) at the
    close of minute k0 + w - 1 (live only if that minute is usable); fill iff the minute's trade low (long) / high (short)
    is strictly through the limit. Coverage: >= 80 % of the W window minutes present. Unfilled: taker chase at the first
    usable of minutes k0 + W .. k0 + W + 2 (close mid, minute spread, walk at q) + fee_gap. Returns per side arrays."""
    n = len(a["mid"])
    k0 = np.asarray(k0, np.int64)
    ok = (k0 >= 1) & (k0 + W + 3 <= n)
    I = np.clip(k0[:, None] + np.arange(W)[None, :], 0, n - 1)
    prev = np.clip(I - 1, 0, n - 1)
    cov = a["present"][I].mean(axis=1)
    m0 = a["mid"][np.clip(k0 - 1, 0, n - 1)]
    base_ok = ok & (cov >= 0.8) & a["usable"][np.clip(k0 - 1, 0, n - 1)] & np.isfinite(tick) & (tick > 0)
    out = {"ok": base_ok, "cov": cov}
    for side, name in ((1, "buy"), (-1, "sell")):
        b, s_ = touch_arrays(a["mid"][prev], a["spread"][prev], tick[:, None])
        lim = b if side > 0 else s_
        pu = a["usable"][prev]
        x = a["low"][I] if side > 0 else a["high"][I]
        eps = tick[:, None] * 1e-6
        with np.errstate(invalid="ignore"):
            hit = pu & np.isfinite(x) & ((x < lim - eps) if side > 0 else (x > lim + eps))
        filled = hit.any(axis=1)
        w = np.where(filled, hit.argmax(axis=1), -1)
        lim_f = np.where(filled, lim[np.arange(len(k0)), np.maximum(w, 0)], np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            slip_f = side * 1e4 * np.log(lim_f / m0)
        f = first_usable(a["usable"], k0 + W, 3)
        fc = np.clip(f, 0, n - 1)
        dep = a["da25"][fc] if side > 0 else a["db25"][fc]
        chase = CA.taker_slip(m0, a["mid"][fc], a["spread"][fc], walk_bp(1.0, dep) * q, side)
        chase = np.where(f >= 0, chase, np.nan)
        cost = np.where(filled, slip_f, chase + fee_gap)
        out[f"filled_{name}"] = filled & base_ok
        out[f"cost_{name}"] = np.where(base_ok, cost, np.nan)
    return out


def first_usable(usable: np.ndarray, start, m: int) -> np.ndarray:
    """First index in start .. start + m - 1 that is usable (-1 if none)."""
    n = len(usable)
    start = np.asarray(start, np.int64)
    out = np.full(len(start), -1, np.int64)
    for j in range(m):
        jj = start + j
        inr = (jj >= 0) & (jj < n)
        u = np.zeros(len(start), bool)
        u[inr] = usable[jj[inr]]
        out = np.where((out < 0) & u, jj, out)
    return out


def stop_proxy(a: dict, k0: np.ndarray, sig: np.ndarray, q: np.ndarray, ks=CA.STOP_K) -> dict:
    """Minute stop-market simulations from decisions at the start of minute k0: level = mid at the close of k0 - 1 times
    exp(-/+ k sigma_1h (minute)); trigger = first minute j >= k0 whose trade low (long) / high (short) is at or through the
    level within 1,440 minutes, censored at the first missing minute; fill = the exit-side touch at the close of the first
    usable minute among j, j + 1, j + 2 plus the walk at q. slip = bp beyond the level (positive = worse)."""
    n = len(a["mid"])
    lo = np.where(np.isfinite(a["low"]), a["low"], np.inf).astype(np.float64)
    hi = np.where(np.isfinite(a["high"]), a["high"], -np.inf).astype(np.float64)
    gap = CA.next_gap_start(a["present"], gap=0)
    k0 = np.asarray(k0, np.int64)
    m0 = a["mid"][np.clip(k0 - 1, 0, n - 1)]
    rows = {c: [] for c in ("i_dec", "side", "k", "level", "j", "slip")}
    for side in (1, -1):
        tbl = CA.sparse_table(lo if side > 0 else hi, STOP_LEVELS_M, "min" if side > 0 else "max")
        for kk in ks:
            ok = np.isfinite(sig) & (k0 >= 1) & (k0 < n) & np.isfinite(m0)
            d = k0[ok]
            lv = m0[ok] * np.exp(-side * kk * sig[ok] / 1e4)
            hz = np.minimum(STOP_H_M, np.maximum(gap[np.clip(d, 0, n - 1)] - d, 0))
            j = CA.first_hit(tbl, d, lv, below=side > 0, horizon=STOP_H_M)
            j = np.where((j >= 0) & (j - d < hz), j, -1)
            f = first_usable(a["usable"], np.where(j >= 0, j, -10), 3)
            fc = np.clip(f, 0, n - 1)
            dep = a["db25"][fc] if side > 0 else a["da25"][fc]
            px = a["mid"][fc] * np.exp(-side * (a["spread"][fc] / 2 + walk_bp(1.0, dep) * q[ok]) / 1e4)
            with np.errstate(divide="ignore", invalid="ignore"):
                slip = np.where(side > 0, 1e4 * np.log(lv / px), 1e4 * np.log(px / lv))
            rows["i_dec"].append(np.flatnonzero(ok))
            rows["side"].append(np.full(len(d), side, np.int8))
            rows["k"].append(np.full(len(d), kk, np.float32))
            rows["level"].append(lv)
            rows["j"].append(j)
            rows["slip"].append(np.where((j >= 0) & (f >= 0), slip, np.nan))
    return {c: (np.concatenate(v) if v else np.array([])) for c, v in rows.items()}


# ====================================================================== agreement statistics (MEC-C1M)
def spearman(x, y) -> float:
    from scipy.stats import rankdata

    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return float("nan")
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def level_stat(proxy, truth, kind: str) -> np.ndarray:
    """Per-unit absolute error: |p - t| (bp) for 'mae'; |p - t| / max(|t|, 5 bp) for 'mare'."""
    p, t = np.asarray(proxy, float), np.asarray(truth, float)
    if kind == "mae":
        return np.abs(p - t)
    return np.abs(p - t) / np.maximum(np.abs(t), MARE_FLOOR)


def spearman_se_bw(rho: float, n: int) -> float:
    """Bonett-Wright (2000) SE of atanh(Spearman): sqrt((1 + rho^2 / 2) / (n - 3))."""
    return math.sqrt((1 + rho * rho / 2) / max(n - 3, 1))


def fisher_p_gt(rho: float, n: int, bar: float) -> float | None:
    """Analytic one-sided p of Spearman > bar (Fisher z with the Bonett-Wright SE)."""
    from scipy.stats import norm

    if rho is None or not np.isfinite(rho) or n < 5:
        return None
    r = min(max(rho, -0.999999), 0.999999)
    z = (math.atanh(r) - math.atanh(bar)) / spearman_se_bw(r, n)
    return float(norm.sf(z))


def t_p_lt(x, bar: float) -> float | None:
    """Analytic one-sided p of mean(x) < bar (t with n - 1 df, unit-level SE)."""
    from scipy.stats import t as tt

    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return None
    se = x.std(ddof=1) / math.sqrt(n)
    if se <= 0:
        return 0.0 if x.mean() < bar else 1.0
    return float(tt.cdf((x.mean() - bar) / se, n - 1))


def agreement(proxy, truth, kind: str, bar: float, reps: int = REPS, seed: int = SEED) -> dict:
    """MEC-C1M's per-part agreement: rho = Spearman(proxy, truth) over units and L = mean per-unit error (MAE in bp or
    MARE); unit bootstrap (the same resamples for both): p_rho = (1 + #{rho* <= 0.85}) / (1 + B), p_lev = (1 + #{L* >=
    bar}) / (1 + B); pass_point iff rho >= 0.90 and L <= bar; fail_flag iff rho*'s 95th percentile < 0.90 or L*'s 5th
    percentile > bar. Analytic companions: Fisher z p of rho > 0.85 and the t p of mean error < bar."""
    p, t = np.asarray(proxy, float), np.asarray(truth, float)
    ok = np.isfinite(p) & np.isfinite(t)
    p, t = p[ok], t[ok]
    n = len(p)
    if n < 10:
        return {"n": int(n), "rho": None, "L": None, "p_rho": None, "p_lev": None, "pass_point": False, "fail_flag": False}
    e = level_stat(p, t, kind)
    rho, L = spearman(p, t), float(e.mean())
    rng = np.random.default_rng(seed)
    dr, dl = np.empty(reps), np.empty(reps)
    for b in range(reps):
        kidx = rng.integers(n, size=n)
        dr[b] = spearman(p[kidx], t[kidx])
        dl[b] = e[kidx].mean()
    dr = dr[np.isfinite(dr)]
    if not np.isfinite(rho) or len(dr) == 0:                  # degenerate ranks (a constant proxy or truth)
        return {"n": int(n), "kind": kind, "bar": bar, "rho": None, "L": L, "p_rho": 1.0, "p_lev": None, "p_boot": 1.0,
                "pass_point": False, "fail_flag": False, "degenerate": True}
    p_rho = float((1 + (dr <= RHO_LOW).sum()) / (1 + len(dr)))
    p_lev = float((1 + (dl >= bar).sum()) / (1 + len(dl)))
    rho95, l5 = float(np.quantile(dr, 0.95)), float(np.quantile(dl, 0.05))
    pa_rho, pa_lev = fisher_p_gt(rho, n, RHO_LOW), t_p_lt(e, bar)
    return {"n": int(n), "kind": kind, "bar": bar, "rho": rho, "rho_p10": float(np.quantile(dr, 0.10)), "rho_p95": rho95,
            "L": L, "L_p5": l5, "L_p90": float(np.quantile(dl, 0.90)), "p_rho": p_rho, "p_lev": p_lev,
            "p_boot": max(p_rho, p_lev), "p_rho_analytic": pa_rho, "p_lev_analytic": pa_lev,
            "p_analytic": max(x for x in (pa_rho, pa_lev) if x is not None) if (pa_rho is not None and pa_lev is not None) else None,
            "bias_mean": float((p - t).mean()), "bias_median": float(np.median(p - t)),
            "truth_mean": float(t.mean()), "proxy_mean": float(p.mean()),
            "pass_point": bool(rho >= RHO_BAR and L <= bar), "fail_flag": bool(rho95 < RHO_BAR or l5 > bar)}


def arm_rule(parts: dict, p_adj: float | None, level: float = LEVEL_C1M) -> str:
    """An arm passes iff both parts pass the point bars and the (Holm-adjusted) decisive p < level; it contradicts iff a
    part's fail flag fires; else inconclusive."""
    if all(parts[p].get("pass_point") for p in ("A", "B")) and p_adj is not None and p_adj < level:
        return "supports"
    if any(parts[p].get("fail_flag") for p in ("A", "B")):
        return "contradicts"
    return "inconclusive"


def decisive(parts: dict, key: str = "p_boot") -> float | None:
    ps = [parts[p].get(key) for p in ("A", "B")]
    return max(ps) if all(x is not None for x in ps) else None


# ====================================================================== spot tick (no spot instruments in the lake)
def tick_from_prices(prices) -> float:
    """A spot pair's tick from its trade prices: the smallest positive gap between distinct prices, snapped to the
    nearest power of ten (Bybit spot ticks are powers of ten). NaN if fewer than 2 distinct prices."""
    x = np.unique(np.asarray(prices, float)[np.isfinite(prices)])
    x = x[x > 0]
    if len(x) < 2:
        return float("nan")
    d = np.diff(x)
    d = d[d > x[1:] * 1e-12]
    if len(d) == 0:
        return float("nan")
    return float(10.0 ** np.round(np.log10(d.min())))


# ====================================================================== diary / record with captured appended bytes
def _capture(path: Path, s0: int, name: str) -> None:
    CAP.mkdir(parents=True, exist_ok=True)
    with path.open("rb") as f:
        f.seek(s0)
        with (CAP / name).open("ab") as g:
            g.write(f.read())


def diary(kind: str, title: str, body: str, hyps=(), tags=("COSTREP",)) -> dict:
    from ai_trader.core.time import now
    from ai_trader.research import diary as D

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    _capture(md, s_md, f"{md.name}.append")
    _capture(ix, s_ix, "index.jsonl.append")
    return row


def record(hid: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    from ai_trader.research import hypotheses as H

    p = ROOT / "research" / "hypotheses_results.jsonl"
    s0 = p.stat().st_size
    m = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("tier3a_eligible", False)
    m.setdefault("programme", "COSTREP")
    seg = "pooled" if hid.startswith("D-") else "clean_holdout"
    row = H.record(hid, seg, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row
