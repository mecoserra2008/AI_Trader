"""COSTAUD common layer: constants, paths, guarded writes, the cost primitives and the inference helpers. Pure numpy /
polars; unit-tested offline (tests/test_costaud.py).

Derived data go to data/research/costaud/ (3 s cache c3/, per-symbol measurement files meas/) and machine outputs to
scratchpad/costaud/out/. The guard refuses data/lake, config/ and the irreplaceable option / tick history.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "data" / "research" / "costaud"
C3 = DATA / "c3"
MEAS = DATA / "meas"
OUT = ROOT / "scratchpad" / "costaud" / "out"
CAP = ROOT / "scratchpad" / "costaud" / "append"

AS_OF = datetime(2026, 12, 29, 6, 30, tzinfo=UTC)          # registered read time
DAY0 = datetime(2026, 11, 7, tzinfo=UTC)
END = datetime(2026, 12, 29, tzinfo=UTC)                   # decision / event times < END
SPLIT = datetime(2026, 12, 1, tzinfo=UTC)                  # Part A < SPLIT <= Part B
DUP0, DUP1 = datetime(2026, 12, 9, tzinfo=UTC), datetime(2026, 12, 19, tzinfo=UTC)
S3 = 3_000
MS_H = 3_600_000
MS_D = 86_400_000
SEED = 20261229
LATE_S = 63.0

# ---- live comparators (config/fees.yaml, config/risk.yaml live_small; reproduced in the premise step)
SLIP_BPS = 2.0                                              # fees.yaml classes.crypto / tradfi slippage_bps (per market leg)
TAKER_BPS = {"crypto": 5.5, "tradfi": 2.75}
MAKER_BPS = {"crypto": 2.0, "tradfi": 0.0}
PEG_SLIP_BPS = 1.3                                          # risk.yaml live_small.entry.slip_bps = paper_entry.slip_bps
PEG_WINDOW_C = 300                                          # 15 min of 3 s candles (live_small.entry.window_min)
TIERS = (                                                   # live_small.tiers, first tier whose every condition holds
    {"name": "liquid", "max_rank": 10, "min_turnover": 100e6, "max_spread": 3.0, "cap": 200.0, "stop_slip": 10.0},
    {"name": "mid", "max_rank": 50, "min_turnover": 20e6, "max_spread": 10.0, "cap": 100.0, "stop_slip": 25.0},
    {"name": "illiquid", "max_rank": None, "min_turnover": 3e6, "max_spread": 30.0, "cap": 50.0, "stop_slip": 60.0},
)
TIER_NAMES = tuple(t["name"] for t in TIERS)
TIER_CODE = {n: i for i, n in enumerate(TIER_NAMES)}        # 0 liquid, 1 mid, 2 illiquid, -1 none
CRYPTO_TYPES = ("",)                                        # live excludes innovation (excluded_symbol_types)
TF_NOTIONAL = 100.0
STOP_K = (1.0, 2.0, 4.0)                                    # stop distance in trailing-1h sigma
STOP_H = 28_800                                             # search horizon: 24 h of candles
STOP_LEVELS = 15                                            # sparse-table levels: 2^14 = 16,384 < STOP_H < 2^15
GAP_C = 10                                                  # > 10 consecutive missing candles = a gap (censors a stop search)
GRID_C = 300                                                # decision grid: every 15 min on the UTC clock (:00 :15 :30 :45)
H4_C = 4800                                                 # 4 h closes (TRT-PEG)

SECONDARIES = ("H-AUD-SLIPT-S", "H-AUD-SLIPT-P", "H-AUD-TFSLIP", "H-TRT-PEG")
FAMILY = {"D-COSTAUD-0": "OTHER", "H-AUD-SLIPT": "FORECAST", "H-AUD-SLIPT-S": "FORECAST", "H-AUD-SLIPT-P": "FORECAST",
          "H-AUD-TFSLIP": "FORECAST", "H-TRT-PEG": "TREND_OVERLAY", "H-AUD-TFSLIP-L": "FORECAST"}


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def part_of(t_ms) -> np.ndarray:
    return np.where(np.asarray(t_ms, np.int64) < ms(SPLIT), "A", "B")


def in_dup(t_ms) -> np.ndarray:
    t = np.asarray(t_ms, np.int64)
    return (t >= ms(DUP0)) & (t < ms(DUP1))


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s or "/data/research/options" in s or "deribit_ticks" in s or "/config/" in s:
        raise PermissionError(f"refusing to write {p}")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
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
    p.write_text(json.dumps(jsonable(obj), indent=1), encoding="utf-8")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


# ====================================================================== live rules (ports of at-risk, unit-tested)
def tier_for(rank, turnover, spread) -> np.ndarray:
    """at-risk LiveSmallCfg::tier_for, vectorised: code of the first tier whose every condition holds (-1: none).
    NaN turnover / spread never qualify."""
    rank = np.asarray(rank, float)
    tv = np.asarray(turnover, float)
    sp = np.asarray(spread, float)
    out = np.full(np.broadcast(rank, tv, sp).shape, -1, np.int8)
    for i in range(len(TIERS) - 1, -1, -1):          # reverse so the first (most liquid) qualifying tier wins
        t = TIERS[i]
        with np.errstate(invalid="ignore"):
            ok = (tv >= t["min_turnover"]) & (sp <= t["max_spread"])
            if t["max_rank"] is not None:
                ok &= rank <= t["max_rank"]
        out = np.where(ok, np.int8(i), out)
    return out


def exit_bps(cls: str = "crypto") -> float:
    """fees.rs FeeRates::exit_bps = taker + slippage."""
    return TAKER_BPS[cls] + SLIP_BPS


def max_loss_usd(qty: float, entry: float, stop: float, cls: str, stop_slip: float, peg_slip: float = PEG_SLIP_BPS) -> float:
    """at-risk live.rs max_loss_usd = q * unit_loss(e, s, maker + peg slip, taker + stop_slip)."""
    return qty * (abs(entry - stop) + entry * (MAKER_BPS[cls] + peg_slip) / 1e4 + stop * (TAKER_BPS[cls] + stop_slip) / 1e4)


# ====================================================================== cost primitives
def walk_bp(q: float, depth_side) -> np.ndarray:
    """Average premium beyond the touch of a USD q market order through a uniform book: the side's notional within 25 bp
    spread evenly over 25 bp; the average fill sits half way (12.5 q / D). MICRO H-MIN-1s form, per side."""
    d = np.asarray(depth_side, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(d > 0, 12.5 * q / d, np.nan)


def taker_slip(mid0, mid1, spread1, walk1, side) -> np.ndarray:
    """Signed taker slip (bp, positive = cost): fill = mid1 exp(side (spread1 / 2 + walk1) / 1e4); slip = side 1e4 ln(fill / mid0)."""
    mid0, mid1 = np.asarray(mid0, float), np.asarray(mid1, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return side * 1e4 * np.log(mid1 / mid0) + np.asarray(spread1, float) / 2 + np.asarray(walk1, float)


def touch_arrays(mid, spread, tick) -> tuple[np.ndarray, np.ndarray]:
    """execv1c.common.touch, vectorised: (bid, ask) on the tick grid from the candle-close mid and the TWA spread."""
    mid = np.asarray(mid, float)
    hs = np.maximum(np.asarray(spread, float), 0.0) / 2e4
    tick = np.asarray(tick, float)
    with np.errstate(invalid="ignore"):
        bid = np.round(mid * (1 - hs) / tick) * tick
        ask = np.round(mid * (1 + hs) / tick) * tick
        narrow = (ask - bid) < tick * 0.5
        fb = np.floor(mid / tick + 1e-6) * tick
    bid = np.where(narrow, fb, bid)
    ask = np.where(narrow, fb + tick, ask)
    return bid, ask


def sparse_table(x: np.ndarray, levels: int, mode: str) -> list[np.ndarray]:
    """m[k][j] = min / max of x[j : j + 2^k] (truncated at the end)."""
    f = np.minimum if mode == "min" else np.maximum
    out = [np.asarray(x)]
    for k in range(1, levels):
        prev = out[-1]
        h = 1 << (k - 1)
        nxt = prev.copy()
        nxt[:-h] = f(prev[:-h], prev[h:])
        out.append(nxt)
    return out


def first_hit(m_tables: list[np.ndarray], start, level, below: bool, horizon: int) -> np.ndarray:
    """First index j >= start with x[j] <= level (below) or x[j] >= level (above), within `horizon` candles, by binary
    lifting on a sparse table (m_tables[k][j] = min (below) / max (above) of x[j : j + 2^k]). -1 when there is no hit in
    [start, start + horizon). NaN must be pre-filled (+inf for minima, -inf for maxima)."""
    n = len(m_tables[0])
    p = np.asarray(start, np.int64).copy()
    lv = np.asarray(level, float)
    lim = np.minimum(p + horizon, n)
    for k in range(len(m_tables) - 1, -1, -1):
        step = 1 << k
        ok = p + step <= lim
        v = m_tables[k][np.minimum(p, n - 1)]
        nohit = (v > lv) if below else (v < lv)
        p = np.where(ok & nohit, p + step, p)
    v = m_tables[0][np.minimum(p, n - 1)]
    hit = (p < lim) & ((v <= lv) if below else (v >= lv))
    return np.where(hit, p, -1)


def next_gap_start(present: np.ndarray, gap: int = GAP_C) -> np.ndarray:
    """For each index i: the first index j >= i that starts a run of more than `gap` consecutive missing candles
    (len(present) if none)."""
    n = len(present)
    miss = ~np.asarray(present, bool)
    starts = np.flatnonzero(miss & ~np.r_[False, miss[:-1]])
    ends = np.flatnonzero(miss & ~np.r_[miss[1:], False])
    gs = starts[(ends - starts + 1) > gap]
    nxt = np.full(n, n, np.int64)
    nxt[gs] = gs
    return np.minimum.accumulate(nxt[::-1])[::-1]


# ====================================================================== inference
def cluster2_mean(y, g1, g2) -> dict:
    """Mean of y with a two-way cluster-robust SE (Cameron-Gelbach-Miller: V = V_g1 + V_g2 - V_g1g2; if that is not
    positive, the larger one-way V), df = min(G1, G2) - 1."""
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    y, g1, g2 = y[ok], np.asarray(g1)[ok], np.asarray(g2)[ok]
    n = len(y)
    if n < 5:
        return {"n": int(n), "mean": None, "se": None, "df": None}
    mu = y.mean()
    e = y - mu

    def v(groups):
        _, inv = np.unique(groups, return_inverse=True)
        s = np.bincount(inv, weights=e)
        return float((s * s).sum()) / n**2, int(inv.max() + 1)

    v1, G1 = v(g1)
    v2, G2 = v(g2)
    k1 = np.unique(g1, return_inverse=True)[1].astype(np.int64)
    k2 = np.unique(g2, return_inverse=True)[1].astype(np.int64)
    v12, G12 = v(k1 * (k2.max() + 1) + k2)
    var = v1 + v2 - v12
    if var <= 0:
        var = max(v1, v2)
    if min(G1, G2) < 2:
        return {"n": int(n), "mean": float(mu), "se": None, "G1": G1, "G2": G2, "df": None}
    return {"n": int(n), "mean": float(mu), "se": float(math.sqrt(var)), "G1": G1, "G2": G2, "G12": G12,
            "df": int(max(min(G1, G2) - 1, 1))}


def t_test(r: dict, mu0: float) -> dict:
    """One-sided p values of mean > mu0 (p_gt) and mean < mu0 (p_lt) from t(df)."""
    from scipy.stats import t as tt

    if r.get("mean") is None or not r.get("se"):
        return {**r, "mu0": mu0, "t": None, "p_gt": None, "p_lt": None}
    t = (r["mean"] - mu0) / r["se"]
    return {**r, "mu0": mu0, "t": float(t), "p_gt": float(1 - tt.cdf(t, r["df"])), "p_lt": float(tt.cdf(t, r["df"]))}


def boot_quantile(x, groups, q: float, reps: int = 2000, seed: int = SEED) -> dict:
    """Quantile q of x with a cluster bootstrap over `groups`: point, 5th and 95th percentiles of the resampled quantile,
    and one-sided bootstrap p values against a budget are computed by the caller from `draws`."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    x, groups = x[ok], np.asarray(groups)[ok]
    if len(x) < 20:
        return {"n": int(len(x)), "q": q, "point": None, "lo5": None, "hi95": None, "draws": np.array([])}
    u, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    xs = x[order]
    bounds = np.r_[0, np.cumsum(np.bincount(inv, minlength=len(u)))]
    rng = np.random.default_rng(seed)
    out = np.empty(reps)
    for b in range(reps):
        pick = rng.integers(len(u), size=len(u))
        xb = np.concatenate([xs[bounds[g]:bounds[g + 1]] for g in pick])
        out[b] = np.quantile(xb, q)
    return {"n": int(len(x)), "G": int(len(u)), "q": q, "point": float(np.quantile(x, q)), "lo5": float(np.quantile(out, 0.05)),
            "hi95": float(np.quantile(out, 0.95)), "draws": out}


def boot_p(draws: np.ndarray, budget: float) -> tuple[float | None, float | None]:
    """(p_gt, p_lt): bootstrap one-sided p of quantile > budget and < budget ((1 + #draws on the null side) / (1 + B))."""
    d = np.asarray(draws, float)
    if len(d) == 0:
        return None, None
    return float((1 + (d <= budget).sum()) / (1 + len(d))), float((1 + (d >= budget).sum()) / (1 + len(d)))


def holm(p: dict) -> dict:
    items = sorted([(v, k) for k, v in p.items() if v is not None])
    m = len(items)
    o, run = {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        o[k] = run
    return {k: o.get(k) for k in p}


def sidak(p: float | None, n: int) -> float | None:
    if p is None:
        return None
    return float(1 - (1 - min(max(p, 0.0), 1.0)) ** max(n, 1))


def part_verdict(p_dir: float | None, p_opp: float | None, p_adj: float | None = None) -> str:
    if p_dir is None:
        return "inconclusive"
    pa = p_dir if p_adj is None else p_adj
    if pa < 0.05:
        return "supports"
    if p_opp is not None and p_opp < 0.05:
        return "contradicts"
    return "inconclusive"


def overall(*vs: str) -> str:
    if vs and all(v == "supports" for v in vs):
        return "supports"
    if "contradicts" in vs:
        return "contradicts"
    return "inconclusive"


def spearman_boot(a, b, reps: int = 10_000, seed: int = SEED) -> dict:
    from scipy.stats import rankdata

    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = len(a)
    if n < 10:
        return {"n": int(n), "rho": None}

    def rho_of(x, y):
        rx, ry = rankdata(x), rankdata(y)
        if rx.std() == 0 or ry.std() == 0:
            return np.nan
        return float(np.corrcoef(rx, ry)[0, 1])

    rho = rho_of(a, b)
    rng = np.random.default_rng(seed)
    draws = np.array([rho_of(a[k], b[k]) for k in (rng.integers(n, size=n) for _ in range(reps))])
    draws = draws[np.isfinite(draws)]
    return {"n": int(n), "rho": rho, "p10": float(np.quantile(draws, 0.10)), "p5": float(np.quantile(draws, 0.05)),
            "p95": float(np.quantile(draws, 0.95)), "p_le03": float((1 + (draws <= 0.3).sum()) / (1 + len(draws))),
            "share_lt05": float((draws < 0.5).mean())}


# ====================================================================== diary / record with captured appended bytes
def _capture(path: Path, s0: int, name: str) -> None:
    CAP.mkdir(parents=True, exist_ok=True)
    with path.open("rb") as f:
        f.seek(s0)
        with (CAP / name).open("ab") as g:
            g.write(f.read())


def diary(kind: str, title: str, body: str, hyps=(), tags=("COSTAUD",)) -> dict:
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
    m.setdefault("programme", "COSTAUD")
    seg = "pooled" if hid.startswith("D-") else "clean_holdout"
    row = H.record(hid, seg, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row
