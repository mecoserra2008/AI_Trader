"""COSTTRT common layer: paths, guarded writes, unit tables, the persistence statistics (Spearman with a unit bootstrap
and a day bootstrap), the forecast arm, and the record / diary helpers. Pure numpy / polars; unit-tested offline
(tests/test_costtrt.py).

COSTTRT reads COSTAUD's per-decision measurement files (data/research/costaud/meas/full/*) and, for H-TRT-PEGWIN only,
COSTAUD's derived 3 s cache (data/research/costaud/c3). It never reads or writes data/lake. Derived data go to
data/research/costtrt/ and machine outputs to scratchpad/costtrt/out/.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research.costaud import common as CA

ROOT = CA.ROOT
MEAS = CA.MEAS / "full"
DATA = ROOT / "data" / "research" / "costtrt"
OUT = ROOT / "scratchpad" / "costtrt" / "out"
CAP = ROOT / "scratchpad" / "costtrt" / "append"

AS_OF = CA.AS_OF                                            # COSTAUD's read time (2026-12-29 06:30 UTC); files are frozen
SPLIT = CA.SPLIT                                            # Part A < 2026-12-01 <= Part B
SPLIT_B = datetime(2026, 12, 15, tzinfo=UTC)                # sensitivity: B1 = Dec 1-14, B2 = Dec 15-28
END = CA.END
MS_D = CA.MS_D
SEED = 20261229
REPS_UNIT = 10_000
REPS_DAY = 2_000
RHO_BAR = 0.5
LOW_BAR = 0.3
LEVEL_TRAIT = 0.10                                          # H-TRT-PEG's rule: 10th percentile > 0.3
LEVEL_PEGWIN = 0.05
MAE_BAR = 0.8

MIN_TAKER = 200                                             # decisions per part and symbol-tier
MIN_PEG = 200                                               # peg decisions (both sides costed) per part and symbol-tier
MIN_PEG4H = 50                                              # 4 h closes (both sides costed) per part and coin
MIN_TF = 200                                                # TradFi decisions per part and symbol
MIN_TF_SESSION = 30                                         # per session (TFSLIP session arm, Part B)
MIN_STOP = 100                                              # stop triggers per part and symbol-tier
MIN_PEGWIN = 50                                             # peg decisions per part and coin (common sample)
PEGWIN_W = (100, 300, 600, 1200)                            # 5 / 15 / 30 / 60 min of 3 s candles (a priori grid)
PEGWIN_BAR = -0.2                                           # bp

SECONDARIES = ("H-TRT-PEGCOST", "H-TRT-TFSLIP", "H-TRT-STOPSLIP", "H-TRT-PEGWIN")
FAMILY = {"D-COSTTRT-0": "OTHER", "H-TRT-TAKSLIP": "FORECAST", "H-TRT-PEGCOST": "FORECAST", "H-TRT-TFSLIP": "FORECAST",
          "H-TRT-STOPSLIP": "FORECAST", "H-TRT-PEGWIN": "FORECAST"}


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def part_of(t_ms) -> np.ndarray:
    return np.where(np.asarray(t_ms, np.int64) < ms(SPLIT), "A", "B")


def subpart_of(t_ms) -> np.ndarray:
    """A, B1 (Dec 1-14) or B2 (Dec 15-28)."""
    t = np.asarray(t_ms, np.int64)
    return np.where(t < ms(SPLIT), "A", np.where(t < ms(SPLIT_B), "B1", "B2"))


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s or "/data/research/options" in s or "deribit_ticks" in s or "/config/" in s or "/data/research/costaud" in s:
        raise PermissionError(f"refusing to write {p}")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


jsonable = CA.jsonable
holm = CA.holm
sidak = CA.sidak


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1), encoding="utf-8")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def load_kind(kind: str, columns: list[str] | None = None) -> pl.DataFrame:
    fs = sorted((MEAS / kind).glob("*.parquet"))
    return pl.concat([pl.read_parquet(f, columns=columns) for f in fs], how="diagonal_relaxed")


# ====================================================================== unit tables
def unit_day_table(df: pl.DataFrame, unit: str, value: str, time_col: str = "t") -> pl.DataFrame:
    """Per (unit, part, day): sum and count of a finite value (the building block of unit means and the day bootstrap)."""
    d = df.filter(pl.col(value).is_not_null() & pl.col(value).is_not_nan())
    d = d.with_columns(pl.Series("part", part_of(d[time_col].to_numpy())), (pl.col(time_col) // MS_D).alias("day"))
    return d.group_by(unit, "part", "day").agg(pl.col(value).sum().alias("s"), pl.len().alias("n"))


def eligible(udt: pl.DataFrame, unit: str, min_n: int, parts=("A", "B")) -> list:
    c = udt.group_by(unit, "part").agg(pl.col("n").sum())
    ok = None
    for p in parts:
        s = set(c.filter((pl.col("part") == p) & (pl.col("n") >= min_n))[unit].to_list())
        ok = s if ok is None else ok & s
    return sorted(ok or [])


# ====================================================================== rank statistics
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


def unit_boot(x, y, reps: int = REPS_UNIT, seed: int = SEED) -> np.ndarray:
    """Spearman of (x, y) under unit (coin) resampling with replacement; non-finite draws dropped."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    rng = np.random.default_rng(seed)
    out = np.array([rank_rho(x[k], y[k]) for k in (rng.integers(n, size=n) for _ in range(reps))])
    return out[np.isfinite(out)]


def boot_summary(draws: np.ndarray, bar: float = LOW_BAR) -> dict:
    d = np.asarray(draws, float)
    if len(d) == 0:
        return {"reps": 0, "p5": None, "p10": None, "p95": None, "p_le_bar": None}
    return {"reps": len(d), "p5": float(np.quantile(d, 0.05)), "p10": float(np.quantile(d, 0.10)),
            "p95": float(np.quantile(d, 0.95)), "p_le_bar": float((1 + (d <= bar).sum()) / (1 + len(d))),
            "share_lt_rho_bar": float((d < RHO_BAR).mean())}


def day_index(df: pl.DataFrame, part: str) -> np.ndarray:
    """Sorted UTC day numbers present in one part of an observation table (columns t)."""
    t = df["t"].to_numpy()
    return np.unique((t[part_of(t) == part]) // MS_D)


def sum_matrices(udt: pl.DataFrame, key: str, keys: list, part: str, days: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(S, N): K x D matrices of day sums and counts of a unit-day table (columns key, part, day, s, n) for the listed keys
    in one part, on the given day axis."""
    g = udt.filter((pl.col("part") == part) & pl.col(key).is_in(keys))
    ki = {u: i for i, u in enumerate(keys)}
    di = {int(d): j for j, d in enumerate(days)}
    S = np.zeros((len(keys), len(days)))
    N = np.zeros((len(keys), len(days)))
    if g.height:
        r = np.array([ki[u] for u in g[key].to_list()], np.int64)
        c = np.array([di[int(d)] for d in g["day"].to_list()], np.int64)
        np.add.at(S, (r, c), g["s"].to_numpy().astype(float))
        np.add.at(N, (r, c), g["n"].to_numpy().astype(float))
    return S, N


def day_draws_means(S: np.ndarray, N: np.ndarray, reps: int = REPS_DAY, seed: int = SEED + 1) -> np.ndarray:
    """reps x K matrix of key means when the D days are resampled with replacement (NaN where a key has no observation)."""
    rng = np.random.default_rng(seed)
    D = S.shape[1]
    out = np.empty((reps, S.shape[0]))
    for b in range(reps):
        m = np.bincount(rng.integers(D, size=D), minlength=D).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[b] = (S @ m) / (N @ m)
    return out


def weighted_quantile_sorted(v_sorted: np.ndarray, w: np.ndarray, q: float) -> float:
    """Quantile of values (already sorted) with non-negative weights: the smallest v with cumulative weight share >= q
    (the inverted empirical CDF; with unit weights this is numpy's 'inverted_cdf' quantile)."""
    if len(v_sorted) == 0:
        return float("nan")
    cw = np.cumsum(w)
    if cw[-1] <= 0:
        return float("nan")
    k = np.searchsorted(cw, q * cw[-1], side="left")
    return float(v_sorted[min(k, len(v_sorted) - 1)])


def day_draws_quantile(vals: list, days: list, D: int, q: float, reps: int = REPS_DAY, seed: int = SEED + 1) -> np.ndarray:
    """reps x K matrix of key quantiles under day resampling. vals[k] = sorted values of key k, days[k] = their day
    positions (0 .. D - 1, aligned with the sort)."""
    rng = np.random.default_rng(seed)
    out = np.empty((reps, len(vals)))
    for b in range(reps):
        m = np.bincount(rng.integers(D, size=D), minlength=D).astype(float)
        out[b] = [weighted_quantile_sorted(v, m[d], q) for v, d in zip(vals, days, strict=True)]
    return out


def rho_draws(XA: np.ndarray, XB: np.ndarray) -> np.ndarray:
    """Spearman per draw between the rows of two reps x U matrices; non-finite draws dropped."""
    out = np.array([rank_rho(a, b) for a, b in zip(XA, XB, strict=True)])
    return out[np.isfinite(out)]


def trait_rule(rho: float | None, unit_b: dict, day_b: dict | None, level: float = LEVEL_TRAIT, p_adj: float | None = None) -> dict:
    """H-TRT-PEG's rule with both bootstraps: decisive p = max(p_unit, p_day) of rho* <= 0.3. Supports iff rho >= 0.5 and
    the (Holm-adjusted, when given) decisive p < level; contradicts iff every bootstrap's 95th percentile < 0.3."""
    ps = [b.get("p_le_bar") for b in (unit_b, day_b) if b is not None]
    p_dec = max(ps) if ps and all(p is not None for p in ps) else None
    pa = p_dec if p_adj is None else p_adj
    hi = [b.get("p95") for b in (unit_b, day_b) if b is not None]
    contra = bool(hi) and all(h is not None and h < LOW_BAR for h in hi)
    if rho is not None and np.isfinite(rho) and rho >= RHO_BAR and pa is not None and pa < level:
        v = "supports"
    elif contra:
        v = "contradicts"
    else:
        v = "inconclusive"
    return {"rho": rho, "p_decisive": p_dec, "p_used": pa, "level": level, "contradicts_flag": contra, "verdict": v}


def mae_arm(xa, xb, ref_a, reps: int = REPS_UNIT, seed: int = SEED + 2) -> dict:
    """Forecast arm: MAE(x_B vs x_A) / MAE(x_B vs the unit's Part A tier reference); unit bootstrap of the ratio.
    Passes iff ratio < 0.8 and the bootstrap p of ratio >= 1 is < 0.05."""
    xa, xb, ra = (np.asarray(v, float) for v in (xa, xb, ref_a))
    ok = np.isfinite(xa) & np.isfinite(xb) & np.isfinite(ra)
    xa, xb, ra = xa[ok], xb[ok], ra[ok]
    n = len(xa)
    if n < 3:
        return {"n": int(n), "ratio": None, "pass": False}
    e1, e0 = np.abs(xb - xa), np.abs(xb - ra)
    ratio = float(e1.mean() / e0.mean()) if e0.mean() > 0 else float("nan")
    rng = np.random.default_rng(seed)
    dr = []
    for _ in range(reps):
        k = rng.integers(n, size=n)
        d0 = e0[k].mean()
        if d0 > 0:
            dr.append(e1[k].mean() / d0)
    dr = np.asarray(dr)
    p_ge1 = float((1 + (dr >= 1).sum()) / (1 + len(dr))) if len(dr) else None
    return {"n": int(n), "mae_unit": float(e1.mean()), "mae_tier": float(e0.mean()), "ratio": ratio,
            "ratio_p5": float(np.quantile(dr, 0.05)) if len(dr) else None, "ratio_p95": float(np.quantile(dr, 0.95)) if len(dr) else None,
            "p_ratio_ge_1": p_ge1, "pass": bool(np.isfinite(ratio) and ratio < MAE_BAR and p_ge1 is not None and p_ge1 < 0.05)}


# ====================================================================== diary / record with captured appended bytes
def _capture(path: Path, s0: int, name: str) -> None:
    CAP.mkdir(parents=True, exist_ok=True)
    with path.open("rb") as f:
        f.seek(s0)
        with (CAP / name).open("ab") as g:
            g.write(f.read())


def diary(kind: str, title: str, body: str, hyps=(), tags=("COSTTRT",)) -> dict:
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
    m.setdefault("programme", "COSTTRT")
    seg = "pooled" if hid.startswith("D-") else "clean_holdout"
    row = H.record(hid, seg, verdict, m, note=note, data=data)
    _capture(p, s0, "results.append")
    return row
