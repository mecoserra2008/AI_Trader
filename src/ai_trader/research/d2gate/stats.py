"""D2GATE statistics (frozen at the premise commit).

Pooled rate ratio over (coin, release) pairs: RR = (sum J / sum N) / (sum B / sum M), J / N jumps and ok bins in the window
on the release day, B / M the same on the pair's baseline days. Release-cluster bootstrap: resample releases with
replacement (all coins of a release together), B = 10,000, seed 20261229; one-sided bounds lb95 / ub95 = the 5 / 95 %
quantiles of RR*; p = (1 + #{RR* <= 1.2}) / (B + 1). Analytic companion: Poisson GLM of the counts (one row per coin,
release and day type) on a release-day indicator with coin fixed effects and offset ln(ok bins), release-clustered
(sandwich) SEs; p_an = 1 - Phi((beta - ln 1.2) / se).

Rule: a segment passes iff RR >= 1.5 and lb95 > 1.2; fails iff ub95 < 1.2.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from . import common as C


def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def norm_ppf(p: float) -> float:
    from scipy import stats

    return float(stats.norm.ppf(p))


def pair_sums(tab: pl.DataFrame, lo: int, hi: int, extra: pl.Expr | None = None) -> pl.DataFrame:
    """Per (symbol, release): J, N (release day) and B, M (baseline days) over ok bins with offset in [lo, hi)."""
    q = tab.filter((pl.col("off_min") >= lo) & (pl.col("off_min") < hi) & pl.col("ok"))
    if extra is not None:
        q = q.filter(extra)
    g = q.group_by("symbol", "release_ms", "kind").agg(
        pl.col("y").filter(pl.col("k") == 0).sum().alias("J"), (pl.col("k") == 0).sum().alias("N"),
        pl.col("y").filter(pl.col("k") > 0).sum().alias("B"), (pl.col("k") > 0).sum().alias("M"))
    return g.with_columns(pl.col("J").cast(pl.Float64), pl.col("N").cast(pl.Float64), pl.col("B").cast(pl.Float64),
                          pl.col("M").cast(pl.Float64)).sort("release_ms", "symbol")


def eligible(ps: pl.DataFrame, target: pl.DataFrame | None = None) -> pl.DataFrame:
    """Pairs with N >= MIN_N_REL and M >= MIN_N_BASE in the TARGET window (the same pairs are used for every arm)."""
    t = ps if target is None else target
    keep = t.filter((pl.col("N") >= C.MIN_N_REL) & (pl.col("M") >= C.MIN_N_BASE)).select("symbol", "release_ms")
    return ps.join(keep, on=["symbol", "release_ms"], how="semi")


def rr_of(J, N, B, M) -> float | None:
    J, N, B, M = (float(np.sum(np.asarray(x, float))) for x in (J, N, B, M))
    if N <= 0 or M <= 0 or B <= 0:
        return None
    return (J / N) / (B / M)


def cluster_boot(ps: pl.DataFrame, n_boot: int = C.N_BOOT, seed: int = C.SEED) -> np.ndarray:
    g = ps.group_by("release_ms").agg(pl.col("J").sum(), pl.col("N").sum(), pl.col("B").sum(), pl.col("M").sum()).sort("release_ms")
    A = g.select("J", "N", "B", "M").to_numpy()
    m = len(A)
    if m == 0:
        return np.zeros(0)
    rng = np.random.default_rng(seed)
    out = np.full(n_boot, np.nan)
    for b in range(n_boot):
        s = A[rng.integers(0, m, m)].sum(0)
        if s[1] > 0 and s[3] > 0 and s[2] > 0:
            out[b] = (s[0] / s[1]) / (s[2] / s[3])
    return out


def glm(ps: pl.DataFrame) -> dict:
    """Poisson GLM, coin FE, offset ln(bins), release-clustered SEs; beta = ln RR of the release day."""
    import statsmodels.api as sm

    a = ps.filter(pl.col("N") > 0).select("symbol", "release_ms", pl.col("J").alias("y"), pl.col("N").alias("n"), pl.lit(1.0).alias("rel"))
    b = ps.filter(pl.col("M") > 0).select("symbol", "release_ms", pl.col("B").alias("y"), pl.col("M").alias("n"), pl.lit(0.0).alias("rel"))
    d = pl.concat([a, b])
    if d.height < 4 or d["y"].sum() == 0 or a["y"].sum() == 0:
        return {"beta": None, "se": None, "rr": None, "p_an": 1.0, "n_obs": d.height}
    syms = sorted(d["symbol"].unique().to_list())
    X = np.column_stack([d["rel"].to_numpy()] + [(d["symbol"] == s).cast(pl.Float64).to_numpy() for s in syms])
    try:
        res = sm.GLM(d["y"].to_numpy(), X, family=sm.families.Poisson(), offset=np.log(d["n"].to_numpy())).fit(
            cov_type="cluster", cov_kwds={"groups": d["release_ms"].rank("dense").cast(pl.Int64).to_numpy()})
        beta, se = float(res.params[0]), float(res.bse[0])
    except Exception as e:  # noqa: BLE001  (a degenerate design returns no analytic p)
        return {"beta": None, "se": None, "rr": None, "p_an": 1.0, "n_obs": d.height, "error": str(e)[:200]}
    z = (beta - math.log(C.RR_H0)) / se if se > 0 else float("nan")
    return {"beta": beta, "se": se, "rr": math.exp(beta), "ci90": [math.exp(beta - 1.645 * se), math.exp(beta + 1.645 * se)],
            "z_vs_1.2": z, "p_an": norm_sf(z) if math.isfinite(z) else 1.0,
            "p_an_opp": (1 - norm_sf(z)) if math.isfinite(z) else 1.0, "n_obs": d.height}


def rule(ps: pl.DataFrame, n_boot: int = C.N_BOOT, seed: int = C.SEED, with_glm: bool = True) -> dict:
    """The registered segment statistics and pass / fail flags."""
    out = {"pairs": ps.height, "releases": int(ps["release_ms"].n_unique()) if ps.height else 0,
           "coins": int(ps["symbol"].n_unique()) if ps.height else 0,
           "J": float(ps["J"].sum()) if ps.height else 0.0, "N": float(ps["N"].sum()) if ps.height else 0.0,
           "B": float(ps["B"].sum()) if ps.height else 0.0, "M": float(ps["M"].sum()) if ps.height else 0.0}
    rr = rr_of(ps["J"], ps["N"], ps["B"], ps["M"]) if ps.height else None
    out["rr"] = rr
    if rr is None:
        out.update({"lb95": None, "ub95": None, "p": 1.0, "p_opp": 1.0, "pass": False, "fail": False, "se_ln_rr": None})
        if with_glm:
            out["glm"] = glm(ps) if ps.height else {"p_an": 1.0}
        return out
    out["rate_rel"] = out["J"] / out["N"]
    out["rate_base"] = out["B"] / out["M"]
    out["excess_jumps_per_pair_window"] = (out["rate_rel"] - out["rate_base"]) * (out["N"] / max(out["pairs"], 1))
    d = cluster_boot(ps, n_boot, seed)
    fin = d[np.isfinite(d)]
    out["boot_finite"] = len(fin)
    # a draw with no baseline jump has no finite ratio: counted as above any threshold (conservative for 'fail')
    nb = len(d)
    lb = float(np.quantile(np.where(np.isfinite(d), d, np.inf), 0.05))
    ub = float(np.quantile(np.where(np.isfinite(d), d, np.inf), 0.95))
    p = float((1 + np.sum(fin <= C.RR_H0)) / (nb + 1))
    p_opp = float((1 + np.sum(np.where(np.isfinite(d), d, np.inf) >= C.RR_H0)) / (nb + 1))
    pos = fin[fin > 0]
    out.update({"lb95": lb, "ub95": ub, "p": p, "p_opp": p_opp, "se_ln_rr": float(np.std(np.log(pos))) if len(pos) > 2 else None,
                "pass": bool(rr >= C.RR_H1 and lb > C.RR_H0), "fail": bool(ub < C.RR_H0)})
    if with_glm:
        out["glm"] = glm(ps)
    return out


def two_part(a_pass: bool, a_fail: bool, b_pass: bool, b_fail: bool) -> tuple[str, str, str]:
    """IS supports iff it passes, contradicts iff it fails; HO supports iff IS supports and HO passes, contradicts iff HO
    fails; overall supports iff both support, contradicts iff either contradicts, else inconclusive."""
    va = "supports" if a_pass else ("contradicts" if a_fail else "inconclusive")
    vb = "supports" if (a_pass and b_pass) else ("contradicts" if b_fail else "inconclusive")
    ov = "supports" if va == vb == "supports" else ("contradicts" if "contradicts" in (va, vb) else "inconclusive")
    return va, vb, ov


def holm(p: dict) -> dict:
    items = sorted((v, k) for k, v in p.items() if v is not None)
    m, out, run = len(items), {}, 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    return out


def sidak(p, n: int):
    return None if p is None else float(1 - (1 - min(max(p, 0.0), 1.0)) ** max(int(n), 1))


def power(se: float | None, true_rr: float) -> float | None:
    """P(pass) at a true RR for a normal ln RR estimate with SE se: P(ln RR^ >= max(ln 1.5, ln 1.2 + 1.645 se))."""
    if se is None or not se > 0:
        return None
    bar = max(math.log(C.RR_H1), math.log(C.RR_H0) + 1.6449 * se)
    return float(norm_sf((bar - math.log(true_rr)) / se))
