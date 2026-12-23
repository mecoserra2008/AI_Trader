"""MODX stage 3b comparators: RVX M0 / M2 and ACFR V2_g2 walk-forward variance forecasts aligned to the 4h closes of the
8 perps, turned into Student-t densities for the z_h target exactly as HAR-t (c and nu fitted on the fold's training rows)."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
from scipy import stats

from ai_trader.research.modx import data as D
from ai_trader.research.modx import harness as H

RVX = D.ROOT / "data" / "research" / "rvx"
ACFR = D.ROOT / "data" / "research" / "acfr" / "p3"


def variance_forecasts(h: int) -> pl.DataFrame:
    """(sym, close_ms, F_<model>) for models RVX-M0, RVX-M2, ACFR-V2g2 at horizon h bars of 4h (h 1 -> 4 hours, 6 -> 24)."""
    hours = 4 * h
    r = (pl.scan_parquet(RVX / f"pred_{hours}.parquet").filter(pl.col("sym").is_in(D.CRYPTO))
         .select(pl.col("sym"), pl.col("origin").alias("close_ms"),
                 (pl.col("m_M0").cast(pl.Float64) + pl.col("s2_M0").cast(pl.Float64) / 2).exp().alias("F_RVX-M0"),
                 (pl.col("m_M2").cast(pl.Float64) + pl.col("s2_M2").cast(pl.Float64) / 2).exp().alias("F_RVX-M2"))
         .collect())
    parts = []
    for s in D.CRYPTO:
        z = np.load(ACFR / f"{s}.npz", allow_pickle=False)
        parts.append(pl.DataFrame({"sym": s, "close_ms": z["origin"].astype(np.int64), "F_ACFR-V2g2": np.exp(z[f"h{hours}_V2_g2"].astype(float))}))
        z.close()
    a = pl.concat(parts)
    return r.join(a, on=["sym", "close_ms"], how="full", coalesce=True)


def densities(h: int, fold_train_end_ms: dict[str, int]) -> pl.DataFrame:
    """Per (sym, row): log score / pit / sd in z_h units for each variance model; c and nu fitted per fold on rows with
    label < the fold's training end. Returns long rows with columns sym,row,label_ms,fold,model,ls,pit,sd."""
    V = variance_forecasts(h)
    out = []
    for s in D.CRYPTO:
        d = D.load(s, "4h")
        cms = d["close_ms"].to_numpy()
        lc = np.log(d["close"].to_numpy())
        sn = d["sigma_next"].to_numpy()
        T = len(cms)
        rh = np.full(T, np.nan)
        rh[: T - h] = lc[h:] - lc[: T - h]
        zh = rh / (sn * math.sqrt(h))
        lab = np.r_[cms[h:], np.full(h, np.iinfo(np.int64).max)]
        v = pl.DataFrame({"close_ms": cms}).join(V.filter(pl.col("sym") == s), on="close_ms", how="left")
        for model in ("RVX-M0", "RVX-M2", "ACFR-V2g2"):
            F = v[f"F_{model}"].to_numpy().astype(float)
            for fold, tend in fold_train_end_ms.items():
                tr = np.isfinite(F) & np.isfinite(rh) & (lab < tend)
                if tr.sum() < 500:
                    continue
                c = float(np.mean(rh[tr] ** 2) / np.mean(F[tr]))
                vz = c * F / (h * sn**2)
                u = zh[tr] / np.sqrt(vz[tr])
                nu = _nu_unit_var(u)
                sc = np.sqrt(vz * (nu - 2) / nu)
                ok = np.isfinite(F) & np.isfinite(zh)
                rows = np.flatnonzero(ok)
                out.append(pl.DataFrame({"sym": s, "row": rows.astype(np.int64), "label_ms": lab[rows], "fold": fold, "model": model,
                                         "ls": stats.t.logpdf(zh[rows] / sc[rows], nu) - np.log(sc[rows]),
                                         "pit": stats.t.cdf(zh[rows] / sc[rows], nu), "sd": np.sqrt(vz[rows]), "c": c, "nu": nu}))
    return pl.concat(out)


def _nu_unit_var(u: np.ndarray) -> float:
    """nu of a unit-VARIANCE Student-t fitted by MLE to u (floor 3)."""
    u = u[np.isfinite(u)]
    from scipy import optimize

    def nll(l):
        nu = 3.0 + math.exp(l)
        sc = math.sqrt((nu - 2) / nu)
        return -float(np.sum(stats.t.logpdf(u / sc, nu) - math.log(sc)))

    r = optimize.minimize_scalar(nll, bounds=(-6, 6), method="bounded")
    return 3.0 + math.exp(r.x)
