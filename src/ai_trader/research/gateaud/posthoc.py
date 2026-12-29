"""GATEAUD post hoc checks (written AFTER the results were seen; exploratory, never a verdict).

fr: Forbes-Rigobon heteroskedasticity adjustment of H-AUD-CORR's stress-hour correlations. Selecting hours with large
|r_btc| raises Pearson correlation mechanically even with a constant beta; rho* = rho / sqrt(1 + delta (1 - rho^2)),
delta = var(r_btc | stress hours) / var(r_btc | all hours of the same 720 h window) - 1.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from . import common as C


def fr() -> dict:
    from . import corr

    P = corr.load_panel()
    st = corr.stress_flags(P)
    ts, R = P["ts"], P["R"]
    df = pl.read_parquet(C.out("corr_rows.parquet"))
    dl = {}
    for o in df["origin"].unique().to_list():
        i = int(np.searchsorted(ts, o))
        x = R[i:i + C.CORR_W, 0]
        s = st[i:i + C.CORR_W]
        ok = np.isfinite(x)
        dl[o] = float(np.nanvar(x[s & ok]) / np.nanvar(x[ok]) - 1.0)
    df = df.with_columns(pl.col("origin").replace_strict(dl, return_dtype=pl.Float64).alias("delta"))
    df = df.with_columns((pl.col("stress_corr") / (1 + pl.col("delta") * (1 - pl.col("stress_corr") ** 2)).sqrt()).alias("rho_fr"))
    out = {"median_delta": float(np.median(list(dl.values())))}
    for name, (lo, hi) in (("IS", C.CORR_IS), ("HO", C.CORR_HO)):
        q = df.filter((pl.col("origin") >= lo) & (pl.col("origin") < hi) & ~pl.col("btc_beta") & pl.col("stress_corr").is_not_null())
        out[name] = {"share_raw": float((q["stress_corr"] > 0.7).mean()), "share_fr": float((q["rho_fr"] > 0.7).mean()),
                     "mean_rho_fr": float(q["rho_fr"].mean()), "mean_calm_corr": float(q["corr"].mean())}
    C.save("posthoc_fr.json", out)
    return out


if __name__ == "__main__":
    import json

    print(json.dumps(fr(), indent=1))
