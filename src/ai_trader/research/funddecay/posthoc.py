"""FUNDDECAY POST HOC diagnostic (not registered; added after the results, touches no verdict): ratio of sums
sum(s real24) / sum(E) on D(phi) rows, per segment and interval cell, under 0.85 and the refit, with a day-cluster bootstrap
90 % interval (B 1,000). Per unit of notional, this is the total realised funding against the total printed cost (an
expected-cost view), unlike the registered median.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.funddecay.posthoc
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from . import common as C


def main() -> dict:
    E = pl.read_parquet(C.OUT / "eligible.parquet").filter(pl.col("kind") == "crypto")
    phi = C.load("res_refit.json")["phi_hat"]
    out: dict = {}
    rng = np.random.default_rng(C.SEED + 99)
    for sg in ("IS", "HO"):
        for cell, cond in (("all", pl.lit(True)), ("4h", pl.col("interval_h") == 4), ("8h", pl.col("interval_h") == 8)):
            x = E.filter((pl.col("seg") == sg) & cond)
            last, mu, iv, real = (x[c].to_numpy() for c in ("last", "mean_90", "interval_h", "real24"))
            s = np.sign(last)
            e0, e1 = s * C.decay_sum(last, mu, iv, 24.0, 0.85), s * C.decay_sum(last, mu, iv, 24.0, phi)
            m = C.in_pop(e0, e1)
            r, e0, e1 = s[m] * real[m], e0[m], e1[m]
            d = x["t"].to_numpy()[m] // C.DAY
            _, inv = np.unique(d, return_inverse=True)
            G = inv.max() + 1
            sr, s0, s1 = (np.bincount(inv, weights=v, minlength=G) for v in (r, e0, e1))
            bs0, bs1 = [], []
            for _ in range(1000):
                w = np.bincount(rng.integers(0, G, G), minlength=G)
                bs0.append((w @ sr) / (w @ s0))
                bs1.append((w @ sr) / (w @ s1))
            out[f"{sg}|{cell}"] = {"rows": int(m.sum()), "ratio_085": float(r.sum() / e0.sum()), "ci90_085": [float(np.quantile(bs0, .05)), float(np.quantile(bs0, .95))],
                                   "ratio_refit": float(r.sum() / e1.sum()), "ci90_refit": [float(np.quantile(bs1, .05)), float(np.quantile(bs1, .95))]}
    out["post_hoc"] = True
    out["phi"] = phi
    C.save("posthoc_ratio_of_sums.json", out)
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=0))
