"""SIGNAT registered statistic (frozen at the premise commit; refuses before the premise passed: RB-1).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name signat --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.signat.run

OSA-SIG1D-NATIVE. Per era (origins t, 00:00 UTC: E1 2021-01-01 .. 2023-01-01, E2 .. 2024-07-01, E3 .. 2026-07-01: llm_in_sample;
HO 2026-07-01 .. : clean_holdout) on the primary Binance panel (data.panel(keep_outcome=True)): A = the corrected house daily
variance 1.33 x 24 sigma_1h^2 (sigma x sqrt(1.33)); B = the native 1d variance sigma_1d^2; target RV24 (the next UTC day's sum of
24 squared 1h log returns); stats.era_eval / ni_rule (QLIKE day means, z_d = QL_A - 1.01 QL_B, NW lag 7; pass iff ub95 < 0;
contradicts iff lb95 > 0). llm_in_sample supports iff E1, E2 and E3 pass; contradicts iff any IS era contradicts; else
inconclusive. clean_holdout: HO's own rule. The design (origins and both sigmas) must equal the premise's design.parquet.
Arms (same rule, own labels, no verdict weight): factor 1.45; the uncorrected house (factor 1); HAR-1d vs native and the
corrected house vs HAR (rows with a HAR forecast); the primary on the HAR rows; the squared day return r24^2 as the target;
universe-L coins only. Descriptive: the QLIKE-optimal constant factor per era c* = mean(RV24 / (24 sigma_1h^2)) (pooled rows)
and the native's own c* = mean(RV24 / sigma_1d^2); QLIKE levels. Holm over the programme's one tested id; Sidak at origin's
ledger N (FORECAST, PROGRAM).
"""

from __future__ import annotations

import json
import sys

import numpy as np
import polars as pl

from ai_trader.research.signat import common as C
from ai_trader.research.signat import data as D
from ai_trader.research.signat import stats as S


def forecasts(df: pl.DataFrame) -> dict[str, np.ndarray]:
    s1, sd = df["sigma_1h"].to_numpy(), df["sigma_1d"].to_numpy()
    har = df["har_var"].fill_null(np.nan).to_numpy().astype(float)
    return {"house_c": C.FACTOR * 24.0 * s1**2, "house_c145": C.FACTOR_ARM * 24.0 * s1**2, "house_u": 24.0 * s1**2, "native": sd**2, "har": har}


def cells(df: pl.DataFrame, a: str, b: str, target: str = "rv24", mask=None) -> dict:
    out = {}
    for e in C.SEGS:
        x = df.filter(pl.col("era") == e)
        if mask is not None:
            x = x.filter(mask)
        F = forecasts(x)
        y = x[target].to_numpy() if target == "rv24" else x["r24"].to_numpy() ** 2
        out[e] = S.era_eval(x["ts"].to_numpy(), y, F[a], F[b]) | {"coins": x["symbol"].n_unique()}
    return out


def descriptive(df: pl.DataFrame) -> dict:
    out = {}
    for e in C.SEGS:
        x = df.filter((pl.col("era") == e) & (pl.col("rv24") > 0))
        F = forecasts(x)
        rv = x["rv24"].to_numpy()
        _, dm, _ = S.day_means(x["ts"].to_numpy(), {"h": rv / F["house_u"], "n": rv / F["native"]})
        out[e] = {"cstar_house_pooled": float(np.mean(rv / F["house_u"])), "cstar_house_daymean": float(dm["h"].mean()),
                  "cstar_native_pooled": float(np.mean(rv / F["native"])), "cstar_native_daymean": float(dm["n"].mean()),
                  "median_ln_rv_over_house": float(np.median(np.log(rv / F["house_u"]))), "median_ln_rv_over_native": float(np.median(np.log(rv / F["native"]))),
                  "n": x.height}
    return out


def main() -> dict:
    from ai_trader.research.deskxr import data as DXD

    pr = C.gate()
    df, qa = D.panel(DXD.bn_coins(primary=True), keep_outcome=True)
    des = pl.read_parquet(C.OUT / "design.parquet")
    a = df.select("symbol", "ts", "era", "sigma_1h", "sigma_1d", "har_var").sort(["symbol", "ts"])
    b = des.sort(["symbol", "ts"])
    same = a.height == b.height and a.select("symbol", "ts").equals(b.select("symbol", "ts")) and np.array_equal(a["sigma_1h"].to_numpy(), b["sigma_1h"].to_numpy()) \
        and np.array_equal(a["sigma_1d"].to_numpy(), b["sigma_1d"].to_numpy())
    if not same:
        raise SystemExit("RB-1: the run's design differs from the premise's design.parquet")
    res: dict = {"design_equal": True, "rv_equal_all": bool(all(q.get("rv_equal", True) for q in qa)),
                 "counts": {e: pr["counts"][e] for e in C.SEGS}}
    res["primary"] = cells(df, "house_c", "native")
    res["verdict"] = S.verdict(res["primary"])
    C.log("primary", res["verdict"], {e: (round(res["primary"][e]["rel"], 4), res["primary"][e]["pass"], res["primary"][e]["contra"]) for e in C.SEGS})
    has_har = pl.col("har_var").is_not_null() & pl.col("har_var").is_not_nan() & (pl.col("har_var") > 0)
    from ai_trader.research.modelrisk.common import UNIVERSE_L

    arms = {"factor_1.45": cells(df, "house_c145", "native"), "uncorrected_house": cells(df, "house_u", "native"),
            "har_vs_native": cells(df, "har", "native", mask=has_har), "corrected_vs_har": cells(df, "house_c", "har", mask=has_har),
            "primary_on_har_rows": cells(df, "house_c", "native", mask=has_har), "target_r24sq": cells(df, "house_c", "native", target="r24"),
            "universe_L": cells(df, "house_c", "native", mask=pl.col("symbol").is_in(list(UNIVERSE_L)))}
    res["arms"] = {k: {"cells": v, "verdict": S.verdict(v)} for k, v in arms.items()}
    res["descriptive"] = descriptive(df)
    nF, nP = C.n_trials("FORECAST"), C.n_trials("PROGRAM")
    p_is, p_ho = res["verdict"]["decisive_p_IS"], res["verdict"]["p_HO"]
    res["multiplicity"] = {"ledger_family": C.ledger_family("DESKAUD"), "n_FORECAST": nF, "n_PROGRAM": nP, "holm_programme": {"IS": p_is, "HO": p_ho},
                           "sidak_FORECAST": {"IS": C.sidak(p_is, nF), "HO": C.sidak(p_ho, nF)}, "sidak_PROGRAM": {"IS": C.sidak(p_is, nP), "HO": C.sidak(p_ho, nP)}}
    res["qa"] = {"coins": len(qa), "origins": df.height}
    C.save("res.json", res)
    return res


if __name__ == "__main__":
    r = main()
    print(json.dumps({"verdict": r["verdict"]}))
    sys.exit(0)
