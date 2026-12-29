"""OSA-ERFUND-FC (TRENDCOST secondary): if funding enters E[R], should it be a per-trade forecast or a flat per-side term?

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name trendcost --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.trendcost.erfc test

Target: AUD-ER-FUND's frozen per-trade funding paid in R (F_R, data/research/v1ccost/er_fund.parquet; rebuilt exactly in
the premise). Forecast known at entry: side x the coin's mean funding rate over settlements in (entry - 7 d, entry] x
(the spec's median hold of trades closed in (entry - 365 d, entry] / the funding interval in force) x entry / (|entry -
stop| + entry x 10.8 bp). Flat: the side's mean F_R over trades (both specs) closed in (entry - 365 d, entry]. Trades with
fewer than 30 closed trades in either trailing window, or no settlement in the 7 days, have no forecast (counted).
Per segment (llm_in_sample entries < 2026-07-01, clean_holdout >= 2026-07-01): d = |F_R - flat| - |F_R - forecast|; ratio
= mean d / MAE(flat); stationary bootstrap of entry weeks (mean block 4, 2,000). Segment passes iff ratio >= 0.10 and
p(mean d <= 0) < 0.05; contradicts iff p(ratio >= 0.10) < 0.05. Supports iff both pass; contradicts iff either
contradicts. Analytic companion: Diebold-Mariano with entry-week CR1 SEs. Arms (reported): zero forecast, Huber loss
(delta 0.05 R), long side only, the fixed-leg forecast (0.01 % / 8 h), by spec.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import polars as pl

from ai_trader.research.trendcost import common as C
from ai_trader.research.trendcost import data as D


def table(write: bool = True) -> pl.DataFrame:
    T = D.trades()
    ref = pl.read_parquet(C.V1C / "er_fund.parquet").select("symbol", "sleeve", "entry_ms", "F_R")
    X = T.join(ref, on=["symbol", "sleeve", "entry_ms"], how="left")
    by = D.funding_symbols(sorted(X["symbol"].unique().to_list()))
    X = D.fc_inputs(X, by)
    if write:
        X.write_parquet(C.guard(C.OUT / "erfc_table.parquet"))
    return X


def _cmp(x: pl.DataFrame, a: np.ndarray, b: np.ndarray, seed: int) -> dict:
    return C.mae_compare(a, b, x["week"].to_numpy(), seed=seed)


def test() -> dict:
    pr = C.gate()
    X = table()
    res: dict = {"mat_ratio": C.MAT_RATIO, "segments": {}}
    for i, g in enumerate(("IS", "HO")):
        s0 = C.SEED + 500 + 50 * i
        x = X.filter((pl.col("seg") == g) & pl.col("fc").is_finite() & pl.col("flat").is_finite())
        want = pr["g_erfc"]["counts"][g]["usable"]
        if x.height != want:
            raise SystemExit(f"RB-1: {g} usable trades {x.height} differ from the premise's {want}")
        F, fl, fc, fb = (x[c].to_numpy() for c in ("F_R", "flat", "fc", "fc_base"))
        t = _cmp(x, np.abs(F - fl), np.abs(F - fc), s0)
        t["segment_verdict"] = "supports" if t["pass"] else "contradicts" if t["contra"] else "inconclusive"
        t["mean_F_R"], t["mean_fc"], t["mean_flat"] = float(F.mean()), float(fc.mean()), float(fl.mean())
        t["corr_fc_F_R"] = float(np.corrcoef(fc, F)[0, 1])
        t["corr_flat_F_R"] = float(np.corrcoef(fl, F)[0, 1])
        arms = {"zero_vs_flat": _cmp(x, np.abs(F - fl), np.abs(F), s0 + 1), "forecast_vs_zero": _cmp(x, np.abs(F), np.abs(F - fc), s0 + 2),
                "huber": _cmp(x, C.huber(F - fl), C.huber(F - fc), s0 + 3), "fixed_leg_vs_flat": _cmp(x, np.abs(F - fl), np.abs(F - fb), s0 + 4)}
        lg = x.filter(pl.col("side") == 1)
        arms["long_only"] = _cmp(lg, np.abs(lg["F_R"].to_numpy() - lg["flat"].to_numpy()), np.abs(lg["F_R"].to_numpy() - lg["fc"].to_numpy()), s0 + 5)
        for k, sp in enumerate(("A", "B")):
            y = x.filter(pl.col("spec") == sp)
            arms[f"spec_{sp}"] = _cmp(y, np.abs(y["F_R"].to_numpy() - y["flat"].to_numpy()), np.abs(y["F_R"].to_numpy() - y["fc"].to_numpy()), s0 + 6 + k)
        t["arms"] = arms
        res["segments"][g] = t
    S = res["segments"]
    res["segment_verdicts"] = {g: S[g]["segment_verdict"] for g in S}
    res["pass"] = all(S[g]["pass"] for g in S)
    res["contra"] = any(S[g]["contra"] for g in S)
    res["verdict"] = "supports" if res["pass"] else "contradicts" if res["contra"] else "inconclusive"
    res["decisive_p"] = max(S[g]["p_gt0"] for g in S)
    res["decisive_p_analytic"] = max(S[g]["p_gt0_analytic"] for g in S)
    C.save("res_erfc.json", res)
    return res


def main(argv: list[str]) -> None:
    if argv and argv[0] == "test":
        r = test()
        print(json.dumps(C.jsonable({k: r[k] for k in ("segment_verdicts", "verdict", "decisive_p", "decisive_p_analytic")}), indent=1))
        for g, s in r["segments"].items():
            print(g, {k: s[k] for k in ("n", "G", "mae_flat", "mae_fc", "ratio", "ratio_lo95", "ratio_hi95", "p_gt0", "p_lt_mat", "p_gt0_analytic")})


if __name__ == "__main__":
    main(sys.argv[1:])
