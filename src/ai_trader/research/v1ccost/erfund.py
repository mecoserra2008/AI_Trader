"""AUD-ER-FUND (V1CCOST primary): how much funding does a WS16 trend trade pay, in R?

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name v1ccost --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.v1ccost.erfund test

Sample: PKTAUD's frozen 4,941 closed WS16 stream trades (data/research/pktaud/er_trades.parquet: spec A zoo_ew and spec B
tsmom_30d, universe L, walked over the whole lake history at 2026-12-29 12:00 UTC by the live trend_sleeves.walk).
Per trade: F = sum over settlements s in (entry, window_end] of side x rate_s x P_s / entry (fund.funding_per_trade;
window_end = exit_ms for signal exits, exit_ms - 1h for stop exits); F_R = F x entry / (|entry - stop| + entry x c_rt),
c_rt = net_r's round trip 10.8 bp. Positive = the position paid.

Per segment (llm_in_sample: entries before 2026-07-01; clean_holdout: on or after), pooled over both specs:
stationary bootstrap of entry weeks (mean block 4, 2,000 draws; empty calendar weeks kept), p of mean > 0 and of mean <
0.02; analytic companion: OLS on a constant with week-clustered CR1 SEs, t(G - 1). Segment passes iff p(mean > 0) < 0.05
and mean >= 0.02; contradicts iff p(mean < 0.02) < 0.05. Overall supports iff both pass; contradicts iff either
contradicts. `test` refuses before the premise passed or when the trade counts differ (RB-1).
"""

from __future__ import annotations

import json
import sys

import polars as pl

from ai_trader.research.v1ccost import common as C
from ai_trader.research.v1ccost import fund as FU


def priced() -> pl.DataFrame:
    from ai_trader.agent import trend_sleeves as TS

    d = pl.read_parquet(C.PKT / "er_trades.parquet")
    by = FU.load_symbols(sorted(d["symbol"].unique().to_list()))
    d = FU.funding_per_trade(d, by)
    r = [float(TS.net_r(s, e, st, x, "peg")) for s, e, st, x in zip(d["side"], d["entry"], d["stop"], d["exit"], strict=True)]
    d = d.with_columns(pl.Series("R", r), (pl.col("exit_ms") - pl.col("entry_ms")).truediv(C.H1).alias("hold_h"))
    return d.with_columns((pl.col("R") - pl.col("F_R")).alias("R_fund"), pl.from_epoch("entry_ms", time_unit="ms").dt.year().alias("year"))


def _arm(x: pl.DataFrame, key: str) -> dict:
    return {str(k): {"n": int(v.height), "mean_F_R": float(v["F_R"].mean()), "mean_F_bp": float(v["F"].mean() * 1e4)} for (k,), v in x.group_by(key)}


def test() -> dict:
    pr = C.load("premise.json")
    if not pr.get("all_pass"):
        raise SystemExit("RB-1: premise.json all_pass is not true; AUD-ER-FUND refuses to run")
    d = priced()
    got = {f"{s}|{g}": int(d.filter((pl.col("spec") == s) & (pl.col("seg") == g)).height) for s in ("A", "B") for g in ("IS", "HO")}
    if got != pr["counts"]["er"]:
        raise SystemExit(f"RB-1: trade counts {got} differ from the premise's {pr['counts']['er']}")
    d.write_parquet(C.guard(C.OUT / "er_fund.parquet"))
    res: dict = {"segments": {}, "material": C.MATERIAL_R, "block_weeks": C.BLOCK_WEEKS}
    for i, g in enumerate(("IS", "HO")):
        x = d.filter(pl.col("seg") == g)
        t = C.er_segment_test(x["F_R"].to_numpy(), x["week"].to_numpy(), seed=C.SEED + i)
        t["mean_F_bp"] = float(x["F"].mean() * 1e4)
        t["median_F_R"] = float(x["F_R"].median())
        t["by_spec"] = {}
        for j, s in enumerate(("A", "B")):
            y = x.filter(pl.col("spec") == s)
            ts = C.er_segment_test(y["F_R"].to_numpy(), y["week"].to_numpy(), seed=C.SEED + 10 + 2 * i + j)
            t["by_spec"][s] = {k: ts[k] for k in ("n", "G", "mean", "se_cr1", "lb95", "ub95", "p_gt0", "p_lt_mat", "p_gt0_analytic", "p_lt_mat_analytic")} | {
                "mean_R_ex_funding": float(y["R"].mean()), "mean_R_with_funding": float(y["R_fund"].mean())}
        t["by_side"] = {}
        for j, s in enumerate((1, -1)):
            y = x.filter(pl.col("side") == s)
            ts = C.er_segment_test(y["F_R"].to_numpy(), y["week"].to_numpy(), seed=C.SEED + 30 + 2 * i + j)
            t["by_side"]["long" if s == 1 else "short"] = {k: ts[k] for k in ("n", "mean", "se_cr1", "lb95", "ub95", "p_gt0", "p_gt0_analytic")}
        t["by_tier"] = _arm(x, "tier")
        t["by_year"] = _arm(x, "year")
        t["by_exit"] = _arm(x, "why")
        q = x["F_R"].quantile(0.01), x["F_R"].quantile(0.99)
        t["trimmed_mean_1pct"] = float(x.filter((pl.col("F_R") >= q[0]) & (pl.col("F_R") <= q[1]))["F_R"].mean())
        te = C.er_segment_test(x["F_R_entrypx"].to_numpy(), x["week"].to_numpy(), seed=C.SEED + 40 + i)
        t["entry_price_arm"] = {k: te[k] for k in ("mean", "se_cr1", "lb95", "ub95", "p_gt0", "p_lt_mat", "p_gt0_analytic")}
        t["sign_change_share"] = float(((x["R"] > 0) != (x["R_fund"] > 0)).mean())
        t["mean_R_ex_funding"] = float(x["R"].mean())
        t["mean_R_with_funding"] = float(x["R_fund"].mean())
        t["share_F_R_gt_0.05"] = float((x["F_R"].abs() > 0.05).mean())
        t["max_abs_F_R"] = float(x["F_R"].abs().max())
        t["segment_verdict"] = "supports" if t["pass"] else "contradicts" if t["contra"] else "inconclusive"
        res["segments"][g] = t
    res["segment_verdicts"] = {g: res["segments"][g]["segment_verdict"] for g in ("IS", "HO")}
    res["pass"] = all(res["segments"][g]["pass"] for g in ("IS", "HO"))
    res["contra"] = any(res["segments"][g]["contra"] for g in ("IS", "HO"))
    res["verdict"] = "supports" if res["pass"] else "contradicts" if res["contra"] else "inconclusive"
    res["decisive_p"] = max(res["segments"][g]["p_gt0"] for g in ("IS", "HO"))
    res["decisive_p_analytic"] = max(res["segments"][g]["p_gt0_analytic"] for g in ("IS", "HO"))
    # the documented expectation against the live gate (reported): PRIOR_NET_R - mean F_R of spec A per segment
    res["prior_net_r_after_funding"] = {g: C.PRIOR_NET_R - res["segments"][g]["by_spec"]["A"]["mean"] for g in ("IS", "HO")}
    res["prior_net_r_after_funding_pooled_A"] = C.PRIOR_NET_R - float(d.filter(pl.col("spec") == "A")["F_R"].mean())
    from ai_trader.agent.trend_sleeves import FORWARD_START

    fw = d.filter((pl.col("spec") == "A") & (pl.col("entry_ms") > C.ms(FORWARD_START)))
    res["forward_spec_A_since_FORWARD_START"] = {"n": fw.height, "mean_F_R": float(fw["F_R"].mean()) if fw.height else None}
    C.save("res_er.json", res)
    return res


def main(argv: list[str]) -> None:
    if argv and argv[0] == "test":
        r = test()
        print(json.dumps(C.jsonable({k: r[k] for k in ("segment_verdicts", "verdict", "decisive_p", "decisive_p_analytic", "prior_net_r_after_funding")}), indent=1))
        for g in ("IS", "HO"):
            s = r["segments"][g]
            print(g, {k: s[k] for k in ("n", "G", "mean", "se_cr1", "lb95", "ub95", "p_gt0", "p_lt_mat", "p_gt0_analytic", "p_lt_mat_analytic", "mean_F_bp")})


if __name__ == "__main__":
    main(sys.argv[1:])
