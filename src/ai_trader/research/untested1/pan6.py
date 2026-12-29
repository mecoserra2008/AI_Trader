"""H-PAN6: BTC's vol-standardised hourly returns at t-1, t-2 predict equal-weight sector baskets beyond their own lags.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.untested1.pan6
"""

from __future__ import annotations

import numpy as np
import polars as pl
import yaml
from scipy import stats

from ai_trader.research import vector_study as vs
from ai_trader.research.frame import market_frame
from ai_trader.research.untested1.common import AS_OF, CUT, ROOT, ols_hac, save_json

LAG = 24


def run() -> dict:
    sect = yaml.safe_load((ROOT / "config" / "sectors.yaml").read_text(encoding="utf-8"))["sectors"]
    members: dict[str, list[str]] = {}
    for s in vs.UNIVERSE:
        if s == "BTCUSDT" or sect.get(s, "other") == "other":
            continue
        members.setdefault(sect[s], []).append(s)
    z = None
    for s in vs.UNIVERSE:
        f = market_frame(s, "1h", AS_OF, funding=False, oi=False).select("event_ts", pl.col("z").alias(s))
        z = f if z is None else z.join(f, on="event_ts", how="full", coalesce=True)
    z = z.sort("event_ts")
    out = {"as_of": AS_OF, "sectors": members, "rows": z.height, "first": str(z["event_ts"].min()), "last": str(z["event_ts"].max())}
    res = {}
    for sec, mem in members.items():
        d = z.select("event_ts", pl.col("BTCUSDT").alias("x"), pl.mean_horizontal([pl.col(m) for m in mem]).alias("y"))
        d = d.with_columns(pl.col("x").shift(1).alias("x1"), pl.col("x").shift(2).alias("x2"),
                           pl.col("y").shift(1).alias("y1"), pl.col("y").shift(2).alias("y2"))
        res[sec] = {}
        for seg in ("llm_in_sample", "clean_holdout"):
            q = d.filter((pl.col("event_ts") < CUT) if seg == "llm_in_sample" else (pl.col("event_ts") >= CUT)).drop_nulls().drop_nans()
            X = np.column_stack([np.ones(q.height), q["x1"].to_numpy(), q["x2"].to_numpy(), q["y1"].to_numpy(), q["y2"].to_numpy()])
            r = ols_hac(q["y"].to_numpy(), X, LAG)
            g = np.array([0, 1, 1, 0, 0.0])
            s_ = float(g @ r["beta"])
            se = float(np.sqrt(g @ r["cov"] @ g))
            t = s_ / se
            res[sec][seg] = {"n": r["n"], "b1": float(r["beta"][1]), "b2": float(r["beta"][2]), "sum": s_, "t": t,
                             "p_gt": float(stats.norm.sf(t)), "p_lt": float(stats.norm.cdf(t)), "r2": r["r2"]}
    out["per_sector"] = res
    n_is = sum(res[s]["llm_in_sample"]["sum"] > 0 and res[s]["llm_in_sample"]["t"] > 3 for s in res)
    n_ho = sum(res[s]["clean_holdout"]["sum"] > 0 and res[s]["clean_holdout"]["p_gt"] < 0.05 for s in res)
    n_neg = sum(res[s]["llm_in_sample"]["sum"] < 0 and res[s]["llm_in_sample"]["t"] < -3 for s in res)
    v_is = "supports" if n_is >= 3 else ("contradicts" if n_neg >= 3 else "inconclusive")
    v_ho = "supports" if (v_is == "supports" and n_ho >= 3) else "inconclusive"
    out.update({"n_is_pass": int(n_is), "n_ho_pass": int(n_ho), "n_is_neg": int(n_neg),
                "verdict": {"llm_in_sample": v_is, "clean_holdout": v_ho,
                            "overall": "supports" if v_ho == "supports" else ("contradicts" if v_is == "contradicts" else "inconclusive")},
                "decisive_p": float(sorted(res[s]["llm_in_sample"]["p_gt"] for s in res)[2])})  # 3rd smallest: >= 3 sectors
    save_json("pan6_results.json", out)
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=1, default=str))
