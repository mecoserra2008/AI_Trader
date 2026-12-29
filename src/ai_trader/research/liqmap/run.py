"""LIQMAP test runs (after registration; RB-1: refuses unless every premise part passed and every id is registered).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name liqmap_<step> --"
    LIQMAP_REGISTRY=<origin hypotheses.yaml> PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.liqmap.run cal|net|decay|oidrop|dchecks

Each step writes data/research/liqmap/res_<step>.json.
"""

from __future__ import annotations

import os
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import cal, dchecks, decay, oidrop
from . import common as C
from . import data as D
from . import premise as P

IDS = ("D-LIQMAP-0", "H-AUD-LQMAP-CAL", "H-AUD-LQ3-DECAY", "H-AUD-LQMAP-NET", "H-MEC-LQ-OIDROP",
       "D-LQM-1", "D-LQM-2", "D-LQM-3", "D-LQ-SIDE", "D-LQ-CARD")


def registry() -> dict:
    """The registry; LIQMAP_REGISTRY (a copy of origin's hypotheses.yaml) patches it in memory when the working tree lags."""
    import yaml

    from ai_trader.research import hypotheses as H

    env = os.environ.get("LIQMAP_REGISTRY")
    if env:
        reg = yaml.safe_load(open(env, encoding="utf-8").read())["hypotheses"]
        H.registry = lambda: reg          # in-memory patch only; research/hypotheses.yaml is not touched
        return reg
    return H.registry()


def require() -> None:
    P.gate()
    reg = registry()
    miss = [i for i in IDS if i not in reg]
    if miss:
        raise SystemExit(f"not registered yet: {miss}")


def _stamp() -> dict:
    return {"computed_at": datetime.now(UTC).isoformat(), "version": C.VERSION, "as_of": C.iso(C.AS_OF)}


def _by(df: pl.DataFrame, col: str) -> dict:
    out = {}
    for k in sorted(df[col].unique().to_list()):
        x = df.filter(pl.col(col) == k)
        out[str(k)] = {"n": x.height, "median_x": float(x["x"].median()), "median_ratio": float(np.exp(x["x"].median())),
                       "ratio_of_sums": float(x["realised"].sum() / max(x["est"].sum(), 1e-9)), "share_zero": float((x["realised"] <= 0).mean())}
    return out


def run_cal() -> dict:
    ev = cal.build_events()
    el = cal.attach_realised(ev.filter(pl.col("covered") & (pl.col("part") != "")))
    el = el.with_columns(pl.Series("x", C.lr(el["realised"].to_numpy(), el["est"].to_numpy())),
                         pl.col("dist_pct").map_elements(cal.dist_bucket, return_dtype=pl.Utf8).alias("dist_b"))
    q = np.quantile(np.unique(el["turnover"].to_numpy()), [1 / 3, 2 / 3])
    el = el.with_columns(pl.when(pl.col("turnover") <= q[0]).then(pl.lit("low")).when(pl.col("turnover") <= q[1]).then(pl.lit("mid"))
                         .otherwise(pl.lit("high")).alias("tier"))
    el.write_parquet(C.out("cal_events_outcome.parquet"))
    res = {"stamp": _stamp()}
    for p in ("A", "B"):
        x = el.filter(pl.col("part") == p)
        r = cal.cal_stats(x["x"].to_numpy(), x["day"].to_numpy(), x["realised"].to_numpy(), x["est"].to_numpy())
        r.update({"symbols": x["symbol"].n_unique(), "by_side": _by(x, "side"), "by_dist": _by(x, "dist_b"), "by_tier": _by(x, "tier"),
                  "by_rank": _by(x, "rank")})
        res[p] = r
    res["pooled_descriptive"] = {"n": el.height, "median_x": float(el["x"].median()), "median_ratio": float(np.exp(el["x"].median())),
                                 "ratio_of_sums": float(el["realised"].sum() / el["est"].sum()), "by_dist": _by(el, "dist_b"),
                                 "by_side": _by(el, "side"), "by_tier": _by(el, "tier")}
    C.save("res_cal.json", res)
    return res


def run_net() -> dict:
    el = pl.read_parquet(C.OUT / "cal_events_outcome.parquet")
    ne = cal.net_estimates(el.drop("x", "dist_b", "tier"))
    ne = ne.filter(pl.col("replay_match"))
    ne = ne.with_columns(pl.col("est_net").fill_null(0.0))
    ne.write_parquet(C.out("net_events_outcome.parquet"))
    res = {"stamp": _stamp(), "replayable": ne.height}
    for p in ("A", "B"):
        x = ne.filter(pl.col("part") == p)
        r = cal.net_stats(x["est"].to_numpy(), x["est_net"].to_numpy(), x["realised"].to_numpy(), x["day"].to_numpy())
        r["symbols"] = x["symbol"].n_unique()
        r["median_net_over_gross"] = float((x["est_net"] / x["est"]).median()) if x.height else None
        r["share_realised_above_net"] = float((x["realised"] > x["est_net"]).mean()) if x.height else None
        res[p] = r
    C.save("res_net.json", res)
    return res


def run_decay() -> dict:
    dh = decay.attach_y(decay.build_hours())
    mt = decay.match(dh)
    mt.write_parquet(C.out("decay_matched.parquet"))
    res = {"stamp": _stamp(), "map_as_of": decay.map_as_of_iso(),
           "pooled": decay.decay_stats(mt["d"].to_numpy(), mt["bucket"].to_numpy(), mt["day"].to_numpy())}
    for p, name in decay.PARTS.items():
        x = mt.filter(pl.col("map") == name)
        res[p] = {"map": name, "descriptive": decay.decay_stats(x["d"].to_numpy(), x["bucket"].to_numpy(), x["day"].to_numpy()),
                  "by_bucket": {b: {"n": x.filter(pl.col("bucket") == b).height, "mean_d": x.filter(pl.col("bucket") == b)["d"].mean()}
                                for b in ("young", "mid", "old")}}
    edges = [0, 3, 7, 10, 14, 20.01]
    ag = {}
    for a, b in zip(edges[:-1], edges[1:]):
        x = mt.filter((pl.col("age_d") >= a) & (pl.col("age_d") < b))
        m, se = C.mean_cluster_se(x["d"].to_numpy(), x["day"].to_numpy()) if x.height > 1 else (None, None)
        ag[f"{a}-{b:g}d"] = {"n": x.height, "days": x["day"].n_unique(), "mean_d": m, "se": se}
    res["by_age_descriptive"] = ag
    C.save("res_decay.json", res)
    return res


def run_oidrop() -> dict:
    ob = oidrop.build_bars()
    u = oidrop.attach_forced(oidrop.units(ob))
    q = np.quantile(np.unique(u["turnover"].to_numpy()), [1 / 3, 2 / 3])
    u = u.with_columns(pl.when(pl.col("turnover") <= q[0]).then(pl.lit("low")).when(pl.col("turnover") <= q[1]).then(pl.lit("mid"))
                       .otherwise(pl.lit("high")).alias("tier"), pl.col("ret").abs().alias("absret"))
    qa = np.quantile(u["absret"].drop_nulls().to_numpy(), [1 / 3, 2 / 3])
    u = u.with_columns(pl.when(pl.col("absret") <= qa[0]).then(pl.lit("small")).when(pl.col("absret") <= qa[1]).then(pl.lit("mid"))
                       .otherwise(pl.lit("large")).alias("move"))
    u.write_parquet(C.out("oidrop_outcome.parquet"))
    res = {"stamp": _stamp(), "absret_terciles": qa.tolist()}
    for p in ("A", "B"):
        x = u.filter(pl.col("part") == p)
        r = oidrop.oidrop_stats(x["share"].to_numpy(), x["day"].to_numpy(), x["forced"].to_numpy(), x["drop_usd"].to_numpy())
        r["symbols"] = x["symbol"].n_unique()
        for col in ("tier", "move"):
            r[f"by_{col}"] = {k: {"n": x.filter(pl.col(col) == k).height, "median_share": float(x.filter(pl.col(col) == k)["share"].median()),
                                  "ratio_of_sums": float(x.filter(pl.col(col) == k)["forced"].sum() / max(x.filter(pl.col(col) == k)["drop_usd"].sum(), 1e-9))}
                              for k in sorted(x[col].unique().to_list())}
        res[p] = r
    C.save("res_oidrop.json", res)
    return res


def run_dchecks() -> dict:
    res = {"stamp": _stamp()}
    for k, f in (("D-LQM-1", dchecks.lqm1), ("D-LQM-2", dchecks.lqm2), ("D-LQM-3", dchecks.lqm3), ("D-LQ-SIDE", dchecks.lq_side),
                 ("D-LQ-CARD", dchecks.lq_card_agree)):
        res[k] = f()
        C.log(k, res[k].get("result"), res[k].get("rate"))
    C.save("res_dchecks.json", res)
    return res


STEPS = {"cal": run_cal, "net": run_net, "decay": run_decay, "oidrop": run_oidrop, "dchecks": run_dchecks}

if __name__ == "__main__":
    require()
    for step in sys.argv[1:]:
        r = STEPS[step]()
        C.log(step, "done")
