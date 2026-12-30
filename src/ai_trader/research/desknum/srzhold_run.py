"""AUD-SRZ-HOLD-BN test (DESKNUM part 2; frozen at the premise commit). RB-1: refuses to start unless
data/research/desknum2/premise.json exists with every check passed.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.desknum.srzhold_run resolve <shard> <n_shards>
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.desknum.srzhold_run stats

resolve  per coin: srz.outcomes.resolve (frozen) on the Binance 1m klines for the premise's events ->
         data/research/desknum2/resolved/<sym>.parquet (code, tmin; row-aligned with events/<sym>.parquet)
stats    the registered rule (out-of-universe coins, E1 and E2: mean(hold - printed) with coin-day CR1 90 % interval inside
         +-0.05 in both eras; HO reported with the same rule) and the arms (no verdict weight) -> res.json
"""

from __future__ import annotations

import sys

import numpy as np
import polars as pl

from . import srzhold as S
from . import srzhold_premise as PR

RES = S.OUT / "resolved"


def resolve(shard: int, n: int) -> None:
    S.gate()
    fs = sorted(S.EVD.glob("*.parquet"))
    for i, f in enumerate(fs):
        if i % n != shard:
            continue
        p = RES / f.name
        if p.is_file():
            continue
        ev = pl.read_parquet(f)
        r = S.resolve_events(ev, f.stem)
        r.select(pl.col("ts"), pl.col("code").cast(pl.Int8), pl.col("tmin").cast(pl.Int16)).write_parquet(S.guard(p), compression="zstd")
        S.log(f.stem, ev.height, r["code"].value_counts().sort("code").rows())
        del ev, r


def table() -> pl.DataFrame:
    parts = []
    for f in sorted(S.EVD.glob("*.parquet")):
        ev = pl.read_parquet(f)
        r = pl.read_parquet(RES / f.name)
        if r.height != ev.height or not (r["ts"] == ev["ts"]).all():
            raise RuntimeError(f"{f.stem}: resolved rows misaligned")
        parts.append(ev.with_columns(r["code"], r["tmin"]))
    return PR.with_groups(pl.concat(parts, how="vertical_relaxed"))


def _cm(d: pl.DataFrame, cl: str = "cl") -> dict:
    e = (d["code"] == 1).cast(pl.Float64).to_numpy() - d["p"].to_numpy().astype(float)
    r = S.cluster_mean(e, d[cl].to_numpy())
    return r | {"coins": d["sym"].n_unique(), "hold": float((d["code"] == 1).mean()) if d.height else None,
                "p_mean": float(d["p"].mean()) if d.height else None}


def _rel_bins(d: pl.DataFrame, nb: int = 10) -> list[dict]:
    if d.height == 0:
        return []
    p = d["p"].to_numpy().astype(float)
    y = (d["code"] == 1).to_numpy().astype(float)
    q = np.quantile(p, np.linspace(0, 1, nb + 1))
    b = np.clip(np.searchsorted(q, p, side="right") - 1, 0, nb - 1)
    return [{"p": float(p[b == i].mean()), "y": float(y[b == i].mean()), "n": int((b == i).sum())} for i in range(nb) if (b == i).any()]


def stats() -> dict:
    from ai_trader.desk.challenge import ZONE_CONF, ZONE_SIG1H
    from ai_trader.research.srz.zones import GROUPS

    S.gate()
    T = table()
    codes = {}
    for (g, e), d in T.group_by(["group", "era"]):
        vc = dict(d["code"].value_counts().rows())
        codes[f"{g}|{e}"] = {str(k): int(v) for k, v in sorted(vc.items())} | {"events": d.height}
    R = T.filter(pl.col("code").is_in([0, 1]))
    out = {"codes": codes, "primary": {}, "arms": {}}
    rules = {}
    for e in ("E1", "E2", "HO"):
        d = R.filter((pl.col("group") == "out") & (pl.col("era") == e))
        r = _cm(d)
        rules[e] = S.era_rule(r, r["coins"])
        out["primary"][e] = r | {"passes": rules[e][0], "fails": rules[e][1]}
    out["verdict_is"] = S.two_era_verdict(rules["E1"], rules["E2"])
    out["verdict_ho"] = S.era_verdict(rules["HO"])
    pts = [out["primary"][e]["p_tost"] for e in ("E1", "E2")]
    out["decisive_p_is"] = max(p if p is not None else 1.0 for p in pts)
    out["decisive_p_ho"] = out["primary"]["HO"]["p_tost"] if out["primary"]["HO"]["p_tost"] is not None else 1.0
    A = out["arms"]
    for e in ("E1", "E2", "HO"):
        o = R.filter((pl.col("group") == "out") & (pl.col("era") == e))
        f = R.filter((pl.col("group") == "fit") & (pl.col("era") == e))
        a = {"fit23_on_binance": _cm(f), "day_clusters": _cm(o, "dcl"),
             "side_up": _cm(o.filter(pl.col("side") > 0)), "side_down": _cm(o.filter(pl.col("side") < 0)),
             "conf_1": _cm(o.filter(pl.col("conf") == 1)), "conf_ge2": _cm(o.filter(pl.col("conf") >= 2)),
             "first_test": _cm(o.filter(pl.col("ptests") == 0)), "retest": _cm(o.filter(pl.col("ptests") > 0)),
             "l_zone_qualifying": _cm(o.filter((pl.col("d_near") <= ZONE_SIG1H) & (pl.col("conf") >= ZONE_CONF))),
             "vs_geometric_null": S.cluster_mean((o["code"] == 1).cast(pl.Float64).to_numpy() - o["p_null"].to_numpy().astype(float), o["cl"].to_numpy()),
             "printed_0dp": S.cluster_mean((o["code"] == 1).cast(pl.Float64).to_numpy() - np.round(o["p"].to_numpy().astype(float), 2), o["cl"].to_numpy()),
             "reliability": _rel_bins(o), "reliability_fit": _rel_bins(f)}
        for gi, gname in enumerate(GROUPS):
            a[f"group_{gname}"] = _cm(o.filter((pl.col("groups") & (1 << gi)) > 0))
        # coin-equal weights: mean of per-coin means, coin-level SE
        cm = o.group_by("sym").agg(((pl.col("code") == 1).cast(pl.Float64) - pl.col("p")).mean().alias("e"), pl.len().alias("n"))
        x = cm["e"].to_numpy()
        a["coin_equal"] = {"coins": len(x), "mean": float(x.mean()) if len(x) else None,
                           "se": float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None,
                           "worst5": sorted(zip(cm["sym"].to_list(), [round(float(v), 4) for v in x]), key=lambda t: -abs(t[1]))[:5]}
        A[e] = a
    out["fit_minus_out"] = {e: (A[e]["fit23_on_binance"]["mean"] - out["primary"][e]["mean"])
                            if A[e]["fit23_on_binance"]["mean"] is not None and out["primary"][e]["mean"] is not None else None for e in ("E1", "E2", "HO")}
    S.save("res.json", out)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "resolve":
        resolve(int(sys.argv[2]), int(sys.argv[3]))
    elif sys.argv[1] == "stats":
        import json

        r = stats()
        S.log(json.dumps(S.jsonable({k: r[k] for k in ("verdict_is", "verdict_ho", "decisive_p_is", "decisive_p_ho")} | {
            e: {k: r["primary"][e].get(k) for k in ("n", "clusters", "coins", "mean", "lb90", "ub90", "hold", "p_mean")} for e in ("E1", "E2", "HO")}), default=str))
