"""LIQGATE runs (after registration). RB-1: refuses unless every premise part passed and the ids are registered.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1500 --slots light --threads 1 --name liqgate_<step> --"
    LIQGATE_REGISTRY=<origin hypotheses.yaml> PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.liqgate.run <step>

Steps: np, decay, burst, elast, lag (each writes data/research/liqgate/res_<step>.json).
"""

from __future__ import annotations

import json
import os
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.live import gates as G

from . import common as C
from . import data as D
from . import premise as P

IDS = ("D-LIQGATE-0", "H-REP-WS05-10-NP", "H-REP-WS05-10-NP-BTC", "H-AUD-D3LIQ-DECAY", "H-TRT-LQBURST", "H-TRT-LQELAST", "H-MEC-LQ-LAG")


def registry() -> dict:
    """The registry; LIQGATE_REGISTRY (a copy of origin's hypotheses.yaml) patches it in memory when the working tree lags."""
    import yaml

    from ai_trader.research import hypotheses as H

    env = os.environ.get("LIQGATE_REGISTRY")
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
    return {"computed_at": datetime.now(UTC).isoformat(), "version": C.VERSION, "as_of": C.iso(C.AS_OF), "parts": {k: [C.iso(a), C.iso(b)] for k, (a, b) in C.PARTS.items()}}


# ============================================================================ NP
def run_np() -> dict:
    from . import np_

    require()
    syms = sorted(D.clusters()["symbol"].unique().to_list())
    ev, infos = np_.all_events(syms, outcome=True, with_btc=True)
    ev.write_parquet(C.out("np_events.parquet"))
    turn = {i["symbol"]: i.get("turnover") for i in infos if i.get("turnover") is not None}
    res = _stamp() | {"gate_implied_rr_0_60": C.gate_implied_rr((0, 60))}
    for p in C.PARTS:
        npe = np_.eligible(ev.filter(~pl.col("symbol").is_in(G.POOL)), p)
        npb = np_.eligible(ev.filter(~pl.col("symbol").is_in(G.POOL)), p, "n_bins_btc")
        poe = np_.eligible(ev.filter(pl.col("symbol").is_in(G.POOL)), p)
        r = {"primary": np_.rr_stats(npe), "btc": np_.rr_stats(npb, "obs_btc", "exp_btc"), "pool_descriptive": np_.rr_stats(poe)}
        # descriptive: non-pool by turnover tercile (terciles over the part's eligible non-pool symbols)
        ts = sorted(npe["symbol"].unique().to_list())
        tv = np.array([turn.get(s, np.nan) for s in ts])
        if len(ts) >= 9:
            q1, q2 = np.nanquantile(tv, [1 / 3, 2 / 3])
            terc = {s: int(np.searchsorted([q1, q2], v)) for s, v in zip(ts, tv)}
            r["by_turnover_tercile"] = {str(k): np_.rr_stats(npe.filter(pl.col("symbol").is_in([s for s, t in terc.items() if t == k])))
                                        for k in (0, 1, 2)}
        # descriptive: with / without a BTC-elevated bin in the window
        r["btc_el_windows"] = np_.rr_stats(npb.filter(pl.col("btc_el_share") > 0))
        r["btc_calm_windows"] = np_.rr_stats(npb.filter(pl.col("btc_el_share") == 0))
        # descriptive: the realised excess as a multiple of the gate's implied (0, 60] excess for one cluster minute
        g = res["gate_implied_rr_0_60"]
        for k in ("primary", "btc", "pool_descriptive"):
            rr = r[k].get("rr")
            r[k]["implied_scale_vs_gate"] = (rr - 1.0) / (g - 1.0) if rr is not None else None
        res[p] = r
        C.log(p, json.dumps(C.jsonable({k: r[k].get("rr") for k in ("primary", "btc", "pool_descriptive")})))
    C.save("res_np.json", res)
    return res


# ============================================================================ DECAY
def run_decay() -> dict:
    from . import decay

    require()
    q = decay.panel(outcome=True)
    res = _stamp() | {"parts_decay": {"A": [C.iso(C.DECAY_A[0]), C.iso(C.DECAY_A[1])], "B": [C.iso(C.DECAY_B[0]), C.iso(C.DECAY_B[1])]}}
    for nm, (lo, hi) in (("A", C.DECAY_A), ("B", C.DECAY_B)):
        r = {}
        for bk in ((0, 60),) + C.DECAY_BUCKETS:
            r[f"{bk[0]}_{bk[1]}"] = decay.c_stats(decay.sample(q, lo, hi, bk))
        el = decay.sample(q, lo, hi, (0, 60)).filter(pl.col("elevated"))
        r["elevated_0_60_descriptive"] = decay.c_stats(el)
        res[nm] = r
        C.log(nm, json.dumps(C.jsonable({k: v.get("c") for k, v in r.items()})))
    C.save("res_decay.json", res)
    return res


# ============================================================================ traits
def run_burst() -> dict:
    from . import traits

    require()
    t = traits.burst_table(outcome=True)
    t.write_parquet(C.out("burst_table.parquet"))
    r = traits.burst_stats(t)
    np_only = t.filter(~pl.col("symbol").is_in(G.POOL))
    r["non_pool_descriptive"] = {k: v for k, v in traits.burst_stats(np_only).items() if k != "symbols"}
    res = _stamp() | {"burst": r}
    C.save("res_burst.json", res)
    C.log(json.dumps(C.jsonable({k: r.get(k) for k in ("n", "rho", "p_perm", "rho_raw")})))
    return res


def run_elast() -> dict:
    from . import traits

    require()
    t = traits.elast_table(outcome=True)
    t.write_parquet(C.out("elast_table.parquet"))
    r = traits.elast_stats(t)
    res = _stamp() | {"elast": r}
    C.save("res_elast.json", res)
    C.log(json.dumps(C.jsonable({k: r.get(k) for k in ("n", "rho", "p_perm", "rho_raw")})))
    return res


def run_lag() -> dict:
    from . import lag

    require()
    t = lag.prints_table()
    res = _stamp()
    for p, (lo, hi) in C.PARTS.items():
        res[p] = lag.lag_stats(t, lo, hi)
        C.log(p, json.dumps(C.jsonable({k: res[p].get(k) for k in ("p90_cluster_s", "p90_other_s", "ratio", "lb95", "ub95")})))
    C.save("res_lag.json", res)
    return res


STEPS = {"np": run_np, "decay": run_decay, "burst": run_burst, "elast": run_elast, "lag": run_lag}

if __name__ == "__main__":
    STEPS[sys.argv[1]]()
