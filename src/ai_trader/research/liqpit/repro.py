"""D-LIQ-0 (block LIQPIT, b7f37f4): (b) minute-cache equivalence with features.flow_anomaly.rollup_1m, (c) whole-glob
Lake.read_asof spot checks of hourly values, coverage and ADF / KPSS. Item (a), the H-OF6 reproduction through the chunked
reader, is scratchpad/liqpit/repro_of6.py (its output is read here).

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots heavy --threads 1 --name liqpit_repro -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.liqpit.repro
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.liqpit import build as B
from ai_trader.research.liqpit import common as C

EQ_DAYS = (datetime(2026, 11, 15, tzinfo=UTC), datetime(2026, 12, 13, tzinfo=UTC), datetime(2026, 12, 27, tzinfo=UTC))
EQ_SYMS = ("BTCUSDT", "ETHUSDT", "MAVIAUSDT")


def equivalence() -> dict:
    """(b): our rollup vs fa.rollup_1m(grid=False) on the same point-in-time 3 s rows."""
    from ai_trader.features import flow_anomaly as fa
    from ai_trader.research.forward_tests import _flow_lake

    lake = _flow_lake(None, B.DUCK_MB)
    res, worst = [], 0.0
    pairs = {"bn": "buy_notional", "sn": "sell_notional", "trades": "trades", "mid": "mid", "spread_bps": "spread_bps", "n3s": "n3s"}
    for d in EQ_DAYS:
        df3 = B.read_day(lake, d, list(EQ_SYMS))
        ours = B.rollup_minutes(df3).sort("symbol", "ts")
        ref = fa.rollup_1m(df3, fa.MAX_LAG_S, grid=False).sort("symbol", "event_ts")
        ok = ours.height == ref.height and ours["ts"].equals(ref["event_ts"]) and ours["symbol"].equals(ref["symbol"])
        diffs = {}
        for a, b in pairs.items():
            x = ours[a].cast(pl.Float64).to_numpy()
            y = ref[b].cast(pl.Float64).to_numpy()
            nn = np.isnan(x) == np.isnan(y)
            dd = float(np.nanmax(np.abs(x - y))) if np.isfinite(x - y).any() else 0.0
            diffs[a] = {"max_abs": dd, "nan_pattern_equal": bool(nn.all())}
            ok = ok and nn.all() and dd == 0.0
            worst = max(worst, dd)
        res.append({"day": d.date().isoformat(), "rows3": df3.height, "minutes": ours.height, "equal": bool(ok), "diffs": diffs})
    return {"cases": res, "all_equal": all(r["equal"] for r in res), "max_abs_diff": worst}


def spot_checks(n: int = 12) -> dict:
    """(c): hourly ln S, ln(1 + turnover) and ln(RV + 1e-8) of random valid symbol-hours, recomputed from a whole-glob
    Lake.read_asof (not the day partition) of that symbol over [hour - 1 min, hour + 1 h)."""
    from ai_trader.storage.lake import Lake

    h = pl.read_parquet(C.data("hourly.parquet")).filter(pl.col("valid_s") & pl.col("valid_rv"))
    rng = np.random.default_rng(C.SEED)
    pick = h[np.sort(rng.choice(h.height, n, replace=False)).tolist()]
    lake = Lake()
    lake.con.execute("SET memory_limit = '512MB'")
    lake.con.execute("SET threads = 1")
    out, worst = [], 0.0
    for row in pick.iter_rows(named=True):
        t = row["hour"]
        df = lake.read_asof("flow_3s", C.AS_OF, symbols=[row["symbol"]], start=t - timedelta(minutes=1), end=t + timedelta(hours=1),
                            filters=C.FLOW_FILTERS, columns=B.COLS3)
        df = df.filter(pl.col("known_ts") <= pl.col("event_ts") + timedelta(seconds=3 + C.MAX_LAG_S)).sort("event_ts")
        inh = df.filter(pl.col("event_ts") >= t)
        sp, cov = inh["spread_bps"].cast(pl.Float64).to_numpy(), inh["book_cov"].cast(pl.Float64).to_numpy()
        ok = np.isfinite(sp)
        S = float(np.sum(sp[ok] * cov[ok]) / np.sum(cov[ok]))
        turn = float(inh["buy_notional"].cast(pl.Float64).sum() + inh["sell_notional"].cast(pl.Float64).sum())
        mm = (df.with_columns(pl.col("event_ts").dt.truncate("1m").alias("m")).group_by("m")
              .agg(pl.col("mid").drop_nulls().last()).sort("m"))
        tm = np.array(mm["m"].dt.epoch("ms").to_list(), np.int64)
        lmid = np.log(mm["mid"].cast(pl.Float64).to_numpy())
        r = [lmid[i] - lmid[i - 1] for i in range(1, len(tm)) if tm[i] - tm[i - 1] == C.MS_M and tm[i] >= C.ms(t)
             and np.isfinite(lmid[i]) and np.isfinite(lmid[i - 1])]
        rv = 60.0 / len(r) * float(np.sum(np.square(r)))
        mine = {"lnS": row["y"], "lnT": row["lnT"], "lnRV": row["lnRV"]}
        ref = {"lnS": float(np.log(S)), "lnT": float(np.log1p(turn)), "lnRV": float(np.log(rv + 1e-8))}
        diff = {k: abs(mine[k] - ref[k]) for k in mine}
        worst = max(worst, *diff.values())
        out.append({"symbol": row["symbol"], "hour": str(t), "diff": diff, "n_r": len(r)})
    return {"checks": out, "n": len(out), "max_abs_diff": worst, "pass": bool(worst < 1e-9)}


def coverage() -> dict:
    h = pl.read_parquet(C.data("hourly.parquet"))
    res = {}
    for part, cond in (("A", pl.col("hour") < C.SPLIT), ("B", pl.col("hour") >= C.SPLIT)):
        g = h.filter(cond)
        res[part] = {"symbols": g["symbol"].n_unique(), "symbol_hours": g.height, "valid_spread_hours": int(g["valid_s"].sum()),
                     "valid_rv_hours": int(g["valid_rv"].sum()), "distinct_hours": g["hour"].n_unique()}
    ih = pl.read_parquet(C.data("index_1h.parquet"))
    res["index_hours"] = {"A": int((ih["hour"] < C.SPLIT).sum()), "B": int((ih["hour"] >= C.SPLIT).sum())}
    try:
        res["build_log"] = [json.loads(x) for x in C.out("build_minutes.jsonl").read_text(encoding="utf-8").splitlines()]
    except FileNotFoundError:
        res["build_log"] = None
    return res


def stationarity() -> dict:
    """ADF and KPSS (statsmodels, constant) on each U66 symbol's valid hourly log-spread series and on ln RVm."""
    from statsmodels.tsa.stattools import adfuller, kpss

    h = pl.read_parquet(C.data("hourly.parquet")).filter(pl.col("symbol").is_in(list(C.U66)) & pl.col("y").is_not_null())
    adf_rej, kpss_rej, n = 0, 0, 0
    for (_s,), g in h.group_by("symbol"):
        y = g.sort("hour")["y"].to_numpy()
        if len(y) < 200:
            continue
        n += 1
        adf_rej += adfuller(y, autolag="AIC")[1] < 0.05
        kpss_rej += kpss(y, regression="c", nlags="auto")[1] < 0.05
    ih = pl.read_parquet(C.data("index_1h.parquet"))
    x = np.log(ih["RVm"].to_numpy())
    return {"symbols": n, "adf_reject_share": adf_rej / max(n, 1), "kpss_reject_share": kpss_rej / max(n, 1),
            "lnRVm_adf_p": float(adfuller(x, autolag="AIC")[1]), "lnRVm_kpss_p": float(kpss(x, regression="c", nlags="auto")[1])}


def run() -> dict:
    try:
        of6 = json.loads(C.out("repro_of6.json").read_text(encoding="utf-8"))
        r = of6["of6"]
        ratio = r.get("est")
        nev = r.get("n_events") or r.get("events")
        a = {"ratio": ratio, "raw": {k: v for k, v in r.items() if not isinstance(v, (list, dict))}, "reader": of6["reader"], "secs": of6["secs"],
             "pass": bool(ratio is not None and min(abs(ratio - 1.42585), abs(ratio - 1.42593)) <= 5e-5
                          and (nev is None or abs(int(nev) - 42900) <= 60))}
    except FileNotFoundError:
        a = {"pass": None, "note": "repro_of6.json missing"}
    res = {"a_of6": a, "b_equivalence": equivalence(), "c_spot_checks": spot_checks(), "coverage": coverage(), "stationarity": stationarity()}
    C.save("repro.json", res)
    return res


if __name__ == "__main__":
    print(json.dumps(C.jsonable(run()), indent=1)[:8000])
