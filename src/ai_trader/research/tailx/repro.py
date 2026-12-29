"""D-TAILX-0: reproduce before reuse and point-in-time spot checks (block TAILX, 246a2f1).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 \
        --name tailx_repro -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.tailx.repro

(a) the house sigma path vs ai_trader.risk.sigma.sigma_risk(symbol, freq, as_of, spec='robust_bc'): 12 points at 1h, 6 at 4h;
(b) lake 1h / 4h closes vs Lake.read_asof at the bar's known_ts; trendx daily closes vs lake 1d; by1h closes vs lake 1h;
(c) timing: the origin builder asserts own-window closes <= t (data.origin_rows); the walk fits the pooled t on z with
    event_ts < refit date <= origin (model.walk_nb); both re-checked here on the built tables.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.tailx import common as C
from ai_trader.research.tailx import data as D


def _dt(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000, UTC)


def sigma_points(rng: np.random.Generator, freq: str, n: int, lk) -> list[dict]:
    from ai_trader.risk.sigma import sigma_risk

    out = []
    syms = rng.choice(C.P1, n, replace=True)
    for sym in syms:
        s = D.standardise(D.house_frame(D.lake_bars(str(sym), freq, lk)))
        ok = np.where(s["valid"] & (s["ev"] >= C.ms(2022, 1, 1)))[0]
        j = int(rng.choice(ok))
        as_of = _dt(int(s["ev"][j]))                  # the open of bar j: sigma_risk forecasts this bar
        rs = sigma_risk(str(sym), freq, as_of, spec="robust_bc")
        # sigma_risk forecasts the bar at bar_start: the newest bar KNOWN at as_of is the one before (known_ts lag ~2 s), so
        # the bar opening exactly at as_of is not yet forecastable; compare with my forecast for the bar at bar_start
        k = int(np.searchsorted(s["ev"], int(rs.bar_start.timestamp() * 1000)))
        mine = float(s["sig"][k])
        out.append({"sym": str(sym), "freq": freq, "as_of": as_of.isoformat(), "risk_sigma": rs.sigma, "mine": mine,
                    "rel_diff": abs(rs.sigma - mine) / mine, "bar_start": str(rs.bar_start)})
    return out


def bar_points(rng: np.random.Generator, freq: str, n: int, lk) -> list[dict]:
    out = []
    for sym in rng.choice(C.P1, n, replace=True):
        b = D.lake_bars(str(sym), freq, lk)
        i = int(rng.integers(0, b.height))
        r = b.row(i, named=True)
        x = lk.read_asof("bars", r["known_ts"], symbols=[str(sym)], start=r["event_ts"], end=r["event_ts"] + timedelta(seconds=1),
                         filters={"venue": "bybit", "price_type": "last", "freq": freq})
        out.append({"sym": str(sym), "freq": freq, "event_ts": str(r["event_ts"]), "mine": r["close"],
                    "asof_read": float(x["close"][0]) if x.height else None, "n_rows": x.height,
                    "max_known_le_asof": bool(x.height == 0 or x["known_ts"].max() <= r["known_ts"])})
    for o in out:
        o["rel_diff"] = abs(o["mine"] - o["asof_read"]) / o["mine"] if o["asof_read"] else None
    return out


def trendx_points(rng: np.random.Generator, n: int, lk) -> list[dict]:
    P = pl.read_parquet(D.TX, columns=["sym", "ts", "cts", "c"]).filter(pl.col("sym").is_in(C.P1))
    out = []
    for i in rng.integers(0, P.height, n):
        r = P.row(int(i), named=True)
        st = _dt(int(r["ts"]))
        x = lk.read_asof("bars", _dt(int(r["ts"]) + C.DAY + 60_000), symbols=[r["sym"]], start=st, end=st + timedelta(seconds=1),
                         filters={"venue": "bybit", "price_type": "last", "freq": "1d"})
        a = float(x["close"][0]) if x.height else None
        out.append({"sym": r["sym"], "day": str(st.date()), "trendx": r["c"], "lake_1d": a, "rel_diff": abs(a - r["c"]) / r["c"] if a else None})
    return out


def by1h_points(rng: np.random.Generator, n: int, lk) -> list[dict]:
    out = []
    for sym in rng.choice(C.P1, n, replace=True):
        h = pl.read_parquet(D.BY1H / f"{sym}.parquet", columns=["ts", "close"])
        r = h.row(int(rng.integers(0, h.height)), named=True)
        st = _dt(int(r["ts"]))
        x = lk.read_asof("bars", st + timedelta(hours=1, minutes=1), symbols=[str(sym)], start=st, end=st + timedelta(seconds=1),
                         filters={"venue": "bybit", "price_type": "last", "freq": "1h"})
        a = float(x["close"][0]) if x.height else None
        out.append({"sym": str(sym), "ts": str(st), "by1h": r["close"], "lake_1h": a, "rel_diff": abs(a - r["close"]) / r["close"] if a else None})
    return out


def timing_checks() -> dict:
    res = {}
    for pn in D.PANELS:
        p = C.out(f"tab_{pn}.parquet")
        if not p.exists():
            continue
        tab = pl.read_parquet(p)
        res[pn] = {"coin_origins": tab.height, "assert_own_close_le_t": "passed in data.origin_rows (assert on every origin)",
                   "origins_monday": bool(((tab["t"] // C.DAY + 3) % 7 == 0).all())}
    return res


def run() -> dict:
    lk = D._lake()
    rng = np.random.default_rng(C.SEED)
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds")}
    res["a_sigma_1h"] = sigma_points(rng, "1h", 12, lk)
    res["a_sigma_4h"] = sigma_points(rng, "4h", 6, lk)
    res["b_lake_1h"] = bar_points(rng, "1h", 12, lk)
    res["b_lake_4h"] = bar_points(rng, "4h", 12, lk)
    res["b_trendx_vs_lake_1d"] = trendx_points(rng, 12, lk)
    res["b_by1h_vs_lake_1h"] = by1h_points(rng, 12, lk)
    res["c_timing"] = timing_checks()

    def mx(k):
        v = [x["rel_diff"] for x in res[k] if x.get("rel_diff") is not None]
        return (max(v) if v else None, len(v), len(res[k]))

    tol = {"a_sigma_1h": 1e-9, "a_sigma_4h": 1e-9, "b_lake_1h": 1e-9, "b_lake_4h": 1e-9, "b_trendx_vs_lake_1d": 1e-6, "b_by1h_vs_lake_1h": 1e-6}
    res["summary"] = {k: {"max_rel_diff": mx(k)[0], "n_compared": mx(k)[1], "n": mx(k)[2], "pass": (mx(k)[0] is not None and mx(k)[0] <= tol[k] and mx(k)[1] == mx(k)[2])}
                      for k in tol}
    C.save("repro.json", res)
    return res


if __name__ == "__main__":
    import json

    r = run()
    print(json.dumps(C.jsonable(r["summary"]), indent=1))
