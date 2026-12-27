"""METALS executability (D-METALS-4; registered 2c6351b): venues, contract sizes vs the live $2 risk unit, the minimum
account for the MET-SA sizing and the cost feasibility (k* vs the pre-declared venue multiples). Report only; research is
capital-agnostic, so nothing is dropped for lack of capital. Cached data only (yfinance raw closes, the Bybit instrument
snapshot data/catalog/bybit_instruments_2026-11-07.parquet, Bybit funding in the lake, read-only).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 700 --slots light --threads 1 --name metals_x -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.metals.execution      # -> data/research/metals/execution.json
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ai_trader.research.metals import common as C

RISK_UNIT = 2.0
# CME contract units (yfinance quotes per oz / per lb); micro: MGC 10 oz, SIL 1000 oz, MHG 2500 lb; no PL / PA micro
FULL = {"GC": 100, "SI": 5000, "HG": 25000, "PL": 50, "PA": 100}
MICRO = {"GC": ("MGC", 10), "SI": ("SIL", 1000), "HG": ("MHG", 2500)}
BYBIT = {"GC": "XAUUSDT", "SI": "XAGUSDT"}


def bybit_snapshot() -> dict:
    p = pd.read_parquet(C.ROOT / "data" / "catalog" / "bybit_instruments_2026-11-07.parquet")
    p = p[(p.category == "linear") & (p.contractType == "LinearPerpetual")]
    out = {}
    for s in ("XAUUSDT", "XAGUSDT", "XAUTUSDT", "PAXGUSDT"):
        q = p[p.symbol == s]
        if len(q):
            r = q.iloc[0]
            out[s] = {k: (str(r[k]) if k == "launchTime" else (float(r[k]) if pd.notna(r[k]) else None))
                      for k in ("launchTime", "tickSize", "qtyStep", "minNotional", "maxLeverage", "fundingInterval", "lastPrice", "turnoverUsd", "oiUsd", "turnover7dAvgUsd")}
            out[s]["assetClass"] = str(r["assetClass"])
    other = p[p.baseCoin.isin(["XPT", "XPD", "XCU", "COPPER", "HG", "PLAT", "PALL"])]
    out["_copper_platinum_palladium_listed"] = sorted(other.symbol.tolist())
    return out


def bybit_funding() -> dict:
    import duckdb

    con = duckdb.connect()
    q = ("select symbol, count(*) n, min(event_ts) t0, max(event_ts) t1, avg(rate) m, avg(abs(rate)) a, "
         "avg(case when rate > 0 then 1.0 else 0.0 end) pos from read_parquet('{p}', hive_partitioning=1, union_by_name=1) "
         "where symbol in ('XAUUSDT','XAGUSDT','XAUTUSDT','PAXGUSDT') group by 1").format(p=(C.ROOT / "data" / "lake" / "funding" / "venue=bybit" / "**" / "*.parquet").as_posix())
    df = con.execute(q).df()
    return {r.symbol: {"n": int(r.n), "first": str(r.t0), "last": str(r.t1), "mean_ann_long_pays": float(r.m * 6 * 365), "mean_abs_ann": float(r.a * 6 * 365),
                       "share_positive": float(r.pos)} for r in df.itertuples()}


def run() -> dict:
    from ai_trader.research.metals import sleeve as SL
    from ai_trader.research.trendsr import data as D

    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "risk_unit_usd": RISK_UNIT}
    P, fr, meta, rf, fx, cfg = SL.panel()
    P.extras.pop("sigs", None)
    s = SL._sim(P, cfg, rf)
    N = pd.DataFrame(s["N"], index=s["dates"], columns=s["names"])
    nav0 = cfg.nav0
    last2 = N.loc[pd.Timestamp("2024-12-23"):]
    rows = {}
    for m in C.METALS:
        f = D.roll_frame(m, mode="cal")
        px = float(f["close"].iloc[-1])
        r = np.log1p(f["adj"].diff() / f["close"].shift(1)).dropna()
        sd_d = float(r.iloc[-60:].std(ddof=1))
        full_not = px * FULL[m]
        held = last2[m][last2[m] != 0].abs()
        mean_n = float(held.mean()) if len(held) else float("nan")
        o = {"last_date": str(f.index[-1].date()), "price": px, "daily_sigma_60d": sd_d,
             "full": {"units": FULL[m], "notional": full_not, "risk_1sigma": full_not * sd_d, "risk_4sigma": 4 * full_not * sd_d,
                      "x_risk_unit_4sigma": 4 * full_not * sd_d / RISK_UNIT},
             "mean_abs_contracts_at_nav_1e8_last2y": mean_n,
             "min_nav_one_full_contract": nav0 / mean_n if mean_n and np.isfinite(mean_n) else None}
        if m in MICRO:
            code, u = MICRO[m]
            mn = px * u
            o["micro"] = {"code": code, "units": u, "notional": mn, "risk_1sigma": mn * sd_d, "risk_4sigma": 4 * mn * sd_d, "x_risk_unit_4sigma": 4 * mn * sd_d / RISK_UNIT,
                          "min_nav_one_micro": nav0 / mean_n * u / FULL[m] if mean_n and np.isfinite(mean_n) else None}
        if m in BYBIT:
            qty_for_unit = RISK_UNIT / (4 * px * sd_d)
            o["bybit"] = {"symbol": BYBIT[m], "qty_for_2usd_at_4sigma_oz": qty_for_unit, "notional_for_2usd_at_4sigma": qty_for_unit * px}
        rows[m] = o
    res["per_metal"] = rows
    res["min_nav_all_five_full"] = max(v["min_nav_one_full_contract"] for v in rows.values() if v["min_nav_one_full_contract"])
    res["min_nav_micro_where_available"] = max([v["micro"]["min_nav_one_micro"] for v in rows.values() if "micro" in v] +
                                               [v["min_nav_one_full_contract"] for k, v in rows.items() if "micro" not in v])
    res["bybit_instruments"] = bybit_snapshot()
    res["bybit_funding"] = bybit_funding()
    sj = json.loads((C.OUT / "sleeve.json").read_text(encoding="utf-8"))
    res["kstar"] = sj["kstar"]
    res["venue_feasible"] = {v: bool(sj["kstar"] is None or sj["kstar"] >= mlt) for v, mlt in C.VENUE_MULT.items()}
    (C.OUT / "execution.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    print(json.dumps(run(), indent=1, default=float)[:7000])
