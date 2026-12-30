"""REP-TAILX-TF-L (IP-1 later read of REP-TAILX-TF), frozen at the TFTRAIT premise commit.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 \
        --name tftrait_l -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.tftrait.later

Refuses to run before 2027-07-06 00:00 UTC. Universe: the TradFi stock / ETF perps the lake carried at 1h when the premise
ran (premise.json later_universe, 30 symbols; SPYUSDT excluded). Bars: Lake.read_asof('bars', 2027-07-06 01:00 UTC), bybit
LAST 1h. Panel rule, house sigma, origin table and model exactly as REP-TAILX-TF (filler runs of >= 3 hours removed, the dead
screen on the own window, 60-day own window, 7-day target, |z| > 4, the walk with a refit at every origin and training rows
t' + 7 d <= t from the lake's whole history). Scored origins: Mondays 2027-01-04 .. 2027-06-28. One part: model.part_test.
Supports iff it passes; contradicts iff its contra condition holds; inconclusive otherwise, and if fewer than 10 origins or 8
symbols are scored.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.tftrait import common as C
from ai_trader.research.tftrait import data as D
from ai_trader.research.tftrait import model as M

AS_OF = datetime(2027, 7, 6, 1, 0, tzinfo=UTC)
END = C.ms(2027, 7, 6)


def lake_panel(universe: list[str]) -> dict[str, pl.DataFrame]:
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '400MB'")
    lk.con.execute("SET threads = 1")
    syms = [s for s in universe if s not in C.EXCLUDED]
    L = lk.read_asof("bars", AS_OF, symbols=syms, filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                     columns=["symbol", "event_ts", "open", "high", "low", "close", "volume", "turnover"])
    L = L.with_columns(pl.col("event_ts").dt.epoch("ms").alias("t")).filter(pl.col("t") + C.H1 <= END)
    out = {}
    for (s,), g in L.group_by("symbol"):
        out[str(s)] = g.sort("t").unique("t", keep="last").sort("t").select("t", pl.col("open").alias("o"), pl.col("high").alias("h"), pl.col("low").alias("l"),
                                                                            pl.col("close").alias("c"), pl.col("volume").alias("v"), pl.col("turnover"))
    return out


def run(now_ms: int | None = None) -> dict:
    now_ms = now_ms if now_ms is not None else int(datetime.now(UTC).timestamp() * 1000)
    if now_ms < C.LATER_READ:
        raise SystemExit("REP-TAILX-TF-L: refuses to run before 2027-07-06 00:00 UTC")
    pr = C.gate()
    P = lake_panel(pr["later_universe"])
    tabs, zev, zz = [], [], []
    for s, d0 in sorted(P.items()):
        d, rem = D.screened(d0, "screen")
        ser = D.series(d)
        if len(ser["ev"]) == 0:
            continue
        r = D.tailx_rows(s, ser, {"": ser["z"]}, C.H1, C.OWN_MIN, C.TGT_MIN, removed_ms=d0["t"].to_numpy()[rem], end=END)
        if r.height:
            tabs.append(r)
        e, z = D.z_sample(ser)
        zev.append(e)
        zz.append(z)
    tab = pl.concat(tabs).filter(pl.col("removed_own") <= C.DEAD_SHARE * C.OWN_D * 24)
    w = M.walk(tab, np.concatenate(zev), np.concatenate(zz), first=C.LATER_FIRST, last=C.LATER_LAST)
    r = w["rows"]
    pt = M.part_test(r["t"], r["sym"], r["d"], seed=C.SEED + 91)
    enough = pt.get("origins", 0) >= 10 and pt.get("symbols", 0) >= 8
    v = "supports" if (enough and pt["pass"]) else "contradicts" if (enough and pt["contra"]) else "inconclusive"
    res = {"verdict": v, "part": pt, "enough": enough, "symbols_in_lake": len(P), "refits": [{k: x[k] for k in ("t", "n_train", "n_test", "scored")} for x in w["refits"]]}
    C.save("res_later.json", res)
    return res


if __name__ == "__main__":
    print(run())
