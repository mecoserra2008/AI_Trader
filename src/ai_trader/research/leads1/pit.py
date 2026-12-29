"""D-LEADS1-0 (vi) for the sources of the later reads: >= 10 values per source equal Lake.read_asof at a stamp after
the value became known, and every known_ts <= its stamp. Values only; no statistic.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 \
        --name leads1_pit -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.leads1.pit
"""

from __future__ import annotations

import json
import random
from datetime import timedelta, timezone

import numpy as np
import pandas as pd

from ai_trader.research.leads1 import common as L

SEED = 20261229


def bybit_1h(lk, rng, n=6) -> list[dict]:
    from ai_trader.research.xmacro import data as XD

    rows = []
    for sym in ("BTCUSDT", "ETHUSDT"):
        g = XD.grid_1h(sym, lk)
        ks = [k for k in rng.sample(range(len(g.close)), 4 * n) if np.isfinite(g.close[k])][:n]
        for k in ks:
            close_ms = (g.h0 + k) * 3_600_000
            ct = pd.Timestamp(close_ms, unit="ms", tz="UTC").to_pydatetime()
            stamp = ct + timedelta(minutes=5)
            ev = ct - timedelta(hours=1)
            x = lk.read_asof("bars", stamp, symbols=[sym], start=ev, end=ev + timedelta(seconds=1),
                             filters={"venue": "bybit", "price_type": "last", "freq": "1h"})
            ok = x.height == 1
            rows.append({"src": f"bybit 1h {sym}", "ts": str(ct), "panel": float(g.close[k]), "read_asof": float(x["close"][0]) if ok else None,
                         "known_le_stamp": bool(g.known[k] <= stamp.timestamp() * 1000), "equal": bool(ok and float(x["close"][0]) == float(g.close[k]))})
    return rows


def dvol(lk, rng, n=6) -> list[dict]:
    from ai_trader.research.xmacro import data as XD

    rows = []
    for a in ("BTC", "ETH"):
        dv = XD.load_dvol(a, lk)
        for i in rng.sample(range(len(dv)), n):
            stamp_ms = int(dv["known_ms"].iloc[i]) + 60_000
            val, km = XD.dvol_at(dv, stamp_ms)
            stamp = pd.Timestamp(stamp_ms, unit="ms", tz="UTC").to_pydatetime()
            x = lk.read_asof("alt_series", stamp, symbols=[a], filters={"source": "deribit", "series_id": "dvol_close"},
                             start=stamp - timedelta(hours=6), columns=["event_ts", "value", "known_ts"]).sort("known_ts")
            ok = x.height > 0
            rows.append({"src": f"dvol {a}", "stamp": str(stamp), "panel": val, "read_asof": float(x["value"][-1]) if ok else None,
                         "known_le_stamp": bool(km <= stamp_ms), "equal": bool(ok and float(x["value"][-1]) == val)})
    return rows


def deribit_svi(lk, rng, n=6) -> list[dict]:
    from ai_trader.research.surf import data as sd

    rows = []
    for a in ("BTC", "ETH"):
        sv = sd.svi_inputs(lk, a).to_pandas()
        for i in rng.sample(range(len(sv)), n):
            o = int(sv["o"].iloc[i])
            stamp = pd.Timestamp(o + 60_000, unit="ms", tz="UTC").to_pydatetime()
            ev = pd.Timestamp(o, unit="ms", tz="UTC").to_pydatetime()
            x = lk.read_asof("alt_series", stamp, filters={"source": "deribit_svi", "entity": a, "series_id": "iv_atm_7"},
                             start=ev, end=ev + timedelta(seconds=1), columns=["value", "known_ts"])
            ok = x.height == 1
            rows.append({"src": f"deribit_svi {a} iv_atm_7", "o": str(ev), "panel": float(sv["iv_atm_7"].iloc[i]),
                         "read_asof": float(x["value"][0]) if ok else None, "known_le_stamp": bool(ok and x["known_ts"][0] <= stamp.replace(tzinfo=timezone.utc)),
                         "equal": bool(ok and float(x["value"][0]) == float(sv["iv_atm_7"].iloc[i]))})
    return rows


def main() -> dict:
    from ai_trader.research.leads1 import taker
    from ai_trader.storage.lake import Lake

    lk = Lake()
    rng = random.Random(SEED)
    res = {"bybit_1h": bybit_1h(lk, rng), "dvol": dvol(lk, rng), "deribit_svi": deribit_svi(lk, rng), "flow_1m": taker.pit_check()["rows"]}
    res["pass"] = {k: all(r["equal"] and r["known_le_stamp"] for r in v) for k, v in res.items()}
    res["n"] = {k: len(v) for k, v in res.items() if k != "pass"}
    L.write_json("pit_later.json", res)
    return res


if __name__ == "__main__":
    out = main()
    print(json.dumps(L.jsonable({"pass": out["pass"], "n": out["n"]}), indent=1))
