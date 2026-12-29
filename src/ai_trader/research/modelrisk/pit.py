"""D-MODELRISK-0 point-in-time spot checks (protocol step 3; after registration, before the tests).

Per lake source the tests read (bars 1h / 4h / 1d, last, bybit, universe L): 12 seeded (symbol, bar) draws from the frames the
panels use (research.frame.market_frame as of READ_AS_OF); the frame's close must equal Lake.read_asof('bars', known_ts, ...)
at that bar, and no bar in any frame may carry known_ts > READ_AS_OF. Journals: 12 seeded v1 1h scores rows; r_pct must equal
100 ln(close(window_end) / close(window_start)) from Lake.read_asof BTC 1h bars as of the row's scored_at.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.modelrisk import common as C


def bars_checks(n: int = 12) -> dict:
    from ai_trader.research.frame import market_frame
    from ai_trader.storage.lake import Lake

    lake = Lake()
    rng = np.random.default_rng(C.SEED)
    out = {}
    for freq in ("1h", "4h", "1d"):
        rows, max_known_bad = [], 0
        syms = rng.choice(C.UNIVERSE_L, size=n, replace=True)
        cache = {}
        for sym in syms:
            if sym not in cache:
                f = market_frame(str(sym), freq, C.READ_AS_OF, funding=False, oi=False).select("event_ts", "close_ts", "known_ts", "close")
                max_known_bad += int(f.filter(pl.col("known_ts") > C.READ_AS_OF).height)
                cache[sym] = f
            f = cache[sym]
            i = int(rng.integers(0, f.height))
            r = f.row(i, named=True)
            kt = r["known_ts"]
            kt = kt if kt.tzinfo else kt.replace(tzinfo=UTC)
            g = lake.read_asof("bars", kt, symbols=[str(sym)], start=r["event_ts"], end=r["event_ts"] + timedelta(seconds=1),
                               filters={"venue": "bybit", "price_type": "last", "freq": freq}, columns=["event_ts", "close", "known_ts"])
            g = g.filter(pl.col("event_ts") == r["event_ts"])
            v = float(g["close"][0]) if g.height else None
            rows.append({"symbol": str(sym), "event_ts": str(r["event_ts"]), "known_ts": str(kt), "frame_close": float(r["close"]), "read_asof_close": v,
                         "equal": v is not None and abs(v - float(r["close"])) < 1e-12})
        out[freq] = {"rows": rows, "n_equal": sum(x["equal"] for x in rows), "n": len(rows), "bars_known_after_read": max_known_bad}
    return out


def nn_checks(n: int = 12) -> dict:
    from ai_trader.research.modelrisk import nn as N
    from ai_trader.storage.lake import Lake

    lake = Lake()
    _, sc = N.load(C.NN_V1)
    rows1 = [r for (i, h), r in sc.items() if h == "1h" and N.eligible(r) and r.get("r_pct") is not None]
    rng = np.random.default_rng(C.SEED + 1)
    pick = [rows1[j] for j in rng.choice(len(rows1), size=n, replace=False)]
    out = []
    for r in pick:
        sa = datetime.fromisoformat(r["scored_at"])
        ws, we = datetime.fromisoformat(r["window_start"]), datetime.fromisoformat(r["window_end"])
        g = lake.read_asof("bars", sa, symbols=["BTCUSDT"], start=ws - timedelta(hours=2), end=we + timedelta(hours=1),
                           filters={"venue": "bybit", "price_type": "last", "freq": "1h"}, columns=["close_ts", "close"])
        c0 = g.filter(pl.col("close_ts") == ws)["close"]
        c1 = g.filter(pl.col("close_ts") == we)["close"]
        v = 100 * float(np.log(c1[0] / c0[0])) if len(c0) and len(c1) else None
        out.append({"id": r["id"], "r_pct": r["r_pct"], "lake": v, "equal": v is not None and abs(v - r["r_pct"]) < 1e-6})
    return {"rows": out, "n_equal": sum(x["equal"] for x in out), "n": len(out)}


if __name__ == "__main__":
    res = {"bars": bars_checks(), "nn_r_pct": nn_checks(), "read_as_of": C.READ_AS_OF.isoformat()}
    ok = all(v["n_equal"] == v["n"] and v["bars_known_after_read"] == 0 for v in res["bars"].values()) and res["nn_r_pct"]["n_equal"] == res["nn_r_pct"]["n"]
    res["ok"] = ok
    C.save("pit.json", res)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "rows"} if isinstance(v, dict) else v for k, v in res.items()}, indent=1, default=str))
    sys.exit(0)
