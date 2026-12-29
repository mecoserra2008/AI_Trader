"""H-REP-FREAD-TF-L: the IP-1 later read of REP-FREAD-TF (void on the data at registration: READAUD's origins already held
the TradFi origins with a 90-day history, and only 4 new extreme TradFi origins existed). Frozen with the registration.

Origins: 00:00 UTC settlements of xs-TradFi perps (desk/xs.py TRADFI_TYPES, lake instruments as of the read) with a full
90-day lake funding history, 2027-01-01 <= t <= 2027-06-23 (the 7-day outcome ends by 2027-06-30). READAUD's read-out and
outcome code unchanged (readaud.fread origins / origin_features / eligible / arm_values / test_median), on lake funding read
point in time at READ_AS_OF. Internal split: Part A t < 2027-04-01 <= Part B. Per part: median ln(realised 7 d / run-rate),
ISO-week cluster bootstrap (B 2,000, seed 20261229), p_reg = share of draws >= ln 0.8; analytic companion: the week sign test.

    .venv/Scripts/python.exe -W ignore -m ai_trader.research.xvrep.later read      (refuses before 2027-07-15)
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.xvrep import common as C

READ_ON = C.utc(2027, 7, 15)
LO, HI = C.ms(2027, 1, 1), C.ms(2027, 6, 23)
SPLIT = C.ms(2027, 4, 1)


def read(now: datetime | None = None) -> dict:
    from ai_trader.desk import xs as X
    from ai_trader.research.readaud import common as RC
    from ai_trader.research.readaud import fread as F
    from ai_trader.research.xvrep import fread_tf as T

    now = now or datetime.now(UTC)
    if now < READ_ON:
        raise SystemExit(f"H-REP-FREAD-TF-L reads on or after {READ_ON:%Y-%m-%d}")
    types = RC.lake_symbol_types(now)
    tf = sorted(s for s, t in types.items() if t in X.TRADFI_TYPES)
    fd = RC.lake_funding(tf, None, as_of=now)
    if fd.height == 0 or int(fd["event_ts"].dt.epoch("ms").max()) < C.ms(2027, 6, 30, 16):
        raise SystemExit("lake funding does not reach 2027-06-30 16:00 UTC")
    rows = []
    for (s,), g in fd.group_by(["symbol"]):
        g = g.sort("event_ts")
        ts, r = g["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64), g["rate"].to_numpy().astype(float)
        o = F.origins(ts)
        o = o[(ts[o] >= LO) & (ts[o] <= HI)]
        if not len(o):
            continue
        f = F.origin_features(ts, r, o, realised=True)
        rows.append(pl.DataFrame({"symbol": [s] * len(o), "t": ts[o], **f}))
    df = pl.concat(rows, how="vertical_relaxed")
    el = F.eligible(df).with_columns(pl.Series("part", np.where(F.eligible(df)["t"].to_numpy() < SPLIT, "A", "B").astype(object)))
    res = {"counts": {"origins": df.height, "eligible": el.group_by("part").len().sort("part").to_dicts(), "symbols": el["symbol"].n_unique()}}
    for p in ("A", "B"):
        y, g = F.arm_values(el.filter(pl.col("part") == p), "7D_LAST")
        t = F.test_median(y, g)
        t["week_sign"] = T.week_sign(y, g)
        res[p] = t
    sp = {p: {"pass": bool(res[p].get("median") is not None and res[p]["median"] < T.THR and (res[p].get("p_reg") or 1) < 0.05),
              "fail": bool((res[p].get("p_opp") or 1) < 0.05)} for p in ("A", "B")}
    va, vb, ov = C.two_seg(sp["A"]["pass"], sp["A"]["fail"], sp["B"]["pass"], sp["B"]["fail"])
    res["verdicts"] = {"A": va, "B": vb, "overall": ov}
    C.save("later_fread_tf.json", res)
    return res


if __name__ == "__main__":
    if sys.argv[1:] == ["read"]:
        print(json.dumps(C.jsonable(read()), indent=1)[:3000])
