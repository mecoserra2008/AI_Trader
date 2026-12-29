"""H-LEADS1-RTYL: later read of the RTY arm of XMAC-1 with frozen coefficients, on the first 52 eligible RTY weekends with
Monday >= 2026-12-28 (the H-XMAC-1L window). Block LEADS1, registered 390f270. Read once, on or after 2028-03-06, with a
refreshed RTY daily file and VIX9D (re-downloaded with the user's approval at the read) and the lake's Bybit 1h bars.

    .venv/Scripts/python.exe -m ai_trader.research.leads1.rty        # prints the read; record() is a separate call
"""

from __future__ import annotations

import json
from datetime import date, datetime, timezone

import pandas as pd

from ai_trader.research.leads1 import common as L

FIRST_MONDAY = pd.Timestamp("2026-12-28")
N_WEEKENDS = 52
NW_LAG = 2
FROZEN = L.REPORT_DIR / "frozen_rty.json"


def build(as_of: datetime, frozen: dict) -> pd.Series:
    from ai_trader.research.xmacro import common as XC
    from ai_trader.research.xmacro import data as XD
    from ai_trader.research.xmacro import xmac1
    from ai_trader.research.xmacro.later import frozen_forecast

    lk = XD.lake()
    grids = {s: XD.grid_1h(s, lk, as_of) for s in ("BTCUSDT", "ETHUSDT")}
    vix9, vix = XD.load_vix("VIX9D"), XD.load_vix("VIX")
    fr = pd.date_range(FIRST_MONDAY - pd.Timedelta(days=3), as_of.date(), freq="W-FRI")
    cw = xmac1.crypto_weekends(fr, grids)
    t = xmac1.weekend_table("RTY", cw, vix9, vix)
    t = t[t["m"] >= FIRST_MONDAY].dropna(subset=xmac1.CTRL + ["lcw", "y"]).copy()
    spec = frozen["fit"]["RTY"]
    for m in ("B", "A"):
        t[f"F_{m}"] = [frozen_forecast(spec[m], r) for _, r in t.iterrows()]
        t[f"L_{m}"] = XC.qlike(t["gk_m"], t[f"F_{m}"])
    return (t["L_A"] - t["L_B"]).set_axis(t["m"]).sort_index()


def read_later(as_of: datetime | None = None, today: date | None = None) -> dict:
    from ai_trader.research.xmacro import common as XC

    L.refuse_before("H-LEADS1-RTYL", today)
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    d = build(as_of or datetime.now(timezone.utc), frozen)
    if len(d) < N_WEEKENDS:
        raise SystemExit(f"only {len(d)} eligible RTY weekends since {FIRST_MONDAY.date()}; the read needs {N_WEEKENDS}")
    d = d.iloc[:N_WEEKENDS]
    r = XC.dm_test(d.to_numpy(), NW_LAG)
    return {"id": "H-LEADS1-RTYL", "segment": "clean_holdout", "verdict": L.seg_verdict(-r["mean_d"], r["p_lt"], r["p_gt"], sign=1),
            "dm": r, "first_monday": str(d.index.min().date()), "last_monday": str(d.index.max().date())}


if __name__ == "__main__":
    print(json.dumps(L.jsonable(read_later()), indent=1, default=str))
