"""H-XMAC-1L: the later out-of-sample read of H-XMAC-1 with frozen coefficients (registered 9727ced).

Read once, on or after 2028-03-06, with fresh ES/NQ daily and VIX9D files (re-downloaded with the user's approval at the
read) and the lake's Bybit 1h bars. The module refuses earlier, or with fewer than 52 eligible weekends.

    .venv/Scripts/python.exe -m ai_trader.research.xmacro.later          # prints the read; record() is a separate call
"""

from __future__ import annotations

import json
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd

from ai_trader.research.xmacro import common as C
from ai_trader.research.xmacro import data as D
from ai_trader.research.xmacro import xmac1

READ_ON_OR_AFTER = date(2028, 3, 6)
FIRST_MONDAY = pd.Timestamp("2026-12-28")
N_WEEKENDS = 52
FROZEN = C.REPORT_DIR / "frozen_xmac1.json"


def frozen_forecast(spec: dict, row: pd.Series) -> float:
    x = np.array([1.0] + [float(row[c]) for c in spec["cols"][1:]])
    return float(np.exp(x @ np.array(spec["b"])) * spec["smear"])


def build(as_of: datetime, frozen: dict) -> pd.DataFrame:
    lk = D.lake()
    grids = {s: D.grid_1h(s, lk, as_of) for s in ("BTCUSDT", "ETHUSDT")}
    vix9, vix = D.load_vix("VIX9D"), D.load_vix("VIX")
    fr = pd.date_range(FIRST_MONDAY - pd.Timedelta(days=3), as_of.date(), freq="W-FRI")
    cw = xmac1.crypto_weekends(fr, grids)
    tabs = {n: xmac1.weekend_table(n, cw, vix9, vix) for n in ("ES", "NQ")}
    rows = []
    for n, t in tabs.items():
        t = t[t["m"] >= FIRST_MONDAY].dropna(subset=xmac1.CTRL + ["lcw", "y"]).copy()
        for m in ("B", "A"):
            t[f"F_{m}"] = [frozen_forecast(frozen["fit"][n][m], r) for _, r in t.iterrows()]
            t[f"L_{m}"] = C.qlike(t["gk_m"], t[f"F_{m}"])
        rows.append(t)
    P = pd.concat(rows, ignore_index=True)
    P["d"] = P["L_A"] - P["L_B"]
    w = P.groupby("m").agg(d=("d", "mean"), k=("d", "size"))
    return w[w["k"] == 2].sort_index()


def read(as_of: datetime | None = None, today: date | None = None) -> dict:
    today = today or datetime.now(timezone.utc).date()
    if today < READ_ON_OR_AFTER:
        raise SystemExit(f"H-XMAC-1L is read on or after {READ_ON_OR_AFTER}; today is {today}")
    as_of = as_of or datetime.now(timezone.utc)
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    w = build(as_of, frozen)
    if len(w) < N_WEEKENDS:
        raise SystemExit(f"only {len(w)} eligible weekends since {FIRST_MONDAY.date()}; the read needs {N_WEEKENDS}")
    w = w.iloc[:N_WEEKENDS]
    r = C.dm_test(w["d"].to_numpy(), xmac1.NW_LAG)
    v = C.seg_verdict(-r["mean_d"], r["p_lt"], r["p_gt"])
    return {"id": "H-XMAC-1L", "segment": "clean_holdout", "verdict": v, "dm": r, "first_monday": str(w.index.min().date()),
            "last_monday": str(w.index.max().date())}


if __name__ == "__main__":
    print(json.dumps(C.jsonable(read()), indent=1, default=str))
