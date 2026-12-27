"""V1CH per-coin unmasked daily spec A streams on the TRENDX survivorship-safe daily panel (block V1CH common spec).

Per coin: spec A trades whenever its own rule says so (no entry mask), weight 1, daily marked net R (trendx.common.walk /
trade_pnl, paper costs + funding); NaN before the first warm bar (index LB1) and after the last bar, 0 when flat.
Also stored: the point-in-time eligibility inputs (30-day median turnover, warm flag) and each coin's first bar day.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1500 --slots light --threads 1 --name v1ch_streams -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.v1ch.streams
        -> data/research/v1ch/coin_streams.parquet, coin_med.parquet, coin_meta.json
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ai_trader.research.v1ch import common as V


def build() -> dict:
    from ai_trader.research.trendx import breadth as BR
    from ai_trader.research.trendx import common as C
    from ai_trader.research.trendx import data as DT

    U = BR.Universe(DT.load_insts("daily"))
    el = U.eligible(V.FLOOR)
    coins = sorted({s for s in U.syms if el[:, U.j[s]].any()} | set(V.COINS6))
    days = pd.to_datetime(np.arange(C.D0, C.END + 1), unit="D")
    S = np.full((C.ND, len(coins)), np.nan)
    med = np.full((C.ND, len(coins)), np.nan)
    first_bar, n_tr = {}, {}
    for k, s in enumerate(coins):
        a = U.d[s]
        j = U.j[s]
        med[:, k] = np.where(U.warm[:, j], U.med[:, j], np.nan)       # median turnover where warm (eligibility needs both)
        di = a["di"]
        first_bar[s] = int(a["bday"][0])
        trs = C.walk(a["o"], a["h"], a["l"], a["s_a"], a["sigma"], None, forced_last=int(a["bday"][-1]) < C.END - 1)
        book = np.zeros(C.ND)
        C.trade_pnl(a["inst"], trs, 1.0, book)
        n_tr[s] = len(trs)
        if len(di) <= V.LB1:
            continue
        lo, hi = max(int(di[V.LB1]), 0), min(int(di[-1]), C.ND - 1)
        if hi >= lo:
            S[lo:hi + 1, k] = book[lo:hi + 1]
    V.OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(S, index=days, columns=coins).to_parquet(V.OUT / "coin_streams.parquet")
    pd.DataFrame(med, index=days, columns=coins).to_parquet(V.OUT / "coin_med.parquet")
    meta = {"n_coins": len(coins), "first_bar_day": first_bar, "n_trades": n_tr, "floor": V.FLOOR, "lb1": V.LB1,
            "ever_eligible_20m": int(el.any(axis=0).sum())}
    (V.OUT / "coin_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


if __name__ == "__main__":
    m = build()
    print(json.dumps({k: v for k, v in m.items() if k not in ("first_bar_day", "n_trades")}))
