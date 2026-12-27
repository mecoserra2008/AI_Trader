"""OPTW3 O10 structured income (family OPTW3-O10): covered calls (short calls on a long coin) and cash-secured puts, unhedged,
held to expiry, on the declared grid delta {0.10, 0.25, 0.40} x tenor {7 (5-9 d) weekly, 35 (28-49 d) laddered 1/5} x
{CC, CSP} x {BTC, ETH}. Overlay P&L = premium received - payoff - costs (execution hierarchy).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name optw3_o10 -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.optw3.income BTC|ETH
      -> data/research/optw3/o10_<coin>_{tr,dl}.parquet, o10_<coin>_bh.parquet (Friday 08:00 perp opens)
"""

from __future__ import annotations

import sys
import time

import polars as pl

from ai_trader.research.optw2 import books as B
from ai_trader.research.optw3 import common as CM
from ai_trader.research.optw3 import sim as SM

TENORS = {7: (7, 5, 9, 1.0), 35: (35, 28, 49, 0.2)}
DELTAS = (0.10, 0.25, 0.40)


def build(coin: str) -> None:
    t_start = time.time()
    ctx = CM.Ctx3(coin)
    ticks, marks = CM.Ticks(coin), CM.Marks(coin, hours=(7,))
    st = SM.Store()
    bh = []
    for d in CM.fridays(coin):
        t0 = CM.ms_of(d, 8)
        S0 = ctx.S_at(t0)
        bh.append({"day": d, "S": S0})
        surf = ctx.surface_for(d, 8)
        if S0 is None or not surf:
            continue
        for T, (tgt, lo, hi, frac) in TENORS.items():
            e = B.pick_expiry(surf, t0, tgt, lo, hi)
            if e is None or e > CM.LAST_EXPIRY:
                continue
            q = CM.CAP / S0 * frac
            for dl in DELTAS:
                for cp in ("C", "P"):
                    try:
                        K = B.strike_delta(ctx, surf[e], d, e, S0, t0, dl if cp == "C" else -dl, cp)
                        r = CM.tranche(ctx, ticks, marks, [{"cp": cp, "K": K, "e": e, "w": -1.0}], d, 8, lambda legs, S, q=q: q)
                    except (ValueError, ZeroDivisionError, KeyError, IndexError) as ex:
                        print(f"skip {coin} {d} T{T} {dl} {cp}: {type(ex).__name__} {ex}", flush=True)
                        r = None
                    st.add(r, coin=coin, T=T, delta=dl, cp=cp, K=K if r else None)
        if d.day <= 7 and d.month == 1:
            print(f"{coin} {d} sims {st.sid} {time.time() - t_start:.0f}s", flush=True)
    tr, dlf = st.frames()
    CM.save(tr, f"o10_{coin}_tr.parquet")
    CM.save(dlf, f"o10_{coin}_dl.parquet")
    CM.save(pl.DataFrame(bh), f"o10_{coin}_bh.parquet")
    print(f"{coin} O10 done: {st.sid} sims, {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    build(sys.argv[1])
