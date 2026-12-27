"""OPTW3 O9 tail-hedge overlay for Book v1c (family OPTW3-O9): weekly BTC put spreads / backspreads, unhedged, held to
expiry, marked at 00:00 UTC so the stream aligns with v1c book days. One coin unit per tranche is simulated; the analysis
scales each tranche to the registered budget (debit incl. costs = b of book capital; backspread: the two long puts = b).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name optw3_tail -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.optw3.tail
      -> data/research/optw3/o9_BTC_{tr,dl}.parquet
"""

from __future__ import annotations

import time

from ai_trader.research.optw2 import books as B
from ai_trader.research.optw3 import common as CM
from ai_trader.research.optw3 import sim as SM

TENORS = {35: (35, 28, 49), 63: (63, 49, 84)}
STRUCTS = {"PS25_10": ((-0.25, 1.0), (-0.10, -1.0)), "PS20_05": ((-0.20, 1.0), (-0.05, -1.0)), "BX25_10": ((-0.25, -1.0), (-0.10, 2.0))}


def build(coin: str = "BTC") -> None:
    t_start = time.time()
    ctx = CM.Ctx3(coin)
    ticks, marks = CM.Ticks(coin), CM.Marks(coin, hours=(7,))
    st = SM.Store()
    for d in CM.fridays(coin):
        t0 = CM.ms_of(d, 8)
        S0 = ctx.S_at(t0)
        surf = ctx.surface_for(d, 8)
        if S0 is None or not surf:
            continue
        for T, (tgt, lo, hi) in TENORS.items():
            e = B.pick_expiry(surf, t0, tgt, lo, hi)
            if e is None or e > CM.LAST_EXPIRY:
                continue
            for name, spec in STRUCTS.items():
                if name == "BX25_10" and T != 35:
                    continue
                try:
                    legs = [{"cp": "P", "K": B.strike_delta(ctx, surf[e], d, e, S0, t0, dl, "P"), "e": e, "w": w} for dl, w in spec]
                    if legs[0]["K"] == legs[1]["K"]:
                        r = None
                    else:
                        r = CM.tranche(ctx, ticks, marks, legs, d, 8, lambda lg, S: 1.0, hedge=None, mark_off=0)
                except (ValueError, ZeroDivisionError, KeyError, IndexError) as ex:
                    print(f"skip {d} {name} T{T}: {type(ex).__name__} {ex}", flush=True)
                    r = None
                st.add(r, coin=coin, T=T, struct=name)
        if d.day <= 7 and d.month == 1:
            print(f"{coin} {d} sims {st.sid} {time.time() - t_start:.0f}s", flush=True)
    tr, dl = st.frames()
    CM.save(tr, f"o9_{coin}_tr.parquet")
    CM.save(dl, f"o9_{coin}_dl.parquet")
    print(f"O9 done: {st.sid} sims, {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    build()
