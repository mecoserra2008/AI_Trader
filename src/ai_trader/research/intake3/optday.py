"""INTAKE3 option-day build: PIT D+1 ATM implied variance and the 1-day short ATM straddle on EVERY day (H-IN3-01 control,
H-IN3-04 / -06 trades), reusing o6fomc.build (price_day, straddle, fix_ext) unchanged.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1500 --slots light --threads 1 --name in3_opt_BTC -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.intake3.optday BTC
      -> data/research/intake3/optdays_<coin>.parquet   one row per day: w1, sig1, rv1, ok
         data/research/intake3/straddle_<coin>.parquet  one row per day: short D+1 ATM straddle, BAND10 MCHASE hedge, net per mode
"""

from __future__ import annotations

import sys
from datetime import date, timedelta

import polars as pl

from ai_trader.research.intake3 import common as C
from ai_trader.research.o6fomc import build as OB
from ai_trader.research.optw3 import common as CM


def run(coin: str, d0: date = date(2024, 12, 1)) -> None:
    ctx = CM.Ctx3(coin)
    print(coin, "ext expiry rows added", OB.fix_ext(ctx), flush=True)
    ticks = CM.Ticks(coin)
    marks = CM.Marks(coin, hours=(7,))
    D, last = max(d0, OB.FIRST[coin]), OB.LAST
    prow, trow = [], []
    i = 0
    while D <= last:
        pr = OB.price_day(ctx, D)
        if pr is not None:
            prow.append(pr)
            if pr.get("ok"):
                r = OB.straddle(ctx, ticks, marks, D, -1, "BAND10", "atm", None)
                if r is not None:
                    trow.append({"day": D, **r})
        if i % 50 == 0:
            print(coin, D, len(prow), len(trow), flush=True)
        D += timedelta(days=1)
        i += 1
    pl.DataFrame(prow, infer_schema_length=None).write_parquet(C.out(f"optdays_{coin}.parquet"))
    pl.DataFrame(trow, infer_schema_length=None).write_parquet(C.out(f"straddle_{coin}.parquet"))
    print(coin, "days", len(prow), "trades", len(trow), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
