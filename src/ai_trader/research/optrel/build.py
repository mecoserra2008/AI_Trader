"""OPTREL rows: O6F's point-in-time ATM row for every calendar day 2020-01-01 .. O6F's LAST (BTC).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optrel.build
      -> data/research/optrel/days_BTC.parquet   one row per day: o6fomc.build.price_day (w1 = D+1-expiry ATM total implied
                                                 variance at D 08:00 UTC, w2 of the next expiry, rv1 / rv2, fit provenance)

Exactly O6F's estimator: optw3.common.Ctx3("BTC") + o6fomc.build.fix_ext, then o6fomc.build.price_day per day (no
monetisation trades). The option history itself is not opened (Ctx3 reads the OPTW2 smiles fitted from it and the SVIX ext fits).
"""

from __future__ import annotations

from datetime import timedelta

import polars as pl

from ai_trader.research.o6fomc import build as OB
from ai_trader.research.optw3 import common as CM

from . import common as C


def build() -> None:
    ctx = CM.Ctx3(C.COIN)
    C.log("ctx loaded; ext expiry rows added", OB.fix_ext(ctx))
    d, last = C.FIRST, OB.LAST
    rows = []
    i = 0
    while d <= last:
        pr = OB.price_day(ctx, d)
        if pr is not None:
            rows.append(pr)
        if i % 250 == 0:
            C.log(i, d, len(rows))
        d += timedelta(days=1)
        i += 1
    p = C.guard(C.OUT / f"days_{C.COIN}.parquet")
    pl.DataFrame(rows, infer_schema_length=None).write_parquet(p)
    C.log("rows", len(rows), "->", p)


if __name__ == "__main__":
    build()
