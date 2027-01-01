"""ETHOPT rows: O6F's point-in-time ATM row for every calendar day 2024-11-21 .. O6F's LAST (ETH), with fit provenance.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.ethopt.build
      -> data/research/ethopt/days_ETH.parquet   one row per day: o6fomc.build.price_day (w1 = D+1-expiry ATM total implied
                                                 variance at D 08:00 UTC, w2 of the next expiry, rv1 / rv2, fit day / hour,
                                                 n_strikes, rmse) + src (the panel the fit came from) + n_trades_e1 (hour-07
                                                 prints on the D+1 expiry in the fit's snapshot, from the OPTW2 rows panel)

Exactly O6F's estimator (as OPTREL's build): optw3.common.Ctx3("ETH") + o6fomc.build.fix_ext, then o6fomc.build.price_day per
day. The option files themselves are not opened (Ctx3 reads the OPTW2 smiles fitted from them; the trade counts come from the
derived OPTW2 rows panel).
"""

from __future__ import annotations

from datetime import timedelta

import polars as pl

from ai_trader.research.o6fomc import build as OB
from ai_trader.research.optw2 import surface as SF
from ai_trader.research.optw3 import common as CM

from . import common as C


def source_label(fit_day, fit_hh, optw2_keys: set) -> str:
    """Which derived panel the fit came from (DCHK20 D-OPTFIT-SRC labels): the OPTW2 surface panel built from the ETH option
    history (data/research/options_eth monthly files) or the SVIX tick-built extension (data/research/deribit_ticks/eth)."""
    if fit_day is None:
        return "none"
    return "optw2<-options_eth" if (fit_day, int(fit_hh)) in optw2_keys else "svix_ext<-deribit_ticks_eth"


def build() -> None:
    ctx = CM.Ctx3(C.COIN)
    C.log("ctx loaded; ext expiry rows added", OB.fix_ext(ctx))
    sm = SF.load_smiles(C.COIN).select("day", "hh")
    keys = {(d, int(h)) for d, h in sm.iter_rows()}
    tr = (SF.load_rows(C.COIN, hours=(7,), usable_only=False, columns=["day", "hh", "expiry", "n"])
          .group_by("day", "hh", "expiry").agg(pl.col("n").sum().alias("n_tr")))
    ntr = {(d, int(h), e): int(n) for d, h, e, n in tr.iter_rows()}
    d, last = C.FIRST, OB.LAST
    rows = []
    i = 0
    while d <= last:
        pr = OB.price_day(ctx, d)
        if pr is not None:
            fd, fh = pr.get("fit_day"), pr.get("fit_hh")
            pr["src"] = source_label(fd, fh, keys)
            pr["n_trades_e1"] = ntr.get((fd, int(fh), d + timedelta(days=1))) if fd is not None else None
            rows.append(pr)
        if i % 100 == 0:
            C.log(i, d, len(rows))
        d += timedelta(days=1)
        i += 1
    p = C.guard(C.ROWS)
    pl.DataFrame(rows, infer_schema_length=None).write_parquet(p)
    C.log("rows", len(rows), "->", p)


if __name__ == "__main__":
    build()
