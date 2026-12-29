"""IP-1 later read AUD-CORR-TF-L (registered with block TFRISK; frozen code): AUD-CORR-TF's statistic on daily origins
2027-01-01 .. 2027-02-28 (one part), read on or after 2027-03-02 with lake bars known by then.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tfrisk.later run

Rule: supports iff lb95 > 0.05, median D >= 0.15 and p < 0.05; contradicts iff ub95 < 0.05; else inconclusive. Same
arms, symbols (the registered crypto-linked list), estimator and bootstrap as AUD-CORR-TF; the control arm is reported."""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C
from . import data as DA
from . import stats as ST

LO, HI = C.ms(2027, 1, 1), C.ms(2027, 3, 1)
READ_FROM = C.ms(2027, 3, 2)


def run(now_ms: int | None = None) -> dict:
    now_ms = now_ms or int(datetime.now(UTC).timestamp() * 1000)
    if now_ms < READ_FROM:
        raise SystemExit("AUD-CORR-TF-L reads on or after 2027-03-02")
    DA.END = HI
    DA.READ_AS_OF = HI + C.H1
    btc = DA.btc_closes()
    origins = np.arange(LO, HI, C.DAY, dtype=np.int64)
    out = {}
    for arm, syms in (("crypto_linked", DA.CRYPTO_LINKED), ("control", DA.CORR_CONTROL)):
        d = pl.concat([DA.corr_symbol(s, btc, origins) for s in syms]).drop_nulls(["rho_live", "rho_cash"])
        d = d.with_columns((pl.col("rho_cash") - pl.col("rho_live")).alias("d"))
        out[arm] = ST.corr_rule((d["origin"] // C.DAY).to_numpy(), d["d"].to_numpy())
    r = out["crypto_linked"]
    out["verdict"] = "supports" if r["pass"] else ("contradicts" if r["fail"] else "inconclusive")
    C.save("later_corr_tf_l.json", out)
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        print(run()["verdict"])
