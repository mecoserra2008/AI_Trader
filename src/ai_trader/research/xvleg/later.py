"""TRT-BASISCTR-TF-L (IP-1 later read of TRT-BASISCTR-TF): the frozen trait statistic on January vs February 2027.

Frozen with the XVLEG registration. Refuses before READ_FROM, unless the premise gate passed (RB-1) and unless the sources of
basisctr.hourly and basisctr.trait and microrep.common.spearman_trait hash to the values pinned here.

Data at the read time: lake bars (Lake.read_asof at the read's as_of = 2027-03-02 00:00 UTC), Bybit mark 1h and index 1h of
the 14 symbols eligible in the premise (frozen list SYMBOLS). Part A = event_ts in [2027-01-01, 2027-02-01), Part B =
[2027-02-01, 2027-03-01); >= 100 hours per part per symbol. Statistic: Spearman of the per-symbol median hourly basis
1e4 ln(mark / index) in A and B (2,000 permutations, seed SEED + 7); supports iff p_perm < 0.05, rho >= 0.5 and the Fisher
90 % lower bound > 0.3; contradicts iff the Fisher one-sided p of rho < 0.3 is < 0.05; else inconclusive (also with fewer
than 5 eligible symbols). One id, no Holm; read regardless of TRT-BASISCTR-TF's verdict.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.xvleg.later
"""

from __future__ import annotations

import hashlib
import inspect
import json
from datetime import UTC, date, datetime

import polars as pl

from ai_trader.research.xvleg import common as C

READ_FROM = date(2027, 3, 2)
READ_AS_OF = datetime(2027, 3, 2, tzinfo=UTC)
L_A = (datetime(2027, 1, 1, tzinfo=UTC), datetime(2027, 2, 1, tzinfo=UTC))
L_B = (datetime(2027, 2, 1, tzinfo=UTC), datetime(2027, 3, 1, tzinfo=UTC))
SYMBOLS = ("AAPLUSDT", "BZUSDT", "CLUSDT", "GOOGLUSDT", "INTCUSDT", "MSTRUSDT", "MUUSDT", "NVDAUSDT", "QQQUSDT", "SOXLUSDT",
           "SPCXUSDT", "TSLAUSDT", "XAGUSDT", "XAUUSDT")
PINS: dict[str, str | None] = {   # sha256 of the sources at registration (pins())
    "hourly": "4611d76a30ef59f1554c4dd7d585ed162e9896aa9b769e9330321aa19e600987",
    "trait": "d826ed3503ff832ff9eb97d8e8022df075c85af64276e8aa2a8ff84bd3431322",
    "spearman_trait": "5702983dbc77a51a1c74a83ceddafc33d26077388c5c8c39ba3c229fca6a4eb2"}


def pins() -> dict:
    from ai_trader.research.microrep import common as MC
    from ai_trader.research.xvleg import basisctr as BC

    fns = {"hourly": BC.hourly, "trait": BC.trait, "spearman_trait": MC.spearman_trait}
    return {k: hashlib.sha256(inspect.getsource(f).encode()).hexdigest() for k, f in fns.items()}


def _check(today: date) -> None:
    if today < READ_FROM:
        raise SystemExit(f"TRT-BASISCTR-TF-L is read on or after {READ_FROM}; today is {today}")
    C.gate()
    got = pins()
    for k, v in PINS.items():
        if v is not None and got[k] != v:
            raise SystemExit(f"TRT-BASISCTR-TF-L: {k} changed since registration ({got[k]} != {v})")


def run(today: date | None = None) -> dict:
    from ai_trader.research.xvleg import basisctr as BC

    _check(today or datetime.now(UTC).date())
    J = BC.hourly(list(SYMBOLS), lo=L_A[0], hi=L_B[1], as_of=READ_AS_OF)
    a0, a1, b0, b1 = (C.ms(x) for x in (*L_A, *L_B))
    J = J.with_columns(pl.when((pl.col("ms") >= a0) & (pl.col("ms") < a1)).then(pl.lit("A"))
                       .when((pl.col("ms") >= b0) & (pl.col("ms") < b1)).then(pl.lit("B")).otherwise(None).alias("part")).filter(pl.col("part").is_not_null())
    r = BC.trait(J, seed=C.SEED + 7)
    out = {"TRT-BASISCTR-TF-L": r, "hours": {p: int(J.filter(pl.col("part") == p).height) for p in ("A", "B")}, "pins": pins()}
    C.save("res_later_tf.json", out)
    return out


if __name__ == "__main__":
    print(json.dumps(C.jsonable(run()), indent=1)[:4000])
