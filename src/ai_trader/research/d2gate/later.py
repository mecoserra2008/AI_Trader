"""IP-1 later read registered with block D2GATE (frozen code).

AUD-D2-TAIL-L: AUD-D2-TAIL's frozen statistic on the CPI / NFP / FOMC releases of 2027-01-01 .. 2027-06-30 (16 in the
calendar: 6 CPI, 6 NFP, 4 FOMC), the 19 verdict coins, read on or after 2027-07-15. Blocked until the Binance 1m klines are
refreshed through 2027-07-01 (a download: the user's decision); refuses otherwise. The refreshed files must keep the relx
layout (data/research/relx/binance_klines_1m/<SYM>/<year>.parquet); REPL-2's filler rule applies unchanged.

Rule: supports iff RR >= 1.5 and lb95 > 1.2 (release-cluster bootstrap, B 10,000, seed 20261229); contradicts iff
ub95 < 1.2; else inconclusive. One id, no Holm. Arm (reported, not the verdict): the same statistic pooled over every
post-cutoff release 2026-07-01 .. 2027-06-30.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.d2gate.later run
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import polars as pl

from . import common as C
from . import data as DA
from . import stats as ST


def data_end_ms() -> int:
    fs = DA.kline_files("BTCUSDT")
    return int(pl.read_parquet(fs[-1], columns=["ts"])["ts"].max()) + C.MIN if fs else 0


def run(now_ms: int | None = None) -> dict:
    from .premise import verdict_coins

    now_ms = now_ms or int(datetime.now(UTC).timestamp() * 1000)
    if now_ms < C.LATER_READ_FROM:
        raise SystemExit("AUD-D2-TAIL-L reads on or after 2027-07-15")
    end = data_end_ms()
    if end < C.LATER[1]:
        raise SystemExit("AUD-D2-TAIL-L needs the Binance 1m klines refreshed through 2027-07-01 (blocked: a download, the user's decision)")
    C.BN_END = C.LATER[1]
    C.SEG = {"L": C.LATER, "POST": (C.CUT, C.LATER[1])}
    C.OUT = C.OUT / "later"
    e = C.events()
    evd = C.event_days()
    rel = e.filter((pl.col("release_ms") >= C.CUT) & (pl.col("release_ms") < C.LATER[1]))
    parts = []
    for s in verdict_coins():
        tab, _ = DA.coin_table(DA.coin_arrays(s), rel, evd, with_y=True, with_state=False)
        if tab.height:
            parts.append(ST.eligible(ST.pair_sums(tab, *C.TARGET)))
    P = pl.concat(parts)
    out = {"L": ST.rule(P.filter((pl.col("release_ms") >= C.LATER[0]) & (pl.col("release_ms") < C.LATER[1]))),
           "post_cutoff_arm": ST.rule(P)}
    r = out["L"]
    out["verdict"] = "supports" if r["pass"] else ("contradicts" if r["fail"] else "inconclusive")
    C.save("later_d2_tail_l.json", out)
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        print(run()["verdict"])
