"""REPL-2 later reads (charter v3 IP-1), frozen with the registration. Each reads once; recording is separate.

- H-TRT-JMP2-L: H-TRT-JMP2's rule with predictor period 2026-01-01 .. 2026-12-31 and target period 2027-01-01 .. 2027-06-30
  (UTC), same universe rule, eligibility, bootstraps and thresholds (jmp2.seg_stats as registered). Read on or after
  2027-07-15. Needs Binance 1m klines refreshed to at least 2027-06-30 23:59 UTC (data/research/relx/binance_klines_1m; the
  user's decision). One clean_holdout row: supports iff the registered pass condition holds; contradicts iff the fail
  condition holds; else inconclusive.

Nothing here downloads. Each read refuses before its date and refuses if its inputs do not reach the window end.

    .venv/Scripts/python.exe -m ai_trader.research.repl2.later jmp
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, date, datetime

import polars as pl

from ai_trader.live import gates as G

from . import common as C

READS = {"jmp": {"id": "H-TRT-JMP2-L", "on_or_after": date(2027, 7, 15), "P": C.JMP_L[0], "T": C.JMP_L[1]}}


def refuse_before(key: str, today: date | None = None) -> None:
    today = today or datetime.now(UTC).date()
    r = READS[key]
    if today < r["on_or_after"]:
        raise SystemExit(f"{r['id']} is read on or after {r['on_or_after']}; today is {today}")


def klines_end(sym: str = G.PROXY) -> int:
    f = C.kline_files(sym)
    return int(pl.read_parquet(f[-1], columns=["ts"])["ts"].max()) + C.MIN if f else 0


def read_jmp(today: date | None = None) -> dict:
    from . import jmp2

    refuse_before("jmp", today)
    r = READS["jmp"]
    if klines_end() < r["T"][1]:
        raise SystemExit("Binance 1m klines do not reach 2027-07-01 00:00 UTC: refresh data/research/relx/binance_klines_1m first (user decision)")
    m1, _ = C.read_klines(G.PROXY)
    bbt, by, bv = jmp2.jumps(m1, G.PROXY)
    btc = jmp2.btc_daily(bbt, bv)
    rows = []
    for sym in C.jmp_universe():
        m1, _ = C.read_klines(sym)
        if m1.height < 288 * 5:
            continue
        bt, y, v = jmp2.jumps(m1, sym)
        rows.append(jmp2.daily(bt, y, v, bbt, by, bv, sym))
    s = jmp2.seg_stats(pl.concat(rows), btc, r["P"], r["T"])
    v = "supports" if s["pass"] else "contradicts" if s["fail"] else "inconclusive"
    return {"id": r["id"], "segment": "clean_holdout", "verdict": v, "stats": s}


if __name__ == "__main__":
    k = sys.argv[1]
    print(json.dumps(C.jsonable({"jmp": read_jmp}[k]()), indent=1, default=str)[:6000])
