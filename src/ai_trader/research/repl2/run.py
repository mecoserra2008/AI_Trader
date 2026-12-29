"""REPL-2 runners (registered before any statistic on a target). RB-1: each runner refuses to start unless every premise /
D-REPL2-0 output exists with all checks passed and the ids are in research/hypotheses.yaml.

    .venv/Scripts/python.exe -m ai_trader.research.repl2.run d3|jmp

d3:  per D3 coin, d3bn.build over bins opening in [2022-01-01, 2026-12-20) with the 90-day live window -> day sums
     (data/research/repl2/d3_agg.parquet) -> d3bn.seg_stats for IS / HO -> res_d3.json.
jmp: BTC and every TRT-JMP2 candidate, jmp2.jumps on the full history -> day table (jmp_tab.parquet) -> jmp2.seg_stats for
     IS / HO -> res_jmp.json.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.live import gates as G

from . import common as C
from . import d3bn, jmp2

PREMISE_PARTS = ("filler", "repro", "overlap", "counts", "jmpcount", "pit")
IDS = ("D-REPL2-0", "H-REP-D3SE-BN", "H-REP-D3SE-BN-CAL", "H-TRT-JMP2")


def require_premise() -> None:
    from ai_trader.research.hypotheses import registry

    for p in PREMISE_PARTS:
        f = C.OUT / f"premise_{p}.json"
        if not f.is_file():
            raise SystemExit(f"RB-1: {f.name} missing; run repl2.premise {p} first")
        if not C.load(f.name).get("all_checks_pass"):
            raise SystemExit(f"RB-1: {f.name} has a failed check; explain it before any target is computed")
    reg = registry()
    miss = [i for i in IDS if i not in reg]
    if miss:
        raise SystemExit(f"not registered yet: {miss}")


def run_d3() -> dict:
    require_premise()
    rel = d3bn.releases_ms()
    aggs = []
    for sym in C.d3_coins():
        m1, _ = C.read_klines(sym)
        p = d3bn.build(m1, rel, C.D3_IS[0], C.D3_HO[1], sym)
        aggs.append(d3bn.day_agg(p, sym))
        C.log(sym, p.height)
        del m1, p
    agg = pl.concat(aggs)
    agg.write_parquet(C.out("d3_agg.parquet"))
    res = {"id": "H-REP-D3SE-BN", "IS": d3bn.seg_stats(agg, *C.D3_IS), "HO": d3bn.seg_stats(agg, *C.D3_HO), "threshold": G.THRESHOLD,
           "coins": C.d3_coins(), "computed_at": datetime.now(UTC).isoformat(), "version": C.VERSION}
    C.save("res_d3.json", res)
    return res


def run_jmp() -> dict:
    require_premise()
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
        del m1, bt, y, v
    tab = pl.concat(rows)
    tab.write_parquet(C.out("jmp_tab.parquet"))
    btc.write_parquet(C.out("jmp_btc.parquet"))
    res = {"id": "H-TRT-JMP2", "IS": jmp2.seg_stats(tab, btc, *C.JMP_IS), "HO": jmp2.seg_stats(tab, btc, *C.JMP_HO),
           "btc_jumps_by_year": {str(y): int(np.sum(by[(bbt >= C.ms(y, 1, 1)) & (bbt < C.ms(y + 1, 1, 1))])) for y in range(2021, 2027)},
           "computed_at": datetime.now(UTC).isoformat(), "version": C.VERSION}
    C.save("res_jmp.json", res)
    return res


if __name__ == "__main__":
    k = sys.argv[1]
    r = {"d3": run_d3, "jmp": run_jmp}[k]()
    import json

    print(json.dumps(C.jsonable({s: {kk: v for kk, v in r[s].items() if kk not in ("per_symbol", "coins", "top")} for s in ("IS", "HO")}), indent=1, default=str)[:6000])
