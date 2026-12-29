"""TFREP IP-1 later reads with frozen code (registered with the block, before any TFREP outcome). Each read refuses before
its read date and re-uses the frozen statistics on new windows; outputs go to data/research/tfrep/later/<id>/.

  REP-LQPX-TF-L     LIQCOST's frozen px_join_day and run.lqpx on TradFi prints 2027-01-01 .. 2027-02-28 (lake liquidations
                    known by 2027-03-02, deduplicated; 3 s candles from the lake's flow_3s day partitions, else the
                    data/archive copy), one part; read on or after 2027-03-02. Gate >= 1,000 prints per side. Supports iff
                    the long median's ub95 < -20 bp and the short median's lb95 > +20 bp; contradicts iff long lb95 > -20
                    or short ub95 < +20.
  REP-WS05-10-TF-L  LIQGATE's frozen event code (frozen cells) and TFREP's session-split arm on the TradFi symbols, episodes
                    ending 2027-01-01 .. 2027-02-28 (AS_OF 2027-03-01), one part C; read on or after 2027-03-08. Gate >= 60
                    eligible episodes (else inconclusive, void); supports iff both arms have lb95 > 1 and p < 0.05;
                    contradicts iff either arm has ub95 < 1.25.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name tfrep_later --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.tfrep.later <id>
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

from . import common as C

READS = {
    "REP-LQPX-TF-L": {"read_on": C.ms(2027, 3, 2), "start": C.ms(2027, 1, 1), "end": C.ms(2027, 3, 1), "read_as_of": C.ms(2027, 3, 2)},
    "REP-WS05-10-TF-L": {"read_on": C.ms(2027, 3, 8), "as_of": C.ms(2027, 3, 1), "parts": {"C": (C.ms(2027, 1, 1), C.ms(2027, 3, 1))}},
}


def check_date(hid: str, now_ms: int | None = None) -> dict:
    r = READS[hid]
    t = now_ms if now_ms is not None else int(datetime.now(UTC).timestamp() * 1000)
    if t < r["read_on"]:
        raise SystemExit(f"{hid}: refuses to read before {C.iso(r['read_on'])}")
    return r


def read_lqpx(r: dict, out_dir) -> dict:
    """Build LIQCOST-shaped px units for the TradFi prints of the window (all in part 'A' = the whole window), then run
    liqcost.run.lqpx unmodified on them (LIQCOST's OUT / PARTS re-pointed in memory; its save captured)."""
    import polars as pl

    from ai_trader.research.liqcost import common as LCc
    from ai_trader.research.liqcost import data as LDd

    from . import lqpx as Q
    from .as1 import day_dir
    from .premise import _fresh_c3, _fresh_liq

    liq = _fresh_liq(r["read_as_of"], r["start"], r["end"]).filter(pl.col("symbol").is_in(list(C.TF_ALL)))
    liq = liq.with_columns((pl.col("price") * pl.col("size")).alias("usd"), (pl.col("ts") // C.DAY).alias("dayi"))
    parts = []
    for (di,), g in sorted(liq.group_by(["dayi"]), key=lambda x: x[0][0]):
        day = C.dt(int(di) * C.DAY)
        if day_dir(day) is None:                     # neither the lake nor the archive holds the day: its prints are dropped
            continue
        c3s =[_fresh_c3(s, day) for s in sorted(g["symbol"].unique().to_list())]
        c3s = [c for c in c3s if c.height]
        if not c3s:
            continue
        parts.append(LDd.px_join_day(g.drop("dayi"), pl.concat(c3s, how="vertical_relaxed")))
    U = pl.concat(parts, how="vertical_relaxed").with_columns(pl.lit("A").alias("part"), (pl.col("ts") // C.DAY).alias("day"))
    LCc.OUT = C.guard(out_dir / "liqcost" / "x").parent
    LCc.PARTS = ("A",)
    U.write_parquet(LCc.OUT / LDd.PXF, compression="zstd")
    res = Q.run_lqpx(list(C.TF_ALL))
    a = res["parts"]["A"]
    v = "supports" if a["pass"] else "contradicts" if a["fail"] else "inconclusive"
    return {"verdict": v, "lqpx": res, "prints": U.height}


def build_slim_tf(LC, path) -> None:
    """LIQGATE's flow_1m slim cache restricted to the TradFi symbols (same SQL plus a symbol filter)."""
    import duckdb

    con = duckdb.connect()
    con.execute("SET threads=1")
    con.execute("SET memory_limit='700MB'")
    con.execute("SET TimeZone='UTC'")
    con.execute("SET preserve_insertion_order=false")
    g = (LC.FLOW1M / "*" / "*.parquet").as_posix()
    syms = ", ".join(f"'{s}'" for s in C.TF_ALL)
    con.execute(f"""COPY (
        SELECT symbol, "minute", close, notional FROM (
          SELECT symbol, (epoch_ms(event_ts) // 60000)::BIGINT AS "minute", close,
                 (coalesce(buy_notional, 0) + coalesce(sell_notional, 0))::DOUBLE notional,
                 row_number() OVER (PARTITION BY symbol, event_ts ORDER BY known_ts DESC) rn
          FROM read_parquet('{g}', hive_partitioning=true, union_by_name=true)
          WHERE symbol IN ({syms}) AND epoch_ms(known_ts) <= {LC.AS_OF} AND epoch_ms(event_ts) < {LC.AS_OF}) WHERE rn = 1
        ORDER BY symbol, "minute") TO '{path.as_posix()}' (FORMAT parquet, ROW_GROUP_SIZE 100000)""")
    con.close()


def read_ws05(r: dict, out_dir) -> dict:
    from ai_trader.research.liqgate import common as LC
    from ai_trader.research.liqgate import data as LD
    from ai_trader.research.liqgate import np_ as LN

    from . import ws05 as W

    LC.AS_OF = r["as_of"]
    LC.PARTS = dict(r["parts"])
    LC.OUT = C.guard(out_dir / "liqgate" / "x").parent                       # LIQGATE's guard now points inside data/research/tfrep
    LC.CAP = LC.OUT / "append"
    LD.build_liq()
    slim = LC.OUT / LD.SLIM
    if not slim.is_file():
        build_slim_tf(LC, slim)
    LD.build_clusters()
    syms = W.tf_cluster_symbols()
    ev, _ = W.frozen_events(syms, outcome=True)
    es = W.session_events(syms, outcome=True)
    qf, qs = LN.eligible(ev, "C"), LN.eligible(es, "C")
    fz, ss = LN.rr_stats(qf), LN.rr_stats(qs)
    ok, bad = W.part_rule(fz, ss, qf.height >= 60)
    v = "supports" if ok else "contradicts" if bad else "inconclusive"
    return {"verdict": v, "frozen": fz, "session": ss, "gate_episodes": qf.height, "symbols": syms}


def read(hid: str) -> dict:
    r = check_date(hid)
    out_dir = C.OUT / "later" / hid
    res = read_lqpx(r, out_dir) if hid == "REP-LQPX-TF-L" else read_ws05(r, out_dir)
    res = {"id": hid, **res}
    C.save(f"later/{hid}/result.json", res)
    return res


if __name__ == "__main__":
    print(read(sys.argv[1]))
