"""MEC-LQ-STOPSLIP-L (block LIQCOST, IP-1 later read; frozen at registration; run ONCE on or after 2027-03-08).

MEC-LQ-STOPSLIP's mid-tier statistic on NEW stop events: STOPTAIL's mid-tier crypto stop events with MSTAPE tape facts
(data/research/stoptail/events and tape, built forward by stoptail.extract; S = stoptape.common.tape_slip, loaded with
stoptail.read.load_sample day by day; a day whose events or tape files are missing is skipped and counted), trigger days
2027-01-01 .. 2027-02-28; Part A' = January, Part B' = February. Prints, coverage and cluster minutes exactly as the parent
(LIQGATE's rule) on [2027-01-01, 2027-03-01) with known_ts <= 2027-03-08 00:00 UTC (lake liquidations, lake flow_1m).
Inside iff an own-coin cluster minute c has c <= trigger minute <= c + 5; outside iff none and all 6 minutes covered.
Rule: run._stop_cell per part (gate >= 200 inside events on >= 5 days; pass iff lb95 > 1 and R >= 1.5; fail iff ub95 <
1.25); Part A' supports iff it passes, Part B' supports iff A' supports and B' passes, contradicts iff either fails. One
tier, so no Holm. Void (inconclusive, run false) if STOPTAIL has no events in the window.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.liqcost.later [--record]
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from . import common as C

START = C.ms(2027, 1, 1)
END = C.ms(2027, 3, 1)
SPLIT_L = C.ms(2027, 2, 1)
AS_OF_L = C.ms(2027, 3, 8)
READ = datetime(2027, 3, 8, tzinfo=UTC)
LID = "MEC-LQ-STOPSLIP-L"
FLOW1M = C.ROOT / "data" / "lake" / "flow_1m" / "venue=bybit" / "category=linear"


def _duck(mb: int = 700):
    import duckdb

    con = duckdb.connect()
    con.execute("SET threads=1")
    con.execute(f"SET memory_limit='{mb}MB'")
    con.execute("SET TimeZone='UTC'")
    return con


def prints() -> pl.DataFrame:
    con = _duck()
    g = (C.LIQ / "**" / "*.parquet").as_posix()
    q = f"""SELECT symbol, epoch_ms(event_ts)::BIGINT ts, side, price, size, epoch_ms(known_ts)::BIGINT k
            FROM read_parquet('{g}', hive_partitioning=true, union_by_name=true)
            WHERE epoch_ms(event_ts) >= {START} AND epoch_ms(event_ts) < {END} AND epoch_ms(known_ts) <= {AS_OF_L}"""
    d = pl.from_arrow(con.sql(q).to_arrow_table())
    con.close()
    return (d.sort("k").unique(["symbol", "ts", "side", "price", "size"], keep="first")
            .with_columns((pl.col("price") * pl.col("size")).alias("usd")).sort("symbol", "ts"))


def flow_minutes() -> str:
    """(symbol, minute) of flow_1m rows with a positive close in [START, END), known_ts <= AS_OF_L, to a slim parquet."""
    p = C.out("later/flow1m_minutes.parquet")
    if p.is_file():
        return str(p)
    con = _duck(900)
    con.execute(f"SET temp_directory='{C.out('later/tmp').as_posix()}'")
    g = (FLOW1M / "*" / "*.parquet").as_posix()
    con.execute(f"""COPY (SELECT DISTINCT symbol, (epoch_ms(event_ts) // 60000)::BIGINT AS "minute"
                    FROM read_parquet('{g}', hive_partitioning=true, union_by_name=true)
                    WHERE epoch_ms(known_ts) <= {AS_OF_L} AND epoch_ms(event_ts) >= {START} AND epoch_ms(event_ts) < {END}
                    AND close IS NOT NULL AND close > 0 ORDER BY symbol, "minute") TO '{p.as_posix()}' (FORMAT parquet)""")
    con.close()
    return str(p)


def events() -> tuple[pl.DataFrame, dict]:
    from ai_trader.research.stoptail import common as TC
    from ai_trader.research.stoptail import read as TR

    days, skipped = [], []
    d = datetime.fromtimestamp(START / 1000, UTC)
    while d < datetime.fromtimestamp(END / 1000, UTC):
        days.append(d.strftime("%Y-%m-%d"))
        d += timedelta(days=1)
    out = []
    for day in days:
        if not (TC.EVENTS / f"{day}.parquet").exists():
            skipped.append({"day": day, "why": "no events file"})
            continue
        try:
            X, _ = TR.load_sample([day])
        except (FileNotFoundError, OSError) as e:
            skipped.append({"day": day, "why": f"tape missing: {type(e).__name__}"})
            continue
        out.append(X.select("symbol", "S", "t_trig", "k", pl.col("dayi").cast(pl.Int64)))
    E = pl.concat(out, how="vertical_relaxed") if out else pl.DataFrame()
    return E, {"days": len(days), "used": len(days) - len(skipped), "skipped": skipped}


def read(record: bool = False, now: datetime | None = None) -> dict:
    from ai_trader.research.liqgate.data import cluster_minutes

    from . import run as R

    now = now or datetime.now(UTC)
    if now < READ:
        raise SystemExit(f"{LID}: not before {READ:%Y-%m-%d}")
    E, info = events()
    res = {"id": LID, "info": info, "computed_at": now.isoformat()}
    if E.height == 0:
        res.update({"run": False, "verdict": "inconclusive", "reason": "no STOPTAIL events in the window (void)"})
    else:
        liq = prints()
        hrs = np.sort((liq["ts"] // C.H1 * C.H1).unique().to_numpy().astype(np.int64))
        fm = pl.read_parquet(flow_minutes())
        lab = np.full(E.height, "unknown", dtype=object)
        E = E.with_row_index("_r")
        t0, t1 = START // C.MIN, END // C.MIN
        for (s,), g in E.group_by(["symbol"]):
            m_all = np.sort(fm.filter(pl.col("symbol") == s)["minute"].to_numpy().astype(np.int64))
            cov = m_all[np.isin(m_all * C.MIN // C.H1 * C.H1, hrs)]
            cl = cluster_minutes(str(s), liq.filter(pl.col("symbol") == s), cov, t0, t1) if len(cov) else np.zeros(0, np.int64)
            m = (g["t_trig"].to_numpy() // C.MIN).astype(np.int64)
            lab[g["_r"].to_numpy()] = C.window_label(m - C.STOP_WIN, m, cl, cov)
        E = E.with_columns(pl.Series("lab", lab.astype(str)), pl.Series("part", np.where(E["t_trig"].to_numpy() < SPLIT_L, "A", "B")))
        cells = {}
        for j, p in enumerate(C.PARTS):
            g = E.filter((pl.col("part") == p) & pl.col("lab").is_in(["in", "out"]))
            cells[p] = R._stop_cell(g, C.SEED + 100 + j) if g.height else {"gate_ok": False, "pass": False, "fail": False, "p": 1.0}
        va, vb, ov = C.two_seg(cells["A"]["pass"], cells["A"]["fail"], cells["B"]["pass"], cells["B"]["fail"])
        res.update({"run": True, "parts": cells, "verdict": ov, "A": va, "B": vb,
                    "counts": {lb: int((E["lab"] == lb).sum()) for lb in ("in", "out", "unknown")}})
    C.save("later_stopslip.json", res)
    if record:
        C.record(LID, "clean_holdout", res["verdict"], {"family": "DESKAUD", **{k: v for k, v in res.items() if k != "id"},
                                                        "run": res["run"]},
                 note=f"LIQCOST {LID}: {res['verdict']} (later read of MEC-LQ-STOPSLIP on Jan-Feb 2027 STOPTAIL events)")
    return res


if __name__ == "__main__":
    r = read(record="--record" in sys.argv[1:])
    print(r.get("verdict"), r.get("info"))
