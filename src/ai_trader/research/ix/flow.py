"""IX flow extract: lake flow_1m (11-07 .. 12-04) + a 1m aggregation of flow_3s for 12-05 (.. END), selected columns,
one zstd parquet per symbol under data/research/ix/flow1m/. Read only from the lake; nothing in the lake is written.

    uv run python -m ai_trader.research.ix.flow export
"""

from __future__ import annotations

import sys

import duckdb
import pandas as pd

from ai_trader.research.ix import common as C

LAKE = C.ROOT / "data" / "lake"
COLS_SUM = ["buy_notional", "sell_notional", "n_buy", "n_sell", "ofi"]
COLS_MEAN = ["spread_bps", "obi_l1", "obi_10", "depth_bid_25", "depth_ask_25", "depth_bid_100", "depth_ask_100",
             "book_span_bps", "book_cov"]
FDIR = C.OUT / "flow1m"


def export() -> None:
    FDIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("PRAGMA threads=2; PRAGMA memory_limit='700MB'")
    g1 = (LAKE / "flow_1m" / "venue=bybit" / "category=linear").as_posix()
    g3 = (LAKE / "flow_3s" / "venue=bybit" / "category=linear").as_posix()
    sel = ", ".join(["symbol", "event_ts", "close", "mid", "known_ts"] + COLS_SUM + COLS_MEAN)
    q1 = f"""select {sel} from read_parquet('{g1}/*/*.parquet', hive_partitioning=1, union_by_name=1)
             where event_ts >= '2026-11-07' and event_ts < '2026-12-05'"""
    agg = ", ".join([f"sum({c}) {c}" for c in COLS_SUM] + [f"avg({c}) {c}" for c in COLS_MEAN])
    q3 = f"""select symbol, time_bucket(interval 1 minute, event_ts) event_ts, last(close order by event_ts) close,
                    last(mid order by event_ts) mid, max(known_ts) known_ts, {agg}
             from read_parquet('{g3}/date=2026-12-05/*.parquet', union_by_name=1)
             where event_ts >= '2026-12-05' and event_ts < '{C.END.strftime('%Y-%m-%d %H:%M')}'
             group by 1, 2"""
    con.execute(f"create temp table f as ({q1}) union all by name ({q3})")
    syms = [r[0] for r in con.execute("select distinct symbol from f").fetchall()]
    for s in syms:
        d = con.execute("select * from f where symbol = ? order by event_ts", [s]).df()
        d = d.drop_duplicates("event_ts", keep="last")
        for c in COLS_SUM + COLS_MEAN + ["close", "mid"]:
            d[c] = d[c].astype("float64")
        d.drop(columns=["symbol"]).to_parquet(FDIR / f"{s}.parquet", compression="zstd", index=False)
    print("flow symbols", len(syms))


def load(sym: str) -> pd.DataFrame:
    p = FDIR / f"{sym}.parquet"
    if not p.is_file():
        return pd.DataFrame()
    d = pd.read_parquet(p)
    d["event_ts"] = pd.to_datetime(d.event_ts, utc=True)
    return d.set_index("event_ts").sort_index()


if __name__ == "__main__":
    {"export": export}[sys.argv[1]]()
