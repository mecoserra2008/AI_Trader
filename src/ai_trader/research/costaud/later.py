"""H-AUD-TFSLIP-L (block COSTAUD, IP-1 later read; frozen at registration, run once at the read date 2027-04-05).

The TradFi off-hours taker-slip claim of H-AUD-TFSLIP re-read on NEW data from flow_1m (the permanent 1-minute tier, so the
read does not depend on flow_3s retention):
    decision times t = every 15 min on the UTC clock in [2027-01-04 00:00, 2027-03-29 00:00) UTC;
    value at t = two-sided taker slip at USD 100 from the 1-minute bar starting at t (the minute after the decision):
        slip = spread_bps / 2 + 0.5 x (12.5 x 100 / depth_ask_25 + 12.5 x 100 / depth_bid_25)
    (a symmetric buy / sell pair cancels the mid drift, as in the 3 s estimator); the bar is used iff book_cov >= 0.5 and
    spread_bps, both depths are finite and > 0;
    universe = linear perps whose latest instruments snapshot known at t has symbol_type not in ('', 'innovation');
    sessions = costaud.premise.session_of (NYSE holidays / early closes of 2027-01..03 added below);
    Part A' = t < 2027-02-15, Part B' = t >= 2027-02-15.
Test, rule and Holm exactly as H-AUD-TFSLIP (arms closed_weekday and weekend; two-way clusters day / weekend_id x symbol;
both parts must pass).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.costaud.later   (not before 2027-04-05)
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.costaud import common as C
from ai_trader.research.costaud import premise as PR

START = datetime(2027, 1, 4, tzinfo=UTC)
STOP = datetime(2027, 3, 29, tzinfo=UTC)
SPLIT_L = datetime(2027, 2, 15, tzinfo=UTC)
READ = datetime(2027, 4, 5, tzinfo=UTC)
HOL_2027 = {"2027-01-01", "2027-01-18", "2027-02-15"}     # NYSE: New Year, MLK, Presidents' Day


def run(as_of: datetime | None = None) -> dict:
    from ai_trader.research.costaud.stats import _part_tests, _tier_rule
    from ai_trader.storage.lake import Lake

    as_of = as_of or datetime.now(UTC)
    if as_of < READ:
        raise RuntimeError("H-AUD-TFSLIP-L is read on or after 2027-04-05")
    PR.HOLIDAYS.update(HOL_2027)
    lake = Lake()
    lake.con.execute("SET memory_limit = '600MB'")
    lake.con.execute("SET threads = 1")
    inst = lake.read_asof("instruments", as_of, filters={"venue": "bybit", "category": "linear"})
    tf = inst.filter(~pl.col("symbol_type").is_in(["", "innovation"]))["symbol"].unique().to_list()
    rows = []
    d = START
    while d < STOP:
        g = lake.read_asof("flow_1m", as_of, symbols=tf, start=d, end=d + timedelta(days=1), filters={"venue": "bybit", "category": "linear"},
                           columns=["symbol", "event_ts", "spread_bps", "depth_bid_25", "depth_ask_25", "book_cov"])
        g = g.filter((pl.col("event_ts").dt.minute() % 15 == 0) & (pl.col("book_cov") >= 0.5) & (pl.col("spread_bps") > 0)
                     & (pl.col("depth_bid_25") > 0) & (pl.col("depth_ask_25") > 0))
        rows.append(g.select("symbol", pl.col("event_ts").dt.epoch("ms").alias("t"),
                             (pl.col("spread_bps") / 2 + 0.5 * (12.5 * C.TF_NOTIONAL / pl.col("depth_ask_25") + 12.5 * C.TF_NOTIONAL / pl.col("depth_bid_25"))).alias("slip")))
        d += timedelta(days=1)
    T = pl.concat(rows)
    from ai_trader.research.calendar import add_calendar

    cal = add_calendar(pl.DataFrame({"event_ts": pl.Series(T["t"].to_numpy()).cast(pl.Datetime("ms", "UTC"))}))
    T = T.with_columns(pl.Series("session", PR.session_of(T["t"].to_numpy())), pl.Series("weekend_id", cal["weekend_id"].fill_null("")),
                       pl.Series("part", np.where(T["t"].to_numpy() < C.ms(SPLIT_L), "A", "B")), (pl.col("t") // C.MS_D).alias("day"))
    per = {arm: _part_tests(T.filter(pl.col("session") == arm), "slip", C.SLIP_BPS, g1="weekend_id" if arm == "weekend" else "day")
           for arm in ("closed_weekday", "weekend")}
    out = {"tests": per, "rule": _tier_rule(per), "n": T.height, "symbols": T["symbol"].n_unique()}
    C.save("later_tfslip_l.json", out)
    return out


if __name__ == "__main__":
    print(run())
    sys.exit(0)
