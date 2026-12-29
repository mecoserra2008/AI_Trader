"""MICROREP flow_3s readers: one UTC day partition at a time through Lake.read_asof (untested2.flow3s.DayPart), symbols in
batches, and the AS1 streaming run over a list of days. Also the UNTESTED-2 cache reader (the parents' own sample)."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.microrep import common as C

COLS = ["symbol", "event_ts", "mid", "ofi", "book_cov", "spread_bps", "known_ts"]
BATCH = 16


def lake():
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '450MB'")
    lk.con.execute("SET threads = 1")
    return lk


def days(start: datetime = C.START, end: datetime = C.END) -> list[datetime]:
    out, d = [], start
    while d < end:
        out.append(d)
        d += timedelta(days=1)
    return out


def day_symbols(lk, day: datetime, cat: str, as_of: datetime = C.AS_OF) -> list[str]:
    from ai_trader.research.untested2.flow3s import DayPart

    part = DayPart(lk, day, cat)
    if not part.exists():
        return []
    q = (f"SELECT DISTINCT symbol FROM read_parquet('{part._glob('flow_3s')}', union_by_name = true) "
         f"WHERE known_ts <= ? ORDER BY symbol")
    return [r[0] for r in lk.con.execute(q, [as_of]).fetchall()]


def read_day(lk, day: datetime, cat: str, syms: list[str], as_of: datetime = C.AS_OF, end: datetime | None = None) -> Iterator[tuple[str, dict]]:
    """Yield (symbol, arrays on the day's 3 s grid: mid, ofi, cov, spread, and 'off_grid' / 'rows' counts)."""
    from ai_trader.research.untested2.flow3s import DayPart

    part = DayPart(lk, day, cat)
    if not part.exists() or not syms:
        return
    d0 = C.ms(day)
    for i in range(0, len(syms), BATCH):
        df = part.read_asof("flow_3s", as_of, symbols=syms[i:i + BATCH], start=day, end=end or day + timedelta(days=1),
                            filters={"venue": "bybit", "category": cat}, columns=COLS)
        if df.height == 0:
            continue
        if df["known_ts"].max() > as_of:
            raise RuntimeError("look-ahead: known_ts > as_of")
        df = df.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ms")).sort(["symbol", "ms"])
        for (sym,), g in df.group_by(["symbol"], maintain_order=True):
            g = g.unique("ms", keep="last", maintain_order=True)
            f = lambda c: g[c].cast(pl.Float64).fill_null(np.nan).to_numpy()  # noqa: E731
            arr, off = C.day_grid(d0, g["ms"].to_numpy(), {"mid": f("mid"), "ofi": f("ofi"), "cov": f("book_cov"), "spread": f("spread_bps")})
            arr["rows"], arr["off_grid"] = g.height, off
            yield sym, arr
        del df


def cache_day(cat: str, day: datetime, syms: list[str]) -> Iterator[tuple[str, dict]]:
    """The same arrays from UNTESTED-2's 3 s cache (data/research/untested2/f3/<cat>/<day>.parquet)."""
    p = C.U2 / "f3" / cat / f"{day.date().isoformat()}.parquet"
    if not p.is_file():
        return
    cols = ["symbol", "event_ts", "mid", "book_cov"] + (["ofi", "spread_bps"] if cat == "linear" else [])
    d = pl.read_parquet(p, columns=cols).filter(pl.col("symbol").is_in(syms))
    d = d.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ms")).sort(["symbol", "ms"])
    d0 = C.ms(day)
    for (sym,), g in d.group_by(["symbol"], maintain_order=True):
        g = g.unique("ms", keep="last", maintain_order=True)
        f = lambda c: g[c].cast(pl.Float64).fill_null(np.nan).to_numpy() if c in g.columns else np.full(g.height, np.nan)  # noqa: E731
        arr, off = C.day_grid(d0, g["ms"].to_numpy(), {"mid": f("mid"), "ofi": f("ofi"), "cov": f("book_cov"), "spread": f("spread_bps")})
        arr["rows"], arr["off_grid"] = g.height, off
        yield sym, arr


def run_as1(source, syms_of_day, day_list: list[datetime], end_day: datetime, on_day=None) -> "pl.DataFrame":
    """Stream AS1 over consecutive days. source(day) -> iterator of (sym, arrays); syms_of_day(day) -> symbols to score.
    Every symbol seen is stepped on every later day (NaN when absent) and flushed after the last day."""
    st = C.AS1Stream()
    tracked: set[str] = set()
    for day in day_list:
        seen = set()
        want = set(syms_of_day(day))
        for sym, a in source(day):
            if sym not in want:
                continue
            lm, of = C.as1_inputs(a["mid"], a["ofi"], a["cov"])
            st.step(sym, C.ms(day), lm, of)
            seen.add(sym)
            if on_day is not None:
                on_day(day, sym, a)
        for sym in tracked - seen:
            st.step(sym, C.ms(day), None, None)
        tracked |= seen
        C.log("as1 day", day.date(), "symbols", len(seen), "tracked", len(tracked))
    for sym in sorted(tracked):
        st.flush(sym, C.ms(end_day))
    return st.table()
