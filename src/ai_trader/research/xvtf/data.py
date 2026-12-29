"""XVTF data: the Bybit leg (lake flow_1m, linear), the cTrader leg (XT pilot m1 BID trendbars) and the xt/live inventory.

Every lake read is a DuckDB scan of the day partitions with known_ts <= AS_OF and the latest revision per (symbol, minute)
(the Lake.read_asof rule; DuckDB is capped at 600 MB and 1 thread here because the Lake's own connection ignores the
governor's caps, IDEATION-9 D-GOV-2). Nothing is written outside data/research/xvtf/.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from . import common as C

BYBIT_COLS = ("open", "high", "low", "close", "mid", "book_cov", "n_buy", "n_sell", "spread_bps")


def _duck(mb: int = 600):
    import duckdb

    con = duckdb.connect()
    con.execute("SET threads=1")
    con.execute(f"SET memory_limit='{mb}MB'")
    con.execute("SET TimeZone='UTC'")
    return con


def _days(t0: int, t1: int) -> list[str]:
    d0 = datetime.fromtimestamp(t0 / 1000, UTC).date()
    d1 = datetime.fromtimestamp((t1 - 1) / 1000, UTC).date()
    out = []
    while d0 <= d1:
        out.append(d0.isoformat())
        d0 += timedelta(days=1)
    return out


def bybit_1m(symbols: list[str], t0: int = C.FLOW_START, t1: int = C.END, as_of: int = C.AS_OF, root=None) -> pl.DataFrame:
    """flow_1m rows of `symbols` with event_ts in [t0, t1) and known_ts <= as_of; latest revision per (symbol, minute)."""
    bad = set(symbols) & C.REFUSED
    if bad:
        raise SystemExit(f"XVTF refuses {sorted(bad)}")
    base = root or C.FLOW1M
    files = [f.as_posix() for d in _days(t0, t1) for f in sorted((base / f"date={d}").glob("*.parquet"))]
    if not files:
        return pl.DataFrame()
    con = _duck()
    cols = ", ".join(BYBIT_COLS)
    syms = ", ".join(f"'{s}'" for s in symbols)
    q = f"""SELECT symbol, epoch_ms(event_ts)::BIGINT ts, {cols}, epoch_ms(known_ts)::BIGINT k
            FROM read_parquet({files!r}, union_by_name=true)
            WHERE symbol IN ({syms}) AND epoch_ms(event_ts) >= {t0} AND epoch_ms(event_ts) < {t1} AND epoch_ms(known_ts) <= {as_of}"""
    d = pl.from_arrow(con.sql(q).to_arrow_table())
    con.close()
    return d.sort("k").unique(["symbol", "ts"], keep="last").sort("symbol", "ts")


def ctrader_m1(name: str) -> pl.DataFrame:
    """XT pilot m1 BID trendbars of one cTrader symbol: ts (bar open ms), open, high, low, close, ticks."""
    return pl.read_parquet(C.M1 / f"{name}.parquet").select("ts", "open", "high", "low", "close", "ticks").sort("ts").unique("ts", keep="last")


def grid(perp: str, truth: str, by: pl.DataFrame | None = None, t0: int = C.START, t1: int = C.END, shift_min: int = 0,
         ct: pl.DataFrame | None = None) -> dict:
    """Complete minute grid [t0, t1) with both legs as float arrays (NaN where missing). The cTrader series can be shifted
    by `shift_min` minutes (placebo: value at t is the bar at t + shift). cfresh = a cTrader bar with ticks > 0. `ct`
    replaces the m1 file with another minute series of the same columns (the later reads' FIX-tick minutes)."""
    t = np.arange(t0, t1, C.MIN, dtype=np.int64)
    g = pl.DataFrame({"ts": t})
    b = (by if by is not None else bybit_1m([perp])).filter(pl.col("symbol") == perp)
    b = g.join(b.drop("symbol", "k"), on="ts", how="left")
    c = (ct if ct is not None else ctrader_m1(truth)).with_columns((pl.col("ts") - shift_min * C.MIN).alias("ts"))
    c = g.join(c, on="ts", how="left")
    f = lambda d, k: d[k].cast(pl.Float64).to_numpy()  # noqa: E731
    out = {"t": t, "hi": f(b, "high"), "lo": f(b, "low"), "cl": f(b, "close"), "mid": f(b, "mid"), "cov": f(b, "book_cov"),
           "ntr": np.nan_to_num(f(b, "n_buy")) + np.nan_to_num(f(b, "n_sell")),
           "chi": f(c, "high"), "clo": f(c, "low"), "ccl": f(c, "close"), "ctk": np.nan_to_num(f(c, "ticks"))}
    out["cfresh"] = (out["ctk"] > 0) & np.isfinite(out["ccl"]) & (out["ccl"] > 0)
    out["bfresh"] = np.isfinite(out["mid"]) & (out["mid"] > 0) & (np.nan_to_num(out["cov"]) >= 0.5)
    return out


def basis_bp(G: dict) -> np.ndarray:
    """b = 1e4 ln(Bybit mid at the minute close / cTrader BID close of the minute); NaN unless both legs are fresh."""
    ok = G["bfresh"] & G["cfresh"]
    b = np.full(len(G["t"]), np.nan)
    with np.errstate(all="ignore"):
        b[ok] = 1e4 * np.log(G["mid"][ok] / G["ccl"][ok])
    return b


def joint_fresh(G: dict) -> np.ndarray:
    return G["bfresh"] & G["cfresh"]


def pick_truth(perp: str, by: pl.DataFrame) -> tuple[str, dict]:
    """The registered truth for `perp`: among its same-underlying candidates, the one with the most jointly fresh minutes
    in [START, END) (a count, no outcome); ties -> the first listed."""
    counts = {c: int(joint_fresh(grid(perp, c, by)).sum()) for c in C.CANDIDATES[perp] if (C.M1 / f"{c}.parquet").is_file()}
    best = max(counts, key=lambda c: (counts[c], -C.CANDIDATES[perp].index(c)))
    return best, counts


# ============================================================================ xt/live inventory (premise)
def live_inventory() -> dict:
    """Partitions, rows and date ranges of every xt/live sub-directory, cTrader rows by symbol and state."""
    inv = {}
    for sub in sorted(p for p in C.LIVE.iterdir() if p.is_dir()):
        files = sorted(sub.glob("date=*/*.parquet"))
        dates = sorted({f.parent.name.split("=")[1] for f in files})
        rows = 0
        for f in files:
            rows += pl.scan_parquet(f).select(pl.len()).collect().item()
        inv[sub.name] = {"files": len(files), "dates": len(dates), "first": dates[0] if dates else None,
                         "last": dates[-1] if dates else None, "rows": int(rows), "bytes": int(sum(f.stat().st_size for f in files))}
    return inv


def bars_1h(symbols: list[str], t0: int = C.FLOW_START - 8 * C.DAY, t1: int = C.END, as_of: int = C.AS_OF) -> pl.DataFrame:
    """Lake 1h LAST bars (H-MEC-WICK's sigma_1h source) of `symbols`, bar open in [t0, t1), known_ts <= as_of, latest
    revision per (symbol, bar)."""
    bad = set(symbols) & C.REFUSED
    if bad:
        raise SystemExit(f"XVTF refuses {sorted(bad)}")
    base = C.ROOT / "data" / "lake" / "bars" / "venue=bybit" / "price_type=last" / "freq=1h"
    files = [f.as_posix() for f in sorted(base.glob("year=*/*.parquet"))]
    con = _duck()
    syms = ", ".join(f"'{s}'" for s in symbols)
    q = f"""SELECT symbol, epoch_ms(event_ts)::BIGINT ts, close, epoch_ms(known_ts)::BIGINT k
            FROM read_parquet({files!r}, union_by_name=true)
            WHERE symbol IN ({syms}) AND epoch_ms(event_ts) >= {t0} AND epoch_ms(event_ts) < {t1} AND epoch_ms(known_ts) <= {as_of}"""
    d = pl.from_arrow(con.sql(q).to_arrow_table())
    con.close()
    return d.sort("k").unique(["symbol", "ts"], keep="last").sort("symbol", "ts")
