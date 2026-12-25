"""Read-only, point-in-time reader for the Deribit options recorder (`atx deribit-rec`, crates/at-deribit).

Layout (data/research/deribit_rec, git-ignored, 60-day rolling retention):

    trades/YYYY-MM-DD/<CUR>_<HH>.parquet   every option print: event_ts (exchange), recv_ts (local), trade_id, direction
                                           (taker side), price (coin), amount, iv (%), mark/index price, block/liquidation/
                                           combo fields, source ("ws" | "rest" gap backfill)
    tob/YYYY-MM-DD/<CUR>_<HH>.parquet      1-minute snapshot of every live option: best bid/ask price + size, mark price /
                                           mark IV (%), underlying (forward) price + index, OI, 24h volume, index price, with
                                           the exchange and local receive time of each component
    fwd/YYYY-MM-DD/<CUR>_<HH>.parquet      1-minute per-expiry forward (median underlying_price), OI, two-sided count and
                                           the exchange-minus-local clock offset estimate
    gaps.jsonl, status.json

Point in time: every component of a `tob` / `fwd` row was received (local clock) at or before `snap_ts`, so a row is
known at `snap_ts`. A trade is known at max(event_ts, recv_ts): the local clock can run behind Deribit's (see
`clock_offset_ms` in fwd), and a backfilled trade (source "rest") is known only when it was fetched. Each reader takes
`as_of` and never returns a row that was not known at `as_of`.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DIR = ROOT / "data" / "research" / "deribit_rec"

TsLike = str | datetime | pd.Timestamp


def _ts(x: TsLike) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _files(dataset: str, currency: str, start: pd.Timestamp, end: pd.Timestamp, root: Path) -> list[str]:
    """Hour files of `currency` whose date directory overlaps [start, end]. Temp files are never read."""
    out: list[str] = []
    d = start.normalize()
    while d <= end:
        day = root / dataset / d.strftime("%Y-%m-%d")
        if day.is_dir():
            out += sorted(str(p) for p in day.glob(f"{currency.upper()}_*.parquet"))
        d += timedelta(days=1)
    return out


def _read(dataset: str, currency: str, start: TsLike, end: TsLike, as_of: TsLike, root: Path | None, where: str, ts_col: str) -> pd.DataFrame:
    root = Path(root) if root is not None else DEFAULT_DIR
    s, e, a = _ts(start), _ts(end), _ts(as_of)
    e = min(e, a + pd.Timedelta(milliseconds=1))  # nothing after as_of can be known
    files = _files(dataset, currency, s, e, root)
    if not files or s >= e:
        return pd.DataFrame()
    con = duckdb.connect()
    try:
        con.execute("SET TimeZone='UTC'")
        q = f"SELECT * FROM read_parquet(?, union_by_name = true) WHERE {ts_col} >= ? AND {ts_col} < ? AND {where} ORDER BY {ts_col}"
        df = con.sql(q, params=[files, s.to_pydatetime(), e.to_pydatetime(), a.to_pydatetime()]).to_arrow_table().to_pandas()
    finally:
        con.close()
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = pd.to_datetime(df[c], utc=True)
    return df


def read_trades(currency: str, start: TsLike, end: TsLike, *, as_of: TsLike, root: Path | None = None) -> pd.DataFrame:
    """Option prints of `currency` with event_ts in [start, end), known at `as_of` (max(event_ts, recv_ts) <= as_of).
    Deduplicated by trade_id (the first-known copy is kept)."""
    df = _read("trades", currency, start, end, as_of, root, "greatest(event_ts, recv_ts) <= ?", "event_ts")
    if df.empty:
        return df
    return df.sort_values(["recv_ts", "event_ts"]).drop_duplicates("trade_id", keep="first").sort_values("event_ts").reset_index(drop=True)


def read_tob(currency: str, start: TsLike, end: TsLike, *, as_of: TsLike, instruments: list[str] | None = None, root: Path | None = None) -> pd.DataFrame:
    """1-minute top-of-book snapshots with snap_ts in [start, end) and snap_ts <= as_of."""
    df = _read("tob", currency, start, end, as_of, root, "snap_ts <= ?", "snap_ts")
    if instruments is not None and not df.empty:
        df = df[df["instrument"].isin(instruments)].reset_index(drop=True)
    return df


def read_fwd(currency: str, start: TsLike, end: TsLike, *, as_of: TsLike, root: Path | None = None) -> pd.DataFrame:
    """1-minute per-expiry forward rows with snap_ts in [start, end) and snap_ts <= as_of."""
    return _read("fwd", currency, start, end, as_of, root, "snap_ts <= ?", "snap_ts")


def gaps(*, as_of: TsLike, root: Path | None = None) -> pd.DataFrame:
    """The recorder's gap log (start / down / up / trade_backfill / instruments / disk_guard / prune / stop), up to `as_of`."""
    p = (Path(root) if root is not None else DEFAULT_DIR) / "gaps.jsonl"
    if not p.exists():
        return pd.DataFrame()
    rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df[df["ts"] <= _ts(as_of)].reset_index(drop=True)


def status(root: Path | None = None) -> dict:
    """Live counters and the storage estimate (status.json, rewritten every flush). Not point in time."""
    p = (Path(root) if root is not None else DEFAULT_DIR) / "status.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


if __name__ == "__main__":
    now = datetime.now(UTC)
    st = status()
    print(json.dumps({k: st.get(k) for k in ("updated", "est_mb_per_day", "total_mb", "free_gb", "write_enabled")}, indent=1))
    for cur in ("BTC", "ETH"):
        t = read_tob(cur, now - timedelta(hours=1), now, as_of=now)
        tr = read_trades(cur, now - timedelta(hours=1), now, as_of=now)
        print(cur, "tob rows (1h):", len(t), "snapshots:", t["snap_ts"].nunique() if len(t) else 0, "trades (1h):", len(tr))
