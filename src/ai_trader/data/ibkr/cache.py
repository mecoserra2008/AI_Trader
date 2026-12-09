"""Local parquet cache + point-in-time reader for IBKR historical bars.

Layout: data/ibkr/raw/<conid>/<WHAT>/<bar>/<chunk>.parquet, one file per API request. `<chunk>` is
`<end UTC>_<duration>` for explicit-end requests and `now_<fetched UTC>_<duration>` for end-at-now requests
(ADJUSTED_LAST, continuous futures, probes). data/ibkr/contracts.json maps instrument keys to qualified conids.

Point in time: bars are indexed by their UTC *start* time; `available_at` is when the bar was complete:
  intraday: start + bar length;  daily: (bar date + 1 day) 00:00 UTC (conservative for every venue we use).
`read(..., as_of=T)` returns only bars with available_at <= T, and drops bars that were still forming when fetched.
ADJUSTED_LAST is back-adjusted with dividend/split factors known at fetch time, so it is NOT point-in-time
(`pit=False` in the frame attrs); use TRADES for PIT work and ADJUSTED_LAST only for total-return research.
BID_ASK bars are renamed: open->bid_avg, high->ask_max, low->bid_min, close->ask_avg (IBKR's semantics).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

BAR_SECONDS = {"1 min": 60, "2 mins": 120, "5 mins": 300, "15 mins": 900, "30 mins": 1800, "1 hour": 3600,
               "4 hours": 14400, "1 day": 86400}
BID_ASK_NAMES = {"open": "bid_avg", "high": "ask_max", "low": "bid_min", "close": "ask_avg"}
COLS = ["open", "high", "low", "close", "volume", "average", "bar_count"]


def default_root() -> Path:
    from ai_trader.core.config import find_root

    return find_root() / "data" / "ibkr"


def bar_slug(bar: str) -> str:
    if bar not in BAR_SECONDS:
        raise ValueError(f"unsupported bar size {bar!r}")
    return bar.replace(" ", "")


def _tag(t: datetime) -> str:
    return t.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")


def available_at(ts: pd.Series | pd.DatetimeIndex, bar: str) -> pd.Series:
    ts = pd.Series(pd.to_datetime(ts, utc=True))
    if bar == "1 day":
        return ts.dt.normalize() + pd.Timedelta(days=1)
    return ts + pd.Timedelta(seconds=BAR_SECONDS[bar])


def bars_to_frame(bars, bar: str, fetched_at: datetime) -> pd.DataFrame:
    """ib_async BarDataList (formatDate=2) -> UTC frame with available_at / fetched_at."""
    rows = []
    for b in bars:
        d = b.date
        ts = pd.Timestamp(d.isoformat()) if not isinstance(d, datetime) else pd.Timestamp(d)
        ts = ts.tz_localize(UTC) if ts.tzinfo is None else ts.tz_convert(UTC)
        rows.append({"ts": ts, "open": b.open, "high": b.high, "low": b.low, "close": b.close,
                     "volume": float(b.volume), "average": float(b.average), "bar_count": int(b.barCount)})
    df = pd.DataFrame(rows, columns=["ts", *COLS])
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df["available_at"] = available_at(df["ts"], bar).set_axis(df.index)
    df["fetched_at"] = pd.Timestamp(fetched_at).tz_convert(UTC) if pd.Timestamp(fetched_at).tzinfo else \
        pd.Timestamp(fetched_at).tz_localize(UTC)
    return df


class Cache:
    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root else default_root()

    # -- paths
    def series_dir(self, conid: int | str, what: str, bar: str) -> Path:
        return self.root / "raw" / str(conid) / what.upper() / bar_slug(bar)

    def chunk_path(self, conid: int | str, what: str, bar: str, end: datetime | None, duration: str,
                   fetched_at: datetime | None = None) -> Path:
        dur = duration.replace(" ", "")
        if end is None:
            name = f"now_{_tag(fetched_at or datetime.now(UTC))}_{dur}"
        else:
            name = f"{_tag(end)}_{dur}"
        return self.series_dir(conid, what, bar) / f"{name}.parquet"

    # -- io
    def put(self, path: Path, df: pd.DataFrame, meta: dict | None = None) -> Path:
        import pyarrow as pa
        import pyarrow.parquet as pq

        path.parent.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pandas(df, preserve_index=False)
        md = dict(table.schema.metadata or {})
        md[b"ibkr"] = json.dumps(meta or {}, default=str).encode()
        tmp = path.with_suffix(".tmp")
        pq.write_table(table.replace_schema_metadata(md), tmp)
        tmp.replace(path)
        return path

    @staticmethod
    def meta(path: Path) -> dict:
        import pyarrow.parquet as pq

        md = pq.read_schema(path).metadata or {}
        return json.loads(md.get(b"ibkr", b"{}"))

    def has(self, path: Path) -> bool:
        return path.is_file()

    def load_series(self, conid: int | str, what: str, bar: str) -> pd.DataFrame:
        d = self.series_dir(conid, what, bar)
        files = sorted(d.glob("*.parquet")) if d.is_dir() else []
        frames = [pd.read_parquet(f) for f in files]
        frames = [f for f in frames if len(f)]
        if not frames:
            return pd.DataFrame(columns=["ts", *COLS, "available_at", "fetched_at"])
        df = pd.concat(frames, ignore_index=True)
        for c in ("ts", "available_at", "fetched_at"):
            df[c] = pd.to_datetime(df[c], utc=True)
        return df

    # -- contract registry (key -> conid + qualified fields; no account data)
    def contracts_path(self) -> Path:
        return self.root / "contracts.json"

    def contracts(self) -> dict:
        p = self.contracts_path()
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}

    def register(self, key: str, conid: int, fields: dict, sid: str | int | None = None) -> None:
        reg = self.contracts()
        reg[key] = {"conid": int(conid), "sid": str(sid if sid is not None else conid), **fields}
        self.root.mkdir(parents=True, exist_ok=True)
        self.contracts_path().write_text(json.dumps(reg, indent=1, sort_keys=True), encoding="utf-8")

    def sid(self, key_or_conid: str | int) -> str:
        """Series id = cache directory name: the conid, or CONTFUT_<sym>_<exch> for continuous futures (whose
        front-month conid changes on every roll)."""
        if isinstance(key_or_conid, int):
            return str(key_or_conid)
        reg = self.contracts()
        if key_or_conid in reg:          # keys like "2330_TWSE" win over the digits rule
            e = reg[key_or_conid]
            return str(e.get("sid", e["conid"]))
        if key_or_conid.isdigit():
            return key_or_conid
        raise KeyError(f"{key_or_conid!r} not in {self.contracts_path()} (run the probe or a pull first)")


def read(key_or_conid: str | int, what: str, bar: str, *, as_of: datetime | str | pd.Timestamp,
         start: datetime | str | None = None, root: Path | None = None) -> pd.DataFrame:
    """Point-in-time read of cached IBKR bars.

    Returns a UTC-indexed (bar start) frame of bars completed by `as_of`. Duplicate bars across chunks keep the
    most recent fetch. Bars still forming at fetch time are dropped. `df.attrs` carries conid/what/bar/pit.
    """
    cache = Cache(root)
    conid = cache.sid(key_or_conid)
    what = what.upper()
    as_of_ts = pd.Timestamp(as_of)
    as_of_ts = as_of_ts.tz_localize(UTC) if as_of_ts.tzinfo is None else as_of_ts.tz_convert(UTC)
    df = cache.load_series(conid, what, bar)
    if len(df):
        df = df[df["available_at"] <= df["fetched_at"]]          # forming bars at fetch time
        df = df.sort_values(["ts", "fetched_at"]).drop_duplicates("ts", keep="last")
        df = df[df["available_at"] <= as_of_ts]
        if start is not None:
            s = pd.Timestamp(start)
            df = df[df["ts"] >= (s.tz_localize(UTC) if s.tzinfo is None else s.tz_convert(UTC))]
    df = df.set_index("ts").sort_index()
    df.index.name = "ts"
    if what == "BID_ASK":
        df = df.rename(columns=BID_ASK_NAMES)
        if len(df):
            df["mid_avg"] = (df["bid_avg"] + df["ask_avg"]) / 2
            df["spread_avg"] = df["ask_avg"] - df["bid_avg"]
    df.attrs.update({"sid": conid,"what": what, "bar": bar, "as_of": as_of_ts.isoformat(),
                     "pit": what != "ADJUSTED_LAST", "source": "ibkr"})
    return df


def utc_now() -> datetime:
    return datetime.now(UTC)


def floor_end(t: datetime, bar: str) -> datetime:
    """Floor an end time to the bar grid so repeated pulls hit the same chunk names."""
    sec = BAR_SECONDS[bar]
    step = timedelta(days=1) if sec >= 86400 else timedelta(seconds=sec)
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    return epoch + ((t.astimezone(UTC) - epoch) // step) * step
