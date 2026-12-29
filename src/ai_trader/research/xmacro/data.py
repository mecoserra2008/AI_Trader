"""XMACRO data: daily futures OHLC (cleaned, Garman-Klass), VIX family with known_ts, Bybit 1h returns on an hourly grid
(Lake.read_asof), DVOL, NFCI vintages (point in time) and the GDELT GRI. Read-only; never writes to data/lake.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import duckdb
import numpy as np
import pandas as pd

from ai_trader.research.xmacro.common import COMPLETE, HOUR_MS, ROOT, garman_klass, to_ms

AS_OF = datetime(2026, 12, 29, 2, 0, tzinfo=timezone.utc)   # fixed read stamp (data end on disk)
EXT = ROOT / "data" / "raw" / "ext"
COTX_RAW = ROOT / "data" / "research" / "cotx" / "raw"
SENT = ROOT / "data" / "research" / "sent" / "features_market.parquet"
EXT_DAILY = {"ES": "ES_F_1d", "NQ": "NQ_F_1d"}


# ================================================================================= daily futures
def load_daily(name: str, source: str | None = None) -> pd.DataFrame:
    """Daily OHLC indexed by session date (naive), with the block's cleaning and gk. ES / NQ from data/raw/ext, others
    from data/research/cotx/raw (source='cotx' forces the cotx copy)."""
    if name in EXT_DAILY and source != "cotx":
        d = pd.read_parquet(EXT / f"{EXT_DAILY[name]}.parquet")
        d["date"] = pd.to_datetime(d["ts"]).dt.tz_localize(None).dt.normalize()
    else:
        d = pd.read_parquet(COTX_RAW / f"{name}_F.parquet")
        d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    d = d[["date", "open", "high", "low", "close", "volume"]].sort_values("date").drop_duplicates("date", keep="last")
    d = d.set_index("date")
    n0 = len(d)
    px = d[["open", "high", "low", "close"]]
    bad = (px <= 0).any(axis=1) | (d["high"] < d[["open", "close"]].max(axis=1)) | (d["low"] > d[["open", "close"]].min(axis=1))
    bad |= px.isna().any(axis=1)
    d = d[~bad].copy()
    dropped_partial = False
    if len(d) > 21:
        med = float(d["volume"].iloc[-21:-1].median())
        if med > 0 and float(d["volume"].iloc[-1]) < 0.2 * med:
            d = d.iloc[:-1]
            dropped_partial = True
    d["gk"] = garman_klass(d["open"], d["high"], d["low"], d["close"])
    d.attrs.update({"rows_raw": n0, "dropped_bad": int(bad.sum()), "dropped_partial": dropped_partial,
                    "floored": int((d["gk"] <= 1e-8).sum())})
    return d


# ================================================================================= VIX family
def load_vix(kind: str) -> pd.DataFrame:
    """kind in {'VIX', 'VIX9D', 'VIX3M'}: close by date (naive) and known_ts = date 16:15 America/New_York in UTC."""
    d = pd.read_parquet(EXT / f"IDX_{kind}_1d.parquet")
    date = pd.to_datetime(d["ts"]).dt.tz_localize(None).dt.normalize()
    out = pd.DataFrame({"close": d["close"].astype(float).to_numpy()}, index=pd.DatetimeIndex(date, name="date"))
    out = out[out["close"] > 0].sort_index()
    out = out[~out.index.duplicated(keep="last")]
    kt = (out.index + pd.Timedelta(hours=16, minutes=15)).tz_localize("America/New_York").tz_convert("UTC")
    out["known_ts"] = kt
    return out


# ================================================================================= crypto 1h
@dataclass
class Grid:
    """Bybit 1h 'last' bars on a complete hourly grid of close times (hour index h = close_ts / 1 h)."""
    sym: str
    h0: int
    close: np.ndarray        # close at grid hour (NaN where missing)
    known: np.ndarray        # known_ts in ms (NaN where missing)
    cs2: np.ndarray          # cumulative sum of r^2 (r missing -> 0), cs2[k] = sum over grid hours <= k
    csn: np.ndarray          # cumulative count of valid returns

    def k(self, ts_ms: int) -> int:
        return int(ts_ms // HOUR_MS) - self.h0

    def rv(self, a_ms: int, b_ms: int, need: float = COMPLETE) -> float:
        """RV over returns with close_ts in (a, b]; NaN if < need of the expected returns are present or out of range."""
        ka, kb = self.k(a_ms), self.k(b_ms)
        if ka < 0 or kb >= len(self.cs2) or kb <= ka:
            return np.nan
        n = self.csn[kb] - self.csn[ka]
        if n < need * (kb - ka):
            return np.nan
        return float(self.cs2[kb] - self.cs2[ka])

    def px(self, ts_ms: int) -> float:
        k = self.k(ts_ms)
        return float(self.close[k]) if 0 <= k < len(self.close) else np.nan

    def known_at(self, ts_ms: int) -> float:
        k = self.k(ts_ms)
        return float(self.known[k]) if 0 <= k < len(self.known) else np.nan


def lake():
    from ai_trader.storage.lake import Lake
    return Lake()


def load_bars_1h(sym: str, lk=None, as_of: datetime = AS_OF) -> pd.DataFrame:
    lk = lk or lake()
    df = lk.read_asof("bars", as_of, symbols=[sym], filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                      columns=["symbol", "event_ts", "close_ts", "close", "known_ts"]).to_pandas()
    return df.sort_values("close_ts").reset_index(drop=True)


def grid_1h(sym: str, lk=None, as_of: datetime = AS_OF) -> Grid:
    df = load_bars_1h(sym, lk, as_of)
    ct = to_ms(df["close_ts"])
    kt = to_ms(df["known_ts"]).astype(float)
    hh = ct // HOUR_MS
    assert np.all(ct % HOUR_MS == 0), "1h close_ts not hour-aligned"
    h0, h1 = int(hh.min()), int(hh.max())
    n = h1 - h0 + 1
    close = np.full(n, np.nan)
    known = np.full(n, np.nan)
    close[hh - h0] = df["close"].to_numpy(dtype=float)
    known[hh - h0] = kt
    r = np.full(n, np.nan)
    r[1:] = np.log(close[1:] / close[:-1])
    ok = np.isfinite(r)
    cs2 = np.cumsum(np.where(ok, r * r, 0.0))
    csn = np.cumsum(ok.astype(np.int64))
    return Grid(sym, h0, close, known, cs2, csn)


# ================================================================================= DVOL
def load_dvol(entity: str, lk=None, as_of: datetime = AS_OF) -> pd.DataFrame:
    lk = lk or lake()
    df = lk.read_asof("alt_series", as_of, symbols=[entity], filters={"source": "deribit", "series_id": "dvol_close"},
                      columns=["event_ts", "value", "known_ts"]).to_pandas()
    df["known_ms"] = to_ms(df["known_ts"])
    return df.sort_values("known_ms").reset_index(drop=True)


def dvol_at(dv: pd.DataFrame, stamp_ms: int) -> tuple[float, float]:
    """(value, known_ms) of the last DVOL with known_ts <= stamp."""
    k = np.searchsorted(dv["known_ms"].to_numpy(), stamp_ms, side="right") - 1
    if k < 0:
        return np.nan, np.nan
    return float(dv["value"].iloc[k]), float(dv["known_ms"].iloc[k])


# ================================================================================= NFCI vintages
def nfci_rows(series: str = "NFCI") -> pd.DataFrame:
    """Raw vintage rows of a FRED series from the lake parquet (read-only), for point-in-time reconstruction. Checked
    against Lake.read_asof under D-XMAC-0 (c)."""
    con = duckdb.connect()
    con.execute("SET TimeZone='UTC'")
    con.execute("SET memory_limit='400MB'")
    con.execute("SET threads=1")
    glob = (ROOT / "data" / "lake" / "alt_series" / "source=fred" / "*" / "*.parquet").as_posix()
    df = con.execute(f"select event_ts, value, vintage, known_ts from read_parquet('{glob}', hive_partitioning=true, "
                     f"union_by_name=true) where series_id = ?", [series]).df()
    con.close()
    df["event_ts"] = pd.to_datetime(df["event_ts"], utc=True)
    df["known_ts"] = pd.to_datetime(df["known_ts"], utc=True)
    return df.sort_values(["event_ts", "known_ts"]).reset_index(drop=True)


def nfci_changes(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per vintage known_ts K: the latest observation E1 known at K, its value and the previous week's value E0,
    both as known at K (latest known_ts <= K per observation), and dNFCI = v(E1) - v(E0)."""
    r = rows.copy()
    r["k_ms"] = to_ms(r["known_ts"])
    r["e_ms"] = to_ms(r["event_ts"])
    r = r.sort_values(["e_ms", "k_ms"])
    by_ev = {int(ev): (g["k_ms"].to_numpy(), g["value"].to_numpy(dtype=float)) for ev, g in r.groupby("e_ms")}
    evs = np.array(sorted(by_ev), dtype=np.int64)
    first_known = np.array([by_ev[e][0][0] for e in evs], dtype=np.int64)
    out = []
    for K in np.unique(r["k_ms"].to_numpy()):
        avail = evs[first_known <= K]
        if len(avail) < 2:
            continue
        e1, e0 = int(avail[-1]), int(avail[-2])

        def val(e):
            kt, v = by_ev[e]
            i = int(np.searchsorted(kt, K, side="right")) - 1
            return float(v[i]), int(kt[i])

        v1, k1 = val(e1)
        v0, k0 = val(e0)
        ts = lambda ms: pd.Timestamp(int(ms), unit="ms", tz="UTC")
        out.append({"K": ts(K), "E1": ts(e1), "E0": ts(e0), "nfci": v1, "nfci_prev": v0, "dnfci": v1 - v0,
                    "max_known": ts(max(k1, k0)), "gap_days": int((e1 - e0) // 86_400_000)})
    return pd.DataFrame(out)


# ================================================================================= GDELT GRI
def load_gri() -> pd.DataFrame:
    d = pd.read_parquet(SENT, columns=["date", "gri_GLOBAL", "known_ts"])
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    return d.set_index("date").sort_index()
