"""MODX data: the declared stage-1 series, cached once (point-in-time frames from the lake / the XTA yfinance tier).

Crypto: Bybit USDT perps (lake bars, research.frame.market_frame, burn-in applied), 4h and 1d.
TradFi: GLD, TLT, QQQ daily from the XTA yfinance cache (data/research/xta/raw, auto-adjusted total-return OHLC; no new
download; never SPY). Every series row t carries: close_ms (known time of the bar close), OHLC, ret, sigma_next
(EWMA 0.94 sigma_{t+1|t}), fwd_ret, z (r_t / sigma_{t|t-1}), s_zoo (trend_zoo.ensemble = spec A's signal), gk (Garman-Klass
variance of bar t).
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "modx"
CACHE = OUT / "series"
CRYPTO = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT", "ADAUSDT", "LINKUSDT"]
TRADFI = ["GLD", "TLT", "QQQ"]
FORBIDDEN = frozenset({"SPY", "SPYUSDT"})
BPD = {"4h": 6, "1d": 1}
assert not (set(CRYPTO) | set(TRADFI)) & FORBIDDEN


def series_keys() -> list[tuple[str, str, str]]:
    """(group, symbol, freq) for every declared stage-1 series."""
    return [("crypto_4h", s, "4h") for s in CRYPTO] + [("crypto_1d", s, "1d") for s in CRYPTO] + [("tradfi_1d", t, "1d") for t in TRADFI]


def _gk(o, h, l, c) -> np.ndarray:
    hl, co = np.log(h / l), np.log(c / o)
    return np.maximum(0.5 * hl**2 - (2 * math.log(2) - 1) * co**2, 1e-12)


def _finish(f: pl.DataFrame, bpd: int, close_ms: np.ndarray) -> pl.DataFrame:
    from ai_trader.strategies import trend_zoo

    s = trend_zoo.ensemble(f, bpd).to_numpy()
    o, h, l, c = (f[k].to_numpy().astype(float) for k in ("open", "high", "low", "close"))
    return pl.DataFrame({
        "close_ms": close_ms.astype(np.int64), "open": o, "high": h, "low": l, "close": c,
        "ret": f["ret"].to_numpy(), "sigma_next": f["sigma_next"].to_numpy(), "fwd_ret": f["fwd_ret"].to_numpy(),
        "z": f["z"].to_numpy(), "s_zoo": s, "gk": _gk(o, h, l, c),
    })


def _narrow_lake():
    """Lake whose `bars` reads glob only the requested venue / price_type / freq partition (same SQL, same as-of and
    revision logic; DuckDB binding over all 3.5k bar files does not fit the RAM cap)."""
    from ai_trader.storage.lake import Lake

    class NarrowLake(Lake):
        _part: str | None = None

        def _glob(self, table: str) -> str:
            if table == "bars" and self._part:
                return (self.root / table / self._part).as_posix() + "/**/*.parquet"
            return super()._glob(table)

        def bars(self, symbol, freq, as_of, *, price_type="last", start=None, venue="bybit"):
            self._part = f"venue={venue}/price_type={price_type}/freq={freq}"
            try:
                return super().bars(symbol, freq, as_of, price_type=price_type, start=start, venue=venue)
            finally:
                self._part = None

    return NarrowLake()


def build(as_of: datetime | None = None, only: str | None = None) -> dict:
    """Write one parquet per series under data/research/modx/series/ (small: < 2 MB each)."""
    from ai_trader.research import xta
    from ai_trader.research.frame import market_frame

    as_of = as_of or datetime(2026, 12, 22, tzinfo=UTC)
    CACHE.mkdir(parents=True, exist_ok=True)
    lk = _narrow_lake()
    lk.con.execute("SET memory_limit = '180MB'")
    lk.con.execute("SET threads = 1")
    info = {}
    for g, sym, fq in series_keys():
        if only and f"{sym}_{fq}" != only:
            continue
        if (CACHE / f"{sym}_{fq}.parquet").exists():
            continue
        if g.startswith("crypto"):
            f = market_frame(sym, fq, as_of, funding=False, oi=False, lake=lk)
            cms = f["close_ts"].dt.epoch("ms").to_numpy()
        else:
            f = xta.etf_frame(sym)
            cms = f["close_ts"].dt.epoch("ms").to_numpy()
        d = _finish(f, BPD[fq], cms)
        d.write_parquet(CACHE / f"{sym}_{fq}.parquet")
        info[f"{sym}_{fq}"] = {"rows": d.height, "first": datetime.fromtimestamp(int(cms[0]) / 1000, UTC).isoformat()[:16],
                               "last": datetime.fromtimestamp(int(cms[-1]) / 1000, UTC).isoformat()[:16]}
        print(sym, fq, info[f"{sym}_{fq}"], flush=True)
    return info


def load(sym: str, fq: str) -> pl.DataFrame:
    return pl.read_parquet(CACHE / f"{sym}_{fq}.parquet")


if __name__ == "__main__":
    import json

    import sys

    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1:                       # one series per process (keeps DuckDB memory under the governor cap)
        build(only=sys.argv[1])
    else:
        cov = {}
        for _, sym, fq in series_keys():
            d = load(sym, fq)
            ms = d["close_ms"].to_numpy()
            cov[f"{sym}_{fq}"] = {"rows": d.height, "first": datetime.fromtimestamp(int(ms[0]) / 1000, UTC).isoformat()[:16],
                                  "last": datetime.fromtimestamp(int(ms[-1]) / 1000, UTC).isoformat()[:16]}
        (OUT / "coverage.json").write_text(json.dumps(cov, indent=1), encoding="utf-8")
        print(json.dumps(cov, indent=1))
