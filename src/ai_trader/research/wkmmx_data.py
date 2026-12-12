"""WKMMX data: leader 1 m klines (Bybit public, no keys) and leader series on the WKMM W_q minute grid.

    uv run python -m ai_trader.research.wkmmx_data klines   -> data/research/wkmmx/k1m/<SYM>.parquet (BTC, ETH, KODEX200)
    uv run python -m ai_trader.research.wkmmx_data size

Windows are WKMM's (wkmm_data.download_window: Fri 12:00 UTC .. Mon 16:00 UTC, holiday-extended), Fridays 03-13 .. 12-04.
Leader series for symbols outside the 97-book grid are put on the same W_q minute grid with wkmm_study.grid_close
(forward-filled closes, last bar before W_q start as the seed).
"""

from __future__ import annotations

import argparse
from datetime import date

import numpy as np
import pandas as pd

from ai_trader.research import wkmm_data as wd
from ai_trader.research import wkmm_study as ws

OUT = ws.ROOT / "data" / "research" / "wkmmx"
K1M = OUT / "k1m"
LEADERS_DL = ("BTCUSDT", "ETHUSDT", "KODEX200USDT")
LAST = date(2026, 12, 4)


def refuse_spy(symbols) -> list[str]:
    return [s for s in symbols if "SPY" not in s.upper()]


def download(symbols=LEADERS_DL) -> None:
    K1M.mkdir(parents=True, exist_ok=True)
    for sym in refuse_spy(symbols):
        path = K1M / f"{sym}.parquet"
        have = pd.read_parquet(path) if path.is_file() else pd.DataFrame()
        done = set(have["fri"].unique()) if len(have) else set()
        parts = [have] if len(have) else []
        for fri in wd.fridays(wd.FIRST_FRIDAY, LAST):
            if fri.isoformat() in done:
                continue
            start, end = wd.download_window(fri, 0 if sym.startswith("KODEX") else 12)
            df = wd.klines_1m(sym, start, end)
            if not len(df):
                continue
            df["fri"] = fri.isoformat()
            df["complete"] = True
            parts.append(df)
        if parts:
            out = pd.concat(parts, ignore_index=True).sort_values("t")
            out.to_parquet(path, index=False)
            print(sym, out.fri.nunique(), len(out), flush=True)


def load_k1m(sym: str) -> pd.DataFrame:
    """WKMMX download first, else the WKMM k1m."""
    assert "SPY" not in sym.upper()
    p = K1M / f"{sym}.parquet"
    if p.is_file():
        df = pd.read_parquet(p)
        df["t"] = pd.to_datetime(df.t, utc=True)
        return df.sort_values("t").reset_index(drop=True)
    return ws.load_k1m(sym)


_CACHE: dict[str, pd.DataFrame] = {}


def wq_close(sym: str, fri: date) -> np.ndarray | None:
    """[T] W_q minute-grid closes for any symbol (None if no bars for that weekend or gaps cannot be seeded)."""
    if sym not in _CACHE:
        if len(_CACHE) > 40:
            _CACHE.clear()
        _CACHE[sym] = load_k1m(sym)
    bars = _CACHE[sym]
    if not len(bars):
        return None
    b = bars[bars.fri == fri.isoformat()]
    if not len(b):
        return None
    tt = ws.weekend_times(fri, "us_stock")
    g = ws.grid_close(b.reset_index(drop=True), tt["ws"], tt["te"])
    if g.isna().any():                      # no bar before the first W_q minute: no back-fill (point-in-time)
        return None
    return g.values.astype(float)


def size_gb() -> float:
    return sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e9 if OUT.exists() else 0.0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["klines", "size"])
    a = ap.parse_args(argv)
    if a.cmd == "klines":
        download()
    print(f"{size_gb():.3f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
