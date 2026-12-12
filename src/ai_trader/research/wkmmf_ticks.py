"""WKMMF data: weekend tick trades (true aggressor side) for a subset of Bybit TradFi perps (public archive, no keys).

    uv run python -m ai_trader.research.wkmmf_ticks download [--workers 3] [--symbols ...]
        -> data/research/wkmmf/ticks/<SYM>/<fri>.parquet  (resumable; one file per symbol-weekend)
    uv run python -m ai_trader.research.wkmmf_ticks size

Source: https://public.bybit.com/trading/<SYM>/<SYM><YYYY-MM-DD>.csv.gz (one file per UTC day; columns timestamp [s],
side [Buy/Sell = taker side], size, price, foreignNotional [USD], RPI ...). Each daily file is streamed into memory, cut to
the weekend window and only the window is written:
    [Fri 19:00 UTC, Mon 14:40 UTC)  (covers the NYSE close, all of W_q = Fri 20:00 ET .. Sun 17:00 ET, the CME / Asia
                                     reopens and the NYSE open + 5 min in both DST regimes)
Weekends: every Friday on which the symbol has a WKMM replay book (data/research/wkmm/replay.parquet). SPY is refused.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import io
import threading
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "wkmmf"
TICKS = OUT / "ticks"
ARCHIVE = "https://public.bybit.com/trading"
BUDGET_GB = 5.0

# Subset chosen before any flow statistic was computed: every class of the WKMM MM universe, the most liquid weekend
# books per class, and names with tick history from May (so the llm_in_sample segment is not empty).
SUBSET = (
    "XAUUSDT", "XAGUSDT", "XAUTUSDT", "PAXGUSDT", "CLUSDT", "BZUSDT",
    "SOXLUSDT", "QQQUSDT", "EWYUSDT", "DRAMUSDT", "TQQQUSDT",
    "NVDAUSDT", "MSTRUSDT", "TSLAUSDT", "AAPLUSDT", "GOOGLUSDT", "MUUSDT", "SNDKUSDT", "INTCUSDT", "CRCLUSDT",
    "METAUSDT", "COINUSDT", "HOODUSDT", "MSFTUSDT", "PLTRUSDT", "AMZNUSDT",
    "SKHYNIXUSDT", "SAMSUNGUSDT",
)


def refuse_spy(symbols) -> list[str]:
    return [s for s in symbols if "SPY" not in s.upper()]


def window(fri: date) -> tuple[pd.Timestamp, pd.Timestamp]:
    t0 = pd.Timestamp(fri.isoformat(), tz="UTC") + pd.Timedelta(hours=19)
    t1 = pd.Timestamp((fri + timedelta(days=3)).isoformat(), tz="UTC") + pd.Timedelta(hours=14, minutes=40)
    return t0, t1


_TLS = threading.local()


def _session() -> requests.Session:
    if not hasattr(_TLS, "s"):
        _TLS.s = requests.Session()
    return _TLS.s


def _fetch_day(sym: str, d: date, lo_s: float = -np.inf, hi_s: float = np.inf) -> pd.DataFrame | None:
    """One archive day, parsed in chunks straight from the gzip bytes and cut to [lo_s, hi_s) (unix seconds)."""
    assert "SPY" not in sym.upper()
    url = f"{ARCHIVE}/{sym}/{sym}{d.isoformat()}.csv.gz"
    for attempt in range(5):
        try:
            r = _session().get(url, timeout=120)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            parts = []
            with pd.read_csv(io.BytesIO(r.content), compression="gzip", chunksize=300_000,
                             usecols=["timestamp", "side", "size", "price", "foreignNotional", "RPI"],
                             dtype={"timestamp": "float64", "side": "category", "size": "float64", "price": "float64",
                                    "foreignNotional": "float64", "RPI": "float64"}) as rd:
                for ch in rd:
                    ch = ch[(ch["timestamp"] >= lo_s) & (ch["timestamp"] < hi_s)]
                    if len(ch):
                        parts.append(to_frame(ch))
            del r
            if not parts:
                return to_frame(pd.DataFrame({"timestamp": [], "side": [], "size": [], "price": [], "foreignNotional": [], "RPI": []}))
            return pd.concat(parts, ignore_index=True)
        except Exception:  # noqa: BLE001
            time.sleep(2 + 3 * attempt)
    raise RuntimeError(f"failed {url}")


def to_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Archive rows -> (ts_us int64, side int8 +1 buy taker / -1 sell taker, qty, price, usd, rpi int8), time-sorted."""
    out = pd.DataFrame({
        "ts_us": np.round(df["timestamp"].to_numpy() * 1e6).astype("int64"),
        "side": np.where(df["side"].astype(str).to_numpy() == "Buy", 1, -1).astype("int8"),
        "qty": df["size"].to_numpy(),
        "price": df["price"].to_numpy(),
        "usd": df["foreignNotional"].to_numpy(),
        "rpi": df["RPI"].fillna(0).to_numpy().astype("int8"),
    })
    return out.sort_values("ts_us", kind="stable").reset_index(drop=True)


def fetch_weekend(sym: str, fri: date) -> dict:
    f = TICKS / sym / f"{fri.isoformat()}.parquet"
    if f.is_file():
        return {"sym": sym, "fri": str(fri), "status": "exists"}
    t0, t1 = window(fri)
    parts = []
    lo, hi = t0.value / 1e9, t1.value / 1e9
    for k in range(4):
        df = _fetch_day(sym, fri + timedelta(days=k), lo, hi)
        if df is not None and len(df):
            parts.append(df)
    if not parts:
        return {"sym": sym, "fri": str(fri), "status": "missing"}
    out = pd.concat(parts, ignore_index=True).sort_values("ts_us", kind="stable").reset_index(drop=True)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    out.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(f)
    return {"sym": sym, "fri": str(fri), "status": "ok", "n": int(len(out)), "usd": float(out.usd.sum())}


def jobs(symbols: list[str]) -> list[tuple[str, date]]:
    rep = pd.read_parquet(ROOT / "data" / "research" / "wkmm" / "replay.parquet", columns=["fri", "strat", "symbol"])
    rep = rep[rep.strat == "D"]
    rep["fri"] = pd.to_datetime(rep.fri).dt.date
    out = []
    for s in refuse_spy(symbols):
        for fri in sorted(rep[rep.symbol == s].fri.unique()):
            out.append((s, fri))
    return out


def size_gb() -> float:
    return sum(p.stat().st_size for p in TICKS.rglob("*.parquet")) / 1e9 if TICKS.exists() else 0.0


def download(symbols: list[str], workers: int = 3) -> None:
    todo = jobs(symbols)
    log = OUT / "dl.log"
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{len(todo)} symbol-weekends")
    with cf.ThreadPoolExecutor(workers) as ex, log.open("a", encoding="utf-8") as lg:
        futs = {ex.submit(fetch_weekend, s, f): (s, f) for s, f in todo}
        for i, fu in enumerate(cf.as_completed(futs)):
            s, f = futs[fu]
            try:
                r = fu.result()
            except Exception as e:  # noqa: BLE001
                r = {"sym": s, "fri": str(f), "status": f"error {e!r}"}
            lg.write(f"{pd.Timestamp.utcnow().isoformat()} {r}\n")
            lg.flush()
            if i % 25 == 0:
                gb = size_gb()
                print(i, r, f"{gb:.2f} GB", flush=True)
                if gb > BUDGET_GB:
                    print("budget reached; stopping", flush=True)
                    for x in futs:
                        x.cancel()
                    break


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["download", "size"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--symbols", nargs="*", default=list(SUBSET))
    a = ap.parse_args(argv)
    if a.cmd == "size":
        print(f"{size_gb():.3f} GB")
        return 0
    download(refuse_spy(a.symbols), a.workers)
    print(f"done; {size_gb():.3f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
