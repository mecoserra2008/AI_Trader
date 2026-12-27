"""STRANGE1 FS: funding-settlement event tables (cells C01-C12, M1-M3).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name strange1_fs -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.strange1.fs binance|bybit [SYM ...]
      -> data/research/strange1/fs/<venue>_<SYM>.parquet (one row per 00/08/16 UTC settlement on the 8 h grid)

Point in time: f_prev = the previous settlement's rate (known before every pre window); f_T = the settling rate (known at T,
used only for windows starting at T). HIGH / q use settlements strictly before the conditioning settlement. sigma = sd of the
hourly returns ending at or before T - 4h (before every window, event and placebo).
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.strange1.common import BFUND, BMET, DAY, H, L18, LAKE, M, OUT, Grid, binance_grid

FS = OUT / "fs"
WINS = (15, 60, 240)
AS_OF = datetime(2026, 12, 27, 23, 59, tzinfo=UTC)


def trailing_flags(ts: np.ndarray, f: np.ndarray, days: int = 90, pq: float = 0.8, min_days: int = 45, min_n: int = 50
                   ) -> tuple[np.ndarray, np.ndarray]:
    """HIGH_i = |f_i| > p80 of |f| over settlements in [ts_i - 90d, ts_i) (strict); q_i = trailing percentile of |f_i| (ties 1/2).
    NaN / False until 45 days of history and 50 values."""
    a = np.abs(f)
    n = len(ts)
    hi = np.zeros(n, bool)
    q = np.full(n, np.nan)
    if n == 0:
        return hi, q
    for i in range(n):
        if ts[i] - ts[0] < min_days * DAY or not np.isfinite(a[i]):
            continue
        lo = np.searchsorted(ts, ts[i] - days * DAY, side="left")
        w = a[lo:i]
        w = w[np.isfinite(w)]
        if len(w) < min_n:
            continue
        hi[i] = a[i] > np.quantile(w, pq)
        q[i] = (np.sum(w < a[i]) + 0.5 * np.sum(w == a[i])) / len(w)
    return hi, q


def event_frame(ts: np.ndarray, f: np.ndarray, rate: np.ndarray, iv: np.ndarray) -> dict[str, np.ndarray]:
    """Settlement events at 00/08/16 UTC on the 8 h grid with the PIT conditioners."""
    hi, q = trailing_flags(ts, f)
    hour = (ts % DAY) // H
    prev_ok = np.r_[False, np.diff(ts) == 8 * H]
    ev = np.isin(hour, [0, 8, 16]) & (iv == 8)
    j = np.where(ev)[0]
    jp = j - 1
    pv = prev_ok[j]
    out = {"T": ts[j], "f_T": f[j], "rate_T": rate[j], "hi_T": hi[j], "q_T": q[j]}
    out["f_prev"] = np.where(pv, f[np.maximum(jp, 0)], np.nan)
    out["hi_prev"] = np.where(pv, hi[np.maximum(jp, 0)], False)
    out["q_prev"] = np.where(pv, q[np.maximum(jp, 0)], np.nan)
    out["d_prev"] = np.sign(out["f_prev"])
    out["d_T"] = np.sign(out["f_T"])
    return out


# ====================================================================== Binance
def build_binance(sym: str) -> None:
    fd = pl.read_parquet(BFUND / f"{sym}.parquet").sort("ts").unique("ts", keep="last").sort("ts")
    ts = fd["ts"].to_numpy().astype(np.int64)
    rate = fd["rate"].to_numpy().astype(float)
    iv = fd["interval_h"].to_numpy().astype(int)
    f = rate * 8.0 / iv
    E = event_frame(ts, f, rate, iv)
    T = E["T"]
    t0, A = binance_grid(sym)
    g = Grid(t0, A)
    E["sig"] = g.sigma1h(T - 4 * H)
    for W in WINS:
        w = W * M
        E[f"pre{W}"] = g.ret(T - w, T)
        E[f"post{W}"] = g.ret(T, T + w)
        E[f"pre{W}_p"] = g.ret(T + 4 * H - w, T + 4 * H)
        E[f"post{W}_p"] = g.ret(T + 4 * H, T + 4 * H + w)
    h30 = 30 * M
    E["I_pre"] = g.imbalance(T - h30, T)
    E["I_post"] = g.imbalance(T, T + h30)
    E["I_pre_p"] = g.imbalance(T + 4 * H - h30, T + 4 * H)
    E["I_post_p"] = g.imbalance(T + 4 * H, T + 4 * H + h30)
    del g, A
    # open interest (Binance 5m metrics; value at ts)
    mt = pl.read_parquet(BMET / f"{sym}.parquet", columns=["ts", "sum_open_interest"]).sort("ts").unique("ts", keep="last").sort("ts")
    mts = mt["ts"].to_numpy().astype(np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        lo = np.log(mt["sum_open_interest"].cast(pl.Float64).to_numpy())

    def l_at(x: np.ndarray) -> np.ndarray:
        k = np.searchsorted(mts, x)
        k2 = np.minimum(k, len(mts) - 1)
        return np.where((k < len(mts)) & (mts[k2] == x), lo[k2], np.nan)

    def dodge(c: np.ndarray) -> np.ndarray:
        return (l_at(c - 5 * M) - l_at(c - 65 * M)) - (l_at(c + 65 * M) - l_at(c + 5 * M))

    E["D"] = dodge(T)
    E["D_p"] = dodge(T + 4 * H)
    FS.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"sym": [sym] * len(T), **E}).write_parquet(FS / f"binance_{sym}.parquet")
    print(sym, "binance", len(T), flush=True)


# ====================================================================== Bybit
def _scan(path: str, sym: str, cols: list[str]) -> pl.DataFrame:
    try:
        return (pl.scan_parquet(path, hive_partitioning=True).filter(pl.col("symbol") == sym).select(cols).collect()
                .unique("event_ts", keep="last").sort("event_ts"))
    except Exception:  # noqa: BLE001
        return pl.DataFrame()


def _ms(s: pl.Series) -> np.ndarray:
    return s.dt.epoch("ms").to_numpy().astype(np.int64)


def build_bybit(sym: str) -> None:
    fd = _scan(str(LAKE / "funding" / "venue=bybit" / "**" / "*.parquet"), sym, ["event_ts", "rate", "known_ts"])
    fd = fd.filter(pl.col("known_ts") <= AS_OF)
    ts = _ms(fd["event_ts"])
    rate = fd["rate"].cast(pl.Float64).to_numpy()
    gap = np.r_[8.0, np.diff(ts) / H]
    iv = np.where((gap > 0.5) & (gap <= 8.5), np.round(gap), 8).astype(int)
    f = rate * 8.0 / iv
    E = event_frame(ts, f, rate, iv)
    T = E["T"]
    b = _scan(str(LAKE / "bars" / "venue=bybit" / "price_type=last" / "freq=1h" / "**" / "*.parquet"), sym, ["event_ts", "open", "close"])
    bt = _ms(b["event_ts"])
    bo, bc = b["open"].to_numpy().astype(float), b["close"].to_numpy().astype(float)

    def at(t: np.ndarray, arr: np.ndarray, tt: np.ndarray) -> np.ndarray:
        k = np.searchsorted(tt, t)
        k2 = np.minimum(k, len(tt) - 1)
        return np.where((k < len(tt)) & (tt[k2] == t), arr[k2], np.nan)

    def r1h(a: np.ndarray, z: np.ndarray) -> np.ndarray:      # [a, z) with hourly bars: open of bar a, close of bar z - 1h
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(at(z - H, bc, bt) / at(a, bo, bt))

    # sigma from hourly closes
    full = np.arange(bt[0], bt[-1] + H, H) if len(bt) else np.array([], np.int64)
    cl = at(full, bc, bt)
    with np.errstate(divide="ignore", invalid="ignore"):
        hr = np.r_[np.nan, np.diff(np.log(cl))]
    hend = full + H
    ok = np.isfinite(hr)
    xs = np.where(ok, hr, 0.0)
    c1, c2, cn = np.r_[0.0, np.cumsum(xs)], np.r_[0.0, np.cumsum(xs * xs)], np.r_[0, np.cumsum(ok)]
    hi_ = np.searchsorted(hend, T - 4 * H, side="right")
    lo_ = np.maximum(hi_ - 720, 0)
    n = cn[hi_] - cn[lo_]
    mu = (c1[hi_] - c1[lo_]) / np.maximum(n, 1)
    var = (c2[hi_] - c2[lo_]) / np.maximum(n, 1) - mu * mu
    E["sig"] = np.where(n >= 360, np.sqrt(np.maximum(var, 0) * n / np.maximum(n - 1, 1)), np.nan)
    for W in (60, 240):
        w = W * M
        E[f"pre{W}"] = r1h(T - w, T)
        E[f"post{W}"] = r1h(T, T + w)
        E[f"pre{W}_p"] = r1h(T + 4 * H - w, T + 4 * H)
        E[f"post{W}_p"] = r1h(T + 4 * H, T + 4 * H + w)
    b5 = _scan(str(LAKE / "bars" / "venue=bybit" / "price_type=last" / "freq=5m" / "**" / "*.parquet"), sym, ["event_ts", "open", "close"])
    if b5.height:
        t5 = _ms(b5["event_ts"])
        o5, c5 = b5["open"].to_numpy().astype(float), b5["close"].to_numpy().astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            E["pre15"] = np.log(at(T - 5 * M, c5, t5) / at(T - 15 * M, o5, t5))
            E["post15"] = np.log(at(T + 10 * M, c5, t5) / at(T, o5, t5))
            E["pre15_p"] = np.log(at(T + 4 * H - 5 * M, c5, t5) / at(T + 4 * H - 15 * M, o5, t5))
            E["post15_p"] = np.log(at(T + 4 * H + 10 * M, c5, t5) / at(T + 4 * H, o5, t5))
    else:
        for k in ("pre15", "post15", "pre15_p", "post15_p"):
            E[k] = np.full(len(T), np.nan)
    oi = _scan(str(LAKE / "open_interest" / "venue=bybit" / "interval=4h" / "**" / "*.parquet"), sym, ["event_ts", "open_interest", "known_ts"])
    if oi.height:
        ok_t = _ms(oi["known_ts"])
        et = _ms(oi["event_ts"]) + 4 * H          # value observed at the end of the 4 h interval
        with np.errstate(divide="ignore", invalid="ignore"):
            lv = np.log(oi["open_interest"].cast(pl.Float64).to_numpy())
        lv = np.where(ok_t <= int(AS_OF.timestamp() * 1000), lv, np.nan)

        def l4(x):
            return at(x, lv, et)
        E["D4"] = (l4(T) - l4(T - 4 * H)) - (l4(T + 4 * H) - l4(T))
    else:
        E["D4"] = np.full(len(T), np.nan)
    FS.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"sym": [sym] * len(T), **E}).write_parquet(FS / f"bybit_{sym}.parquet")
    print(sym, "bybit", len(T), int(np.isfinite(E["post60"]).sum()), int(np.isfinite(E["pre15"]).sum()), flush=True)


if __name__ == "__main__":
    venue = sys.argv[1]
    syms = sys.argv[2:] or L18
    for s in syms:
        (build_binance if venue == "binance" else build_bybit)(s)
