"""FUNDR data: point-in-time funding / OI / long-short features at every 4h close of the spec A frames, and the trend frames.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 700 --slots light --threads 1 --name fundr_d -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.fundr.data          # -> data/research/fundr/{feat,frames}/<SYM>.parquet

Inputs (read-only): lake funding / open_interest 4h / ls_ratio 4h (Bybit, read_asof at AS_OF, then every feature at close t
uses only rows with known_ts <= t), MODX stage-3b spec A frames (zoo_ew) and a new tsmom_30d frame per coin built with the
deployed trend_sleeves.signals_from_frame on the same as-of (market_frame on the narrow lake). Nothing is written to the lake.

Feature conventions (at the 4h close ms t):
  r8      = rate x 8 / interval_h, interval_h = gap to the previous settlement (Bybit intervals are 8h, 4h or 1h)
  last    = r8 of the latest settlement known at t;  neg = raw rate of that settlement < 0 (the desk tape's 'funding negative')
  f24/f72 = mean r8 over settlements with event_ts in (t - 24h / 72h, t] known at t
  pct_<sig>_<W> = share of the trailing W days of <sig> values (sampled at 4h closes, before t) below the value at t, ties
            count 1/2; NaN until W/2 days of history
  dloi24  = ln OI(latest known) - ln OI(latest known at t - 24h)
  ls_z    = (buy_ratio_t - mean) / sd over the trailing 90 days of 4h buy ratios (>= 45 days), RELX-16 convention
"""

from __future__ import annotations

import bisect
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.core.config import load

ROOT = load().root
OUT = ROOT / "data" / "research" / "fundr"
FEAT = OUT / "feat"
FRAMES = OUT / "frames"
MODX = ROOT / "data" / "research" / "modx" / "stage3b" / "use"
AS_OF = datetime(2026, 12, 22, tzinfo=UTC)          # the MODX stage-3b frame as-of
H = 3_600_000
DAY = 86_400_000
L20 = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT", "LTCUSDT", "BCHUSDT", "AVAXUSDT", "DOTUSDT",
       "BNBUSDT", "NEARUSDT", "FILUSDT", "UNIUSDT", "AAVEUSDT", "XLMUSDT", "SUIUSDT", "ENAUSDT", "HYPEUSDT"]
COINS6 = ["BTCUSDT", "ETHUSDT", "AVAXUSDT", "SOLUSDT", "ENAUSDT", "SUIUSDT"]
SIGNALS = ("last", "f24", "f72")
WINDOWS = (90, 365)


def _ms(s: pl.Series) -> np.ndarray:
    return s.dt.epoch("ms").to_numpy().astype(np.int64)


def lake_series(sym: str) -> dict[str, np.ndarray]:
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '300MB'")
    lk.con.execute("SET threads = 1")
    start = datetime(2019, 1, 1, tzinfo=UTC)
    f = lk.read_asof("funding", AS_OF, symbols=[sym], start=start, filters={"venue": "bybit"}).sort("event_ts")
    oi = lk.read_asof("open_interest", AS_OF, symbols=[sym], start=start, filters={"venue": "bybit", "interval": "4h"}).sort("event_ts")
    ls = lk.read_asof("ls_ratio", AS_OF, symbols=[sym], start=start, filters={"venue": "bybit", "period": "4h"}).sort("event_ts")
    out = {"f_ev": _ms(f["event_ts"]), "f_kn": _ms(f["known_ts"]), "f_rate": f["rate"].cast(pl.Float64).to_numpy()}
    out["oi_kn"], out["oi"] = _ms(oi["known_ts"]), oi["open_interest"].cast(pl.Float64).to_numpy()
    out["ls_kn"], out["ls"] = _ms(ls["known_ts"]), ls["buy_ratio"].cast(pl.Float64).to_numpy()
    return out


def r8_series(ev: np.ndarray, rate: np.ndarray) -> np.ndarray:
    """Rate per 8 hours: rate x 8 / gap-to-previous-settlement (h); the first settlement uses the next gap (8h if none)."""
    gap = np.diff(ev) / H
    iv = np.r_[gap[:1] if len(gap) else [8.0], gap]
    iv = np.where((iv > 0.5) & (iv <= 8.5), np.round(iv), 8.0)     # Bybit intervals: 1, 2, 4, 8 h; outages fall back to 8
    return rate * 8.0 / iv


def latest_known(kn: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Index of the last row with known_ts <= t (rows sorted by event_ts, known_ts monotone in practice), -1 if none."""
    km = np.maximum.accumulate(kn) if len(kn) else kn
    return np.searchsorted(km, t, side="right") - 1


def window_mean(ev: np.ndarray, kn: np.ndarray, x: np.ndarray, t: np.ndarray, hours: int) -> np.ndarray:
    """Mean of x over rows with event_ts in (t - hours, t] and known at t."""
    j = latest_known(kn, t)
    cs = np.r_[0.0, np.cumsum(x)]
    lo = np.searchsorted(ev, t - hours * H, side="right")
    hi = j + 1
    n = hi - lo
    ok = (j >= 0) & (n > 0)
    out = np.full(len(t), np.nan)
    out[ok] = (cs[hi[ok]] - cs[lo[ok]]) / n[ok]
    return out


def trailing_pct(t: np.ndarray, x: np.ndarray, days: int) -> np.ndarray:
    """pct_t = (count(prior window values < x_t) + 0.5 count(== x_t)) / n, window = values at closes in [t - days, t);
    NaN until the window spans days / 2 days of finite values. O(n log w) with a sorted list."""
    n = len(t)
    out = np.full(n, np.nan)
    win: list[float] = []
    q: list[tuple[int, float]] = []
    head = 0
    first_t = None
    for i in range(n):
        lo_t = t[i] - days * DAY
        while head < len(q) and q[head][0] < lo_t:
            v = q[head][1]
            del win[bisect.bisect_left(win, v)]
            head += 1
        xi = x[i]
        if np.isfinite(xi):
            if win and first_t is not None and (t[i] - max(first_t, lo_t)) >= days * DAY / 2:
                a = bisect.bisect_left(win, xi)
                b = bisect.bisect_right(win, xi)
                out[i] = (a + 0.5 * (b - a)) / len(win)
            if first_t is None:
                first_t = t[i]
            bisect.insort(win, xi)
            q.append((int(t[i]), float(xi)))
    return out


def trailing_z(t: np.ndarray, x: np.ndarray, days: int, min_days: int) -> np.ndarray:
    n = len(t)
    out = np.full(n, np.nan)
    ok = np.isfinite(x)
    xs = np.where(ok, x, 0.0)
    c1, c2, cn = np.r_[0.0, np.cumsum(xs)], np.r_[0.0, np.cumsum(xs * xs)], np.r_[0, np.cumsum(ok)]
    lo = np.searchsorted(t, t - days * DAY, side="left")
    hi = np.arange(n)
    m = cn[hi] - cn[lo]
    mu = (c1[hi] - c1[lo]) / np.maximum(m, 1)
    var = (c2[hi] - c2[lo]) / np.maximum(m, 1) - mu * mu
    sd = np.sqrt(np.maximum(var, 0))
    good = ok & (m >= min_days * 6) & (sd > 0)
    out[good] = (x[good] - mu[good]) / sd[good]
    return out


def features(sym: str, cms: np.ndarray, src: dict[str, np.ndarray] | None = None) -> pl.DataFrame:
    s = src or lake_series(sym)
    if src is None:
        FEAT.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({"ev": s["f_ev"], "kn": s["f_kn"], "rate": s["f_rate"]}).write_parquet(FEAT / f"{sym}_funding.parquet")
    ev, kn, rate = s["f_ev"], s["f_kn"], s["f_rate"]
    r8 = r8_series(ev, rate)
    j = latest_known(kn, cms)
    last = np.where(j >= 0, r8[np.maximum(j, 0)], np.nan)
    raw = np.where(j >= 0, rate[np.maximum(j, 0)], np.nan)
    stale = np.where(j >= 0, cms - ev[np.maximum(j, 0)] > 2 * DAY, True)     # no settlement in 2 days: no funding state
    last[stale], raw[stale] = np.nan, np.nan
    cols = {"close_ms": cms, "last": last, "raw_last": raw, "neg": np.where(np.isfinite(raw), raw < 0, False),
            "f24": window_mean(ev, kn, r8, cms, 24), "f72": window_mean(ev, kn, r8, cms, 72)}
    for sg in SIGNALS:
        for w in WINDOWS:
            cols[f"pct_{sg}_{w}"] = trailing_pct(cms, cols[sg], w)
    if len(s["oi"]):
        jo = latest_known(s["oi_kn"], cms)
        jp = latest_known(s["oi_kn"], cms - 24 * H)
        a = np.where(jo >= 0, s["oi"][np.maximum(jo, 0)], np.nan)
        b = np.where(jp >= 0, s["oi"][np.maximum(jp, 0)], np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.log(a) - np.log(b)
        d[(jo < 0) | (jp < 0) | ~np.isfinite(d)] = np.nan
        cols["dloi24"] = d
    else:
        cols["dloi24"] = np.full(len(cms), np.nan)
    if len(s["ls"]):
        jl = latest_known(s["ls_kn"], cms)
        lsv = np.where(jl >= 0, s["ls"][np.maximum(jl, 0)], np.nan)
        lsv[(jl >= 0) & (cms - s["ls_kn"][np.maximum(jl, 0)] > DAY)] = np.nan
        cols["ls"] = lsv
        cols["ls_z"] = trailing_z(cms, lsv, 90, 45)
    else:
        cols["ls"] = cols["ls_z"] = np.full(len(cms), np.nan)
    return pl.DataFrame(cols)


def prep_frame(sym: str) -> None:
    """tsmom_30d and zoo_ew signals + sigma4 on the same as-of as MODX stage 3b (reconciled to the MODX zoo frame)."""
    from ai_trader.agent import trend_sleeves as T
    from ai_trader.research.frame import market_frame
    from ai_trader.research.modx import data as D

    FRAMES.mkdir(parents=True, exist_ok=True)
    p = FRAMES / f"{sym}.parquet"
    if p.exists():
        return
    lk = D._narrow_lake()
    lk.con.execute("SET memory_limit = '250MB'")
    lk.con.execute("SET threads = 1")
    f4 = market_frame(sym, "4h", AS_OF, funding=False, oi=False, lake=lk)
    sg = T.signals_from_frame(sym, f4, AS_OF)
    pl.DataFrame({"close_ms": sg.close_ms.astype(np.int64), "close": sg.close, "s_zoo": sg.s["zoo_ew"], "s_tsm": sg.s["tsmom_30d"],
                  "sigma4": sg.sigma4}).write_parquet(p)


def build(sym: str) -> pl.DataFrame:
    FEAT.mkdir(parents=True, exist_ok=True)
    fr = pl.read_parquet(MODX / f"{sym}_frame.parquet")
    ft = features(sym, fr["close_ms"].to_numpy().astype(np.int64))
    ft.write_parquet(FEAT / f"{sym}.parquet")
    return ft


def main() -> None:
    for s in L20:
        build(s)
        prep_frame(s)
        print(s, "ok", flush=True)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        for s in sys.argv[1:]:
            build(s)
            prep_frame(s)
    else:
        main()
