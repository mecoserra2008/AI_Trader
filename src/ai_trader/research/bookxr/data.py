"""BOOKXR data access (read-only inputs; derived caches go to data/research/bookxr/).

Spec A adapter (PS-1 proxy rule (b), the ideation's 'small adapter'): WS16 spec A (trend_spec zoo_ew, Spec('zoo_ew'): theta 0.30,
4 sigma stop, pegged entries, rule exits) applied exactly as compare_build.spec_symbol does, but on the lake's Binance ETHUSDT
SPOT 1h bars through stress.load_ctx(venue='binance') (4h bars = complete groups of four 1h bars, stress._agg_frame; no funding,
so r_net carries no funding term; the spec's maker / taker cost model is unchanged). The daily stream is the trades' daily
mark-to-market R (port_study.mtm at 00:00 UTC 1h closes), as CMP / BOOKX build WS16|spec_a|<coin>.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import common as C

EPOCH = pd.Timestamp("1970-01-01")


def i2d(i) -> pd.Timestamp:
    return EPOCH + pd.Timedelta(days=int(i))


def calendar(s: pd.Series, first=None, last=None) -> pd.Series:
    """BOOKX convention: one calendar-day grid; inside the span days without a booking are 0."""
    s = s.sort_index()
    first = s.index[0] if first is None else first
    last = s.index[-1] if last is None else last
    return s.reindex(pd.date_range(first, last, freq="D")).fillna(0.0)


def vol_scaled(s: pd.Series) -> pd.Series:
    """BOOK_V1's stream scaling: bookx.book.vol_scale (10 % annual target, trailing 90 d std lagged one day, floors)."""
    from ai_trader.research.bookx import book as B

    W = s.to_frame("x")
    return B.vol_scale(W, pd.Series({"x": "daily"}))["x"]


# ---------------------------------------------------------------------------------------------------- spec A
def spec_a_symbol(sym: str, venue: str, as_of) -> dict:
    """Spec A trades for one symbol on one venue: the 4h zoo_ew signal, the daily MTM net R (calendar from the first entry day)
    and trade counts. A copy of compare_build.spec_symbol's spec_a branch with load_ctx(venue=...)."""
    import polars as pl

    from ai_trader.research import port_study as P
    from ai_trader.research import stress as S
    from ai_trader.research import trend_spec as TS

    P._cap_duckdb()
    ctx = S.load_ctx(sym, as_of, venue=venue, need_rb=False)
    if ctx is None:
        return {"skip": True}
    zs = TS.zoo_signals(ctx.f4)
    sig = TS.ensembles(zs, ctx.f4, None)["zoo_ew"]
    bars = TS.make_bars(ctx.f4, ctx.f1, ctx.path, None)
    f1 = ctx.f1.filter((pl.col("close_ts").dt.hour() == 0) & (pl.col("close_ts").dt.minute() == 0))
    mid_ms, mid_px = S._ms(f1["close_ts"]), f1["close"].to_numpy().astype(float)
    tr = S._norm(S.annotate(TS.walk(sig, bars, TS.Spec("zoo_ew")), ctx, "spec_a", "base"))
    sig_df = pd.DataFrame({"close_ts": pd.to_datetime(S._ms(ctx.f4["close_ts"]), unit="ms"), "sig": np.asarray(sig, float)})
    if tr.height == 0:
        return {"skip": False, "sig": sig_df, "daily": pd.Series(dtype=float), "n_trades": 0}
    rn = S.r_net(tr)
    dn, vn = P.mtm(tr, rn, mid_ms, mid_px)
    s = pd.Series(vn).groupby(np.asarray(dn)).sum()
    first = int(S._ms(tr["entry_ts"]).min() // 86_400_000)
    s = s.reindex(pd.RangeIndex(first, int(s.index.max()) + 1)).fillna(0.0)
    s.index = [i2d(i) for i in s.index]
    ent = pd.to_datetime(S._ms(tr["entry_ts"]), unit="ms")
    return {"skip": False, "sig": sig_df, "daily": s, "n_trades": int(tr.height), "first_entry": str(ent.min()), "last_exit": str(pd.to_datetime(S._ms(tr["exit_ts"]), unit="ms").max()),
            "trades_per_year": {int(k): int(v) for k, v in pd.Series(ent.year).value_counts().sort_index().items()}, "mean_r": float(np.mean(rn)),
            "f1_first": str(ctx.f1["event_ts"].min()), "f1_last": str(ctx.f1["event_ts"].max()), "f1_rows": int(ctx.f1.height)}


def eth_spot(refresh: bool = False) -> dict:
    """Spec A on Binance ETHUSDT spot (cached in data/research/bookxr/)."""
    import json

    pd_, ps_, pm_ = C.OUT / "eth_spot_daily.parquet", C.OUT / "eth_spot_sig.parquet", C.OUT / "eth_spot_meta.json"
    if not refresh and pd_.exists() and ps_.exists() and pm_.exists():
        return {"daily": pd.read_parquet(pd_)["r"], "sig": pd.read_parquet(ps_), **json.loads(pm_.read_text(encoding="utf-8"))}
    o = spec_a_symbol("ETHUSDT", "binance", C.SPOT_AS_OF)
    o["daily"].to_frame("r").to_parquet(C.guard(pd_))
    o["sig"].to_parquet(C.guard(ps_))
    meta = {k: v for k, v in o.items() if k not in ("daily", "sig")}
    C.save("eth_spot_meta.json", meta)
    return o


def eth_perp_sig(refresh: bool = False) -> pd.DataFrame:
    """The Bybit ETHUSDT perp spec A signal (lake, CMP's AS_OF), for the proxy check only."""
    p = C.OUT / "eth_perp_sig.parquet"
    if not refresh and p.exists():
        return pd.read_parquet(p)
    o = spec_a_symbol("ETHUSDT", "bybit", C.SPOT_AS_OF)
    o["sig"].to_parquet(C.guard(p))
    o["daily"].to_frame("r").to_parquet(C.guard(C.OUT / "eth_perp_daily_rebuilt.parquet"))
    return o["sig"]


def eth_perp_daily() -> pd.Series:
    """WS16|spec_a|ETHUSDT as BOOKX builds it from the CMP cache (compare_cache/specs/ETHUSDT.parquet, spec_a, daily MTM R)."""
    d = pd.read_parquet(C.R / "compare_cache" / "specs" / "ETHUSDT.parquet")
    d = d[d.spec == "spec_a"]
    s = d.groupby("day")["r"].sum()
    first = int(d["first_day"].min())
    s = s.reindex(pd.RangeIndex(first, int(s.index.max()) + 1)).fillna(0.0)
    s.index = [i2d(i) for i in s.index]
    return s


def v11() -> pd.Series:
    """TRENDSR|FUT|V11_trendonly (trendsr daily_futures, net return on NAV), on the calendar grid (zero-filled in its span)."""
    f = pd.read_parquet(C.R / "trendsr" / "daily_futures.parquet")["V11_trendonly"].dropna()
    return calendar(f)


def btc_close() -> pd.Series:
    d = pd.read_parquet(C.R / "cotx" / "raw" / "BTC-USD.parquet")
    return pd.Series(d["close"].to_numpy(float), index=pd.DatetimeIndex(d["date"]).normalize()).sort_index()


def btc_ewmac_daily() -> pd.Series:
    """Descriptive arm (not WS16): an EWMAC sign ensemble (16/64, 32/128, 64/256) on BTC-USD daily closes, decided at the close of
    t, earning the t+1 close-to-close return divided by the EWM(32) daily sd known at t, 10 bp per unit of position change."""
    c = btc_close()
    r = c.pct_change()
    pos = sum(np.sign(c.ewm(span=f, adjust=False).mean() - c.ewm(span=s, adjust=False).mean()) for f, s in ((16, 64), (32, 128), (64, 256))) / 3.0
    sd = r.ewm(span=32, min_periods=32).std()
    w = (pos / sd).where(sd > 0)
    w = w / w.abs().rolling(365, min_periods=60).mean()
    out = w.shift(1) * r - 0.001 * w.diff().abs().shift(1)
    return calendar(out.dropna())


def vix() -> pd.Series:
    v = pd.read_parquet(C.ROOT / "data" / "raw" / "ext" / "IDX_VIX_1d.parquet")
    s = pd.Series(v["close"].to_numpy(float), index=pd.DatetimeIndex(v["ts"].dt.tz_convert(None).dt.normalize()))
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s.reindex(pd.date_range("1990-01-01", "2026-12-31", freq="D")).ffill()


def book_daily() -> pd.DataFrame:
    return pd.read_parquet(C.R / "bookv1" / "book_daily_v1c.parquet")


def index_close(name: str) -> pd.Series:
    """Daily closes (opens are not used: the S&P / NDX opens are stale before 2013). SPX / NDX from data/raw/ext, DX from
    cotx/raw DX-Y.NYB (1971 ..). Rows with a non-positive or missing close are dropped; duplicates keep the last."""
    if name in ("SPX", "NDX"):
        d = pd.read_parquet(C.ROOT / "data" / "raw" / "ext" / f"IDX_{name}_1d.parquet")
        s = pd.Series(d["close"].to_numpy(float), index=pd.DatetimeIndex(d["ts"].dt.tz_convert(None).dt.normalize()))
    elif name == "DX":
        d = pd.read_parquet(C.R / "cotx" / "raw" / "DX-Y.NYB.parquet")
        s = pd.Series(d["close"].to_numpy(float), index=pd.DatetimeIndex(d["date"]).normalize())
    else:
        raise KeyError(name)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s[np.isfinite(s) & (s > 0)]
