"""HOLMM data builders (frozen at the premise commit).

bn_day      per UTC day d of one bn1h coin (casclong/bn1h main + refresh bars after its last bar, bars opening before
            vovrep BN_END, screened by stresscorr.data.valid_bars exactly as vovrep.data.bn_bars): the number of valid bars
            opening in [d, d+1), QV24 = their summed quote volume and N24 = their summed trade count (both only when all 24
            are present), and rv_own = the sum of the 24 squared 1h log close-to-close returns of those bars (each return
            needs the previous hour's valid bar; the first uses d-1 23:00).
series      {date: value} for the registered ratio v = RV24 / QV24 (RV24 = USHOL's frozen ushol.data.rv_daily: DESKXR's bn1h
            frame, SIGNAT's next24 at 00:00 UTC closes) and for the arms (RV24 / N24, RV24 alone, QV24 alone).
basket_x    the alt-basket arm: per coin (DESKXR's primary bn1h coins minus BTC / ETH) x_c(d) = ln v_c(d) - mean ln v_c(matched)
            with v_c = rv_own / QV24, averaged over the coins holding an x on d (>= BASKET_MIN coins).
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import polars as pl

from . import common as C

H1 = 3_600_000
DAY = 86_400_000


def _read(p) -> pl.DataFrame:
    return (pl.read_parquet(p, columns=["ts", "open", "high", "low", "close", "qv", "n"]).sort("ts").unique("ts", keep="last").sort("ts"))


def bn_raw(sym: str) -> pl.DataFrame:
    """vovrep.data.bn_bars(sym, screen=True) with the trade count kept (same main / refresh / BN_END / screen rules)."""
    from ai_trader.research.stresscorr import common as SC
    from ai_trader.research.stresscorr.data import valid_bars
    from ai_trader.research.vovrep import common as VC

    m = _read(SC.BN1H / f"{sym}.parquet")
    rp = SC.BN1H_REF / f"{sym}.parquet"
    if rp.exists():
        r = _read(rp)
        last = int(m["ts"].max()) if m.height else -1
        m = pl.concat([m, r.filter(pl.col("ts") > last)]).sort("ts")
    m = m.filter(pl.col("ts") < VC.BN_END)
    if m.height:
        m = m.filter(pl.Series(valid_bars(m)))
    return m


def bn_day(sym: str) -> dict:
    """{date: {"nb", "qv", "n", "rv_own"}} (qv / n / rv_own None unless all 24 bars are valid)."""
    b = bn_raw(sym)
    if b.height == 0:
        return {}
    ts = b["ts"].to_numpy().astype(np.int64)
    c = b["close"].to_numpy().astype(float)
    qv = b["qv"].fill_null(np.nan).to_numpy().astype(float)
    nn = b["n"].cast(pl.Float64).fill_null(np.nan).to_numpy().astype(float)
    r = np.full(len(ts), np.nan)
    ok = np.r_[False, (np.diff(ts) == H1)]
    r[ok] = np.log(c[1:][ok[1:]] / c[:-1][ok[1:]])
    day = ts // DAY
    out = {}
    starts = np.r_[0, np.flatnonzero(np.diff(day)) + 1]
    ends = np.r_[starts[1:], len(ts)]
    for a, e in zip(starts, ends, strict=True):
        d = datetime.fromtimestamp(int(day[a]) * DAY / 1000, UTC).date()
        nb = int(e - a)
        full = nb == 24 and bool(np.all(np.isfinite(qv[a:e]))) and bool(np.all(np.isfinite(nn[a:e])))
        rr = r[a:e]
        out[d] = {"nb": nb, "qv": float(qv[a:e].sum()) if full else None, "n": float(nn[a:e].sum()) if full else None,
                  "rv_own": float(np.sum(rr * rr)) if nb == 24 and bool(np.all(np.isfinite(rr))) else None}
    return out


def series(sym: str = "BTCUSDT") -> dict:
    """{name: {date: value}}: ratio (RV24 / QV24, registered), per_trade (RV24 / N24), rv (RV24), qv (QV24), n (N24)."""
    from ai_trader.research.ushol import data as UD

    rv, _ = UD.rv_daily(sym)
    bd = bn_day(sym)
    out = {"ratio": {}, "per_trade": {}, "rv": {}, "qv": {}, "n": {}}
    for d, v in rv.items():
        x = bd.get(d)
        if not x or not C.finite(x["qv"]) or x["qv"] <= 0:
            continue
        out["ratio"][d] = v / x["qv"]
        out["rv"][d] = v
        out["qv"][d] = x["qv"]
        if C.finite(x["n"]) and x["n"] > 0:
            out["per_trade"][d] = v / x["n"]
            out["n"][d] = x["n"]
    return out


def basket_coins() -> list[str]:
    from ai_trader.research.deskxr import data as DXD

    return [s for s in DXD.bn_coins(primary=True) if s not in ("BTCUSDT", "ETHUSDT")]


def basket_x(days: list[date], hol: set, cal: dict, coins: list[str] | None = None) -> tuple[dict, dict]:
    """{date: mean over coins of x_c(date)} for the given weekdays (>= BASKET_MIN coins), and {date: n_coins}."""
    from ai_trader.research.holopt import stats as HS

    acc: dict = {}
    for sym in coins if coins is not None else basket_coins():
        bd = bn_day(sym)
        v = {d: x["rv_own"] / x["qv"] for d, x in bd.items() if C.finite(x["rv_own"]) and x["rv_own"] > 0 and C.finite(x["qv"]) and x["qv"] > 0}
        if len(v) < 60:
            continue
        for e in HS.diffs([d for d in days if d in v], v, hol, cal):
            acc.setdefault(e["date"], []).append(e["x"])
    xs = {d: float(np.mean(a)) for d, a in acc.items() if len(a) >= C.BASKET_MIN}
    return xs, {d: len(a) for d, a in acc.items()}


def weekdays(start: date, end: date) -> list[date]:
    from datetime import timedelta

    out, d = [], start
    while d < end:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out
