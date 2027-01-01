"""BTCEQ data (frozen at the premise commit). Read-only.

FUTURES 1h (NQ_F primary, ES_F arm): discx.data.fut_raw (partial bars after the manifest's fetch time dropped) and
discx.data.fut_flags (TFSESSX's D-EXT1H-QA: 17:00 ET and off-grid bars out; every bar of a quarterly roll week, a defect date
or an NYSE early close out). A futures return at bar open t is ln(close_t / close_{t-1h}) when both bars are kept and exactly
one hour apart (it spans [t, t + 1 h)); the first bar after the daily halt has no return. Trade date = Globex trade date
(ET date of the bar open + 6 h); trade dates that are not NYSE days (tflong calendar) are out (no cash session).

CRYPTO 1h (BTCUSDT primary, ETHUSDT arm): vovrep.data.bn_bars (casclong/bn1h main file + refresh, filler runs removed); the
return at bar open t is ln(close_t / close_{t-1h}) for consecutive bars (same interval [t, t + 1 h)).

VOL STANDARDISATION: each return is divided by its own series' sd (ddof 1) of 1h returns opening in the 30 calendar days
before the trade date's start (T0 = 18:00 ET of the previous calendar day); >= 200 futures / >= 500 crypto returns required.

SESSIONS (ET hour of the bar open, by the exchange calendar with DST): cash = 10 .. 15 (bars wholly inside 09:30-16:00 ET);
glob = 18 .. 23 and 0 .. 8 (wholly inside 18:00-09:30 ET of the same trade date); 09:00 (straddles the open) and 16:00
(post-close Globex) are arms only. A trade day is usable when it has >= 3 cash and >= 3 glob pairs.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import polars as pl

from . import common as C


def _t0_ms(td: str) -> int:
    """18:00 ET on the calendar day before trade date td (the Globex session start), ms UTC."""
    from zoneinfo import ZoneInfo

    d = date.fromisoformat(td) - timedelta(days=1)
    return int(datetime(d.year, d.month, d.day, 18, 0, tzinfo=ZoneInfo("America/New_York")).timestamp() * 1000)


def fut_series(name: str = C.FUT) -> dict:
    """Kept futures bars with a 1h return: t, r, et_hour, td (trade date) and the QA counts."""
    from ai_trader.research.discx import data as DX

    if name in C.EXCLUDED:
        raise ValueError(name)
    d = DX.fut_raw(name)
    fl = DX.fut_flags(d)
    keep = ~fl["remove"]
    t = d["t"].to_numpy().astype(np.int64)[keep]
    c = d["close"].to_numpy().astype(float)[keep]
    r = np.full(len(t), np.nan)
    ok = np.r_[False, np.diff(t) == C.H1]
    idx = np.nonzero(ok)[0]
    r[idx] = np.log(c[idx] / c[idx - 1])
    qa = {k: int(np.asarray(fl[k]).sum()) for k in ("defect", "h17", "offgrid", "excl_date", "remove", "expiry", "early", "defect_date")}
    qa["raw"] = int(d.height)
    return {"t": t, "r": r, "et_hour": np.asarray(fl["et_hour"])[keep].astype(int), "td": np.asarray(fl["td"])[keep].astype(str), "qa": qa}


def crypto_series(sym: str = C.BTC) -> dict:
    from ai_trader.research.tfsessx import common as TS
    from ai_trader.research.vovrep import data as VD

    raw, info = VD.bn_bars(sym, screen=True)
    t = raw["ts"].to_numpy().astype(np.int64)
    c = raw["close"].to_numpy().astype(float)
    o = np.argsort(t)
    t, c = t[o], c[o]
    r = np.full(len(t), np.nan)
    ok = np.r_[False, np.diff(t) == C.H1]
    idx = np.nonzero(ok)[0]
    r[idx] = np.log(c[idx] / c[idx - 1])
    return {"t": t, "r": r, "td": TS.trade_date(t).astype(str), "info": info}


def trailing_sd(t: np.ndarray, r: np.ndarray, tds: list[str], min_n: int) -> dict:
    """{trade date: sd of finite r with t in [T0 - 30 d, T0)} (None when fewer than min_n)."""
    m = np.isfinite(r)
    tt, rr = t[m], r[m]
    cs, cs2 = np.r_[0.0, np.cumsum(rr)], np.r_[0.0, np.cumsum(rr * rr)]
    out = {}
    for td in tds:
        t0 = _t0_ms(td)
        a, b = np.searchsorted(tt, t0 - C.SIG_DAYS * C.DAY), np.searchsorted(tt, t0)
        n = b - a
        if n < min_n:
            out[td] = None
            continue
        s, s2 = cs[b] - cs[a], cs2[b] - cs2[a]
        out[td] = float(np.sqrt(max(s2 - s * s / n, 0.0) / (n - 1)))
    return out


def session_of(h: np.ndarray) -> np.ndarray:
    h = np.asarray(h, int)
    s = np.full(len(h), "other", dtype=object)
    s[np.isin(h, C.CASH_HOURS)] = "cash"
    s[np.isin(h, C.GLOB_HOURS)] = "glob"
    s[h == C.OPEN_BAR] = "open"
    s[h == C.POST_BAR] = "post"
    return s


def crypto_z_all(cs: dict) -> dict:
    """{t: BTC z} for every crypto hour with a return and a trailing sd (used to build the shifted null worlds)."""
    tds = sorted(set(cs["td"].tolist()))
    sd = trailing_sd(cs["t"], cs["r"], tds, C.SIG_MIN["crypto"])
    s = np.array([sd.get(x) or np.nan for x in cs["td"]], float)
    z = cs["r"] / s
    m = np.isfinite(z)
    return {"t": cs["t"][m], "z": z[m]}


def panel(fut: str = C.FUT, sym: str = C.BTC, fs: dict | None = None, cs: dict | None = None, segs: dict | None = None) -> dict:
    """Aligned hourly pairs on usable trade days of both segments: t, td, seg, hour, session, x (futures z), y (crypto z)."""
    from ai_trader.research.tflong import common as TC

    fs = fut_series(fut) if fs is None else fs
    cs = crypto_series(sym) if cs is None else cs
    cpos = {int(t): i for i, t in enumerate(cs["t"])}
    rows_i, rows_j = [], []
    for i, t in enumerate(fs["t"]):
        j = cpos.get(int(t))
        if j is not None and np.isfinite(fs["r"][i]) and np.isfinite(cs["r"][j]):
            rows_i.append(i)
            rows_j.append(j)
    ii, jj = np.array(rows_i, int), np.array(rows_j, int)
    td = fs["td"][ii]
    sg = segs if segs is not None else C.SEGS
    seg = np.array([next((k for k, (a, b) in sg.items() if a <= x < b), None) for x in td], dtype=object)
    nyse = np.array([TC.nyse_day(x) for x in td], bool)
    keep = nyse & (seg != None)  # noqa: E711
    ii, jj, td, seg = ii[keep], jj[keep], td[keep], seg[keep]
    tds = sorted(set(td.tolist()))
    sdf = trailing_sd(fs["t"], fs["r"], tds, C.SIG_MIN["fut"])
    sdc = trailing_sd(cs["t"], cs["r"], tds, C.SIG_MIN["crypto"])
    sf = np.array([sdf.get(x) or np.nan for x in td], float)
    sc = np.array([sdc.get(x) or np.nan for x in td], float)
    x, y = fs["r"][ii] / sf, cs["r"][jj] / sc
    hour = fs["et_hour"][ii]
    ses = session_of(hour)
    ok = np.isfinite(x) & np.isfinite(y)
    t, td, seg, hour, ses, x, y = fs["t"][ii][ok], td[ok], seg[ok], hour[ok], ses[ok], x[ok], y[ok]
    # usable days: >= MIN_PER_SESSION cash and glob pairs
    nc, ng = {}, {}
    for d, s in zip(td, ses, strict=True):
        if s == "cash":
            nc[d] = nc.get(d, 0) + 1
        elif s == "glob":
            ng[d] = ng.get(d, 0) + 1
    good = {d for d in set(td.tolist()) if nc.get(d, 0) >= C.MIN_PER_SESSION and ng.get(d, 0) >= C.MIN_PER_SESSION}
    u = np.array([d in good for d in td], bool)
    return {"t": t[u], "td": td[u], "seg": seg[u], "hour": hour[u], "session": ses[u], "x": x[u], "y": y[u],
            "n_pairs_all_days": int(ok.sum()), "n_days_dropped_few": int(len(set(td.tolist())) - len(good))}


def sub(P: dict, mask: np.ndarray) -> dict:
    return {k: (v[mask] if isinstance(v, np.ndarray) else v) for k, v in P.items()}


# ============================================================================ daily (CORR-L)
def cotx_close(name: str) -> dict:
    if name in C.EXCLUDED:
        raise ValueError(name)
    d = pl.read_parquet(C.COTX / f"{name}.parquet").select(pl.col("date").dt.strftime("%Y-%m-%d").alias("ds"), pl.col("close").cast(pl.Float64))
    d = d.filter(pl.col("close").is_finite() & (pl.col("close") > 0)).unique("ds", keep="last").sort("ds")
    return dict(zip(d["ds"].to_list(), d["close"].to_list(), strict=True))


def daily_z(a: str = "BTC_F", b: str = "ES_F", ca: dict | None = None, cb: dict | None = None) -> pl.DataFrame:
    """Common-day log returns of two daily close series (consecutive common rows) and their vol-standardised values
    (each over the sd of its previous CORR_SD_N returns on the common grid; all CORR_SD_N required)."""
    ca = cotx_close(a) if ca is None else ca
    cb = cotx_close(b) if cb is None else cb
    ds = sorted(set(ca) & set(cb))
    pa, pb = np.array([ca[d] for d in ds]), np.array([cb[d] for d in ds])
    ra, rb = np.r_[np.nan, np.diff(np.log(pa))], np.r_[np.nan, np.diff(np.log(pb))]
    n = len(ds)
    za, zb = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(C.CORR_SD_N + 1, n):
        wa, wb = ra[i - C.CORR_SD_N:i], rb[i - C.CORR_SD_N:i]
        if np.isfinite(wa).all() and np.isfinite(wb).all():
            za[i] = ra[i] / np.std(wa, ddof=1)
            zb[i] = rb[i] / np.std(wb, ddof=1)
    return pl.DataFrame({"ds": ds, "ra": ra, "rb": rb, "za": za, "zb": zb}).filter(pl.col("za").is_finite() & pl.col("zb").is_finite())
