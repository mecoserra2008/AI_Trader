"""RELFUT daily panels (frozen at the premise commit). Read-only inputs, see common.

Per instrument (a cotx/raw file: a futures continuous front month or an ETF), registered validity:
  * rows on NYSE trading days only (tflong.common.nyse_day, 2000-2027 calendar; CME-only sessions such as Good Friday have no
    row in these files anyway; the three non-NYSE rows 2023-11-23, 2025-01-09, 2025-07-04 are dropped);
  * a row is invalid iff its close is not finite or <= 0, or it repeats the previous row's open, high, low and close (volume is
    NOT used: the files carry volume 0 on rows with real prices, e.g. 2025-06-05 and 2025-06-18 in every futures file, and on the
    expiring rates contract in its delivery month; premise amendment before registration);
  * 'strict' QA (an arm): rows with volume <= 0 or flat OHLC (open = high = low = close) are invalid as well;
  * the file's last row is invalid (an intraday snapshot: 2026-12-22 in every futures file fetched 2026-12-22);
  * r_t = ln(C_t / C_prev) over consecutive valid rows, a valid return iff the previous valid row is the previous NYSE trading
    day (a return never spans a missing or invalid session);
  * sigma_{t-1}: EWMA of r^2 (span 60, lam 59 / 61) over the valid returns strictly before t, started at the mean of the first 20
    valid r^2, usable from the 61st valid return on; z_t = r_t / sigma_{t-1} (known at the previous close).
The day value of a valid day is z^2 (registered), r^2 (raw arm) or the next NYSE day's z^2 (day-after arm). Early-close days can be
event days (as in FOMCX) but never baseline days.
Roll arm: the dates cotx_data.clean_returns flags roll_conf (|r| > 4 sigma and |r - r_proxy| > 3 sigma) are dropped as event and
baseline days. The registered primary keeps them (the ideation: 'the premise lists them and an arm drops them').
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl

from . import common as C


def _nyse_day(ds: str) -> bool:
    from ai_trader.research.tflong import common as LC

    return LC.nyse_day(ds)


def _early() -> frozenset:
    from ai_trader.research.tflong import common as LC

    return frozenset(LC.EARLY)


def prev_nyse(ds: str, nyse_day=_nyse_day) -> str:
    d = date.fromisoformat(ds) - timedelta(days=1)
    while not nyse_day(d.isoformat()):
        d -= timedelta(days=1)
    return d.isoformat()


def next_nyse(ds: str, nyse_day=_nyse_day) -> str:
    d = date.fromisoformat(ds) + timedelta(days=1)
    while not nyse_day(d.isoformat()):
        d += timedelta(days=1)
    return d.isoformat()


def day_table(ds: list[str], o, h, lo, c, v, nyse_day=_nyse_day, drop_last: bool = True, strict: bool = False) -> dict[str, tuple[float, float]]:
    """Pure function (unit-tested): {ds: (r, sigma_prev)} for valid returns with a usable trailing sigma (see module doc)."""
    o, h, lo, c, v = (np.asarray(x, float) for x in (o, h, lo, c, v))
    order = np.argsort(np.asarray(ds, dtype=object), kind="stable")
    ds = [ds[i] for i in order]
    o, h, lo, c, v = o[order], h[order], lo[order], c[order], v[order]
    n = len(ds)
    keep = np.array([nyse_day(x) for x in ds], bool)
    if drop_last and n:
        keep[n - 1] = False
    keep &= np.isfinite(c) & (c > 0)
    if strict:
        keep &= np.isfinite(v) & (v > 0) & ~((o == h) & (h == lo) & (lo == c))
    rep = np.zeros(n, bool)
    rep[1:] = (o[1:] == o[:-1]) & (h[1:] == h[:-1]) & (lo[1:] == lo[:-1]) & (c[1:] == c[:-1])
    keep &= ~rep
    idx = np.where(keep)[0]
    rets: list[tuple[str, float]] = []
    for a, b in zip(idx[:-1], idx[1:], strict=True):
        if prev_nyse(ds[b], nyse_day) == ds[a]:
            rets.append((ds[b], float(np.log(c[b] / c[a]))))
    out: dict[str, tuple[float, float]] = {}
    if len(rets) <= C.EWMA_INIT:
        return out
    var = float(np.mean([r * r for _, r in rets[:C.EWMA_INIT]]))
    for k, (d, r) in enumerate(rets):
        if k >= C.EWMA_WARM:
            out[d] = (r, float(np.sqrt(var)))
        var = C.EWMA_LAM * var + (1.0 - C.EWMA_LAM) * r * r
    return out


def read_file(sym: str) -> pl.DataFrame:
    p = C.check_read(C.COTX / f"{sym}.parquet")
    d = pl.read_parquet(p).with_columns(pl.col("date").dt.date().cast(pl.Utf8).alias("ds"))
    return d.sort("ds").unique("ds", keep="last").sort("ds")


def table(sym: str, strict: bool = False) -> dict[str, tuple[float, float]]:
    d = read_file(sym)
    return day_table(d["ds"].to_list(), d["open"].to_numpy(), d["high"].to_numpy(), d["low"].to_numpy(), d["close"].to_numpy(),
                     d["volume"].to_numpy().astype(float), strict=strict)


def values(tab: dict[str, tuple[float, float]], value: str = "z2") -> dict[str, float]:
    """Day values: 'z2' (registered) = (r / sigma_prev)^2; 'raw' = r^2; 'next' = the next NYSE day's z^2 (day-after arm)."""
    if value == "z2":
        return {k: (r / s) ** 2 for k, (r, s) in tab.items() if s > 0}
    if value == "raw":
        return {k: r * r for k, (r, _s) in tab.items()}
    if value == "next":
        z = values(tab, "z2")
        return {k: z[nx] for k in z if (nx := next_nyse(k)) in z}
    raise ValueError(value)


def roll_dates(sym: str) -> set[str]:
    """cotx_data.clean_returns roll_conf dates of a futures symbol (arm only)."""
    from ai_trader.research import cotx_data as CD

    if sym not in C.TICKER:
        return set()
    d = CD.clean_returns(C.TICKER[sym])
    return {t.date().isoformat() for t, f in zip(d.index, d["roll_conf"].to_numpy(), strict=True) if bool(f)}


def qa(sym: str) -> dict:
    """Counts behind the validity rule (no event-day value)."""
    d = read_file(sym)
    ds = d["ds"].to_list()
    o, h, lo, c, v = (d[k].to_numpy().astype(float) for k in ("open", "high", "low", "close", "volume"))
    rep = np.r_[False, (o[1:] == o[:-1]) & (h[1:] == h[:-1]) & (lo[1:] == lo[:-1]) & (c[1:] == c[:-1])]
    nyse = np.array([_nyse_day(x) for x in ds])
    since = np.array([x >= "2016-01-01" for x in ds])
    tab = table(sym)
    return {"rows": len(ds), "first": ds[0], "last": ds[-1], "last_volume": float(v[-1]),
            "since_2016": {"rows": int(since.sum()), "non_nyse_rows": [x for x, n, s in zip(ds, nyse, since, strict=True) if s and not n],
                           "volume_le_0": int(((v <= 0) & since).sum()), "repeat_rows": int((rep & since).sum()),
                           "flat_ohlc": int((((o == h) & (h == lo) & (lo == c)) & since).sum()),
                           "close_outside_range": int((((c > h * (1 + 1e-9)) | (c < lo * (1 - 1e-9))) & since).sum())},
            "valid_days_with_sigma": len(tab), "valid_days_since_2016": sum(1 for k in tab if k >= "2016-01-01"),
            "first_valid": min(tab) if tab else None, "last_valid": max(tab) if tab else None,
            "valid_days_since_2016_strict": sum(1 for k in table(sym, strict=True) if k >= "2016-01-01")}
