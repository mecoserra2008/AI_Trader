"""USHOL data builders (frozen at the premise commit).

Holidays. A NYSE holiday is a weekday (Mon-Fri) inside QQQ's row range without a QQQ row (data/research/cotx/raw/QQQ.parquet,
sha256 1283d21a...; last row 2026-12-21). hand_holidays is the rule-based list of NYSE full closures (New Year with the
Sunday -> Monday rule and no Friday observance for a Saturday New Year, MLK, Presidents, Good Friday, Memorial, Juneteenth from
2022, Independence and Christmas with Saturday -> Friday / Sunday -> Monday, Labor, Thanksgiving, and the special closures
2018-12-05 and 2025-01-09); the premise compares the two.
Release calendar. data/research/news/events/events.parquet (sha256 6133404f...): FOMC (scheduled and unscheduled) from 2017-02,
CPI and NFP from 2020-01, as UTC dates of the scheduled release.
Matched days (registered rule fixed at the premise): same weekday at weeks -4 .. -1, +1 .. +4; a candidate m is dropped if m is
a NYSE holiday or any release (FOMC / CPI / NFP) falls within EXCL_DAYS calendar days of m ('literal'); the FOMCX frozen rule
(drop m if an FOMC statement is within 3 days or m itself is a holiday / CPI / NFP day) is 'frozen'.
BTC / ETH RV24. DESKXR's frozen deskxr.data.bn_bars_frame (bn1h main + refresh, READAUD filler rule, price sanity) and
signat.data.next24 at 00:00 UTC closes: the sum of the 24 squared 1h log returns of the UTC day starting at the origin on a
gap-free grid (modelrisk.sig.origins_1h's rv24 without its sigma warm-up).
BTC-USD daily. |ln(close_d / close_{d-1})| on consecutive UTC dates (yfinance BTC-USD); zero returns dropped (counted).
Sigma panel. SIGHAR's bn_panel.parquet (SIGNAT's bn1h coins; 00:00 UTC origins after the house 1,000-row warm-up, sigma_1h =
house robust_bc sigma_risk_next, rv24 the UTC day's realised variance).
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.ushol import common as C


def _easter(y: int) -> date:
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month = (h + l_ - 7 * m + 114) // 31
    day = (h + l_ - 7 * m + 114) % 31 + 1
    return date(y, month, day)


def _nth_weekday(y: int, mo: int, wd: int, n: int) -> date:
    d = date(y, mo, 1)
    d += timedelta(days=(wd - d.weekday()) % 7)
    return d + timedelta(days=7 * (n - 1))


def _last_weekday(y: int, mo: int, wd: int) -> date:
    d = date(y + (mo == 12), mo % 12 + 1, 1) - timedelta(days=1)
    return d - timedelta(days=(d.weekday() - wd) % 7)


def _observed(d: date) -> date:
    return d - timedelta(days=1) if d.weekday() == 5 else d + timedelta(days=1) if d.weekday() == 6 else d


def hand_holidays(y0: int, y1: int) -> dict[date, str]:
    out: dict[date, str] = {}
    for y in range(y0, y1 + 1):
        ny = date(y, 1, 1)
        if ny.weekday() == 6:
            out[date(y, 1, 2)] = "new_year"
        elif ny.weekday() < 5:
            out[ny] = "new_year"
        out[_nth_weekday(y, 1, 0, 3)] = "mlk"
        out[_nth_weekday(y, 2, 0, 3)] = "presidents"
        out[_easter(y) - timedelta(days=2)] = "good_friday"
        out[_last_weekday(y, 5, 0)] = "memorial"
        if y >= 2022:
            out[_observed(date(y, 6, 19))] = "juneteenth"
        out[_observed(date(y, 7, 4))] = "independence"
        out[_nth_weekday(y, 9, 0, 1)] = "labor"
        out[_nth_weekday(y, 11, 3, 4)] = "thanksgiving"
        out[_observed(date(y, 12, 25))] = "christmas"
    for d, n in ((date(2018, 12, 5), "mourning_bush"), (date(2025, 1, 9), "mourning_carter")):
        if y0 <= d.year <= y1:
            out[d] = n
    return dict(sorted(out.items()))


def qqq_dates() -> list[date]:
    q = pl.read_parquet(C.QQQ, columns=["date"])
    return sorted({x.date() if isinstance(x, datetime) else x for x in q["date"].to_list()})


def gap_holidays(start: date, end: date | None = None) -> list[date]:
    """Weekdays in [start, min(end, QQQ's last row)] without a QQQ row."""
    q = qqq_dates()
    have = set(q)
    last = min(end, q[-1]) if end else q[-1]
    out, d = [], start
    while d <= last:
        if d.weekday() < 5 and d not in have:
            out.append(d)
        d += timedelta(days=1)
    return out


def calendar() -> dict[str, set]:
    e = pl.read_parquet(C.EVENTS, columns=["kind", "scheduled_ts"])
    out = {"fomc": set(), "cpi": set(), "nfp": set()}
    for k, t in zip(e["kind"].to_list(), e["scheduled_ts"].to_list(), strict=True):
        kk = "fomc" if k in ("fomc", "fomc_unscheduled") else k
        if kk in out:
            out[kk].add(t.astimezone(UTC).date())
    return out


def matched(D: date, hol: set, cal: dict, rule: str = "literal") -> list[date]:
    rel = cal["fomc"] | cal["cpi"] | cal["nfp"]
    out = []
    for k in C.MATCH_WEEKS:
        m = D + timedelta(days=7 * k)
        if m in hol:
            continue
        if rule == "literal":
            near = any(abs((m - x).days) <= C.EXCL_DAYS for x in hol | rel)
        elif rule == "frozen":
            near = any(abs((m - x).days) <= C.EXCL_DAYS for x in cal["fomc"]) or m in cal["cpi"] or m in cal["nfp"]
        else:
            raise ValueError(rule)
        if not near:
            out.append(m)
    return out


def rv_daily(sym: str) -> tuple[dict[date, float], dict]:
    from ai_trader.research.deskxr import data as DXD
    from ai_trader.research.signat import data as GD

    f, info = DXD.bn_bars_frame(sym)
    ts = f["close_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    rv, _ = GD.next24(ts, f["ret"].to_numpy().astype(float))
    out = {}
    for t, v in zip(ts, rv, strict=True):
        if t % C.DAY == 0 and np.isfinite(v) and v > 0:
            out[datetime.fromtimestamp(int(t) / 1000, UTC).date()] = float(v)
    return out, {k: info.get(k) for k in ("rows", "removed", "burn_in", "refresh")}


def btcusd_abs() -> tuple[dict[date, float], int]:
    x = pl.read_parquet(C.BTCUSD, columns=["date", "close"]).sort("date")
    ds = [d.date() if isinstance(d, datetime) else d for d in x["date"].to_list()]
    c = x["close"].to_numpy().astype(float)
    out, zeros = {}, 0
    for i in range(1, len(ds)):
        if (ds[i] - ds[i - 1]).days == 1 and c[i] > 0 and c[i - 1] > 0:
            r = abs(float(np.log(c[i] / c[i - 1])))
            if r > 0:
                out[ds[i]] = r
            else:
                zeros += 1
    return out, zeros


def sigma_panel(with_rv: bool) -> pl.DataFrame:
    cols = ["symbol", "ts", "sigma_1h"] + (["rv24"] if with_rv else [])
    p = pl.read_parquet(C.BN_PANEL, columns=cols).sort("symbol", "ts")
    p = p.with_columns(pl.col("ts").cum_count().over("symbol").alias("k"),
                       pl.from_epoch("ts", time_unit="ms").dt.date().alias("date"))
    return p.filter(pl.col("sigma_1h").is_finite() & (pl.col("sigma_1h") > 0))
