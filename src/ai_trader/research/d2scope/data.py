"""D2SCOPE data (frozen at the premise commit). Read-only.

BINANCE 1h (REP-D2FOMC-BN1H): every bn1h symbol of xregcry.data.bn_symbols (pegged tokens and SPYUSDT out) through
vovrep.data.bn_bars (main + refresh, bars opening before 2026-12-28, filler runs of >= 3 h and non-positive closes removed);
r = ln(C / O) of the bar. Per ET date d and ET hour h in (14, 15, 16) the bar opening at h:00 ET on d (UTC ms by
relgap.common.et_ms, DST-correct: 18 / 19 / 20 UTC in EDT, 19 / 20 / 21 UTC in EST) is kept as r^2 (NaN when absent). The
FOMC statement is at 14:00 ET, so the 14:00 bar holds 0 .. +60 min (RELGAP's arm, seen), the 15:00 bar +60 .. +120 (the
target) and the 16:00 bar +120 .. +180 (placebo arm: the press conference is over).

mask_days / mask_hours (the premise) replace every finite value at those ET dates and ET hours by the sentinel -1 (validity
kept, value never read), so no FOMC-day 15:00 / 16:00 value is read before registration.

DERIBIT 1h (PH-D2-NFP-2020): lake bars venue deribit, freq 1h, BTC-PERPETUAL and ETH-PERPETUAL, rows known before
2026-12-30 00:00 UTC, one row per open (last kept); r = ln(C / O). Per ET date of 2020 the bar holding 08:30 ET (opening 12:00
UTC in EDT, 13:00 UTC in EST); mask_days blanks NFP and CPI dates in the premise.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from . import common as C

BN_D0 = "2020-08-01"                            # first ET date of the crypto day grid (as RELGAP)
BN_D1 = "2026-12-28"


def day_grid(d0: str = BN_D0, d1: str = BN_D1) -> list[str]:
    a, b = date.fromisoformat(d0), date.fromisoformat(d1)
    return [(a + timedelta(days=i)).isoformat() for i in range((b - a).days)]


def bn_symbols() -> list[str]:
    from ai_trader.research.xregcry.data import bn_symbols as _b

    return [s for s in _b() if s not in C.EXCLUDED]


def et_hour_ms(days: list[str], h: int, mi: int = 0) -> np.ndarray:
    return np.array([C.et_ms(d, h, mi) for d in days], np.int64)


def bn_coin(sym: str, days: list[str], hour_ms: dict[int, np.ndarray], mask_days: set[str] | None = None,
            mask_hours: tuple[int, ...] = ()) -> dict | None:
    """One read per coin: r^2 of the bar opening at each ET hour of hour_ms on every ET date (NaN when absent / invalid), the
    first bar's ms and the count of valid bars per segment of C.SEGS."""
    from ai_trader.research.vovrep.data import bn_bars

    df, info = bn_bars(sym, screen=True)
    if df.height == 0:
        return None
    t = df["ts"].to_numpy().astype(np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.log(df["close"].to_numpy().astype(float) / df["open"].to_numpy().astype(float)) ** 2
    order = np.argsort(t)
    t, r2 = t[order], r2[order]
    blank = np.array([bool(mask_days) and d in mask_days for d in days])
    X = {}
    for h, tm in hour_ms.items():
        i = np.searchsorted(t, tm)
        ic = np.minimum(i, len(t) - 1)
        hit = (i < len(t)) & (t[ic] == tm)
        v = np.where(hit, r2[ic], np.nan)
        v = np.where(np.isfinite(v), v, np.nan)
        if h in mask_hours:
            v = np.where(blank & np.isfinite(v), -1.0, v)
        X[h] = v
    nseg = {s: int(((t >= a) & (t < b)).sum()) for s, (a, b) in C.SEGS.items()}
    return {"sym": sym, "X": X, "first_ms": int(t[0]), "nseg": nseg, "removed": info.get("removed", 0)}


def bn_panel(symbols: list[str] | None = None, mask_days: set[str] | None = None, mask_hours: tuple[int, ...] = (),
             hours: tuple[int, ...] = C.ET_BARS) -> dict:
    """All coins: X[h] (n_days x n_coins) for ET hours h, first_ms, nseg per coin."""
    days = day_grid()
    hour_ms = {h: et_hour_ms(days, h) for h in hours}
    syms = symbols if symbols is not None else bn_symbols()
    cols, first, nseg, removed = [], [], [], {}
    Xs = {h: [] for h in hours}
    for s in syms:
        cc = bn_coin(s, days, hour_ms, mask_days, mask_hours)
        if cc is None:
            continue
        cols.append(s)
        first.append(cc["first_ms"])
        nseg.append(cc["nseg"])
        removed[s] = cc["removed"]
        for h in hours:
            Xs[h].append(cc["X"][h])
    X = {h: (np.column_stack(Xs[h]) if Xs[h] else np.zeros((len(days), 0))) for h in hours}
    return {"days": days, "pos": {d: i for i, d in enumerate(days)}, "syms": cols, "first_ms": np.array(first, np.int64),
            "nseg": nseg, "X": X, "removed": removed}


def unit_ok(P: dict, seg: str) -> np.ndarray:
    return np.array([n.get(seg, 0) >= C.BN_MIN_BARS for n in P["nseg"]], bool)


def unit_ok_rows(P: dict, anchors: list) -> np.ndarray:
    """(E x U): unit allowed for each anchor by the era its release time falls in."""
    rows = []
    for a in anchors:
        s = C.era_of(a[0])
        rows.append(unit_ok(P, s) if s else np.zeros(len(P["syms"]), bool))
    return np.array(rows, bool).reshape(len(anchors), len(P["syms"]))


# ============================================================================ Deribit 2020
def _lake():
    from ai_trader.research import port_study as PS
    from ai_trader.storage.lake import Lake

    PS._cap_duckdb()
    return Lake()


def deribit_bars(inst: str, lk=None) -> pl.DataFrame:
    lk = lk or _lake()
    b = lk.read_asof("bars", C.DB_AS_OF, symbols=[inst], filters={"venue": "deribit", "freq": "1h", "price_type": "last"},
                     columns=["event_ts", "open", "close", "known_ts"])
    b = b.filter(pl.col("known_ts") < C.DB_AS_OF).sort("event_ts").unique("event_ts", keep="last", maintain_order=True)
    return b.select(pl.col("event_ts").dt.epoch("ms").alias("ts"), pl.col("open").cast(pl.Float64), pl.col("close").cast(pl.Float64))


def bar_hour_0830_ms(days: list[str]) -> np.ndarray:
    """UTC ms of the open of the 1h bar holding 08:30 ET on each ET date."""
    return np.array([C.et_ms(d, 8, 30) // C.H1 * C.H1 for d in days], np.int64)


def deribit_panel(mask_days: set[str] | None = None, lk=None) -> dict:
    """X (n_days x 2) r^2 of the 08:30 ET bar on each ET date of 2020 (+ the 16 weeks before are absent: the lake starts
    2020-01-01); first_ms per instrument; bar counts."""
    days = day_grid(C.DB_D0, C.DB_D1)
    tm = bar_hour_0830_ms(days)
    lk = lk or _lake()
    cols, first, nbars = [], [], {}
    for ent, inst in C.DERIBIT.items():
        b = deribit_bars(inst, lk)
        t = b["ts"].to_numpy().astype(np.int64)
        with np.errstate(divide="ignore", invalid="ignore"):
            r2 = np.log(b["close"].to_numpy() / b["open"].to_numpy()) ** 2
        i = np.searchsorted(t, tm)
        ic = np.minimum(i, max(len(t) - 1, 0))
        hit = (i < len(t)) & (t[ic] == tm) if len(t) else np.zeros(len(tm), bool)
        v = np.where(hit, r2[ic] if len(t) else np.nan, np.nan)
        v = np.where(np.isfinite(v), v, np.nan)
        if mask_days:
            blank = np.array([d in mask_days for d in days])
            v = np.where(blank & np.isfinite(v), -1.0, v)
        cols.append(v)
        first.append(int(t[0]) if len(t) else 0)
        nbars[inst] = {"bars_2020": int(((t >= C.NFP_LO) & (t < C.NFP_HI)).sum()), "first": C.iso(int(t[0])) if len(t) else None,
                       "last": C.iso(int(t[-1])) if len(t) else None}
    return {"days": days, "pos": {d: i for i, d in enumerate(days)}, "syms": list(C.DERIBIT.values()), "X": np.column_stack(cols),
            "first_ms": np.array(first, np.int64), "nbars": nbars}


def first_day_ms(ds: str) -> int:
    d = date.fromisoformat(ds)
    return int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp() * 1000)
