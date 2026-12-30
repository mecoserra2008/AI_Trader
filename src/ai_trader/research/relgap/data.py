"""RELGAP data (frozen at the premise commit). Read-only.

ETF rows (MEC-RELGAP-ETF): tflong.data.rows / used (frozen at 76bfa6a: adjusted OHLC of data/research/cotx/raw, NYSE 2000-2027
calendar, kinds weekday / monday / post_holiday, bad and stale opens out), g = ln(open / previous close). A RELEASE MORNING is a
row whose ET date holds a CPI or NFP release (08:30 ET, inside the closed session) and whose kind is 'weekday' (the previous
row is the previous calendar day: Tuesday .. Friday, no weekend or holiday inside the gap); a CONTROL MORNING is any other
'weekday' row. Monday and post-holiday release mornings are an arm (their gap also spans a weekend or a closure).

FUTURES 1h (MEC-REL0830-ES): ext ES_F / NQ_F 1h with TFSESSX's D-EXT1H-QA rules rebuilt on the 2000-2027 NYSE calendar
(tflong.common.EARLY) and quarterly expiry weeks of any year: partial bars (open + 1 h after the fetch time) dropped; the
17:00 ET bar and off-grid bars removed; defect bars (a bar 60 min after the previous whose open is > 0.25 % from the previous
close) mark their trade date; every expiry week, defect trade date and early-close trade date removed (trade date = ET date
of bar open + 6 h). Premise check: kept bars and r equal tfsessx.data.futures_panel on 2024-2026. r = ln(C / O) of the bar.
The release bar of ET date d is the kept bar opening at 08:00 ET on d (it holds 08:30 ET); the bar after opens 09:00 ET.

BINANCE 1h (AUD-D2-RELHR): every bn1h symbol of xregcry.data.bn_symbols (pegged tokens and SPYUSDT out) through
vovrep.data.bn_bars (main + refresh, bars opening before 2026-12-28, filler runs of >= 3 h and non-positive closes removed);
r = ln(C / O) of the bar. Per ET date d the bars opening at UTC hours 12, 13, 14, 18, 19, 20 are kept as r^2 (NaN when
absent): the bar holding 08:30 ET opens at 12:00 UTC in EDT and 13:00 UTC in EST (DST-correct; premise check), the bar after
one hour later; the FOMC statement bar (14:00 ET) opens at 18:00 / 19:00 UTC.

mask=True (the premise) replaces every finite value on a CPI / NFP ET date by the sentinel -1 (validity kept, value never
read), so no release-day value is read before registration.
"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from . import common as C

BN_HOURS = (12, 13, 14, 18, 19, 20)
BN_D0 = "2020-08-01"                           # first ET date of the crypto day grid (16 weeks before the first 2021 release)
BN_D1 = "2026-12-28"                           # grid end (exclusive)


# ============================================================================================================ ETF rows
def etf_rows(sym: str, src: str = "cotx") -> pl.DataFrame:
    from ai_trader.research.tflong import data as TD

    if sym.upper() in C.EXCLUDED:
        raise ValueError(f"{sym} is excluded")
    return TD.used(TD.rows(sym, src)).select("sym", "ds", "g", "kind")


def etf_design(tables: dict[str, pl.DataFrame], lo: str, hi: str, rel_days: set[str], mask: bool = False,
               rel_kinds=("weekday",)) -> dict:
    """Per ETF-row arrays on rows with ds in [lo, hi): ds, month, rel (release morning), ctl (control morning), g2 (-1 on
    release-date rows when mask). Rows that are neither (non-weekday kinds that are not release arms) are dropped."""
    parts = []
    for s, t in tables.items():
        x = t.filter((pl.col("ds") >= lo) & (pl.col("ds") < hi))
        parts.append(x.with_columns(pl.lit(s).alias("sym")))
    if not parts:
        return {"n": 0}
    x = pl.concat(parts)
    ds = np.array(x["ds"].to_list())
    kind = np.array(x["kind"].to_list())
    isrel = np.array([d in rel_days for d in ds])
    rel = isrel & np.isin(kind, list(rel_kinds))
    ctl = ~isrel & (kind == "weekday")
    keep = rel | ctl
    g2 = x["g"].to_numpy() ** 2
    if mask:
        g2 = np.where(isrel & np.isfinite(g2), -1.0, g2)
    return {"n": int(keep.sum()), "ds": ds[keep], "sym": np.array(x["sym"].to_list())[keep], "month": np.array([C.month_of(d) for d in ds[keep]]),
            "rel": rel[keep], "ctl": ctl[keep], "g2": g2[keep]}


def month_totals(D: dict, rel: np.ndarray | None = None, ctl: np.ndarray | None = None, g2: np.ndarray | None = None) -> dict:
    """Per calendar month: A_rel / N_rel (sum g^2 and count on release rows), A_ctl / N_ctl (control rows)."""
    rel = D["rel"] if rel is None else rel
    ctl = D["ctl"] if ctl is None else ctl
    g2 = D["g2"] if g2 is None else g2
    u, inv = np.unique(D["month"], return_inverse=True)
    k = len(u)
    gz = np.where(np.isfinite(g2), g2, 0.0)
    return {"months": u, "A_rel": np.bincount(inv, weights=gz * rel, minlength=k), "N_rel": np.bincount(inv, weights=rel.astype(float), minlength=k),
            "A_ctl": np.bincount(inv, weights=gz * ctl, minlength=k), "N_ctl": np.bincount(inv, weights=ctl.astype(float), minlength=k),
            "rel_days": int(len(set(D["ds"][rel].tolist())))}


# ============================================================================================================ futures
def fut_raw(name: str, fetched: str | None = None) -> pl.DataFrame:
    if name in C.EXCLUDED:
        raise ValueError(f"{name} is excluded")
    d = pl.read_parquet(C.EXT / f"{name}_1h.parquet")
    d = d.select(pl.col("ts").dt.epoch("ms").alias("t"), pl.col("open").cast(pl.Float64), pl.col("high").cast(pl.Float64),
                 pl.col("low").cast(pl.Float64), pl.col("close").cast(pl.Float64))
    d = d.sort("t").unique("t", keep="last").sort("t")
    f = fetched or C.FETCHED[name]
    f_ms = int(datetime.fromisoformat(f[:19]).replace(tzinfo=UTC).timestamp() * 1000)
    return d.filter(pl.col("t") + C.H1 <= f_ms)


def expiry_weeks_any(years) -> frozenset:
    from ai_trader.research.tfsessx.common import expiry_weeks

    return expiry_weeks(tuple(years))


def fut_panel(name: str, fetched: str | None = None) -> pl.DataFrame:
    """Kept bars: t, ds (ET date of open), et_hour, r = ln(C / O). TFSESSX's rules on the 2000-2027 calendar."""
    from ai_trader.research.tflong.common import EARLY
    from ai_trader.research.tfsessx.common import ny_parts, trade_date

    d = fut_raw(name, fetched)
    t = d["t"].to_numpy().astype(np.int64)
    o, c = d["open"].to_numpy(), d["close"].to_numpy()
    hr, mi, _, ds = ny_parts(t)
    td = trade_date(t).astype(str)
    gap_prev = np.r_[np.inf, np.diff(t)]
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.r_[np.nan, np.log(o[1:] / c[:-1])]
    defect = (gap_prev == C.H1) & (np.abs(g) > C.DEFECT_GAP)
    years = sorted({int(x[:4]) for x in td} | {int(x[:4]) + 1 for x in td} | {int(x[:4]) - 1 for x in td}) if len(td) else []
    expw = expiry_weeks_any(years)
    dd = set(td[defect])
    excl = np.array([(x in expw) or (x in dd) or (x in EARLY) for x in td], bool)
    keep = ~((hr == 17) | (mi != 0) | excl)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.log(c / o)
    return pl.DataFrame({"t": t[keep], "ds": ds[keep].astype(str), "et_hour": hr[keep].astype(np.int16), "r": r[keep]})


def fut_array(panels: dict[str, pl.DataFrame], hour: int, rel_days: set[str] | None = None, mask: bool = False,
              d0: str = "2024-06-01", d1: str = "2028-01-01") -> dict:
    """Day grid [d0, d1) x instrument: r^2 of the kept bar opening at `hour`:00 ET on each ET date (NaN when absent)."""
    days = day_grid(d0, d1)
    pos = {d: i for i, d in enumerate(days)}
    syms = list(panels)
    X = np.full((len(days), len(syms)), np.nan)
    for j, s in enumerate(syms):
        x = panels[s].filter((pl.col("et_hour") == hour) & pl.col("r").is_finite())
        for ds, r in zip(x["ds"].to_list(), x["r"].to_list(), strict=True):
            if ds not in pos:
                continue
            X[pos[ds], j] = -1.0 if (mask and rel_days is not None and ds in rel_days) else float(r) ** 2
    return {"days": days, "pos": pos, "syms": syms, "X": X}


# ============================================================================================================ Binance 1h
def bn_symbols() -> list[str]:
    from ai_trader.research.xregcry.data import bn_symbols as _b

    return [s for s in _b() if s not in C.EXCLUDED]


def day_grid(d0: str = BN_D0, d1: str = BN_D1) -> list[str]:
    a, b = date.fromisoformat(d0), date.fromisoformat(d1)
    return [(a + timedelta(days=i)).isoformat() for i in range((b - a).days)]


def bar_hour_0830(ds: str) -> int:
    """UTC hour of the 1h bar holding 08:30 ET on ET date ds (12 in EDT, 13 in EST)."""
    t = C.et_ms(ds, 8, 30)
    return datetime.fromtimestamp(t // C.H1 * 3600, UTC).hour


def bn_coin(sym: str, days: list[str], rel_days: set[str] | None = None, mask: bool = False) -> dict | None:
    """One read per coin: r^2 at the BN_HOURS UTC bars of every ET date of the grid (NaN when absent / invalid), the first
    bar's ms and the count of valid bars per segment of C.BN_SEGS."""
    from ai_trader.research.vovrep.data import bn_bars

    df, info = bn_bars(sym, screen=True)
    if df.height == 0:
        return None
    t = df["ts"].to_numpy().astype(np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.log(df["close"].to_numpy().astype(float) / df["open"].to_numpy().astype(float)) ** 2
    pos = {int(x): i for i, x in enumerate(t)}
    n = len(days)
    X = {h: np.full(n, np.nan) for h in BN_HOURS}
    for j, ds in enumerate(days):
        blank = bool(mask and rel_days is not None and ds in rel_days)
        d = date.fromisoformat(ds)
        base = int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp() * 1000)
        for h in BN_HOURS:
            i = pos.get(base + h * C.H1)
            if i is not None and np.isfinite(r2[i]):
                X[h][j] = -1.0 if blank else r2[i]
    nseg = {s: int(((t >= a) & (t < b)).sum()) for s, (a, b) in C.BN_SEGS.items()}
    return {"sym": sym, "X": X, "first_ms": int(t[0]), "nseg": nseg, "removed": info.get("removed", 0)}


def bn_panel(symbols: list[str] | None = None, rel_days: set[str] | None = None, mask: bool = False) -> dict:
    """All coins: X[h] (n_days x n_coins), first_ms, nseg per coin."""
    days = day_grid()
    syms = symbols if symbols is not None else bn_symbols()
    cols, first, nseg, removed = [], [], [], {}
    Xs = {h: [] for h in BN_HOURS}
    for s in syms:
        cc = bn_coin(s, days, rel_days, mask)
        if cc is None:
            continue
        cols.append(s)
        first.append(cc["first_ms"])
        nseg.append(cc["nseg"])
        removed[s] = cc["removed"]
        for h in BN_HOURS:
            Xs[h].append(cc["X"][h])
    X = {h: (np.column_stack(Xs[h]) if Xs[h] else np.zeros((len(days), 0))) for h in BN_HOURS}
    return {"days": days, "pos": {d: i for i, d in enumerate(days)}, "syms": cols, "first_ms": np.array(first, np.int64), "nseg": nseg,
            "X": X, "removed": removed}


# ============================================================================================================ pairs
def trailing_median(Xd: np.ndarray, excl_rows: np.ndarray, window: int = 56, min_n: int = 20) -> np.ndarray:
    """M[d, u] = median of the unit's finite values over the `window` grid days before d (d excluded), rows flagged in
    excl_rows (CPI / NFP dates) left out; NaN with fewer than min_n values. Point in time: only days before d."""
    X = np.where(excl_rows[:, None], np.nan, Xd)
    X = np.where(np.isfinite(X) & (X >= 0), X, np.nan)
    M = np.full(Xd.shape, np.nan)
    for i in range(window, Xd.shape[0]):
        W = X[i - window:i]
        n = np.isfinite(W).sum(axis=0)
        with np.errstate(all="ignore"):
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                m = np.nanmedian(W, axis=0)
        M[i] = np.where(n >= min_n, m, np.nan)
    return M


def pairs_matrix(Xd: np.ndarray, pos: dict[str, int], anchors: list[tuple[int, str, list[str]]], unit_ok: np.ndarray | None = None,
                 first_day_ms: np.ndarray | None = None, med: np.ndarray | None = None, cap_k: float | None = None,
                 mult: float = 1.0) -> dict:
    """Release-cluster totals for the ratio of sums. anchors: (release_ms, release ET date, baseline ET dates). Xd: n_days x
    n_units of squared bar returns (NaN invalid). A (unit, release) pair counts when the unit is allowed (unit_ok[e, u]), its
    release value is finite, >= MIN_BASE_VALID of its baseline values are finite, exactly N_BASE baseline dates exist, the
    earliest baseline date is >= the unit's first bar day + WARMUP_DAYS (when first_day_ms) and, when med / cap_k are given,
    the unit's trailing median at the release date (med[release row]) is finite. mult multiplies the release values (placebo
    injection only). With cap_k, every value of the pair (release after mult, baselines) is winsorised at cap_k x that
    trailing median. N_e = sum of release values, D_e = sum of the pairs' baseline means."""
    E = len(anchors)
    U = Xd.shape[1]
    N = np.zeros(E)
    Dn = np.zeros(E)
    P = np.zeros(E, np.int64)
    r0 = np.full((E, U), np.nan)
    bb = np.full((E, U), np.nan)
    for e, (_t, ds, bds) in enumerate(anchors):
        if ds not in pos or len(bds) != C.N_BASE:
            continue
        i0 = pos[ds]
        bi = [pos[b] for b in bds if b in pos]
        if len(bi) != C.N_BASE:
            continue
        x0 = Xd[i0] * mult
        B = Xd[bi]
        if cap_k is not None and med is not None:
            cap = cap_k * med[i0]
            with np.errstate(invalid="ignore"):
                x0 = np.where(np.isfinite(cap), np.minimum(x0, cap), np.nan)
                B = np.minimum(B, cap[None, :])
        nv = np.isfinite(B).sum(axis=0)
        with np.errstate(invalid="ignore"):
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                bm = np.nanmean(np.where(np.isfinite(B), B, np.nan), axis=0) if B.size else np.full(U, np.nan)
        ok = np.isfinite(x0) & (nv >= C.MIN_BASE_VALID)
        if unit_ok is not None:
            ok &= unit_ok[e]
        if first_day_ms is not None:
            earliest = int(datetime.fromisoformat(min(bds)).replace(tzinfo=UTC).timestamp() * 1000)
            ok &= earliest >= first_day_ms // C.DAY * C.DAY + C.WARMUP_DAYS * C.DAY
        N[e] = float(np.sum(x0[ok]))
        Dn[e] = float(np.sum(bm[ok]))
        P[e] = int(ok.sum())
        r0[e, ok] = x0[ok]
        bb[e, ok] = bm[ok]
    return {"N": N, "D": Dn, "pairs": P, "r0": r0, "bbar": bb}


def anchors_for(rel: pl.DataFrame, evd: set[int], lo: int, hi: int, dates=None) -> list[tuple[int, str, list[str]]]:
    """(release_ms, ET date, the 8 baseline ET dates by D2GATE's matching) for releases with release_ms in [lo, hi)."""
    out = []
    for t, ds in zip(rel["release_ms"].to_list(), rel["ds"].to_list(), strict=True):
        if not (lo <= t < hi):
            continue
        ks = C.baseline_ks(int(t), evd)
        out.append((int(t), ds, [C.add_days(ds, -7 * k) for k in ks]))
    return out


def log_ratio(a: float, b: float) -> float:
    return math.log(a / b) if a > 0 and b > 0 else float("nan")
