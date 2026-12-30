"""FOMCX panels (frozen at the premise commit). Read-only inputs, see common.

ES / NQ 1h (REP-D2FOMC-ES): tfsessx.data.raw (partial bars dropped) and tfsessx.data.futures_flags (D-EXT1H-QA). Two QA variants:
  * 'primary': TFSESSX's removals EXCEPT the blanket quarterly-expiry-week rule: bars at 17:00 ET, off-grid bars, every trade date
    holding a defect bar (open more than 0.25 % from the previous bar's close one hour apart: contract interleaving or a bad
    print) and every NYSE early-close date are removed. Reason (premise counts, before any statistic): 7 of the 15 IS FOMC days
    and 1 of the 4 HO days sit in an expiry week (every March / June / September / December meeting), so the blanket rule would
    drop every SEP meeting; the defect-date rule still removes every interleaved date TFSESSX found (premise check);
  * 'strict': TFSESSX's rule exactly (expiry weeks out as well): a registered arm.
  Per ET date: r14, r15 = ln(C / O) of the bars opening 14:00 and 15:00 ET (raw prices; one contract within a kept date), the day is
  usable iff both bars exist on the grid after removals and the date is an NYSE trading day. Event-day value S = r14^2 + r15^2.
ETF 1h arm (IVV, QQQ): cash bars opening 13:30, 14:30, 15:30 ET (the last is 30 min); usable iff all three exist; S = sum ln(C/O)^2.
ETF daily (MEC-FOMCDAY-ETF): tflong.data.rows / used (adjusted OHLC, stale opens out); oc = ln(close / open); c2c = g + oc; the
  day-after arm uses the next NYSE trading day's oc. Baseline candidates exclude NYSE early closes.
O6F rows (REP-IEV-CPI): days_<coin>.parquet rows with ok true and finite w1 (> 0); O6F's matched rule (finite rv1 as well).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from . import common as C


# ============================================================================================================ futures 1h
def fut_flags(name: str):
    from ai_trader.research.tfsessx import data as TD

    C.check_read(C.EXT / f"{name}_1h.parquet")
    d = TD.raw(name)
    return d, TD.futures_flags(d)


def remove_mask(f: dict, variant: str) -> np.ndarray:
    if variant == "strict":
        return f["remove"]
    if variant == "primary":
        return f["h17"] | f["offgrid"] | f["defect_date"] | f["early"]
    raise ValueError(variant)


def fut_days(name: str, variant: str = "primary") -> dict[str, tuple[float, float, float]]:
    """{ET date: (r14, r15, scale)} for usable NYSE days (both bars present after the variant's removals). scale = the RMS of
    ln(C / O) over the kept cash bars opening 10:00-15:00 ET of the previous SCALE_DAYS NYSE days holding >= 4 of those 6 bars
    (known before the day: PS-1(d) amendment, vol-standardisation), NaN when fewer than SCALE_DAYS such days exist."""
    from ai_trader.research.tfsessx import common as TC

    d, f = fut_flags(name)
    keep = ~remove_mask(f, variant)
    o, c = d["open"].to_numpy(), d["close"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.log(c / o)
    return day_table(f["et_hour"], f["et_min"], f["ds"], r, keep, TC.nyse_day)


def day_table(hr, mi, ds, r, keep, nyse_day) -> dict[str, tuple[float, float, float]]:
    """Shared by the run and the later read (unit-tested): per ET date the 14:00 / 15:00 ET bar returns and the trailing scale."""
    acc: dict[str, dict[int, float]] = {}
    for i in np.where(keep & (mi == 0) & np.isfinite(r))[0]:
        acc.setdefault(str(ds[i]), {})[int(hr[i])] = float(r[i])
    days = sorted(k for k in acc if nyse_day(k))
    cash = [k for k in days if sum(h in acc[k] for h in C.SCALE_HOURS) >= 4]
    out = {}
    for k in days:
        v = acc[k]
        if 14 not in v or 15 not in v:
            continue
        prev = [x for x in cash if x < k][-C.SCALE_DAYS:]
        if len(prev) < C.SCALE_DAYS:
            sc = float("nan")
        else:
            xs = [acc[x][h] for x in prev for h in C.SCALE_HOURS if h in acc[x]]
            sc = float(np.sqrt(np.mean(np.square(xs))))
        out[k] = (v[14], v[15], sc)
    return out


def etf1h_days(name: str) -> dict[str, tuple[float, ...]]:
    """{ET date: (r 13:30, r 14:30, r 15:30)} for NYSE days holding all three cash bars (arm)."""
    from ai_trader.research.tfsessx import common as TC
    from ai_trader.research.tfsessx import data as TD

    C.check_read(C.EXT / f"{name}_1h.parquet")
    d = TD.raw(name)
    t = d["t"].to_numpy().astype(np.int64)
    hr, mi, _, ds = TC.ny_parts(t)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.log(d["close"].to_numpy() / d["open"].to_numpy())
    acc: dict[str, dict[tuple[int, int], float]] = {}
    for i in range(len(t)):
        k = (int(hr[i]), int(mi[i]))
        if k in C.ETF1H_SLOTS and np.isfinite(r[i]):
            acc.setdefault(str(ds[i]), {})[k] = float(r[i])
    return {k: tuple(v[s] for s in C.ETF1H_SLOTS) for k, v in acc.items() if all(s in v for s in C.ETF1H_SLOTS) and TC.nyse_day(k)
            and k not in TC.EARLY}


# ============================================================================================================ ETF daily
def etf_rows(sym: str) -> pl.DataFrame:
    """TFLONG's used rows (ds, oc, g, early) for one ETF, with c2c and next-day oc."""
    from ai_trader.research.tflong import data as LD

    C.check_read(C.COTX / f"{sym}.parquet")
    u = LD.used(LD.rows(sym, "cotx")).select("ds", "oc", "g", "early", "kind").sort("ds")
    u = u.with_columns((pl.col("g") + pl.col("oc")).alias("c2c"))
    # trailing RMS over the previous ETF_SCALE_DAYS used rows (known at the previous close; PS-1(d) amendment)
    n = C.ETF_SCALE_DAYS
    u = u.with_columns((pl.col("oc") ** 2).rolling_mean(n).shift(1).sqrt().alias("sc_oc"),
                       (pl.col("c2c") ** 2).rolling_mean(n).shift(1).sqrt().alias("sc_c2c"))
    return u.with_columns(pl.col("oc").shift(-1).alias("oc_next"), pl.col("ds").shift(-1).alias("ds_next"),
                          pl.col("sc_oc").shift(-1).alias("sc_next"))


# ============================================================================================================ O6F rows
def o6f_days(coin: str) -> dict:
    """{date: row} of O6F's ok rows with finite positive w1."""
    p = C.check_read(C.O6F / f"days_{coin}.parquet")
    d = pl.read_parquet(p).filter(pl.col("ok").fill_null(False))
    out = {}
    for r in d.iter_rows(named=True):
        w = r.get("w1")
        if w is not None and np.isfinite(w) and w > 0:
            out[r["day"]] = r
    return out
