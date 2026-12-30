"""TFTRAIT data: the screened TradFi 1h panel, house sigma, the weekly REP-TAILX-TF origin table, SIGAUD's daily table for
REP-VOV-TF, the per-bar table for the cash-hour ratio and the US-open bar (TRT-TFGAP), and the TradFi peg frame.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 \
        --name tftrait -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.tftrait.data [screen kept 4h]

PANEL (D-TF-1H-QA definitions, fixed before any statistic):
  universe: data/research/eq/klines/1h files whose instruments_info symbolType is stock or ETF (SPYUSDT, BTCUSDT excluded);
  filler bar: v == 0 and O == H == L == C; variant 'screen' (primary) removes every bar inside a run of >= 3 consecutive
    filler hours (shorter runs stay as zero-return hours); variant 'kept' keeps every bar (the desk-equivalent series: the
    lake's LAST bars carry the same filler hours); variant '4h' aggregates complete UTC 4h quartets of the screened series;
  house sigma: tfrisk.dchecks.house_sigma_series (market_frame's price sanity, listing burn-in burn_days_for(first year) =
    30 days for 2026 listings, robust_bc); sigma of bar b = sig_next of the row before b; valid bar: finite ret and sigma,
    sigma > 0 and the previous row opens one bar earlier (so the first bar after a removed run is never scored);
  session: janrep.common.session_of (tfrisk's NYSE 2026 calendar + 2027 Jan-Feb closures) at the bar open;
  US-open bar: the 1h bar opening 09:00 ET (it contains the 09:30 open) on an NYSE trading day (weekday, not a holiday).
"""

from __future__ import annotations

import gc
import sys
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from ai_trader.research.tftrait import common as C

NY = ZoneInfo("America/New_York")
SESS = ("us_cash", "extended", "closed_weekday", "weekend")


def universe() -> pl.DataFrame:
    info = pl.read_csv(C.INFO, columns=["symbol", "symbolType", "launch_ms"], infer_schema_length=10000)
    have = {p.stem for p in C.KL.glob("*.parquet")}
    u = info.filter(pl.col("symbol").is_in(sorted(have)) & pl.col("symbolType").is_in(list(C.TYPES)) & ~pl.col("symbol").is_in(sorted(C.EXCLUDED)))
    return u.unique("symbol").sort("symbol")


def raw(sym: str) -> pl.DataFrame:
    if sym in C.EXCLUDED:
        raise ValueError(f"{sym} is excluded")
    d = pl.read_parquet(C.KL / f"{sym}.parquet").sort("t").unique("t", keep="last").sort("t")
    return d.with_columns([pl.col(c).cast(pl.Float64) for c in ("o", "h", "l", "c", "v", "turnover")])


def screened(d: pl.DataFrame, variant: str) -> tuple[pl.DataFrame, np.ndarray]:
    """The bars kept by a variant and the removed flag over the raw rows."""
    fl = C.filler_flags(d["o"], d["h"], d["l"], d["c"], d["v"])
    rem = C.run_removal(d["t"].to_numpy(), fl) if variant in ("screen", "4h") else np.zeros(d.height, bool)
    return d.filter(pl.Series(~rem)), rem


def agg4h(d: pl.DataFrame) -> pl.DataFrame:
    """Complete UTC 4h quartets (all four hours present) of a 1h frame (t, o, h, l, c, v, turnover)."""
    g = d.with_columns((pl.col("t") // (4 * C.H1) * (4 * C.H1)).alias("t4"))
    q = g.group_by("t4").agg(pl.len().alias("n"), pl.col("o").sort_by("t").first().alias("o"), pl.col("h").max().alias("h"),
                             pl.col("l").min().alias("l"), pl.col("c").sort_by("t").last().alias("c"), pl.col("v").sum().alias("v"),
                             pl.col("turnover").sum().alias("turnover"))
    return q.filter(pl.col("n") == 4).drop("n").rename({"t4": "t"}).sort("t")


def series(d: pl.DataFrame, bar_ms: int = C.H1) -> dict[str, np.ndarray]:
    """House sigma and z on a bar frame (t ms, o, h, l, c): ev, ret, sig (forecast for the bar), z, valid."""
    from ai_trader.research.tfrisk.dchecks import burn_days_for, house_sigma_series

    e = np.array([], np.int64)
    empty = {"ev": e, "ret": np.array([]), "sig": np.array([]), "z": np.array([]), "valid": np.array([], bool)}
    if d.height < 40:
        return empty
    bars = d.select(pl.from_epoch("t", time_unit="ms").dt.replace_time_zone("UTC").alias("event_ts"),
                    pl.col("o").alias("open"), pl.col("h").alias("high"), pl.col("l").alias("low"), pl.col("c").alias("close"))
    first_year = datetime.fromtimestamp(int(d["t"][0]) / 1000, UTC).year
    hs = house_sigma_series(bars, burn_days_for(first_year))
    if hs.height < 2 or "sig_next" not in hs.columns:
        return empty
    ev = hs["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    ret = hs["ret"].to_numpy().astype(float)
    sn = hs["sig_next"].to_numpy().astype(float)
    sig = np.r_[np.nan, sn[:-1]]
    contig = np.r_[False, np.diff(ev) == bar_ms]
    valid = np.isfinite(ret) & np.isfinite(sig) & (sig > 0) & contig
    z = np.where(valid, ret / np.where(valid, sig, 1.0), np.nan)
    return {"ev": ev, "ret": ret, "sig": sig, "z": z, "valid": valid}


def session_codes(ev: np.ndarray) -> np.ndarray:
    from ai_trader.research.janrep.common import session_of

    s = session_of(ev)
    return np.array([SESS.index(x) for x in s], np.int8) if len(s) else np.array([], np.int8)


def open_flags(ev: np.ndarray) -> np.ndarray:
    """US-open bar: opens 09:00 ET on an NYSE trading day."""
    from ai_trader.research.janrep.common import HOLIDAYS

    out = np.zeros(len(ev), bool)
    for i, t in enumerate(np.asarray(ev, np.int64)):
        d = datetime.fromtimestamp(int(t) / 1000, UTC).astimezone(NY)
        out[i] = d.hour == 9 and d.minute == 0 and d.isoweekday() <= 5 and d.date().isoformat() not in HOLIDAYS
    return out


def factors_stock_etf() -> np.ndarray:
    """JANREP's frozen stock / ETF session variance factors (sha-checked), indexed by SESS."""
    from ai_trader.research.janrep.common import factors

    f = factors()["stock_etf"]
    return np.array([f[s]["f"] for s in SESS], float)


def _cs(x: np.ndarray) -> np.ndarray:
    return np.r_[0, np.cumsum(np.asarray(x, np.int64))]


def tailx_rows(sym: str, s: dict, zmap: dict[str, np.ndarray], bar_ms: int, own_min: int, tgt_min: int,
               removed_ms: np.ndarray | None = None, end: int = C.DATA_END, lo: int | None = None, hi: int | None = None) -> pl.DataFrame:
    """Weekly Monday origins t: own window [t - 60 d, t), target [t, t + 7 d). Columns sym, t, n_own, n_tgt, n_own_hours,
    removed_own (hours removed by the screen inside the own window), O / N (|z| > 4) and Oup / Nup for each z in zmap (key
    suffix), O3 / N3 (|z| > 3). Origins need the first house-sigma bar at or before t - 60 d and t + 7 d <= end."""
    ev, v = s["ev"], s["valid"]
    if len(ev) == 0:
        return pl.DataFrame()
    lo = int(ev[0]) + C.OWN_D * C.DAY if lo is None else max(lo, int(ev[0]) + C.OWN_D * C.DAY)
    hi = end - C.TGT_D * C.DAY if hi is None else min(hi, end - C.TGT_D * C.DAY)
    t = C.mondays(lo, hi)
    if len(t) == 0:
        return pl.DataFrame()
    a = np.searchsorted(ev, t - C.OWN_D * C.DAY, "left")
    b = np.searchsorted(ev, t, "left")
    c = np.searchsorted(ev, t + C.TGT_D * C.DAY, "left")
    last_own_close = np.where(b > a, ev[np.maximum(b - 1, 0)] + bar_ms, 0)
    assert np.all(last_own_close <= t), f"{sym}: own-window bar closes after the origin"
    cv = _cs(v)
    row = {"sym": [sym] * len(t), "t": t, "n_own": cv[b] - cv[a], "n_tgt": cv[c] - cv[b]}
    for key, z in zmap.items():
        az = np.abs(np.nan_to_num(z))
        c4 = _cs(v & (az > C.K))
        cu = _cs(v & (np.nan_to_num(z) > C.K))
        row[f"O{key}"], row[f"N{key}"] = c4[b] - c4[a], c4[c] - c4[b]
        row[f"Oup{key}"], row[f"Nup{key}"] = cu[b] - cu[a], cu[c] - cu[b]
        if key == "":
            c3 = _cs(v & (az > 3.0))
            row["O3"], row["N3"] = c3[b] - c3[a], c3[c] - c3[b]
    if removed_ms is not None:
        rr = np.sort(np.asarray(removed_ms, np.int64))
        row["removed_own"] = np.searchsorted(rr, t, "left") - np.searchsorted(rr, t - C.OWN_D * C.DAY, "left")
    else:
        row["removed_own"] = np.zeros(len(t), np.int64)
    df = pl.DataFrame(row)
    return df.filter((pl.col("n_own") >= own_min) & (pl.col("n_tgt") >= tgt_min))


def z_sample(s: dict, cap: int = C.Z_CAP) -> tuple[np.ndarray, np.ndarray]:
    idx = np.where(s["valid"])[0]
    if len(idx) == 0:
        return np.array([], np.int64), np.array([])
    k = max(1, int(np.ceil(len(idx) / cap)))
    idx = idx[::k]
    return s["ev"][idx], s["z"][idx]


def daily_rows(sym: str, s: dict, d: pl.DataFrame, launch_ms: int | None, sess: np.ndarray, fac: np.ndarray) -> pl.DataFrame:
    """SIGAUD's coin_daily on a TradFi series: daily 00:00 UTC origins t with a valid bar at t; s1 = sigma of the bar at t;
    full = the 24 bars of [t, t + 24 h) present and valid; rv = sum of their squared log returns; qv = klines turnover over
    [t, t + 24 h); age_d from the instrument's launch time; s24s2 = s1^2 x sum_j f(session of hour j) (the session arm)."""
    ev, ret, sig, v = s["ev"], s["ret"], s["sig"], s["valid"]
    if len(ev) == 0 or not v.any():
        return pl.DataFrame()
    pos = {int(t): i for i, t in enumerate(ev)}
    qts = d["t"].to_numpy().astype(np.int64)
    qcs = np.r_[0.0, np.cumsum(d["turnover"].fill_null(0.0).to_numpy().astype(float))]
    fsum = np.r_[0.0, np.cumsum(fac[sess.astype(int)])] if len(sess) else np.zeros(1)
    d0 = -(-int(ev[0]) // C.DAY) * C.DAY
    rows = {k: [] for k in ("t", "s1", "full", "rv", "qv", "fs")}
    for t in range(d0, C.DATA_END - C.DAY + 1, C.DAY):
        i = pos.get(t)
        if i is None or not v[i]:
            continue
        j = i + 24
        full = bool(j <= len(ev) and int(ev[j - 1]) == t + 23 * C.H1 and v[i:j].all())
        a, b = np.searchsorted(qts, t), np.searchsorted(qts, t + C.DAY)
        rows["t"].append(t)
        rows["s1"].append(float(sig[i]))
        rows["full"].append(full)
        rows["rv"].append(float(np.sum(ret[i:j] ** 2)) if full else float("nan"))
        rows["qv"].append(float(qcs[b] - qcs[a]))
        rows["fs"].append(float(fsum[j] - fsum[i]) if full else float("nan"))
    df = pl.DataFrame(rows, schema={"t": pl.Int64, "s1": pl.Float64, "full": pl.Boolean, "rv": pl.Float64, "qv": pl.Float64, "fs": pl.Float64})
    age = (df["t"].to_numpy() - launch_ms) / C.DAY if launch_ms is not None else np.full(df.height, np.nan)
    return df.with_columns(pl.lit(sym).alias("sym"), pl.Series("age_d", age, dtype=pl.Float64)).select("sym", "t", "s1", "full", "rv", "qv", "age_d", "fs")


def day_counts(sym: str, d: pl.DataFrame, rem: np.ndarray, fl: np.ndarray) -> pl.DataFrame:
    return (pl.DataFrame({"t": d["t"], "rem": rem, "fl": fl}).with_columns((pl.col("t") // C.DAY * C.DAY).alias("day"))
            .group_by("day").agg(pl.len().alias("hours"), pl.col("rem").sum().alias("removed"), pl.col("fl").sum().alias("filler"))
            .with_columns(pl.lit(sym).alias("sym")).sort("day"))


def build(variant: str, limit: int | None = None) -> dict:
    """data/research/tftrait/{tab_<v>.parquet, zs_<v>.npz} for every variant; screen also writes bars_screen.parquet (valid
    bars: sym, ev, z, r2, s2, sess, open), daily_screen.parquet and days_screen.parquet (hours / removed / filler per day)."""
    U = universe()
    if limit:
        U = U.head(limit)
    fac = factors_stock_etf()
    tabs, zev, zz, zsym, bars, daily, days = [], [], [], [], [], [], []
    n_bars = n_valid = 0
    for sym, typ, launch in U.select("symbol", "symbolType", "launch_ms").iter_rows():
        d0 = raw(sym)
        d, rem = screened(d0, variant)
        fl = C.filler_flags(d0["o"], d0["h"], d0["l"], d0["c"], d0["v"])
        bar_ms = C.H1
        if variant == "4h":
            d = agg4h(d)
            bar_ms = 4 * C.H1
        s = series(d, bar_ms)
        n_bars += len(s["ev"])
        n_valid += int(s["valid"].sum())
        if len(s["ev"]) == 0:
            continue
        sess = session_codes(s["ev"])
        zmap = {"": s["z"]}
        if variant == "screen":
            zmap["s"] = s["z"] / np.sqrt(fac[sess.astype(int)])
        own_min, tgt_min = (C.OWN_MIN_4H, C.TGT_MIN_4H) if variant == "4h" else (C.OWN_MIN, C.TGT_MIN)
        r = tailx_rows(sym, s, zmap, bar_ms, own_min, tgt_min, removed_ms=d0["t"].to_numpy()[rem])
        if r.height:
            tabs.append(r.with_columns(pl.lit(typ).alias("stype")))
        e, z = z_sample(s)
        zev.append(e)
        zz.append(z)
        zsym.append(np.full(len(e), sym, dtype=object))
        if variant == "screen":
            v = s["valid"]
            bars.append(pl.DataFrame({"sym": sym, "ev": s["ev"][v], "z": s["z"][v].astype(np.float32), "r2": (s["ret"][v] ** 2).astype(np.float32),
                                      "s2": (s["sig"][v] ** 2).astype(np.float32), "sess": sess[v], "open": open_flags(s["ev"][v])}))
            dr = daily_rows(sym, s, d0, int(launch) if launch is not None else None, sess, fac)
            if dr.height:
                daily.append(dr)
            days.append(day_counts(sym, d0, rem, fl))
        del d0, d, s
        gc.collect()
    tab = pl.concat(tabs) if tabs else pl.DataFrame()
    tab.write_parquet(C.guard(C.OUT / f"tab_{variant}.parquet"))
    np.savez_compressed(C.guard(C.OUT / f"zs_{variant}.npz"), ev=np.concatenate(zev), z=np.concatenate(zz), sym=np.concatenate(zsym).astype(str))
    info = {"variant": variant, "symbols": U.height, "tab_rows": tab.height, "tab_symbols": int(tab["sym"].n_unique()) if tab.height else 0,
            "bars": n_bars, "valid_bars": n_valid, "built": datetime.now(UTC).isoformat(timespec="seconds")}
    if variant == "screen":
        pl.concat(bars).with_columns(pl.col("sym").cast(pl.Categorical)).write_parquet(C.guard(C.OUT / "bars_screen.parquet"))
        pl.concat(daily).write_parquet(C.guard(C.OUT / "daily_screen.parquet"))
        pl.concat(days).write_parquet(C.guard(C.OUT / "days_screen.parquet"))
    C.save(f"build_{variant}.json", info)
    return info


# ============================================================================ TradFi pegs (REP-SWEEP-TF)
def peg_frame() -> pl.DataFrame:
    """SWEEP's base frame restricted to TradFi stock / ETF rows (SPYUSDT excluded), with the US session of the posting time."""
    from ai_trader.research.janrep.common import session_of
    from ai_trader.research.sweep import data as SD

    F = SD.tradfi_se(SD.base_frame()).filter(~pl.col("symbol").is_in(sorted(C.EXCLUDED)))
    return F.with_columns(pl.Series("cash", session_of(F["t"].to_numpy()) == "us_cash"))


if __name__ == "__main__":
    for v in (sys.argv[1:] or ["screen", "kept", "4h"]):
        print(build(v), flush=True)
