"""VOVREP panels (frozen at the premise commit).

ALLPERP (REP-VOV-ALLPERP). Rows = CRYTRAIT's frozen allperp crypto daily panel (sha256-pinned; crypto types '' and innovation,
closed perps included, 7-day listing burn-in, closed perps' partial last bar dropped), minus the pegged tokens (common.PEGGED).
The OHLC of those rows come from data/research/allperp/kline_1d; the premise checks that the house path's returns equal the
panel's returns on every row and freezes the result as data/research/vovrep/allperp_house.parquet (sha256-pinned).
House daily sigma = the house path on daily bars: tailx.data.house_frame (research.frame's price-sanity filter, the listing
burn-in from the first panel bar, enrich_bars, add_robust_vol with no symbol = robust_bc) and tailx.data.standardise: the
sigma s of bar t is sigma_rbc_next of the row before (known at t's open); a row is scored iff the house marks it valid
(finite return and sigma, sigma > 0, the previous row closes at t's open) and the panel's return is finite.
Per coin-half: b = mean ln(r^2 / s^2 + 0.01) (SIGAUD's statistic with the daily squared return in place of the 1h RV),
b_level = ln(sum r^2 / sum s^2), controls ln mean daily turnover, mean ln s, ln mean age (days since launch_ms).

BN1H (REP-VOV-BN). Binance USD-M 1h (data/research/casclong/bn1h plus the 7 bn1h_refresh files merged by stresscorr.data.read_bn1h:
refresh bars after the main file's last bar); bars inside runs of >= 3 filler hours (qv == 0 and O == H == L == C) are removed
(stresscorr.data.valid_bars), so no 24 h window containing one is 'full'. SIGAUD's daily table rebuilt on these bars with
SIGAUD's code path (sigaud.data.house_series; coin_daily_from_bars = sigaud.data.coin_daily with the panel end and the bars as
arguments; the premise checks equality with SIGAUD's daily table on by1h bars). Listing time = the earlier of the first bn1h bar
and the Bybit listing time (stoptail.common.launch_sources as of 2026-12-30 05:00 UTC); arm: the first bn1h bar only.
"""

from __future__ import annotations

import gc
import json
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.vovrep import common as C

LAUNCH_AS_OF = datetime(2026, 12, 30, 5, 0, tzinfo=UTC)
ALLPERP_HOUSE = C.OUT / "allperp_house.parquet"
BN_DAILY = C.OUT / "bn_daily.parquet"


# ============================================================================ ALLPERP
def load_panel(pegged: bool = False) -> pl.DataFrame:
    """CRYTRAIT's frozen panel (refused unless its sha256 starts with PANEL_SHA); pegged tokens dropped unless pegged=True."""
    if not C.sha_file(C.PANEL).startswith(C.PANEL_SHA):
        raise SystemExit("VOVREP: crytrait/panel_daily.parquet is not CRYTRAIT's frozen snapshot (RB-1)")
    P = pl.read_parquet(C.PANEL)
    return P if pegged else P.filter(~pl.col("sym").is_in(sorted(C.PEGGED)))


def allperp_kline(sym: str) -> pl.DataFrame:
    p = C.ALLPERP / "kline_1d" / f"{sym}.parquet"
    return pl.read_parquet(p, columns=["ts", "open", "high", "low", "close"]).sort("ts").unique("ts", keep="last").sort("ts")


def house_daily_bars(bars: pl.DataFrame) -> dict[str, np.ndarray]:
    """The house path on daily bars (ts in ms = bar open; close = ts + 1 day): tailx.data.house_frame + standardise."""
    from ai_trader.research.tailx.data import house_frame, standardise

    b = bars.select(pl.from_epoch("ts", time_unit="ms").dt.replace_time_zone("UTC").alias("event_ts"),
                    pl.from_epoch(pl.col("ts") + C.DAY, time_unit="ms").dt.replace_time_zone("UTC").alias("close_ts"),
                    "open", "high", "low", "close")
    return standardise(house_frame(b))


def house_daily_coin(sym: str, rows: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """One coin's panel rows with the house daily sigma: adds ret_h (house return), s (house sigma for the bar) and valid."""
    rows = rows.sort("t")
    k = allperp_kline(sym)
    bars = rows.select("t").join(k, left_on="t", right_on="ts", how="left").rename({"t": "ts"})
    info = {"sym": sym, "rows": rows.height, "missing_ohlc": int(bars["close"].is_null().sum())}
    bars = bars.drop_nulls()
    s = house_daily_bars(bars)
    pos = {int(t): i for i, t in enumerate(s["ev"])}
    t = rows["t"].to_numpy().astype(np.int64)
    idx = np.array([pos.get(int(x), -1) for x in t])
    has = idx >= 0
    ret_h = np.full(len(t), np.nan)
    sig = np.full(len(t), np.nan)
    val = np.zeros(len(t), bool)
    ret_h[has], sig[has], val[has] = s["ret"][idx[has]], s["sig"][idx[has]], s["valid"][idx[has]]
    r = rows["r"].to_numpy().astype(float)
    both = np.isfinite(r) & np.isfinite(ret_h) & val
    info |= {"house_rows": int(len(s["ev"])), "scored": int((val & np.isfinite(r)).sum()),
             "max_abs_ret_diff": float(np.max(np.abs(r[both] - ret_h[both]))) if both.any() else None,
             "valid_but_panel_nan": int((val & ~np.isfinite(r)).sum())}
    out = rows.with_columns(pl.Series("ret_h", ret_h), pl.Series("s", sig), pl.Series("valid", val & np.isfinite(r)))
    return out, info


def build_allperp_house() -> dict:
    """data/research/vovrep/allperp_house.parquet: every panel row (pegged tokens kept, flagged) with s and valid."""
    P = load_panel(pegged=True)
    parts, infos = [], []
    for k, (sym,) in enumerate(P.select("sym").unique().sort("sym").iter_rows()):
        df, info = house_daily_coin(sym, P.filter(pl.col("sym") == sym))
        parts.append(df)
        infos.append(info)
        if k % 200 == 0:
            C.log(f"allperp house {k} {sym}")
            gc.collect()
    H = pl.concat(parts).with_columns(pl.col("sym").is_in(sorted(C.PEGGED)).alias("pegged"))
    H.write_parquet(C.guard(ALLPERP_HOUSE), compression="zstd")
    return {"rows": H.height, "symbols": int(H["sym"].n_unique()), "sha256": C.sha_file(ALLPERP_HOUSE), "per_coin": infos}


def load_allperp_house(sha: str | None = None, pegged: bool = False) -> pl.DataFrame:
    if sha is not None and C.sha_file(ALLPERP_HOUSE) != sha:
        raise SystemExit("VOVREP: allperp_house.parquet does not match premise.json (RB-1)")
    H = pl.read_parquet(ALLPERP_HOUSE)
    return H if pegged else H.filter(~pl.col("pegged"))


def half_table_daily(H: pl.DataFrame, lo: int, hi: int) -> pl.DataFrame:
    """Per coin over scored rows with t in [lo, hi): n, b, b_level, turn, lsig, age, closed, age_min."""
    g = H.filter(pl.col("valid") & (pl.col("t") >= lo) & (pl.col("t") < hi))
    g = g.with_columns((pl.col("r") ** 2).alias("r2"), (pl.col("s") ** 2).alias("s2"))
    return g.group_by("sym").agg(
        pl.len().alias("n"),
        (pl.col("r2") / pl.col("s2") + C.FLOOR_B).log().mean().alias("b"),
        (pl.col("r2").sum() / pl.col("s2").sum()).log().alias("b_level"),
        pl.col("turnover").mean().alias("turn"),
        pl.col("s").log().mean().alias("lsig"),
        pl.col("age_d").mean().alias("age"),
        pl.col("age_d").min().alias("age_min"),
        pl.col("closed").first().alias("closed")).sort("sym")


def allperp_units(H: pl.DataFrame, seg: str, halves: dict | None = None, floors: tuple[int, int] | None = None) -> pl.DataFrame:
    """Coins eligible in both halves of a segment: >= the floor of scored days in each half, positive turnover and age,
    finite b and controls. Columns of half 2 carry the suffix _2."""
    (a0, a1), (b0, b1) = (halves or C.A_HALVES)[seg]
    f1, f2 = floors or (C.a_floor(a0, a1), C.a_floor(b0, b1))
    a, b = half_table_daily(H, a0, a1), half_table_daily(H, b0, b1)
    j = a.join(b.drop("closed"), on="sym", suffix="_2")
    return j.filter((pl.col("n") >= f1) & (pl.col("n_2") >= f2) & (pl.col("turn") > 0) & (pl.col("turn_2") > 0) & (pl.col("age") > 0)
                    & (pl.col("age_2") > 0) & pl.col("b").is_finite() & pl.col("b_2").is_finite() & pl.col("lsig").is_finite()
                    & pl.col("lsig_2").is_finite()).sort("sym")


def controls(j: pl.DataFrame, turn: str = "turn", sfx: str = "") -> np.ndarray:
    return np.column_stack([np.log(j[f"{turn}{sfx}"].to_numpy()), j[f"lsig{sfx}"].to_numpy(), np.log(j[f"age{sfx}"].to_numpy())])


# ============================================================================ BN1H
def bn_symbols() -> list[str]:
    return sorted(p.stem for p in C.BN1H.glob("*.parquet") if p.stem not in C.PEGGED)


def bn_bars(sym: str, screen: bool = True) -> tuple[pl.DataFrame, dict]:
    """bn1h main file + refresh bars after its last bar (stresscorr.data.read_bn1h), bars opening before BN_END; with
    screen, bars inside filler runs of >= 3 hours (or with a non-positive close) removed (stresscorr.data.valid_bars)."""
    from ai_trader.research.stresscorr.data import read_bn1h, valid_bars

    df, info = read_bn1h(sym)
    df = df.filter(pl.col("ts") < C.BN_END)
    info["rows"] = df.height
    info["first_ms"] = int(df["ts"].min()) if df.height else None
    if screen and df.height:
        v = valid_bars(df)
        info["removed"] = int((~v).sum())
        df = df.filter(pl.Series(v))
    return df, info


def coin_daily_from_bars(raw: pl.DataFrame, sym: str, launch_ms: int | None, end_ms: int) -> pl.DataFrame:
    """sigaud.data.coin_daily with the bars and the panel end as arguments (same code path, same columns): daily 00:00 UTC
    origins t with a valid house 1h sigma at t; s1, full, rv (sum of the 24 squared 1h log returns when full), qv, n_h,
    age_d, first_ms."""
    from ai_trader.research.sigaud.data import house_series

    raw = raw.select("ts", "open", "high", "low", "close", "qv").sort("ts").unique("ts", keep="last").sort("ts")
    if raw.height < 24 * 40:
        return pl.DataFrame()
    s = house_series(raw)
    ev, ret, sig, v = s["ev"], s["ret"], s["sig"], s["valid"]
    if len(ev) == 0 or not v.any():
        return pl.DataFrame()
    first_ms = int(raw["ts"][0])
    cv = np.r_[0, np.cumsum(v.astype(np.int64))]
    pos = {int(t): i for i, t in enumerate(ev)}
    qts = raw["ts"].to_numpy().astype(np.int64)
    qv = raw["qv"].fill_null(0.0).to_numpy().astype(float)
    qcs = np.r_[0.0, np.cumsum(qv)]
    d0 = -(-int(ev[0]) // C.DAY) * C.DAY
    rows = {k: [] for k in ("t", "s1", "full", "rv", "qv", "n_h")}
    for t in range(d0, end_ms - C.DAY + 1, C.DAY):
        i = pos.get(t)
        if i is None or not v[i]:
            continue
        j = i + 24
        full = bool(j <= len(ev) and int(ev[j - 1]) == t + 23 * C.H1 and v[i:j].all())
        rv = float(np.sum(ret[i:j] ** 2)) if full else float("nan")
        a, b = np.searchsorted(qts, t), np.searchsorted(qts, t + C.DAY)
        rows["t"].append(t)
        rows["s1"].append(float(sig[i]))
        rows["full"].append(full)
        rows["rv"].append(rv)
        rows["qv"].append(float(qcs[b] - qcs[a]))
        rows["n_h"].append(int(cv[i]))
    df = pl.DataFrame(rows, schema={"t": pl.Int64, "s1": pl.Float64, "full": pl.Boolean, "rv": pl.Float64, "qv": pl.Float64, "n_h": pl.Int64})
    age = (df["t"].to_numpy() - launch_ms) / C.DAY if launch_ms is not None else np.full(df.height, np.nan)
    df = df.with_columns(pl.lit(sym).alias("sym"), pl.Series("age_d", age, dtype=pl.Float64), pl.lit(first_ms).alias("first_ms"))
    return df.select("sym", "t", "s1", "full", "rv", "qv", "n_h", "age_d", "first_ms")


def bybit_launches(symbols: list[str]) -> dict[str, tuple[int | None, str]]:
    from ai_trader.research.stoptail.common import launch_sources
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '400MB'")
    lk.con.execute("SET threads = 1")
    return launch_sources(symbols, LAUNCH_AS_OF, lk)


def build_bn_daily() -> dict:
    """data/research/vovrep/bn_daily.parquet over the bn1h symbols (screened bars). Listing = min(first bn1h bar, Bybit
    listing time); columns as SIGAUD's daily table plus first_bn_ms (the first unscreened bn1h bar) and launch_src."""
    syms = bn_symbols()
    L = bybit_launches(syms)
    parts, infos = [], []
    for k, s in enumerate(syms):
        df, info = bn_bars(s, screen=True)
        if not df.height:
            infos.append(info | {"sym": s, "daily_rows": 0})
            continue
        fb = int(info["first_ms"])
        by = L.get(s, (None, "missing"))[0]
        launch = min(fb, int(by)) if by is not None else fb
        src = "bybit" if (by is not None and int(by) < fb) else "first_bn1h_bar"
        d = coin_daily_from_bars(df, s, launch, C.BN_END)
        if d.height:
            parts.append(d.with_columns(pl.lit(fb).alias("first_bn_ms"), pl.lit(src).alias("launch_src")))
        infos.append(info | {"sym": s, "daily_rows": d.height, "launch_src": src})
        if k % 30 == 0:
            C.log(f"bn daily {k}/{len(syms)} {s}")
            gc.collect()
    D = pl.concat(parts)
    D.write_parquet(C.guard(BN_DAILY), compression="zstd")
    return {"rows": D.height, "symbols": int(D["sym"].n_unique()), "full_rows": int(D["full"].sum()), "sha256": C.sha_file(BN_DAILY),
            "per_coin": infos}


def load_bn_daily(sha: str | None = None) -> pl.DataFrame:
    if sha is not None and C.sha_file(BN_DAILY) != sha:
        raise SystemExit("VOVREP: bn_daily.parquet does not match premise.json (RB-1)")
    return pl.read_parquet(BN_DAILY).with_columns(pl.col("age_d").fill_nan(None))


def bn_units(D: pl.DataFrame, h1: tuple[int, int], h2: tuple[int, int], age_col: str = "age_d") -> pl.DataFrame:
    """sigaud.run.half_table on full origins with a listing time, then SIGAUD's eligibility: >= 30 full origins in each half,
    positive turnover and age."""
    from ai_trader.research.sigaud.run import half_table

    F = D.filter(pl.col("full") & pl.col(age_col).is_not_null())
    if age_col != "age_d":
        F = F.with_columns(pl.col(age_col).alias("age_d"))
    a, b = half_table(F, *h1), half_table(F, *h2)
    j = a.join(b, on="sym", suffix="_2")
    return j.filter((pl.col("n") >= C.MIN_ORIGINS_HALF) & (pl.col("n_2") >= C.MIN_ORIGINS_HALF) & (pl.col("qv") > 0) & (pl.col("qv_2") > 0)
                    & (pl.col("age") > 0) & (pl.col("age_2") > 0)).sort("sym")


def bn_is_halves(lo: int, split: int) -> tuple[tuple[int, int], tuple[int, int]]:
    return (lo, split), (split, C.CUT)


def read_json(p) -> dict:
    return json.loads(open(p, encoding="utf-8").read())
