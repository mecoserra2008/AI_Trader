"""CRYSESS panels (frozen at the premise commit).

Bars: data/research/casclong/by1h (sigaud.data.by1h_bars) through SIGAUD's house path at 1h (sigaud.data.house_series =
tailx.data.house_frame + standardise: research.frame's price-sanity filter, a 30-day listing burn-in from the coin's first bar,
robust_bc sigma; the sigma of bar b is sigma_rbc_next of the row before; a bar is valid iff return and sigma are finite, sigma
> 0 and the previous row closes at b's open; z = return / sigma). Universe: SIGAUD's daily-table coins (by1h minus TradFi types
and SPYUSDT; delisted perps kept as crypto) minus the pegged tokens.

Per coin two tables (valid bars only):
- days: one row per NYSE trading day (ET date): open_z = |z| of the bar opening 09:00 ET (NaN if not valid), plc_z = |z| of the
  bar opening 03:00 ET (power pilot only), day_n / day_r2 = valid bars of the ET date and their sum of squared log returns,
  cash_n / cash_r2 = the same over the us_cash bars (bars opening 10:00 .. 15:00 ET; 10:00 .. 12:00 on early closes),
  o7_n / o7_r2 over the bars opening 09:00 .. 15:00 ET (arm), pb_n / pb_r2 over the bars opening 00:00 .. 05:00 ET (power pilot
  only); d_lo / d_hi = 00:00 ET of the date and of the next date (UTC ms); mon, early.
- halves: per coin and window key (IS1, IS2, HO1, HO2, LW1): n_all / zsum_all = valid bars with open in the window and their sum
  of |z|; asia_n / asia_zsum = the same over the bars opening 01:00 UTC on a UTC weekday (arm).
The Binance arm builds the same tables from bn1h (vovrep.data.bn_bars: main file + refresh, filler runs removed) on SIGAUD's
halves.
"""

from __future__ import annotations

import gc

import numpy as np
import polars as pl

from ai_trader.research.crysess import common as C

DAYS = C.OUT / "days.parquet"
HALVES_T = C.OUT / "halves.parquet"
DAYS_BN = C.OUT / "days_bn.parquet"
HALVES_BN = C.OUT / "halves_bn.parquet"
DAY_SCHEMA = {"sym": pl.Utf8, "eday": pl.Int64, "d_lo": pl.Int64, "d_hi": pl.Int64, "mon": pl.Boolean, "early": pl.Boolean,
              "open_z": pl.Float64, "plc_z": pl.Float64, "day_n": pl.Int64, "day_r2": pl.Float64, "cash_n": pl.Int64, "cash_r2": pl.Float64,
              "o7_n": pl.Int64, "o7_r2": pl.Float64, "pb_n": pl.Int64, "pb_r2": pl.Float64}


def windows() -> dict[str, tuple[int, int]]:
    (a, b), (c, d) = C.HALVES["IS"], C.HALVES["HO"]
    return {"IS1": a, "IS2": b, "HO1": c, "HO2": d, "LW1": C.L_W1}


def universe() -> list[str]:
    """SIGAUD's daily-table coins minus the pegged tokens and SPYUSDT."""
    s = pl.read_parquet(C.SIGAUD_OUT / "daily.parquet", columns=["sym"])["sym"].unique().to_list()
    return sorted(x for x in s if x not in C.PEGGED and x not in C.EXCLUDED)


def coin_tables(sym: str, s: dict[str, np.ndarray], wins: dict[str, tuple[int, int]] | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The days and halves tables of one coin from its house series s (ev, ret, z, valid)."""
    v = np.asarray(s["valid"], bool)
    ev = np.asarray(s["ev"], np.int64)[v]
    if len(ev) == 0:
        return pl.DataFrame(schema=DAY_SCHEMA), pl.DataFrame()
    ret, az = np.asarray(s["ret"], float)[v], np.abs(np.asarray(s["z"], float)[v])
    L = C.labels(ev)
    B = pl.DataFrame({"ev": ev, "eday": L["eday"], "h": L["et_hour"].astype(np.int64), "nyse": L["nyse"], "early": L["early"],
                      "mon": L["wd"] == 1, "cash": L["cash"], "open": L["open"], "az": az, "r2": ret ** 2,
                      "asia": (L["utc_hour"] == C.ASIA_UTC_HOUR) & (L["utc_wd"] <= 5)})
    N = B.filter(pl.col("nyse"))
    days = N.group_by("eday").agg(
        pl.col("mon").first(), pl.col("early").first(),
        pl.col("az").filter(pl.col("open")).first().alias("open_z"),
        pl.col("az").filter(pl.col("h") == C.PLACEBO_ET_HOUR).first().alias("plc_z"),
        pl.len().cast(pl.Int64).alias("day_n"), pl.col("r2").sum().alias("day_r2"),
        pl.col("cash").sum().cast(pl.Int64).alias("cash_n"), pl.col("r2").filter(pl.col("cash")).sum().alias("cash_r2"),
        ((pl.col("h") >= 9) & (pl.col("h") <= 15)).sum().cast(pl.Int64).alias("o7_n"),
        pl.col("r2").filter((pl.col("h") >= 9) & (pl.col("h") <= 15)).sum().alias("o7_r2"),
        ((pl.col("h") >= C.PLACEBO_BLOCK[0]) & (pl.col("h") < C.PLACEBO_BLOCK[1])).sum().cast(pl.Int64).alias("pb_n"),
        pl.col("r2").filter((pl.col("h") >= C.PLACEBO_BLOCK[0]) & (pl.col("h") < C.PLACEBO_BLOCK[1])).sum().alias("pb_r2")).sort("eday")
    ed = days["eday"].to_numpy()
    days = days.with_columns(pl.lit(sym).alias("sym"), pl.Series("d_lo", [C.eday_start_ms(int(x)) for x in ed], dtype=pl.Int64),
                             pl.Series("d_hi", [C.eday_start_ms(int(x) + 1) for x in ed], dtype=pl.Int64))
    days = days.with_columns(pl.col("open_z").fill_null(float("nan")), pl.col("plc_z").fill_null(float("nan"))).select(list(DAY_SCHEMA))
    rows = []
    for k, (lo, hi) in (wins or windows()).items():
        m = (ev >= lo) & (ev < hi)
        a = m & B["asia"].to_numpy()
        rows.append({"sym": sym, "win": k, "n_all": int(m.sum()), "zsum_all": float(az[m].sum()), "asia_n": int(a.sum()), "asia_zsum": float(az[a].sum())})
    return days.cast(DAY_SCHEMA), pl.DataFrame(rows)


def build_by1h(limit: int | None = None) -> dict:
    """data/research/crysess/{days,halves}.parquet over the universe (one coin at a time)."""
    from ai_trader.research.sigaud.data import by1h_bars, house_series

    syms = universe()
    if limit:
        syms = syms[:limit]
    dd, hh, info = [], [], {"coins": len(syms), "no_valid": []}
    for k, sym in enumerate(syms):
        s = house_series(by1h_bars(sym))
        d, h = coin_tables(sym, s)
        if d.height == 0:
            info["no_valid"].append(sym)
            continue
        dd.append(d)
        hh.append(h)
        if k % 100 == 0:
            C.log(f"by1h {k}/{len(syms)} {sym}")
            gc.collect()
    D, H = pl.concat(dd), pl.concat(hh)
    D.write_parquet(C.guard(DAYS), compression="zstd")
    H.write_parquet(C.guard(HALVES_T), compression="zstd")
    return info | {"day_rows": D.height, "coins_with_days": int(D["sym"].n_unique()), "days_sha256": C.sha_file(DAYS), "halves_sha256": C.sha_file(HALVES_T)}


def build_bn() -> dict:
    """data/research/crysess/{days_bn,halves_bn}.parquet over the bn1h symbols (Binance arm; screened bars)."""
    from ai_trader.research.sigaud.data import house_series
    from ai_trader.research.vovrep.data import bn_bars, bn_symbols

    syms = [s for s in bn_symbols() if s not in C.PEGGED and s not in C.EXCLUDED]
    wins = {k: v for k, v in windows().items() if k != "LW1"}
    dd, hh = [], []
    for k, sym in enumerate(syms):
        df, _ = bn_bars(sym, screen=True)
        if df.height < 24 * 40:
            continue
        s = house_series(df.select("ts", "open", "high", "low", "close", "qv").sort("ts").unique("ts", keep="last").sort("ts"))
        d, h = coin_tables(sym, s, wins)
        if d.height:
            dd.append(d)
            hh.append(h)
        if k % 30 == 0:
            C.log(f"bn {k}/{len(syms)} {sym}")
            gc.collect()
    D, H = pl.concat(dd), pl.concat(hh)
    D.write_parquet(C.guard(DAYS_BN), compression="zstd")
    H.write_parquet(C.guard(HALVES_BN), compression="zstd")
    return {"coins": len(syms), "coins_with_days": int(D["sym"].n_unique()), "day_rows": D.height, "days_sha256": C.sha_file(DAYS_BN),
            "halves_sha256": C.sha_file(HALVES_BN)}


def load(path, sha: str | None = None) -> pl.DataFrame:
    if sha is not None and C.sha_file(path) != sha:
        raise SystemExit(f"CRYSESS: {path} does not match premise.json (RB-1)")
    return pl.read_parquet(path)


# ============================================================================ half statistics (frozen)
def open_half(Dy: pl.DataFrame, Hv: pl.DataFrame, win: str, lo: int, hi: int) -> pl.DataFrame:
    """Per coin: n_open and g = mean open |z| over valid open bars opening in [lo, hi) (the open bar opens at d_lo + 9 h);
    n_mon / g_mon (Monday opens); other = mean |z| of the window's other valid bars; n_asia / g_asia (weekday 01:00 UTC bars);
    n_plc / g_plc (03:00 ET bar; power pilot only)."""
    d = Dy.filter((pl.col("d_lo") + 9 * C.H1 >= lo) & (pl.col("d_lo") + 9 * C.H1 < hi))
    op = d.filter(pl.col("open_z").is_not_nan()).group_by("sym").agg(
        pl.len().alias("n_open"), pl.col("open_z").mean().alias("g"), pl.col("open_z").sum().alias("g_sum"),
        pl.col("open_z").filter(pl.col("mon")).count().alias("n_mon"), pl.col("open_z").filter(pl.col("mon")).mean().alias("g_mon"))
    pc = Dy.filter((pl.col("d_lo") + C.PLACEBO_ET_HOUR * C.H1 >= lo) & (pl.col("d_lo") + C.PLACEBO_ET_HOUR * C.H1 < hi) & pl.col("plc_z").is_not_nan()).group_by("sym").agg(
        pl.len().alias("n_plc"), pl.col("plc_z").mean().alias("g_plc"))
    hv = Hv.filter(pl.col("win") == win).select("sym", "n_all", "zsum_all", "asia_n", "asia_zsum")
    j = op.join(hv, on="sym", how="left").join(pc, on="sym", how="left")
    return j.with_columns(((pl.col("zsum_all") - pl.col("g_sum")) / (pl.col("n_all") - pl.col("n_open"))).alias("other"),
                          pl.col("asia_n").alias("n_asia"), (pl.col("asia_zsum") / pl.col("asia_n")).alias("g_asia")).drop("g_sum", "zsum_all", "asia_zsum", "asia_n")


def share_half(Dy: pl.DataFrame, lo: int, hi: int) -> pl.DataFrame:
    """Per coin over full NYSE days inside [lo, hi) (all 24 bars of the ET date valid, not an early close, day variance > 0):
    n_days, u = mean daily share of the us_cash bars' squared returns in the day's, u7 (bars 09:00 .. 15:00 ET), L = ln(sum
    cash / sum day), u_pb (bars 00:00 .. 05:00 ET; power pilot only)."""
    d = Dy.filter((pl.col("d_lo") >= lo) & (pl.col("d_hi") <= hi) & (pl.col("day_n") == 24) & ~pl.col("early") & (pl.col("day_r2") > 0))
    return d.group_by("sym").agg(pl.len().alias("n_days"), (pl.col("cash_r2") / pl.col("day_r2")).mean().alias("u"),
                                 (pl.col("o7_r2") / pl.col("day_r2")).mean().alias("u7"),
                                 (pl.col("cash_r2").sum() / pl.col("day_r2").sum()).log().alias("L"),
                                 (pl.col("pb_r2") / pl.col("day_r2")).mean().alias("u_pb"))


def controls_half(F: pl.DataFrame, lo: int, hi: int) -> pl.DataFrame:
    """SIGAUD's half table (sigaud.run.half_table) on full origins with a listing time: n (origins), b, b_level, qv, lsig, age."""
    from ai_trader.research.sigaud.run import half_table

    return half_table(F, lo, hi)


def sigaud_frame(path=None) -> pl.DataFrame:
    D = pl.read_parquet(path or (C.SIGAUD_OUT / "daily.parquet")).with_columns(pl.col("age_d").fill_nan(None))
    return D.filter(pl.col("full") & pl.col("age_d").is_not_null() & ~pl.col("sym").is_in(sorted(C.PEGGED | C.EXCLUDED)))


def half_stats(Dy: pl.DataFrame, Hv: pl.DataFrame, F: pl.DataFrame, win: str, lo: int, hi: int) -> pl.DataFrame:
    c = controls_half(F, lo, hi)
    return c.join(open_half(Dy, Hv, win, lo, hi), on="sym", how="inner").join(share_half(Dy, lo, hi), on="sym", how="left")


def units(Dy: pl.DataFrame, Hv: pl.DataFrame, F: pl.DataFrame, seg: str, share: bool = False, wins: tuple[str, str] | None = None,
          halves: tuple | None = None) -> pl.DataFrame:
    """Coins eligible in both halves of a segment: SIGAUD's rule (>= 30 full origins, positive turnover and age), >= 30 valid
    open bars, finite g and controls; with share also >= 30 full NYSE days and finite u. Half-2 columns carry the suffix _2."""
    (a0, a1), (b0, b1) = halves or C.HALVES[seg]
    w1, w2 = wins or (f"{seg}1", f"{seg}2")
    a, b = half_stats(Dy, Hv, F, w1, a0, a1), half_stats(Dy, Hv, F, w2, b0, b1)
    j = a.join(b, on="sym", suffix="_2")
    j = j.filter((pl.col("n") >= C.MIN_ORIGINS_HALF) & (pl.col("n_2") >= C.MIN_ORIGINS_HALF) & (pl.col("qv") > 0) & (pl.col("qv_2") > 0)
                 & (pl.col("age") > 0) & (pl.col("age_2") > 0) & (pl.col("n_open") >= C.MIN_OPENS) & (pl.col("n_open_2") >= C.MIN_OPENS)
                 & pl.col("g").is_finite() & pl.col("g_2").is_finite() & pl.col("b").is_finite() & pl.col("b_2").is_finite()
                 & pl.col("lsig").is_finite() & pl.col("lsig_2").is_finite() & pl.col("other").is_finite() & pl.col("other_2").is_finite())
    if share:
        j = j.filter((pl.col("n_days") >= C.MIN_DAYS) & (pl.col("n_days_2") >= C.MIN_DAYS) & pl.col("u").is_finite() & pl.col("u_2").is_finite())
    return j.sort("sym")


def X_open(j: pl.DataFrame, sfx: str = "", cols: tuple[str, ...] = ("b", "lqv", "lsig", "lage", "other")) -> np.ndarray:
    """TRT-USOPEN-CRY's controls: SIGAUD's b, ln mean daily turnover, mean ln s24, ln mean age, the coin-half's other-hour mean
    |z| (column subsets for the arms)."""
    m = {"b": lambda: j[f"b{sfx}"].to_numpy(), "lqv": lambda: np.log(j[f"qv{sfx}"].to_numpy()), "lsig": lambda: j[f"lsig{sfx}"].to_numpy(),
         "lage": lambda: np.log(j[f"age{sfx}"].to_numpy()), "other": lambda: j[f"other{sfx}"].to_numpy(), "g": lambda: j[f"g{sfx}"].to_numpy(),
         "u_pb": lambda: j[f"u_pb{sfx}"].to_numpy()}
    return np.column_stack([m[c]() for c in cols])


def X_share(j: pl.DataFrame, sfx: str = "", cols: tuple[str, ...] = ("lsig", "lqv", "lage", "g")) -> np.ndarray:
    """TRT-USHRVAR-CRY's controls: mean ln s24, ln mean daily turnover, ln mean age, the coin-half's US-open mean |z|."""
    return X_open(j, sfx, cols)
