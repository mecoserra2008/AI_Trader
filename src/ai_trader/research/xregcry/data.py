"""XREGCRY panels and builders (frozen at the premise commit).

REP-USHRVAR-XR tables. Bars: bn1h main file + refresh bars after its last bar, bars opening before 2026-12-28, filler runs of
>= 3 h removed (vovrep.data.bn_bars, screen=True), through SIGAUD's house path at 1h (sigaud.data.house_series: research.frame's
price-sanity filter, a 30-day listing burn-in from the coin's first bar, robust_bc sigma known at the bar's open; z = return /
sigma). Per coin two tables (valid bars only), CRYSESS's layout (crysess.data.coin_tables) on this module's 2020-2027 NYSE
calendar (common.labels):
- days: one row per NYSE trading day (ET date): open_z (|z| of the bar opening 09:00 ET), plc_z (03:00 ET bar; unused),
  day_n / day_r2, cash_n / cash_r2 (us_cash bars: 10:00 .. 15:00 ET opens; 10:00 .. 12:00 on early closes), o7_n / o7_r2
  (09:00 .. 15:00 ET), pb_n / pb_r2 (00:00 .. 05:00 ET, the Asia-block arm), d_lo / d_hi, mon, early;
- halves: per coin and block key (R1a, R1b, R2a, R2b): n_all / zsum_all (valid bars and their |z| sum), asia_n / asia_zsum
  (bars opening 01:00 UTC on a UTC weekday).
Controls: VOVREP's frozen bn_daily (SIGAUD's daily table rebuilt on the same bars; listing = min(first bn1h bar, Bybit listing))
through sigaud.run.half_table: n (full origins), b, qv, lsig (mean ln s24), age. Block statistics and eligibility are CRYSESS's
frozen crysess.data.half_stats / units with this module's blocks, plus the ideation's valid-bar floors (common.MIN_BARS).

Lake arm: the same tables from the lake's Bybit LAST 1h bars (turnover as quote volume) for the crypto symbols with bars before
2023, with daily controls from vovrep.data.coin_daily_from_bars and Bybit listing times (vovrep.data.bybit_launches).

OSA-CORR-2160 rows. STRESSCORR's Binance panel (stresscorr.data.build_panel('bn', all bn1h symbols, 2021-01-01, 2026-12-28):
grid log returns, filler-run bars invalid) and H-AUD-CORR's stress clock on bn1h BTC (stresscorr.data.stress_for). One row per
(Monday origin o, coin with >= 720 h of history at o): L = the live all-hour correlation over the 719 returns of bars opening in
[o - 719 h, o) (>= 300), L2160 = all-hour correlation over bars opening in [o - 2160 h, o) (>= 300), L1440 (arm, the same over
1,440 h), Yp = all-hour correlation over [o, o + 720 h) (arm), Y = stress-hour correlation over [o, o + 720 h) (H-AUD-CORR's
outcome, >= 30 stress pairs; only with with_target), nY, kY (BTC's stress / all variance ratio in the outcome window).
"""

from __future__ import annotations

import gc

import numpy as np
import polars as pl

from ai_trader.research.xregcry import common as C

DAYS_BN = C.OUT / "days_bn.parquet"
HALVES_BN = C.OUT / "halves_bn.parquet"
DAYS_LK = C.OUT / "days_lk.parquet"
HALVES_LK = C.OUT / "halves_lk.parquet"
DAILY_LK = C.OUT / "daily_lk.parquet"
REP_ROWS = C.OUT / "rep_rows.parquet"
DAY_SCHEMA = {"sym": pl.Utf8, "eday": pl.Int64, "d_lo": pl.Int64, "d_hi": pl.Int64, "mon": pl.Boolean, "early": pl.Boolean,
              "open_z": pl.Float64, "plc_z": pl.Float64, "day_n": pl.Int64, "day_r2": pl.Float64, "cash_n": pl.Int64, "cash_r2": pl.Float64,
              "o7_n": pl.Int64, "o7_r2": pl.Float64, "pb_n": pl.Int64, "pb_r2": pl.Float64}
PLACEBO_ET_HOUR = 3                        # = crysess.common.PLACEBO_ET_HOUR (kept so the days layout equals CRYSESS's)


def windows() -> dict[str, tuple[int, int]]:
    (a, b), (c, d) = C.ROWS["R1"], C.ROWS["R2"]
    return {"R1a": a, "R1b": b, "R2a": c, "R2b": d}


def bn_symbols() -> list[str]:
    """All bn1h files (vovrep.data.bn_symbols minus pegged tokens; bn1h holds none) minus SPYUSDT."""
    from ai_trader.research.vovrep.data import bn_symbols as _b

    return [s for s in _b() if s not in C.PEGGED and s not in C.EXCLUDED]


def share_universe() -> list[str]:
    """REP-USHRVAR-XR's coins: bn1h crypto minus D-BN1H-QA's six filler coins and the pegged tokens."""
    return [s for s in bn_symbols() if s not in C.FILLER_COINS]


# ============================================================================ CRYSESS's tables on the extended calendar
def coin_tables(sym: str, s: dict[str, np.ndarray], wins: dict[str, tuple[int, int]] | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:
    """crysess.data.coin_tables with common.labels (the 2020-2027 calendar): the days and halves tables of one coin from its
    house series s (ev, ret, z, valid)."""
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
    a0, a1 = C.ASIA_BLOCK
    days = N.group_by("eday").agg(
        pl.col("mon").first(), pl.col("early").first(),
        pl.col("az").filter(pl.col("open")).first().alias("open_z"),
        pl.col("az").filter(pl.col("h") == PLACEBO_ET_HOUR).first().alias("plc_z"),
        pl.len().cast(pl.Int64).alias("day_n"), pl.col("r2").sum().alias("day_r2"),
        pl.col("cash").sum().cast(pl.Int64).alias("cash_n"), pl.col("r2").filter(pl.col("cash")).sum().alias("cash_r2"),
        ((pl.col("h") >= 9) & (pl.col("h") <= 15)).sum().cast(pl.Int64).alias("o7_n"),
        pl.col("r2").filter((pl.col("h") >= 9) & (pl.col("h") <= 15)).sum().alias("o7_r2"),
        ((pl.col("h") >= a0) & (pl.col("h") < a1)).sum().cast(pl.Int64).alias("pb_n"),
        pl.col("r2").filter((pl.col("h") >= a0) & (pl.col("h") < a1)).sum().alias("pb_r2")).sort("eday")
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


def build_bn(symbols: list[str] | None = None, path_days=DAYS_BN, path_halves=HALVES_BN) -> dict:
    """data/research/xregcry/{days_bn,halves_bn}.parquet over every bn1h symbol (filler coins kept in the tables, excluded at
    the unit step); the build is CRYSESS's build_bn on the extended calendar and this module's blocks."""
    from ai_trader.research.sigaud.data import house_series
    from ai_trader.research.vovrep.data import bn_bars

    syms = symbols or bn_symbols()
    dd, hh, info = [], [], {"coins": len(syms), "short": []}
    for k, sym in enumerate(syms):
        df, _ = bn_bars(sym, screen=True)
        if df.height < 24 * 40:
            info["short"].append(sym)
            continue
        s = house_series(df.select("ts", "open", "high", "low", "close", "qv").sort("ts").unique("ts", keep="last").sort("ts"))
        d, h = coin_tables(sym, s)
        if d.height:
            dd.append(d)
            hh.append(h)
        if k % 30 == 0:
            C.log(f"bn {k}/{len(syms)} {sym}")
            gc.collect()
    D, H = pl.concat(dd), pl.concat(hh)
    D.write_parquet(C.guard(path_days), compression="zstd")
    H.write_parquet(C.guard(path_halves), compression="zstd")
    return info | {"coins_with_days": int(D["sym"].n_unique()), "day_rows": D.height, "days_sha256": C.sha_file(path_days),
                   "halves_sha256": C.sha_file(path_halves)}


def bn_frame() -> pl.DataFrame:
    """VOVREP's frozen bn_daily (full origins with a listing time), pegged tokens and SPYUSDT out (= crysess.premise._bn_frame)."""
    return pl.read_parquet(C.VOVREP_OUT / "bn_daily.parquet").with_columns(pl.col("age_d").fill_nan(None)).filter(
        pl.col("full") & pl.col("age_d").is_not_null() & ~pl.col("sym").is_in(sorted(C.PEGGED | C.EXCLUDED)))


def load(path, sha: str | None = None) -> pl.DataFrame:
    if sha is not None and C.sha_file(path) != sha:
        raise SystemExit(f"XREGCRY: {path} does not match premise.json (RB-1)")
    return pl.read_parquet(path)


def units(Dy: pl.DataFrame, Hv: pl.DataFrame, F: pl.DataFrame, row: str, universe: list[str] | None = None,
          min_bars: int | None = None) -> pl.DataFrame:
    """Coins eligible in both blocks of a row: CRYSESS's frozen rule (crysess.data.units with share=True: >= 30 full origins,
    positive turnover and age, >= 30 valid open bars, >= 30 full NYSE days, finite g, b, lsig, other, u) on this module's blocks,
    plus >= MIN_BARS[row] valid bars in each block; restricted to `universe` (default: share_universe()). Block-2 columns carry
    the suffix _2."""
    from ai_trader.research.crysess.data import units as cu

    j = cu(Dy, Hv, F, row, share=True, wins=(f"{row}a", f"{row}b"), halves=C.ROWS[row])
    mb = C.MIN_BARS[row] if min_bars is None else min_bars
    uni = set(universe if universe is not None else share_universe())
    return j.filter((pl.col("n_all") >= mb) & (pl.col("n_all_2") >= mb) & pl.col("sym").is_in(sorted(uni))).sort("sym")


def X(j: pl.DataFrame, sfx: str = "", cols: tuple[str, ...] = C.SHARE_COLS) -> np.ndarray:
    """Control matrix: lsig (mean ln s24), lqv (ln mean daily turnover), lage (ln mean age), g (open-hour mean |z|), other
    (mean |z| over the block's other valid bars), u_pb (the 00:00 .. 05:00 ET share; arm), b (SIGAUD's b; arm)."""
    m = {"lsig": lambda: j[f"lsig{sfx}"].to_numpy(), "lqv": lambda: np.log(j[f"qv{sfx}"].to_numpy()), "lage": lambda: np.log(j[f"age{sfx}"].to_numpy()),
         "g": lambda: j[f"g{sfx}"].to_numpy(), "other": lambda: j[f"other{sfx}"].to_numpy(), "u_pb": lambda: j[f"u_pb{sfx}"].to_numpy(),
         "b": lambda: j[f"b{sfx}"].to_numpy()}
    return np.column_stack([m[c]() for c in cols]).astype(float)


# ============================================================================ lake arm (Bybit LAST 1h)
def lake_symbols(before_ms: int = C.ms(2023, 1, 1)) -> list[str]:
    """Crypto symbols (instruments symbol_type '' or innovation, linear; pegged tokens and SPYUSDT out) with Bybit LAST 1h
    bars in the lake opening before `before_ms`."""
    from datetime import UTC, datetime

    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '400MB'")
    lk.con.execute("SET threads = 1")
    asof = datetime(2026, 12, 30, 6, 0, tzinfo=UTC)
    inst = lk.read_asof("instruments", asof, columns=["symbol", "category", "symbol_type"]).filter(pl.col("category") == "linear")
    ty = dict(zip(inst["symbol"].to_list(), inst["symbol_type"].to_list(), strict=True))
    b = lk.read_asof("bars", asof, start=datetime(2020, 1, 1, tzinfo=UTC), end=C.dt(before_ms),
                     filters={"venue": "bybit", "price_type": "last", "freq": "1h"}, columns=["symbol", "event_ts"])
    s = sorted(b["symbol"].unique().to_list())
    return [x for x in s if ty.get(x) in ("", "innovation") and x not in C.PEGGED and x not in C.EXCLUDED]


def lake_bars(sym: str, lk=None) -> pl.DataFrame:
    """The lake's Bybit LAST 1h bars of one symbol (Lake.read_asof at 2026-12-30 06:00 UTC), bars opening 2020-11-01 .. before
    2026-12-28, as ts / open / high / low / close / qv (turnover)."""
    from datetime import UTC, datetime

    from ai_trader.storage.lake import Lake

    lk = lk or Lake()
    b = lk.read_asof("bars", datetime(2026, 12, 30, 6, 0, tzinfo=UTC), symbols=[sym], start=datetime(2020, 11, 1, tzinfo=UTC), end=C.dt(C.BN_END),
                     filters={"venue": "bybit", "price_type": "last", "freq": "1h"}, columns=["event_ts", "open", "high", "low", "close", "turnover"])
    b = b.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ts")).filter(pl.col("ts") < C.BN_END)
    return b.select("ts", "open", "high", "low", "close", pl.col("turnover").alias("qv")).sort("ts").unique("ts", keep="last").sort("ts")


def build_lake(symbols: list[str]) -> dict:
    """days_lk / halves_lk / daily_lk over the lake arm's symbols (one at a time)."""
    from ai_trader.research.sigaud.data import house_series
    from ai_trader.research.vovrep.data import bybit_launches, coin_daily_from_bars
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '400MB'")
    lk.con.execute("SET threads = 1")
    launch = bybit_launches(symbols)
    dd, hh, ff, info = [], [], [], {"symbols": len(symbols), "short": [], "launch_src": {}}
    for sym in symbols:
        raw = lake_bars(sym, lk)
        if raw.height < 24 * 40:
            info["short"].append(sym)
            continue
        s = house_series(raw)
        d, h = coin_tables(sym, s)
        l0 = launch.get(sym, (None, "missing"))
        fb = int(raw["ts"][0])
        lt = min(fb, int(l0[0])) if l0[0] is not None else fb
        info["launch_src"][sym] = "bybit" if (l0[0] is not None and int(l0[0]) < fb) else "first_lake_bar"
        f = coin_daily_from_bars(raw, sym, lt, C.BN_END)
        if d.height and f.height:
            dd.append(d)
            hh.append(h)
            ff.append(f)
        gc.collect()
    D, H, F = pl.concat(dd), pl.concat(hh), pl.concat(ff)
    D.write_parquet(C.guard(DAYS_LK), compression="zstd")
    H.write_parquet(C.guard(HALVES_LK), compression="zstd")
    F.write_parquet(C.guard(DAILY_LK), compression="zstd")
    return info | {"coins": int(D["sym"].n_unique()), "days_sha256": C.sha_file(DAYS_LK), "halves_sha256": C.sha_file(HALVES_LK),
                   "daily_sha256": C.sha_file(DAILY_LK)}


def lake_frame(sha: str | None = None) -> pl.DataFrame:
    return load(DAILY_LK, sha).with_columns(pl.col("age_d").fill_nan(None)).filter(pl.col("full") & pl.col("age_d").is_not_null())


# ============================================================================ OSA-CORR-2160 rows (frozen)
def bn_panel() -> dict:
    """STRESSCORR's Binance panel (stresscorr.run.bn_inputs without writes): every bn1h symbol, 2021-01-01 .. 2026-12-28."""
    from ai_trader.research.stresscorr import data as SD

    return SD.build_panel("bn", SD.bn_universe(), C.ms(2021, 1, 1), C.BN_END)


def stress(P: dict) -> np.ndarray:
    from ai_trader.research.stresscorr.data import stress_for

    return stress_for(P)


def osa_rows(P: dict, st: np.ndarray, lo: int, hi: int, with_target: bool) -> pl.DataFrame:
    """One row per (Monday origin o in [lo, hi), coin with >= 720 h of history at o) as the module docstring; requires 2,160 h
    of grid before o and 720 h after it."""
    from ai_trader.research.stresscorr.data import _var_ratio, mondays, pair_counts, pearson_cols

    ts, R = P["ts"], P["R"]
    T = len(ts)
    cols = list(range(1, len(P["symbols"])))
    yb = R[:, 0]
    rows = []
    for o in mondays(lo, hi):
        i = int(np.searchsorted(ts, o))
        if i >= T or ts[i] != o or i - C.L_LONG < 0 or i + C.CORR_W > T:
            continue
        js = [j for j in cols if P["first"][j] <= i - C.CORR_W]
        if not js:
            continue
        Wl = R[i - C.CORR_W + 1:i]
        L, nL = pearson_cols(Wl[:, js], Wl[:, 0], C.CORR_MIN_OBS)
        a = i - C.L_LONG
        L2, n2 = pearson_cols(R[a:i][:, js], yb[a:i], C.CORR_MIN_OBS)
        a1 = i - C.L_ARM
        L1, _ = pearson_cols(R[a1:i][:, js], yb[a1:i], C.CORR_MIN_OBS)
        k = i + C.CORR_W
        sy = st[i:k]
        Xy = R[i:k][:, js][sy]
        nY = pair_counts(Xy, yb[i:k][sy])
        Yp, _ = pearson_cols(R[i:k][:, js], yb[i:k], C.CORR_MIN_OBS)
        Y = pearson_cols(Xy, yb[i:k][sy], C.MIN_STRESS_Y)[0] if with_target else np.full(len(js), np.nan)
        kY = _var_ratio(yb[i:k], sy)
        for q, j in enumerate(js):
            rows.append((int(o), P["symbols"][j], float(L[q]), int(nL[q]), float(L2[q]), int(n2[q]), float(L1[q]), float(Yp[q]), float(Y[q]),
                         int(nY[q]), kY, int(sy.sum())))
    return pl.DataFrame(rows, schema=["origin", "sym", "L", "nL", "L2160", "n2160", "L1440", "Yp", "Y", "nY", "kY", "btc_stress_Y"], orient="row")


def per_origin(e: pl.DataFrame, pred: str, base: str = "L", y: str = "Y") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per origin (time order, >= MIN_COINS coins with pred, base and y all finite): Spearman(pred, y) and Spearman(base, y)
    (stresscorr.run._per_origin's construction)."""
    from ai_trader.research.stresscorr.common import spearman

    a, b, o = [], [], []
    for (org,), g in sorted(e.group_by("origin"), key=lambda x: x[0][0]):
        g = g.filter(pl.col(pred).is_not_nan() & pl.col(base).is_not_nan() & pl.col(y).is_not_nan())
        if g.height < C.MIN_COINS:
            continue
        a.append(spearman(g[pred].to_numpy(), g[y].to_numpy()))
        b.append(spearman(g[base].to_numpy(), g[y].to_numpy()))
        o.append(org)
    return np.array(o), np.array(a), np.array(b)
