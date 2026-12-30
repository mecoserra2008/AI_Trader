"""TFLATE data: per-symbol half tables for the pre-market and close-hour traits, the lake TradFi panel for the 2027 later
reads (bars table, SIGAUD daily table, day counts) and SESSIG-style first-passage origins for MEC-TFPREOPEN-L.

Definitions (fixed before any statistic; frozen at the premise commit):
  bars table B: TFTRAIT's bars_screen layout (sym, ev, z, r2, s2, sess, open) of VALID screened bars (filler runs of >= 3
    hours removed, house sigma = tfrisk.dchecks.house_sigma_series with the 30-day listing burn-in, z = log return / the sigma
    known at the bar open), plus ET labels from tflate.common.hour_labels (et_hour, nyse, early, mon);
  pre-market bars: et_hour in (6, 7, 8) on an NYSE trading day, i.e. the bars opening 06:00, 07:00 and 08:00 ET (06:00-09:00);
  US-open bar: et_hour 9 on an NYSE trading day (TRT-TFGAP's, it contains the 09:30 open);
  close bar: et_hour 15 on a full NYSE trading day (early-close days excluded: their 15:00 bar is after the 13:00 close);
  post-close bar: et_hour 16 on a full NYSE trading day;
  L_cash: ln(sum r^2 / sum sigma^2) over the half's valid us_cash bars (TFTRAIT's); L_cash_x: the same without the close bars
    (et_hour 15), so the close-hour control never contains the target bar;
  dead: a symbol-half whose removed-hour share exceeds 20 % (TFTRAIT's _dead_parts).
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.tflate import common as C
from ai_trader.research.tftrait import common as TC


def add_labels(B: pl.DataFrame) -> pl.DataFrame:
    """ET labels per bar open (computed on unique hours, mapped back)."""
    ev = B["ev"].to_numpy().astype(np.int64)
    u, inv = np.unique(ev, return_inverse=True)
    lab = C.hour_labels(u)
    return B.with_columns(pl.Series("et_hour", lab["et_hour"][inv]), pl.Series("nyse", lab["nyse"][inv]),
                          pl.Series("early", lab["early"][inv]), pl.Series("mon", lab["mon"][inv]))


def _win(B: pl.DataFrame, lo: int, hi: int) -> pl.DataFrame:
    h = B.filter((pl.col("ev") >= lo) & (pl.col("ev") < hi))
    return h.with_columns(pl.col("sym").cast(pl.Utf8)) if h.schema["sym"] != pl.Utf8 else h


def premkt_half(B: pl.DataFrame, lo: int, hi: int) -> pl.DataFrame:
    """Per symbol: n_pre, p = mean |z| over the pre-market bars in [lo, hi); p6 / p7 / p8 and their counts (arms)."""
    h = _win(B, lo, hi).filter(pl.col("nyse") & pl.col("et_hour").is_in(list(C.PRE_HOURS)))
    az = pl.col("z").abs().cast(pl.Float64)
    aggs = [pl.len().alias("n_pre"), az.mean().alias("p")]
    for hr in C.PRE_HOURS:
        aggs += [az.filter(pl.col("et_hour") == hr).mean().alias(f"p{hr}"), (pl.col("et_hour") == hr).sum().alias(f"n{hr}")]
    return h.group_by("sym").agg(aggs)


def close_half(B: pl.DataFrame, lo: int, hi: int) -> pl.DataFrame:
    """Per symbol: n_close / c (close bar mean |z|), n_post / c_post (post-close bar), n_cash_x / L_cash_x (us_cash bars
    without the close bar)."""
    h = _win(B, lo, hi)
    az = pl.col("z").abs().cast(pl.Float64)
    full = pl.col("nyse") & ~pl.col("early")
    cl = h.filter(full & (pl.col("et_hour") == C.CLOSE_HOUR)).group_by("sym").agg(pl.len().alias("n_close"), az.mean().alias("c"))
    po = h.filter(full & (pl.col("et_hour") == C.POST_HOUR)).group_by("sym").agg(pl.len().alias("n_post"), az.mean().alias("c_post"))
    cx = (h.filter((pl.col("sess") == 0) & (pl.col("et_hour") != C.CLOSE_HOUR)).group_by("sym")
          .agg(pl.len().alias("n_cash_x"), (pl.col("r2").cast(pl.Float64).sum() / pl.col("s2").cast(pl.Float64).sum()).log().alias("L_cash_x")))
    return cl.join(po, on="sym", how="left").join(cx, on="sym", how="left").with_columns(pl.col("n_post").fill_null(0), pl.col("n_cash_x").fill_null(0))


def gap_half(B: pl.DataFrame, lo: int, hi: int) -> pl.DataFrame:
    """TFTRAIT's gap_half (n_open, g, L_cash, n_cash, lsig, Monday / other opens), unchanged."""
    from ai_trader.research.tftrait.run import gap_half as _g

    return _g(B, lo, hi)


def dead_parts(days: pl.DataFrame, lo: int, hi: int) -> set[str]:
    from ai_trader.research.tftrait.premise import _dead_parts

    return _dead_parts(days, lo, hi)


def premkt_units(B: pl.DataFrame, days: pl.DataFrame, h1: tuple[int, int], h2: tuple[int, int], min_pre: int = C.MIN_PRE) -> pl.DataFrame:
    """TRT-TFPREMKT eligible symbols: >= min_pre pre-market bars, >= 15 open bars and >= 30 us_cash bars in each half, not dead."""
    a = gap_half(B, *h1).join(premkt_half(B, *h1), on="sym")
    b = gap_half(B, *h2).join(premkt_half(B, *h2), on="sym")
    j = a.join(b, on="sym", suffix="_2").filter(
        (pl.col("n_pre") >= min_pre) & (pl.col("n_pre_2") >= min_pre) & (pl.col("n_open") >= C.MIN_OPENS) & (pl.col("n_open_2") >= C.MIN_OPENS)
        & (pl.col("n_cash") >= C.MIN_CASH) & (pl.col("n_cash_2") >= C.MIN_CASH))
    dead = dead_parts(days, *h1) | dead_parts(days, *h2)
    return j.filter(~pl.col("sym").is_in(sorted(dead))).sort("sym")


def close_units(B: pl.DataFrame, days: pl.DataFrame, h1: tuple[int, int], h2: tuple[int, int], min_close: int = C.MIN_CLOSE) -> pl.DataFrame:
    """TRT-TFCLOSE eligible symbols: >= min_close close bars, >= 15 open bars, >= 30 us_cash bars and >= 30 ex-close us_cash
    bars in each half, not dead."""
    a = gap_half(B, *h1).join(close_half(B, *h1), on="sym")
    b = gap_half(B, *h2).join(close_half(B, *h2), on="sym")
    j = a.join(b, on="sym", suffix="_2").filter(
        (pl.col("n_close") >= min_close) & (pl.col("n_close_2") >= min_close) & (pl.col("n_open") >= C.MIN_OPENS) & (pl.col("n_open_2") >= C.MIN_OPENS)
        & (pl.col("n_cash") >= C.MIN_CASH) & (pl.col("n_cash_2") >= C.MIN_CASH) & (pl.col("n_cash_x") >= C.MIN_CASH) & (pl.col("n_cash_x_2") >= C.MIN_CASH))
    dead = dead_parts(days, *h1) | dead_parts(days, *h2)
    return j.filter(~pl.col("sym").is_in(sorted(dead))).sort("sym")


def vov_units(Dd: pl.DataFrame, B: pl.DataFrame, days: pl.DataFrame, h1: tuple[int, int], h2: tuple[int, int], min_orig: int) -> pl.DataFrame:
    """REP-VOV-TF's eligibility (tftrait.premise.vov_units) with the origin floor as a parameter."""
    from ai_trader.research.tftrait.run import cash_table, vov_half

    a, b = vov_half(Dd, *h1), vov_half(Dd, *h2)
    la, lb = cash_table(B, *h1), cash_table(B, *h2)
    j = (a.join(b, on="sym", suffix="_2").join(la, on="sym").join(lb, on="sym", suffix="_2")
         .filter((pl.col("n") >= min_orig) & (pl.col("n_2") >= min_orig) & (pl.col("qv") > 0) & (pl.col("qv_2") > 0)
                 & (pl.col("age") > 0) & (pl.col("age_2") > 0) & (pl.col("n_cash") >= C.MIN_CASH) & (pl.col("n_cash_2") >= C.MIN_CASH)))
    dead = dead_parts(days, *h1) | dead_parts(days, *h2)
    return j.filter(~pl.col("sym").is_in(sorted(dead))).sort("sym")


# ============================================================================ single-window tables (later reads: W1 vs W2)
def gap_win(B: pl.DataFrame, days: pl.DataFrame, lo: int, hi: int) -> pl.DataFrame:
    """TRT-TFGAP's per-symbol quantities in one window, eligible (>= 15 open bars, >= 30 us_cash bars, not dead)."""
    g = gap_half(B, lo, hi).filter((pl.col("n_open") >= C.MIN_OPENS) & (pl.col("n_cash") >= C.MIN_CASH))
    return g.filter(~pl.col("sym").is_in(sorted(dead_parts(days, lo, hi))))


def close_win(B: pl.DataFrame, days: pl.DataFrame, lo: int, hi: int) -> pl.DataFrame:
    """TRT-TFCLOSE's per-symbol quantities in one window, eligible as close_units (per window)."""
    g = gap_half(B, lo, hi).join(close_half(B, lo, hi), on="sym").filter(
        (pl.col("n_close") >= C.MIN_CLOSE) & (pl.col("n_open") >= C.MIN_OPENS) & (pl.col("n_cash") >= C.MIN_CASH) & (pl.col("n_cash_x") >= C.MIN_CASH))
    return g.filter(~pl.col("sym").is_in(sorted(dead_parts(days, lo, hi))))


def vov_win(Dd: pl.DataFrame, B: pl.DataFrame, days: pl.DataFrame, lo: int, hi: int, min_orig: int) -> pl.DataFrame:
    """REP-VOV-TF's per-symbol quantities in one window (vov_half + cash_table), eligible as vov_units (per window), with
    lqv = ln mean turnover and lage = ln mean age."""
    from ai_trader.research.tftrait.run import cash_table, vov_half

    g = vov_half(Dd, lo, hi).join(cash_table(B, lo, hi), on="sym").filter(
        (pl.col("n") >= min_orig) & (pl.col("qv") > 0) & (pl.col("age") > 0) & (pl.col("n_cash") >= C.MIN_CASH))
    g = g.filter(~pl.col("sym").is_in(sorted(dead_parts(days, lo, hi))))
    return g.with_columns(pl.col("qv").log().alias("lqv"), pl.col("age").log().alias("lage"))


def pair(a: pl.DataFrame, b: pl.DataFrame, universe) -> pl.DataFrame:
    """Symbols in the universe eligible in both windows; window-2 columns get the suffix _2."""
    u = sorted(set(universe) - C.EXCLUDED)
    return a.filter(pl.col("sym").is_in(u)).join(b, on="sym", suffix="_2").sort("sym")


def tftrait_w1() -> dict[str, pl.DataFrame]:
    """W1 (2026-07-01 .. 12-01) inputs: TFTRAIT's sha-pinned klines tables (bars with ET labels, daily, days)."""
    return {"B": add_labels(pl.read_parquet(C.TFT_OUT / "bars_screen.parquet")), "Dd": pl.read_parquet(C.TFT_OUT / "daily_screen.parquet"),
            "days": pl.read_parquet(C.TFT_OUT / "days_screen.parquet")}


# ============================================================================ lake panel (later reads; premise D-TF-LAKE30)
def lake_panel(universe, as_of_ms: int, end_ms: int) -> dict[str, pl.DataFrame]:
    """Bybit LAST 1h bars of the universe known at as_of_ms with bar close <= end_ms: sym -> (t, o, h, l, c, v, turnover)."""
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '400MB'")
    lk.con.execute("SET threads = 1")
    syms = [s for s in universe if s not in C.EXCLUDED]
    L = lk.read_asof("bars", datetime.fromtimestamp(as_of_ms / 1000, UTC), symbols=syms, filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                     columns=["symbol", "event_ts", "open", "high", "low", "close", "volume", "turnover"])
    L = L.with_columns(pl.col("event_ts").dt.epoch("ms").alias("t")).filter(pl.col("t") + C.H1 <= end_ms)
    out = {}
    for (s,), g in L.group_by("symbol"):
        out[str(s)] = (g.sort("t").unique("t", keep="last").sort("t")
                       .select("t", pl.col("open").cast(pl.Float64).alias("o"), pl.col("high").cast(pl.Float64).alias("h"),
                               pl.col("low").cast(pl.Float64).alias("l"), pl.col("close").cast(pl.Float64).alias("c"),
                               pl.col("volume").cast(pl.Float64).alias("v"), pl.col("turnover").cast(pl.Float64).fill_null(0.0)))
    return out


def daily_rows(sym: str, s: dict, d: pl.DataFrame, launch_ms: int | None, end_ms: int) -> pl.DataFrame:
    """tftrait.data.daily_rows (SIGAUD's coin_daily on a TradFi series) with the data end as a parameter and no session arm
    (fs = 24): daily 00:00 UTC origins t with a valid bar at t; s1 = sigma of the bar at t; full = the 24 bars of
    [t, t + 24 h) present and valid; rv = sum of their squared log returns; qv = turnover over [t, t + 24 h); age_d."""
    ev, ret, sig, v = s["ev"], s["ret"], s["sig"], s["valid"]
    if len(ev) == 0 or not v.any():
        return pl.DataFrame()
    pos = {int(t): i for i, t in enumerate(ev)}
    qts = d["t"].to_numpy().astype(np.int64)
    qcs = np.r_[0.0, np.cumsum(d["turnover"].fill_null(0.0).to_numpy().astype(float))]
    d0 = -(-int(ev[0]) // C.DAY) * C.DAY
    rows = {k: [] for k in ("t", "s1", "full", "rv", "qv", "fs")}
    for t in range(d0, end_ms - C.DAY + 1, C.DAY):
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
        rows["fs"].append(24.0 if full else float("nan"))
    df = pl.DataFrame(rows, schema={"t": pl.Int64, "s1": pl.Float64, "full": pl.Boolean, "rv": pl.Float64, "qv": pl.Float64, "fs": pl.Float64})
    age = (df["t"].to_numpy() - launch_ms) / C.DAY if launch_ms is not None else np.full(df.height, np.nan)
    return df.with_columns(pl.lit(sym).alias("sym"), pl.Series("age_d", age, dtype=pl.Float64)).select("sym", "t", "s1", "full", "rv", "qv", "age_d", "fs")


def launch_times() -> dict[str, int]:
    info = pl.read_csv(TC.INFO, columns=["symbol", "launch_ms"], infer_schema_length=10000)
    return {s: int(x) for s, x in info.unique("symbol").iter_rows() if x is not None}


def build_tables(P: dict[str, pl.DataFrame], end_ms: int) -> dict[str, pl.DataFrame]:
    """TFTRAIT's screened pipeline on lake bars: bars table B (valid bars, with ET labels), SIGAUD daily table Dd and day
    counts (hours / removed / filler) for the dead screen."""
    from ai_trader.research.tftrait import data as TD

    launch = launch_times()
    bars, daily, days = [], [], []
    for sym in sorted(P):
        if sym in C.EXCLUDED:
            continue
        d0 = P[sym]
        if d0.height < 40:
            continue
        d, rem = TD.screened(d0, "screen")
        fl = TC.filler_flags(d0["o"], d0["h"], d0["l"], d0["c"], d0["v"])
        s = TD.series(d)
        if len(s["ev"]) == 0:
            continue
        v = s["valid"]
        ev = s["ev"][v]
        lab = C.hour_labels(ev)
        bars.append(pl.DataFrame({"sym": sym, "ev": ev, "z": s["z"][v].astype(np.float32), "r2": (s["ret"][v] ** 2).astype(np.float32),
                                  "s2": (s["sig"][v] ** 2).astype(np.float32), "sess": C.session_codes(ev),
                                  "open": (lab["et_hour"] == C.OPEN_HOUR) & lab["nyse"], "et_hour": lab["et_hour"], "nyse": lab["nyse"],
                                  "early": lab["early"], "mon": lab["mon"]}))
        dr = daily_rows(sym, s, d0, launch.get(sym), end_ms)
        if dr.height:
            daily.append(dr)
        days.append(TD.day_counts(sym, d0, rem, fl))
    return {"B": pl.concat(bars) if bars else pl.DataFrame(), "Dd": pl.concat(daily) if daily else pl.DataFrame(),
            "days": pl.concat(days) if days else pl.DataFrame()}


# ============================================================================ MEC-TFPREOPEN-L origins (SESSIG's stop)
def preopen_rows(p: pl.DataFrame, lo: int, hi: int) -> pl.DataFrame:
    """One symbol's SESSIG 1h panel (sessig.data.panel_1h: ts, open, high, low, sig): origins at bar opens in [lo, hi) on NYSE
    trading days with et_hour in PREOPEN_HOURS (pre) or MID_HOURS (mid); y = (hit_long + hit_short) / 2 of a stop at
    D = k sig sqrt(H) within the next H bars (sessig.stats.first_passage; all H bars present), k = 3, H = 4."""
    from ai_trader.research.sessig import stats as SST

    if p.height == 0:
        return pl.DataFrame()
    p = p.sort("ts")
    ts = p["ts"].to_numpy().astype(np.int64)
    sig = p["sig"].to_numpy().astype(float)
    D = C.PREOPEN_K * sig * np.sqrt(C.PREOPEN_H)
    v, a, b = SST.first_passage(ts // C.H1, p["open"].to_numpy().astype(float), p["high"].to_numpy().astype(float), p["low"].to_numpy().astype(float),
                                D, C.PREOPEN_H)
    hr, _mi, wd, ds = C.ny_parts(ts)
    trade = C.nyse_day(wd, ds)
    pre = trade & np.isin(hr, C.PREOPEN_HOURS)
    mid = trade & np.isin(hr, C.MID_HOURS)
    keep = v & (pre | mid) & (ts >= lo) & (ts < hi)
    sym = str(p["symbol"][0])
    return pl.DataFrame({"sym": [sym] * int(keep.sum()), "ts": ts[keep], "et_hour": hr[keep].astype(np.int8), "ny_date": ds[keep].astype(str),
                         "pre": pre[keep], "mid": mid[keep], "y": ((a.astype(float) + b) / 2)[keep]})


def preopen_test(R: pl.DataFrame, seed: int) -> dict:
    """Ratio of the pre / mid hit rates with symbol-day and day cluster bootstraps (decisive lower bound = the smaller one)."""
    y, pre, mid = R["y"].to_numpy(), R["pre"].to_numpy(), R["mid"].to_numpy()
    sd = (R["sym"] + "_" + R["ny_date"]).to_numpy()
    dd = R["ny_date"].to_numpy()
    a = C.cluster_ratio(y, pre, mid, sd, seed=seed)
    b = C.cluster_ratio(y, pre, mid, dd, seed=seed + 1)
    out = {"symbol_day": a, "day": b, "ratio": a.get("ratio"), "symbols": int(R["sym"].n_unique()), "n_pre": a["n_pre"], "n_mid": a["n_mid"]}
    if a.get("ratio") is None or "boot" not in a or "boot" not in b:
        return out | {"decisive_lb95": None, "decisive_ub95": None}
    out["decisive_lb95"] = min(a["boot"]["p05"], b["boot"]["p05"])
    out["decisive_ub95"] = max(a["boot"]["p95"], b["boot"]["p95"])
    out["by_hour"] = {int(h): {"rate": float(g["y"].mean()), "n": g.height} for (h,), g in sorted(R.group_by(["et_hour"]), key=lambda z: z[0][0])}
    return out


def preopen_rule(t: dict) -> dict:
    """Supports iff R >= 3 and the decisive lower bound (min of the symbol-day and day cluster bootstrap 5th percentiles) > 1.5;
    contradicts iff the decisive upper bound (max of the two 95th percentiles) < 1.5; inconclusive otherwise."""
    if t.get("ratio") is None or t.get("decisive_lb95") is None:
        return {"verdict": "inconclusive", "pass_": False, "contra": False}
    ok = bool(t["ratio"] >= C.PREOPEN_RATIO and t["decisive_lb95"] > C.PREOPEN_LB)
    contra = bool(t["decisive_ub95"] < C.PREOPEN_LB)
    return {"verdict": "supports" if ok else "contradicts" if contra else "inconclusive", "pass_": ok, "contra": contra}
