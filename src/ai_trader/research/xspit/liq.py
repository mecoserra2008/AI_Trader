"""XSPIT Stage A, LIQ-1: Abdi-Ranaldo (and Corwin-Schultz) spread estimators on 1h trade-price bars vs the measured
quoted / effective half-spread in lake flow_3s (block XSPIT, research/hypotheses_pending/XSPIT.yaml, commit 392e71f).

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1100 --slots light --threads 1 --name xspit -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.xspit.liq build     # flow_3s -> hourly aggregates, one day at a time
    ... -m ai_trader.research.xspit.liq test                                         # statistics -> data/research/xspit/liq.json

Point in time: every day is read from its own partition directory (venue=bybit/category=linear/date=<day>, *.parquet only, so
stale .tmp files are skipped) with known_ts <= AS_OF and the latest revision per (symbol, event_ts) in the storage.pit_order
order (LAKE-TIEBREAK). Keys with a single row are taken as is; only duplicated keys go through the row_number() pick, which
is the same selection as Lake.read_asof (the pick of a unique key is that row). Memory: one day per DuckDB query with a
memory limit and an on-disk temp directory.
"""

from __future__ import annotations

import glob
import math
import sys
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.xspit import common as C

LAKE = C.ROOT / "data" / "lake" / "flow_3s" / "venue=bybit" / "category=linear"
AS_OF = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)
D_FIRST, D_LAST = datetime(2026, 11, 7, tzinfo=UTC), datetime(2026, 12, 28, tzinfo=UTC)
FIT_END = datetime(2026, 12, 1, tzinfo=UTC)          # fit = [11-07, 12-01), test = [12-01, 12-29)
DUP0, DUP1 = datetime(2026, 12, 9, tzinfo=UTC), datetime(2026, 12, 19, tzinfo=UTC)
HOURLY = C.OUT / "liq_hourly"
MIN_TRADE_CANDLES = 10
CHUNK = 40                                           # symbols per DuckDB query (memory)
MIN_HOURS_DAY = 12
MIN_DAYS_TEST, MIN_DAYS_FIT = 10, 5
HS_A, HS_B = 6.21, -0.309                            # TRENDX turnover model (bp): 0.5 exp(a + b ln T24)


# ============================================================================================== build
def _src(files: list[str]) -> str:
    return "read_parquet([" + ", ".join("'" + f.replace("\\", "/") + "'" for f in files) + "], hive_partitioning = false, union_by_name = true)"


def _sql(files: list[str], order: str, syms: list[str] | None = None) -> str:
    """syms: restrict to these symbols (exact: every primary key contains its symbol, so symbol chunks partition the keys)."""
    sw = "" if syms is None else " AND symbol IN (" + ", ".join("'" + s.replace("'", "''") + "'" for s in syms) + ")"
    return f"""
    WITH s AS (
        SELECT * FROM {_src(files)}
        WHERE known_ts <= $asof{sw}),         -- the partition directory fixes venue = bybit, category = linear
    d AS (SELECT symbol, event_ts FROM s GROUP BY symbol, event_ts HAVING count(*) > 1),
    u AS (SELECT s.* FROM s ANTI JOIN d USING (symbol, event_ts)),
    dd AS (SELECT * FROM (SELECT s.* FROM s SEMI JOIN d USING (symbol, event_ts))
           QUALIFY row_number() OVER (PARTITION BY symbol, event_ts ORDER BY {order}) = 1),
    x AS (
        SELECT symbol, event_ts, open, high, low, close, vwap, mid, spread_bps, book_cov,
               CAST(buy_notional AS DOUBLE) + CAST(sell_notional AS DOUBLE) AS notional,
               CAST(n_buy AS BIGINT) + CAST(n_sell AS BIGINT) AS ntr
        FROM (SELECT * FROM u UNION ALL SELECT * FROM dd)),
    y AS (SELECT *, lag(mid) OVER (PARTITION BY symbol ORDER BY event_ts) AS mid_prev FROM x)
    SELECT symbol, date_trunc('hour', event_ts) AS hour,
           arg_min(open, event_ts) FILTER (WHERE open IS NOT NULL) AS o,
           max(high) AS h, min(low) AS l,
           arg_max(close, event_ts) FILTER (WHERE close IS NOT NULL) AS c,
           count(*) AS n_c,
           count(*) FILTER (WHERE ntr > 0) AS n_tc,
           sum(CAST(spread_bps AS DOUBLE) * book_cov) FILTER (WHERE book_cov > 0 AND spread_bps IS NOT NULL) AS sw,
           sum(CAST(book_cov AS DOUBLE)) FILTER (WHERE book_cov > 0 AND spread_bps IS NOT NULL) AS bw,
           sum(notional * abs(vwap / mid_prev - 1)) FILTER (WHERE ntr > 0 AND notional > 0 AND vwap > 0 AND mid_prev > 0) AS ew,
           sum(notional) FILTER (WHERE ntr > 0 AND notional > 0 AND vwap > 0 AND mid_prev > 0) AS en,
           sum(notional) AS turn
    FROM y GROUP BY 1, 2 ORDER BY 1, 2"""


def build_day(con, day: datetime) -> int:
    from ai_trader.storage import pit_order

    p = HOURLY / f"{day.date().isoformat()}.parquet"
    if p.exists():
        return -1
    files = sorted(glob.glob(str(LAKE / f"date={day.date().isoformat()}" / "*.parquet")))
    if not files:
        return 0
    syms = [r[0] for r in con.execute(f"SELECT DISTINCT symbol FROM {_src(files)} ORDER BY 1").fetchall()]
    parts = []
    for i in range(0, len(syms), CHUNK):
        tbl = con.execute(_sql(files, pit_order.order_by("flow_3s"), syms[i:i + CHUNK]), {"asof": AS_OF}).to_arrow_table()
        parts.append(pl.from_arrow(tbl))
        del tbl
    df = pl.concat(parts, how="vertical_relaxed")
    HOURLY.mkdir(parents=True, exist_ok=True)
    df.write_parquet(p, compression="zstd")
    return df.height


def build() -> None:
    import duckdb

    tmp = C.SCRATCH / "duck_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    con.execute("SET memory_limit = '550MB'")
    con.execute("SET threads = 1")
    con.execute(f"SET temp_directory = '{tmp.as_posix()}'")
    con.execute("SET preserve_insertion_order = false")
    con.execute("SET enable_progress_bar = false")
    day = D_FIRST
    while day <= D_LAST:
        t0 = datetime.now(UTC)
        n = build_day(con, day)
        print(day.date(), n, f"{(datetime.now(UTC) - t0).total_seconds():.0f}s", flush=True)
        day += timedelta(days=1)
    con.close()


def hourly() -> pl.DataFrame:
    fs = sorted(HOURLY.glob("*.parquet"))
    d = pl.concat([pl.read_parquet(f) for f in fs], how="vertical_relaxed")
    d = d.with_columns(pl.col("hour").dt.convert_time_zone("UTC"))
    return d.with_columns(pl.col("hour").dt.date().alias("day"),
                          (pl.col("n_tc") >= MIN_TRADE_CANDLES).alias("valid"),
                          (pl.col("sw") / pl.col("bw") / 2).alias("qhs"),          # quoted half-spread, bp
                          (pl.col("ew") / pl.col("en") * 1e4).alias("ehs"))        # effective half-spread, bp


# ============================================================================================== estimators
def ar_moments(h: np.ndarray, lo: np.ndarray, c: np.ndarray, valid: np.ndarray, hour_idx: np.ndarray) -> np.ndarray:
    """Per consecutive valid hour pair (t, t+1 with hour_idx[t+1] = hour_idx[t] + 1): 4 (c_t - eta_t)(c_t - eta_{t+1})."""
    eta = (np.log(h) + np.log(lo)) / 2
    lc = np.log(c)
    ok = valid[:-1] & valid[1:] & (np.diff(hour_idx) == 1)
    m = 4 * (lc[:-1] - eta[:-1]) * (lc[:-1] - eta[1:])
    return m[ok & np.isfinite(m)]


def cs_pairs(h: np.ndarray, lo: np.ndarray, valid: np.ndarray, hour_idx: np.ndarray) -> np.ndarray:
    """Corwin-Schultz spread per consecutive valid hour pair (negative set to 0)."""
    ok = valid[:-1] & valid[1:] & (np.diff(hour_idx) == 1)
    b = np.log(h[:-1] / lo[:-1]) ** 2 + np.log(h[1:] / lo[1:]) ** 2
    g = np.log(np.maximum(h[:-1], h[1:]) / np.minimum(lo[:-1], lo[1:])) ** 2
    k = 3 - 2 * math.sqrt(2)
    a = (np.sqrt(2 * b) - np.sqrt(b)) / k - np.sqrt(g / k)
    s = 2 * (np.exp(a) - 1) / (1 + np.exp(a))
    s = np.maximum(s, 0.0)
    return s[ok & np.isfinite(s)]


def per_symbol(d: pl.DataFrame, lo_day, hi_day, excl: tuple | None = None) -> pl.DataFrame:
    """Per symbol over days [lo, hi): AR (pooled, clipped), AR per-pair clipped, CS, measured quoted / effective half-spread,
    number of days with >= MIN_HOURS_DAY valid hours, median daily turnover."""
    x = d.filter((pl.col("day") >= lo_day) & (pl.col("day") < hi_day))
    if excl is not None:
        x = x.filter(~((pl.col("day") >= excl[0]) & (pl.col("day") < excl[1])))
    rows = []
    for (sym,), g in x.sort(["symbol", "hour"]).group_by(["symbol"], maintain_order=True):
        hi = g["h"].to_numpy().astype(float)
        lw = g["l"].to_numpy().astype(float)
        cc = g["c"].to_numpy().astype(float)
        val = g["valid"].to_numpy() & np.isfinite(hi) & np.isfinite(lw) & np.isfinite(cc) & (lw > 0)
        hix = (g["hour"].dt.epoch("ms").to_numpy() // C.H).astype(np.int64)
        m = ar_moments(hi, lw, cc, val, hix)
        cs = cs_pairs(hi, lw, val, hix)
        vd = g.filter(pl.col("valid")).group_by("day").len()
        ndays = int((vd["len"] >= MIN_HOURS_DAY).sum())
        bw = g["bw"].fill_null(0).to_numpy()
        sw = g["sw"].fill_null(0).to_numpy()
        en = g["en"].fill_null(0).to_numpy()
        ew = g["ew"].fill_null(0).to_numpy()
        dturn = g.group_by("day").agg(pl.col("turn").sum())["turn"].to_numpy()
        s2 = float(m.mean()) if len(m) else float("nan")
        rows.append({"symbol": sym, "n_pairs": len(m), "ndays": ndays,
                     "ar": math.sqrt(max(s2, 0.0)) * 1e4 / 2 if np.isfinite(s2) else float("nan"),       # half-spread bp
                     "ar_pair": float(np.sqrt(np.maximum(m, 0)).mean()) * 1e4 / 2 if len(m) else float("nan"),
                     "cs": float(cs.mean()) * 1e4 / 2 if len(cs) else float("nan"),
                     "qhs": float(sw.sum() / bw.sum() / 2) if bw.sum() > 0 else float("nan"),
                     "ehs": float(ew.sum() / en.sum() * 1e4) if en.sum() > 0 else float("nan"),
                     "t24": float(np.median(dturn)) if len(dturn) else float("nan")})
    out = pl.DataFrame(rows)
    return out.with_columns((0.5 * (pl.col("t24").clip(lower_bound=1.0).log() * HS_B + HS_A).exp()).alias("tm"))


def evaluate(fit: pl.DataFrame, test: pl.DataFrame, est: str, target: str) -> dict:
    """Block LIQ STATISTICS for one estimator / target pair."""
    f = fit.filter((pl.col("ndays") >= MIN_DAYS_FIT) & (pl.col(est) > 0) & (pl.col(target) > 0))
    a = float((f[target].log() - f[est].log()).mean())
    t = test.filter((pl.col("ndays") >= MIN_DAYS_TEST) & pl.col(est).is_not_nan() & (pl.col(target) > 0))
    xe, yt = t[est].to_numpy(), t[target].to_numpy()
    rho = C.spearman(xe, yt)
    lo, hi = C.boot_spearman(xe, yt)
    pos = xe > 0
    n_zero = int((~pos).sum())
    pred = np.exp(a) * xe[pos]
    reg = C.ols_hc1(np.log(yt[pos]), np.log(pred))
    frac0 = n_zero / len(xe) if len(xe) else float("nan")
    b, ci = reg["b"], reg["ci_b"]
    if rho >= 0.70 and lo > 0.50 and 0.80 <= b <= 1.25 and frac0 <= 0.10:
        v = "supports"
    elif rho <= 0.50 or ci[1] < 0.80 or ci[0] > 1.25:
        v = "contradicts"
    else:
        v = "inconclusive"
    bias = float(np.median(np.log(yt[pos]) - np.log(pred)))
    return {"estimator": est, "target": target, "intercept_a": a, "fit_symbols": f.height, "test_symbols": t.height,
            "spearman": rho, "spearman_ci": [lo, hi], "slope": b, "slope_se": reg["se_b"], "slope_ci": ci, "r2": reg["r2"],
            "n_zero_est": n_zero, "frac_zero": frac0, "median_log_bias": bias,
            "median_measured_bp": float(np.median(yt)), "median_pred_bp": float(np.median(pred)) if len(pred) else None, "verdict": v}


def daily_slope(d: pl.DataFrame, a: float) -> dict:
    """D-LIQ-1r (ii): symbol-day AR (pooled within the day) vs the day's measured quoted half-spread, test half."""
    x = d.filter(pl.col("day") >= FIT_END.date())
    ys, xs, gs = [], [], []
    for (sym, dy), g in x.sort(["symbol", "hour"]).group_by(["symbol", "day"], maintain_order=True):
        val = g["valid"].to_numpy()
        if val.sum() < MIN_HOURS_DAY:
            continue
        hi, lw, cc = (g[k].to_numpy().astype(float) for k in ("h", "l", "c"))
        val = val & np.isfinite(hi) & np.isfinite(lw) & np.isfinite(cc) & (lw > 0)
        m = ar_moments(hi, lw, cc, val, (g["hour"].dt.epoch("ms").to_numpy() // C.H).astype(np.int64))
        bw = g["bw"].fill_null(0).to_numpy()
        if len(m) < 5 or bw.sum() <= 0:
            continue
        s2 = m.mean()
        if s2 <= 0:
            continue
        xs.append(math.log(math.exp(a) * math.sqrt(s2) * 1e4 / 2))
        ys.append(math.log(g["sw"].fill_null(0).sum() / bw.sum() / 2))
        gs.append(sym)
    r = C.ols_cluster(np.array(ys), np.array(xs), np.array(gs))
    return {**r, "note": "symbol-days with AR > 0 only"}


def kline_transfer(d: pl.DataFrame) -> dict:
    """D-LIQ-1r (iii): AR from ALTWK 15m-kline 1h bars vs AR from flow_3s 1h bars over the overlap."""
    k15 = C.ROOT / "data" / "research" / "altwk" / "raw" / "k15"
    lo_ms = int(D_FIRST.timestamp() * 1000)
    syms = d["symbol"].unique().to_list()
    rows, last_ms = [], 0
    for s in syms:
        p = k15 / f"{s}.parquet"
        if not p.exists():
            continue
        k = pl.read_parquet(p).filter(pl.col("ts") >= lo_ms).unique("ts", keep="last").sort("ts")
        if k.height < 400:
            continue
        last_ms = max(last_ms, int(k["ts"].max()))
        h = (k.with_columns((pl.col("ts") // C.H).alias("hi")).group_by("hi")
             .agg(pl.col("high").max(), pl.col("low").min(), pl.col("close").last(), pl.len().alias("n")).sort("hi")
             .filter(pl.col("n") == 4))
        rows.append((s, h))
    if not rows:
        return {"n": 0}
    end_h = last_ms // C.H
    out = []
    for s, h in rows:
        hh = h.filter(pl.col("hi") <= end_h)
        m1 = ar_moments(hh["high"].to_numpy(), hh["low"].to_numpy(), hh["close"].to_numpy(), np.ones(hh.height, bool),
                        hh["hi"].to_numpy().astype(np.int64))
        g = d.filter((pl.col("symbol") == s) & (pl.col("hour").dt.epoch("ms") // C.H <= end_h)).sort("hour")
        val = g["valid"].to_numpy()
        m2 = ar_moments(g["h"].to_numpy().astype(float), g["l"].to_numpy().astype(float), g["c"].to_numpy().astype(float), val,
                        (g["hour"].dt.epoch("ms").to_numpy() // C.H).astype(np.int64))
        if len(m1) > 100 and len(m2) > 100:
            out.append((math.sqrt(max(m1.mean(), 0)) * 1e4 / 2, math.sqrt(max(m2.mean(), 0)) * 1e4 / 2))
    a = np.array(out)
    return {"n": len(a), "spearman": C.spearman(a[:, 0], a[:, 1]), "median_ratio_kline_over_flow": float(np.median(a[:, 0] / np.maximum(a[:, 1], 1e-9))),
            "overlap_end": datetime.fromtimestamp(last_ms / 1000, UTC).isoformat()}


def test() -> dict:
    d = hourly()
    days = d.group_by("day").agg(pl.col("symbol").n_unique().alias("n")).sort("day")
    fit = per_symbol(d, D_FIRST.date(), FIT_END.date())
    tst = per_symbol(d, FIT_END.date(), (D_LAST + timedelta(days=1)).date())
    tst_nodup = per_symbol(d, FIT_END.date(), (D_LAST + timedelta(days=1)).date(), excl=(DUP0.date(), DUP1.date()))
    fit.write_parquet(C.out("liq_fit.parquet"))
    tst.write_parquet(C.out("liq_test.parquet"))
    res = {"as_of": AS_OF.isoformat(), "days": {str(r["day"]): r["n"] for r in days.to_dicts()},
           "H-LIQ-1": evaluate(fit, tst, "ar", "qhs"),
           "H-LIQ-1a": evaluate(fit, tst, "ar", "ehs"),
           "D-LIQ-1c": {"cs": evaluate(fit, tst, "cs", "qhs"), "ar_pair": evaluate(fit, tst, "ar_pair", "qhs"),
                        "turnover_model": evaluate(fit, tst, "tm", "qhs"), "cs_eff": evaluate(fit, tst, "cs", "ehs")},
           }
    a = res["H-LIQ-1"]["intercept_a"]
    tnd = tst_nodup.filter(pl.col("ndays") >= 6)      # 18 days remain; >= 6 valid days (pro rata of 10 / 28)
    r_nd = evaluate(fit, tnd.with_columns(pl.lit(MIN_DAYS_TEST).alias("ndays")), "ar", "qhs")
    res["D-LIQ-1r"] = {"no_dup_window": r_nd, "daily_slope": daily_slope(d, a), "kline_transfer": kline_transfer(d)}
    C.save("liq.json", res)
    return res


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "test"
    if cmd == "build":
        build()
    elif cmd == "test":
        r = test()
        for k in ("H-LIQ-1", "H-LIQ-1a"):
            print(k, {x: r[k][x] for x in ("spearman", "spearman_ci", "slope", "slope_ci", "frac_zero", "test_symbols", "verdict")})
