"""AUD-D3: the live D3 jump gate (src/ai_trader/live/gates.py) replayed on its own 1m cache, out of the WS05 fit window.

Per pool symbol and 5m bin (bin open = b):
  state    ratio at the bin's open minute from gates.replay (the live formulas, point in time: self-excitation from bins
           before b, liquidation kernel from cluster minutes before the minute, release marks from the pre-published
           schedule); elevated = ratio >= gates.THRESHOLD.
  baseline mu_b from gates.self_series (the M4b baseline, no excitation) on the same 5m grid.
  outcome  y_b = Lee-Mykland 5m jump of bin b (gates.self_series, the gate's own definition).
  valid    the bin's 5m return is valid (all five minutes with n3 >= 17), mu finite and > 0, ratio finite.
Liquidation prints known more than 60 s after the end of their minute are dropped (the live gate would not have had
them at the next minute; counted in the premise step).
"""

from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.live import gates as G

from .common import DAY, GATES_CACHE, MIN, N_BOOT, SEED, cluster_boot_ratio

B_MS = G.B_MS
LIQ_LATE_MS = 60_000


def cache_files(cache_dir: Path = GATES_CACHE) -> list[str]:
    return sorted(glob.glob(str(cache_dir / "flow1m_*.parquet")))


def read_cache(lo_ms: int | None = None, hi_ms: int | None = None, cache_dir: Path = GATES_CACHE) -> pl.DataFrame:
    """The gate's own 1m cache (symbol, minute, close, n3), minutes in [lo, hi)."""
    fs = cache_files(cache_dir)
    if not fs:
        return pl.DataFrame(schema={"symbol": pl.Utf8, "minute": pl.Int64, "close": pl.Float64, "n3": pl.UInt32})
    m1 = pl.concat([pl.read_parquet(f).with_columns(pl.col("symbol").cast(pl.Utf8), pl.col("n3").cast(pl.UInt32)) for f in fs])
    if lo_ms is not None:
        m1 = m1.filter(pl.col("minute") >= lo_ms // MIN)
    if hi_ms is not None:
        m1 = m1.filter(pl.col("minute") < hi_ms // MIN)
    return m1.sort("symbol", "minute")


def read_liq(lo_ms: int, hi_ms: int, symbols: list[str]) -> tuple[pl.DataFrame, dict]:
    """Lake liquidation prints with event_ts in [lo, hi) for `symbols`, latest revision per key, in the shape LiqCache
    returns; prints known > LIQ_LATE_MS after the end of their minute are dropped (and counted)."""
    import duckdb

    con = duckdb.connect()
    con.execute("SET threads=1")
    con.execute("SET memory_limit='400MB'")
    g = (G.LIQ_DIR / "**" / "*.parquet").as_posix()
    syms = ", ".join(f"'{s}'" for s in symbols)
    q = f"""SELECT symbol, epoch_ms(event_ts)::BIGINT ts, side, price, size, epoch_ms(known_ts)::BIGINT k
            FROM read_parquet('{g}', hive_partitioning=true, union_by_name=true)
            WHERE epoch_ms(event_ts) >= {lo_ms} AND epoch_ms(event_ts) < {hi_ms} AND symbol IN ({syms})"""
    d = pl.from_arrow(con.sql(q).to_arrow_table())
    con.close()
    d = d.sort("k").unique(["symbol", "ts", "side", "price", "size"], keep="first").sort("symbol", "ts")
    late = (d["k"] > (d["ts"] // MIN + 1) * MIN + LIQ_LATE_MS) if d.height else pl.Series([], dtype=pl.Boolean)
    info = {"prints": int(d.height), "late_dropped": int(late.sum()) if d.height else 0,
            "median_lag_s": float(((d["k"] - d["ts"]) / 1000).median()) if d.height else None}
    d = d.filter(~late) if d.height else d
    liq = d.select(pl.lit("bybit").alias("venue"), "symbol", pl.from_epoch("ts", time_unit="ms").dt.replace_time_zone("UTC").alias("event_ts"),
                   "side", "price", "size")
    return liq, info


def releases_ms() -> np.ndarray:
    ev = G.load_events()
    ev = ev.filter(pl.col("known_ms") <= pl.col("release_ms"))
    return ev["release_ms"].to_numpy().astype(np.int64)


def panel(m1: pl.DataFrame, liq: pl.DataFrame, rel: np.ndarray, symbols: list[str] | None = None, *, with_minutes: bool = False):
    """Per symbol and 5m bin: state (ratio at the bin-open minute, elevated, components), mu, y, validity. With
    with_minutes, also returns gates.replay's minute table."""
    syms = symbols or sorted(m1["symbol"].unique().to_list())
    rp = G.replay(m1, liq, rel, syms)
    rows = []
    t1_min = int(m1["minute"].max()) + 1
    for sym in syms:
        d = m1.filter(pl.col("symbol") == sym).sort("minute")
        if d.height < 288 * 5:
            continue
        mn, n3 = d["minute"].to_numpy().astype(np.int64), d["n3"].to_numpy().astype(int)
        bt, r5 = G.five_minute(mn, d["close"].to_numpy().astype(float), n3, t1_min - 1)
        ss = G.self_series(bt, r5, sym)
        from ai_trader.research.ws05_tails import Series, lm_detect

        s = lm_detect(Series(f"{sym}_flow5m", bt, r5, 288))
        r_sym = rp.filter(pl.col("symbol") == sym).select("minute", "ratio", "elevated", "valid", "liq_cluster")
        mu = ss["mu"]
        self_rel = np.where(mu > 0, ss["self_abs"] / np.where(mu > 0, mu, 1.0), np.nan)
        b = pl.DataFrame({"symbol": [sym] * len(bt), "bin_ms": bt.astype(np.int64), "minute": (bt // MIN).astype(np.int64), "mu": mu,
                          "y": ss["y"], "z_ok": np.isfinite(s.z), "self_rel": self_rel})
        b = b.join(r_sym, on="minute", how="left")
        rows.append(b)
    p = pl.concat(rows) if rows else pl.DataFrame()
    if p.height == 0:
        return (p, rp) if with_minutes else p
    p = p.with_columns(
        (pl.col("z_ok") & pl.col("mu").is_finite() & (pl.col("mu") > 0) & pl.col("ratio").is_finite() & pl.col("valid").fill_null(False)).alias("ok"),
        (pl.col("bin_ms") // DAY).alias("day"),
        (pl.col("mu") * pl.col("ratio")).alias("lam"),
    )
    return (p, rp) if with_minutes else p


def state_counts(p: pl.DataFrame, lo: int, hi: int) -> dict:
    """Counts of the gate STATE only (no outcome): valid bins, elevated bins, episodes, days."""
    q = p.filter((pl.col("bin_ms") >= lo) & (pl.col("bin_ms") < hi) & pl.col("ok"))
    el = q.filter(pl.col("elevated"))
    ep = 0
    for _, g in q.sort("symbol", "bin_ms").group_by("symbol"):
        e = g["elevated"].to_numpy().astype(int)
        ep += int(((e[1:] == 1) & (e[:-1] == 0)).sum() + (e[0] == 1 if len(e) else 0))
    return {"valid_bins": int(q.height), "elevated_bins": int(el.height), "share_elevated": float(el.height / q.height) if q.height else None,
            "episodes": ep, "days": int(q["day"].n_unique()), "days_with_elevated": int(el["day"].n_unique()),
            "symbols": int(q["symbol"].n_unique()), "mean_ratio_elevated": float(el["ratio"].mean()) if el.height else None,
            "sum_mu_elevated": float(el["mu"].sum()) if el.height else 0.0}


def part_stats(p: pl.DataFrame, lo: int, hi: int, *, thr: float = G.THRESHOLD, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """The registered statistic in one part: R_el = sum y / sum mu over elevated valid bins, day-cluster bootstrap."""
    q = p.filter((pl.col("bin_ms") >= lo) & (pl.col("bin_ms") < hi) & pl.col("ok"))
    el, ne = q.filter(pl.col("elevated")), q.filter(~pl.col("elevated"))
    out: dict = {"window": [lo, hi], "valid_bins": int(q.height), "elevated_bins": int(el.height), "days": int(q["day"].n_unique())}
    if el.height == 0 or el["mu"].sum() <= 0:
        out.update({"ratio_el": None, "lb95": None, "ub95": None, "p_le1": 1.0, "pass": False, "fail_up": False})
        return out
    r = float(el["y"].sum() / el["mu"].sum())
    draws = cluster_boot_ratio(el["y"].to_numpy(), el["mu"].to_numpy(), el["day"].to_numpy(), n_boot=n_boot, seed=seed)
    draws = draws[np.isfinite(draws)]
    lb, ub = float(np.quantile(draws, 0.05)), float(np.quantile(draws, 0.95))
    p_le1 = float((1 + np.sum(draws <= 1.0)) / (len(draws) + 1))
    r_ne = float(ne["y"].sum() / ne["mu"].sum()) if ne.height and ne["mu"].sum() > 0 else None
    cal = float(el["y"].sum() / el["lam"].sum()) if el["lam"].sum() > 0 else None
    out.update({"ratio_el": r, "lb95": lb, "ub95": ub, "p_le1": p_le1, "jumps_el": int(el["y"].sum()), "sum_mu_el": float(el["mu"].sum()),
                "sum_lam_el": float(el["lam"].sum()), "mean_ratio_pred_el": float(el["ratio"].mean()),
                "ratio_non_el": r_ne, "jumps_non_el": int(ne["y"].sum()), "sum_mu_non_el": float(ne["mu"].sum()),
                "relative_risk": (r / r_ne) if r_ne else None, "calibration_el": cal,
                "calibration_in_band": (cal is not None and 0.67 <= cal <= 1.5),
                "pass": bool(lb > 1.0 and r >= thr), "fail_up": bool(ub < thr)})
    # descriptive: by dominant component (liquidation vs self-excitation vs release) inside elevated bins
    comp = []
    liq_on = el.with_columns((pl.col("ratio") - pl.col("self_rel") - 1.0).alias("liq_rel"))
    for name, cond in (("self_dominant", pl.col("self_rel") >= pl.col("liq_rel")), ("liq_dominant", pl.col("self_rel") < pl.col("liq_rel"))):
        g = liq_on.filter(cond)
        if g.height and g["mu"].sum() > 0:
            comp.append({"group": name, "bins": int(g.height), "ratio": float(g["y"].sum() / g["mu"].sum()), "jumps": int(g["y"].sum())})
    out["by_component"] = comp
    return out


def verdict(a: dict, b: dict) -> str:
    if a.get("pass") and b.get("pass"):
        return "supports"
    if a.get("fail_up") and b.get("fail_up"):
        return "contradicts"
    return "inconclusive"
