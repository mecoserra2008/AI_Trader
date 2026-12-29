"""TRT-JMP: per-coin 5m jump intensity relative to BTC as a trait on linear crypto perps outside the D3 pool (the gate
gives them BTC's self-excitation state: live/gates.py POOL / PROXY and the 'Coverage' docstring).

Jumps are the gate's own: 1m closes -> gates.five_minute (a 5m return needs five valid minutes) -> gates.self_series
(Lee-Mykland 5m, |r / f| / sigma_bv > 4.30). The gate's minute validity (>= 17 of 20 3 s candles) needs n3, which flow_1m
does not carry; the premise step measures a flow_1m proxy against the gate cache's n3 on the pool symbols.
"""

from __future__ import annotations

import glob

import numpy as np
import polars as pl

from ai_trader.live import gates as G

from . import common as C

FLOW1M = C.ROOT / "data" / "lake" / "flow_1m" / "venue=bybit" / "category=linear"


def _con():
    import duckdb

    con = duckdb.connect()
    con.execute("SET threads=1")
    con.execute("SET memory_limit='500MB'")
    return con


def read_flow1m(symbols: list[str] | None, lo_ms: int, hi_ms: int, cols: tuple[str, ...] = ("close", "book_cov")) -> pl.DataFrame:
    """flow_1m rows (symbol, minute, cols...) known by C.AS_OF, latest revision per (symbol, minute)."""
    con = _con()
    g = (FLOW1M / "**" / "*.parquet").as_posix()
    w = f"epoch_ms(event_ts) >= {lo_ms} AND epoch_ms(event_ts) < {hi_ms} AND epoch_ms(known_ts) <= {int(C.AS_OF.timestamp() * 1000)}"
    if symbols is not None:
        w += " AND symbol IN (" + ", ".join(f"'{s}'" for s in symbols) + ")"
    sel = ", ".join(cols)
    q = f"""SELECT symbol, (epoch_ms(event_ts) // 60000)::BIGINT AS "minute", {sel} FROM (
              SELECT *, row_number() OVER (PARTITION BY symbol, event_ts ORDER BY known_ts DESC) rn
              FROM read_parquet('{g}', hive_partitioning=true, union_by_name=true) WHERE {w}) WHERE rn = 1"""
    d = pl.from_arrow(con.sql(q).to_arrow_table())
    con.close()
    return d.sort("symbol", "minute")


def proxy_check() -> dict:
    """flow_1m against the gate's own cache on the pool symbols: close equality and which flow_1m rule reproduces
    n3 >= 17 best (row present; book_cov >= 0.8 / 0.85 / 0.9)."""
    from .d3 import read_cache

    cache = read_cache()
    f1 = read_flow1m(G.POOL, int(cache["minute"].min()) * C.MIN, (int(cache["minute"].max()) + 1) * C.MIN)
    last_day_end = (int(f1["minute"].max()) * C.MIN // C.DAY + 1) * C.DAY      # compare on the days flow_1m covers
    cache = cache.filter(pl.col("minute") < last_day_end // C.MIN)
    j = cache.join(f1.rename({"close": "close_f"}), on=["symbol", "minute"], how="full", coalesce=True)
    both = j.filter(pl.col("close").is_not_null() & pl.col("close_f").is_not_null())
    eq = float(((both["close"] - both["close_f"]).abs() <= 1e-12 * both["close"].abs()).mean()) if both.height else 0.0
    truth = j["n3"].fill_null(0) >= 17
    out = {"window_end": C.iso(last_day_end), "cache_rows": int(cache.height), "flow1m_rows": int(f1.height), "joined": int(j.height), "close_equal_share": eq, "rules": {}}
    rules = {"row_present": j["close_f"].is_not_null()}
    for th in (0.8, 0.85, 0.9, 0.95):
        rules[f"book_cov>={th}"] = j["close_f"].is_not_null() & (j["book_cov"].fill_null(0) >= th)
    for k, v in rules.items():
        agree = float((v == truth).mean())
        out["rules"][k] = {"agreement": agree, "false_valid": int((v & ~truth).sum()), "false_invalid": int((~v & truth).sum())}
    best = max(out["rules"].items(), key=lambda kv: kv[1]["agreement"])
    out["best_rule"], out["best_agreement"] = best[0], best[1]["agreement"]
    return out


def universe(lo_ms: int, hi_ms: int) -> list[str]:
    from .corr import tradfi_set

    con = _con()
    g = (FLOW1M / "**" / "*.parquet").as_posix()
    s = con.sql(f"SELECT DISTINCT symbol FROM read_parquet('{g}', hive_partitioning=true) WHERE epoch_ms(event_ts) >= {lo_ms} AND epoch_ms(event_ts) < {hi_ms}").fetchall()
    con.close()
    tf = tradfi_set()
    return sorted(x[0] for x in s if x[0] not in G.POOL and x[0] not in tf and x[0].endswith("USDT"))


def universe_counts() -> dict:
    u = universe(C.JMP_A[0], C.JMP_B[1])
    con = _con()
    g = (FLOW1M / "**" / "*.parquet").as_posix()
    rows = con.sql(f"""SELECT symbol, SUM(CASE WHEN epoch_ms(event_ts) < {C.JMP_B[0]} THEN 1 ELSE 0 END) a,
                              SUM(CASE WHEN epoch_ms(event_ts) >= {C.JMP_B[0]} THEN 1 ELSE 0 END) b
                       FROM read_parquet('{g}', hive_partitioning=true) GROUP BY symbol""").fetchall()
    con.close()
    ref = {r[0]: (r[1], r[2]) for r in rows}.get("BTCUSDT", (1, 1))
    cov = {r[0]: (r[1] / max(ref[0], 1), r[2] / max(ref[1], 1)) for r in rows if r[0] in set(u)}
    ok = [s for s, (a, b) in cov.items() if a >= C.JMP_MIN_COVER and b >= C.JMP_MIN_COVER]
    return {"non_pool_crypto_symbols": len(u), "btc_minutes_A_B": list(ref), "with_minutes_ge_0.5_of_btc_both_parts": len(ok)}


def jumps(sym: str, m1: pl.DataFrame, end_min: int) -> pl.DataFrame:
    """Per 5m bin: valid (finite LM z) and y (jump), the gate's definition. m1: minute, close, valid flag column v."""
    from ai_trader.research.ws05_tails import Series, lm_detect

    d = m1.sort("minute")
    mn = d["minute"].to_numpy().astype(np.int64)
    n3 = np.where(d["v"].to_numpy(), 20, 0)          # validity from the proxy rule, as n3 >= 17 / < 17
    bt, r5 = G.five_minute(mn, d["close"].to_numpy().astype(float), n3, end_min)
    s = lm_detect(Series(f"{sym}_flow5m", bt, r5, 288))
    ok = np.isfinite(s.z)
    return pl.DataFrame({"bin_ms": bt.astype(np.int64), "ok": ok, "y": (s.jump & ok).astype(np.int8)})


def trait_panel(rule: str, symbols: list[str] | None = None, group: int = 30) -> pl.DataFrame:
    """Per coin and part: jumps and valid bins on the bins where the coin AND BTC are valid, and BTC's jumps there."""
    lo, hi = C.JMP_A[0] - 3 * C.DAY, C.JMP_B[1]
    syms = symbols or universe(C.JMP_A[0], C.JMP_B[1])
    end_min = hi // C.MIN - 1

    def vflag(d: pl.DataFrame) -> pl.DataFrame:
        if rule == "row_present":
            return d.with_columns(pl.lit(True).alias("v"))
        th = float(rule.split(">=")[1])
        return d.with_columns((pl.col("book_cov").fill_null(0) >= th).alias("v"))

    btc = jumps("BTCUSDT", vflag(read_flow1m(["BTCUSDT"], lo, hi)), end_min).rename({"ok": "ok_b", "y": "y_b"})
    btc_bins = {name: int(btc.filter((pl.col("bin_ms") >= a) & (pl.col("bin_ms") < b) & pl.col("ok_b")).height)
                for name, (a, b) in (("A", C.JMP_A), ("B", C.JMP_B))}   # eligibility: >= half of BTC's valid bins
    rows = []
    for i in range(0, len(syms), group):
        part = read_flow1m(syms[i:i + group], lo, hi)
        for s in syms[i:i + group]:
            d = part.filter(pl.col("symbol") == s)
            if d.height < 288 * 5:
                continue
            j = jumps(s, vflag(d), end_min).join(btc, on="bin_ms", how="inner").filter(pl.col("ok") & pl.col("ok_b"))
            for name, (a, b) in (("A", C.JMP_A), ("B", C.JMP_B)):
                q = j.filter((pl.col("bin_ms") >= a) & (pl.col("bin_ms") < b))
                rows.append({"symbol": s, "part": name, "bins": int(q.height), "jumps": int(q["y"].sum()), "btc_jumps": int(q["y_b"].sum()),
                             "part_bins": btc_bins[name]})
    return pl.DataFrame(rows)


def trait_stat(tp: pl.DataFrame, *, n_boot: int = C.N_BOOT, seed: int = C.SEED) -> dict:
    from scipy import stats

    w = tp.pivot(on="part", index="symbol", values=["bins", "jumps", "btc_jumps", "part_bins"])
    w = w.filter((pl.col("bins_A") >= C.JMP_MIN_COVER * pl.col("part_bins_A")) & (pl.col("bins_B") >= C.JMP_MIN_COVER * pl.col("part_bins_B"))
                 & (pl.col("jumps_A") >= C.JMP_MIN_JUMPS_A))
    if w.height < 10:
        return {"coins": int(w.height), "spearman": None, "p": 1.0, "pass": False, "fail": False}
    xa = np.log((w["jumps_A"].to_numpy() + 0.5) / (w["btc_jumps_A"].to_numpy() + 0.5))
    xb = np.log((w["jumps_B"].to_numpy() + 0.5) / (w["btc_jumps_B"].to_numpy() + 0.5))
    rho = float(stats.spearmanr(xa, xb).statistic)
    rng = np.random.default_rng(seed)
    n = len(xa)
    d = np.array([stats.spearmanr(xa[ix], xb[ix]).statistic for ix in rng.integers(0, n, size=(n_boot, n))])
    d = d[np.isfinite(d)]
    top = xa >= np.quantile(xa, 2 / 3)
    tt = w.filter(pl.Series(top))
    top_ratio = float(tt["jumps_B"].sum() / tt["btc_jumps_B"].sum()) if tt["btc_jumps_B"].sum() > 0 else None
    lb90 = float(np.quantile(d, 0.10))
    p = float((1 + np.sum(d <= 0.3)) / (len(d) + 1)) if (rho >= 0.5 and top_ratio is not None and top_ratio >= 1.5) else 1.0
    return {"coins": int(n), "spearman": rho, "lb90": lb90, "ub90": float(np.quantile(d, 0.90)), "p_le_0.3": float((1 + np.sum(d <= 0.3)) / (len(d) + 1)),
            "p": p, "top_tercile_B_ratio_to_btc": top_ratio, "top_tercile_n": int(top.sum()),
            "median_rate_ratio_A": float(np.exp(np.median(xa))), "median_rate_ratio_B": float(np.exp(np.median(xb))),
            "pass_point": bool(rho >= 0.5 and lb90 > 0.3 and top_ratio is not None and top_ratio >= 1.5),
            "fail": bool(np.quantile(d, 0.90) < 0.3)}


def files() -> list[str]:
    return sorted(glob.glob(str(FLOW1M / "date=*")))
