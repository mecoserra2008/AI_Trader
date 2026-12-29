"""H-TRT-LQBURST and H-TRT-LQELAST: per-coin liquidation traits, Part A (November) against Part B (December).

LQBURST  CS = USD in R-FLOW-2 cluster minutes / total liquidation USD (covered minutes only), per coin and part; the trait
         statistic is logit((U_cl + 1000) / (U_tot + 2000)). Controls per part: ln turnover (mean flow_1m notional per present
         minute) and ln sigma_1h (RMS of hour-end to hour-end log returns from flow_1m closes). Eligible: >= 100 prints and
         >= 3 cluster minutes in each part.
LQELAST  E = sum liquidation USD / sum (OI notional at the bar open x |r_4h| / sigma_4h x cov / 240) over 4h bars with
         cov >= 120 of their 240 minutes covered for the symbol (liquidation USD counts covered minutes only, so the
         denominator is scaled by the covered share); sigma_4h = RMS of the previous 180 4h log returns (point in time);
         OI notional = 4h open interest x the previous 4h close. Control: ln mean 4h turnover in the part. Eligible: >= 10
         such bars, >= 20 prints and E > 0 in each part. Statistic ln E.
Test (both): rank-based partial Spearman of the Part A and Part B statistics across coins, each residualised on its own
part's controls; permutation p (10,000 coin shuffles, H1 rho > 0); Fisher z companion.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from . import common as C
from . import data as D


# ============================================================================ LQBURST
def burst_table(outcome: bool = True) -> pl.DataFrame:
    liq = D.liq_prints()
    hours = D.covered_hours(liq)
    cl = D.clusters()
    rows = []
    for s in sorted(cl["symbol"].unique().to_list()):
        fm = D.flow_minutes(s)
        if fm.height == 0:
            continue
        mins = fm["minute"].to_numpy().astype(np.int64)
        cov = set(mins[D.covered_mask(mins, hours)].tolist())
        lp = liq.filter(pl.col("symbol") == s).with_columns((pl.col("ts") // C.MIN).alias("minute"))
        lp = lp.filter(pl.col("minute").is_in(list(cov)))
        cms = set(cl.filter(pl.col("symbol") == s)["minute"].to_list())
        for p, (lo, hi) in C.PARTS.items():
            q = lp.filter((pl.col("ts") >= lo) & (pl.col("ts") < hi))
            f = fm.filter((pl.col("minute") >= lo // C.MIN) & (pl.col("minute") < hi // C.MIN))
            ncl = sum(1 for m in cms if lo // C.MIN <= m < hi // C.MIN)
            hr = f.filter(pl.col("minute") % 60 == 59).with_columns((pl.col("minute") // 60).alias("h"))
            h, c = hr["h"].to_numpy(), np.log(hr["close"].to_numpy())
            r = np.diff(c)[np.diff(h) == 1] if len(h) > 1 else np.array([])
            row = {"symbol": s, "part": p, "prints": int(q.height), "usd": float(q["usd"].sum()), "clusters": int(ncl),
                   "turnover": float(f["notional"].mean()) if f.height else None, "sigma_1h": float(np.sqrt(np.mean(r * r))) if len(r) > 24 else None}
            if outcome:
                row["usd_cl"] = float(q.filter(pl.col("minute").is_in(list(cms)))["usd"].sum())
            rows.append(row)
    return pl.DataFrame(rows)


def burst_eligible(t: pl.DataFrame) -> list[str]:
    ok = t.filter((pl.col("prints") >= 100) & (pl.col("clusters") >= 3) & pl.col("turnover").is_not_null() & (pl.col("turnover") > 0)
                  & pl.col("sigma_1h").is_not_null() & (pl.col("sigma_1h") > 0))
    g = ok.group_by("symbol").len().filter(pl.col("len") == 2)
    return sorted(g["symbol"].to_list())


def burst_stats(t: pl.DataFrame) -> dict:
    syms = burst_eligible(t)
    w = t.filter(pl.col("symbol").is_in(syms)).with_columns(
        (((pl.col("usd_cl") + 1000.0) / (pl.col("usd") + 2000.0))).alias("cs")).with_columns(
        (pl.col("cs") / (1 - pl.col("cs"))).log().alias("lcs"))
    a = w.filter(pl.col("part") == "A").sort("symbol")
    b = w.filter(pl.col("part") == "B").sort("symbol")
    Xa = np.column_stack([np.log(a["turnover"].to_numpy()), np.log(a["sigma_1h"].to_numpy())])
    Xb = np.column_stack([np.log(b["turnover"].to_numpy()), np.log(b["sigma_1h"].to_numpy())])
    r = C.partial_spearman_perm(a["lcs"].to_numpy(), b["lcs"].to_numpy(), Xa, Xb)
    r |= {"median_cs_A": float(a["cs"].median()) if a.height else None, "median_cs_B": float(b["cs"].median()) if b.height else None,
          "symbols": syms}
    r["pass"] = bool(r["rho"] is not None and r["rho"] >= C.TRAIT_RHO and r["p_perm"] < 0.05)
    r["fail"] = bool(r.get("ub95") is not None and r["ub95"] < C.TRAIT_RHO)
    return r


# ============================================================================ LQELAST
ELAST_MIN_COV = 120          # covered minutes of the symbol in the 4h bar (of 240); the denominator is scaled by cov / 240
ELAST_MIN_BARS = 10
ELAST_MIN_PRINTS = 20


def _duck():
    return D._duck(600)


def elast_inputs() -> tuple[pl.DataFrame, pl.DataFrame]:
    con = _duck()
    lake = C.ROOT / "data" / "lake"
    oi = (lake / "open_interest" / "venue=bybit" / "interval=4h" / "**" / "*.parquet").as_posix()
    br = (lake / "bars" / "venue=bybit" / "price_type=last" / "freq=4h" / "**" / "*.parquet").as_posix()
    lo = C.LIQ_START - 200 * C.H4
    o = pl.from_arrow(con.sql(f"""SELECT symbol, epoch_ms(event_ts)::BIGINT t, open_interest oi, epoch_ms(known_ts)::BIGINT k
        FROM read_parquet('{oi}', hive_partitioning=true, union_by_name=true)
        WHERE epoch_ms(event_ts) >= {lo} AND epoch_ms(event_ts) < {C.AS_OF} AND epoch_ms(known_ts) <= {C.AS_OF}""").to_arrow_table())
    b = pl.from_arrow(con.sql(f"""SELECT symbol, epoch_ms(event_ts)::BIGINT t, close, turnover, epoch_ms(known_ts)::BIGINT k
        FROM read_parquet('{br}', hive_partitioning=true, union_by_name=true)
        WHERE epoch_ms(event_ts) >= {lo} AND epoch_ms(event_ts) < {C.AS_OF} AND epoch_ms(known_ts) <= {C.AS_OF}""").to_arrow_table())
    con.close()
    o = o.sort("k").unique(["symbol", "t"], keep="last").drop("k").sort("symbol", "t")
    b = b.sort("k").unique(["symbol", "t"], keep="last").drop("k").sort("symbol", "t")
    return o, b


def elast_table(outcome: bool = True) -> pl.DataFrame:
    o, b = elast_inputs()
    liq = D.liq_prints()
    hours = D.covered_hours(liq)
    rows = []
    for s in sorted(set(o["symbol"].unique().to_list()) & set(b["symbol"].unique().to_list())):
        bb = b.filter(pl.col("symbol") == s).sort("t")
        t, cl = bb["t"].to_numpy().astype(np.int64), bb["close"].to_numpy().astype(float)
        if len(t) < 200:
            continue
        r = np.full(len(t), np.nan)
        cont = np.diff(t) == C.H4
        r[1:] = np.where(cont, np.diff(np.log(cl)), np.nan)
        prev_close = np.concatenate([[np.nan], np.where(cont, cl[:-1], np.nan)])
        r2 = np.where(np.isfinite(r), r * r, np.nan)
        sig = pl.Series(r2).fill_nan(None).shift(1).rolling_mean(180, min_samples=120).sqrt().to_numpy()
        f = pl.DataFrame({"t": t, "r": r, "sig": sig, "pc": prev_close, "turnover": bb["turnover"].to_numpy()}).join(
            o.filter(pl.col("symbol") == s).select("t", "oi"), on="t", how="left")
        fm = D.flow_minutes(s)["minute"].to_numpy().astype(np.int64)
        cm = fm[D.covered_mask(fm, hours)]
        covbar = pl.DataFrame({"t": cm * C.MIN // C.H4 * C.H4}).group_by("t").len().rename({"len": "cov"})
        lp = liq.filter(pl.col("symbol") == s).with_columns((pl.col("ts") // C.MIN).alias("minute"))
        lp = lp.filter(pl.col("minute").is_in(cm.tolist())).with_columns((pl.col("ts") // C.H4 * C.H4).alias("t"))
        lb = lp.group_by("t").agg(pl.col("usd").sum().alias("usd"), pl.len().alias("prints"))
        f = f.join(covbar, on="t", how="left").join(lb, on="t", how="left").with_columns(pl.col("usd").fill_null(0.0), pl.col("prints").fill_null(0),
                                                                                          pl.col("cov").fill_null(0))
        f = f.filter((pl.col("cov") >= ELAST_MIN_COV) & pl.col("r").is_finite() & pl.col("sig").is_finite() & (pl.col("sig") > 0)
                     & pl.col("oi").is_not_null() & pl.col("pc").is_finite())
        f = f.with_columns((pl.col("oi") * pl.col("pc") * pl.col("r").abs() / pl.col("sig") * pl.col("cov") / 240.0).alias("den"))
        for p, (lo, hi) in C.PARTS.items():
            q = f.filter((pl.col("t") >= lo) & (pl.col("t") < hi))
            row = {"symbol": s, "part": p, "bars": int(q.height), "prints": int(q["prints"].sum()), "den": float(q["den"].sum()),
                   "turnover": float(q["turnover"].mean()) if q.height else None}
            if outcome:
                row["usd"] = float(q["usd"].sum())
            rows.append(row)
    return pl.DataFrame(rows)


def elast_eligible(t: pl.DataFrame) -> list[str]:
    cond = (pl.col("bars") >= ELAST_MIN_BARS) & (pl.col("prints") >= ELAST_MIN_PRINTS) & (pl.col("den") > 0) & pl.col("turnover").is_not_null() & (pl.col("turnover") > 0)
    if "usd" in t.columns:
        cond = cond & (pl.col("usd") > 0)
    g = t.filter(cond).group_by("symbol").len().filter(pl.col("len") == 2)
    return sorted(g["symbol"].to_list())


def elast_stats(t: pl.DataFrame) -> dict:
    syms = elast_eligible(t)
    w = t.filter(pl.col("symbol").is_in(syms)).with_columns((pl.col("usd") / pl.col("den")).log().alias("le"))
    a = w.filter(pl.col("part") == "A").sort("symbol")
    b = w.filter(pl.col("part") == "B").sort("symbol")
    r = C.partial_spearman_perm(a["le"].to_numpy(), b["le"].to_numpy(), np.log(a["turnover"].to_numpy()), np.log(b["turnover"].to_numpy()))
    r |= {"median_lnE_A": float(a["le"].median()) if a.height else None, "median_lnE_B": float(b["le"].median()) if b.height else None,
          "symbols": syms}
    r["pass"] = bool(r["rho"] is not None and r["rho"] >= C.TRAIT_RHO and r["p_perm"] < 0.05)
    r["fail"] = bool(r.get("ub95") is not None and r["ub95"] < C.TRAIT_RHO)
    return r
