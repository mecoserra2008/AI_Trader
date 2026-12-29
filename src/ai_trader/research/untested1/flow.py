"""H-F3, H-F1, H-F4 on the lake's flow_1m (exact 1-minute rollup of flow_3s), internal Part A / Part B split.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.untested1.flow
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import polars as pl
from scipy import stats

from ai_trader.research.calendar import add_calendar
from ai_trader.research.frame import market_frame
from ai_trader.research.regimes import label
from ai_trader.research.untested1.common import AS_OF, FLOW_END, FLOW_START, OUT, PART_B, SEED, guard, nw_t, ols_hac, save_json
from ai_trader.storage.lake import Lake

SPOT = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "HYPEUSDT", "NEARUSDT", "PEPEUSDT", "ENAUSDT", "DOGEUSDT", "SUIUSDT",
        "TRUMPUSDT", "WLDUSDT", "UNIUSDT", "LINKUSDT", "BNBUSDT", "AAVEUSDT", "LITUSDT", "XAUTUSDT", "BEAMUSDT", "PUMPUSDT"]
PERP_OF = {s: s for s in SPOT} | {"PEPEUSDT": "1000PEPEUSDT", "PUMPUSDT": "PUMPFUNUSDT"}
PERPS = [PERP_OF[s] for s in SPOT]
COLS = ["symbol", "event_ts", "buy_notional", "sell_notional", "mid", "ofi", "depth_bid_25", "depth_ask_25", "book_cov", "known_ts"]


def grid(lake: Lake, category: str, symbols: list[str]) -> pl.DataFrame:
    df = lake.read_asof("flow_1m", AS_OF, symbols=symbols, start=FLOW_START, end=FLOW_END, filters={"category": category}, columns=COLS)
    df = df.drop("known_ts").with_columns(pl.col("event_ts").dt.replace_time_zone("UTC") if df["event_ts"].dtype.time_zone is None else pl.col("event_ts").dt.convert_time_zone("UTC"))
    ts = pl.datetime_range(FLOW_START, FLOW_END - timedelta(minutes=1), "1m", time_zone="UTC", eager=True).alias("event_ts")
    out = []
    for s in symbols:
        g = pl.DataFrame({"event_ts": ts}).with_columns(pl.lit(s).alias("symbol"))
        g = g.join(df.filter(pl.col("symbol") == s).drop("symbol"), on="event_ts", how="left").with_columns(
            pl.col("event_ts").is_in(df.filter(pl.col("symbol") == s)["event_ts"].implode()).alias("present"))
        out.append(g)
    return pl.concat(out)


def part_of(ts: pl.Expr) -> pl.Expr:
    return pl.when(ts < PART_B).then(pl.lit("A")).otherwise(pl.lit("B"))


# ======================================================================== H-F3
def f3_features(g: pl.DataFrame) -> pl.DataFrame:
    a = 2 / (15 + 1)
    return g.sort("event_ts").with_columns(
        (pl.col("buy_notional").fill_null(0) - pl.col("sell_notional").fill_null(0)).alias("D")
    ).with_columns(pl.col("D").ewm_mean(alpha=a, adjust=False).alias("E")).with_columns(
        pl.when(pl.col("present")).then(pl.col("E")).otherwise(None).alias("E_obs")
    ).with_columns(
        pl.col("E_obs").shift(1).rolling_mean(1440, min_samples=720).alias("E_mu"),
        pl.col("E_obs").shift(1).rolling_std(1440, min_samples=720).alias("E_sd"),
    ).with_columns(pl.when(pl.col("E_sd") > 0).then((pl.col("E") - pl.col("E_mu")) / pl.col("E_sd")).otherwise(None).alias("z"))


def h_f3(spot: pl.DataFrame, lin: pl.DataFrame, cells: dict) -> dict:
    evs = []
    for s in SPOT:
        p = PERP_OF[s]
        a = f3_features(spot.filter(pl.col("symbol") == s)).select("event_ts", pl.col("z").alias("zs"))
        b = f3_features(lin.filter(pl.col("symbol") == p)).select("event_ts", pl.col("z").alias("zp"), "mid", "present")
        d = b.join(a, on="event_ts", how="left").sort("event_ts")
        lm = np.log(d["mid"].to_numpy().astype(float))
        r1 = np.r_[np.nan, np.diff(lm)]
        sig1 = pl.Series(r1 ** 2).shift(0).rolling_mean(60, min_samples=45).sqrt().to_numpy()
        zs, zp = d["zs"].to_numpy().astype(float), d["zp"].to_numpy().astype(float)
        flag = (np.abs(zs) > 1.5) & (np.abs(zp) > 1.5) & (np.sign(zs) != np.sign(zp)) & np.isfinite(zs) & np.isfinite(zp)
        last = -10**9
        ts = d["event_ts"].to_list()
        n = len(lm)
        for i in np.flatnonzero(flag):
            if i - last <= 60:
                continue
            last = i
            if not (np.isfinite(sig1[i]) and sig1[i] > 0 and np.isfinite(lm[i])):
                continue
            rec = {"symbol": p, "event_ts": ts[i], "sign": float(np.sign(zs[i]))}
            for h in (5, 15, 30, 60):
                if i + h < n and np.isfinite(lm[i + h]):
                    r = lm[i + h] - lm[i]
                    rec[f"z{h}"] = np.sign(zs[i]) * r / (sig1[i] * np.sqrt(h))
                    rec[f"bp{h}"] = np.sign(zs[i]) * 1e4 * r
                else:
                    rec[f"z{h}"] = rec[f"bp{h}"] = np.nan
            rec["cell"] = cells.get(p, {}).get(ts[i].replace(minute=0, second=0, microsecond=0) - timedelta(hours=1))
            evs.append(rec)
    e = pl.DataFrame(evs, infer_schema_length=None).with_columns(part_of(pl.col("event_ts")).alias("part"),
                                                                pl.col("event_ts").dt.truncate("1h").alias("hour"))
    res = {}
    for part in ("A", "B", "all"):
        g = e if part == "all" else e.filter(pl.col("part") == part)
        res[part] = {"n_events": g.height}
        for h in (5, 15, 30, 60):
            c = g.filter(pl.col(f"z{h}").is_not_nan()).group_by("hour").agg(pl.col(f"z{h}").mean(), pl.col(f"bp{h}").mean()).sort("hour")
            t = nw_t(c[f"z{h}"].to_numpy(), 1)
            res[part][f"h{h}"] = {**t, "mean_bp": float(c[f"bp{h}"].mean()) if c.height else float("nan"), "n_hours": c.height}
    res["by_cell_h60_all"] = {str(k[0]): {"n": v.height, "mean_z": float(v["z60"].drop_nans().mean() or float("nan"))}
                              for k, v in e.group_by(["cell"])}
    A, B = res["A"], res["B"]
    passed = [h for h in (15, 60) if A[f"h{h}"]["mean"] > 0 and A[f"h{h}"]["t"] > 2]
    confirmed = [h for h in passed if B[f"h{h}"]["mean"] > 0 and B[f"h{h}"]["p_gt"] < 0.05]
    if confirmed:
        v = "supports"
    elif all(A[f"h{h}"]["mean"] < 0 and A[f"h{h}"]["t"] < -2 for h in (15, 60)):
        v = "contradicts"
    else:
        v = "inconclusive"
    res["verdict"] = v
    res["decisive_p"] = min(A["h15"]["p_gt"], A["h60"]["p_gt"])
    e.write_parquet(guard(OUT / "f3_events.parquet"))
    return res


# ======================================================================== H-F1
def f1_symbol(g: pl.DataFrame) -> pl.DataFrame:
    g = g.sort("event_ts").with_columns(((pl.col("depth_bid_25") + pl.col("depth_ask_25")) / (2 * pl.col("mid"))).alias("dep"))
    g = g.with_columns(pl.col("dep").shift(1).rolling_mean(60, min_samples=45).alias("Dbar"))
    g = g.with_columns(pl.when(pl.col("Dbar") > 0).then(pl.col("ofi") / pl.col("Dbar")).otherwise(None).alias("ofi_n"))
    lm = pl.col("mid").log()
    return g.with_columns(
        (1e4 * (lm - lm.shift(1))).alias("r"),
        (1e4 * (lm.shift(-5) - lm)).alias("y5"),
        (1e4 * (lm.shift(-1) - lm)).alias("y1"),
        pl.col("ofi_n").ewm_mean(alpha=2 / 6, adjust=False, ignore_nulls=True).alias("ema"),
    ).with_columns(part_of(pl.col("event_ts")).alias("part"))


def h_f1(lin: pl.DataFrame) -> dict:
    per = {}
    frames = []
    for p in PERPS:
        g = f1_symbol(lin.filter(pl.col("symbol") == p))
        frames.append(g.select("event_ts", "part", "r", "ofi_n", "ema", "y5").with_columns(pl.lit(p).alias("symbol")))
        per[p] = {}
        for part in ("A", "B"):
            q = g.filter(pl.col("part") == part)
            c = q.select("r", "ofi_n").drop_nulls().drop_nans()
            cr = ols_hac(c["r"].to_numpy(), np.column_stack([np.ones(c.height), c["ofi_n"].to_numpy()]), 1) if c.height > 100 else None
            pr = q.select("y5", "ema").drop_nulls().drop_nans()
            pf = ols_hac(pr["y5"].to_numpy(), np.column_stack([np.ones(pr.height), pr["ema"].to_numpy()]), 5) if pr.height > 100 else None
            p1 = q.select("y1", "ema").drop_nulls().drop_nans()
            pf1 = ols_hac(p1["y1"].to_numpy(), np.column_stack([np.ones(p1.height), p1["ema"].to_numpy()]), 1) if p1.height > 100 else None
            rec = {"r2_contemp": cr["r2"] if cr else float("nan"), "n_c": cr["n"] if cr else 0,
                   "slope_c": float(cr["beta"][1]) if cr else float("nan"),
                   "slope_p5": float(pf["beta"][1]) if pf else float("nan"),
                   "t_p5": float(pf["beta"][1] / np.sqrt(pf["cov"][1, 1])) if pf else float("nan"), "n_p": pf["n"] if pf else 0,
                   "t_p1": float(pf1["beta"][1] / np.sqrt(pf1["cov"][1, 1])) if pf1 else float("nan")}
            rec["pass"] = bool(rec["r2_contemp"] > 0.2 and rec["slope_p5"] > 0 and rec["t_p5"] > 2)
            per[p][part] = rec
    # pooled (descriptive): per-minute cross-symbol means of z-scored variables
    allf = pl.concat(frames)
    pooled = {}
    for part in ("A", "B"):
        q = allf.filter(pl.col("part") == part).with_columns(
            [((pl.col(c) - pl.col(c).mean().over("symbol")) / pl.col(c).std().over("symbol")).alias(c) for c in ("r", "ofi_n", "ema", "y5")])
        m = q.group_by("event_ts").agg(pl.col("r", "ofi_n", "ema", "y5").mean()).sort("event_ts").drop_nulls().drop_nans()
        c = ols_hac(m["r"].to_numpy(), np.column_stack([np.ones(m.height), m["ofi_n"].to_numpy()]), 1)
        f = ols_hac(m["y5"].to_numpy(), np.column_stack([np.ones(m.height), m["ema"].to_numpy()]), 5)
        pooled[part] = {"r2_contemp": c["r2"], "t_pred5": float(f["beta"][1] / np.sqrt(f["cov"][1, 1])), "n": m.height}
    nA = sum(per[p]["A"]["pass"] for p in PERPS)
    nB = sum(per[p]["B"]["pass"] for p in PERPS)
    btc_eth = all(per[p]["A"]["r2_contemp"] > 0.2 for p in ("BTCUSDT", "ETHUSDT"))
    r2A = sum(per[p]["A"]["r2_contemp"] > 0.2 for p in PERPS)
    tA = sum(per[p]["A"]["t_p5"] > 2 for p in PERPS)
    if nA >= 10 and btc_eth and nB >= 10:
        v = "supports"
    elif r2A < 5 and tA < 5:
        v = "contradicts"
    else:
        v = "inconclusive"
    # decisive p: binomial share of Part-A passes vs 1/2 is not the rule; report the median predictive one-sided p
    pA = [stats.norm.sf(per[p]["A"]["t_p5"]) for p in PERPS if np.isfinite(per[p]["A"]["t_p5"])]
    return {"per_symbol": per, "pooled": pooled, "n_pass_A": nA, "n_pass_B": nB, "btc_eth_r2_gt_02_A": btc_eth,
            "n_r2_gt_02_A": int(r2A), "n_tpred_gt2_A": int(tA),
            "median_r2_A": float(np.nanmedian([per[p]["A"]["r2_contemp"] for p in PERPS])),
            "median_tpred_A": float(np.nanmedian([per[p]["A"]["t_p5"] for p in PERPS])),
            "verdict": v, "decisive_p": float(np.median(pA)) if pA else float("nan")}


# ======================================================================== H-F4
def h_f4(lin: pl.DataFrame, B: int = 2000) -> dict:
    rows = []
    for p in PERPS:
        g = lin.filter(pl.col("symbol") == p).sort("event_ts")
        g = g.with_columns(((pl.col("depth_bid_25") + pl.col("depth_ask_25"))).alias("d25"))
        lm = pl.col("mid").log()
        g = g.with_columns((1e4 * (lm - lm.shift(1))).alias("r"), (1e4 * (lm.shift(-1) - lm)).alias("rn"),
                           (pl.col("ofi") / (pl.col("d25") / pl.col("mid"))).alias("x"),
                           pl.when(pl.col("book_cov") >= 0.5).then(pl.col("d25").log()).otherwise(None).alias("ld"))
        rows.append(g.select("symbol", "event_ts", "r", "rn", "x", "ld"))
    d = pl.concat(rows)
    d = d.with_columns(add_calendar(d.select("event_ts"))["tradfi_weekend"].alias("we"), part_of(pl.col("event_ts")).alias("part"),
                       pl.col("event_ts").dt.truncate("1w").alias("week"))
    # sufficient statistics per (part, symbol, week, flag)
    ss = d.group_by("part", "symbol", "week", "we").agg(
        pl.col("ld").drop_nulls().drop_nans().sum().alias("sld"), pl.col("ld").drop_nulls().drop_nans().len().alias("nld"),
        *[pl.when(pl.col("x").is_not_null() & pl.col("x").is_not_nan() & pl.col("r").is_not_null() & pl.col("r").is_not_nan())
          .then(e).otherwise(None).sum().alias(nm) for nm, e in (("sx", pl.col("x")), ("sy", pl.col("r")), ("sxy", pl.col("x") * pl.col("r")),
                                                                 ("sxx", pl.col("x") ** 2), ("nxy", pl.lit(1.0)))])
    rng = np.random.default_rng(SEED)
    out = {}
    for part in ("A", "B"):
        s = ss.filter(pl.col("part") == part)
        weeks = sorted(s["week"].unique().to_list())
        syms = PERPS
        W, S = len(weeks), len(syms)
        wi = {w: i for i, w in enumerate(weeks)}
        si = {x: i for i, x in enumerate(syms)}
        arr = np.zeros((2, S, W, 7))
        for r in s.iter_rows(named=True):
            arr[int(r["we"]), si[r["symbol"]], wi[r["week"]]] = [r["sld"] or 0, r["nld"] or 0, r["sx"] or 0, r["sy"] or 0, r["sxy"] or 0, r["sxx"] or 0, r["nxy"] or 0]

        def stat(a):
            tot = a.sum(axis=2)  # (2, S, 7)
            with np.errstate(invalid="ignore", divide="ignore"):
                md = tot[..., 0] / tot[..., 1]
                n, sx, sy, sxy, sxx = tot[..., 6], tot[..., 2], tot[..., 3], tot[..., 4], tot[..., 5]
                slope = (sxy - sx * sy / n) / (sxx - sx ** 2 / n)
            d1 = np.nanmean(md[1] - md[0])
            d2 = np.nanmean(slope[1] - slope[0])
            return d1, d2, md, slope

        d1, d2, md, slope = stat(arr)
        bs = np.empty((B, 2))
        for b in range(B):
            idx = rng.integers(0, W, W)
            bs[b] = stat(arr[:, :, idx, :])[:2]
        lo1, hi1 = np.nanpercentile(bs[:, 0], [2.5, 97.5])
        lo2, hi2 = np.nanpercentile(bs[:, 1], [2.5, 97.5])
        out[part] = {"weeks": [str(w) for w in weeks], "D1": float(d1), "D1_ci": [float(lo1), float(hi1)],
                     "D1_p_lt": float((1 + np.sum(bs[:, 0] >= 0)) / (B + 1)), "D1_p_gt": float((1 + np.sum(bs[:, 0] <= 0)) / (B + 1)),
                     "D2": float(d2), "D2_ci": [float(lo2), float(hi2)],
                     "D2_p_lt": float((1 + np.sum(bs[:, 1] >= 0)) / (B + 1)), "D2_p_gt": float((1 + np.sum(bs[:, 1] <= 0)) / (B + 1)),
                     "depth_ratio_median": float(np.nanmedian(np.exp(md[1] - md[0]))),
                     "slope_wd_median": float(np.nanmedian(slope[0])), "slope_we_median": float(np.nanmedian(slope[1]))}
    # Kendall tau (descriptive): ofi z vs next-minute return, by flag, mean over symbols, full window
    taus = {0: [], 1: []}
    for p in PERPS:
        g = d.filter(pl.col("symbol") == p).drop_nulls(["x", "rn"]).filter(pl.col("x").is_not_nan() & pl.col("rn").is_not_nan())
        for fl in (0, 1):
            q = g.filter(pl.col("we") == bool(fl))
            if q.height > 200:
                taus[fl].append(stats.kendalltau(q["x"].to_numpy(), q["rn"].to_numpy()).statistic)
    out["kendall_tau_next_min"] = {"weekday": float(np.nanmean(taus[0])), "weekend": float(np.nanmean(taus[1]))}
    A, Bp = out["A"], out["B"]
    a_ok = A["D1"] < 0 and A["D1_ci"][1] < 0 and (A["D2_ci"][1] < 0 or A["D2_ci"][0] > 0)
    b_ok = Bp["D1"] < 0 and Bp["D1_p_lt"] < 0.05 and ((A["D2"] < 0 and Bp["D2"] < 0 and Bp["D2_p_lt"] < 0.05) or (A["D2"] > 0 and Bp["D2"] > 0 and Bp["D2_p_gt"] < 0.05))
    if a_ok and b_ok:
        v = "supports"
    elif A["D1"] > 0 and A["D1_ci"][0] > 0:
        v = "contradicts"
    else:
        v = "inconclusive"
    out["verdict"] = v
    out["decisive_p"] = max(A["D1_p_lt"], min(A["D2_p_lt"], A["D2_p_gt"]) * 2)
    return out


def perp_cells() -> dict:
    cells = {}
    for p in PERPS:
        try:
            f = label(market_frame(p, "1h", AS_OF, start=FLOW_START - timedelta(days=200), burn_in=False, funding=False, oi=False), 1.0)
        except Exception:  # noqa: BLE001
            continue
        cells[p] = dict(zip(f["event_ts"].to_list(), f["cell"].to_list(), strict=True))
    return cells


def run() -> dict:
    lake = Lake()
    lin = grid(lake, "linear", PERPS)
    spot = grid(lake, "spot", SPOT)
    cov = {"linear_rows_present": int(lin["present"].sum()), "spot_rows_present": int(spot["present"].sum()),
           "grid_rows_per_symbol": lin.height // len(PERPS)}
    out = {"as_of": AS_OF, "coverage": cov, "H-F3": h_f3(spot, lin, perp_cells())}
    del spot
    out["H-F1"] = h_f1(lin)
    out["H-F4"] = h_f4(lin)
    save_json("flow_results.json", out)
    return out


if __name__ == "__main__":
    import json
    r = run()
    print(json.dumps({k: (v if k != "H-F1" else {kk: vv for kk, vv in v.items() if kk != "per_symbol"}) for k, v in r.items()}, indent=1, default=str)[:8000])
