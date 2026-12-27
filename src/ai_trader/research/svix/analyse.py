"""SVIX + MKOUT statistics (registered block SVIX, research/hypotheses_pending/SVIX.yaml).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.svix.analyse svix|mkout
      -> data/research/svix/{svix,mkout}_results.json, svix_trades_primary.parquet
"""

from __future__ import annotations

import json
import math
import sys
from datetime import date, timedelta

import numpy as np
import polars as pl

from ai_trader.research.optw2 import stats as ST
from ai_trader.research.svix import signals as SG
from ai_trader.research.svix import trades as TR

COINS = ("BTC", "ETH")
N_PRIOR = 1001                  # OPTW2's DSR count (455 earlier options trials + 182 variants x 3 streams)
GRID_W = (15, 60, 240)
GRID_K = (0.75, 1.0, 1.5, 2.0)


def _f(x):
    return float(x) if x is not None and np.isfinite(x) else None


def seg_block(x: np.ndarray, days: list[date]) -> dict:
    return ST.seg_stats(x, days, 5, 365.0)


def run_var(books: dict, v: TR.Var) -> list[pl.DataFrame]:
    out = []
    for c, b in books.items():
        t = b.run(v)
        if t.height:
            out.append(t.with_columns(pl.lit(c).alias("coin")))
    return out


def summarize(tr: list[pl.DataFrame], col: str = "net_bp") -> dict:
    x, days = TR.daily(tr, col)
    st = seg_block(x, days)
    allt = pl.concat([t for t in tr if t.height], how="diagonal_relaxed") if tr else pl.DataFrame()
    fill = {}
    for s in ("IS", "HO"):
        g = allt.filter((pl.col("eday") < SG.CUT) if s == "IS" else (pl.col("eday") >= SG.CUT)) if allt.height else allt
        if g.height:
            fill[s] = {"signals": g.height, "filled": int(g["filled"].sum()), "fill_rate": float(g["filled"].mean()),
                       "exit_types": {k: int(v) for k, v in g.filter(pl.col("filled"))["exit"].value_counts().iter_rows()}}
    return {"daily": st, "trade_level": TR.clustered(tr, col), "fill": fill, "series": (x, days)}


def sign_placebo(base: list[pl.DataFrame], flip: list[pl.DataFrame], actual_is: float, reps: int = 2000, seed: int = 20261227) -> dict:
    """Random direction per signal on REAL prints of that direction (NaN when unfilled), IS pooled daily mean vs actual."""
    rows = []
    for a, b in zip(base, flip, strict=True):
        j = a.select("coin", "day", "instrument", "eday", pl.col("net_bp").alias("n1")).join(
            b.select("day", "instrument", pl.col("net_bp").alias("n2")), on=["day", "instrument"], how="left")
        rows.append(j)
    t = pl.concat(rows).filter(pl.col("eday") < SG.CUT)
    n1, n2 = t["n1"].to_numpy().astype(float), t["n2"].fill_null(float("nan")).to_numpy().astype(float)
    key = (t["coin"] + "|" + t["eday"].cast(pl.String)).to_numpy()
    uk, ki = np.unique(key, return_inverse=True)
    day_of = np.array([k.split("|")[1] for k in uk])
    ud, di = np.unique(day_of, return_inverse=True)
    rng = np.random.default_rng(seed)
    sims = []
    for _ in range(reps):
        pick = np.where(rng.random(len(n1)) < 0.5, n1, n2)
        ok = np.isfinite(pick)
        s = np.bincount(ki[ok], weights=pick[ok], minlength=len(uk))
        c = np.bincount(ki[ok], minlength=len(uk))
        with np.errstate(all="ignore"):
            cd = s / c
        okc = np.isfinite(cd)
        sd = np.bincount(di[okc], weights=cd[okc], minlength=len(ud))
        nd = np.bincount(di[okc], minlength=len(ud))
        with np.errstate(all="ignore"):
            dm = sd / nd
        sims.append(np.nanmean(dm))
    sims = np.array(sims)
    return {"p": float(np.mean(sims >= actual_is)), "actual_IS": actual_is, "placebo_mean": float(np.nanmean(sims)), "reps": reps,
            "n_signals_IS": len(n1), "flip_fill_share": float(np.isfinite(n2).mean())}


def book_test(trades: list[pl.DataFrame], ncap: float, wf: bool = True, volscale: bool = False) -> dict:
    """H-SVIX-5: v1c + gate x stream (fixed notional, or the OPTW2-style vol-scaled 1/3 version)."""
    import pandas as pd

    v = pd.read_parquet(SG.ROOT / "data" / "research" / "bookv1" / "book_daily_v1c.parquet")
    bmap = {d.date(): float(x) for d, x in v["v1c"].items()}
    t = pl.concat([x.filter(pl.col("net_bp").is_finite()).select("eday", "net_bp") for x in trades if x.height])
    sday = dict(t.group_by("eday").agg(pl.col("net_bp").sum()).iter_rows())
    d0, d1 = SG.T0, min(SG.SIG_END, max(bmap))
    days = [d0 + timedelta(days=i) for i in range((d1 - d0).days + 1)]
    days = [d for d in days if d in bmap]
    r = np.array([sday.get(d, 0.0) * 1e-4 * ncap for d in days])
    b = np.array([bmap[d] for d in days])
    z = ST.vol_scale(r) / 3.0 if volscale else r
    wk: dict = {}
    for d, x in zip(days, r, strict=True):
        wk[ST.week_of(d)] = wk.get(ST.week_of(d), 0.0) + x
    weeks = sorted(wk)
    wv = np.array([wk[w] for w in weeks])
    gates, gate = {}, np.zeros(len(days), bool)
    for i, d in enumerate(days):
        g0 = date(d.year, 1 if d.month < 7 else 7, 1)
        if g0 not in gates:
            m = np.array([w < g0 for w in weeks])
            x = wv[m]
            if len(x) >= 26:
                rr = ST.nw_mean(x, 4)
                gates[g0] = bool(rr["mean"] > 0 and ST.p_one(rr["t"]) < 0.15)
            else:
                gates[g0] = False
        gate[i] = gates[g0] if wf else True
    bp = b + np.where(gate, z, 0.0)
    segs = {"IS": np.array([d < SG.CUT for d in days]), "HO": np.array([d >= SG.CUT for d in days])}
    eq = np.cumprod(1 + b)
    ddn = eq / np.maximum.accumulate(eq) - 1 < -0.02
    lo = b <= np.quantile(b, 0.10)
    rec = {"ncap": ncap, "walk_forward": wf, "volscaled_third": volscale, "n_days": len(days), "gates": {str(k): v for k, v in gates.items()},
           "corr": float(np.corrcoef(r, b)[0, 1]), "corr_dd_days": float(np.corrcoef(r[ddn], b[ddn])[0, 1]) if ddn.sum() > 30 else None,
           "corr_lower_tail": float(np.corrcoef(r[lo], b[lo])[0, 1]) if lo.sum() > 30 else None, "stream_ann_ret": float(r.mean() * 365)}
    for s, m in segs.items():
        if m.sum() < 60:
            continue
        rec[f"delta_{s}"] = ST.boot_delta(b[m], bp[m])
        rec[f"sharpe_v1c_{s}"] = ST.sharpe_d(b[m])
        rec[f"sharpe_new_{s}"] = ST.sharpe_d(bp[m])
        rec[f"maxdd_v1c_{s}"] = ST.max_dd(b[m])
        rec[f"maxdd_new_{s}"] = ST.max_dd(bp[m])
        rec[f"on_share_{s}"] = float(gate[m].mean())
        rec[f"stream_ret_{s}"] = float(r[m].mean() * 365)
    return rec


def run_svix() -> dict:
    books = {c: TR.Book(c) for c in COINS}
    res: dict = {"n_prior": N_PRIOR, "variants": {}}
    prim = TR.Var()
    tp = run_var(books, prim)
    pl.concat(tp, how="diagonal_relaxed").write_parquet(SG.OUT / "svix_trades_primary.parquet")
    S = summarize(tp)
    x, days = S.pop("series")
    res["H-SVIX-1"] = S
    # placebos
    tf = run_var(books, TR.Var(flip=True))
    sp = sign_placebo(tp, tf, S["daily"]["IS"]["mean"])
    shifts = {}
    for L in range(5, SG.SHIFT_MAX + 1):
        ts = run_var(books, TR.Var(shift=L))
        xs, ds = TR.daily(ts)
        st = seg_block(xs, ds)
        shifts[L] = {"IS_mean": st["IS"]["mean"], "IS_n": st["IS"]["n"], "HO_mean": st["HO"]["mean"]}
    act = S["daily"]["IS"]["mean"]
    pm = np.array([v["IS_mean"] for v in shifts.values()], float)
    tsp = {"p": float((1 + np.sum(pm[np.isfinite(pm)] >= act)) / (1 + np.isfinite(pm).sum())), "shifts": shifts, "placebo_mean": float(np.nanmean(pm))}
    res["placebo_sign"], res["placebo_shift"] = sp, tsp
    ok = bool(sp["p"] < 0.15 and tsp["p"] < 0.15)
    res["H-SVIX-1"]["verdict"] = ST.verdict(S["daily"], placebo_ok=ok)
    # decomposition (D-SVIX-3)
    allp = pl.concat(tp, how="diagonal_relaxed").filter(pl.col("filled") & pl.col("net_bp").is_finite())
    dec = {}
    for s in ("IS", "HO"):
        g = allp.filter((pl.col("eday") < SG.CUT) if s == "IS" else (pl.col("eday") >= SG.CUT))
        if g.height == 0:
            continue
        dec[s] = {"n": g.height, "net_bp": float(g["net_bp"].mean()), "gross_bp": float(g["gross_bp"].mean()), "cost_bp": float(g["cost_bp"].mean()),
                  "cross0_bp": float(g["cross0_bp"].mean()), "cross1_bp": float(g.filter(pl.col("exit") != "settle")["cross1_bp"].mean()),
                  "h0_model_bp": float(g["h0_bp"].mean()), "cross0_minus_h0_bp": float((g["cross0_bp"] - g["h0_bp"]).mean()),
                  "cross0_median": float(g["cross0_bp"].median()), "h0_median": float(g["h0_bp"].median()),
                  "lvl_bp": float(g["lvl_bp"].drop_nans().mean()) if g["lvl_bp"].is_finite().any() else None,
                  "net_minus_lvl_bp": float((g["net_bp"] - g["lvl_bp"]).drop_nans().mean()) if g["lvl_bp"].is_finite().any() else None,
                  "model_net_bp_same_trades": float(g["model_net_bp"].drop_nulls().mean()) if g["model_net_bp"].is_not_null().any() else None,
                  "n_model": int(g["model_net_bp"].is_not_null().sum()), "hold_h_median": float(g["hold_h"].median()),
                  "time_to_fill_min_median": float(((g["ts0"] - g["a8"]) / 60000).median()), "amt0_median": float(g["amt0"].median()),
                  "top5pct_share": float(np.sort(g["net_bp"].to_numpy())[::-1][: max(1, g.height // 20)].sum() / g["net_bp"].sum()) if g["net_bp"].sum() != 0 else None}
        bk = {}
        g2 = g.with_columns((pl.col("tau") * 365).alias("dte"), pl.col("delta0").abs().alias("ad"))
        g2 = g2.with_columns(pl.when(pl.col("dte") <= 10).then(pl.lit("t<=10d")).when(pl.col("dte") <= 45).then(pl.lit("t11-45d")).otherwise(pl.lit("t>45d")).alias("tb"),
                             pl.when(pl.col("ad") >= 0.25).then(pl.lit("d>=25")).when(pl.col("ad") >= 0.10).then(pl.lit("d10-25")).otherwise(pl.lit("d<10")).alias("db"))
        for (tb, db), gg in g2.group_by(["tb", "db"]):
            bk[f"{tb}|{db}"] = {"n": gg.height, "net_bp": float(gg["net_bp"].mean()), "cross0_bp": float(gg["cross0_bp"].mean()), "h0_bp": float(gg["h0_bp"].mean())}
        dec[s]["buckets"] = bk
        dec[s]["by_coin"] = {c: {"n": gg.height, "net_bp": float(gg["net_bp"].mean())} for (c,), gg in g.group_by(["coin"])}
        dec[s]["by_year"] = {str(y): {"n": gg.height, "net_bp": float(gg["net_bp"].mean())} for (y,), gg in g.with_columns(pl.col("eday").dt.year().alias("y")).group_by(["y"])}
    unseen = allp.filter(((pl.col("coin") == "BTC") & (pl.col("day") > SG.FV_END["BTC"])) | ((pl.col("coin") == "ETH") & (pl.col("day") > SG.FV_END["ETH"])))
    dec["unseen_signal_days"] = {"n": unseen.height, "net_bp": float(unseen["net_bp"].mean()) if unseen.height else None}
    res["D-SVIX-3"] = dec
    # H-SVIX-4 surface-hedged
    sh = [t.with_columns((pl.col("net_bp") - pl.col("lvl_bp")).alias("sh_bp")) for t in tp]
    S4 = summarize(sh, "sh_bp")
    S4.pop("series")
    S4["verdict"] = ST.verdict(S4["daily"])
    res["H-SVIX-4"] = S4
    # H-SVIX-2 replica set
    trp = run_var(books, TR.Var(sel="rep"))
    S2 = summarize(trp)
    S2.pop("series")
    trf = run_var(books, TR.Var(sel="rep", flip=True))
    sp2 = sign_placebo(trp, trf, S2["daily"]["IS"]["mean"])
    sh2 = []
    for L in range(5, SG.SHIFT_MAX + 1):
        xs, ds = TR.daily(run_var(books, TR.Var(sel="rep", shift=L)))
        sh2.append(seg_block(xs, ds)["IS"]["mean"])
    sh2 = np.array(sh2, float)
    p2 = float((1 + np.sum(sh2[np.isfinite(sh2)] >= S2["daily"]["IS"]["mean"])) / (1 + np.isfinite(sh2).sum()))
    S2["placebo_sign"], S2["placebo_shift_p"] = sp2, p2
    S2["verdict"] = ST.verdict(S2["daily"], placebo_ok=bool(sp2["p"] < 0.15 and p2 < 0.15))
    allr = pl.concat(trp, how="diagonal_relaxed").filter(pl.col("net_bp").is_finite())
    S2["model_net_bp_same_trades"] = {s: float(allr.filter((pl.col("eday") < SG.CUT) if s == "IS" else (pl.col("eday") >= SG.CUT))["model_net_bp"].mean()) for s in ("IS", "HO")}
    res["H-SVIX-2"] = S2
    # neighbourhood (H-SVIX-6) + sensitivities
    grid = {}
    srs = []
    for W in GRID_W:
        for k in GRID_K:
            v = TR.Var(W=W, k=k)
            tv = tp if v == prim else run_var(books, v)
            xs, ds = TR.daily(tv)
            st = seg_block(xs, ds)
            grid[v.name()] = {"IS": st["IS"], "HO": st["HO"]}
            if np.isfinite(st["IS"].get("sr_w", np.nan)):
                srs.append(st["IS"]["sr_w"])
    sgn = np.sign(S["daily"]["IS"]["mean"])
    same_is = sum(1 for g in grid.values() if np.sign(g["IS"]["mean"]) == sgn)
    same_ho = sum(1 for g in grid.values() if np.isfinite(g["HO"]["mean"]) and np.sign(g["HO"]["mean"]) == sgn)
    med_is = float(np.median([g["IS"]["mean"] for g in grid.values()]))
    med_ho = float(np.nanmedian([g["HO"]["mean"] for g in grid.values()]))
    is_ok = same_is >= 9 and np.sign(med_is) == sgn
    ho_ok = same_ho >= 9 and np.sign(med_ho) == sgn
    v6 = "supports" if (is_ok and ho_ok) else ("contradicts" if same_is < 6 else "inconclusive")
    bhp = {k: g["IS"]["p"] for k, g in grid.items()}
    res["H-SVIX-6"] = {"grid": grid, "same_sign_IS": same_is, "same_sign_HO": same_ho, "median_IS": med_is, "median_HO": med_ho,
                       "primary_sign": float(sgn), "bh_q_IS": ST.bh(bhp) if hasattr(ST, "bh") else None, "verdict": v6}
    sens = {}
    for v in (TR.Var(hc=0.0), TR.Var(hc=5.0), TR.Var(off=60_000), TR.Var(k=1.4)):
        xs, ds = TR.daily(run_var(books, v))
        st = seg_block(xs, ds)
        sens[v.name() + ("_cost1.4" if v.k == 1.4 else "")] = {"IS": st["IS"], "HO": st["HO"]}
    res["sensitivities"] = sens
    n_svix = len(grid) + 1 + 1 + len(sens) + 1          # grid (incl. primary) + replica + surface-hedged + sensitivities + forward
    res["n_trials"] = N_PRIOR + n_svix
    var_sr = float(np.var(srs, ddof=1)) if len(srs) > 2 else 0.01
    mis = np.array([d < SG.CUT for d in days])
    res["DSR"] = {"IS": ST.deflated_sharpe(x[mis], res["n_trials"], var_sr, 365.0), "full": ST.deflated_sharpe(x, res["n_trials"], var_sr, 365.0),
                  "var_sr_neigh": var_sr, "n_svix_variants": n_svix}
    # H-SVIX-5 book test
    bt = {"primary_ncap1_wf": book_test(tp, 1.0), "ncap0.25_wf": book_test(tp, 0.25), "ncap1_static": book_test(tp, 1.0, wf=False),
          "volscaled_third_wf": book_test(tp, 1.0, volscale=True)}
    p = bt["primary_ncap1_wf"]
    t3a = bool(res["H-SVIX-1"]["verdict"]["tier_3a"])
    di, dh = p.get("delta_IS", {}), p.get("delta_HO", {})
    earns = t3a and np.isfinite(di.get("delta", np.nan)) and di["delta"] > 0 and di["p_le0"] < 0.15 and np.isfinite(dh.get("delta", np.nan)) and dh["delta"] > 0
    con = np.isfinite(di.get("delta", np.nan)) and di["delta"] < 0 and di.get("p_ge0", 1) < 0.05
    bt["verdict"] = "supports" if earns else ("contradicts" if con else "inconclusive")
    res["H-SVIX-5"] = bt
    (SG.OUT / "svix_results.json").write_text(json.dumps(res, indent=1, default=lambda o: str(o) if isinstance(o, date) else _f(o)), encoding="utf-8")
    return res


# ====================================================================== MKOUT
HZ = ("1m", "10m", "1h", "1d")
TB = ("t<=2d", "t3-10d", "t11-45d", "t>45d")
DB = ("d<10", "d10-25", "d25-40", "d>=40")
VS = ("low", "normal", "high")


def mk_load() -> pl.DataFrame:
    return pl.concat([pl.read_parquet(SG.OUT / f"mk_{c}.parquet").with_columns(pl.lit(c).alias("coin")) for c in COINS], how="vertical_relaxed") \
        .filter(pl.col("day") <= date(2026, 12, 25))


def pooled(df: pl.DataFrame, num: str, den: str = "n", keys: tuple = ()) -> tuple[np.ndarray, list[date]]:
    """Per coin-day ratio sum(num) / sum(den) (within keys already filtered), pooled = mean over coins."""
    g = df.group_by("coin", "day").agg((pl.col(num).sum() / pl.col(den).sum()).alias("v"))
    w = g.pivot(on="coin", index="day", values="v").sort("day")
    M = w.drop("day").to_numpy().astype(float)
    with np.errstate(all="ignore"):
        return np.nanmean(M, axis=1), w["day"].to_list()


def mstats(df: pl.DataFrame, num: str, den: str = "n") -> dict:
    x, d = pooled(df, num, den)
    return seg_block(x, d)


def run_mkout() -> dict:
    import statsmodels.api as sm

    mk = mk_load()
    res: dict = {"label": "UPPER BOUND: every print treated as a passive fill; no queue position; conditional adverse selection ignored",
                 "fee_check": "public/get_instruments 2026-12-27 13:30 UTC: BTC 944 / ETH 722 options, maker = taker = block = 0.0003; 12.5 % premium cap (Deribit rule)",
                 "window": [str(mk["day"].min()), str(mk["day"].max())]}
    # H-MKOUT-1 / 2 and the headline table
    head = {}
    for h in HZ:
        g = mk.filter(pl.col("h") == h)
        head[h] = {"net": mstats(g, "s_mk"), "zero_fee": mstats(g, "s_mk0"), "es": mstats(g, "s_es"), "move": mstats(g, "s_m"), "fee": mstats(g, "s_fee"),
                   "net_amount_w": mstats(g, "s_amk", "s_a"), "zero_fee_amount_w": mstats(g, "s_amk0", "s_a"),
                   "n_prints": int(g["n"].sum())}
    nd = mk.filter(pl.col("h") == "1m").group_by("coin", "day").agg(pl.col("n_day").first()).group_by("coin").agg(pl.col("n_day").sum())
    tot = dict(nd.iter_rows())
    for h in HZ:
        g = mk.filter(pl.col("h") == h).group_by("coin").agg(pl.col("n").sum())
        head[h]["coverage"] = {c: float(n / tot[c]) for c, n in g.iter_rows()}
    res["headline"] = head
    allneg = {s: all(head[h]["net"][s]["mean"] < 0 and head[h]["net"][s]["p_neg"] < 0.05 for h in HZ) for s in ("IS", "HO")}
    anypos = any(head[h]["net"]["IS"]["mean"] > 0 and head[h]["net"]["IS"]["p"] < 0.05 and head[h]["net"]["HO"]["mean"] > 0 for h in HZ)
    res["H-MKOUT-1"] = {"verdict": "supports" if allneg["IS"] and allneg["HO"] else ("contradicts" if anypos else "inconclusive"), "all_neg": allneg}
    z = head["1m"]["zero_fee"]
    res["H-MKOUT-2"] = {"stats": z, "verdict": "supports" if (z["IS"]["mean"] > 0 and z["IS"]["p"] < 0.05 and z["HO"]["mean"] > 0 and z["HO"]["p"] < 0.05)
                        else ("contradicts" if (z["IS"]["mean"] < 0 and z["IS"]["p_neg"] < 0.05 and z["HO"]["mean"] <= 0) else "inconclusive")}
    # H-MKOUT-3
    mp = pl.concat([pl.read_parquet(SG.OUT / f"mkpair_{c}.parquet").with_columns(pl.lit(c).alias("coin")) for c in COINS]).filter(pl.col("day") <= date(2026, 12, 25))
    s3 = mstats(mp, "s_d")
    res["H-MKOUT-3"] = {"stats": s3, "verdict": "supports" if (s3["IS"]["mean"] > 0 and s3["IS"]["p"] < 0.05 and s3["HO"]["mean"] > 0 and s3["HO"]["p"] < 0.05)
                        else ("contradicts" if (s3["IS"]["mean"] < 0 and s3["IS"]["p_neg"] < 0.05) else "inconclusive")}
    # H-MKOUT-4 cells at 1h
    g1 = mk.filter(pl.col("h") == "1h")
    cells, pis = {}, {}
    for c in COINS:
        for i, tb in enumerate(TB):
            for j, db in enumerate(DB):
                gg = g1.filter((pl.col("coin") == c) & (pl.col("tb") == i) & (pl.col("db") == j))
                if gg.height == 0:
                    continue
                x, d = pooled(gg, "s_mk")
                st = seg_block(x, d)
                key = f"{c}|{tb}|{db}"
                cells[key] = {"net": st, "zero_fee": mstats(gg, "s_mk0"), "es": float(gg["s_es"].sum() / gg["n"].sum()), "move": float(gg["s_m"].sum() / gg["n"].sum()),
                              "fee": float(gg["s_fee"].sum() / gg["n"].sum()), "n_prints": int(gg["n"].sum())}
                if np.isfinite(st["IS"].get("p", np.nan)):
                    pis[key] = st["IS"]["p"]
    q = ST.bh(pis)
    win = [k for k in cells if q.get(k, 1) < 0.10 and cells[k]["net"]["IS"]["mean"] > 0 and cells[k]["net"]["HO"]["mean"] > 0 and cells[k]["net"]["HO"]["p"] < 0.05]
    anyis = any(cells[k]["net"]["IS"]["mean"] > 0 for k in cells)
    res["H-MKOUT-4"] = {"cells": cells, "bh_q": q, "winners": win, "n_cells_IS_pos": sum(1 for k in cells if cells[k]["net"]["IS"]["mean"] > 0),
                        "verdict": "supports" if win else ("contradicts" if not anyis else "inconclusive")}
    # H-MKOUT-5 regime (vol state) WLS, day-clustered
    g5 = g1.filter(pl.col("cell") > 0).with_columns(((pl.col("cell") - 1) % 3).alias("vs"))
    a = g5.group_by("coin", "day", "vs").agg((pl.col("s_mk").sum() / pl.col("n").sum()).alias("y"), pl.col("n").sum().alias("w"))
    r5 = {}
    for s in ("IS", "HO"):
        aa = a.filter((pl.col("day") < SG.CUT) if s == "IS" else (pl.col("day") >= SG.CUT))
        X = np.column_stack([np.ones(aa.height), (aa["vs"] == 1).to_numpy().astype(float), (aa["vs"] == 2).to_numpy().astype(float)])
        grp = aa["day"].rank("dense").to_numpy().astype(int)
        fit = sm.WLS(aa["y"].to_numpy(), X, weights=aa["w"].to_numpy().astype(float)).fit(cov_type="cluster", cov_kwds={"groups": grp})
        b, se = fit.params, fit.bse
        r5[s] = {"const_low": float(b[0]), "normal": float(b[1]), "high": float(b[2]), "t_high": float(b[2] / se[2]), "p_high_neg": float(ST.p_one(b[2] / se[2], "lt")),
                 "p_high_pos": float(ST.p_one(b[2] / se[2])), "n_obs": aa.height, "share_prints": {VS[k]: float(aa.filter(pl.col("vs") == k)["w"].sum() / aa["w"].sum()) for k in range(3)}}
    res["H-MKOUT-5"] = {"wls": r5, "verdict": "supports" if (r5["IS"]["high"] < 0 and r5["IS"]["p_high_neg"] < 0.05 and r5["HO"]["high"] < 0 and r5["HO"]["p_high_neg"] < 0.05)
                        else ("contradicts" if (r5["IS"]["high"] > 0 and r5["IS"]["p_high_pos"] < 0.05) else "inconclusive")}
    # H-MKOUT-6 size
    t1 = g1.filter(pl.col("top") == 1).group_by("coin", "day").agg((pl.col("s_mk0").sum() / pl.col("n").sum()).alias("a"))
    t0 = g1.filter(pl.col("top") == 0).group_by("coin", "day").agg((pl.col("s_mk0").sum() / pl.col("n").sum()).alias("b"))
    j6 = t1.join(t0, on=["coin", "day"]).with_columns((pl.col("a") - pl.col("b")).alias("d"))
    w6 = j6.pivot(on="coin", index="day", values="d").sort("day")
    with np.errstate(all="ignore"):
        x6 = np.nanmean(w6.drop("day").to_numpy().astype(float), axis=1)
    s6 = seg_block(x6, w6["day"].to_list())
    res["H-MKOUT-6"] = {"stats": s6, "verdict": "supports" if (s6["IS"]["mean"] < 0 and s6["IS"]["p_neg"] < 0.05 and s6["HO"]["mean"] < 0 and s6["HO"]["p_neg"] < 0.05)
                        else ("contradicts" if (s6["IS"]["mean"] > 0 and s6["IS"]["p"] < 0.05) else "inconclusive")}
    # D-MKOUT-7 tables
    tab = {}
    for s in ("IS", "HO"):
        ms_ = mk.filter((pl.col("day") < SG.CUT) if s == "IS" else (pl.col("day") >= SG.CUT))
        for c in COINS:
            for h in HZ:
                gg = ms_.filter((pl.col("coin") == c) & (pl.col("h") == h))
                agg = lambda z: {"n": int(z["n"].sum()), "es": float(z["s_es"].sum() / z["n"].sum()), "move": float(z["s_m"].sum() / z["n"].sum()),
                                 "fee": float(z["s_fee"].sum() / z["n"].sum()), "net": float(z["s_mk"].sum() / z["n"].sum()), "zero_fee": float(z["s_mk0"].sum() / z["n"].sum()),
                                 "net_aw": float(z["s_amk"].sum() / z["s_a"].sum()), "zero_fee_aw": float(z["s_amk0"].sum() / z["s_a"].sum())} if z["n"].sum() > 0 else None
                tab[f"{s}|{c}|{h}|all"] = agg(gg)
                for i, tb in enumerate(TB):
                    for j, db in enumerate(DB):
                        tab[f"{s}|{c}|{h}|{tb}|{db}"] = agg(gg.filter((pl.col("tb") == i) & (pl.col("db") == j)))
                for k in range(1, 10):
                    tab[f"{s}|{c}|{h}|R{k}"] = agg(gg.filter(pl.col("cell") == k))
                for k in range(3):
                    tab[f"{s}|{c}|{h}|vol_{VS[k]}"] = agg(gg.filter((pl.col("cell") > 0) & (((pl.col("cell") - 1) % 3) == k)))
                for tp_ in (0, 1):
                    tab[f"{s}|{c}|{h}|top{tp_}"] = agg(gg.filter(pl.col("top") == tp_))
    res["D-MKOUT-7"] = tab
    (SG.OUT / "mkout_results.json").write_text(json.dumps(res, indent=1, default=lambda o: str(o) if isinstance(o, date) else _f(o)), encoding="utf-8")
    return res


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "svix"
    r = run_svix() if what == "svix" else run_mkout()
    _ = math
    print("done", what)
