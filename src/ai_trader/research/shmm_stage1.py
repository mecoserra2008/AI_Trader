"""SHMM stage 1: H-SHMM-1 (PIT cross-sectional drift prior), H-SHMM-2 (grid-scale variance ratio vs break-even),
H-SHMM-3 (level-vol slope and OI cascades). Operational readings: the dated clarification block in research/hypotheses.yaml.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.shmm_stage1 formation   -> data/research/shmm/formation.parquet
    ... h1 | h2 | h2ctx | h3                                                           -> data/research/shmm/eval/h*.json
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime

import numpy as np
import polars as pl
from scipy import stats

from ai_trader.research import shmm_data as D
from ai_trader.research import shmm_stats as St

EV = D.OUT / "eval"
SEGS = ("llm_in_sample", "clean_holdout")


def _save(name: str, obj: dict) -> None:
    EV.mkdir(parents=True, exist_ok=True)
    (EV / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")


def formation_dates() -> list[int]:
    out = []
    for y in (2025, 2026):
        for m in range(1, 13):
            t = int(datetime(y, m, 1, tzinfo=UTC).timestamp() * 1000)
            if t <= int(datetime(2026, 11, 1, tzinfo=UTC).timestamp() * 1000):
                out.append(t)
    return out


# ------------------------------------------------------------------ H-SHMM-1 formation table


def formation() -> pl.DataFrame:
    from ai_trader.research import altwk_study as S

    codes, tsyms, innov = D.tiers()
    tix = {s: i for i, s in enumerate(tsyms)}
    u = D.universe()
    mp, hist = S._cg_tables()
    T = np.array(formation_dates(), dtype=np.int64)
    rows = []
    for k, s in enumerate(D.symbols()):
        d = D.load_k15(s)
        if d is None or d.height < 30 * 96:
            continue
        g = D.grid15(d)
        ts, c, tv = g["ts"], g["c"], g["tv"]
        close_ms = ts + D.M15
        r = u[s]
        fu = D.load_funding(s)
        fts, frate = (fu["ts"].to_numpy(), fu["rate"].to_numpy()) if fu is not None else (np.array([], np.int64), np.array([]))
        # daily turnover series (UTC days)
        day = (ts - D.DAY0_MS) // D.DAY
        dturn = np.bincount(day - day[0], weights=tv)
        dfirst = int(day[0])

        def p_at(t: int) -> float:
            j = np.searchsorted(close_ms, t, side="right") - 1
            return float(c[j]) if j >= 0 and t - close_ms[j] <= D.DAY else np.nan

        last_close_ms = int(close_ms[-1])
        closed = r["status"] != "Trading"
        m = h = None
        cap = None
        if s in mp and s in hist:
            f = pl.DataFrame({"close_ms": close_ms, "close": c})
            err = S._validate_cg(f, hist[s], mp[s]["mult"])
            if err is not None and err <= 0.10:
                m, h = mp[s], hist[s]
                cap = m.get("max") or m.get("total")
        ovh = np.full(len(T), np.nan)
        if m is not None:
            pt = np.array([p_at(int(t)) for t in T])
            okp = np.isfinite(pt)
            if okp.any():
                sup = S._supply(pl.DataFrame({"close_ms": close_ms, "close": c}), T[okp], pt[okp], h, m["mult"], cap)
                ovh[okp] = sup["ovh"]
        for q, t in enumerate(T):
            t = int(t)
            if close_ms[0] > t - 30 * D.DAY or t > last_close_ms:
                continue
            p0 = p_at(t)
            p30b = p_at(t - 30 * D.DAY)
            if not (np.isfinite(p0) and np.isfinite(p30b)):
                continue
            te = t + 30 * D.DAY
            y, delist = np.nan, False
            if te <= last_close_ms:
                p1 = p_at(te)
                y = math.log(p1 / p0) if np.isfinite(p1) else np.nan
            elif closed and r["end_ms"] <= te + D.DAY:
                y, delist = math.log(float(c[-1]) / p0), True
            di = (t - D.DAY0_MS) // D.DAY
            tier = int(codes[tix[s], di]) if di < codes.shape[1] else 0
            fsel = (fts > t - 30 * D.DAY) & (fts <= t)
            d_end = di - dfirst                     # index of day t (exclusive end)
            t7 = dturn[max(0, d_end - 7):d_end].mean() if d_end >= 7 else np.nan
            t30 = dturn[max(0, d_end - 30):d_end].mean() if d_end >= 30 else np.nan
            rows.append({"symbol": s, "t": t, "tier": tier, "p0": p0, "y": y, "delist": delist,
                         "age": (t - r["launch_ms"]) / D.DAY, "ovh": float(ovh[q]), "fund30": float(frate[fsel].mean()) if fsel.any() else np.nan,
                         "tt": math.log(t7 / t30) if (t7 > 0 and t30 > 0) else np.nan, "r30": math.log(p0 / p30b),
                         "innov": int(r["type"].lower() == "innovation"),
                         "sd30": float(np.std(np.diff(np.log(c[max(0, np.searchsorted(close_ms, t - 30 * D.DAY)):np.searchsorted(close_ms, t, side='right')])), ddof=1))})
        if k % 100 == 0:
            print("formation", k, s, len(rows), flush=True)
    out = pl.DataFrame(rows)
    out.write_parquet(D.OUT / "formation.parquet")
    return out


FEATS = ["age", "ovh", "fund30", "tt", "r30", "innov"]


def _design(g: pl.DataFrame) -> np.ndarray:
    """Within-month ranks to [-0.5, 0.5]; ovh missing -> 0 + indicator; other missing -> 0 (median rank)."""
    cols = []
    for f in FEATS:
        x = g[f].to_numpy().astype(float)
        if f == "age":
            x = np.log(np.maximum(x, 1.0))
        ok = np.isfinite(x)
        rk = np.zeros(len(x))
        if ok.sum() > 1:
            rk[ok] = (stats.rankdata(x[ok]) - 0.5) / ok.sum() - 0.5
        cols.append(rk)
        if f == "ovh":
            cols.append((~ok).astype(float) - 0.5)
    return np.column_stack(cols)


def mu_hat(F: pl.DataFrame | None = None) -> pl.DataFrame:
    """Expanding PIT ridge: for each formation t, fit on T4-T5 rows of months whose 30 d window ended by t."""
    from sklearn.linear_model import Ridge

    F = pl.read_parquet(D.OUT / "formation.parquet") if F is None else F
    F = F.with_columns(sd30d=pl.col("sd30") * math.sqrt(96))
    T = sorted(F["t"].unique().to_list())
    Xs = {t: _design(F.filter(pl.col("t") == t)) for t in T}
    parts = {t: F.filter(pl.col("t") == t) for t in T}
    out = []
    for t in T:
        train = [tt for tt in T if tt + 30 * D.DAY <= t]
        g = parts[t]
        mu = np.full(g.height, np.nan)
        mu_int = np.full(g.height, np.nan)
        if len(train) >= 3:
            Xl, yl = [], []
            for tt in train:
                gg = parts[tt]
                m = np.isin(gg["tier"].to_numpy(), [4, 5, 6]) & np.isfinite(gg["y"].to_numpy())
                y = gg["y"].to_numpy()[m]
                lo, hi = np.quantile(y, [0.01, 0.99])
                Xl.append(Xs[tt][m])
                yl.append(np.clip(y, lo, hi))
            X, y = np.vstack(Xl), np.concatenate(yl)
            mdl = Ridge(alpha=1.0).fit(X, y)
            mu = mdl.predict(Xs[t])
            mu_int = np.full(g.height, y.mean())
        out.append(g.with_columns(mu=pl.Series(mu), mu_int=pl.Series(mu_int), ntrain=pl.lit(len(train))))
    R = pl.concat(out)
    R.write_parquet(D.OUT / "mu_hat.parquet")
    return R


def h1() -> dict:
    R = mu_hat()
    R = R.filter(pl.col("tier").is_in([4, 5, 6]) & pl.col("y").is_not_nan() & pl.col("mu").is_not_nan())
    per = []
    for (t,), g in R.group_by(["t"], maintain_order=True):
        y, mu, mi = g["y"].to_numpy(), g["mu"].to_numpy(), g["mu_int"].to_numpy()
        q20 = np.quantile(mu, 0.2)
        bot = (mu <= q20).astype(float)
        ic_b = stats.spearmanr(bot, y).statistic
        ic_f = stats.spearmanr(mu, y).statistic
        per.append({"t": int(t), "seg": str(D.seg_of_day((t - D.DAY0_MS) // D.DAY)), "n": g.height, "n_delist": int(g["delist"].sum()),
                    "ic_bucket": float(ic_b), "ic_full": float(ic_f), "dm_rw": float(np.mean(y ** 2 - (y - mu) ** 2)),
                    "dm_int": float(np.mean((y - mi) ** 2 - (y - mu) ** 2)), "y_bot": float(y[bot == 1].mean()), "y_rest": float(y[bot == 0].mean()),
                    "y_mean": float(y.mean())})
    P = pl.DataFrame(per).sort("t")
    res = {"months": P.to_dicts()}
    ver = {}
    for seg in SEGS:
        g = P.filter(pl.col("seg") == seg)
        icb = St.nw_mean(g["ic_bucket"].to_numpy(), 3)
        icf = St.nw_mean(g["ic_full"].to_numpy(), 3)
        dm = St.nw_mean(g["dm_rw"].to_numpy(), 3)
        dmi = St.nw_mean(g["dm_int"].to_numpy(), 3)
        spread = St.nw_mean((g["y_bot"] - g["y_rest"]).to_numpy(), 3)
        res[seg] = {"ic_bucket": icb, "ic_full": icf, "dm_rw": dm, "dm_int": dmi, "bottom_minus_rest_30d_logret": spread,
                    "token_months": int(g["n"].sum())}
    a = res["llm_in_sample"]
    b = res["clean_holdout"]
    sup_is = a["ic_bucket"]["p_lt"] < 0.05 and a["dm_rw"]["p_gt"] < 0.05
    con_is = a["ic_bucket"]["p_gt"] < 0.05
    is_v = "supports" if sup_is else "contradicts" if con_is else "inconclusive"
    ho_v = ("supports" if sup_is and b["ic_bucket"]["p_lt"] < 0.05 else "contradicts" if b["ic_bucket"]["p_gt"] < 0.05 else "inconclusive")
    res["registered_holdout_same_sign"] = bool(b["ic_bucket"]["mean"] < 0)
    res["verdict"] = {"llm_in_sample": is_v, "clean_holdout": ho_v}
    _save("h1", res)
    return res


# ------------------------------------------------------------------ H-SHMM-2


def _pass(w: pl.DataFrame, c_rt: float, gmax: float) -> np.ndarray:
    vr, s1 = w["vr"].to_numpy(), w["sigma_1h"].to_numpy()
    return (vr < 1) & (2 * c_rt / np.maximum(1 - vr, 1e-12) <= gmax * s1)


def h2() -> dict:
    W = pl.read_parquet(D.OUT / "weeks.parquet").filter(pl.col("vr").is_not_nan() & (pl.col("mon_day") >= D.IS_START_DAY))
    Mw = pl.read_parquet(D.OUT / "weeks_mid.parquet") if (D.OUT / "weeks_mid.parquet").exists() else None
    res = {}
    sens = {"primary": (4e-4, 1.5), "c_rt_6bp": (6e-4, 1.5), "c_rt_10bp": (10e-4, 1.5), "gmax_1.0": (4e-4, 1.0)}
    # HO "mid where available": replace trade-bar token-weeks that have a flow_1m mid week
    if Mw is not None and Mw.height:
        win = Mw.filter((pl.col("src") == "mid_window_descriptive") & pl.col("vr").is_not_nan() & pl.col("vr_trade_same").is_not_nan())
        res["mid_window_descriptive"] = {"window": "2026-12-09 .. 12-18 (864 15m bars)", "n": win.height,
                                         "vr_mid_median": float(win["vr"].median()) if win.height else None,
                                         "vr_trade_median": float(win["vr_trade_same"].median()) if win.height else None,
                                         "share_mid_lt_trade": float((win["vr"] < win["vr_trade_same"]).mean()) if win.height else None}
        Mw = Mw.filter(pl.col("vr").is_not_nan() & (pl.col("src") == "flow1m_mid"))
        res["mid_weeks_available"] = Mw.height
    if Mw is not None and Mw.height:
        key = set(zip(Mw["symbol"].to_list(), Mw["week"].to_list()))
        Wt = W.filter(~pl.struct("symbol", "week").map_elements(lambda r: (r["symbol"], r["week"]) in key, return_dtype=pl.Boolean))
        Wm = pl.concat([Wt.select("symbol", "week", "seg", "vr", "z", "sigma_1h", "src"), Mw.select("symbol", "week", "seg", "vr", "z", "sigma_1h", "src")])
        # mid vs trade on the same token-weeks
        both = Mw.join(W.select("symbol", "week", pl.col("vr").alias("vr_trade"), pl.col("sigma_1h").alias("s_trade")), on=["symbol", "week"])
        res["mid_vs_trade"] = {"n": both.height, "vr_mid_median": float(both["vr"].median()) if both.height else None,
                               "vr_trade_median": float(both["vr_trade"].median()) if both.height else None,
                               "corr": float(np.corrcoef(both["vr"], both["vr_trade"])[0, 1]) if both.height > 2 else None}
    else:
        Wm = W.select("symbol", "week", "seg", "vr", "z", "sigma_1h", "src")
    for name, (c, gm) in sens.items():
        res[name] = {}
        for seg in SEGS:
            for lab, frame in (("primary", Wm), ("trade_only", W)):
                if lab == "trade_only" and seg == "llm_in_sample":
                    continue
                g = frame.filter(pl.col("seg") == seg)
                ok = _pass(g, c, gm).astype(float)
                sh = float(ok.mean())
                bs = St.cluster_boot(ok, g["symbol"].to_numpy(), np.mean, reps=2000, seed=D.SEED)
                key = seg if lab == "primary" else f"{seg}_trade_only"
                res[name][key] = {"n": g.height, "tokens": g["symbol"].n_unique(), "share": sh, "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
                                  "lb_one_sided_95": float(np.quantile(bs, 0.05)), "share_vr_lt1": float((g["vr"] < 1).mean()),
                                  "vr_median": float(g["vr"].median()), "share_z_lt_m196": float((g["z"] < -1.96).mean()),
                                  "share_z_gt_196": float((g["z"] > 1.96).mean()),
                                  "gbe_over_sigma_median": float(np.median(2 * c / np.maximum(1 - g["vr"].to_numpy(), 1e-12) / g["sigma_1h"].to_numpy())),
                                  "n_mid": int((g["src"] == "flow1m_mid").sum()) if "src" in g.columns else 0}
    p = res["primary"]
    a, b = p["llm_in_sample"], p["clean_holdout"]
    sup_is = a["ci95"][0] > 0.5
    con_is = a["ci95"][1] < 0.5
    res["registered_holdout_share_gt_half"] = bool(b["share"] > 0.5)
    is_v = "supports" if sup_is else "contradicts" if con_is else "inconclusive"
    ho_v = "supports" if sup_is and b["lb_one_sided_95"] > 0.5 else "contradicts" if b["ci95"][1] < 0.5 else "inconclusive"
    res["verdict"] = {"llm_in_sample": is_v, "clean_holdout": ho_v}
    # by tier and VR(4h/1h) context
    res["by_tier"] = {}
    for seg in SEGS:
        for t in (4, 5, 6):
            g = W.filter((pl.col("seg") == seg) & (pl.col("tier") == t))
            if g.height:
                res["by_tier"][f"{seg}_T{t}"] = {"n": g.height, "share": float(_pass(g, 4e-4, 1.5).mean()), "vr_median": float(g["vr"].median()),
                                                 "vr4h1h_median": float(g["vr4h1h"].median())}
    res["vr4h1h"] = {seg: float(W.filter(pl.col("seg") == seg)["vr4h1h"].median()) for seg in SEGS}
    res["tick_rel_median"] = {seg: float(W.filter(pl.col("seg") == seg)["tick_rel"].median()) for seg in SEGS}
    _save("h2", res)
    return res


def h2ctx() -> dict:
    """ADF / KPSS on 15m log prices for a seeded sample of token-weeks (context only)."""
    import warnings

    from statsmodels.tsa.stattools import adfuller, kpss

    W = pl.read_parquet(D.OUT / "weeks.parquet").filter(pl.col("vr").is_not_nan() & (pl.col("mon_day") >= D.IS_START_DAY))
    rng = np.random.default_rng(D.SEED)
    out = {}
    for seg, n in (("llm_in_sample", 3000), ("clean_holdout", 1000)):
        g = W.filter(pl.col("seg") == seg)
        pick = g[np.sort(rng.choice(g.height, min(n, g.height), replace=False))]
        adf_rej = kpss_rej = 0
        tot = 0
        for (s,), gg in pick.group_by(["symbol"]):
            d = D.load_k15(s)
            gr = D.grid15(d)
            for w in gg["week"].to_list():
                m0 = D.DAY0_MS + (1 + 7 * w) * D.DAY
                a = (m0 - int(gr["ts"][0])) // D.M15
                x = np.log(gr["c"][a:a + 672])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        adf_rej += adfuller(x, autolag="AIC")[1] < 0.05
                        kpss_rej += kpss(x, regression="c", nlags="auto")[1] < 0.05
                        tot += 1
                    except (ValueError, np.linalg.LinAlgError):
                        pass
        out[seg] = {"n": tot, "adf_reject_unit_root": adf_rej / max(tot, 1), "kpss_reject_stationarity": kpss_rej / max(tot, 1)}
    _save("h2ctx", out)
    return out


# ------------------------------------------------------------------ H-SHMM-3


def _depth_ho() -> pl.DataFrame | None:
    import duckdb

    glob = str(D.ROOT / "data" / "lake" / "flow_1m" / "venue=bybit" / "category=linear" / "date=*" / "*.parquet").replace("\\", "/")
    con = duckdb.connect()
    con.execute("SET threads TO 2")
    q = (f"select symbol, date, median(depth_bid_25 + depth_ask_25) as dep from read_parquet('{glob}', hive_partitioning=1) "
         "where depth_bid_25 > 0 and depth_ask_25 > 0 group by 1, 2")
    d = pl.from_arrow(con.sql(q).to_arrow_table())
    if d.height == 0:
        return None
    return d.with_columns(day=((pl.col("date").cast(pl.Datetime("ms")).dt.epoch("ms") - D.DAY0_MS) // D.DAY).cast(pl.Int64)).select("symbol", "day", "dep")


def h3() -> dict:
    P = pl.read_parquet(D.OUT / "daily.parquet").sort(["symbol", "day"])
    P = P.with_columns(r=(pl.col("close") / pl.col("close").shift(1)).log().over("symbol"))
    P = P.with_columns(am=(pl.col("r").abs() / pl.col("turn")))
    P = P.with_columns(am30=pl.col("am").shift(1).rolling_mean(window_size=30, min_samples=20).over("symbol"))
    P = P.filter(pl.col("tier").is_in([4, 5, 6]) & (pl.col("nr") >= 90) & (pl.col("rv") > 0) & (pl.col("turn") > 0) & (pl.col("oi") > 0)
                 & (pl.col("am30") > 0) & (pl.col("day") >= D.IS_START_DAY))
    P = P.with_columns(lrv=pl.col("rv").log(), lp=pl.col("close").log(), lt=pl.col("turn").log(), la=pl.col("am30").log(), loi=pl.col("oi").log(),
                       week=((pl.col("day") - 1) // 7), seg=pl.when(pl.col("day") >= D.CUT_DAY).then(pl.lit("clean_holdout")).otherwise(pl.lit("llm_in_sample")))
    # polars orders NaN above every number, so "> 0" filters keep NaN: require finite regressors explicitly
    P = P.filter(pl.all_horizontal([pl.col(c).is_finite() for c in ("lrv", "lp", "lt", "la", "loi")]))
    res = {"rv": {}, "casc": {}}
    dep = _depth_ho()
    for seg in SEGS:
        g = P.filter(pl.col("seg") == seg)
        names = ["lp", "lt", "la", "loi"]
        X = g.select(names).to_numpy()
        res["rv"][seg] = St.fe_ols(g["lrv"].to_numpy(), X, g["symbol"].to_numpy(), g["week"].to_numpy(), names)
        # no controls (descriptive)
        res["rv"][f"{seg}_noctrl"] = St.fe_ols(g["lrv"].to_numpy(), g.select(["lp"]).to_numpy(), g["symbol"].to_numpy(), g["week"].to_numpy(), ["lp"])
        # volume in coins instead of USD turnover (ln turnover = ln volume + ln P)
        g2 = g.with_columns(lvol=pl.col("lt") - pl.col("lp"))
        res["rv"][f"{seg}_lvol"] = St.fe_ols(g2["lrv"].to_numpy(), g2.select(["lp", "lvol", "la", "loi"]).to_numpy(), g2["symbol"].to_numpy(),
                                             g2["week"].to_numpy(), ["lp", "lvol", "la", "loi"])
        if seg == "clean_holdout" and dep is not None:
            gd = g.join(dep, on=["symbol", "day"]).filter(pl.col("dep") > 0).with_columns(ld=pl.col("dep").log())
            if gd.height > 200:
                res["rv"]["clean_holdout_depth"] = St.fe_ols(gd["lrv"].to_numpy(), gd.select(["lp", "lt", "ld", "loi"]).to_numpy(), gd["symbol"].to_numpy(),
                                                             gd["week"].to_numpy(), ["lp", "lt", "ld", "loi"])
    # cascades per token-week
    O = pl.read_parquet(D.OUT / "oi4h.parquet").filter(pl.col("day") >= D.IS_START_DAY).with_columns(week=(pl.col("day") - 1) // 7)
    cnt = O.group_by("symbol", "week").agg(n=pl.col("casc").sum(), nb=pl.col("sd_oi").is_not_nan().sum())
    Pd = pl.read_parquet(D.OUT / "daily.parquet").select("symbol", "day", "open", "tier")
    mon = Pd.filter(((pl.col("day") - 1) % 7) == 0).with_columns(week=(pl.col("day") - 1) // 7)
    lst = json.loads((D.OUT / "listing.json").read_text(encoding="utf-8"))
    lp = pl.DataFrame({"symbol": list(lst), "p_list": [v["p"] for v in lst.values()]})
    C = (cnt.join(mon, on=["symbol", "week"]).join(lp, on="symbol").filter(pl.col("tier").is_in([4, 5, 6]) & (pl.col("nb") >= 30) & (pl.col("open") > 0))
         .with_columns(x=(pl.col("open") / pl.col("p_list")).log()).filter(pl.col("x").is_finite())
         .with_columns(seg=pl.when(pl.col("day") >= D.CUT_DAY).then(pl.lit("clean_holdout")).otherwise(pl.lit("llm_in_sample"))))
    for seg in SEGS:
        g = C.filter(pl.col("seg") == seg)
        y = g["n"].to_numpy().astype(float)
        X = g.select("x").to_numpy()
        res["casc"][seg] = St.ppml_fe(y, X, g["symbol"].to_numpy(), g["week"].to_numpy(), ["x"])
        res["casc"][f"{seg}_pooled"] = St.ppml_fe(y, X, g["week"].to_numpy(), None, ["x"])
        res["casc"][f"{seg}_rate"] = {"token_weeks": g.height, "cascades": float(y.sum()), "per_token_week": float(y.mean()),
                                      "x_terciles": [float(v) for v in np.quantile(g["x"].to_numpy(), [1 / 3, 2 / 3])]}
        q = np.quantile(g["x"].to_numpy(), [1 / 3, 2 / 3])
        tr = np.digitize(g["x"].to_numpy(), q)
        res["casc"][f"{seg}_rate"]["rate_by_tercile_low_to_high"] = [float(y[tr == k].mean()) for k in range(3)]
    a, b = res["rv"]["llm_in_sample"]["lp"], res["rv"]["clean_holdout"]["lp"]
    ca, cb = res["casc"]["llm_in_sample"]["x"], res["casc"]["clean_holdout"]["x"]
    sup_is = a["p_lt"] < 0.05 and ca["p_lt"] < 0.05
    con_is = a["p_gt"] < 0.05 or ca["p_gt"] < 0.05
    res["registered_holdout_signs_agree"] = bool(b["b"] < 0 and cb["b"] < 0)
    is_v = "supports" if sup_is else "contradicts" if con_is else "inconclusive"
    ho_v = ("supports" if sup_is and b["p_lt"] < 0.05 and cb["p_lt"] < 0.05 else
            "contradicts" if (b["p_gt"] < 0.05 or cb["p_gt"] < 0.05) else "inconclusive")
    res["verdict"] = {"llm_in_sample": is_v, "clean_holdout": ho_v}
    _save("h3", res)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["formation", "h1", "h2", "h2ctx", "h3"])
    a = ap.parse_args()
    if a.cmd == "formation":
        print(formation().shape)
    else:
        r = globals()[a.cmd]()
        print(json.dumps({k: v for k, v in r.items() if k != "months"}, default=float)[:3000])


if __name__ == "__main__":
    main()
