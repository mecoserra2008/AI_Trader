"""H-LIQ-3 (primary) and H-LIQ-3a: next-hour log quoted spread, HAR-spread + hour-of-week vs + log RV, turnover and the
funding clock (+ |taker imbalance| for 3a). Block LIQPIT, registered b7f37f4.

Fits use per-day accumulated normal equations (X'X, X'y); the coefficients are np.linalg.lstsq(X'X, X'y) (the minimum-norm
solution, = lstsq on X in exact arithmetic), so expanding refits never hold more than one day of design rows.

    .venv/Scripts/python.exe -W ignore -m ai_trader.research.liqpit.liq3
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import polars as pl

from ai_trader.research.liqpit import common as C

N_HOW = 168


# ====================================================================== features
def funding_intervals() -> pl.DataFrame:
    """Lake instruments snapshots (linear): symbol, known_ts, funding interval in minutes (0 / missing -> 480 later)."""
    from ai_trader.storage.lake import Lake

    lake = Lake()
    q =f"""SELECT symbol, known_ts, funding_interval_min FROM read_parquet('{lake._glob('instruments')}', hive_partitioning = true,
            union_by_name = true) WHERE category = 'linear' AND known_ts <= ? ORDER BY symbol, known_ts"""
    out = pl.from_arrow(lake.con.execute(q, [C.AS_OF]).to_arrow_table())
    return out.with_columns(pl.col("known_ts").dt.cast_time_unit("us").dt.convert_time_zone("UTC"))


def funding_features(origin: pl.Series, interval_min: pl.Series) -> pl.DataFrame:
    """m = minutes from origin to the next settlement (settlements at multiples of I from 00:00 UTC); f0, f60, fl."""
    I = interval_min.fill_null(480).to_numpy().astype(np.int64)
    I = np.where(I <= 0, 480, I)
    mm = (origin.dt.hour().to_numpy().astype(np.int64) * 60 + origin.dt.minute().to_numpy().astype(np.int64))
    r = mm % I
    m = np.where(r == 0, 0, I - r)
    return pl.DataFrame({"m_fund": m, "f0": (m == 0).astype(float), "f60": (m == 60).astype(float), "fl": np.log1p(m / 60.0)})


def _trail(cs: np.ndarray, cn: np.ndarray, idx: np.ndarray, w: int, mn: int) -> np.ndarray:
    """Mean of the finite values over rows idx-w+1 .. idx (current included) from cumulative sums; NaN if < mn finite."""
    lo = np.maximum(idx - w + 1, 0)
    k = cn[idx + 1] - cn[lo]
    s = cs[idx + 1] - cs[lo]
    return np.where(k >= mn, s / np.maximum(k, 1), np.nan)


def har_panel(h: pl.DataFrame, fund: pl.DataFrame | None) -> pl.DataFrame:
    """One row per (symbol, origin hour t) with target y(t+1) and the H-LIQ-3 features. h = hourly panel rows."""
    rows = []
    for (sym,), g in h.group_by("symbol", maintain_order=True):
        g = g.sort("hour")
        rng = pl.datetime_range(g["hour"].min(), g["hour"].max(), "1h", eager=True, time_zone="UTC").cast(g["hour"].dtype)
        gg = pl.DataFrame({"hour": rng}).join(g.select("hour", "y", "lnRV", "lnT", "absimb", "valid_s"), on="hour", how="left")
        y = gg["y"].to_numpy().astype(float)
        y = np.where(np.isfinite(y), y, np.nan)
        ok = np.isfinite(y)
        cs, cn = np.r_[0.0, np.cumsum(np.where(ok, y, 0.0))], np.r_[0, np.cumsum(ok)]
        n = len(y)
        idx = np.arange(n)

        tgt = np.r_[y[1:], np.nan]
        lnrv = gg["lnRV"].to_numpy().astype(float)
        lnt = gg["lnT"].to_numpy().astype(float)
        ab = gg["absimb"].to_numpy().astype(float)
        rows.append(pl.DataFrame({
            "symbol": [sym] * n, "hour": gg["hour"], "y": y, "ybar24": _trail(cs, cn, idx, 24, 12), "ybar168": _trail(cs, cn, idx, 168, 72),
            "lnRV": np.where(np.isfinite(lnrv), lnrv, np.nan), "lnT": np.where(np.isfinite(lnt), lnt, np.nan),
            "absimb": np.where(np.isfinite(ab), ab, np.nan), "target": tgt,
        }))
    p = pl.concat(rows).with_columns((pl.col("hour") + timedelta(hours=1)).alias("origin"))
    p = p.filter(pl.all_horizontal([pl.col(c).is_not_nan() for c in ("y", "ybar24", "ybar168", "lnRV", "lnT", "absimb", "target")]))
    p = p.with_columns(((pl.col("origin").dt.weekday().cast(pl.Int32) - 1) * 24 + pl.col("origin").dt.hour().cast(pl.Int32)).alias("how"))
    if fund is not None and fund.height:
        f = fund.rename({"known_ts": "origin"}).sort("symbol", "origin").with_columns(pl.col("origin").cast(p["origin"].dtype))
        p = p.sort("symbol", "origin").join_asof(f, on="origin", by="symbol", strategy="backward")
    else:
        p = p.with_columns(pl.lit(None, pl.Int32).alias("funding_interval_min"))
    ff = funding_features(p["origin"], p["funding_interval_min"])
    return pl.concat([p, ff], how="horizontal").sort("origin", "symbol")


def design(p: pl.DataFrame, model: str) -> np.ndarray:
    """BASELINE = [1, y, ybar24, ybar168, 167 HoW dummies]; FULL = + lnRV, lnT, f0, f60, fl; FULLI = FULL + absimb."""
    n = p.height
    how = p["how"].to_numpy()
    D = np.zeros((n, N_HOW - 1))
    k = how > 0
    D[np.nonzero(k)[0], how[k] - 1] = 1.0
    cols = [np.ones(n), p["y"].to_numpy(), p["ybar24"].to_numpy(), p["ybar168"].to_numpy()]
    X = np.column_stack(cols + [D])
    if model in ("full", "fulli"):
        X = np.column_stack([X, p["lnRV"].to_numpy(), p["lnT"].to_numpy(), p["f0"].to_numpy(), p["f60"].to_numpy(), p["fl"].to_numpy()])
    if model == "fulli":
        X = np.column_stack([X, p["absimb"].to_numpy()])
    return X


MODELS = ("base", "full", "fulli")


def day_stats(p: pl.DataFrame) -> dict:
    """Per UTC day of the target hour (origin = start of the target hour): X'X and X'y per model."""
    out = {}
    for (d,), g in p.with_columns(pl.col("origin").dt.date().alias("_d")).group_by("_d", maintain_order=True):
        y = g["target"].to_numpy()
        out[d] = {}
        for mname in MODELS:
            X = design(g, mname)
            out[d][mname] = (X.T @ X, X.T @ y, g.height)
    return dict(sorted(out.items()))


def solve(acc: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    return np.linalg.lstsq(acc[0], acc[1], rcond=None)[0]


def forecasts(p: pl.DataFrame) -> pl.DataFrame:
    """Per row: forecasts of every model under PART A walk-forward, PART B frozen (primary) and PART B expanding (robustness)."""
    stats = day_stats(p)
    days = list(stats)
    split = C.SPLIT.date()
    pd_ = p.with_columns(pl.col("origin").dt.date().alias("_d"))
    acc = {m: None for m in MODELS}
    frozen = None
    res = []
    for seen, d in enumerate(days):
        g = pd_.filter(pl.col("_d") == d)
        if d >= split and frozen is None:
            frozen = {m: solve(acc[m]) for m in MODELS} if acc["base"] is not None else None
        if acc["base"] is not None and seen >= 4:
            cur = {m: solve(acc[m]) for m in MODELS}
            out = {"symbol": g["symbol"], "origin": g["origin"], "target": g["target"]}
            for m in MODELS:
                X = design(g, m)
                out[f"f_{m}_exp"] = X @ cur[m]
                if d >= split and frozen is not None:
                    out[f"f_{m}_frz"] = X @ frozen[m]
                else:
                    out[f"f_{m}_frz"] = np.full(g.height, np.nan)
            res.append(pl.DataFrame(out))
        for m in MODELS:
            XtX, Xty, _ = stats[d][m]
            acc[m] = (XtX.copy(), Xty.copy()) if acc[m] is None else (acc[m][0] + XtX, acc[m][1] + Xty)
    r = pl.concat(res)
    return r.with_columns(pl.when(pl.col("origin") < C.SPLIT).then(pl.lit("A")).otherwise(pl.lit("B")).alias("part"))


def compare(r: pl.DataFrame, base: str, chal: str, scheme_b: str, lag: int = 24) -> dict:
    """DM on the per-target-hour cross-sectional mean of e_base^2 - e_chal^2 (Part A walk-forward; Part B per scheme_b)."""
    out = {}
    for part in ("A", "B"):
        sc = "exp" if part == "A" else scheme_b
        g = r.filter((pl.col("part") == part) & pl.col(f"f_{base}_{sc}").is_not_nan())
        if g.height == 0:
            out[part] = {"n_rows": 0}
            continue
        y = g["target"].to_numpy()
        fb, fc = g[f"f_{base}_{sc}"].to_numpy(), g[f"f_{chal}_{sc}"].to_numpy()
        eb, ec = y - fb, y - fc
        tid = g["origin"].to_numpy()
        dd = pl.DataFrame({"origin": g["origin"], "d": eb ** 2 - ec ** 2, "eb2": eb ** 2, "ec2": ec ** 2})
        per = dd.group_by("origin").agg(pl.col("d").mean(), pl.col("eb2").mean(), pl.col("ec2").mean(), pl.len().alias("k")).sort("origin")
        t = C.dm(per["d"].to_numpy(), lag)
        cw = C.clark_west(eb, ec, fb, fc, tid, lag)
        out[part] = {"n_rows": g.height, "n_hours": per.height, "n_symbols": g["symbol"].n_unique(),
                     "mse_base": float(np.mean(eb ** 2)), "mse_chal": float(np.mean(ec ** 2)),
                     "skill": float(1 - np.mean(ec ** 2) / np.mean(eb ** 2)), "dm": t, "cw": {"t": cw.get("t"), "p_one": cw.get("p_one")},
                     "first": str(per["origin"][0]), "last": str(per["origin"][-1])}
    return out


def robustness(r: pl.DataFrame, base: str, chal: str, nov_syms: set[str]) -> dict:
    res = {}
    b = r.filter(pl.col("part") == "B")
    res["B_expanding"] = compare(r, base, chal, "exp")["B"]
    nodup = r.filter(~((pl.col("origin") >= C.DUP0) & (pl.col("origin") < C.DUP1)))
    res["B_frozen_no_dup_window"] = compare(nodup, base, chal, "frz")["B"]
    res["B_frozen_nov_symbols"] = compare(r.filter(pl.col("symbol").is_in(list(nov_syms))), base, chal, "frz")["B"]
    g = b.filter(pl.col(f"f_{base}_frz").is_not_nan())
    y = g["target"].to_numpy()
    d = (y - g[f"f_{base}_frz"].to_numpy()) ** 2 - (y - g[f"f_{chal}_frz"].to_numpy()) ** 2
    ps = pl.DataFrame({"symbol": g["symbol"], "d": d, "hod": g["origin"].dt.hour()})
    sm = ps.group_by("symbol").agg(pl.col("d").mean())
    res["B_frozen_share_symbols_d_pos"] = float((sm["d"] > 0).mean()) if sm.height else None
    res["B_frozen_n_symbols"] = sm.height
    hod = ps.group_by("hod").agg(pl.col("d").mean()).sort("hod")
    res["B_frozen_d_by_hour_of_day"] = dict(zip([int(x) for x in hod["hod"]], hod["d"].to_list(), strict=True))
    return res


def coefs(p: pl.DataFrame) -> dict:
    """Frozen (Nov) coefficients of the non-HoW columns, for the report."""
    a = p.filter(pl.col("origin") < C.SPLIT)
    out = {}
    names = {"base": ["const", "y", "ybar24", "ybar168"], "full": ["const", "y", "ybar24", "ybar168", "lnRV", "lnT", "f0", "f60", "fl"],
             "fulli": ["const", "y", "ybar24", "ybar168", "lnRV", "lnT", "f0", "f60", "fl", "absimb"]}
    for m in MODELS:
        X = design(a, m)
        b = np.linalg.lstsq(X, a["target"].to_numpy(), rcond=None)[0]
        keep = list(b[:4]) + (list(b[4 + N_HOW - 1:]) if m != "base" else [])
        out[m] = dict(zip(names[m], [float(x) for x in keep], strict=True))
    return out


def run() -> dict:
    h = pl.read_parquet(C.data("hourly.parquet"))
    fund = funding_intervals()
    p = har_panel(h, fund)
    p.write_parquet(C.data("liq3_panel.parquet"))
    r = forecasts(p)
    r.write_parquet(C.out("liq3_forecasts.parquet"))
    nov = set(h.filter(pl.col("hour") < C.SPLIT)["symbol"].unique().to_list())
    res = {
        "rows": p.height, "rows_A": int((p["origin"] < C.SPLIT).sum()), "symbols": p["symbol"].n_unique(),
        "funding_interval_counts": {str(k): int(v) for k, v in p.group_by("funding_interval_min").len().iter_rows()},
        "H-LIQ-3": compare(r, "base", "full", "frz"), "H-LIQ-3a": compare(r, "full", "fulli", "frz"),
        "robust_H-LIQ-3": robustness(r, "base", "full", nov), "robust_H-LIQ-3a": robustness(r, "full", "fulli", nov),
        "coefs_frozen": coefs(p),
    }
    C.save("liq3.json", res)
    return res


if __name__ == "__main__":
    import json

    print(json.dumps(C.jsonable(run()), indent=1)[:6000])
