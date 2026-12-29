"""H-LIQ-5: walk-forward PC1 of standardised hourly log-spread changes (U66) -> next-hour equal-weight market RV beyond a
log-HAR, QLIKE. Block LIQPIT, registered b7f37f4.

    .venv/Scripts/python.exe -W ignore -m ai_trader.research.liqpit.liq5
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ai_trader.research.liqpit import common as C

MIN_VALID = 53          # of 66 dy valid for a PCA hour and for a defined score
MIN_SYM_TRAIN = 50      # valid training hours for a symbol to get a loading


def spread_changes(h: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Hour grid (ms) x U66 matrix of dy(i,t) = y(i,t) - y(i,t-1) (both valid), NaN otherwise."""
    u = h.filter(pl.col("symbol").is_in(list(C.U66))).select("symbol", "hour", "y")
    t0, t1 = u["hour"].min(), u["hour"].max()
    grid = pl.datetime_range(t0, t1, "1h", eager=True, time_zone="UTC").cast(u["hour"].dtype)
    syms = list(C.U66)
    Y = np.full((len(grid), len(syms)), np.nan)
    gi = {v: i for i, v in enumerate(grid.dt.epoch("ms").to_list())}
    for j, s in enumerate(syms):
        g = u.filter(pl.col("symbol") == s)
        if g.height == 0:
            continue
        ii = np.array([gi[v] for v in g["hour"].dt.epoch("ms").to_list()])
        yy = g["y"].to_numpy().astype(float)
        Y[ii, j] = np.where(np.isfinite(yy), yy, np.nan)
    dY = np.full_like(Y, np.nan)
    dY[1:] = Y[1:] - Y[:-1]
    return np.array(grid.dt.epoch("ms").to_list(), np.int64), dY, syms


def pca_fit(Z_tr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Training standardisation and PC1. Returns (mean, sd, loadings); symbols with < MIN_SYM_TRAIN valid hours get w = 0."""
    k = np.isfinite(Z_tr).sum(0)
    mu = np.where(k > 0, np.nanmean(np.where(np.isfinite(Z_tr), Z_tr, np.nan), axis=0), 0.0) if Z_tr.size else np.zeros(Z_tr.shape[1])
    sd = np.where(k > 1, np.nanstd(np.where(np.isfinite(Z_tr), Z_tr, np.nan), axis=0, ddof=1), np.nan)
    use = (k >= MIN_SYM_TRAIN) & np.isfinite(sd) & (sd > 0)
    rows = np.isfinite(Z_tr).sum(1) >= MIN_VALID
    Z = (Z_tr[rows] - mu) / np.where(use, sd, 1.0)
    Z = np.where(np.isfinite(Z), Z, 0.0)
    Z[:, ~use] = 0.0
    Z = Z - Z.mean(0) if len(Z) else Z
    w = np.zeros(Z_tr.shape[1])
    if len(Z) > 2 and use.sum() >= 2:
        Cm = Z.T @ Z / (len(Z) - 1)
        ev, V = np.linalg.eigh(Cm)
        v = V[:, np.argmax(ev)]
        w = v if v.sum() >= 0 else -v
        w[~use] = 0.0
    return mu, np.where(use, sd, np.nan), w


def score(dY: np.ndarray, mu: np.ndarray, sd: np.ndarray, w: np.ndarray) -> np.ndarray:
    z = (dY - mu) / sd
    z = np.where(np.isfinite(z), z, 0.0)
    s = z @ w
    s[np.isfinite(dY).sum(1) < MIN_VALID] = np.nan
    return s


def har_rows(ih: pl.DataFrame) -> pl.DataFrame:
    """Origin hour t: lnRVm(t), means over t-23..t (>= 12) and t-167..t (>= 72); target lnRVm(t+1) and RVm(t+1)."""
    t0, t1 = ih["hour"].min(), ih["hour"].max()
    grid = pl.datetime_range(t0, t1, "1h", eager=True, time_zone="UTC").cast(ih["hour"].dtype)
    g = pl.DataFrame({"hour": grid}).join(ih.select("hour", "RVm"), on="hour", how="left")
    rv = g["RVm"].to_numpy().astype(float)
    rv = np.where(np.isfinite(rv) & (rv > 0), rv, np.nan)
    x = np.log(rv)
    ok = np.isfinite(x)
    cs, cn = np.r_[0.0, np.cumsum(np.where(ok, x, 0.0))], np.r_[0, np.cumsum(ok)]
    idx = np.arange(len(x))

    def trail(w: int, mn: int) -> np.ndarray:
        lo = np.maximum(idx - w + 1, 0)
        k = cn[idx + 1] - cn[lo]
        return np.where(k >= mn, (cs[idx + 1] - cs[lo]) / np.maximum(k, 1), np.nan)

    return pl.DataFrame({"hour": g["hour"], "x": x, "x24": trail(24, 12), "x168": trail(168, 72),
                         "tgt": np.r_[x[1:], np.nan], "rv_tgt": np.r_[rv[1:], np.nan]})


def walk_forward(h: pl.DataFrame, ih: pl.DataFrame) -> tuple[pl.DataFrame, list[dict]]:
    """Daily expanding refits of PCA and both OLS models; per-row forecasts and QLIKE for walk-forward (both parts) and for
    Part B frozen at the end of Part A (robustness)."""
    tg, dY, syms = spread_changes(h)
    hr = har_rows(ih)
    ht = np.array(hr["hour"].dt.epoch("ms").to_list(), np.int64)
    pos = {v: i for i, v in enumerate(tg)}
    hidx = np.array([pos.get(v, -1) for v in ht])
    days = sorted(set((ht // 86_400_000).tolist()))
    split_day = C.ms(C.SPLIT) // 86_400_000
    out, refits, frozen = [], [], None
    for dday in days:
        D = dday * 86_400_000
        tr_mask_grid = tg < D
        mu, sd, w = pca_fit(dY[tr_mask_grid])
        P_all = np.full(len(ht), np.nan)
        ok = hidx >= 0
        P_all[ok] = score(dY[hidx[ok]], mu, sd, w)
        X = hr.select("x", "x24", "x168").to_numpy()
        y = hr["tgt"].to_numpy()
        good = np.isfinite(X).all(1) & np.isfinite(P_all)
        tr = good & np.isfinite(y) & (ht + C.MS_H < D)          # target hour (t+1) starts before D
        te = good & np.isfinite(y) & (ht + C.MS_H >= D) & (ht + C.MS_H < D + 86_400_000)
        ntr_days = len(set(((ht[tr] + C.MS_H) // 86_400_000).tolist()))
        if ntr_days < 4 or tr.sum() < 72 or not te.any():
            continue
        Xb = np.column_stack([np.ones(tr.sum()), X[tr]])
        Xa = np.column_stack([Xb, P_all[tr]])
        bb, ba = C.ols(Xb, y[tr]), C.ols(Xa, y[tr])
        s2b = float(np.var(y[tr] - Xb @ bb, ddof=Xb.shape[1]))
        s2a = float(np.var(y[tr] - Xa @ ba, ddof=Xa.shape[1]))
        if dday >= split_day and frozen is None:          # first Part B refit: trained on Part A only
            frozen = {"mu": mu, "sd": sd, "w": w, "bb": bb, "ba": ba, "s2b": s2b, "s2a": s2a}
        Xbt = np.column_stack([np.ones(te.sum()), X[te]])
        Xat = np.column_stack([Xbt, P_all[te]])
        fb, fa = Xbt @ bb, Xat @ ba
        rec = {"hour": ht[te], "tgt": y[te], "rv": hr["rv_tgt"].to_numpy()[te], "P": P_all[te], "fb": fb, "fa": fa,
               "hb": np.exp(fb + s2b / 2), "ha": np.exp(fa + s2a / 2)}
        if dday >= split_day and isinstance(frozen, dict):
            Pf = np.full(len(ht), np.nan)
            Pf[ok] = score(dY[hidx[ok]], frozen["mu"], frozen["sd"], frozen["w"])
            Xft = np.column_stack([np.ones(te.sum()), X[te]])
            fbf = Xft @ frozen["bb"]
            faf = np.column_stack([Xft, Pf[te]]) @ frozen["ba"]
            rec.update({"fbf": fbf, "faf": faf, "hbf": np.exp(fbf + frozen["s2b"] / 2), "haf": np.exp(faf + frozen["s2a"] / 2)})
        else:
            nan = np.full(te.sum(), np.nan)
            rec.update({"fbf": nan, "faf": nan, "hbf": nan, "haf": nan})
        out.append(pl.DataFrame(rec))
        refits.append({"day": str(np.datetime64(D, "ms"))[:10], "n_train": int(tr.sum()), "c": float(ba[-1]),
                       "loadings_top": sorted(zip(syms, w.tolist(), strict=True), key=lambda z: -abs(z[1]))[:5],
                       "loadings_mean": float(np.mean(w[w != 0])) if (w != 0).any() else None, "n_loaded": int((w != 0).sum())})
    r = pl.concat(out).with_columns(pl.when(pl.col("hour") + C.MS_H < C.ms(C.SPLIT)).then(pl.lit("A")).otherwise(pl.lit("B")).alias("part"))
    return r, refits


def tests(r: pl.DataFrame) -> dict:
    res = {}
    for part in ("A", "B"):
        g = r.filter(pl.col("part") == part)
        rv = g["rv"].to_numpy()
        d = C.qlike(rv, g["hb"].to_numpy()) - C.qlike(rv, g["ha"].to_numpy())
        y = g["tgt"].to_numpy()
        eb, ea = y - g["fb"].to_numpy(), y - g["fa"].to_numpy()
        cw = C.clark_west(eb, ea, g["fb"].to_numpy(), g["fa"].to_numpy(), g["hour"].to_numpy(), 24)
        res[part] = {"n_hours": g.height, "qlike_har": float(np.mean(C.qlike(rv, g["hb"].to_numpy()))),
                     "qlike_aug": float(np.mean(C.qlike(rv, g["ha"].to_numpy()))), "dm": C.dm(d, 24),
                     "cw_log_mse": {"t": cw.get("t"), "p_one": cw.get("p_one")},
                     "mse_log": {"har": float(np.mean(eb ** 2)), "aug": float(np.mean(ea ** 2)), "dm": C.dm(eb ** 2 - ea ** 2, 24)}}
    g = r.filter((pl.col("part") == "B") & pl.col("hbf").is_not_nan())
    if g.height:
        rv = g["rv"].to_numpy()
        res["B_frozen"] = {"n_hours": g.height, "dm": C.dm(C.qlike(rv, g["hbf"].to_numpy()) - C.qlike(rv, g["haf"].to_numpy()), 24)}
    nd = r.filter((pl.col("part") == "B") & ~((pl.col("hour") + C.MS_H >= C.ms(C.DUP0)) & (pl.col("hour") + C.MS_H < C.ms(C.DUP1))))
    rv = nd["rv"].to_numpy()
    res["B_no_dup_window"] = {"n_hours": nd.height, "dm": C.dm(C.qlike(rv, nd["hb"].to_numpy()) - C.qlike(rv, nd["ha"].to_numpy()), 24)}
    return res


def run() -> dict:
    h = pl.read_parquet(C.data("hourly.parquet"))
    ih = pl.read_parquet(C.data("index_1h.parquet"))
    r, refits = walk_forward(h, ih)
    r.write_parquet(C.out("liq5_forecasts.parquet"))
    res = {"tests": tests(r), "refits": refits}
    C.save("liq5.json", res)
    return res


if __name__ == "__main__":
    import json

    out = run()
    print(json.dumps(C.jsonable({"tests": out["tests"], "refits_first_last": [out["refits"][0], out["refits"][-1]]}), indent=1))
