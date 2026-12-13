"""MACROSP spatial block (H-MACROSP-7..18): weights, Moran / LISA, spatial panel ML (SAR / SEM / SDM, two-way FE),
LeSage-Pace effects with a moving-block bootstrap, space-time forecasts of state unemployment and division inflation.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.macrosp_spatial moran | panels | star | divfc | all [--record]

Pure estimators (row_standardise, knn_weights, moran_i, demean2, spatial_panel_ml, effects) are numpy-only and tested in
tests/test_macrosp.py; libpysal / esda are used for contiguity and permutation inference.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats

from ai_trader.research import macro_models as mm
from ai_trader.research import macrosp_data as dt

SEED = 13
HOLDOUT = dt.mi(date(2026, 7, 1))
CONTIG = [a for a in dt.ABBR if a not in ("AK", "HI")]


# ====================================================================== weights (pure)


def row_standardise(A: np.ndarray) -> np.ndarray:
    A = np.asarray(A, float)
    s = A.sum(1, keepdims=True)
    s[s == 0] = 1.0
    return A / s


def haversine(lat1, lon1, lat2, lon2) -> np.ndarray:
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def knn_weights(lat: np.ndarray, lon: np.ndarray, k: int) -> np.ndarray:
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    d = haversine(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    np.fill_diagonal(d, np.inf)
    A = np.zeros_like(d)
    for i in range(len(lat)):
        A[i, np.argsort(d[i])[:k]] = 1.0
    return A


def moran_i(x: np.ndarray, W: np.ndarray) -> float:
    z = np.asarray(x, float) - np.mean(x)
    return float(len(z) / W.sum() * (z @ W @ z) / (z @ z))


def moran_perm(x: np.ndarray, W: np.ndarray, perms: int = 999, rng: np.random.Generator | None = None) -> tuple[float, float]:
    """Moran's I with a one-sided (I > E[I]) permutation pseudo p-value."""
    rng = rng or np.random.default_rng(SEED)
    i0 = moran_i(x, W)
    z = np.asarray(x, float) - np.mean(x)
    P = np.array([rng.permutation(z) for _ in range(perms)])
    num = np.einsum("pi,ij,pj->p", P, W, P)
    ip = len(z) / W.sum() * num / (z @ z)
    return i0, float((1 + (ip >= i0).sum()) / (perms + 1))


def state_geometry():
    """(gdf 5m, queen adjacency 51x51 with AK / HI attached to 4 nearest, centroid lat / lon)."""
    from libpysal.weights import Queen
    g = dt.states_gdf("5m").to_crs(5070)
    cont = g[g.abbr.isin(CONTIG)].reset_index(drop=True)
    q = Queen.from_dataframe(cont, use_index=False, silence_warnings=True)
    A = np.zeros((51, 51))
    pos = {a: i for i, a in enumerate(dt.ABBR)}
    for i, nb in q.neighbors.items():
        for j in nb:
            A[pos[cont.abbr[i]], pos[cont.abbr[j]]] = 1.0
    cen = g.to_crs(4326).representative_point()
    lat, lon = cen.y.to_numpy(), cen.x.to_numpy()
    for isl in ("AK", "HI"):
        i = pos[isl]
        d = haversine(lat[i], lon[i], lat, lon)
        d[i] = np.inf
        d[[pos["AK"], pos["HI"]]] = np.inf
        for j in np.argsort(d)[:4]:
            A[i, j] = A[j, i] = 1.0
    return g, A, lat, lon


def weights() -> dict[str, Any]:
    g, A, lat, lon = state_geometry()
    pos = {a: i for i, a in enumerate(dt.ABBR)}
    ci = [pos[a] for a in CONTIG]
    divs = list(dt.DIVISIONS)
    Ad = np.zeros((9, 9))
    for i, a in enumerate(dt.ABBR):
        for j, b in enumerate(dt.ABBR):
            if A[i, j] and dt.STATE_DIV[a] != dt.STATE_DIV[b] and a not in ("AK", "HI") and b not in ("AK", "HI"):
                Ad[divs.index(dt.STATE_DIV[a]), divs.index(dt.STATE_DIV[b])] = 1.0
    mlat = np.array([m[2] for m in dt.METROS])
    mlon = np.array([m[3] for m in dt.METROS])
    return {"W_state": row_standardise(A), "A_state": A, "W_contig": row_standardise(A[np.ix_(ci, ci)]),
            "W_knn5": row_standardise(knn_weights(lat, lon, 5)), "W_div": row_standardise(Ad), "A_div": Ad,
            "W_metro": row_standardise(knn_weights(mlat, mlon, 4)), "lat": lat, "lon": lon, "contig_idx": ci}


# ====================================================================== spatial panel ML (pure)


def demean2(Y: np.ndarray) -> np.ndarray:
    """Two-way within transform of a (T, N, ...) array."""
    return Y - Y.mean(0, keepdims=True) - Y.mean(1, keepdims=True) + Y.mean((0, 1), keepdims=True)


def _logdet(W: np.ndarray, r: float) -> float:
    s, ld = np.linalg.slogdet(np.eye(len(W)) - r * W)
    return float(ld) if s > 0 else -np.inf


def _wx(W: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Spatial lag of a (T, N, K) array."""
    return np.einsum("ij,tjk->tik", W, X)


def spatial_panel_ml(y: np.ndarray, X: np.ndarray, W: np.ndarray, model: str = "sar") -> dict[str, Any]:
    """ML with two-way FE (Elhorst 2014). y (T, N); X (T, N, K) without constant. model in ols / sar / sem / sdm.
    Returns beta (K), theta (K, sdm only), rho (sar / sdm), lam (sem), sigma2, loglik, k (parameters incl. sigma2)."""
    T, N = y.shape
    Xa = np.concatenate([X, _wx(W, X)], axis=2) if model == "sdm" else X
    ys, Xs = demean2(y), demean2(Xa)
    Wy = np.einsum("ij,tj->ti", W, ys)
    K = Xs.shape[2]
    Xf = Xs.reshape(-1, K)
    yf, wyf = ys.ravel(), Wy.ravel()
    NT = T * N
    ev = np.linalg.eigvals(W).real
    lo = max(1.0 / ev.min() + 1e-6, -0.999) if ev.min() < 0 else -0.999
    out: dict[str, Any] = {"model": model, "T": T, "N": N}
    if model == "ols":
        b, *_ = np.linalg.lstsq(Xf, yf, rcond=None)
        e = yf - Xf @ b
        s2 = float(e @ e / NT)
        out.update(beta=b, rho=0.0, lam=0.0, sigma2=s2, loglik=-NT / 2 * (math.log(2 * math.pi * s2) + 1), k=K + 1)
    elif model in ("sar", "sdm"):
        b0, *_ = np.linalg.lstsq(Xf, yf, rcond=None)
        b1, *_ = np.linalg.lstsq(Xf, wyf, rcond=None)
        e0, e1 = yf - Xf @ b0, wyf - Xf @ b1

        def nll(r: float) -> float:
            e = e0 - r * e1
            s2 = e @ e / NT
            return NT / 2 * (math.log(2 * math.pi * s2) + 1) - T * _logdet(W, r)

        rr = optimize.minimize_scalar(nll, bounds=(lo, 0.999), method="bounded", options={"xatol": 1e-8})
        r = float(rr.x)
        e = e0 - r * e1
        out.update(beta=(b0 - r * b1), rho=r, lam=0.0, sigma2=float(e @ e / NT), loglik=-float(rr.fun), k=K + 2)
    elif model == "sem":
        Wx = np.einsum("ij,tjk->tik", W, Xs).reshape(-1, K)

        def fit(lam: float):
            ys2, Xs2 = yf - lam * wyf, Xf - lam * Wx
            b, *_ = np.linalg.lstsq(Xs2, ys2, rcond=None)
            e = ys2 - Xs2 @ b
            return b, e

        def nll(lam: float) -> float:
            _, e = fit(lam)
            s2 = e @ e / NT
            return NT / 2 * (math.log(2 * math.pi * s2) + 1) - T * _logdet(W, lam)

        rr = optimize.minimize_scalar(nll, bounds=(lo, 0.999), method="bounded", options={"xatol": 1e-8})
        b, e = fit(float(rr.x))
        out.update(beta=b, rho=0.0, lam=float(rr.x), sigma2=float(e @ e / NT), loglik=-float(rr.fun), k=K + 2)
    else:
        raise ValueError(model)
    if model == "sdm":
        k0 = X.shape[2]
        out["theta"] = out["beta"][k0:]
        out["beta"] = out["beta"][:k0]
    out["aic"] = -2 * out["loglik"] + 2 * out["k"]
    return out


def effects(fit: dict[str, Any], W: np.ndarray) -> dict[str, np.ndarray]:
    """LeSage-Pace average direct / indirect / total effects per regressor."""
    N = len(W)
    b = np.asarray(fit["beta"], float)
    th = np.asarray(fit.get("theta", np.zeros_like(b)), float)
    rho = fit.get("rho", 0.0) if fit["model"] in ("sar", "sdm") else 0.0
    Sinv = np.linalg.inv(np.eye(N) - rho * W)
    d, t = [], []
    for k in range(len(b)):
        S = Sinv @ (b[k] * np.eye(N) + th[k] * W)
        d.append(np.trace(S) / N)
        t.append(S.sum() / N)
    d, t = np.array(d), np.array(t)
    return {"direct": d, "indirect": t - d, "total": t}


def lr(ll_u: float, ll_r: float, df: int) -> dict[str, float]:
    s = 2 * (ll_u - ll_r)
    return {"lr": float(s), "df": df, "p": float(stats.chi2.sf(max(s, 0.0), df))}


def block_indices(T: int, block: int, rng: np.random.Generator) -> np.ndarray:
    nb = int(math.ceil(T / block))
    st = rng.integers(0, T - block + 1, size=nb)
    return (st[:, None] + np.arange(block)[None, :]).ravel()[:T]


def panel_suite(y: np.ndarray, X: np.ndarray, W: np.ndarray, block: int, reps: int = 499, seed: int = SEED) -> dict[str, Any]:
    """OLS / SAR / SEM / SDM fits, LR sequence, effects, and moving-block bootstrap over periods."""
    fits = {m: spatial_panel_ml(y, X, W, m) for m in ("ols", "sar", "sem", "sdm")}
    K = X.shape[2]
    tests = {"sar_vs_ols": lr(fits["sar"]["loglik"], fits["ols"]["loglik"], 1),
             "sem_vs_ols": lr(fits["sem"]["loglik"], fits["ols"]["loglik"], 1),
             "sdm_vs_sar": lr(fits["sdm"]["loglik"], fits["sar"]["loglik"], K),
             "sdm_vs_sem": lr(fits["sdm"]["loglik"], fits["sem"]["loglik"], K)}
    rejA, rejE = tests["sdm_vs_sar"]["p"] < 0.05, tests["sdm_vs_sem"]["p"] < 0.05
    if rejA and rejE:
        sel = "sdm"
    elif rejE and not rejA:
        sel = "sar"
    elif rejA and not rejE:
        sel = "sem"
    else:
        sel = "sar" if fits["sar"]["aic"] <= fits["sem"]["aic"] else "sem"
    eff = {m: effects(fits[m], W) for m in ("ols", "sar", "sem", "sdm")}
    rng = np.random.default_rng(seed)
    T = y.shape[0]
    boot: dict[str, list] = {f"{m}_{q}": [] for m in ("sar", "sem", "sdm") for q in ("rho", "beta", "theta", "direct", "indirect", "total")}
    for _ in range(reps):
        idx = block_indices(T, block, rng)
        yb, Xb = y[idx], X[idx]
        for m in ("sar", "sem", "sdm"):
            f = spatial_panel_ml(yb, Xb, W, m)
            e = effects(f, W)
            boot[f"{m}_rho"].append(f["rho"] if m != "sem" else f["lam"])
            boot[f"{m}_beta"].append(f["beta"])
            boot[f"{m}_theta"].append(f.get("theta", np.zeros(K)))
            for q in ("direct", "indirect", "total"):
                boot[f"{m}_{q}"].append(e[q])
    B = {k: np.array(v) for k, v in boot.items()}

    def summ(m: str, q: str, point) -> dict[str, Any]:
        d = B[f"{m}_{q}"]
        point = np.atleast_1d(np.asarray(point, float))
        d = d.reshape(len(d), -1)
        se = d.std(0, ddof=1)
        # one-sided bootstrap p-values via the centred bootstrap distribution
        p_neg = ((d - d.mean(0) + point) >= 0).mean(0)   # H1: < 0
        p_pos = ((d - d.mean(0) + point) <= 0).mean(0)   # H1: > 0
        return {"est": point.tolist(), "se": se.tolist(), "p_neg": p_neg.tolist(), "p_pos": p_pos.tolist(),
                "lo95": np.quantile(d, 0.025, axis=0).tolist(), "hi95": np.quantile(d, 0.975, axis=0).tolist()}

    inf: dict[str, Any] = {}
    for m in ("sar", "sem", "sdm"):
        f = fits[m]
        inf[m] = {"rho": summ(m, "rho", f["rho"] if m != "sem" else f["lam"]), "beta": summ(m, "beta", f["beta"]),
                  "direct": summ(m, "direct", eff[m]["direct"]), "indirect": summ(m, "indirect", eff[m]["indirect"]),
                  "total": summ(m, "total", eff[m]["total"])}
        if m == "sdm":
            inf[m]["theta"] = summ(m, "theta", f["theta"])
    clean = {m: {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in f.items()} for m, f in fits.items()}
    return {"fits": clean, "tests": tests, "selected": sel, "effects": {m: {k: v.tolist() for k, v in e.items()} for m, e in eff.items()},
            "boot": inf, "reps": reps, "block": block}


# ====================================================================== data frames


def state_ur_latest() -> pd.DataFrame:
    """Latest-vintage monthly state UR, months x 51 (index = month index)."""
    SV = dt.state_vintages()
    now = datetime.now(UTC)
    cols = {}
    for st in dt.ABBR:
        o, v, _ = SV.asof(f"{st}UR", now)
        cols[st] = pd.Series(mm.monthly(o, v))
    df = pd.DataFrame(cols).sort_index()
    df = df.reindex(range(int(df.index.min()), int(df.index.max()) + 1)).interpolate(limit_area="inside")
    return df[dt.ABBR]


def labour_force() -> pd.DataFrame:
    x = dt.latest_states()
    x = x[x.series_id.str.endswith("LF") & (x.series_id.str.len() == 4)]
    x = x.assign(st=x.series_id.str[:2], m=[dt.mi(d) for d in x.obs])
    return x.pivot_table(index="m", columns="st", values="value")[dt.ABBR]


def regional_levels() -> pd.DataFrame:
    """Monthly NSA CPI levels, interior gaps (Oct 2025, bimonthly metros) log-interpolated."""
    w = dt.regional_cpi()
    w = w.reindex(range(int(w.index.min()), int(w.index.max()) + 1))
    return np.exp(np.log(w).interpolate(limit_area="inside"))


def yoy(df: pd.DataFrame) -> pd.DataFrame:
    return 100 * (np.log(df) - np.log(df.shift(12)))


def division_panel() -> dict[str, Any]:
    lv = regional_levels()
    divs = list(dt.DIVISIONS)
    core = yoy(lv[[f"CUUR{d}SA0L1E" for d in divs]])
    head = yoy(lv[[f"CUUR{d}SA0" for d in divs]])
    core.columns = head.columns = divs
    ur = state_ur_latest()
    lf = labour_force().reindex(ur.index).ffill()
    du = pd.DataFrame({d: (ur[[s for s in dt.ABBR if dt.STATE_DIV[s] == d]] * lf[[s for s in dt.ABBR if dt.STATE_DIV[s] == d]]).sum(axis=1)
                       / lf[[s for s in dt.ABBR if dt.STATE_DIV[s] == d]].sum(axis=1) for d in divs})
    return {"core": core.dropna(), "head": head.dropna(), "u": du, "levels": lv}


def metro_yoy() -> pd.DataFrame:
    lv = regional_levels()
    cols = [f"CUUR{m[0]}SA0" for m in dt.METROS]
    y = yoy(lv[cols])
    y.columns = [m[1] for m in dt.METROS]
    return y.dropna()


# ====================================================================== Moran / LISA


def moran_block(record: bool = False) -> dict[str, Any]:
    import esda
    from libpysal.weights import full2W
    Wd = weights()
    ur = state_ur_latest()
    ci = Wd["contig_idx"]
    Wc = Wd["W_contig"]
    rng = np.random.default_rng(SEED)
    rows = []
    for k, x in ur.iterrows():
        xs = x.to_numpy()[ci]
        i_lvl, p_lvl = moran_perm(xs, Wc, 999, rng)
        d12 = (ur.loc[k] - ur.loc[k - 12]).to_numpy()[ci] if (k - 12) in ur.index else None
        i_chg, p_chg = moran_perm(d12, Wc, 999, rng) if d12 is not None else (np.nan, np.nan)
        i_knn = moran_i(x.to_numpy(), Wd["W_knn5"])
        rows.append({"month": k, "I_level": i_lvl, "p_level": p_lvl, "I_d12": i_chg, "p_d12": p_chg, "I_level_knn5_51": i_knn})
    st = pd.DataFrame(rows)
    my = metro_yoy()
    my = my[my.index >= dt.mi(date(2019, 1, 1))]
    mrows = []
    for k, x in my.iterrows():
        i0, p0 = moran_perm(x.to_numpy(), Wd["W_metro"], 999, rng)
        mrows.append({"month": k, "I": i0, "p": p0})
    met = pd.DataFrame(mrows)
    dp = division_panel()
    drows = []
    for k, x in dp["head"].iterrows():
        i0, p0 = moran_perm(x.to_numpy(), Wd["W_div"], 999, rng)
        drows.append({"month": k, "I_head": i0, "p_head": p0})
    div = pd.DataFrame(drows)
    st.to_parquet(dt.D / "tables" / "moran_states.parquet")
    met.to_parquet(dt.D / "tables" / "moran_metros.parquet")
    div.to_parquet(dt.D / "tables" / "moran_divisions.parquet")
    # LISA on the latest month (contiguous 49, queen) with esda
    last = ur.index.max()
    wq = full2W(Wd["A_state"][np.ix_(ci, ci)], ids=list(CONTIG))
    wq.transform = "r"
    lisa = {}
    for name, x in (("level", ur.loc[last].to_numpy()[ci]), ("d12", (ur.loc[last] - ur.loc[last - 12]).to_numpy()[ci])):
        L = esda.Moran_Local(x, wq, permutations=9999, seed=SEED)
        lisa[name] = {"q": L.q.tolist(), "p": L.p_sim.tolist(), "Is": L.Is.tolist()}
        g = esda.Moran(x, wq, permutations=9999)
        lisa[name]["global"] = {"I": float(g.I), "p_sim": float(g.p_sim), "z": float(g.z_norm)}
    res: dict[str, Any] = {"last_month": dt.im(last).isoformat(), "lisa": lisa, "contig": CONTIG}

    def share(df: pd.DataFrame, i: str, p: str, a: float, seg: str) -> dict[str, Any]:
        d = df.dropna(subset=[i])
        d = d[(d.month >= HOLDOUT) if seg == "clean_holdout" else (d.month < HOLDOUT)]
        s = ((d[i] > 0) & (d[p] < a)).mean()
        return {"share": float(s), "n": int(len(d)), "mean_I": float(d[i].mean())}

    res["H7"] = {seg: share(st, "I_level", "p_level", 0.01, seg) for seg in ("llm_in_sample", "clean_holdout")}
    res["H8"] = {seg: share(st, "I_d12", "p_d12", 0.05, seg) for seg in ("llm_in_sample", "clean_holdout")}
    res["H9"] = {seg: share(met, "I", "p", 0.05, seg) for seg in ("llm_in_sample", "clean_holdout")}
    res["div_head"] = {seg: share(div, "I_head", "p_head", 0.05, seg) for seg in ("llm_in_sample", "clean_holdout")}
    for hid, thr, bad in (("H7", 0.90, 0.5), ("H8", 0.75, 0.4), ("H9", 0.5, 0.2)):
        for seg in ("llm_in_sample", "clean_holdout"):
            s = res[hid][seg]["share"]
            res[hid][seg]["verdict"] = "supports" if s >= thr else ("contradicts" if s < bad else "inconclusive")
    (dt.D / "moran.json").write_text(json.dumps(res, indent=1, default=float))
    if record:
        from ai_trader.research.hypotheses import record as rec
        for hid in ("H7", "H8", "H9"):
            for seg in ("llm_in_sample", "clean_holdout"):
                r = res[hid][seg]
                rec(f"H-MACROSP-{hid[1:]}", seg, r["verdict"], r, data="data/research/macrosp/moran.json",
                    note="share of months with Moran's I > 0 and permutation p below the registered level")
    return res


# ====================================================================== panels (Phillips curves)


def panels(record: bool = False, reps: int = 499) -> dict[str, Any]:
    Wd = weights()
    dp = division_panel()
    core, u = dp["core"], dp["u"]
    months = [k for k in core.index if (k - 12) in u.index and np.isfinite(u.loc[k - 12]).all()]
    ins = [k for k in months if k < HOLDOUT]
    y = core.loc[ins].to_numpy()
    X = u.loc[[k - 12 for k in ins]].to_numpy()[:, :, None]
    div = panel_suite(y, X, Wd["W_div"], block=12, reps=reps)
    div["months"] = [dt.im(ins[0]).isoformat(), dt.im(ins[-1]).isoformat()]
    # headline robustness (no verdict)
    head = dp["head"]
    yh = head.loc[ins].to_numpy()
    div_head = panel_suite(yh, X, Wd["W_div"], block=12, reps=199)
    # state annual panel: 100 dln IRPD on lagged annual UR
    ls = dt.latest_states()
    ir = ls[ls.series_id.str.endswith("IRPD")].assign(st=lambda d: d.series_id.str[:2], y=lambda d: [o.year for o in d.obs])
    ir = ir.pivot_table(index="y", columns="st", values="value")[dt.ABBR]
    pi = 100 * np.log(ir).diff().dropna()
    ur = state_ur_latest()
    ua = ur.groupby([dt.im(k).year for k in ur.index]).mean()
    yrs = [y0 for y0 in pi.index if (y0 - 1) in ua.index]
    ys = pi.loc[yrs].to_numpy()
    Xs = ua.loc[[y0 - 1 for y0 in yrs]].to_numpy()[:, :, None]
    st = panel_suite(ys, Xs, Wd["W_state"], block=2, reps=reps)
    st["years"] = [int(yrs[0]), int(yrs[-1])]
    # robustness: kNN-5 weights for the state panel
    st_knn = panel_suite(ys, Xs, Wd["W_knn5"], block=2, reps=199)
    res = {"division_core": div, "division_head": div_head, "state_irpd": st, "state_irpd_knn5": st_knn}
    # spreg cross-check of the SAR estimate on time-demeaned data (spreg's Panel_FE_Lag does the unit within transform)
    try:
        import spreg
        from libpysal.weights import full2W
        w = full2W(Wd["A_div"], ids=list(range(9)))
        w.transform = "r"
        yt = y - y.mean(1, keepdims=True)
        Xt = X[:, :, 0] - X[:, :, 0].mean(1, keepdims=True)
        sp = spreg.Panel_FE_Lag(yt.reshape(-1, 1), Xt.reshape(-1, 1), w)  # long format, period-major
        res["spreg_check"] = {"rho_spreg": float(sp.rho), "beta_spreg": float(np.ravel(sp.betas)[0]),
                              "rho_own": div["fits"]["sar"]["rho"], "beta_own": div["fits"]["sar"]["beta"][0]}
    except Exception as e:  # noqa: BLE001
        res["spreg_check"] = {"error": repr(e)[:200]}
    (dt.D / "panels.json").write_text(json.dumps(res, indent=1, default=float))
    v = panel_verdicts(res)
    res["verdicts"] = v
    (dt.D / "panels.json").write_text(json.dumps(res, indent=1, default=float))
    if record:
        from ai_trader.research.hypotheses import record as rec
        for hid, d in v.items():
            rec(hid, "llm_in_sample", d["verdict"], d, data="data/research/macrosp/panels.json", note="MACROSP spatial panel, block bootstrap")
            rec(hid, "clean_holdout", "inconclusive", {"note": "holdout too short to estimate a two-way FE panel (<= 5 months / no year)"},
                data="data/research/macrosp/panels.json")
    return res


def panel_verdicts(res: dict[str, Any]) -> dict[str, Any]:
    d = res["division_core"]
    sel = d["selected"]
    b = d["boot"][sel]
    out = {}
    de, pn = b["direct"]["est"][0], b["direct"]["p_neg"][0]
    out["H-MACROSP-10"] = {"selected": sel, "direct": de, "p_neg": pn, "verdict": "supports" if (de < 0 and pn < 0.05) else
                           ("contradicts" if (de > 0 and b["direct"]["p_pos"][0] < 0.05) else "inconclusive")}
    rs, rd = d["boot"]["sar"]["rho"], d["boot"]["sdm"]["rho"]
    t = d["tests"]["sar_vs_ols"]
    ok = rs["est"][0] > 0 and rs["p_pos"][0] < 0.05 and rd["est"][0] > 0 and rd["p_pos"][0] < 0.05 and t["p"] < 0.05
    neg = (rs["est"][0] < 0 and rs["p_neg"][0] < 0.05)
    out["H-MACROSP-11"] = {"rho_sar": rs, "rho_sdm": rd, "lr_sar_vs_ols": t, "verdict": "supports" if ok else ("contradicts" if neg else "inconclusive")}
    pa, pe = d["tests"]["sdm_vs_sar"]["p"], d["tests"]["sdm_vs_sem"]["p"]
    out["H-MACROSP-12"] = {"p_sdm_vs_sar": pa, "p_sdm_vs_sem": pe, "selected": sel,
                           "verdict": "supports" if (pa < 0.05 and pe < 0.05) else ("contradicts" if (pa >= 0.05 and pe >= 0.05) else "inconclusive")}
    ind = d["boot"]["sdm"]["indirect"]
    out["H-MACROSP-13"] = {"indirect": ind, "verdict": "supports" if (ind["est"][0] < 0 and ind["p_neg"][0] < 0.05) else
                           ("contradicts" if (ind["est"][0] > 0 and ind["p_pos"][0] < 0.05) else "inconclusive")}
    s = res["state_irpd"]["boot"]["sar"]
    ok = s["rho"]["est"][0] > 0 and s["rho"]["p_pos"][0] < 0.05 and s["beta"]["est"][0] < 0 and s["beta"]["p_neg"][0] < 0.05
    bad = (s["beta"]["est"][0] > 0 and s["beta"]["p_pos"][0] < 0.05) or (s["rho"]["est"][0] < 0 and s["rho"]["p_neg"][0] < 0.05)
    out["H-MACROSP-14"] = {"rho": s["rho"], "beta": s["beta"], "verdict": "supports" if ok else ("contradicts" if bad else "inconclusive")}
    return out


# ====================================================================== STAR: state unemployment forecasts


def ur_features(U: np.ndarray, W: np.ndarray | None) -> np.ndarray:
    """Per (t, i) features from a (T, N) UR panel: [d1, d3, d12, u - mean120] (+ [W d3, W d12, Wu - u])."""
    T, N = U.shape
    f = np.full((T, N, 7 if W is not None else 4), np.nan)
    for t in range(120, T):
        d1, d3, d12 = U[t] - U[t - 1], U[t] - U[t - 3], U[t] - U[t - 12]
        gap = U[t] - U[t - 119:t + 1].mean(0)
        f[t, :, :4] = np.column_stack([d1, d3, d12, gap])
        if W is not None:
            f[t, :, 4:] = np.column_stack([W @ d3, W @ d12, W @ U[t] - U[t]])
    return f


COVID_U = (dt.mi(date(2020, 3, 1)), dt.mi(date(2021, 6, 1)))


def star_forecast(U: np.ndarray, W: np.ndarray, h: int, months: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Direct h-step forecasts of u_{T-1+h} - u_{T-1} for each state from a (T, N) panel known at the origin.
    With `months` (month index per row) also PANELx / STARx (exploratory, not registered): the same regressions with
    training rows whose window [t-12, t+h] touches 2020-03..2021-06 dropped."""
    T, N = U.shape
    F = ur_features(U, W)
    y = np.full((T, N), np.nan)
    y[: T - h] = U[h:] - U[: T - h]
    rows = np.arange(120, T - h)
    out: dict[str, np.ndarray] = {"RW": np.zeros(N)}
    specs = [("PANEL", slice(0, 4), rows), ("STAR", slice(0, 7), rows)]
    if months is not None:
        keep = rows[~((months[rows] + h >= COVID_U[0]) & (months[rows] - 12 <= COVID_U[1]))]
        specs += [("PANELx", slice(0, 4), keep), ("STARx", slice(0, 7), keep)]
    for name, cols, rows_ in specs:
        Xr = F[rows_][:, :, cols].reshape(-1, F[:, :, cols].shape[2])
        yr = y[rows_].ravel()
        ok = np.isfinite(Xr).all(1) & np.isfinite(yr)
        Xr = np.column_stack([np.ones(ok.sum()), Xr[ok]])
        b, *_ = np.linalg.lstsq(Xr, yr[ok], rcond=None)
        x0 = np.column_stack([np.ones(N), F[T - 1][:, cols]])
        out[name] = x0 @ b
    ar = np.zeros(N)
    for i in range(N):
        Xi = np.column_stack([np.ones(len(rows)), F[rows, i, :3]])
        b, *_ = np.linalg.lstsq(Xi, y[rows, i], rcond=None)
        ar[i] = np.r_[1.0, F[T - 1, i, :3]] @ b
    out["ARi"] = ar
    return out


def star(record: bool = False) -> dict[str, Any]:
    Wd = weights()
    W = Wd["W_state"]
    SV = dt.state_vintages()
    now = datetime.now(UTC)
    cache: dict[int, pd.DataFrame] = {}

    def panel_at(t: datetime) -> pd.DataFrame:
        key = int(t.timestamp()) // 86400
        if key not in cache:
            cols = {}
            for st in dt.ABBR:
                o, v, _ = SV.asof(f"{st}UR", t)
                cols[st] = pd.Series(mm.monthly(o, v))
            df = pd.DataFrame(cols).sort_index()
            df = df.reindex(range(int(df.index.min()), int(df.index.max()) + 1)).interpolate(limit_area="inside")
            cache[key] = df[dt.ABBR]
        return cache[key]

    rows = []
    hs = (1, 3, 6, 12)
    for k in range(dt.mi(date(2000, 1, 1)), dt.mi(now.date()) + 1):
        T0 = mm.utc(dt.im(k) + timedelta(days=27))
        if T0 > now:
            break
        P = panel_at(T0)
        P = P.dropna()
        L = int(P.index.max())
        U = P.to_numpy()
        for h in hs:
            fc = star_forecast(U, W, h, np.asarray(P.index))
            ta = min(mm.utc(dt.im(L + h + 1)) + timedelta(days=66), now)
            A = panel_at(ta)
            if (L + h) not in A.index:
                continue
            act = (A.loc[L + h] - A.loc[L]).to_numpy()
            for m, f in fc.items():
                rows.append({"origin_month": k, "L": L, "h": h, "model": m, "month": L + h, "pseudo": L + h < dt.mi(date(2007, 6, 1)),
                             "mse": float(np.mean((f - act) ** 2)), "mae": float(np.mean(np.abs(f - act)))})
        cache.clear() if len(cache) > 40 else None
    df = pd.DataFrame(rows)
    df.to_parquet(dt.D / "tables" / "star_oos.parquet")
    res = star_eval(df)
    # current forecasts and empirical error bands (STAR, pooled across states, in-sample errors)
    P = panel_at(now).dropna()
    L = int(P.index.max())
    U = P.to_numpy()
    cur = {}
    for h in range(1, 13):
        fc = star_forecast(U, W, h, np.asarray(P.index))
        cur[h] = {m: (U[-1] + f).tolist() for m, f in fc.items()}
    res["current"] = {"last_month": dt.im(L).isoformat(), "u_last": U[-1].tolist(), "states": dt.ABBR, "paths": cur}
    (dt.D / "star.json").write_text(json.dumps(res, indent=1, default=float))
    if record:
        from ai_trader.research.hypotheses import record as rec
        for hid, d in res["verdicts"].items():
            for seg in ("llm_in_sample", "clean_holdout"):
                rec(hid, seg, d[seg]["verdict"], d[seg], data="data/research/macrosp/star.json",
                    note="cross-state mean loss per origin, DM NW lag max(h-1,1)+Harvey, Holm within MACROSP_U")
    return res


def star_eval(df: pd.DataFrame) -> dict[str, Any]:
    from ai_trader.research.macrosp_national import holm
    reg = {"H-MACROSP-15": ("STAR", "PANEL", 6), "H-MACROSP-16": ("STAR", "PANEL", 12), "H-MACROSP-17": ("STAR", "RW", 3)}
    tab = []
    for seg in ("llm_in_sample", "clean_holdout"):
        for h in (1, 3, 6, 12):
            a = df[(df.h == h) & ((df.month >= HOLDOUT) if seg == "clean_holdout" else (df.month < HOLDOUT))]
            p = a.pivot_table(index="origin_month", columns="model", values="mse")
            for m in ("ARi", "PANEL", "STAR", "PANELx", "STARx"):
                for bch in ("RW", "PANEL", "ARi", "PANELx"):
                    if m == bch or m not in p or bch not in p:
                        continue
                    d = p[m] - p[bch]
                    ent = {"segment": seg, "h": h, "model": m, "bench": bch, "n": int(len(d)), "rmse_model": float(math.sqrt(p[m].mean())),
                           "rmse_bench": float(math.sqrt(p[bch].mean()))}
                    ent["ratio"] = ent["rmse_model"] / ent["rmse_bench"]
                    if len(d) >= 10:
                        dm = mm.dm_test(np.sqrt(p[m].to_numpy()), np.sqrt(p[bch].to_numpy()), h)
                        # dm_test squares its inputs: pass sqrt(mse) so the loss differential is mse_model - mse_bench
                        ent.update(dm=dm["dm"], p_better=dm["p_one_sided"], p_worse=1 - dm["p_one_sided"])
                    else:
                        ent.update(dm=float("nan"), p_better=float("nan"), p_worse=float("nan"))
                    tab.append(ent)
    t = pd.DataFrame(tab)
    t.to_parquet(dt.D / "tables" / "star_table.parquet")
    ver: dict[str, Any] = {}
    for seg in ("llm_in_sample", "clean_holdout"):
        sub = {hid: t[(t.segment == seg) & (t.model == m) & (t.bench == b) & (t.h == h)].iloc[0].to_dict() for hid, (m, b, h) in reg.items()}
        hb = holm({k: v["p_better"] for k, v in sub.items()})
        hw = holm({k: v["p_worse"] for k, v in sub.items()})
        for hid, v in sub.items():
            v["p_better_holm"], v["p_worse_holm"] = hb[hid], hw[hid]
            if seg == "llm_in_sample":
                v["verdict"] = ("supports" if v["ratio"] < 1 and v["p_better_holm"] < 0.05 else
                                "contradicts" if v["ratio"] > 1 and v["p_worse_holm"] < 0.05 else "inconclusive")
            else:
                v["verdict"] = "supports" if (v["ratio"] < 1 and np.isfinite(v["p_better_holm"]) and v["p_better_holm"] < 0.05) else "inconclusive"
            ver.setdefault(hid, {})[seg] = v
    # exploratory: target months 2020-03..2021-12 excluded from scoring (as the national block)
    exc = df[~df.month.between(mm.COVID[0], mm.COVID[1])]
    ex_cov = {}
    for h in (1, 3, 6, 12):
        p = exc[(exc.h == h) & (exc.month < HOLDOUT)].pivot_table(index="origin_month", columns="model", values="mse")
        ex_cov[h] = {m: float(math.sqrt(p[m].mean())) for m in p}
        for m, b in (("STAR", "PANEL"), ("STARx", "PANELx"), ("PANELx", "RW"), ("STARx", "RW")):
            dmr = mm.dm_test(np.sqrt(p[m].to_numpy()), np.sqrt(p[b].to_numpy()), h)
            ex_cov[h][f"p_{m}_beats_{b}"] = dmr["p_one_sided"]
    # real-time-only subsample (state vintages exist from 2007-06): descriptive
    rt = df[~df.pseudo]
    sub_rt = {}
    for h in (1, 3, 6, 12):
        p = rt[(rt.h == h) & (rt.month < HOLDOUT)].pivot_table(index="origin_month", columns="model", values="mse")
        sub_rt[h] = {m: float(math.sqrt(p[m].mean())) for m in p}
    return {"verdicts": ver, "table": t.to_dict(orient="records"), "real_time_only_rmse": sub_rt, "ex_covid_rmse_exploratory": ex_cov}


# ====================================================================== division inflation forecasts (H-MACROSP-18)


def divfc(record: bool = False) -> dict[str, Any]:
    from ai_trader.research.macrosp_national import holm  # noqa: F401
    Wd = weights()
    W = Wd["W_div"]
    lv = regional_levels()
    divs = list(dt.DIVISIONS)
    Y = yoy(lv[[f"CUUR{d}SA0" for d in divs]])
    Y.columns = divs
    nat = yoy(lv[["CPIAUCNS"]])["CPIAUCNS"]
    Y = Y.dropna()
    ks = list(Y.index)
    rows = []
    hs = (1, 3, 6, 12)

    def design(k: int, spatial: bool) -> np.ndarray:
        y0 = Y.loc[k].to_numpy()
        ch = y0 - Y.loc[k - 3].to_numpy() if (k - 3) in Y.index else np.full(9, np.nan)
        cols = [np.ones(9), y0, ch, np.full(9, nat.loc[k])]
        if spatial:
            cols.append(W @ y0)
        return np.column_stack(cols)

    def fit_predict(L: int, h: int, spatial: bool) -> np.ndarray:
        Xs, ys = [], []
        for k in ks:
            if k + h > L or (k - 3) not in Y.index:
                continue
            Xs.append(design(k, spatial))
            ys.append(Y.loc[k + h].to_numpy())
        X, y = np.vstack(Xs), np.concatenate(ys)
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        return design(L, spatial) @ b

    def gap_predict(L: int, h: int) -> np.ndarray:
        """Exploratory GAP model: national YoY carried forward plus the division gap shrunk by a pooled slope."""
        g0, g1 = [], []
        for k in ks:
            if k + h > L:
                continue
            g0.append(Y.loc[k].to_numpy() - nat.loc[k])
            g1.append(Y.loc[k + h].to_numpy() - nat.loc[k + h])
        a, b = np.concatenate(g0), np.concatenate(g1)
        phi = float(a @ b / (a @ a))
        return nat.loc[L] + phi * (Y.loc[L].to_numpy() - nat.loc[L])

    start = dt.mi(date(2021, 6, 1))
    for L in ks:
        if L < start:
            continue
        for h in hs:
            if (L + h) not in Y.index:
                continue
            act = Y.loc[L + h].to_numpy()
            fa, fs = fit_predict(L, h, False), fit_predict(L, h, True)
            fg = gap_predict(L, h)
            rows.append({"L": L, "h": h, "month": L + h, "mse_ar": float(np.mean((fa - act) ** 2)), "mse_sp": float(np.mean((fs - act) ** 2)),
                         "mse_gap": float(np.mean((fg - act) ** 2)),
                         "mse_rw": float(np.mean((Y.loc[L].to_numpy() - act) ** 2))})
    df = pd.DataFrame(rows)
    df.to_parquet(dt.D / "tables" / "divfc_oos.parquet")
    res: dict[str, Any] = {"table": []}
    for seg in ("llm_in_sample", "clean_holdout"):
        for h in hs:
            a = df[(df.h == h) & ((df.month >= HOLDOUT) if seg == "clean_holdout" else (df.month < HOLDOUT))]
            ent = {"segment": seg, "h": h, "n": len(a), "rmse_sp": float(math.sqrt(a.mse_sp.mean())) if len(a) else float("nan"),
                   "rmse_ar": float(math.sqrt(a.mse_ar.mean())) if len(a) else float("nan"),
                   "rmse_rw": float(math.sqrt(a.mse_rw.mean())) if len(a) else float("nan"),
                   "rmse_gap_exploratory": float(math.sqrt(a.mse_gap.mean())) if len(a) else float("nan")}
            ent["ratio"] = ent["rmse_sp"] / ent["rmse_ar"] if len(a) else float("nan")
            if len(a) >= 10:
                dm = mm.dm_test(np.sqrt(a.mse_sp.to_numpy()), np.sqrt(a.mse_ar.to_numpy()), h)
                ent.update(p_better=dm["p_one_sided"], p_worse=1 - dm["p_one_sided"], dm=dm["dm"])
            else:
                ent.update(p_better=float("nan"), p_worse=float("nan"), dm=float("nan"))
            res["table"].append(ent)
    v = {}
    for seg in ("llm_in_sample", "clean_holdout"):
        e = next(x for x in res["table"] if x["segment"] == seg and x["h"] == 6)
        if seg == "llm_in_sample":
            e["verdict"] = ("supports" if e["ratio"] < 1 and e["p_better"] < 0.05 else
                            "contradicts" if e["ratio"] > 1 and e["p_worse"] < 0.05 else "inconclusive")
        else:
            e["verdict"] = "supports" if (e["ratio"] < 1 and np.isfinite(e["p_better"]) and e["p_better"] < 0.05) else "inconclusive"
        v[seg] = e
    res["verdict"] = v
    # current division forecasts (spatial and non-spatial) + empirical error sd per h (in-sample errors of the chosen model)
    L = ks[-1]
    cur = {}
    for h in range(1, 13):
        cur[h] = {"AR": fit_predict(L, h, False).tolist(), "SP": fit_predict(L, h, True).tolist(), "GAP_phi_path": None}
    # GAP shrinkage slopes for the current forecast (applied to the national CPI forecast in the maps)
    for h in range(1, 13):
        g0, g1 = [], []
        for k in ks:
            if k + h > L:
                continue
            g0.append(Y.loc[k].to_numpy() - nat.loc[k])
            g1.append(Y.loc[k + h].to_numpy() - nat.loc[k + h])
        a, b = np.concatenate(g0), np.concatenate(g1)
        cur[h]["GAP_phi_path"] = float(a @ b / (a @ a))
    sd = {int(h): {"AR": float(math.sqrt(df[(df.h == h)].mse_ar.mean())), "SP": float(math.sqrt(df[(df.h == h)].mse_sp.mean())),
                   "RW": float(math.sqrt(df[(df.h == h)].mse_rw.mean())), "GAP": float(math.sqrt(df[(df.h == h)].mse_gap.mean()))} for h in hs}
    res["current"] = {"last_month": dt.im(L).isoformat(), "divisions": divs, "yoy_last": Y.loc[L].tolist(), "nat_yoy_last": float(nat.loc[L]),
                      "paths": cur, "rmse_by_h": sd}
    (dt.D / "divfc.json").write_text(json.dumps(res, indent=1, default=float))
    if record:
        from ai_trader.research.hypotheses import record as rec
        for seg, e in v.items():
            rec("H-MACROSP-18", seg, e["verdict"], e, data="data/research/macrosp/divfc.json",
                note="pooled division YoY h=6, spatial lag vs none; DM on cross-division mean loss")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["moran", "panels", "star", "divfc", "all"])
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--reps", type=int, default=499)
    a = ap.parse_args(argv)
    if a.cmd in ("moran", "all"):
        r = moran_block(a.record)
        print("moran", json.dumps({k: r[k] for k in ("H7", "H8", "H9", "div_head")}, default=float), flush=True)
    if a.cmd in ("panels", "all"):
        r = panels(a.record, a.reps)
        print("panels", json.dumps(r["verdicts"], default=float)[:3000], flush=True)
    if a.cmd in ("star", "all"):
        r = star(a.record)
        print("star", json.dumps(r["verdicts"], default=float)[:3000], flush=True)
    if a.cmd in ("divfc", "all"):
        r = divfc(a.record)
        print("divfc", json.dumps(r["verdict"], default=float), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
