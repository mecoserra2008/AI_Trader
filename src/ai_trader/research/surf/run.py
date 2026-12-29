"""SURF: run the registered tests (research/hypotheses_pending/SURF.yaml). Writes per-origin forecasts and a results JSON.

    python -m ai_trader.research.surf.run --out scratchpad/surf/out
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats as sst

from ai_trader.research.surf import data as sd
from ai_trader.research.surf import density as dn
from ai_trader.research.surf import models as md
from ai_trader.research.surf import scoring as sc

MODELS = ("HAR-t", "GARCH-t", "RND*", "MIX")
ALPHAS = (0.01, 0.05, 0.95, 0.99)
SECONDARY = ("H-SURF-1a", "H-SURF-1b", "H-SURF-1c", "H-SURF-1d", "H-SURF-1e", "H-SURF-1g", "H-SURF-2", "H-SURF-3")


def cols(df: pl.DataFrame) -> dict:
    return {c: df[c].to_numpy() for c in df.columns if df[c].dtype.is_numeric()}


def rnd_cdf_matrix(rnd: md.Rnd, G: np.ndarray) -> np.ndarray:
    out = np.empty_like(G)
    for j in range(G.shape[1]):
        out[:, j] = rnd.cdf(G[:, j])
    return out


def forecasts(df: pl.DataFrame, h: int, F: np.ndarray, diag: dict) -> tuple[pl.DataFrame, dict]:
    d = cols(df)
    o = d["o"]
    seg = sd.segment(o, h)
    fit = seg == "fit"
    y = d[f"r_{h}d"]
    har = md.HarT(h).fit(d, fit)
    garch = md.GarchT(h).fit(d, (o < int(sd.FIT_END.timestamp() * 1000)) & np.isfinite(d["ret_d_past"]), fit)
    rnd = md.Rnd(h, F, diag, d["iv_basis_ann_30"]).fit(y, fit)
    sd_h, sd_g, sd_r = har.sd(d), garch.sd(d), rnd.sd()
    lh = md.t_logpdf(y, sd_h, har.nu)
    lg = md.t_logpdf(y, sd_g, garch.nu)
    lr = rnd.logpdf(y)
    has_r = np.isfinite(rnd.diag["s"])
    lr = np.where(has_r, np.nan_to_num(lr, nan=-np.inf), np.nan)      # outside the grid / zero density -> floored below
    with np.errstate(invalid="ignore", divide="ignore"):
        lm = np.log(0.5 * np.exp(lr) + 0.5 * np.exp(lh))
    ok = np.isfinite(y) & np.isfinite(lh) & np.isfinite(lg) & has_r & np.isfinite(d["rv_m"])
    out = {"o": o, "seg": seg.astype(str), "ok": ok, "y": y, "sd_HAR-t": sd_h, "sd_GARCH-t": sd_g, "sd_RND*": sd_r,
           "ls_HAR-t": sc.floor_log(lh), "ls_GARCH-t": sc.floor_log(lg), "ls_RND*": sc.floor_log(lr),
           "ls_MIX": sc.floor_log(lm), "floor_RND*": lr < math.log(sc.DENS_FLOOR),
           "floor_HAR-t": lh < math.log(sc.DENS_FLOOR)}
    # CRPS, PIT, quantiles on a per-origin grid (chunks)
    n = len(o)
    for k in MODELS:
        out[f"crps_{k}"] = np.full(n, np.nan)
        out[f"pit_{k}"] = np.full(n, np.nan)
        for a in ALPHAS:
            out[f"q{a}_{k}"] = np.full(n, np.nan)
    idx = np.flatnonzero(ok)
    for s0 in range(0, len(idx), 400):
        ii = idx[s0:s0 + 400]
        smax = np.nanmax(np.vstack([sd_h[ii], sd_g[ii], sd_r[ii]]), axis=0)
        G = md.rgrid(smax)
        sub = _subset_rnd(rnd, ii)
        cd = {"HAR-t": md.t_cdf(G, sd_h[ii, None], har.nu), "GARCH-t": md.t_cdf(G, sd_g[ii, None], garch.nu), "RND*": rnd_cdf_matrix(sub, G)}
        cd["MIX"] = 0.5 * (cd["RND*"] + cd["HAR-t"])
        yy = y[ii]
        for k in MODELS:
            out[f"crps_{k}"][ii] = sc.crps_grid(cd[k], G, yy)
            for a in ALPHAS:
                out[f"q{a}_{k}"][ii] = md.quantile_grid(cd[k], G, a)
        out["pit_HAR-t"][ii] = md.t_cdf(yy, sd_h[ii], har.nu)
        out["pit_GARCH-t"][ii] = md.t_cdf(yy, sd_g[ii], garch.nu)
        out["pit_RND*"][ii] = sub.cdf(yy)
        out["pit_MIX"][ii] = 0.5 * (out["pit_RND*"][ii] + out["pit_HAR-t"][ii])
    if h == 7:
        b1 = d["iv_atm_7"] * math.sqrt(7 / 365)
        for kk in (1, 2):
            b = kk * b1
            ev_up = (d["max_7d"] >= b).astype(float)
            ev_dn = (d["min_7d"] <= -b).astype(float)
            ev_up[~np.isfinite(d["max_7d"])] = np.nan
            ev_dn[~np.isfinite(d["min_7d"])] = np.nan
            out[f"ev_up{kk}"], out[f"ev_dn{kk}"] = ev_up, ev_dn
            pu_r, pd_r = md.touch_prob(rnd.cdf, b)
            pu_h, pd_h = md.touch_prob(lambda x: md.t_cdf(x, sd_h, har.nu), b)
            for lab, pu, pdn in (("RND*", pu_r, pd_r), ("HAR-t", pu_h, pd_h)):
                out[f"pu{kk}_{lab}"] = np.clip(pu, 0.001, 0.999)
                out[f"pd{kk}_{lab}"] = np.clip(pdn, 0.001, 0.999)
    params = {"HAR-t": har.params(), "GARCH-t": garch.params(), "RND*": {"kappa": rnd.kappa}, "n_fit": int((fit & ok).sum())}
    return pl.DataFrame(out), params


def _subset_rnd(rnd: md.Rnd, ii: np.ndarray) -> md.Rnd:
    s = md.Rnd.__new__(md.Rnd)
    s.h, s.kappa = rnd.h, rnd.kappa
    s.F, s.C = rnd.F[ii], rnd.C[ii]
    s.diag = {k: v[ii] for k, v in rnd.diag.items()}
    s.basis = rnd.basis[ii]
    return s


# ------------------------------------------------------------------------------------------------------------ tests
def date_avg(frames: dict[str, pl.DataFrame], col_a: str, col_b: str | None, seg: str, assets=("BTC", "ETH"), sign: float = 1.0) -> np.ndarray:
    """Per-date mean over coins of sign * (a - b) on the segment's ok origins, sorted by date."""
    parts = []
    for a in assets:
        f = frames[a]
        m = f["ok"] & ((f["seg"] == seg) | ((seg == "is") & (f["seg"] == "fit")))
        x = f.filter(m)
        v = x[col_a].to_numpy() - (x[col_b].to_numpy() if col_b else 0.0)
        parts.append(pl.DataFrame({"o": x["o"], "v": sign * v}))
    g = pl.concat(parts).group_by("o").agg(pl.col("v").mean()).sort("o")
    return g["v"].to_numpy()


def seg_test(frames, a, b, h, assets=("BTC", "ETH"), sign=1.0) -> dict:
    return {s: sc.dm_one_sided(date_avg(frames, a, b, s, assets, sign), h) for s in ("is", "ho")}


def add_derived(f: pl.DataFrame, h: int) -> pl.DataFrame:
    y = f["y"].to_numpy()
    new = {}
    for k in ("HAR-t", "RND*", "GARCH-t", "MIX"):
        new[f"tick_{k}"] = sc.tick_loss(y, f[f"q0.05_{k}"].to_numpy(), 0.05) + sc.tick_loss(y, f[f"q0.95_{k}"].to_numpy(), 0.95)
    if h == 7:
        for k in ("HAR-t", "RND*"):
            br = 0.0
            for kk in (1, 2):
                for side in ("u", "d"):
                    ev = f[f"ev_{'up' if side == 'u' else 'dn'}{kk}"].to_numpy()
                    p = f[f"p{side}{kk}_{k}"].to_numpy()
                    br = br + (p - ev) ** 2
            new[f"brier_{k}"] = br
    return f.with_columns([pl.Series(k, v) for k, v in new.items()])


def calib(frames, h) -> dict:
    out = {}
    for a, f in frames.items():
        for s in ("is", "ho"):
            m = f["ok"] & ((f["seg"] == s) | ((s == "is") & (f["seg"] == "fit")))
            x = f.filter(m)
            if h == 7:
                wd = pl.from_epoch(x["o"], time_unit="ms").dt.weekday().to_numpy()
                x = x.filter(pl.Series(wd == 1))
            for k in MODELS:
                pit = x[f"pit_{k}"].to_numpy()
                b = sc.berkowitz(pit)
                ph = sc.pit_hist(pit)
                cov = {}
                if k in ("HAR-t", "RND*"):
                    for al in ALPHAS:
                        hits = x["y"].to_numpy() < x[f"q{al}_{k}"].to_numpy()
                        cov[str(al)] = sc.christoffersen(hits, al)
                out[f"{a}|{h}d|{s}|{k}"] = {"berkowitz": b, "pit_hist": ph, "class": "calibrated" if b["p"] >= 0.05 else "miscalibrated", "coverage": cov}
    return out


def mcs(frames, h) -> dict:
    from ai_trader.research.ws08_predict import mcs_tmax

    out = {}
    for s in ("is", "ho"):
        L = np.column_stack([-date_avg(frames, f"ls_{k}", None, s) for k in MODELS])
        out[s] = {"set": mcs_tmax(L, list(MODELS), alpha=0.10, block=30, B=999, seed=8), "mean_loss": dict(zip(MODELS, L.mean(axis=0).tolist())), "n": int(len(L))}
    return out


# ---------------------------------------------------------------------------------------------------------- SURF-2/3
def surf2(dfs: dict[str, pl.DataFrame]) -> dict:
    rows = []
    eh = {}
    for a, df in dfs.items():
        d = cols(df)
        o, y = d["o"], np.log(d["rv_7d"])
        base = np.column_stack([np.ones(len(o)), np.log(d["rv_d"]), np.log(d["rv_w"]), np.log(d["rv_m"]), np.log(d["iv_atm_30"] ** 2 * 7 / 365)])
        full = np.column_stack([base, np.log(d["iv_atm_7"] ** 2) - np.log(d["iv_atm_30"] ** 2)])
        ok = np.isfinite(full).all(axis=1)
        end = o + 7 * sd.D_MS
        fc = {"base": np.full(len(o), np.nan), "full": np.full(len(o), np.nan)}
        valid = np.flatnonzero(ok)
        k = 0
        while k < len(valid):
            i0 = valid[k]
            tr = ok & np.isfinite(y) & (end <= o[i0])
            if tr.sum() >= 365:
                blk = valid[k:k + 30]
                for lab, X in (("base", base), ("full", full)):
                    b, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
                    e = y[tr] - X[tr] @ b
                    s2 = float(e @ e / (tr.sum() - X.shape[1]))
                    fc[lab][blk] = np.exp(X[blk] @ b + 0.5 * s2)
                k += 30
            else:
                k += 1
        rv = d["rv_7d"]
        ql = {lab: rv / f - np.log(rv / f) - 1 for lab, f in fc.items()}
        seg = sd.segment(o, 7)
        rows.append(pl.DataFrame({"o": o, "seg": seg.astype(str), "ok": np.isfinite(ql["base"]) & np.isfinite(ql["full"]), "ql_base": ql["base"], "ql_full": ql["full"], "asset": a}))
        # EH regression (reported)
        x = np.log(d["iv_atm_7"] ** 2) - np.log(d["iv_atm_30"] ** 2)
        yy = np.log(d["rv_7d"] / 7) - np.log(d["rv_m"])
        for s in ("is", "ho"):
            m = np.isfinite(x) & np.isfinite(yy) & ((seg == s) | ((s == "is") & (seg == "fit")))
            eh[f"{a}|{s}"] = ols_hac(yy[m], np.column_stack([np.ones(m.sum()), x[m]]), 8)
    fr = {r["asset"][0]: r for r in rows}
    t = seg_test(fr, "ql_base", "ql_full", 7)
    return {"dm": t, "eh": eh, "n_is": {a: int((f["ok"] & (f["seg"] != "ho") & (f["seg"] != "")).sum()) for a, f in fr.items()}}


def ols_hac(y, X, lag) -> dict:
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    XtXi = np.linalg.inv(X.T @ X)
    u = X * e[:, None]
    S = u.T @ u
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        G = u[k:].T @ u[:-k]
        S += w * (G + G.T)
    V = XtXi @ S @ XtXi
    se = np.sqrt(np.diag(V))
    return {"b": b.tolist(), "se": se.tolist(), "t": (b / se).tolist(), "t_beta_eq_1": float((b[-1] - 1) / se[-1]), "n": int(len(y))}


def surf3(dfs: dict[str, pl.DataFrame]) -> dict:
    parts = []
    for j, (a, df) in enumerate(dfs.items()):
        d = cols(df)
        o = d["o"]
        rr = -d["iv_rr25_7"]
        z = np.full(len(o), np.nan)
        for i in range(len(o)):
            prev = rr[max(0, i - 365):i]
            prev = prev[np.isfinite(prev)]
            if len(prev) >= 180 and np.isfinite(rr[i]):
                sdv = prev.std(ddof=1)
                z[i] = (rr[i] - prev.mean()) / sdv if sdv > 0 else np.nan
        share = d["rsn_7d"] / (d["rsn_7d"] + d["rsp_7d"])
        share = np.clip(share, 0.01, 0.99)
        yv = np.log(share / (1 - share))
        X = np.column_stack([np.full(len(o), float(j == 0)), np.full(len(o), float(j == 1))] +
                            [np.log(d[k]) for k in ("rsn_d", "rsn_w", "rsn_m", "rsp_d", "rsp_w", "rsp_m")] + [z])
        parts.append((o, sd.segment(o, 7), yv, X))
    out = {}
    for s in ("is", "ho"):
        O, Y, XX = [], [], []
        for o, seg, yv, X in parts:
            m = ((seg == s) | ((s == "is") & (seg == "fit"))) & np.isfinite(yv) & np.isfinite(X).all(axis=1)
            O.append(o[m]); Y.append(yv[m]); XX.append(X[m])
        O, Y, X = np.concatenate(O), np.concatenate(Y), np.vstack(XX)
        b, *_ = np.linalg.lstsq(X, Y, rcond=None)
        e = Y - X @ b
        u = X * e[:, None]
        dates, inv = np.unique(O, return_inverse=True)
        U = np.zeros((len(dates), X.shape[1]))
        np.add.at(U, inv, u)
        S = U.T @ U
        for k in range(1, 8):
            w = 1 - k / 8
            G = U[k:].T @ U[:-k]
            S += w * (G + G.T)
        XtXi = np.linalg.inv(X.T @ X)
        V = XtXi @ S @ XtXi
        se = float(math.sqrt(V[-1, -1]))
        t = float(b[-1] / se)
        df_ = len(dates) - 1
        out[s] = {"slope": float(b[-1]), "se": se, "t": t, "p_gt": float(sst.t.sf(t, df_)), "p_lt": float(sst.t.cdf(t, df_)), "n_obs": int(len(Y)), "n_dates": int(len(dates))}
    return out


# ------------------------------------------------------------------------------------------------------------- VRP
def vrp(frames_inputs: dict, kappas: dict) -> dict:
    out = {}
    for a, (rnd, y, o, seg) in frames_inputs.items():
        yrs = pl.from_epoch(pl.Series(o), time_unit="ms").dt.year().to_numpy()
        ok = np.isfinite(y) & np.isfinite(rnd.diag["s"])
        res = {"kappa_fit_7d": kappas[a][7], "kappa_fit_1d": kappas[a][1]}
        k7 = kappas[a][7]
        lk = lambda kap, m: float(sc.floor_log(rnd.logpdf(y, kap)[m]).sum())  # noqa: E731
        m_fit = ok & (seg == "fit")
        llmax = lk(k7, m_fit)
        grid = np.exp(np.linspace(math.log(k7) - 0.4, math.log(k7) + 0.4, 161))
        lls = np.array([lk(g, m_fit) for g in grid])
        res["lr95_naive"] = [float(grid[lls >= llmax - 1.92].min()), float(grid[lls >= llmax - 1.92].max())]
        res["lr95_overlap_adj"] = [float(grid[lls >= llmax - 1.92 * 7].min()), float(grid[lls >= llmax - 1.92 * 7].max())]
        per = {}
        for lab, m in [(str(yy), ok & (yrs == yy) & (seg != "")) for yy in sorted(set(yrs))] + [("HO", ok & (seg == "ho"))]:
            if m.sum() < 30:
                continue
            g2 = np.exp(np.linspace(math.log(0.1), math.log(4.0), 120))
            v = [lk(g, m) for g in g2]
            per[lab] = {"kappa": float(g2[int(np.argmax(v))]), "n": int(m.sum())}
        res["kappa_by_period_7d"] = per
        atm = rnd.diag["s"] / math.sqrt(dn.TAU7)
        mm = ok & (seg != "")
        res["mean_atm7"] = float(np.nanmean(atm[mm]))
        res["vrp_volpts_at_mean_atm"] = float(np.nanmean(atm[mm]) * (1 - math.sqrt(k7)) * 100)
        res["vrp_var_share"] = 1 - k7
        out[a] = res
    return out


def smile_check(dfs: dict) -> dict:
    import pandas as pd

    from ai_trader.storage.deribit_svi import BTF

    out = {}
    for a in dfs:
        sv = pd.read_csv(BTF / "data" / f"{a.lower()}_options" / "surface_daily_svi_v2.csv")
        sv = sv[sv["has_surface"] == 1]
        res = {"p10": [], "c10": [], "year": []}
        for r in sv.itertuples():
            atm, rr, bf = r.atm_7, r.rr25_7, r.bf25_7
            if not (np.isfinite(atm) and np.isfinite(rr) and np.isfinite(bf)):
                continue
            for lab, delta, cp in (("p10", -0.10, -1), ("c10", 0.10, 1)):
                u = 0.0
                for _ in range(10):
                    sig = float(dn.smile(np.array([u]), atm, rr, bf)[0])
                    vt = sig * math.sqrt(dn.TAU7)
                    d1 = cp * sst.norm.ppf(cp * delta)
                    u = -d1 * vt + 0.5 * vt * vt
                res[lab].append(float(dn.smile(np.array([u]), atm, rr, bf)[0]) - getattr(r, f"{lab}_7"))
            res["year"].append(int(str(r.date)[:4]))
        yr = np.array(res["year"])
        o = {}
        for lab in ("p10", "c10"):
            x = np.array(res[lab]) * 100
            o[lab] = {"mean": float(x.mean()), "median": float(np.median(x)), "q05": float(np.quantile(x, 0.05)), "q95": float(np.quantile(x, 0.95)),
                      "by_year_mean": {str(y): float(x[yr == y].mean()) for y in sorted(set(yr))}}
        out[a] = {"vol_pts_vv_minus_svi": o, "n_days": int(len(yr))}
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    from ai_trader.storage.lake import Lake

    lake = Lake()
    dfs = {x: sd.origins(lake, x) for x in sd.ASSETS}
    res: dict = {"params": {}, "diag": {}}
    frames = {1: {}, 7: {}}
    kappas = {}
    vrp_in = {}
    for x, df in dfs.items():
        d = cols(df)
        F, diag = dn.rnd_batch(d["iv_atm_7"], d["iv_rr25_7"], d["iv_bf25_7"])
        res["diag"][x] = {"neg_mass_mean": float(np.nanmean(diag["neg_mass"])), "neg_mass_p99": float(np.nanquantile(diag["neg_mass"], 0.99)),
                          "neg_mass_max": float(np.nanmax(diag["neg_mass"])), "share_neg_gt_1e-3": float(np.nanmean(diag["neg_mass"] > 1e-3)),
                          "raw_mass_min": float(np.nanmin(diag["raw_mass"])), "mean_u_mean": float(np.nanmean(diag["mean_u"]))}
        kappas[x] = {}
        for h in (1, 7):
            f, p = forecasts(df, h, F, diag)
            f = add_derived(f, h)
            frames[h][x] = f
            res["params"][f"{x}|{h}d"] = p
            kappas[x][h] = p["RND*"]["kappa"]
            f.write_parquet(outdir / f"fc_{x}_{h}d.parquet")
            res["diag"][f"{x}|{h}d"] = {"floor_RND*": int(f.filter(f["ok"])["floor_RND*"].sum()), "floor_HAR-t": int(f.filter(f["ok"])["floor_HAR-t"].sum())}
            print(x, h, p, flush=True)
        rnd7 = md.Rnd(7, F, diag, d["iv_basis_ann_30"])
        vrp_in[x] = (rnd7, d["r_7d"], d["o"], sd.segment(d["o"], 7))
    T = {}
    T["H-SURF-1"] = seg_test(frames[7], "ls_RND*", "ls_HAR-t", 7)
    T["H-SURF-1a"] = seg_test(frames[1], "ls_RND*", "ls_HAR-t", 1)
    T["H-SURF-1b"] = seg_test(frames[7], "crps_HAR-t", "crps_RND*", 7)
    T["H-SURF-1c"] = seg_test(frames[7], "ls_RND*", "ls_HAR-t", 7, ("BTC",))
    T["H-SURF-1d"] = seg_test(frames[7], "ls_RND*", "ls_HAR-t", 7, ("ETH",))
    T["H-SURF-1e"] = seg_test(frames[7], "tick_HAR-t", "tick_RND*", 7)
    T["H-SURF-1g"] = seg_test(frames[7], "brier_HAR-t", "brier_RND*", 7)
    s2 = surf2(dfs)
    T["H-SURF-2"] = s2["dm"]
    s3 = surf3(dfs)
    T["H-SURF-3"] = {s: {"mean": s3[s]["slope"], "t": s3[s]["t"], "p_gt": s3[s]["p_gt"], "p_lt": s3[s]["p_lt"], "n": s3[s]["n_obs"]} for s in ("is", "ho")}
    # information: the other model pairs and the post-fit IS window for the primary
    info = {}
    for h in (1, 7):
        for k in ("GARCH-t", "MIX"):
            info[f"{h}d|RND* vs {k}"] = seg_test(frames[h], "ls_RND*", f"ls_{k}", h)
            info[f"{h}d|{k} vs HAR-t"] = seg_test(frames[h], f"ls_{k}", "ls_HAR-t", h)
        info[f"{h}d|per-asset"] = {x: seg_test(frames[h], "ls_RND*", "ls_HAR-t", h, (x,)) for x in sd.ASSETS}
        info[f"{h}d|crps per-asset"] = {x: seg_test(frames[h], "crps_HAR-t", "crps_RND*", h, (x,)) for x in sd.ASSETS}
    post = {}
    for h in (1, 7):
        parts = []
        for x, f in frames[h].items():
            m = f["ok"] & (f["seg"] == "is")
            g = f.filter(m)
            parts.append(pl.DataFrame({"o": g["o"], "v": g["ls_RND*"] - g["ls_HAR-t"]}))
        v = pl.concat(parts).group_by("o").agg(pl.col("v").mean()).sort("o")["v"].to_numpy()
        post[f"{h}d"] = sc.dm_one_sided(v, h)
    info["post_fit_is_2024_2026H1"] = post
    # verdicts
    holm_in = {k: T[k]["is"]["p_gt"] for k in SECONDARY}
    holm_adj, bh_adj = sc.holm(holm_in), sc.bh(holm_in)
    V = {}
    for k, t in T.items():
        p_is = t["is"]["p_gt"] if k == "H-SURF-1" else holm_adj.get(k, float("nan"))
        p_is_opp = t["is"]["p_lt"] if k == "H-SURF-1" else min(1.0, t["is"]["p_lt"] * len(SECONDARY))
        v_is = sc.verdict_segment(t["is"]["mean"], p_is, p_is_opp)
        v_blk = sc.block_verdict(v_is, t["ho"]["mean"], t["ho"]["p_gt"], t["ho"]["p_lt"])
        V[k] = {"is": v_is, "block": v_blk, "p_is_used": p_is, "p_is_raw": t["is"]["p_gt"], "holm": holm_adj.get(k), "bh": bh_adj.get(k)}
    from ai_trader.research import ledger

    N = ledger.n_trials("FORECAST")
    res.update({"tests": T, "verdicts": V, "info": info, "surf2": s2, "surf3": s3, "N_forecast": N,
                "primary_bonferroni_N": min(1.0, T["H-SURF-1"]["is"]["p_gt"] * N),
                "calibration": {"7d": calib(frames[7], 7), "1d": calib(frames[1], 1)}, "mcs": {"7d": mcs(frames[7], 7), "1d": mcs(frames[1], 1)},
                "vrp": vrp(vrp_in, kappas), "smile_check": smile_check(dfs)})
    (outdir / "results.json").write_text(json.dumps(res, indent=1, default=float))
    for k, v in V.items():
        print(k, v, {s: {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in T[k][s].items()} for s in ("is", "ho")}, flush=True)


if __name__ == "__main__":
    sys.exit(main())
