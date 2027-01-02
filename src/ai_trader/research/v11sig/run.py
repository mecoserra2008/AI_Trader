"""V11SIG run (frozen at the premise commit; executed only after registration).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.v11sig.run

MEC-V11-RESPCURVE: D = r_[15,20] - r_[5,10) per cell on the premise's frozen weekly panel (data/research/v11sig/panel.npz, sha256
  checked against premise.json); lines = widest q05 / q95 over the premise's fixed families (shifted-signal, common-shift,
  forecast-shuffle, sign-randomised, planted-linear; raw and centred) and two run-time centred families: the cell's stationary
  week-block bootstrap (mean block 13 weeks, all markets jointly) and the market bootstrap (whole series, with replacement),
  2,000 draws each. IS supports iff D_IS < 0 and D_IS < lo_IS and D < 0 in P1, P2, P3; contradicts iff D_IS > hi_IS. HO supports
  iff IS supports and D_HO < 0 and D_HO < lo_HO; contradicts iff D_HO > hi_HO. Decisive p = the largest one-sided p over families.
  Arms (no verdict weight): isotonic, natural spline (4 knots) and linear-plus-cap fits; quadratic curvature with a week-clustered
  t; per class; the 4-week horizon; z winsorised at the IS 1 / 99 %; excluding 2014 and 2022; leave-one-year-out D range; the
  vol-gated forecast S x g_vol; z demeaned by the market's trailing 260-week mean target (point in time); heteroskedasticity by bin
  (variance and kurtosis of z), class composition per bin, residual autocorrelation.
OSA-V11-RESPML: the premise's pipeline (common.pipeline: yearly origins 2010 .. 2026 and one HO origin at 2026-07-01, 13-week
  purge, flexible family chosen on the training window's last 3 years among isotonic / monotone LightGBM / 5-seed MLP, refit;
  linear baseline z = b S) on the real panel; dMSE = MSE(best) - MSE(linear) per cell; lines fixed in premise.json (widest over the
  whole-pipeline shifted-signal and planted-linear worlds). IS supports iff dMSE_IS < 0 and dMSE_IS < lo_IS; contradicts iff
  dMSE_IS > hi_IS; HO supports iff IS supports and dMSE_HO < 0 and < lo_HO; contradicts iff dMSE_HO > hi_HO. Checks: calibration
  by bin, MLP seed spread (last IS origin), permutation importance inside the last origin's training folds, VIF (premise).
"""

from __future__ import annotations

import hashlib
import json
import math
import time

import numpy as np
import pandas as pd

from . import common as C


def sha_file(p) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def gate() -> dict:
    p = C.OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("V11SIG: premise.json missing (RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"V11SIG: premise checks failed: {[k for k, v in pr['checks'].items() if not v]}")
    if sha_file(C.OUT / "panel.npz") != pr["panel_sha16"]:
        raise SystemExit("V11SIG: panel.npz changed since the premise (RB-1)")
    return pr


def pvals(v: float, fams: dict) -> dict:
    return {"p_lo": max(float(np.mean(f <= v)) for f in fams.values()), "p_hi": max(float(np.mean(f >= v)) for f in fams.values())}


def clustered_t(y: np.ndarray, X: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    XtX_inv = np.linalg.inv(X.T @ X)
    meat = np.zeros((X.shape[1], X.shape[1]))
    for gg in np.unique(g):
        s = X[g == gg].T @ e[g == gg]
        meat += np.outer(s, s)
    V = XtX_inv @ meat @ XtX_inv
    return beta, beta / np.sqrt(np.diag(V))


def curve(P: dict, pr: dict) -> dict:
    S, Z = P["S"], P["Z"]
    cells = C.week_cells(P["d"], P["e"])
    rng = np.random.default_rng(C.SEED + 1)
    D = C.d_cells(S, Z, cells)
    bins = {}
    for c in C.CELLS:
        r, n = C.resp_bins(S, Z, cells[c])
        bins[c] = {C.BIN_NAMES[b]: {"r": r[b], "n": int(n[b])} for b in range(4)}
    wz = np.load(C.OUT / "premise_worlds.npz")
    fixed = {}
    for k in wz.files:
        v = wz[k]
        fixed[f"{k}_raw"] = v
        fixed[f"{k}_cen"] = v - np.nanmedian(v, axis=0)
    lines, p = {}, {}
    boot = {}
    for j, c in enumerate(C.CELLS):
        bw = C.boot_weeks(S, Z, cells[c], C.N_BOOT, rng)
        bm = C.boot_markets(S, Z, cells[c], C.N_BOOT, rng)
        fl = pr["nulls"]["lines"][c]
        lines[c] = {"lo": min(fl["lo"], C.q(bw, 0.05), C.q(bm, 0.05)), "hi": max(fl["hi"], C.q(bw, 0.95), C.q(bm, 0.95)),
                    "fixed_lo": fl["lo"], "fixed_hi": fl["hi"], "weekboot_lo": C.q(bw, 0.05), "weekboot_hi": C.q(bw, 0.95),
                    "mktboot_lo": C.q(bm, 0.05), "mktboot_hi": C.q(bm, 0.95)}
        fams = {**{k: v[:, j] for k, v in fixed.items()}, "weekboot": bw, "mktboot": bm}
        p[c] = pvals(D[c], fams)
        boot[c] = {"weekboot_sd": float(np.std(bw)), "mktboot_sd": float(np.std(bm))}
    verdicts = C.verdict_curve(D, lines)
    # ---------------------------------------------------------------- arms
    arms = {"shape": {c: C.shape_arms(S, Z, cells[c]) for c in ("IS", "P1", "P2", "P3", "HO")}}
    isw = cells["IS"]
    ok = np.isfinite(S) & np.isfinite(Z) & isw[:, None]
    a = np.abs(S[ok])
    y = np.sign(S[ok]) * Z[ok]
    gw = np.nonzero(ok)[0]
    bq, tq = clustered_t(y, np.column_stack([np.ones_like(a), a, a * a]), gw)
    arms["quadratic_week_clustered"] = {"beta": bq, "t": tq}
    arms["by_class"] = {}
    for cl in sorted(set(P["cls"])):
        kc = P["cls"] == cl
        Sc = np.where(kc[None, :], S, np.nan)
        r, n = C.resp_bins(Sc, Z, isw)
        arms["by_class"][str(cl)] = {"D": float(r[C.TOP] - r[C.MID]), "r": r, "n": n}
    c4 = C.week_cells(P["d"], P["e4"])
    arms["h4"] = {c: C.d_stat(S, P["Z4"], c4[c]) for c in C.CELLS}
    lo_, hi_ = np.nanquantile(Z[ok], [0.01, 0.99])
    Zw = np.clip(Z, lo_, hi_)
    arms["winsorised_1_99"] = {c: C.d_stat(S, Zw, cells[c]) for c in ("IS", "P1", "P2", "P3")}
    yr = P["d"].year.to_numpy()
    ex = isw & ~np.isin(yr, [2014, 2022])
    arms["ex_2014_2022_IS"] = C.d_stat(S, Z, ex)
    loyo = {int(y_): C.d_stat(S, Z, isw & (yr != y_)) for y_ in range(2010, 2027)}
    arms["leave_one_year_out_IS"] = {"min": min(loyo.values()), "max": max(loyo.values()), "by_year": loyo}
    arms["year_D"] = {int(y_): C.d_stat(S, Z, isw & (yr == y_)) for y_ in range(2010, 2027)}
    arms["vol_gated_forecast"] = {c: C.d_stat(S * P["GV"], Z, cells[c]) for c in ("IS", "P1", "P2", "P3", "HO")}
    # z demeaned by the market's trailing mean target (targets of weeks <= w - 1, which end by t_w)
    Zs = pd.DataFrame(Z)
    mu = Zs.shift(1).rolling(260, min_periods=52).mean().to_numpy()
    arms["demeaned_z"] = {c: C.d_stat(S, Z - mu, cells[c]) for c in ("IS", "P1", "P2", "P3", "HO")}
    # assumption checks
    A = np.abs(S)
    het = {}
    from scipy.stats import kurtosis

    for b in range(4):
        sel = ok & (A >= C.EDGES[b]) & (A < C.EDGES[b + 1])
        het[C.BIN_NAMES[b]] = {"var_z": float(np.var(Z[sel])), "kurt_z": float(kurtosis(Z[sel])), "mean_sign_z": float(np.mean(np.sign(S[sel]) * Z[sel]))}
    arms["heteroskedasticity_by_bin_IS"] = het
    bl = float(a @ y / (a @ a))
    E_ = np.where(ok, np.sign(S) * Z - bl * A, np.nan)
    ac = []
    for k in range(S.shape[1]):
        e = E_[:, k]
        e = e[np.isfinite(e)]
        if len(e) > 52:
            ac.append(float(np.corrcoef(e[1:], e[:-1])[0, 1]))
    xsm = np.nanmean(E_, axis=1)
    xsm = xsm[np.isfinite(xsm)]
    arms["residual_autocorr_IS"] = {"linear_b": bl, "per_market_lag1_median": float(np.median(ac)), "per_market_lag1_q10_q90": [C.q(ac, 0.1), C.q(ac, 0.9)],
                                    "xs_mean_resid_lag1": float(np.corrcoef(xsm[1:], xsm[:-1])[0, 1])}
    return {"D": D, "bins": bins, "lines": lines, "p": p, "boot": boot, "verdicts": verdicts, "arms": arms}


def respml(P: dict, pr: dict) -> dict:
    n_cls = len(set(P["cls"]))
    df = C.tag_cells(C.long_rows(P), P)
    r = C.pipeline(df, n_cls, seed=0, keep_pred=True)
    R = r.pop("pred")
    Dm = r["dmse"]
    lines = {c: {"lo": pr["ml"]["lines"][c]["lo"], "hi": pr["ml"]["lines"][c]["hi"]} for c in C.CELLS}
    wz = np.load(C.OUT / "premise_ml_worlds.npz")
    p = {c: pvals(Dm[c], {k: wz[k][:, j] for k in wz.files}) for j, c in enumerate(C.CELLS)}
    verdicts = C.verdict_ml(Dm, lines)
    # calibration by bin (IS)
    Ri = R[R["cell"] == "IS"]
    A = Ri["S"].abs()
    cal = {}
    for b in range(4):
        m = (A >= C.EDGES[b]) & (A < C.EDGES[b + 1])
        sg = np.sign(Ri["S"][m])
        cal[C.BIN_NAMES[b]] = {"n": int(m.sum()), "mean_signed_y": float((sg * Ri["y"][m]).mean()), "mean_signed_pb": float((sg * Ri["pb"][m]).mean()),
                               "mean_signed_pl": float((sg * Ri["pl"][m]).mean())}
    mse = {c: {"best": float(((R["y"] - R["pb"]) ** 2)[R["cell"] == c].mean()), "linear": float(((R["y"] - R["pl"]) ** 2)[R["cell"] == c].mean()),
               "zero": float((R["y"] ** 2)[R["cell"] == c].mean())} for c in ("IS", "HO")}
    # weekly loss-difference diagnostic (bare; never the rule)
    dd = ((R["y"] - R["pb"]) ** 2 - (R["y"] - R["pl"]) ** 2)[R["cell"] == "IS"].groupby(Ri["d"]).mean().to_numpy()
    from ai_trader.research.v11vt import common as VT

    bare_t = VT.nw_t(dd, 13)
    # MLP seed spread and permutation importance inside the last IS origin's training folds
    purge = pd.Timedelta(weeks=C.PURGE_W)
    o = pd.Timestamp("2026-01-01")
    tr = df[(df["e"] < o - purge).to_numpy()]
    s = tr["d"].max() - pd.Timedelta(days=3 * 365)
    itr = tr[(tr["e"] < s - purge).to_numpy()]
    iva = tr[(tr["d"] >= s).to_numpy()]
    from sklearn.neural_network import MLPRegressor

    Xtr, Xva = C._design(itr, n_cls), C._design(iva, n_cls)
    seed_mse = []
    for sd in range(5):
        m = MLPRegressor(hidden_layer_sizes=(8,), alpha=1e-3, solver="lbfgs", max_iter=200, random_state=sd).fit(Xtr, itr["y"].to_numpy())
        seed_mse.append(float(np.mean((iva["y"].to_numpy() - m.predict(Xva)) ** 2)))
    import lightgbm as lgb

    cols = list(C.ML_FEATS) + ["cls"]
    mdl = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.03, max_depth=3, num_leaves=7, min_child_samples=500, reg_lambda=1.0,
                            monotone_constraints=[1, 0, 0, 0, 0, 0, 0], n_jobs=1, random_state=0, verbose=-1)
    mdl.fit(itr[cols], itr["y"].to_numpy(), categorical_feature=["cls"])
    base = float(np.mean((iva["y"].to_numpy() - mdl.predict(iva[cols])) ** 2))
    rng = np.random.default_rng(C.SEED + 3)
    imp = {}
    for f in cols:
        X2 = iva[cols].copy()
        X2[f] = X2[f].to_numpy()[rng.permutation(len(X2))]
        if f == "cls":
            X2[f] = X2[f].astype(iva["cls"].dtype)
        imp[f] = float(np.mean((iva["y"].to_numpy() - mdl.predict(X2)) ** 2)) - base
    R.to_parquet(C.guard(C.OUT / "ml_pred.parquet"))
    return {"dmse": Dm, "lines": lines, "p": p, "verdicts": verdicts, "choice": r["choice"], "calibration_IS": cal, "mse": mse,
            "bare_weekly_nw_t": bare_t, "mlp_seed_mse_2026_inner": seed_mse, "perm_importance_2026_inner": imp,
            "vif": pr["build"]["vif_speeds_IS"]["vif"]}


def holm(ps: dict) -> dict:
    ks = sorted(ps, key=ps.get)
    m = len(ks)
    out, run = {}, 0.0
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


def main() -> dict:
    t0 = time.time()
    pr = gate()
    P = C.load_panel()
    cv = curve(P, pr)
    C.log("curve D", cv["D"], cv["verdicts"])
    ml = respml(P, pr)
    C.log("respml dMSE", ml["dmse"], ml["verdicts"])
    res = {"version": C.VERSION, "curve": cv, "respml": ml,
           "holm_IS": holm({"MEC-V11-RESPCURVE": cv["p"]["IS"]["p_lo"], "OSA-V11-RESPML": ml["p"]["IS"]["p_lo"]}),
           "elapsed_s": round(time.time() - t0)}
    C.save("res.json", res)
    C.log("done", res["holm_IS"], res["elapsed_s"])
    return res


if __name__ == "__main__":
    main()
