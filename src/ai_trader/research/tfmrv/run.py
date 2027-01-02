"""TFMRV registered statistics (frozen at the premise commit; refuses before the premise passed: RB-1).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name tfmrv --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.tfmrv.run

OSA-TFM-YOUNG. Monthly walk-forward origins (the premise's first feasible month .. 2026-06 in sample; 2026-07 .. 12-18 holdout).
Rows: by1h-new coins younger than 365 days at the origin t (SIGHAR's split) with a complete 30-day window and a next-day row;
target rv24(t). Base: the panel HAR (models.PanelHAR, weekly refits, OSA-PANELHAR-L's statement); challenger: the 5-seed
transformer ensemble (models.train_tfm at each month start, purged). d = QL_HAR - QL_TFM per row (positive = transformer
better); day means; DM t with NW lag 7; lines hi = max(coin sign-flip q95, premise equal-accuracy q95), lo = min(q05s) per
segment (stats.compare; B = 2,000). Segment verdict: supports iff t > hi, contradicts iff t < lo. H1 (reported): IS supports
and the holdout mean difference has the same (positive) sign.

Arms (own labels, no verdict weight): each seed alone; LightGBM on HAR inputs + age; ridge; per-coin HAR (SIGHAR's print,
rows where printed); the corrected house 1.33 x 24 sigma_1h^2 (each vs the panel HAR, and the transformer vs each);
the ideation's no-signal transformer (permuted training pairs, seed 1) vs the panel HAR; young coins 30-180 vs 180-365 days.
Assumption checks: ADF + KPSS and Ljung-Box (lags 7, 14) on the IS day-mean loss differences; PIT of the Gaussian heads (the
5-seed mixture CDF; KS vs uniform, 80 % / 90 % central coverage); VIF of the HAR inputs on the last in-sample pool; seed
variance (sd of the per-seed t and rel). Training cost: seconds per fit, total CPU minutes, parameters, peak RSS.
"""

from __future__ import annotations

import sys
import time

import numpy as np
import polars as pl

from ai_trader.research.tfmrv import common as C
from ai_trader.research.tfmrv import data as D
from ai_trader.research.tfmrv import models as M
from ai_trader.research.tfmrv import stats as S

B_FLIP = 2000


def rss_mb() -> float:
    import psutil

    p = psutil.Process()
    try:
        return p.memory_info().peak_wset / 2**20
    except AttributeError:
        return p.memory_info().rss / 2**20


def month_of(t_ms: np.ndarray) -> np.ndarray:
    return np.asarray(t_ms, dtype=np.int64).astype("datetime64[ms]").astype("datetime64[M]").astype(str)


def build_forecasts(pr: dict) -> pl.DataFrame:
    from datetime import UTC, datetime

    panel = D.load_panel()
    Dn = D.Dense(panel)
    F = M.mondays(C.ms(C.FILE_START), C.ms(C.END))
    ph = M.PanelHAR(Dn, F)
    fit = ph.fits()
    Xh = ph.Xh
    months = [datetime.strptime(m, "%Y-%m").replace(tzinfo=UTC) for m in pr["coverage"]["IS_months"] + pr["coverage"]["HO_months"]]
    e_all = Dn.target_rows()
    tr_all = e_all[np.isfinite(Dn.lrv[e_all + 1])]
    mo_all = month_of(Dn.t_origin[e_all])
    parts, cost = [], []
    for m in months:
        ms_ = C.ms(m)
        er = e_all[(mo_all == m.strftime("%Y-%m")) & (Dn.age[e_all + 1] < C.AGE_DAYS) & (Dn.t_origin[e_all] < C.ms(C.END))]
        fh = ph.forecast(er, fit)
        er = er[np.isfinite(fh)]
        fh = fh[np.isfinite(fh)]
        rows_tr = tr_all[Dn.day[tr_all] + 2 * C.DAY <= ms_]
        rec = {"month": m.strftime("%Y-%m"), "n_eval": int(len(er)), "n_train_avail": int(len(rows_tr)), "fits": []}
        cols = {"t": Dn.t_origin[er], "coin": Dn.coin[er], "rv": Dn.rv24[er + 1], "age": Dn.age[er + 1], "f_har": fh,
                "f_coinhar": Dn.har_var[er + 1], "f_house": 1.33 * 24.0 * Dn.sigma_1h[er + 1] ** 2}
        fs, means, sds = [], [], []
        for k, sd in enumerate(C.SEEDS):
            model, info = M.train_tfm(Dn, rows_tr, sd)
            f, mu, sg = M.predict_tfm(model, Dn, er)
            fs.append(f)
            means.append(mu)
            sds.append(sg)
            cols[f"f_tfm{k}"] = f
            rec["fits"].append({"seed": sd, "sec": info["sec"], "n_train": info["n_train"], "loss_last": info["loss_by_epoch"][-1], "params": info["params"]})
            del model
        cols["f_tfm"] = np.mean(fs, axis=0)
        # PIT of the 5-seed Gaussian mixture at the realised ln rv
        from scipy.stats import norm
        with np.errstate(divide="ignore", invalid="ignore"):
            lr = np.log(cols["rv"])
        cols["pit"] = np.mean([norm.cdf((lr - mu) / sg) for mu, sg in zip(means, sds)], axis=0)
        tp = time.perf_counter()
        mp, _ = M.train_tfm(Dn, rows_tr, C.SEEDS[0], permute=True)
        cols["f_tfm_perm"] = M.predict_tfm(mp, Dn, er)[0]
        rec["perm_sec"] = time.perf_counter() - tp
        rt = rows_tr[np.isfinite(Xh[rows_tr]).all(axis=1)]
        tl = time.perf_counter()
        cols["f_lgbm"] = M.fit_lgbm(Dn, Xh, rt, er, C.SEED)
        rec["lgbm_sec"] = time.perf_counter() - tl
        cols["f_ridge"] = M.fit_ridge(Dn, Xh, rt, er)
        parts.append(pl.DataFrame(cols))
        cost.append(rec)
        C.log(rec["month"], rec["n_eval"], rec["n_train_avail"], f"{sum(f['sec'] for f in rec['fits']):.0f}s", f"rss {rss_mb():.0f}MB")
    df = pl.concat(parts).with_columns(pl.Series("symbol", [Dn.syms[i] for i in np.concatenate([p["coin"].to_numpy() for p in parts])]))
    vif = vif_last_pool(Dn, ph, fit)
    return df, cost, vif


def vif_last_pool(Dn, ph, fit) -> dict:
    """VIF of the three log-HAR inputs on the pool's fit rows at the last in-sample Monday."""
    k = int(np.searchsorted(ph.F, C.ms(C.CUT)) - 1)
    pool = np.flatnonzero(ph.hist[k] >= C.POOL_MIN_DAYS)
    e = np.arange(Dn.n - 1)
    ok = np.isfinite(ph.Xh[e]).all(axis=1) & Dn.has_next[e] & np.isin(Dn.coin[e], pool) & (Dn.day[e] + 2 * C.DAY <= ph.F[k])
    X = ph.Xh[e[ok]]
    out = {}
    for j in range(3):
        y = X[:, j]
        Z = np.column_stack([np.ones(len(y)), np.delete(X, j, axis=1)])
        b, *_ = np.linalg.lstsq(Z, y, rcond=None)
        r2 = 1 - np.var(y - Z @ b) / np.var(y)
        out[("ln_rv_d", "ln_rv_w", "ln_rv_m")[j]] = float(1 / (1 - r2))
    out["rows"] = int(ok.sum())
    return out


def checks_on_d(t_ms, d_row) -> dict:
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.stattools import adfuller, kpss

    u, inv, cnt = S.day_index(t_ms)
    dd = np.bincount(inv, weights=d_row, minlength=len(u)) / cnt
    out = {"days": int(len(dd)), "skew": float(((dd - dd.mean()) ** 3).mean() / dd.std() ** 3), "kurt": float(((dd - dd.mean()) ** 4).mean() / dd.var() ** 2)}
    out["adf_p"] = float(adfuller(dd, autolag="AIC")[1])
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out["kpss_p"] = float(kpss(dd, regression="c", nlags="auto")[1])
    lb = acorr_ljungbox(dd, lags=[7, 14], return_df=True)
    out["ljung_box_p"] = {int(k): float(v) for k, v in zip(lb.index, lb["lb_pvalue"])}
    return out


def pit_check(p: np.ndarray) -> dict:
    from scipy.stats import kstest

    p = p[np.isfinite(p)]
    return {"n": int(len(p)), "ks_stat": float(kstest(p, "uniform").statistic), "ks_p": float(kstest(p, "uniform").pvalue),
            "cover80": float(np.mean((p > 0.1) & (p < 0.9))), "cover90": float(np.mean((p > 0.05) & (p < 0.95))),
            "below_05": float(np.mean(p < 0.05)), "above_95": float(np.mean(p > 0.95)), "mean": float(p.mean())}


def main() -> dict:
    pr = C.gate()
    if C.sha_file(C.OUT / D.PANEL) != pr["pins"]["panel_sha256"]:
        raise SystemExit("TFMRV: panel.parquet changed since the premise (RB-1)")
    t0 = time.perf_counter()
    df, cost, vif = build_forecasts(pr)
    C.guard(C.OUT / "forecasts.parquet")
    df.select([pl.col(c).cast(pl.Float32) if c.startswith("f_") or c in ("rv", "age", "pit") else pl.col(c) for c in df.columns]).write_parquet(
        C.OUT / "forecasts.parquet", compression="zstd", compression_level=10)
    lines = {k: tuple(v) for k, v in pr["lines_fixed"].items()}
    seg = {"IS": df["t"].to_numpy() < C.ms(C.CUT), "HO": df["t"].to_numpy() >= C.ms(C.CUT)}
    t = df["t"].to_numpy()
    coin = df["coin"].to_numpy()
    rv = df["rv"].to_numpy().astype(float)
    g = lambda c: df[c].to_numpy().astype(float)  # noqa: E731
    res: dict = {"version": C.VERSION, "rows": df.height}

    def cmp(base: str, chal: str, mask=None, lines_on=True) -> dict:
        out = {}
        for k, s in seg.items():
            mm = s if mask is None else s & mask
            out[k] = S.compare(t[mm], coin[mm], rv[mm], g(base)[mm], g(chal)[mm], B=B_FLIP, fixed_lines=lines[k] if lines_on else None)
        return out

    P = cmp("f_har", "f_tfm")
    res["primary"] = P
    res["verdict"] = {"llm_in_sample": P["IS"]["verdict"], "clean_holdout": P["HO"]["verdict"],
                      "h1_full": bool(P["IS"]["verdict"] == "supports" and P["HO"].get("dbar", -1) > 0)}
    C.log("primary", {k: (round(v["t"], 3), round(v["hi"], 3), round(v["lo"], 3), round(v["rel"], 4), v["verdict"]) for k, v in P.items()})
    seeds = {f"seed{k}": cmp("f_har", f"f_tfm{k}") for k in range(len(C.SEEDS))}
    res["seeds"] = seeds
    res["seed_variance"] = {k: {"t_sd": float(np.std([seeds[s][k]["t"] for s in seeds])), "rel_sd": float(np.std([seeds[s][k]["rel"] for s in seeds])),
                                "t_range": [float(min(seeds[s][k]["t"] for s in seeds)), float(max(seeds[s][k]["t"] for s in seeds))]} for k in seg}
    age = g("age")
    arms = {"lgbm_vs_har": cmp("f_har", "f_lgbm"), "ridge_vs_har": cmp("f_har", "f_ridge"),
            "coinhar_vs_har": cmp("f_har", "f_coinhar", mask=np.isfinite(g("f_coinhar"))),
            "house_vs_har": cmp("f_har", "f_house", mask=np.isfinite(g("f_house"))),
            "tfm_vs_coinhar": cmp("f_coinhar", "f_tfm", mask=np.isfinite(g("f_coinhar"))),
            "tfm_vs_house": cmp("f_house", "f_tfm", mask=np.isfinite(g("f_house"))),
            "tfm_vs_lgbm": cmp("f_lgbm", "f_tfm"),
            "tfm_perm_vs_har": cmp("f_har", "f_tfm_perm"),
            "tfm_vs_har_age_lt180": cmp("f_har", "f_tfm", mask=age < 180), "tfm_vs_har_age_180_365": cmp("f_har", "f_tfm", mask=age >= 180)}
    res["arms"] = arms
    d_is = S.ql(rv, g("f_har")) - S.ql(rv, g("f_tfm"))
    okd = S.valid(rv, g("f_har"), g("f_tfm"))
    res["assumptions"] = {"loss_diff_IS": checks_on_d(t[seg["IS"] & okd], d_is[seg["IS"] & okd]),
                          "loss_diff_HO": checks_on_d(t[seg["HO"] & okd], d_is[seg["HO"] & okd]),
                          "pit_IS": pit_check(g("pit")[seg["IS"]]), "pit_HO": pit_check(g("pit")[seg["HO"]]), "vif_har_inputs": vif}
    n_fits = sum(len(c["fits"]) for c in cost)
    tfm_sec = sum(f["sec"] for c in cost for f in c["fits"])
    res["training_cost"] = {"tfm_fits": n_fits, "tfm_train_sec_total": tfm_sec, "tfm_sec_per_fit_mean": tfm_sec / max(n_fits, 1),
                            "perm_sec_total": sum(c["perm_sec"] for c in cost), "lgbm_sec_total": sum(c["lgbm_sec"] for c in cost),
                            "params": cost[0]["fits"][0]["params"], "peak_rss_mb": rss_mb(), "run_min": (time.perf_counter() - t0) / 60,
                            "by_month": cost}
    fam = C.ledger_family(C.FAMILY["OSA-TFM-YOUNG"])
    nf, npg = C.n_trials(fam), C.n_trials("PROGRAM")
    p_is = P["IS"].get("p_flip")
    p_ho = P["HO"].get("p_flip")
    res["multiplicity"] = {"ledger_family": fam, "n_family": nf, "n_program": npg, "holm_IS": p_is, "holm_HO": p_ho,
                           "sidak_family_IS": C.sidak(p_is, nf), "sidak_program_IS": C.sidak(p_is, npg),
                           "sidak_family_HO": C.sidak(p_ho, nf), "sidak_program_HO": C.sidak(p_ho, npg)}
    C.save("res.json", res)
    C.log("done", res["verdict"], res["training_cost"]["run_min"])
    return res


if __name__ == "__main__":
    main()
    sys.exit(0)
