"""D-TFM-P: the TFMRV premise (descriptive; run before registration; never computes the transformer's loss on real outcomes).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name tfmrv --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.tfmrv.premise

Parts:
  A  pins (by1h manifest, frozen functions, TFMRV code) and the panel (SIGHAR's frozen builders on by1h-new coins).
  B  RB-1: the panel's per-coin HAR print and house sigma equal SIGHAR's design.parquet on every design row; SIGHAR's stored
     primary (OSA-HAR1D-BYNEW IS / HO rel and zbar) reproduced from the panel's rv24; SIGHAR's per-coin HAR QLIKE on one
     origin printed.
  C  coverage: young-coin origins per month (age < 365 days, a complete 30-day window, a next-day row), pool coins per
     Monday, training windows per month; the first month where the frozen panel HAR can be fitted.
  D  cost: one transformer seed trained on the largest in-sample training set (2026-06), predictions made but NOT scored;
     LightGBM / ridge fit times; peak RSS.
  E  PS-1(d) on in-sample rows only (the panel HAR's real losses are used inside null worlds; disclosed, MACROPC's precedent):
     E1 equal-accuracy worlds: two panel HARs fitted on random halves of the coins (exchangeable by construction) on the
        young-coin rows; the DM t's distribution, the nominal +-1.645 rule's and the coin sign-flip rule's size;
     E2 the ideation's rule: a no-signal challenger (the panel HAR forecast of another random young coin on the same day:
        what a permuted-feature model can at best learn) vs the panel HAR; the q95 of its DM t, and how often an
        equal-accuracy world (E1) clears it;
     E3 IP-1 power on planted challengers ln f = ln f_HAR + w ln(RV / f_HAR) + 0.3 xi, xi iid N(0, 1) per row (an oracle pull
        of weight w plus forecast noise of fixed size, so the gain moves with w while the per-row noise does not; a first
        version with noise scaling with w made the DM t invariant to w and was replaced before registration), w in
        {0.05, 0.10, 0.15, 0.20, 0.30}, on the in-sample design and on half-year (holdout-sized) designs.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import polars as pl

from ai_trader.research.tfmrv import common as C
from ai_trader.research.tfmrv import data as D
from ai_trader.research.tfmrv import models as M
from ai_trader.research.tfmrv import stats as S

R1, BF, R2, R3 = 200, 200, 100, 60        # E1 worlds (sign-flip draws on the first 100), E2 permutations, E3 planted draws
W_GRID = (0.05, 0.10, 0.15, 0.20, 0.30)     # E3 planted oracle-pull weights (noise sd SIG3 fixed)
SIG3 = 0.3


def month_of(t_ms: np.ndarray) -> np.ndarray:
    return np.asarray(t_ms, dtype=np.int64).astype("datetime64[ms]").astype("datetime64[M]").astype(str)


def rss_mb() -> float:
    import psutil

    p = psutil.Process()
    try:
        return p.memory_info().peak_wset / 2**20
    except AttributeError:
        return p.memory_info().rss / 2**20


def eval_rows(Dn, months) -> np.ndarray:
    """Young-coin window-end rows whose origin t falls in one of the given months (no outcome used)."""
    e = Dn.target_rows()
    age_t = Dn.age[e + 1]
    mo = month_of(Dn.t_origin[e])
    want = np.array([m.strftime("%Y-%m") for m in months])
    keep = (age_t < C.AGE_DAYS) & np.isin(mo, want) & (Dn.t_origin[e] < C.ms(C.END))
    return e[keep]


def main() -> dict:
    from ai_trader.research.sighar.common import by1h_manifest
    from ai_trader.research.sighar import stats as SS

    out: dict = {"version": C.VERSION, "checks": {}}
    t0 = time.perf_counter()
    # ------------------------------------------------------------------ A
    out["pins"] = {"by1h_combined": by1h_manifest()["combined"], "functions": C.fn_pins(), "code": C.code_pins()}
    import importlib.util as U
    out["libraries"] = {m: bool(U.find_spec(m)) for m in ("torch", "lightgbm", "sklearn", "statsmodels", "tensorflow", "jax")}
    import torch
    out["libraries"]["torch_version"] = torch.__version__
    out["checks"]["torch_available"] = out["libraries"]["torch"]
    panel, qa = D.build_panel()
    out["pins"]["panel_sha256"] = D.save_panel(panel)
    out["panel"] = {"rows": panel.height, "coins": panel["symbol"].n_unique(), "coins_with_rows": sum(1 for q in qa if q["days"]),
                    "rv_days": int(panel["rv"].is_not_null().sum()), "origins": int(panel["rv24"].is_not_null().sum())}
    C.log("panel", out["panel"], f"{time.perf_counter() - t0:.0f}s")
    out["checks"]["panel_built"] = panel.height > 100_000
    # ------------------------------------------------------------------ B  RB-1
    des = pl.read_parquet(D.DESIGN).filter(pl.col("grp") == "new").select("symbol", "ts", "sigma_1h", "har_var", "age_days")
    j = des.join(panel.select("symbol", pl.col("day").alias("ts"), pl.col("sigma_1h").alias("s2"), pl.col("har_var").alias("h2"), "age"),
                 on=["symbol", "ts"], how="left")
    eq_s = bool(np.array_equal(j["sigma_1h"].to_numpy(), j["s2"].to_numpy()))
    eq_h = bool(np.array_equal(j["har_var"].fill_null(-1.0).to_numpy(), j["h2"].fill_null(-1.0).to_numpy()))
    eq_age = float(np.nanmax(np.abs(j["age_days"].to_numpy() - j["age"].to_numpy())))
    out["rb1"] = {"design_rows": des.height, "sigma_equal": eq_s, "har_equal": eq_h, "age_max_abs_diff_days": eq_age}
    x = panel.filter(pl.col("har_var").is_not_null() & pl.col("rv24").is_not_null() & pl.col("sigma_1h").is_not_null())
    x = x.join(des.select("symbol", pl.col("ts").alias("day")), on=["symbol", "day"], how="semi")
    stored = json.loads((C.ROOT / "data" / "research" / "sighar" / "res.json").read_text(encoding="utf-8"))["primary"]
    rep = {}
    for sg, (lo, hi) in {"IS": (C.ms(C.FILE_START), C.ms(C.CUT)), "HO": (C.ms(C.CUT), C.ms(C.END))}.items():
        xs = x.filter((pl.col("day") >= lo) & (pl.col("day") < hi))
        r = SS.seg_eval(xs["day"].to_numpy(), xs["rv24"].to_numpy(), xs["har_var"].to_numpy(), 1.33 * 24 * xs["sigma_1h"].to_numpy() ** 2)
        rep[sg] = {"rel": r["rel"], "zbar": r["zbar"], "n": r["n"], "stored_rel": stored[sg]["rel"], "stored_zbar": stored[sg]["zbar"],
                   "stored_n": stored[sg]["n"]}
    one = x.filter(pl.col("day") == C.ms(C.CUT) - 30 * C.DAY)          # 2026-06-01
    rep["one_origin"] = {"ts": "2026-06-01", "coins": one.height,
                         "ql_har_mean": float(np.mean(SS.ql(one["rv24"].to_numpy(), one["har_var"].to_numpy()))) if one.height else None}
    out["rb1"]["sighar_primary"] = rep
    out["checks"]["rb1_design_equal"] = eq_s and eq_h and eq_age < 1e-6
    out["checks"]["rb1_sighar_primary"] = all(abs(rep[s]["rel"] - rep[s]["stored_rel"]) < 1e-9 and rep[s]["n"] == rep[s]["stored_n"] for s in ("IS", "HO"))
    C.log("rb1", out["rb1"])
    del des, j, x
    # ------------------------------------------------------------------ C  coverage
    Dn = D.Dense(panel)
    F = M.mondays(C.ms(C.FILE_START), C.ms(C.END))
    ph = M.PanelHAR(Dn, F)
    fit = ph.fits()
    pool_coins = (ph.hist >= C.POOL_MIN_DAYS).sum(axis=1)
    pool_rows = np.array([ph.S[k][ph.hist[k] >= C.POOL_MIN_DAYS][:, 0, 0].sum() for k in range(len(F))])
    first_fit = int(F[np.flatnonzero(np.isfinite(fit["b"][:, 0]))[0]])
    months_all = C.month_starts(C.FILE_START, C.END)
    first_month = next(m for m in months_all if C.ms(m) >= first_fit)
    IS_M = [m for m in months_all if first_month <= m < C.CUT]
    HO_M = [m for m in months_all if m >= C.CUT]
    tr_all = Dn.target_rows()
    tr_all = tr_all[np.isfinite(Dn.lrv[tr_all + 1])]
    cov = []
    for m in months_all:
        er = eval_rows(Dn, [m])
        fh = ph.forecast(er, fit) if len(er) else np.zeros(0)
        ntr = int(np.sum(Dn.day[tr_all] + 2 * C.DAY <= C.ms(m)))
        cov.append({"month": m.strftime("%Y-%m"), "young_rows": int(len(er)), "young_coins": int(len(np.unique(Dn.coin[er]))) if len(er) else 0,
                    "days": int(len(np.unique(Dn.t_origin[er]))) if len(er) else 0, "har_finite": int(np.isfinite(fh).sum()), "train_windows": ntr})
    out["coverage"] = {"months": cov, "first_fit_monday": str(np.datetime64(first_fit, "ms")), "first_month": first_month.strftime("%Y-%m"),
                       "IS_months": [m.strftime("%Y-%m") for m in IS_M], "HO_months": [m.strftime("%Y-%m") for m in HO_M],
                       "pool_coins_by_monday": {str(np.datetime64(int(F[k]), "ms"))[:10]: int(pool_coins[k]) for k in range(0, len(F), 4)},
                       "pool_rows_last": float(pool_rows[-1])}
    er_is = eval_rows(Dn, IS_M)
    er_ho = eval_rows(Dn, HO_M)
    fh_is = ph.forecast(er_is, fit)
    fh_ho = ph.forecast(er_ho, fit)
    er_is, fh_is = er_is[np.isfinite(fh_is)], fh_is[np.isfinite(fh_is)]
    out["coverage"]["IS"] = {"rows": int(len(er_is)), "coins": int(len(np.unique(Dn.coin[er_is]))), "days": int(len(np.unique(Dn.t_origin[er_is])))}
    out["coverage"]["HO"] = {"rows": int(np.isfinite(fh_ho).sum()), "coins": int(len(np.unique(Dn.coin[er_ho]))), "days": int(len(np.unique(Dn.t_origin[er_ho])))}
    out["checks"]["coverage_IS"] = out["coverage"]["IS"]["coins"] >= 10 and out["coverage"]["IS"]["days"] >= 60
    out["checks"]["coverage_HO"] = out["coverage"]["HO"]["coins"] >= 10 and out["coverage"]["HO"]["days"] >= 60
    out["har_fit_last_IS"] = {"b": fit["b"][np.searchsorted(F, C.ms(C.CUT)) - 1], "s2": fit["s2"][np.searchsorted(F, C.ms(C.CUT)) - 1]}
    C.log("coverage", out["coverage"]["IS"], out["coverage"]["HO"], out["coverage"]["first_month"])
    # ------------------------------------------------------------------ D  cost (no scoring)
    mlast = IS_M[-1]
    rows_tr = tr_all[Dn.day[tr_all] + 2 * C.DAY <= C.ms(mlast)]
    er_last = eval_rows(Dn, [mlast])
    model, info = M.train_tfm(Dn, rows_tr, C.SEEDS[0])
    tp = time.perf_counter()
    fpred, _, _ = M.predict_tfm(model, Dn, er_last)
    info["predict_sec"] = time.perf_counter() - tp
    info["pred_finite"] = bool(np.isfinite(fpred).all())
    _, info_p = M.train_tfm(Dn, rows_tr, C.SEEDS[0], permute=True)
    Xh = ph.Xh
    rt = rows_tr[np.isfinite(Xh[rows_tr]).all(axis=1)]
    tl = time.perf_counter()
    M.fit_lgbm(Dn, Xh, rt, er_last[np.isfinite(Xh[er_last]).all(axis=1)], C.SEED)
    t_lgb = time.perf_counter() - tl
    n_fits = (len(IS_M) + len(HO_M)) * len(C.SEEDS)
    out["cost"] = {"tfm_one_fit": info, "tfm_permuted_fit_sec": info_p["sec"], "lgbm_fit_sec": t_lgb, "train_windows_available": int(len(rows_tr)),
                   "n_fits_run": n_fits, "est_run_min": n_fits * (info["sec"] + info["predict_sec"]) / 60 + (len(IS_M) + len(HO_M)) * t_lgb / 60,
                   "peak_rss_mb": rss_mb()}
    out["checks"]["ram_under_1100mb"] = out["cost"]["peak_rss_mb"] < 1100
    out["checks"]["run_under_60min"] = out["cost"]["est_run_min"] < 60
    C.log("cost", out["cost"])
    del model
    # ------------------------------------------------------------------ E  PS-1(d), in-sample rows only
    rv = Dn.rv24[er_is + 1]
    ok = np.isfinite(rv) & (rv > 0)
    er_is, fh_is, rv = er_is[ok], fh_is[ok], rv[ok]
    t_is, c_is = Dn.t_origin[er_is], Dn.coin[er_is]
    designs = {"IS": np.ones(len(er_is), bool),
               "H1_2025H2": (t_is >= C.ms(C.month_starts(C.FILE_START, C.END)[7])) & (t_is < C.ms(C.month_starts(C.FILE_START, C.END)[13])),
               "H2_2026H1": t_is >= C.ms(C.month_starts(C.FILE_START, C.END)[13])}
    out["designs"] = {k: {"rows": int(v.sum()), "days": int(len(np.unique(t_is[v])))} for k, v in designs.items()}
    rng = np.random.default_rng(C.SEED)
    ncoin = len(Dn.syms)
    e1 = {k: {"t": [], "flip_hi": [], "flip_lo": []} for k in designs}
    for r in range(R1):
        half = rng.random(ncoin) < 0.5
        fa = ph.forecast(er_is, ph.fits(half))
        fb = ph.forecast(er_is, ph.fits(~half))
        okk = np.isfinite(fa) & np.isfinite(fb)
        d = np.where(okk, S.ql(rv, np.where(okk, fa, 1.0)) - S.ql(rv, np.where(okk, fb, 1.0)), np.nan)
        for k, msk in designs.items():
            mm = msk & okk
            t = S.dm(t_is[mm], c_is[mm], d[mm])["t"]
            fl = S.signflip(t_is[mm], c_is[mm], d[mm], BF, seed=C.SEED + r) if r < min(100, R1) else None
            e1[k]["t"].append(t)
            if fl is not None:
                e1[k]["flip_hi"].append(float(np.quantile(fl, 0.95)))
                e1[k]["flip_lo"].append(float(np.quantile(fl, 0.05)))
        if r % 50 == 0:
            C.log(f"E1 {r}/{R1}")
    E1 = {}
    for k, v in e1.items():
        t = np.asarray(v["t"])
        t100 = t[:len(v["flip_hi"])]
        hi_f, lo_f = np.asarray(v["flip_hi"]), np.asarray(v["flip_lo"])
        E1[k] = {"n": int(len(t)), "mean": float(np.nanmean(t)), "sd": float(np.nanstd(t)), "q05": float(np.nanquantile(t, 0.05)),
                 "q95": float(np.nanquantile(t, 0.95)), "q025": float(np.nanquantile(t, 0.025)), "q975": float(np.nanquantile(t, 0.975)),
                 "nominal_pass_rate": float(np.mean(t > 1.645)), "nominal_contra_rate": float(np.mean(t < -1.645)),
                 "flip_pass_rate": float(np.mean(t100 > hi_f)), "flip_contra_rate": float(np.mean(t100 < lo_f)),
                 "flip_hi_median": float(np.median(hi_f)), "flip_lo_median": float(np.median(lo_f))}
    out["E1_equal_accuracy"] = E1
    C.log("E1", E1)
    # E2: the ideation's rule (DM above the permuted-feature null's q95)
    t2 = []
    order = np.argsort(t_is, kind="stable")
    _, first = np.unique(t_is[order], return_index=True)
    groups = np.split(order, first[1:])
    for r in range(R2):
        fp = np.empty(len(er_is))
        for ix in groups:
            fp[ix] = fh_is[rng.permutation(ix)]
        d = S.ql(rv, fh_is) - S.ql(rv, fp)
        t2.append(S.dm(t_is, c_is, d)["t"])
    t2 = np.asarray(t2)
    q95_perm = float(np.quantile(t2, 0.95))
    out["E2_ideation_rule"] = {"perm_t_mean": float(t2.mean()), "perm_t_q05": float(np.quantile(t2, 0.05)), "perm_t_q95": q95_perm,
                               "false_pass_rate_on_E1": float(np.mean(np.asarray(e1["IS"]["t"]) > q95_perm))}
    C.log("E2", out["E2_ideation_rule"])
    # registered fixed lines per design (equal-accuracy quantiles; HO uses the wider of the two half-year designs)
    lines = {"IS": (E1["IS"]["q95"], E1["IS"]["q05"]),
             "HO": (max(E1["H1_2025H2"]["q95"], E1["H2_2026H1"]["q95"]), min(E1["H1_2025H2"]["q05"], E1["H2_2026H1"]["q05"]))}
    out["lines_fixed"] = {k: list(v) for k, v in lines.items()}
    # registered rule's size on E1 (hi = max(flip q95, fixed q95))
    size = {}
    for k in designs:
        lk = lines["IS"] if k == "IS" else lines["HO"]
        t100 = np.asarray(e1[k]["t"][:len(e1[k]["flip_hi"])])
        hi = np.maximum(np.asarray(e1[k]["flip_hi"]), lk[0])
        lo = np.minimum(np.asarray(e1[k]["flip_lo"]), lk[1])
        size[k] = {"pass": float(np.mean(t100 > hi)), "contra": float(np.mean(t100 < lo))}
    out["registered_rule_size_E1"] = size
    out["checks"]["registered_size_le_0.07"] = all(v["pass"] <= 0.07 and v["contra"] <= 0.07 for v in size.values())
    # E3 power (planted noisy-oracle challengers)
    res_l = np.log(rv / fh_is)
    eta_pool = {}
    for c in np.unique(c_is):
        eta_pool[c] = np.flatnonzero(c_is == c)
    pw = {}
    for w in W_GRID:
        pw[str(w)] = {k: {"pass": [], "rel": [], "t": []} for k in designs}
        for r in range(R3):
            xi = rng.standard_normal(len(rv))
            fc = np.exp(np.log(fh_is) + w * res_l + SIG3 * xi)
            d = S.ql(rv, fh_is) - S.ql(rv, fc)
            for k, msk in designs.items():
                lk = lines["IS"] if k == "IS" else lines["HO"]
                rr = S.dm(t_is[msk], c_is[msk], d[msk])
                fl = S.signflip(t_is[msk], c_is[msk], d[msk], 100, seed=C.SEED + 1000 + r) if r < min(30, R3) else None
                hi = max(float(np.quantile(fl, 0.95)), lk[0]) if fl is not None else None
                if hi is not None:
                    pw[str(w)][k]["pass"].append(rr["t"] > hi)
                pw[str(w)][k]["t"].append(rr["t"])
                pw[str(w)][k]["rel"].append(float(S.ql(rv[msk], fc[msk]).mean() / S.ql(rv[msk], fh_is[msk]).mean() - 1))
        C.log("E3", w)
    out["E3_power"] = {w: {k: {"power": float(np.mean(v["pass"])), "rel_mean": float(np.mean(v["rel"])), "t_mean": float(np.mean(v["t"]))}
                           for k, v in dd.items()} for w, dd in pw.items()}
    hop = [min(out["E3_power"][w]["H1_2025H2"]["power"], out["E3_power"][w]["H2_2026H1"]["power"]) for w in out["E3_power"]]
    gains = {w: -out["E3_power"][w]["IS"]["rel_mean"] for w in out["E3_power"]}
    w5 = min(gains, key=lambda w: abs(gains[w] - 0.05))              # the weight whose in-sample gain is closest to 5 % QLIKE
    hp = dict(zip(out["E3_power"], hop))
    out["ip1"] = {"ho_power_by_w": hp, "is_gain_by_w": gains, "w_at_5pct": w5, "ho_power_at_5pct": hp[w5], "later_read_needed": bool(hp[w5] < 0.5)}
    C.log("E3", out["E3_power"])
    out["checks"]["nulls_computed"] = True
    out["all_pass"] = all(out["checks"].values())
    out["elapsed_min"] = (time.perf_counter() - t0) / 60
    out["peak_rss_mb_end"] = rss_mb()
    C.save("premise.json", out)
    C.log("checks", out["checks"], "all_pass", out["all_pass"])
    return out


if __name__ == "__main__":
    main()
    sys.exit(0)
