"""H-SCALE-1 (primary): cross-sectional log depth within 100 bp = a + b lnT + c lnRV, fit on Part A (November), tested on
Part B (December). Also the whole-window application fit used by H-SCALE-2 (with its symbol-bootstrap coefficient draws).

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name scale_s1 -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.scale.scale1
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.scale import common as C


def load_days(crypto_only: bool = True) -> pd.DataFrame:
    dp = pl.read_parquet(C.OUT / "day_panel.parquet")
    if crypto_only:
        dp = dp.filter(pl.col("crypto"))
    d = dp.to_pandas()
    d["day"] = pd.to_datetime(d["day"]).dt.date
    d["part"] = [C.part_of_day(x) for x in d["day"]]
    return d


def valid_days(d: pd.DataFrame, band: str = "100") -> pd.DataFrame:
    nd, yc = ("n_dv", "y_d") if band == "100" else ("n_dv25", "y25_d")
    m = (d["n_rows"] >= C.MIN_DAY_ROWS) & (d[nd] >= C.MIN_DAY_DEPTH) & d["RV_d"].notna() & (d["RV_d"] > 0) & (d["T_d"] > 0) & d[yc].notna()
    v = d[m].copy()
    v["y"] = v[yc]
    v["lnT"] = np.log(v["T_d"])
    v["lnRV"] = np.log(v["RV_d"])
    return v


def symbol_part(d: pd.DataFrame, part: str | None, band: str = "100", drop_dup: bool = False) -> pd.DataFrame:
    """Symbol-level medians over the part's valid days (>= MIN_PART_DAYS). part None = whole window."""
    v = valid_days(d, band)
    if part is not None:
        v = v[v["part"] == part]
    if drop_dup:
        v = v[~v["day"].between(C.DUP0, C.DUP1)]
    g = v.groupby("symbol").agg(y=("y", "median"), lnT=("lnT", "median"), lnRV=("lnRV", "median"), n_days=("y", "size"),
                                mid=("mid_med", "median"))
    return g[g["n_days"] >= C.MIN_PART_DAYS].reset_index()


def X_of(s: pd.DataFrame, extra: tuple[str, ...] = ()) -> np.ndarray:
    return np.column_stack([np.ones(len(s)), s["lnT"].to_numpy(), s["lnRV"].to_numpy(), *[s[e].to_numpy() for e in extra]])


def transfer(A: pd.DataFrame, B: pd.DataFrame, extra: tuple[str, ...] = ()) -> dict:
    fa = C.ols(A["y"].to_numpy(), X_of(A, extra))
    yhat = X_of(B, extra) @ fa["b"]
    r2 = C.oos_r2(B["y"].to_numpy(), yhat)
    s, se = C.calib_slope(B["y"].to_numpy(), yhat)
    return {"coef": fa["b"], "coef_se": fa["se"], "r2_A": fa["r2"], "resid_sd_A": fa["resid_sd"], "n_A": len(A), "n_B": len(B),
            "r2_B": r2, "slope": s, "slope_se": se, "rmse_B": float(np.sqrt(np.mean((B["y"].to_numpy() - yhat) ** 2))),
            "mean_err_B": float(np.mean(B["y"].to_numpy() - yhat))}


def bootstrap(A: pd.DataFrame, B: pd.DataFrame, reps: int = C.B_SYM, seed: int = C.SEED, extra: tuple[str, ...] = ()) -> dict:
    rng = np.random.default_rng(seed)
    ya, Xa = A["y"].to_numpy(), X_of(A, extra)
    yb, Xb = B["y"].to_numpy(), X_of(B, extra)
    r2s, ss, r2a = np.empty(reps), np.empty(reps), np.empty(reps)
    for i in range(reps):
        ia = rng.integers(len(ya), size=len(ya))
        ib = rng.integers(len(yb), size=len(yb))
        b = np.linalg.lstsq(Xa[ia], ya[ia], rcond=None)[0]
        ea = ya[ia] - Xa[ia] @ b
        r2a[i] = 1 - (ea @ ea) / (((ya[ia] - ya[ia].mean()) ** 2).sum())
        yh = Xb[ib] @ b
        r2s[i] = C.oos_r2(yb[ib], yh)
        Z = np.column_stack([np.ones(len(ib)), yh])
        ss[i] = np.linalg.lstsq(Z, yb[ib], rcond=None)[0][1]
    fail = (r2s < C.R2_MIN) | (ss < C.S_LO) | (ss > C.S_HI)
    return {"r2_B_ci90": [C.pct(r2s, 5), C.pct(r2s, 95)], "slope_ci90": [C.pct(ss, 5), C.pct(ss, 95)],
            "r2_A_ci90": [C.pct(r2a, 5), C.pct(r2a, 95)], "p_decisive": float(fail.mean()), "reps": reps}


def verdict(t: dict, bs: dict) -> str:
    lo_r2, hi_r2 = bs["r2_B_ci90"]
    lo_s, hi_s = bs["slope_ci90"]
    if t["r2_B"] >= C.R2_MIN and C.S_LO <= t["slope"] <= C.S_HI and lo_r2 >= C.R2_MIN and lo_s >= C.S_LO and hi_s <= C.S_HI:
        return "supports"
    if hi_r2 < C.R2_MIN or hi_s < C.S_LO or lo_s > C.S_HI:
        return "contradicts"
    return "inconclusive"


def gate_open(t: dict) -> bool:
    return bool(t["r2_B"] >= C.R2_MIN and C.S_LO <= t["slope"] <= C.S_HI)


def daily_panel(d: pd.DataFrame, coef: np.ndarray, band: str = "100") -> dict:
    """Robustness (v): per Part B day, cross-symbol OOS R2 and calibration slope with the frozen Part A coefficients;
    mean over days with Newey-West SE (lag 5)."""
    v = valid_days(d, band)
    v = v[v["part"] == "B"]
    r2, sl, dd = [], [], []
    for day, g in v.groupby("day"):
        if len(g) < 20:
            continue
        yh = X_of(g) @ coef
        r2.append(C.oos_r2(g["y"].to_numpy(), yh))
        sl.append(C.calib_slope(g["y"].to_numpy(), yh)[0])
        dd.append(str(day))
    return {"days": len(dd), "r2": C.nw_mean(np.array(r2), 5), "slope": C.nw_mean(np.array(sl), 5),
            "r2_min": float(np.min(r2)) if r2 else None, "slope_range": [float(np.min(sl)), float(np.max(sl))] if sl else None}


def application_fit(d: pd.DataFrame, reps: int = C.B_SYM, seed: int = C.SEED + 7) -> dict:
    """Whole-window fit (11-07 .. 12-27) used by H-SCALE-2, with symbol-bootstrap coefficient draws."""
    W = symbol_part(d, None)
    f = C.ols(W["y"].to_numpy(), X_of(W))
    rng = np.random.default_rng(seed)
    y, X = W["y"].to_numpy(), X_of(W)
    draws = np.empty((reps, 3))
    for i in range(reps):
        ii = rng.integers(len(y), size=len(y))
        draws[i] = np.linalg.lstsq(X[ii], y[ii], rcond=None)[0]
    return {"coef": f["b"], "coef_se": f["se"], "r2": f["r2"], "resid_sd": f["resid_sd"], "n": len(W), "draws": draws,
            "lnT_range": [float(W["lnT"].min()), float(W["lnT"].max())], "lnRV_range": [float(W["lnRV"].min()), float(W["lnRV"].max())]}


def run() -> dict:
    d = load_days()
    inst = pl.read_parquet(C.OUT / "instruments.parquet").to_pandas()[["symbol", "tick_size"]]
    A, B = symbol_part(d, "A"), symbol_part(d, "B")
    t = transfer(A, B)
    bs = bootstrap(A, B)
    v = verdict(t, bs)
    res = {"primary": {**t, "bootstrap": bs, "verdict": v, "gate_open": gate_open(t)}}
    # censored perps: present with valid turnover / RV days in a part but never >= 5 days of a 100 bp book
    allsym = set(d["symbol"])
    res["excluded_no_100bp_book"] = sorted(allsym - set(A["symbol"]) - set(B["symbol"]))
    # robustness
    rob = {}
    A2, B2 = symbol_part(d, "A", drop_dup=True), symbol_part(d, "B", drop_dup=True)
    rob["no_dup_window"] = transfer(A2, B2)
    both = sorted(set(A["symbol"]) & set(B["symbol"]))
    rob["both_parts_only"] = transfer(A[A["symbol"].isin(both)], B[B["symbol"].isin(both)])
    At, Bt = A.merge(inst, on="symbol"), B.merge(inst, on="symbol")
    At["ltick"] = np.log(At["tick_size"] / At["mid"])
    Bt["ltick"] = np.log(Bt["tick_size"] / Bt["mid"])
    rob["plus_ln_tick_over_price"] = transfer(At, Bt, ("ltick",))
    rob["reverse_B_to_A"] = transfer(B, A)
    rob["daily_panel_HAC"] = daily_panel(d, t["coef"])
    A25, B25 = symbol_part(d, "A", band="25"), symbol_part(d, "B", band="25")
    t25 = transfer(A25, B25)
    rob["D25_arm"] = {**t25, "bootstrap": bootstrap(A25, B25, reps=1000), "excluded": sorted(allsym - set(A25["symbol"]) - set(B25["symbol"]))}
    res["robustness"] = rob
    app = application_fit(d)
    res["application_fit"] = {k: v for k, v in app.items() if k != "draws"}
    np.save(C.guard(C.OUT / "s1_app_draws.npy"), app["draws"])
    A.to_parquet(C.guard(C.OUT / "s1_A.parquet"))
    B.to_parquet(C.guard(C.OUT / "s1_B.parquet"))
    C.save("s1_results.json", res)
    return res


if __name__ == "__main__":
    import json

    r = run()
    p = r["primary"]
    print(json.dumps(C.jsonable({k: p[k] for k in ("coef", "r2_A", "n_A", "n_B", "r2_B", "slope", "slope_se", "bootstrap", "verdict", "gate_open")})))
    print(json.dumps(C.jsonable({k: {kk: v.get(kk) for kk in ("r2_B", "slope", "n_A", "n_B", "r2")} for k, v in r["robustness"].items()})))
    print(json.dumps(C.jsonable(r["application_fit"])))
