"""H-SCALE-2 (gated) and D-SCALE-2d: capacity of the v1c crypto sleeve under impact models M1-M4.

Every OFFICIAL spec A trade of the six v1c coins pays an extra per-leg impact I at notional Q; the cost in R is booked on
the leg's UTC date and subtracted from the coin's BOOKX W column; the sleeve (clusters('v1P') CRYPTO: L_CRYPTO x c_CRYPTO)
and the books are rebuilt by the frozen bookx / bookv1 code. Light (~0.5 GB).

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name scale_s2 -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.scale.scale2
"""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.scale import common as C

LADDER = (1e4, 1e5, 2.5e5, 5e5, 1e6, 3e6, 1e7)
REGISTERED = (1e4, 1e5, 2.5e5, 5e5, 1e6)
Q_TEST = 1e6
GRID = np.logspace(4, 8, 41)
SEG = {"IS": ("2021-01-01", "2026-06-30"), "HO": ("2026-07-01", "2026-12-22")}
B_CAP = 1000
MEAN_BLOCK = 20.0
MARGIN_R = 0.26 * 0.5           # 50 % of PAYSCAN's 0.26 R trend margin
MEASURED_FROM = pd.Timestamp("2026-11-08")


# ====================================================================== inputs
def pit_inputs() -> pd.DataFrame:
    """Per coin and day d: sigma_d, lnT30_d, lnRV30_d from Bybit bars with day <= d - 1 (known at d 00:00)."""
    from ai_trader.research.scale.repro import bar_daily

    b = bar_daily(list(C.COINS6))
    out = []
    for s, g in b.groupby("symbol"):
        g = g.set_index("day").sort_index()
        idx = pd.date_range(g.index.min(), g.index.max(), freq="D")
        g = g.reindex(idx)
        lr = np.log(g["close"]).diff()
        r2 = (lr ** 2).to_numpy()
        var = np.full(len(r2), np.nan)
        v, n = np.nan, 0
        seen = []
        for i, x in enumerate(r2):
            if np.isfinite(x):
                n += 1
                if n <= 20:
                    seen.append(x)
                    if n == 20:
                        v = float(np.mean(seen))
                else:
                    v = 0.94 * v + 0.06 * x
            var[i] = v if n >= 20 else np.nan
        f = pd.DataFrame(index=idx)
        f["sigma_d"] = pd.Series(np.sqrt(var), index=idx).shift(1)
        f["lnT30"] = np.log(g["turnover"].where(g["turnover"] > 0)).rolling(30, min_periods=20).median().shift(1)
        f["lnRV30"] = np.log(g["RV_day"].where(g["RV_day"] > 0)).rolling(30, min_periods=20).median().shift(1)
        f["symbol"] = s
        out.append(f.reset_index(names="day"))
    return pd.concat(out, ignore_index=True)


def measured_depth() -> pd.DataFrame:
    """Measured D100 of the previous valid flow_1m day (SCALE-1 validity) for each coin and day >= 2026-11-08."""
    d = pl.read_parquet(C.OUT / "day_panel.parquet").filter(pl.col("symbol").is_in(list(C.COINS6))).to_pandas()
    d = d[(d["n_rows"] >= C.MIN_DAY_ROWS) & (d["n_dv"] >= C.MIN_DAY_DEPTH) & d["y_d"].notna()]
    d["day"] = pd.to_datetime(d["day"])
    d["D_meas"] = np.exp(d["y_d"])
    d["day"] = d["day"] + pd.Timedelta(days=1)          # known at the next day's 00:00
    return d[["symbol", "day", "D_meas"]]


def legs() -> pd.DataFrame:
    """One row per trade leg (entry, and exit unless the trade is open at the end): coin, UTC day, px, rel = px / |entry -
    stop| (R per unit of fractional cost per unit qty), notional factor (exit: exit / entry), with PIT inputs."""
    rows = []
    for s in C.COINS6:
        t = pd.read_parquet(C.ROOT / "data" / "research" / "execv1c" / "coin" / s / "trades.parquet")
        t = t[t["policy"] == "OFFICIAL"]
        for r in t.itertuples():
            den = abs(r.entry - r.stop)
            rows.append({"symbol": s, "leg": "entry", "ms": r.entry_ms, "px": r.entry, "rel": r.entry / den, "qf": 1.0, "why": r.why})
            if r.why != "end":
                rows.append({"symbol": s, "leg": "exit", "ms": r.exit_ms, "px": r.exit, "rel": r.exit / den, "qf": r.exit / r.entry, "why": r.why})
    L = pd.DataFrame(rows)
    L["day"] = pd.to_datetime(L["ms"], unit="ms").dt.normalize()
    pit = pit_inputs()
    L = L.merge(pit, on=["symbol", "day"], how="left")
    # trades whose PIT inputs do not exist yet (first weeks after a listing): the coin's first available values (disclosed)
    miss = L[["sigma_d", "lnT30", "lnRV30"]].isna().any(axis=1)
    L["imputed"] = miss
    if miss.any():
        first = pit.dropna().sort_values("day").groupby("symbol").first()
        for c in ("sigma_d", "lnT30", "lnRV30"):
            L.loc[miss, c] = L.loc[miss, "symbol"].map(first[c])
    md = measured_depth()
    L = L.merge(md, on=["symbol", "day"], how="left")
    L.loc[L["day"] < MEASURED_FROM, "D_meas"] = np.nan
    L["seg"] = np.where(L["day"] < pd.Timestamp("2026-07-01"), "IS", "HO")
    return L.sort_values(["symbol", "ms", "leg"]).reset_index(drop=True)


def depth(L: pd.DataFrame, coef: np.ndarray, use_measured: bool = True) -> np.ndarray:
    D = np.exp(coef[0] + coef[1] * L["lnT30"].to_numpy() + coef[2] * L["lnRV30"].to_numpy())
    if use_measured:
        m = L["D_meas"].notna().to_numpy()
        D = np.where(m, L["D_meas"].to_numpy(), D)
    return D


# ====================================================================== impact
def impact(model: str, Q: float, L: pd.DataFrame, D: np.ndarray, par: dict) -> np.ndarray:
    """Per-leg impact as a fraction of leg notional."""
    q = Q * L["qf"].to_numpy()
    s1 = L["sigma_d"].to_numpy() / math.sqrt(1440)
    if model == "M1":
        return par["Y"] * s1 * np.sqrt(q / D)
    if model == "M2":
        return par["lam"] * s1 * (q / D) ** par["delta"]
    if model == "M3":
        return 0.01 * q / D
    if model == "M4":
        return par["Ylit"] * L["sigma_d"].to_numpy() * np.sqrt(q / np.exp(L["lnT30"].to_numpy()))
    raise ValueError(model)


def cost_streams(L: pd.DataFrame, I: np.ndarray, index: pd.DatetimeIndex) -> dict[str, pd.Series]:
    c = pd.DataFrame({"symbol": L["symbol"], "day": L["day"], "r": I * L["rel"].to_numpy()})
    out = {}
    for s in C.COINS6:
        g = c[c["symbol"] == s].groupby("day")["r"].sum()
        out[s] = g.reindex(index).fillna(0.0)
    return out


class Book:
    """Frozen bookv1 / bookx code with the six WS16 coin columns of W re-costed."""

    def __init__(self):
        from ai_trader.research.bookv1 import backtest as BT
        from ai_trader.research.bookv1 import spec as SP
        from ai_trader.research.bookx import book as B

        self.BT, self.SP, self.B = BT, SP, B
        self.W, self.V, self.meta = BT.load_v()
        self.kinds = B.kind_of(self.meta)
        self.cols = [f"WS16|spec_a|{s}" for s in C.COINS6]
        self.V0 = B.vol_scale(self.W, self.kinds)

    def costed_W(self, costs: dict[str, pd.Series] | None) -> pd.DataFrame:
        W = self.W.copy()
        if costs:
            for s, c in costs.items():
                col = f"WS16|spec_a|{s}"
                W[col] = W[col] - c.reindex(W.index).fillna(0.0).where(W[col].notna())
        return W

    def sleeve(self, costs: dict[str, pd.Series] | None) -> pd.Series:
        """Fast path: L_CRYPTO x c_CRYPTO of clusters('v1P') (vol_scale is per column, so only the six columns change)."""
        W = self.costed_W(costs)
        V6 = self.B.vol_scale(W[self.cols], self.kinds[self.cols])
        c = V6.fillna(0.0) @ np.full(6, 1 / 6)
        return self.SP.lev(c) * c

    def books(self, costs: dict[str, pd.Series] | None) -> dict[str, pd.Series]:
        W = self.costed_W(costs)
        V = self.B.vol_scale(W, self.kinds)
        out = {}
        for name, var in (("v1c", "v1"), ("v1cP", "v1P")):
            bk = self.SP.compose(V, self.SP.clusters(var), crypto_cap=self.SP.CRYPTO_CAP, notional=self.SP.NOTIONAL_B, raw=W)
            out[name] = bk["book"] - bk["contrib_CARRY"]
            if var == "v1P":
                out["sleeve_compose"] = bk["L_CRYPTO"] * bk["c_CRYPTO"]
        return out


def seg(s: pd.Series, k: str) -> np.ndarray:
    a, b = SEG[k]
    return s.loc[a:b].fillna(0.0).to_numpy()


def sh(s: pd.Series, k: str) -> float:
    return C.sharpe(seg(s, k))


# ====================================================================== run
def run() -> dict:
    s1 = C.load("s1_results.json")
    imp = C.load("impact_results.json")
    gate = bool(s1["primary"]["gate_open"])
    app = s1["application_fit"]
    coef = np.array(app["coef"])
    rsd = float(app["resid_sd"])
    coef_draws = np.load(C.OUT / "s1_app_draws.npy")
    imp_draws = np.load(C.OUT / "impact_draws.npy")
    P = {"Y": imp["primary"]["Y"], "lam": imp["primary"]["lam"], "delta": imp["primary"]["delta"], "Ylit": 1.0}
    bk = Book()
    L = legs()
    idx = bk.W.index
    res: dict = {"gate_open": gate, "coef_app": coef, "resid_sd": rsd, "impact_par": P, "n_legs": len(L),
                 "n_trades": int((L["leg"] == "entry").sum()), "imputed_legs": int(L["imputed"].sum()),
                 "measured_depth_legs": int(L["D_meas"].notna().sum())}
    # base and reproduction of the sleeve fast path
    base = bk.sleeve(None)
    bb = bk.books(None)
    res["sleeve_fast_vs_compose_max_abs_diff"] = float((base - bb["sleeve_compose"].reindex(base.index)).abs().max())
    res["base"] = {k: {"sleeve": sh(base, k), "v1c": sh(bb["v1c"], k), "v1cP": sh(bb["v1cP"], k)} for k in SEG}
    D0 = depth(L, coef)
    res["depth_legs"] = {s: {"median_D100_model_IS": float(np.median(depth(L[(L.symbol == s) & (L.seg == "IS")], coef, False))),
                             "median_D100_used_HO": float(np.median(D0[(L.symbol == s).to_numpy() & (L.seg == "HO").to_numpy()]))
                             if ((L.symbol == s) & (L.seg == "HO")).any() else None,
                             "median_ADV_IS": float(np.median(np.exp(L.loc[(L.symbol == s) & (L.seg == "IS"), "lnT30"]))),
                             "median_sigma_d_IS": float(np.median(L.loc[(L.symbol == s) & (L.seg == "IS"), "sigma_d"]))}
                         for s in C.COINS6}
    # extrapolation share: legs whose x = Q / D exceeds the largest calibrated bin
    xmax = float(imp["largest_bin_n200"])
    res["x_max_calibrated"] = xmax
    res["share_legs_beyond_calibrated_x"] = {str(int(Q)): float(np.mean(Q * L["qf"].to_numpy() / D0 > xmax)) for Q in LADDER}

    variants = {
        "M1": ("M1", P, 1.0, coef),
        "M1_Ylo": ("M1", {**P, "Y": imp["bootstrap"]["Y_ci90"][0]}, 1.0, coef),
        "M1_Yhi": ("M1", {**P, "Y": imp["bootstrap"]["Y_ci90"][1]}, 1.0, coef),
        "M1_k300": ("M1", {**P, "Y": imp["by_horizon"]["k100"]["Y"]}, 1.0, coef),
        "M1_as1": ("M1", {**P, "Y": imp["as1_subset"]["k20"]["Y"]}, 1.0, coef),
        "M1_depth_x0.5": ("M1", P, 0.5, coef),
        "M1_depth_pred_lo": ("M1", P, math.exp(-1.645 * rsd), coef),
        "M1_depth_pred_hi": ("M1", P, math.exp(1.645 * rsd), coef),
        "M2": ("M2", P, 1.0, coef),
        "M3": ("M3", P, 1.0, coef),
        "M3_depth_x0.5": ("M3", P, 0.5, coef),
        "M4": ("M4", P, 1.0, coef),
        "M4_Y0.5": ("M4", {**P, "Ylit": 0.5}, 1.0, coef),
    }
    # coin-specific Y (BTC has no 100 bp calibration: pooled Y)
    ycoin = {s: (imp["by_coin"][s]["Y"] if imp["by_coin"][s].get("Y") else P["Y"]) for s in C.COINS6}
    table = {}
    for name, (model, par, dmul, cf) in variants.items():
        D = depth(L, cf) * dmul
        rows = {}
        for Q in LADDER:
            I = impact(model, Q, L, D, par)
            cs = cost_streams(L, I, idx)
            sl = bk.sleeve(cs)
            rt = pd.Series(I * L["rel"].to_numpy()).groupby([L["seg"], L["leg"]]).mean()
            rows[str(int(Q))] = {
                "sleeve": {k: sh(sl, k) for k in SEG}, "rho": {k: sh(sl, k) / res["base"][k]["sleeve"] for k in SEG},
                "mean_leg_bp": {k: float(np.mean(I[(L["seg"] == k).to_numpy()]) * 1e4) for k in SEG},
                "mean_roundtrip_R": {k: float(rt.get((k, "entry"), 0) + rt.get((k, "exit"), 0)) for k in SEG}}
        table[name] = rows
    # coin-specific Y
    rows = {}
    for Q in LADDER:
        I = impact("M1", Q, L, D0, P) * L["symbol"].map(lambda s: ycoin[s] / P["Y"]).to_numpy()
        sl = bk.sleeve(cost_streams(L, I, idx))
        rows[str(int(Q))] = {"sleeve": {k: sh(sl, k) for k in SEG}, "rho": {k: sh(sl, k) / res["base"][k]["sleeve"] for k in SEG}}
    table["M1_coinY"] = rows
    # D25-based M1 (information): D25 application fit and Y_D25
    from ai_trader.research.scale import scale1 as S1

    d = S1.load_days()
    W25 = S1.symbol_part(d, None, band="25")
    f25 = C.ols(W25["y"].to_numpy(), S1.X_of(W25))
    D25 = np.exp(f25["b"][0] + f25["b"][1] * L["lnT30"].to_numpy() + f25["b"][2] * L["lnRV30"].to_numpy())
    rows = {}
    for Q in LADDER:
        I = impact("M1", Q, L, D25, {**P, "Y": imp["D25_arm"]["k20"]["Y"]})
        sl = bk.sleeve(cost_streams(L, I, idx))
        rows[str(int(Q))] = {"sleeve": {k: sh(sl, k) for k in SEG}, "rho": {k: sh(sl, k) / res["base"][k]["sleeve"] for k in SEG}}
    table["M1_D25"] = rows
    res["D25_app_fit"] = {"coef": f25["b"], "r2": f25["r2"], "n": f25["n"]}
    res["table"] = table
    # books at Q under M1 (information)
    res["books_M1"] = {}
    for Q in REGISTERED:
        I = impact("M1", Q, L, D0, P)
        b2 = bk.books(cost_streams(L, I, idx))
        res["books_M1"][str(int(Q))] = {k: {"v1c": sh(b2["v1c"], k), "v1cP": sh(b2["v1cP"], k),
                                            "rho_v1c": sh(b2["v1c"], k) / res["base"][k]["v1c"],
                                            "rho_v1cP": sh(b2["v1cP"], k) / res["base"][k]["v1cP"]} for k in SEG}
    # break-even and 90 %-capacity notionals per model
    be = {}
    for name in ("M1", "M2", "M3", "M4", "M1_Yhi", "M1_depth_pred_lo", "M1_depth_x0.5"):
        model, par, dmul, cf = variants[name]
        D = depth(L, cf) * dmul
        rt_is = []
        rho_is = []
        for Q in GRID:
            I = impact(model, Q, L, D, par)
            rr = pd.Series(I * L["rel"].to_numpy())[(L["seg"] == "IS").to_numpy()].groupby(L.loc[L["seg"] == "IS", "leg"].to_numpy()).mean()
            rt_is.append(float(rr.get("entry", 0) + rr.get("exit", 0)))
            rho_is.append(sh(bk.sleeve(cost_streams(L, I, idx)), "IS") / res["base"]["IS"]["sleeve"])
        rt_is, rho_is = np.array(rt_is), np.array(rho_is)
        q_be = float(GRID[np.argmax(rt_is >= MARGIN_R)]) if (rt_is >= MARGIN_R).any() else None
        q90 = None
        if (rho_is < 0.9).any():
            j = int(np.argmax(rho_is < 0.9))
            if j > 0:
                x0, x1, y0, y1 = math.log(GRID[j - 1]), math.log(GRID[j]), rho_is[j - 1], rho_is[j]
                q90 = float(math.exp(x0 + (0.9 - y0) * (x1 - x0) / (y1 - y0)))
            else:
                q90 = float(GRID[0])
        be[name] = {"breakeven_Q_USD": q_be, "capacity90_Q_USD": q90, "rho_IS_grid": rho_is, "roundtrip_R_IS_grid": rt_is}
    res["breakeven"] = be
    res["grid"] = GRID
    # uncertainty bootstrap for the registered test (M1, Q = 1M) and the M1 ladder intervals
    rng = np.random.default_rng(C.SEED)
    nseg = {k: len(seg(base, k)) for k in SEG}
    boot = {str(int(Q)): {k: [] for k in SEG} for Q in REGISTERED}
    lnT, lnRV = L["lnT30"].to_numpy(), L["lnRV30"].to_numpy()
    meas = L["D_meas"].notna().to_numpy()
    Dm = L["D_meas"].to_numpy()
    s1m = L["sigma_d"].to_numpy() / math.sqrt(1440)
    qf = L["qf"].to_numpy()
    rel = L["rel"].to_numpy()
    for i in range(B_CAP):
        cf = coef_draws[rng.integers(len(coef_draws))]
        Y = imp_draws[rng.integers(len(imp_draws)), 0]
        D = np.where(meas, Dm, np.exp(cf[0] + cf[1] * lnT + cf[2] * lnRV))
        ids = {k: C.stationary_indices(nseg[k], MEAN_BLOCK, rng) for k in SEG}
        bs = {k: seg(base, k)[ids[k]] for k in SEG}
        for Q in REGISTERED:
            I = Y * s1m * np.sqrt(Q * qf / D)
            sl = bk.sleeve(cost_streams(L, I, idx))
            for k in SEG:
                x = seg(sl, k)[ids[k]]
                boot[str(int(Q))][k].append(C.sharpe(x) / C.sharpe(bs[k]))
        if (i + 1) % 100 == 0:
            print(f"boot {i + 1}", flush=True)
    res["bootstrap"] = {Q: {k: {"rho_ci90": [C.pct(np.array(v), 5), C.pct(np.array(v), 95)], "p_lt_0.9": float(np.mean(np.array(v) < 0.9)),
                                "median": C.pct(np.array(v), 50)} for k, v in d2.items()} for Q, d2 in boot.items()}
    bt = res["bootstrap"][str(int(Q_TEST))]
    seg_v = {}
    for k in SEG:
        seg_v[k] = "supports" if bt[k]["rho_ci90"][0] >= 0.90 else "inconclusive"
    if seg_v["IS"] == "supports" and seg_v["HO"] == "supports":
        v = "supports"
    elif bt["IS"]["rho_ci90"][1] < 0.90:
        v = "contradicts"
    else:
        v = "inconclusive"
    res["segment_verdicts"] = seg_v
    res["verdict"] = v if gate else "not run (gate closed)"
    res["p_decisive"] = {k: bt[k]["p_lt_0.9"] for k in SEG}
    C.save("s2_results.json", res)
    return res


if __name__ == "__main__":
    import json

    r = run()
    print(json.dumps(C.jsonable({k: r[k] for k in ("gate_open", "n_trades", "n_legs", "imputed_legs", "measured_depth_legs", "base",
                                                   "sleeve_fast_vs_compose_max_abs_diff", "share_legs_beyond_calibrated_x", "verdict",
                                                   "segment_verdicts", "p_decisive")})))
    print(json.dumps(C.jsonable(r["depth_legs"])))
    for name, rows in r["table"].items():
        print(name, {q: (round(v["rho"]["IS"], 3), round(v["rho"]["HO"], 3)) for q, v in rows.items()})
    print(json.dumps(C.jsonable(r["bootstrap"])))
    print(json.dumps(C.jsonable({k: {kk: v[kk] for kk in ("breakeven_Q_USD", "capacity90_Q_USD")} for k, v in r["breakeven"].items()})))
    print(json.dumps(C.jsonable(r["books_M1"])))
