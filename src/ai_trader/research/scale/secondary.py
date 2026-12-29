"""H-SCALE-4 (TRENDX turnover spread-model residual persistence) and H-SCALE-5 (stress-hour depth residual).

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name scale_sec -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.scale.secondary
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import norm, spearmanr

from ai_trader.research.scale import common as C
from ai_trader.research.scale import scale1 as S1

HS_A, HS_B = 6.21, 0.309          # TRENDX turnover model: half-spread = 0.5 exp(6.21 - 0.309 ln T24) bp
AGE_REF = datetime(2026, 12, 15)


# ====================================================================== H-SCALE-4
def spread_part(d: pd.DataFrame, part: str, drop_dup: bool = False) -> pd.DataFrame:
    v = S1.valid_days(d)
    v = v[v["part"] == part]
    if drop_dup:
        v = v[~v["day"].between(C.DUP0, C.DUP1)]
    g = v.groupby("symbol").agg(sp_w=("sp_w", "sum"), sp_c=("sp_c", "sum"), lnT=("lnT", "median"), mid=("mid_med", "median"),
                                n_days=("y", "size"))
    g = g[(g["n_days"] >= C.MIN_PART_DAYS) & (g["sp_c"] > 0)].copy()
    g["hs_meas"] = g["sp_w"] / g["sp_c"] / 2
    g["hs_model"] = 0.5 * np.exp(HS_A - HS_B * g["lnT"])
    g["r"] = np.log(g["hs_meas"] / g["hs_model"])
    return g.reset_index()


def chars(g: pd.DataFrame, inst: pd.DataFrame) -> pd.DataFrame:
    x = g.merge(inst, on="symbol", how="inner")
    x["ltick"] = np.log(x["tick_size"] / x["mid"])
    lt = pd.to_datetime(x["launch_ts"]).dt.tz_convert("UTC").dt.tz_localize(None)
    x["lage"] = np.log(((AGE_REF - lt).dt.total_seconds() / 86400).clip(lower=1))
    return x.dropna(subset=["ltick", "lage", "r"])


def char_ols(x: pd.DataFrame) -> dict:
    f = C.ols(x["r"].to_numpy(), np.column_stack([np.ones(len(x)), x["ltick"], x["lage"]]))
    g1, g2 = f["b"][1], f["b"][2]
    t1, t2 = g1 / f["se"][1], g2 / f["se"][2]
    return {"n": len(x), "g": f["b"], "se": f["se"], "r2": f["r2"], "p_g1_pos": float(1 - norm.cdf(t1)), "p_g1_neg": float(norm.cdf(t1)),
            "p_g2_neg": float(norm.cdf(t2)), "p_g2_pos": float(1 - norm.cdf(t2))}


def scale4(d: pd.DataFrame, inst: pd.DataFrame, drop_dup: bool = False) -> dict:
    A, B = spread_part(d, "A", drop_dup), spread_part(d, "B", drop_dup)
    m = A[["symbol", "r"]].merge(B[["symbol", "r"]], on="symbol", suffixes=("_A", "_B"))
    rho = float(spearmanr(m["r_A"], m["r_B"]).statistic)
    rng = np.random.default_rng(C.SEED + 4)
    bs = np.empty(C.B_SYM)
    a, b = m["r_A"].to_numpy(), m["r_B"].to_numpy()
    for i in range(C.B_SYM):
        ii = rng.integers(len(a), size=len(a))
        bs[i] = spearmanr(a[ii], b[ii]).statistic
    Bboth = B[B["symbol"].isin(m["symbol"])]
    o_both = char_ols(chars(Bboth, inst))
    o_allB = char_ols(chars(B, inst))
    o_A = char_ols(chars(A, inst))
    p_rho = float((bs < 0.70).mean())
    p_dec = max(p_rho, o_both["p_g1_pos"], o_both["p_g2_neg"])
    if rho >= 0.70 and C.pct(bs, 5) > 0.50 and o_both["g"][1] > 0 and o_both["p_g1_pos"] < 0.05 and o_both["g"][2] < 0 and o_both["p_g2_neg"] < 0.05:
        v = "supports"
    elif rho <= 0.50 or (o_both["g"][1] < 0 and o_both["p_g1_neg"] < 0.05) or (o_both["g"][2] > 0 and o_both["p_g2_pos"] < 0.05):
        v = "contradicts"
    else:
        v = "inconclusive"
    return {"n_both": len(m), "rho": rho, "rho_ci90": [C.pct(bs, 5), C.pct(bs, 95)], "p_rho_lt_0.7": p_rho, "ols_B_both": o_both,
            "ols_B_all": o_allB, "ols_A": o_A, "p_decisive": p_dec, "verdict": v,
            "median_meas_over_model_A": float(np.exp(A["r"].median())), "median_meas_over_model_B": float(np.exp(B["r"].median())),
            "n_A": len(A), "n_B": len(B)}


# ====================================================================== H-SCALE-5
def hourly_resid(coef: np.ndarray) -> pd.DataFrame:
    h = pl.read_parquet(C.OUT / "hour_panel.parquet").filter(pl.col("crypto")).to_pandas()
    d = S1.load_days()
    vd = S1.valid_days(d)[["symbol", "day"]].assign(vday=True)
    h["day"] = pd.to_datetime(h["hour"]).dt.date
    h = h.merge(vd, on=["symbol", "day"], how="inner")
    h = h[(h["n_dv"] >= 30) & (h["n_rows"] >= 30) & (h["n_r1"] >= 30) & h["y_h"].notna() & (h["not_h"] > 0) & (h["s_r12"] > 0)].copy()
    h["lnT"] = np.log(h["not_h"] * 60 / h["n_rows"] * 24)
    h["lnRV"] = np.log(np.sqrt(1440 / h["n_r1"] * h["s_r12"]))
    h["e"] = h["y_h"] - (coef[0] + coef[1] * h["lnT"] + coef[2] * h["lnRV"])
    h["part"] = [C.part_of_day(x) for x in h["day"]]
    return h


def mkt_hours() -> pd.DataFrame:
    m = pl.read_parquet(C.OUT / "mkt_min.parquet").filter(pl.col("n_sym") >= 20).to_pandas()
    m["hour"] = pd.to_datetime(m["event_ts"]).dt.floor("h")
    g = m.groupby("hour").agg(n=("idx_r", "size"), s2=("idx_r", lambda x: float((x ** 2).sum()))).reset_index()
    g = g[g["n"] >= 45]
    g["rv_mkt"] = g["s2"]
    return g[["hour", "rv_mkt"]]


def delta_test(h: pd.DataFrame, mk: pd.DataFrame, part: str, drop_dup: bool = False) -> dict:
    x = h[h["part"] == part]
    if drop_dup:
        x = x[~x["day"].between(C.DUP0, C.DUP1)]
    e = x.groupby("hour").agg(e=("e", "mean"), n=("e", "size")).reset_index()
    e = e[e["n"] >= 20].merge(mk, on="hour", how="inner").sort_values("hour")
    thr = float(e["rv_mkt"].quantile(0.90))
    e["top"] = (e["rv_mkt"] >= thr).astype(float)
    f = C.nw_ols(e["e"].to_numpy(), np.column_stack([np.ones(len(e)), e["top"]]), 24)
    D, se = float(f["b"][1]), float(f["se"][1])
    t = (D + 0.30) / se
    p_sup, p_con = float(norm.cdf(t)), float(1 - norm.cdf(t))
    # two-way (symbol, hour) clustered SE of the symbol-hour difference, information
    xx = x.merge(e[["hour", "top"]], on="hour", how="inner")
    Xm = np.column_stack([np.ones(len(xx)), xx["top"]])
    b = np.linalg.lstsq(Xm, xx["e"].to_numpy(), rcond=None)[0]
    u = xx["e"].to_numpy() - Xm @ b
    XtX = np.linalg.inv(Xm.T @ Xm)

    def meat(groups):
        S = np.zeros((2, 2))
        for _, idx in pd.Series(range(len(xx))).groupby(groups.to_numpy()).groups.items():
            s = (Xm[idx] * u[idx, None]).sum(0)
            S += np.outer(s, s)
        return S

    V = XtX @ (meat(xx["symbol"]) + meat(xx["hour"].astype(str)) - meat(xx["symbol"] + xx["hour"].astype(str))) @ XtX
    se2 = float(np.sqrt(max(V[1, 1], 0)))
    v = "supports" if (D < -0.30 and p_sup < 0.05) else ("contradicts" if (D > -0.30 and p_con < 0.05) else "inconclusive")
    return {"hours": len(e), "top_hours": int(e["top"].sum()), "symbol_hours": len(x), "delta": D, "se_nw24": se, "t_vs_-0.3": t,
            "p_support": p_sup, "p_contra": p_con, "t_vs_0": D / se, "mean_resid_top": float(e.loc[e["top"] == 1, "e"].mean()),
            "mean_resid_other": float(e.loc[e["top"] == 0, "e"].mean()), "delta_symbol_hour": float(b[1]), "se_twoway": se2, "verdict": v}


def scale5(coef: np.ndarray) -> dict:
    h = hourly_resid(coef)
    mk = mkt_hours()
    res = {p: delta_test(h, mk, p) for p in ("A", "B")}
    res["B_no_dup"] = delta_test(h, mk, "B", drop_dup=True)
    vA, vB = res["A"]["verdict"], res["B"]["verdict"]
    res["verdict"] = "supports" if vA == vB == "supports" else ("contradicts" if "contradicts" in (vA, vB) else "inconclusive")
    res["p_decisive"] = max(res["A"]["p_support"], res["B"]["p_support"])
    return res


def run() -> dict:
    d = S1.load_days()
    inst = pl.read_parquet(C.OUT / "instruments.parquet").to_pandas()[["symbol", "tick_size", "launch_ts"]]
    s1 = C.load("s1_results.json")
    coef = np.array(s1["primary"]["coef"])
    res = {"H-SCALE-4": scale4(d, inst), "H-SCALE-4_no_dup": scale4(d, inst, drop_dup=True), "H-SCALE-5": scale5(coef)}
    C.save("secondary_results.json", res)
    return res


if __name__ == "__main__":
    import json

    r = run()
    s4 = r["H-SCALE-4"]
    print(json.dumps(C.jsonable({k: s4[k] for k in ("n_both", "rho", "rho_ci90", "p_decisive", "verdict", "median_meas_over_model_A", "median_meas_over_model_B")})))
    print(json.dumps(C.jsonable({k: s4["ols_B_both"][k] for k in ("n", "g", "se", "p_g1_pos", "p_g2_neg")})))
    s5 = r["H-SCALE-5"]
    print(json.dumps(C.jsonable({p: s5[p] for p in ("A", "B", "B_no_dup")})))
    print(s5["verdict"], s5["p_decisive"])
