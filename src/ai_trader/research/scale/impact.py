"""H-SCALE-2 impact fit from the flow_3s bin cache (data/research/scale/f3/): M1 Y (square root through the origin) and
M2 (lambda, delta) power law, pooled over symbols and days, equal weight per bin (bins with n >= 200 and mean x >= 1e-4);
day bootstrap (B = 1,000) for the draws H-SCALE-2 uses. Light.

    .venv/Scripts/python.exe -W ignore -m ai_trader.research.scale.impact
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.scale import common as C
from ai_trader.research.scale import f3 as F

MIN_N, MIN_X = 200, 1e-4
B_DAY = 1000


def load_bins() -> pd.DataFrame:
    fs = sorted(F.F3.glob("*.parquet"))
    d = pl.concat([pl.read_parquet(f) for f in fs], how="vertical_relaxed").to_pandas()
    d["day"] = pd.to_datetime(d["day"]).dt.date
    d["part"] = [C.part_of_day(x) for x in d["day"]]
    return d


def curve(g: pd.DataFrame) -> pd.DataFrame:
    a = g.groupby("bin")[["n", "sy", "syy", "sx", "ssx", "sbp"]].sum()
    a["ybar"] = a["sy"] / a["n"]
    a["xbar"] = a["sx"] / a["n"]
    a["bpbar"] = a["sbp"] / a["n"]
    a["se"] = np.sqrt(np.maximum(a["syy"] / a["n"] - a["ybar"] ** 2, 0) / a["n"])
    return a.reset_index()


def fit(cv: pd.DataFrame) -> dict:
    c = cv[(cv["n"] >= MIN_N) & (cv["xbar"] >= MIN_X)]
    if len(c) < 2:
        return {"Y": np.nan, "lam": np.nan, "delta": np.nan, "bins": len(c)}
    sx = np.sqrt(c["xbar"].to_numpy())
    yb = c["ybar"].to_numpy()
    Y = float((yb * sx).sum() / (sx * sx).sum())
    p = c[c["ybar"] > 0]
    if len(p) >= 2:
        A = np.column_stack([np.ones(len(p)), np.log(p["xbar"].to_numpy())])
        lnl, dl = np.linalg.lstsq(A, np.log(p["ybar"].to_numpy()), rcond=None)[0]
    else:
        lnl, dl = np.nan, np.nan
    return {"Y": Y, "lam": float(np.exp(lnl)), "delta": float(dl), "bins": int(len(c)), "bins_pos": int(len(p)),
            "x_max_bin": float(c["xbar"].max()), "x_min_bin": float(c["xbar"].min())}


def sel(d: pd.DataFrame, band: str = "100", k: int = 20, subset: str = "all") -> pd.DataFrame:
    return d[(d["band"] == band) & (d["k"] == k) & (d["subset"] == subset)]


def day_bootstrap(g: pd.DataFrame, reps: int = B_DAY, seed: int = C.SEED + 2) -> np.ndarray:
    """Draws of (Y, lam, delta) from resampled days."""
    days = np.array(sorted(g["day"].unique()))
    per = {d: x.groupby("bin")[["n", "sy", "sx"]].sum() for d, x in g.groupby("day")}
    rng = np.random.default_rng(seed)
    out = np.empty((reps, 3))
    for i in range(reps):
        pick = days[rng.integers(len(days), size=len(days))]
        a = None
        for d in pick:
            a = per[d] if a is None else a.add(per[d], fill_value=0)
        cv = a.reset_index()
        cv["ybar"] = cv["sy"] / cv["n"]
        cv["xbar"] = cv["sx"] / cv["n"]
        f = fit(cv)
        out[i] = (f["Y"], f["lam"], f["delta"])
    return out


def run() -> dict:
    d = load_bins()
    res: dict = {"min_n": MIN_N, "min_x": MIN_X}
    g = sel(d)
    cv = curve(g)
    res["primary"] = fit(cv)
    res["curve_primary"] = cv[["bin", "n", "xbar", "ybar", "se", "bpbar"]].to_dict(orient="list")
    n_all = int(g["n"].sum())
    res["n_candles_primary"] = n_all
    res["largest_bin_n200"] = float(cv.loc[cv["n"] >= MIN_N, "xbar"].max())
    draws = day_bootstrap(g)
    np.save(C.guard(C.OUT / "impact_draws.npy"), draws)
    res["bootstrap"] = {"Y_ci90": [C.pct(draws[:, 0], 5), C.pct(draws[:, 0], 95)], "delta_ci90": [C.pct(draws[:, 2], 5), C.pct(draws[:, 2], 95)],
                        "lam_ci90": [C.pct(draws[:, 1], 5), C.pct(draws[:, 1], 95)], "reps": len(draws)}
    res["by_part"] = {p: fit(curve(g[g["part"] == p])) for p in ("A", "B")}
    res["by_horizon"] = {f"k{k}": fit(curve(sel(d, k=k))) for k in F.KS}
    res["D25_arm"] = {f"k{k}": fit(curve(sel(d, band="25", k=k))) for k in F.KS}
    res["as1_subset"] = {f"k{k}": fit(curve(sel(d, k=k, subset="as1"))) for k in F.KS}
    res["by_coin"] = {s: fit(curve(g[g["symbol"] == s])) for s in C.CAL}
    res["by_coin_D25"] = {s: fit(curve(sel(d, band="25")[lambda x: x["symbol"] == s])) for s in C.CAL}
    res["symbols_in_primary"] = sorted(g["symbol"].unique().tolist())
    C.save("impact_results.json", res)
    return res


if __name__ == "__main__":
    import json

    r = run()
    print(json.dumps(C.jsonable({k: r[k] for k in ("primary", "bootstrap", "by_part", "by_horizon", "D25_arm", "as1_subset", "largest_bin_n200", "n_candles_primary")})))
    print(json.dumps(C.jsonable({s: r["by_coin"][s] for s in C.COINS6})))
    cv = r["curve_primary"]
    for i in range(len(cv["bin"])):
        print(cv["bin"][i], cv["n"][i], f"{cv['xbar'][i]:.2e}", f"{cv['ybar'][i]:.4f}", f"{cv['se'][i]:.4f}", f"{cv['bpbar'][i]:.3f}")
