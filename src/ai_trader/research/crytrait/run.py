"""CRYTRAIT tests (frozen at the premise commit; run only after the registration commit).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 \
        --name crytrait -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.crytrait.run wknd|vr

Both refuse to start unless data/research/crytrait/premise.json has all_pass (RB-1). Each segment (llm_in_sample halves
2024-12-01 / 2025-09-01 / 2026-07-01 for the daily panels and 2025-01-01 / 2025-10-01 / 2026-07-01 for TRX C 4h;
clean_holdout halves 2026-07-01 / 10-01 / 12-29 daily and / 12-18 20:00 for 4h) gets its own trait test and verdict.

TRT-WKND-COIN (primary): the premise-chosen weekend / weekday scale ratio (premise.json wknd_primary) per coin-half on the
allperp crypto panel; partial Spearman of the half residuals on [lvol_wd (weekday vol level), lturn, lage]. Arms: the other ratio, the 1h arm (lake
crypto 1h, 75 % hour floors), young (age < 180 days at half 1's first valid day), closed / surviving, the break-even
quintile read, pooled means.
TRT-VR-COIN: ln VR(6) of 4h log returns on TRX C, units = members on at least one bar of half 1 (known at the forecast
origin, the end of half 1); same controls. Arms: VR(2) at 4h, z*(6) as the trait, every C symbol (ever-member universe,
look-ahead in the universe disclosed), the daily VR(5) on the allperp crypto panel, the break-even quintile read. The spec A
position arm is void (premise).
"""

from __future__ import annotations

import sys

import numpy as np
import polars as pl

from ai_trader.research.crytrait import common as C
from ai_trader.research.crytrait import data as D


def _test(T: pl.DataFrame, col: str, hid: str, seed: int, n_perm: int = C.N_PERM, min_n: int = 10) -> dict:
    if T.height < min_n:
        return {"n": T.height, "rho": None, "verdict": "inconclusive", "pass_": False, "contra": False, "decisive_p": None,
                "decisive_p_analytic": None, "note": f"fewer than {min_n} units"}
    ctrl = D.CTRL_W if hid == "TRT-WKND-COIN" else D.CTRL
    return C.trait_test(T[col].to_numpy(), D.X(T, "", ctrl), T[f"{col}_2"].to_numpy(), D.X(T, "_2", ctrl), hid, n_perm=n_perm, seed=seed)


def quintile_read(T: pl.DataFrame, col: str, scale: str) -> dict:
    """Break-even read: units sorted by the half-1 trait; the half-2 mean trait of the top / bottom quintile vs all units,
    mapped back to ratios (exp)."""
    if T.height < 10:
        return {}
    v1, v2 = T[col].to_numpy(), T[f"{col}_2"].to_numpy()
    q20, q80 = np.quantile(v1, [0.2, 0.8])
    top, bot = v2[v1 >= q80], v2[v1 <= q20]
    out = {"scale": scale, "n_top": int(len(top)), "n_bottom": int(len(bot)), "mean_h2_all": float(v2.mean()), "mean_h2_top": float(top.mean()),
           "mean_h2_bottom": float(bot.mean()), "ratio_all": float(np.exp(v2.mean())), "ratio_top": float(np.exp(top.mean())),
           "ratio_bottom": float(np.exp(bot.mean()))}
    out["diff_top"] = out["ratio_top"] - out["ratio_all"]
    out["diff_bottom"] = out["ratio_bottom"] - out["ratio_all"]
    return out


def _pooled(T: pl.DataFrame, col: str) -> dict:
    if T.height == 0:
        return {}
    return {"mean_h1": float(T[col].mean()), "mean_h2": float(T[f"{col}_2"].mean()), "median_h1": float(T[col].median()),
            "median_h2": float(T[f"{col}_2"].median()), "sd_h1": float(T[col].std()), "sd_h2": float(T[f"{col}_2"].std())}


# ============================================================================ TRT-WKND-COIN
def wknd() -> dict:
    pr = C.gate()
    prim_col = pr["wknd_primary"]
    alt_col = "w_sq" if prim_col == "w_abs" else "w_abs"
    P = D.load_daily(pr)
    L = D.lake_panel(pr["lake_1h_symbols"], "1h")
    out = {"primary_col": prim_col, "segments": {}}
    for k, seg in enumerate(C.SEGMENTS):
        halves = C.D_HALVES[seg]
        fl = pr["floors"]["wknd"][seg]
        T = D.wknd_table(P, halves, fl)
        s0 = C.SEED + 100 * (k + 1)
        res = {"halves": [C.iso(x) for x in halves], "floors": fl, "n": T.height, "closed": int(T["closed"].sum()),
               "primary": _test(T, prim_col, "TRT-WKND-COIN", s0)}
        arms = {}
        arms[f"stat_{alt_col}"] = _test(T, alt_col, "TRT-WKND-COIN", s0 + 1, n_perm=2000)
        flh = D.floors_hourly(halves)
        TL = D.wknd_table(L, halves, flh)
        arms["lake_1h"] = _test(TL, prim_col, "TRT-WKND-COIN", s0 + 2, n_perm=2000) | {"floors": flh, "symbols": TL["sym"].to_list()}
        Ty = T.filter(pl.col("age_min") < C.YOUNG_D)
        arms["young_lt180d"] = _test(Ty, prim_col, "TRT-WKND-COIN", s0 + 3, n_perm=2000)
        arms["closed"] = _test(T.filter(pl.col("closed")), prim_col, "TRT-WKND-COIN", s0 + 4, n_perm=2000)
        arms["surviving"] = _test(T.filter(~pl.col("closed")), prim_col, "TRT-WKND-COIN", s0 + 5, n_perm=2000)
        arms["quintile_read"] = quintile_read(T, prim_col, "variance ratio exp(w)")
        arms["quintile_read_alt"] = quintile_read(T, alt_col, "variance ratio exp(w)")
        arms["pooled"] = {prim_col: _pooled(T, prim_col), alt_col: _pooled(T, alt_col)}
        arms["median_counts"] = {c: float(T[c].median()) for c in ("n_wk", "n_wd", "n_wk_2", "n_wd_2")} if T.height else {}
        res["arms"] = arms
        out["segments"][seg] = res
        C.log("wknd", seg, T.height, res["primary"].get("rho"), res["primary"].get("verdict"))
    C.save("res_wknd.json", out)
    return out


# ============================================================================ TRT-VR-COIN
def vr() -> dict:
    pr = C.gate()
    P4 = D.c4_panel()
    Pd = D.load_daily(pr)
    out = {"segments": {}, "spec_a_arm": "void (premise): spec A trades exist for 23 WS16 coins only; no new trend simulation"}
    for k, seg in enumerate(C.SEGMENTS):
        halves = C.V_HALVES[seg]
        fv = pr["floors"]["vr"][seg]
        s0 = C.SEED + 1000 + 100 * (k + 1)
        T = D.vr_table(P4, halves, C.Q_4H, fv["n1"], fv["n2"], member_h1=True)
        res = {"halves": [C.iso(x) for x in halves], "floors": fv, "n": T.height, "primary": _test(T, "ln_vr", "TRT-VR-COIN", s0)}
        arms = {}
        T2 = D.vr_table(P4, halves, C.Q_2, fv["n1"], fv["n2"], member_h1=True)
        arms["vr2_4h"] = _test(T2, "ln_vr", "TRT-VR-COIN", s0 + 1, n_perm=2000)
        arms["z_star_4h"] = _test(T, "z_star", "TRT-VR-COIN", s0 + 2, n_perm=2000)
        Ta = D.vr_table(P4, halves, C.Q_4H, fv["n1"], fv["n2"], member_h1=False)
        arms["all_c_symbols"] = _test(Ta, "ln_vr", "TRT-VR-COIN", s0 + 3, n_perm=2000) | {"note": "every C symbol (ever-member universe: look-ahead in the universe, disclosed)"}
        hd = C.D_HALVES[seg]
        fd = pr["floors"]["vr_daily"][seg]
        Td = D.vr_table(Pd, hd, C.Q_D, fd["n1"], fd["n2"], member_h1=False)
        arms["daily_vr5_allperp"] = _test(Td, "ln_vr", "TRT-VR-COIN", s0 + 4, n_perm=2000) | {"halves": [C.iso(x) for x in hd], "floors": fd}
        arms["quintile_read"] = quintile_read(T, "ln_vr", "VR(6) exp(ln VR)")
        arms["pooled"] = {"ln_vr": _pooled(T, "ln_vr"), "z_star": _pooled(T, "z_star"), "daily_ln_vr5": _pooled(Td, "ln_vr")}
        arms["median_n"] = {"n": float(T["n"].median()), "n_2": float(T["n_2"].median())} if T.height else {}
        res["arms"] = arms
        out["segments"][seg] = res
        C.log("vr", seg, T.height, res["primary"].get("rho"), res["primary"].get("verdict"))
    C.save("res_vr.json", out)
    return out


def main(argv: list[str]) -> None:
    {"wknd": wknd, "vr": vr}[argv[0]]()


if __name__ == "__main__":
    main(sys.argv[1:])
