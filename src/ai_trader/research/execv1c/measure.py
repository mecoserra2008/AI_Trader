"""EXECV1C Stage 1 MAKER-MEASURE: fill table, markouts, cost saving net of misses, break-evens, paper comparison
(H-EXECV1C-1, H-EXECV1C-2, D-EXECV1C-FILL / -M / -C / -P). Reads data/research/execv1c/coin/*/{decisions,f3}.parquet and
writes data/research/execv1c/measure.json.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.execv1c.measure
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ai_trader.research.execv1c import common as C

SAVE_BP = C.TAKER_BP - C.MAKER_BP          # 4.2 bp per filled leg (official constants)


def load() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    D = pd.concat([pd.read_parquet(C.OUT / "coin" / s / "decisions.parquet") for s in C.COINS], ignore_index=True)
    F = pd.concat([pd.read_parquet(p) for s in C.COINS if (p := C.OUT / "coin" / s / "f3.parquet").exists()], ignore_index=True)
    meta = {s: json.loads((C.OUT / "coin" / s / "meta.json").read_text(encoding="utf-8")) for s in C.COINS}
    for X in (D, F):
        X["seg"] = np.where(X["ms"] < C.CUT_MS, "IS", "HO")
        X["day"] = X["ms"] // 86_400_000
    D = D[D["ms"] <= pd.Timestamp(C.END_DAY + " 20:00", tz="UTC").value // 10**6]
    return D, F, meta


def _rate(x: pd.Series) -> dict:
    x = x.dropna().astype(bool)
    k, n = int(x.sum()), int(len(x))
    return {"n": n, "filled": k, "rate": k / n if n else None, "ci95": C.wilson(k, n)}


def fill_table(D: pd.DataFrame) -> dict:
    out = {}
    for pop in ("E", "X", "A"):
        for seg in ("IS", "HO"):
            g = D[(D["pop"] == pop) & (D["seg"] == seg)]
            e = {"decisions": int(len(g))}
            for T in C.T_GRID:
                for o in C.OFFSETS_BP:
                    for rule in ("through", "touch"):
                        e[f"T{T}_o{int(o)}_{rule}"] = _rate(g[f"f5_{T}_{int(o)}_{rule}"])
            e["uncovered_T15"] = int(g["f5_15_0_through"].isna().sum())
            out[f"{pop}|{seg}"] = e
    per_coin = {}
    for (sym, seg), g in D[D["pop"] == "E"].groupby(["symbol", "seg"]):
        per_coin[f"{sym}|{seg}"] = {f"T{T}": _rate(g[f"f5_{T}_0_through"]) for T in C.T_GRID}
    by_year = {}
    E = D[D["pop"] == "E"].copy()
    E["year"] = pd.to_datetime(E["ms"], unit="ms").dt.year
    for y, g in E.groupby("year"):
        by_year[str(y)] = _rate(g["f5_15_0_through"])
    return {"pooled": out, "per_coin_E": per_coin, "by_year_E_T15": by_year}


def gains(g: pd.DataFrame, T: int, hs: dict | None = None) -> pd.DataFrame:
    """Entry-leg (or exit-leg) gain vs a taker at the decision close, in R (official denominator), per decision."""
    f = g[f"f5_{T}_0_through"]
    ok = f.notna() & g["den_rel"].notna() & g[f"chase_{T}"].notna()
    x = g[ok].copy()
    filled = x[f"f5_{T}_0_through"].astype(bool).to_numpy()
    rel = (x[f"chase_{T}"] / x["px"] - 1).to_numpy()
    sym = x["symbol"].to_numpy()
    c_t = np.full(len(x), C.TAKER_BP) if hs is None else np.array([5.5 + hs[k] for k in sym])
    c_m = np.full(len(x), C.MAKER_BP) if hs is None else np.full(len(x), 2.0)
    save = (c_t - c_m) / 1e4
    miss = -(x["d"].to_numpy() * rel + c_t / 1e4 * rel) / x["den_rel"].to_numpy()
    x["g"] = np.where(filled, save / x["den_rel"].to_numpy(), miss)
    x["save_R"] = save / x["den_rel"].to_numpy()
    x["drift_bp"] = x["d"].to_numpy() * rel * 1e4
    x["filled"] = filled
    return x


def h1(D: pd.DataFrame, hs: dict) -> dict:
    out = {}
    for pop in ("E", "X"):
        for T in C.T_GRID:
            for seg in ("IS", "HO"):
                x = gains(D[(D["pop"] == pop) & (D["seg"] == seg)], T)
                xm = gains(D[(D["pop"] == pop) & (D["seg"] == seg)], T, hs)
                r = C.cr1(x["g"].to_numpy(), x["day"].to_numpy())
                miss = x[~x["filled"]]
                out[f"{pop}|T{T}|{seg}"] = {
                    **r, "fill_rate": float(x["filled"].mean()) if len(x) else None, "save_R_mean": float(x["save_R"].mean()) if len(x) else None,
                    "miss_n": int(len(miss)), "miss_drift_bp_mean": float(miss["drift_bp"].mean()) if len(miss) else None,
                    "miss_drift_bp_median": float(miss["drift_bp"].median()) if len(miss) else None,
                    "miss_g_mean_R": float(miss["g"].mean()) if len(miss) else None,
                    "measured_spread": C.cr1(xm["g"].to_numpy(), xm["day"].to_numpy())}
    return out


def h2_and_markouts(D: pd.DataFrame) -> dict:
    out = {}
    for T in C.T_GRID:
        for seg in ("IS", "HO"):
            g = D[(D["pop"] == "E") & (D["seg"] == seg) & D[f"f5_{T}_0_through"].notna()]
            f = g[f"f5_{T}_0_through"].astype(bool)
            mi, fi = g[~f], g[f]
            out[f"H2|T{T}|{seg}"] = C.cr1_diff(mi["r_off"].to_numpy(), mi["day"].to_numpy(), fi["r_off"].to_numpy(), fi["day"].to_numpy())
            for pop in ("E", "A", "X"):
                gg = D[(D["pop"] == pop) & (D["seg"] == seg) & D[f"f5_{T}_0_through"].notna()]
                ff = gg[f"f5_{T}_0_through"].astype(bool)
                for h in C.MARK_H:
                    c = f"m_{h}h"
                    a, b = gg[~ff], gg[ff]
                    out[f"M|{pop}|T{T}|{seg}|{h}h"] = {"missed": C.cr1(a[c].to_numpy(), a["day"].to_numpy()), "filled": C.cr1(b[c].to_numpy(), b["day"].to_numpy()),
                                                       "diff": C.cr1_diff(a[c].to_numpy(), a["day"].to_numpy(), b[c].to_numpy(), b["day"].to_numpy())}
    return out


def cost_table(D: pd.DataFrame, hs: dict) -> dict:
    """D-EXECV1C-C: saving, chase cost, SKIP opportunity cost and break-evens per T (entries E; exits X for chase)."""
    out = {}
    for seg in ("IS", "HO"):
        for T in C.T_GRID:
            x = gains(D[(D["pop"] == "E") & (D["seg"] == seg)], T)
            if not len(x):
                continue
            p_miss = float(1 - x["filled"].mean())
            s = float(x["save_R"].mean())
            miss = x[~x["filled"]]
            d_bar = float(-miss["g"].mean()) if len(miss) else float("nan")       # mean chase cost (drift + taker) in R, >0 = cost
            r_taker_miss = (miss["r_off"] - SAVE_BP / 1e4 / miss["den_rel"]) if len(miss) else pd.Series(dtype=float)
            rm = float(r_taker_miss.mean()) if len(miss) else float("nan")
            net_chase = float(x["g"].mean())
            net_skip = float(np.where(x["filled"], x["save_R"], -(x["r_off"] - SAVE_BP / 1e4 / x["den_rel"])).mean())
            out[f"E|T{T}|{seg}"] = {
                "n": int(len(x)), "p_miss": p_miss, "save_R_per_fill": s, "save_bp_per_fill": SAVE_BP,
                "save_bp_measured_spread": {k: 5.5 + v - 2.0 for k, v in hs.items()},
                "chase_cost_R_per_miss": d_bar, "chase_drift_bp_per_miss": float(miss["drift_bp"].mean()) if len(miss) else None,
                "skip_lost_R_per_miss": rm, "net_gain_R_chase": net_chase, "net_gain_R_skip_static": net_skip,
                "breakeven_p_miss_chase": s / (s + d_bar) if np.isfinite(d_bar) and (s + d_bar) > 0 else None,
                "breakeven_p_miss_skip": s / (s + rm) if np.isfinite(rm) and (s + rm) > 0 else None,
                "note": "net_gain_R_skip_static ignores the re-entry at the next close (the walk-level SKIP policy in book.json has it)"}
            xx = gains(D[(D["pop"] == "X") & (D["seg"] == seg)], T)
            if len(xx):
                mx = xx[~xx["filled"]]
                out[f"X|T{T}|{seg}"] = {"n": int(len(xx)), "p_miss": float(1 - xx["filled"].mean()), "save_R_per_fill": float(xx["save_R"].mean()),
                                        "chase_cost_R_per_miss": float(-mx["g"].mean()) if len(mx) else None,
                                        "chase_drift_bp_per_miss": float(mx["drift_bp"].mean()) if len(mx) else None, "net_gain_R_chase": float(xx["g"].mean())}
    return out


def f3_table(F: pd.DataFrame) -> dict:
    out = {"rows": int(len(F)), "covered": int(F["covered"].sum())}
    Fc = F[F["covered"]]
    for pop in ("E", "X", "A"):
        g = Fc[Fc["pop"] == pop]
        e = {"n": int(len(g))}
        for T in C.F3_T:
            for k in C.F3_K:
                for rule in ("strict", "at"):
                    e[f"T{T}_k{k}_{rule}"] = _rate(g[f"f3_{T}_{k}_{rule}"])
        if len(g):
            rp = g[g["repeg_filled"].astype(bool)]
            e["repeg"] = {"filled_60min": _rate(g["repeg_filled"]), "time_s_median": float(rp["repeg_s"].median()) if len(rp) else None,
                          "time_s_p90": float(rp["repeg_s"].quantile(0.9)) if len(rp) else None,
                          "cost_bp_vs_mid_mean": float(rp["repeg_bp"].mean()) if len(rp) else None,
                          "cost_bp_vs_mid_median": float(rp["repeg_bp"].median()) if len(rp) else None}
            e["taker_half_bp_mean"] = float(g["taker_half_bp"].mean())
            e["maker_touch_bp_mean"] = float(g["maker_touch_bp"].mean())
            e["touch_gap_bp_by_coin"] = {s: float(x["touch_gap_bp"].median()) for s, x in g.groupby("symbol")}
            # chase cost vs the decision mid on misses of the strict touch limit (T 15)
            for T in (5, 15):
                miss = g[~g[f"f3_{T}_0_strict"].astype(bool)]
                e[f"miss_T{T}_drift_bp_vs_mid"] = float((miss["d"] * np.log(miss[f"px3_{T}"] / miss["mid0"]) * 1e4).mean()) if len(miss) else None
            # all-in cost vs the decision mid (bp): maker at the touch (fee 2.0 - half spread) if the strict touch fills within
            # T, else taker chase at t + T (fee 5.5 + half spread + drift); taker at t; REPEG (+ fee 2.0)
            tc = {}
            for T in (1, 5, 15, 60):
                f = g[f"f3_{T}_0_strict"].astype(bool)
                chase = g["d"] * np.log(g[f"px3_{T}"] / g["mid0"]) * 1e4 + g["taker_half_bp"] + 5.5
                tc[f"maker_chase_T{T}_mean"] = float(np.where(f, 2.0 + g["maker_touch_bp"], chase).mean())
            tc["taker_mean"] = float((5.5 + g["taker_half_bp"]).mean())
            tc["repeg_plus_fee_mean"] = float((2.0 + g["repeg_bp"]).mean())
            tc["repeg_bp_quantiles"] = {str(q): float(g["repeg_bp"].quantile(q)) for q in (0.5, 0.75, 0.9, 0.99)}
            tc["repeg_s_quantiles"] = {str(q): float(g["repeg_s"].quantile(q)) for q in (0.5, 0.9, 0.99)}
            e["touch_cost_bp"] = tc
            both = g[g["f5_15_0_through"].notna()]
            if len(both):
                a, b = both["f5_15_0_through"].astype(bool), both["f3_15_0_strict"].astype(bool)
                e["calib_F5_vs_F3strict_T15"] = {"n": int(len(both)), "agree": float((a == b).mean()), "F5_rate": float(a.mean()), "F3_rate": float(b.mean()),
                                                 "F5_fill_F3_miss": int((a & ~b).sum()), "F5_miss_F3_fill": int((~a & b).sum())}
                b2 = both["f3_15_0_at"].astype(bool)
                e["calib_F5_vs_F3at_T15"] = {"agree": float((a == b2).mean()), "F3_rate": float(b2.mean())}
        out[pop] = e
    return out


def paper(D: pd.DataFrame) -> dict:
    p = C.ROOT / "data" / "models" / "risk" / "trend_sleeves" / "peg_checks.json"
    j = json.loads(p.read_text(encoding="utf-8"))
    res = [v["result"] for v in j["checks"].values()]
    k, u, nd = res.count("filled"), res.count("unfilled"), res.count("no_data")
    eIS = D[(D["pop"] == "E") & (D["seg"] == "IS")]["f5_15_0_through"].dropna().astype(bool)
    aHO = D[(D["pop"] == "A") & (D["seg"] == "HO")]["f5_15_0_through"].dropna().astype(bool)
    from scipy import stats

    q = float(eIS.mean())
    return {"rule": j.get("rule"), "filled": k, "unfilled": u, "no_data": nd, "rate": k / (k + u) if k + u else None, "cp95": C.clopper_pearson(k, k + u),
            "model_E_IS_T15": q, "model_A_HO_T15": float(aHO.mean()) if len(aHO) else None,
            "p_all_filled_if_model_rate": float(q ** (k + u)), "binom_p_le_k": float(stats.binom.cdf(k, k + u, q)) if k + u else None,
            "note": f"paper checks span 23 perps (not only the v1c coins); {nd} no_data windows (collector gaps) are excluded"}


def run() -> dict:
    D, F, meta = load()
    hs = {s: meta[s]["half_spread_bp"] for s in C.COINS}
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "half_spread_bp": hs, "fill": fill_table(D), "h1": h1(D, hs),
           "h2_markouts": h2_and_markouts(D), "cost": cost_table(D, hs), "f3": f3_table(F) if len(F) else None, "paper": paper(D),
           "n_decisions": {f"{p}|{s}": int(((D["pop"] == p) & (D["seg"] == s)).sum()) for p in ("E", "X", "A") for s in ("IS", "HO")},
           "m5_info": {s: meta[s]["m5"] for s in C.COINS}, "repro": {s: meta[s]["repro_max_abs_diff"] for s in C.COINS}}
    (C.OUT / "measure.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps({"h1_E_T15": {k: v for k, v in r["h1"].items() if k.startswith("E|T15")}, "paper": r["paper"]}, indent=1, default=float))
