"""FUNDTOT tests (block FUNDTOT in research/hypotheses.yaml; frozen at the premise commit). RB-1: refuses to start unless
data/research/fundtot/premise.json exists with every check passed, and stops if an input's hash differs from the premise's.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name fundtot --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.fundtot.run [total roll]
"""

from __future__ import annotations

import gc
import math
import sys

import numpy as np
import polars as pl

from . import common as C
from . import data as D


def _mx(*p):
    return None if any(x is None for x in p) else max(p)


def _inputs_unchanged(pr: dict) -> dict:
    from ai_trader.research.funddecay import data as FDD

    now = {"allperp_manifest": FDD.manifest(), "eligible_sha256": C.file_sha(D.FD / "eligible.parquet"), "bn_origins_sha256": C.file_sha(D.BN_ORIGINS),
           "dbt_rows_sha256": C.file_sha(D.FD / "dbt_rows.parquet"), "er_fund_sha256": C.file_sha(D.ER_FUND)}
    bad = [k for k in now if now[k] != pr["inputs"][k]]
    if bad:
        raise SystemExit(f"FUNDTOT: inputs differ from the premise's: {bad}")
    return now


# ======================================================================================================= OSA-FPHI-TOTAL
def _num_den(df: pl.DataFrame, phi: float, hours: float = 24.0, real_col: str = "real24") -> tuple[np.ndarray, np.ndarray]:
    last, mu, iv, real = (df[c].to_numpy() for c in ("last", "mean_90", "interval_h", real_col))
    return np.sign(last) * real, C.cost(last, mu, iv, hours, phi)


def seg_eval(df: pl.DataFrame, phi: float, edge: bool | None, seed: int, hours: float = 24.0, real_col: str = "real24", B: int = C.N_BOOT) -> dict:
    """The registered OSA-FPHI-TOTAL statistic on one segment's D(0.85) rows: L = ln(sum s real / sum E(phi)); day clusters (UTC
    day of the origin, seed) and symbol clusters (seed + 1), each a cluster bootstrap with B draws (common.band_test); the
    rule common.total_part. Comparators (descriptive): L at 0.40 and 0.85 and the materiality ln(sum E(phi) / sum E(0.40))."""
    num, den = _num_den(df, phi, hours, real_col)
    t = df["t"].to_numpy()
    day = C.band_test(num, den, t // C.DAY, B=B, seed=seed)
    sym = C.band_test(num, den, df["symbol"].to_numpy(), B=B, seed=seed + 1)
    part = C.total_part(day, sym, edge)
    _, d40 = _num_den(df, C.PHI_MED, hours, real_col)
    _, d85 = _num_den(df, C.PHI_DESK, hours, real_col)
    return {"day": day, "symbol": sym, "part": part, "rows": int(df.height), "days": int(len(np.unique(t // C.DAY))) if len(t) else 0,
            "symbols": int(df["symbol"].n_unique()) if df.height else 0,
            "comparators": {"L_040": C.log_total(num, d40), "L_085": C.log_total(num, d85),
                            "materiality_ln_cost_phiT_over_040": math.log(den.sum() / d40.sum()) if den.sum() > 0 and d40.sum() > 0 else None,
                            "materiality_ln_cost_phiT_over_085": math.log(den.sum() / d85.sum()) if den.sum() > 0 and d85.sum() > 0 else None}}


def light(df: pl.DataFrame, phi: float | None, seed: int, hours: float = 24.0, real_col: str = "real24", B: int = 500) -> dict:
    """Descriptive arm: L with its day-cluster interval (B 500) and the comparators."""
    if phi is None or df.height < C.MIN_ROWS:
        return {"n": int(df.height)}
    num, den = _num_den(df, phi, hours, real_col)
    r = C.band_test(num, den, df["t"].to_numpy() // C.DAY, B=B, seed=seed)
    _, d40 = _num_den(df, C.PHI_MED, hours, real_col)
    _, d85 = _num_den(df, C.PHI_DESK, hours, real_col)
    return {k: r.get(k) for k in ("n", "clusters", "L", "ratio", "ci90", "p_band", "undefined_draws")} | {
        "symbols": int(df["symbol"].n_unique()), "L_040": C.log_total(num, d40), "L_085": C.log_total(num, d85), "phi": phi}


def fit(df: pl.DataFrame, hours: float = 24.0, real_col: str = "real24") -> dict:
    return C.total_fit(df[real_col].to_numpy(), df["last"].to_numpy(), df["mean_90"].to_numpy(), df["interval_h"].to_numpy(), hours)


def influence(df: pl.DataFrame, phi: float) -> dict:
    """Leave-one-symbol-out range of L and the top-5 symbols' share of realised payer funding (descriptive)."""
    num, den = _num_den(df, phi)
    sy = df["symbol"].to_numpy()
    u, inv = np.unique(sy, return_inverse=True)
    sn, sd = np.bincount(inv, weights=num), np.bincount(inv, weights=den)
    N, Dn = sn.sum(), sd.sum()
    loo = [math.log((N - sn[k]) / (Dn - sd[k])) for k in range(len(u)) if N - sn[k] > 0 and Dn - sd[k] > 0]
    o = np.argsort(-sn)
    return {"loo_min": float(min(loo)) if loo else None, "loo_max": float(max(loo)) if loo else None,
            "top5": [{"symbol": str(u[k]), "share_realised": float(sn[k] / N), "share_cost": float(sd[k] / Dn)} for k in o[:5]]}


def total() -> dict:
    pr = C.gate()
    inputs = _inputs_unchanged(pr)
    BY = D.bybit()
    B85 = BY.filter(pl.col("E085") > 0)
    IS, HOb = B85.filter(pl.col("seg") == "IS"), B85.filter(pl.col("seg") == "HO")
    f = fit(IS)
    phi, edge = f["phi"], f["edge"]
    res = {"inputs": inputs, "fit": {k: v for k, v in f.items() if k != "curve"}, "fit_curve": f.get("curve"), "phi_T": phi, "edge": edge,
           "fit_rows": IS.height, "fit_symbols": IS["symbol"].n_unique(), "fit_days": int(len(np.unique(IS["t"].to_numpy() // C.DAY)))}
    BN = D.binance()
    N85 = BN.filter(pl.col("E085") > 0)
    EA, HO = N85.filter(pl.col("seg") == "EARLY"), N85.filter(pl.col("seg") == "HO")
    if phi is None:
        res |= {"verdict": "inconclusive", "segment_verdicts": {"llm_in_sample": "inconclusive", "clean_holdout": "inconclusive"},
                "reason": "the IS total objective is not finite", "decisive_p": None, "decisive_p_analytic": None}
        C.save("res_total.json", res)
        return res
    segs = {"EARLY": seg_eval(EA, phi, edge, C.SEED + 10), "HO": seg_eval(HO, phi, edge, C.SEED + 20)}
    pe, ph = segs["EARLY"]["part"], segs["HO"]["part"]
    vi, vh, ov = C.std_verdict(pe["pass"], pe["contra"], ph["pass"], ph["contra"])
    res |= {"segments": segs, "segment_verdicts": {"llm_in_sample": vi, "clean_holdout": vh}, "verdict": ov,
            "decisive_p": _mx(pe["decisive_p"], ph["decisive_p"]), "decisive_p_analytic": _mx(pe["decisive_p_analytic"], ph["decisive_p_analytic"])}
    C.log("OSA-FPHI-TOTAL", ov, phi, {k: (segs[k]["part"]["L"], segs[k]["part"]["decisive_p"]) for k in segs})
    C.save("res_total.json", res)
    # ------------------------------------------------------------------ descriptive arms (never the verdict)
    arms: dict = {}
    MID = N85.filter(pl.col("seg") == "MID")
    arms["bybit_IS_fit_sample"] = seg_eval(IS, phi, edge, C.SEED + 30)
    arms["bybit_HO_seen"] = seg_eval(HOb, phi, edge, C.SEED + 32)
    arms["binance_MID_information"] = seg_eval(MID, phi, edge, C.SEED + 34)
    DR = D.deribit()
    DR85 = DR.filter(pl.col("E085") > 0)
    arms["deribit"] = {sg: light(DR85.filter(pl.col("seg") == sg), phi, C.SEED + 36) for sg in ("IS", "HO")}
    yy = pl.from_epoch(EA["t"], time_unit="ms").dt.year()
    arms["early_by_year"] = {str(y): light(EA.filter(yy == y), phi, C.SEED + 38 + i) for i, y in enumerate((2021, 2022))}
    # interval cells: own Bybit IS fits per interval, read on each venue
    cells = {}
    for c, cond in (("4h", pl.col("interval_h") == 4), ("8h", pl.col("interval_h") == 8)):
        fc = fit(IS.filter(cond))
        cells[c] = {"phi_cell": fc.get("phi"), "edge": fc.get("edge"), "bybit_IS_rows": IS.filter(cond).height}
        for nm, x in (("bybit_HO", HOb), ("binance_EARLY", EA), ("binance_HO", HO), ("binance_MID", MID)):
            xx = x.filter(cond)
            cells[c][f"{nm}_pooled"] = light(xx, phi, C.SEED + 40)
            cells[c][f"{nm}_cell"] = light(xx, fc.get("phi"), C.SEED + 41)
    arms["interval"] = cells
    # 7-day horizon (cost over 168 h, realised over 7 d) with phi_T and with a 7-day total fit on Bybit IS (arm)
    f7 = fit(IS, hours=168.0, real_col="real7")
    arms["h7d"] = {"phi_7d_fit": f7.get("phi"), "edge": f7.get("edge")}
    for nm, x in (("bybit_HO", HOb), ("binance_EARLY", EA), ("binance_HO", HO)):
        arms["h7d"][f"{nm}_phiT"] = light(x, phi, C.SEED + 42, hours=168.0, real_col="real7")
        arms["h7d"][f"{nm}_phi7"] = light(x, f7.get("phi"), C.SEED + 43, hours=168.0, real_col="real7")
    # populations: D(phi_T) (the diagnostic's convention) and every eligible extreme (no cost filter)
    def dphi(x):
        _, e = _num_den(x, phi)
        return x.filter(pl.Series(e > 0))
    arms["population_D_phiT"] = {nm: light(dphi(x), phi, C.SEED + 44) for nm, x in (("binance_EARLY", EA), ("binance_HO", HO), ("bybit_HO", HOb))}
    arms["population_all_eligible"] = {nm: light(BN.filter(pl.col("seg") == sg), phi, C.SEED + 45) for nm, sg in (("binance_EARLY", "EARLY"), ("binance_HO", "HO"))}
    arms["decile"] = {f"{nm}_{d}": light(x.filter(cond), phi, C.SEED + 46) for nm, x in (("binance_EARLY", EA), ("binance_HO", HO))
                      for d, cond in (("top", pl.col("pct") >= 0.9), ("bottom", pl.col("pct") <= 0.1))}
    arms["influence"] = {nm: influence(x, phi) for nm, x in (("binance_EARLY", EA), ("binance_HO", HO))}
    # comparators with intervals: OSA-FPHI-REFIT's 0.40 and the desk's 0.85 on the verdict segments
    arms["comparators"] = {f"{nm}_{p}": light(x, p, C.SEED + 47) for nm, x in (("binance_EARLY", EA), ("binance_HO", HO)) for p in (C.PHI_MED, C.PHI_DESK)}
    # the phi a total fit would choose on each venue segment (descriptive; not a test)
    arms["own_total_fit"] = {nm: {k: v for k, v in fit(x).items() if k != "curve"} for nm, x in (("binance_EARLY", EA), ("binance_HO", HO), ("binance_MID", MID), ("bybit_HO", HOb))}
    res["arms"] = arms
    C.save("res_total.json", res)
    return res


# ======================================================================================================= OSA-ERFUND-ROLL
def roll() -> dict:
    pr = C.gate()
    _inputs_unchanged(pr)
    T = D.roll_table()
    U = T.filter(pl.col("roll").is_finite() & pl.col("flat").is_finite() & (pl.col("rseg") != ""))
    segs = {}
    for i, sg in enumerate(("ERA1", "ERA2", "HO")):
        x = U.filter(pl.col("rseg") == sg)
        segs[sg] = C.roll_segment(x["F_R"].to_numpy(), x["roll"].to_numpy(), x["flat"].to_numpy(), x["week"].to_numpy(), C.SEED + 50 + 10 * i)
    vi, vh, ov = C.roll_verdict(segs["ERA1"], segs["ERA2"], segs["HO"])
    res = {"segments": segs, "segment_verdicts": {"llm_in_sample": vi, "clean_holdout": vh}, "verdict": ov,
           "decisive_p": _mx(*(segs[k]["decisive_p"] for k in segs)), "decisive_p_analytic": _mx(*(segs[k]["decisive_p_analytic"] for k in segs)),
           "counts": {sg: U.filter(pl.col("rseg") == sg).height for sg in segs}}
    C.log("OSA-ERFUND-ROLL", ov, {k: (segs[k]["L"], segs[k]["mean_d"], segs[k]["decisive_p"]) for k in segs})
    C.save("res_roll.json", res)
    arms: dict = {}
    ism = T.filter(pl.col("seg") == "IS").group_by("side").agg(pl.col("F_R").mean().alias("m"))
    frozen = {int(s): float(m) for s, m in zip(ism["side"].to_list(), ism["m"].to_list(), strict=True)}
    for i, sg in enumerate(("ERA1", "ERA2", "HO")):
        x = U.filter(pl.col("rseg") == sg)
        F, ro, fl, wk = (x[c].to_numpy() for c in ("F_R", "roll", "flat", "week"))
        a = {"block13": C.roll_segment(F, ro, fl, wk, C.SEED + 51 + 10 * i, block=13.0)}
        for side in (1, -1):
            m = x["side"].to_numpy() == side
            a[f"side_{side}"] = {"n": int(m.sum()), "L_roll": C.log_total(F[m], ro[m]) if side == 1 else None, "mean_F": float(F[m].mean()),
                                 "mean_roll": float(ro[m].mean()), "mean_flat": float(fl[m].mean()), "mse_flat": float(np.mean((F[m] - fl[m]) ** 2)),
                                 "mse_roll": float(np.mean((F[m] - ro[m]) ** 2))}
        for sp in ("A", "B"):
            m = x["spec"].to_numpy() == sp
            a[f"spec_{sp}"] = C.roll_segment(F[m], ro[m], fl[m], wk[m], C.SEED + 52 + 10 * i)
        q1, q99 = np.quantile(F, [0.01, 0.99])
        m = (F >= q1) & (F <= q99)
        a["trimmed_1pct"] = C.roll_segment(F[m], ro[m], fl[m], wk[m], C.SEED + 53 + 10 * i)
        a["mae_descriptive"] = {"mae_flat": float(np.mean(np.abs(F - fl))), "mae_roll": float(np.mean(np.abs(F - ro))), "mae_zero": float(np.mean(np.abs(F)))}
        a["zero_forecast_mse"] = float(np.mean(F ** 2))
        # quarter x side cells: squared bias of the cell mean, weighted by trades
        qtr = pl.from_epoch(x["entry_ms"], time_unit="ms").dt.strftime("%Y-Q") + pl.from_epoch(x["entry_ms"], time_unit="ms").dt.quarter().cast(pl.String)
        cell = pl.DataFrame({"q": qtr, "s": x["side"], "F": F, "r": ro, "f": fl}).group_by(["q", "s"]).agg(
            pl.len().alias("n"), (pl.col("F") - pl.col("r")).mean().alias("br"), (pl.col("F") - pl.col("f")).mean().alias("bf"))
        a["quarter_side_sq_bias"] = {"cells": cell.height, "roll": float((cell["n"] * cell["br"] ** 2).sum() / cell["n"].sum()),
                                     "flat": float((cell["n"] * cell["bf"] ** 2).sum() / cell["n"].sum())}
        if sg == "HO":
            fz = np.array([frozen[int(s)] for s in x["side"].to_numpy()])
            a["frozen_IS_side_mean_vs_roll"] = C.roll_segment(F, ro, fz, wk, C.SEED + 54) | {"frozen_terms": frozen}
        arms[sg] = a
    res["arms"] = arms
    C.save("res_roll.json", res)
    return res


if __name__ == "__main__":
    for p in sys.argv[1:] or ["total", "roll"]:
        {"total": total, "roll": roll}[p]()
        gc.collect()
