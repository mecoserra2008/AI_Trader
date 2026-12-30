"""FUNDDECAY tests (block FUNDDECAY in research/hypotheses.yaml; frozen at the premise commit). RB-1: refuses to start unless
data/research/funddecay/premise.json exists with every check passed, and stops if the allperp manifest or DBTFUND's F8
inputs differ from the premise's.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name funddecay --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.funddecay.run [dbt refit]
"""

from __future__ import annotations

import gc
import sys

import numpy as np
import polars as pl

from . import common as C
from . import data as D


def _mx(*p):
    return None if any(x is None for x in p) else max(p)


# ======================================================================================================= shared statistic
def costs(df: pl.DataFrame, phi: float, mu_col: str = "mean_90", hours: float = 24.0) -> tuple[np.ndarray, np.ndarray]:
    """Payer-side expected costs under 0.85 and phi."""
    last, mu, iv = (df[c].to_numpy() for c in ("last", mu_col, "interval_h"))
    s = np.sign(last)
    return s * C.decay_sum(last, mu, iv, hours, C.PHI_DESK), s * C.decay_sum(last, mu, iv, hours, phi)


def y_at(df: pl.DataFrame, phi: float, mu_col: str = "mean_90", hours: float = 24.0, real_col: str = "real24") -> np.ndarray:
    last, mu, iv, real = (df[c].to_numpy() for c in ("last", mu_col, "interval_h", real_col))
    s = np.sign(last)
    return C.log_ratio(s * real, s * C.decay_sum(last, mu, iv, hours, phi))


def _inputs(df: pl.DataFrame, phi: float, mu_col: str, hours: float, real_col: str):
    e0, e1 = costs(df, phi, mu_col, hours)
    m = C.in_pop(e0, e1)
    x = df.filter(pl.Series(m))
    last, iv, real = (x[c].to_numpy() for c in ("last", "interval_h", real_col))
    s = np.sign(last)
    y0, y1 = C.log_ratio(s * real, e0[m]), C.log_ratio(s * real, e1[m])
    n0, n1 = C.nae(real, e0[m], last, iv, hours), C.nae(real, e1[m], last, iv, hours)
    return x, m, e0, e1, y0, y1, n0, n1


def mean_bias(x: pl.DataFrame, e0: np.ndarray, e1: np.ndarray, hours: float, real_col: str) -> dict:
    """Mean signed error of the payer-side cost in run-rate units, mean((s real - e) / (|last| n)), under 0.85 and the refit
    (descriptive: mean calibration, which an expected-cost line needs)."""
    if x.height == 0:
        return {}
    last, iv, real = (x[c].to_numpy() for c in ("last", "interval_h", real_col))
    nn = np.abs(last) * np.array([round(hours / v) for v in iv], dtype=float)
    r = np.sign(last) * real
    return {"085": float(np.mean((r - e0) / nn)), "refit": float(np.mean((r - e1) / nn)), "realised_mean_runrate_units": float(np.mean(r / nn)),
            "cost_mean_runrate_units_085": float(np.mean(e0 / nn)), "cost_mean_runrate_units_refit": float(np.mean(e1 / nn))}


def osa_segment(df: pl.DataFrame, phi: float, edge: bool | None, seed: int, mu_col: str = "mean_90", hours: float = 24.0,
                real_col: str = "real24", B: int = C.N_BOOT) -> dict:
    """The registered OSA statistic on one segment: D(phi) rows of the eligible extremes; band and paired NAE gain under day
    clusters (UTC day of the origin) and symbol clusters; osa_part. Rows with a positive 0.85 cost but a non-positive refit
    cost (the refit prints a carry gain) are counted, with the share where the payer did not pay net (descriptive)."""
    x, m, e0, e1, y0, y1, n0, n1 = _inputs(df, phi, mu_col, hours, real_col)
    t = x["t"].to_numpy()
    day = C.band_gain(y0, y1, n0, n1, t // C.DAY, B, seed)
    sym = C.band_gain(y0, y1, n0, n1, x["symbol"].to_numpy(), B, seed + 1)
    part = C.osa_part(day, sym, edge)
    flip = (e0 > 0) & (e1 <= 0)
    fl = df.filter(pl.Series(flip))
    paid = (np.sign(fl["last"].to_numpy()) * fl[real_col].to_numpy() > 0) if fl.height else np.array([])
    mb = mean_bias(x, e0[m], e1[m], hours, real_col)
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.log(e1[m] / e0[m])
    mat = {"median_ln_cost_ratio_refit_over_085": float(np.median(lr)) if len(lr) else None,
           "share_moved_ge_20pct": float(np.mean(np.abs(lr) >= C.BREAK_EVEN)) if len(lr) else None}
    return {"day": day, "symbol": sym, "part": part, "rows": int(x.height), "eligible_rows": int(df.height), "e085_positive": int((e0 > 0).sum()),
            "refit_sign_flips": {"rows": int(fl.height), "share_of_e085_positive": float(fl.height / max(1, int((e0 > 0).sum()))),
                                 "share_payer_paid_net": float(paid.mean()) if len(paid) else None},
            "days": int(len(np.unique(t // C.DAY))) if len(t) else 0, "symbols": int(x["symbol"].n_unique()) if x.height else 0, "materiality": mat,
            "mean_bias": mb}


def light(df: pl.DataFrame, phi: float | None, mu_col: str = "mean_90", hours: float = 24.0, real_col: str = "real24", seed: int = C.SEED + 50,
          B: int = 500) -> dict:
    """Descriptive arm summary on D(phi): medians under 0.85 and phi, the day-cluster interval of median(y_phi) (B 500), the
    NAE gain and its day-cluster bootstrap p."""
    if phi is None or df.height < 30:
        return {"n": int(df.height)}
    x, m, e0, e1, y0, y1, n0, n1 = _inputs(df, phi, mu_col, hours, real_col)
    if x.height < 30:
        return {"n": int(x.height)}
    r = C.band_gain(y0, y1, n0, n1, x["t"].to_numpy() // C.DAY, B, seed)
    out = {k: r.get(k) for k in ("n", "clusters", "median", "ratio_median", "median_085", "ratio_median_085", "ci90", "gain", "gain_ci90", "p_band",
                                 "p_gain", "share_payer_received", "mae_log_085", "mae_log_refit", "nae_085", "nae_refit", "nae_gain", "nae_gain_p")}
    return out | {"mean_bias": mean_bias(x, e0[m], e1[m], hours, real_col)}


def fit(df: pl.DataFrame, mu_col: str = "mean_90", rule: str = "median", hours: float = 24.0, real_col: str = "real24") -> dict:
    return C.fit_phi(df[real_col].to_numpy(), df["last"].to_numpy(), df[mu_col].to_numpy(), df["interval_h"].to_numpy(), hours, rule=rule)


# ======================================================================================================= OSA-FPHI-REFIT
def build_panel() -> pl.DataFrame:
    df, cnt = D.panel(realised=True)
    # the timestamp eligibility must equal READAUD's own columns (fread.origin_features) on every extreme row
    for a, b in (("switch", "switch_ts"), ("n7_exp", "n7_exp_ts"), ("n7_act", "n7_act_ts"), ("n24_act", "n24_act_ts")):
        x, y = df[a].to_numpy(), df[b].to_numpy()
        if not np.array_equal(np.nan_to_num(x, nan=-9), np.nan_to_num(y, nan=-9)):
            raise SystemExit(f"FUNDDECAY: timestamp eligibility {b} differs from fread's {a}")
    df.write_parquet(C.guard(C.OUT / "panel_extremes.parquet"))
    C.save("panel_counts.json", cnt)
    return df


def refit() -> dict:
    pr = C.gate()
    man = D.manifest()
    if man["sha256"] != pr["manifest"]["sha256"]:
        raise SystemExit("FUNDDECAY: allperp manifest differs from the premise's")
    P = build_panel()
    E = D.with_s(D.eligible(P))
    E.write_parquet(C.guard(C.OUT / "eligible.parquet"))
    Q = E.filter(pl.col("kind") == "crypto")
    IS, HO = Q.filter(pl.col("seg") == "IS"), Q.filter(pl.col("seg") == "HO")
    f = fit(IS)
    phi, edge = f["phi"], f["edge"]
    res = {"manifest": man, "fit": {k: v for k, v in f.items() if k not in ("curve", "n_pop_curve")}, "fit_curve": f.get("curve"),
           "fit_n_pop_curve": f.get("n_pop_curve"), "phi_hat": phi, "edge": edge,
           "counts": {"eligible": E.group_by(["kind", "seg"]).len().sort(["kind", "seg"]).to_dicts()}}
    if phi is None:
        res |= {"verdict": "inconclusive", "segment_verdicts": {"llm_in_sample": "inconclusive", "clean_holdout": "inconclusive"},
                "reason": "the IS objective is not finite (median calibration impossible)", "decisive_p": None, "decisive_p_analytic": None}
        C.save("res_refit.json", res)
        return res
    segs = {"IS": osa_segment(IS, phi, edge, C.SEED + 10), "HO": osa_segment(HO, phi, edge, C.SEED + 20)}
    pi, ph = segs["IS"]["part"], segs["HO"]["part"]
    vi, vh, ov = C.std_verdict(pi["pass"], pi["contra"], ph["pass"], ph["contra"])
    res |= {"segments": segs, "segment_verdicts": {"llm_in_sample": vi, "clean_holdout": vh}, "verdict": ov,
            "decisive_p": _mx(pi["decisive_p"], ph["decisive_p"]), "decisive_p_analytic": _mx(pi["decisive_p_analytic"], ph["decisive_p_analytic"])}
    C.log("OSA-FPHI-REFIT", ov, phi, {k: (segs[k]["part"]["median"], segs[k]["part"]["decisive_p"]) for k in segs})
    C.save("res_refit.json", res)
    # ---------------------------------------------------------------- descriptive arms (never the verdict)
    arms: dict = {}
    cell = pl.when(pl.col("interval_h") >= 8).then(pl.lit("8h")).when(pl.col("interval_h") >= 4).then(pl.lit("4h")).otherwise(pl.lit("1-2h"))
    Qc = Q.with_columns(cell.alias("cell"))
    arms["interval"] = {}
    for c in ("1-2h", "4h", "8h"):
        a, b = Qc.filter((pl.col("cell") == c) & (pl.col("seg") == "IS")), Qc.filter((pl.col("cell") == c) & (pl.col("seg") == "HO"))
        fc = fit(a) if a.height >= 30 else {"phi": None}
        arms["interval"][c] = {"IS_n": a.height, "HO_n": b.height, "phi_cell": fc.get("phi"), "edge": fc.get("edge"),
                               "HO_pooled_phi": light(b, phi), "HO_cell_phi": light(b, fc.get("phi")), "IS_pooled_phi": light(a, phi)}
    E30 = Q.filter(pl.col("mu30").is_finite())
    f30 = fit(E30.filter(pl.col("seg") == "IS"), "mu30")
    arms["mu30"] = {"phi": f30["phi"], "edge": f30["edge"], "IS": light(E30.filter(pl.col("seg") == "IS"), f30["phi"], "mu30"),
                    "HO": light(E30.filter(pl.col("seg") == "HO"), f30["phi"], "mu30")}
    fl = fit(IS, rule="lms")
    arms["lms_objective"] = {"phi": fl["phi"], "edge": fl["edge"], "IS": light(IS, fl["phi"]), "HO": light(HO, fl["phi"])}
    fm = fit(IS, rule="mean")
    arms["mean_calibration"] = {"phi": fm["phi"], "edge": fm["edge"], "IS": light(IS, fm["phi"]), "HO": light(HO, fm["phi"])}
    arms["h7d"] = {sg: light(Q.filter(pl.col("seg") == sg), phi, hours=168.0, real_col="real7") for sg in ("IS", "HO")}
    arms["decile"] = {f"{sg}_{nm}": light(Q.filter((pl.col("seg") == sg) & cond), phi)
                      for sg in ("IS", "HO") for nm, cond in (("top", pl.col("pct") >= 0.9), ("bottom", pl.col("pct") <= 0.1))}
    mid = C.ms(2025, 11, 1)
    arms["is_halves"] = {"2025-03..10": light(IS.filter(pl.col("t") < mid), phi), "2025-11..2026-06": light(IS.filter(pl.col("t") >= mid), phi)}
    arms["scored_set_S"] = {sg: light(Q.filter((pl.col("seg") == sg) & pl.col("in_S")), phi) for sg in ("IS", "HO")}
    arms["outside_S"] = {sg: light(Q.filter((pl.col("seg") == sg) & ~pl.col("in_S")), phi) for sg in ("IS", "HO")}
    T = E.filter(pl.col("kind") == "tradfi")
    arms["tradfi"] = {sg: light(T.filter(pl.col("seg") == sg), phi) | {"rows": T.filter(pl.col("seg") == sg).height} for sg in ("IS", "HO")}
    arms["no_innovation"] = {sg: light(Q.filter((pl.col("seg") == sg) & (pl.col("type") != "innovation")), phi) for sg in ("IS", "HO")}
    arms["closed_perps"] = {sg: light(Q.filter((pl.col("seg") == sg) & pl.col("closed")), phi) for sg in ("IS", "HO")}
    bn = D.haud_rows_stored().rename({"mu": "mean_90"})
    arms["binance"] = {sg: light(bn.filter(pl.col("seg") == sg), phi) for sg in ("IS", "HO")}
    if C.OUT.joinpath("dbt_rows.parquet").exists():
        from ai_trader.research.deskaud2 import decay as DD

        dr = DD.eligible(pl.read_parquet(C.OUT / "dbt_rows.parquet")).rename({"mu": "mean_90"})
        arms["deribit"] = {sg: light(dr.filter(pl.col("seg") == sg), phi) for sg in ("IS", "HO")}
    res["arms"] = arms
    C.save("res_refit.json", res)
    return res


# ======================================================================================================= REP-DECAY-DBT
def dbt() -> dict:
    from ai_trader.research.deskaud2 import decay as DD

    C.gate()
    S, chk = D.dbt_series(check_lake=True)
    df = D.dbt_rows(S)
    df.write_parquet(C.guard(C.OUT / "dbt_rows.parquet"))
    el = DD.eligible(df)
    res = {"inputs_unchanged": chk, "counts": {"rows": df.group_by("seg").len().sort("seg").to_dicts(), "eligible": el.group_by("seg").len().sort("seg").to_dicts()}}
    tests, parts = {}, {}
    for sg in ("IS", "HO"):
        x = el.filter(pl.col("seg") == sg)
        y, g, dropped = DD.values(x)
        t = DD.test(y, g)
        t["expected_nonpositive_dropped"] = dropped
        tests[sg] = t
        parts[sg] = C.dbt_part(t)
    vi, vh, ov = C.std_verdict(parts["IS"]["pass"], parts["IS"]["contra"], parts["HO"]["pass"], parts["HO"]["contra"])
    res.update({"tests": tests, "parts": parts, "segment_verdicts": {"llm_in_sample": vi, "clean_holdout": vh}, "verdict": ov,
                "decisive_p": _mx(parts["IS"]["p_reg"], parts["HO"]["p_reg"]), "decisive_p_analytic": _mx(parts["IS"]["p_companion"], parts["HO"]["p_companion"])})
    arms = {"per_coin": {}, "decile": {}}
    for e in ("BTC", "ETH"):
        for sg in ("IS", "HO"):
            y, g, _ = DD.values(el.filter((pl.col("seg") == sg) & (pl.col("symbol") == e)))
            arms["per_coin"][f"{e}_{sg}"] = {"n": int(len(y)), "median": float(np.median(y)) if len(y) else None}
    for sg in ("IS", "HO"):
        for nm, cond in (("top", pl.col("pct") >= 0.9), ("bottom", pl.col("pct") <= 0.1)):
            y, g, _ = DD.values(el.filter((pl.col("seg") == sg) & cond))
            arms["decile"][f"{sg}_{nm}"] = {"n": int(len(y)), "median": float(np.median(y)) if len(y) else None}
    for sg in ("IS", "HO"):
        x = el.filter(pl.col("seg") == sg)
        s = np.sign(x["last"].to_numpy())
        rr = np.abs(x["last"].to_numpy()) * 24 / x["interval_h"].to_numpy()
        e = s * x["decay24"].to_numpy()
        ok = e > 0
        arms[f"cost_over_runrate_{sg}"] = float(np.median(e[ok] / rr[ok])) if ok.any() else None
        yrr = C.log_ratio(s * x["real24"].to_numpy(), rr)
        arms[f"runrate_median_{sg}"] = float(np.median(yrr)) if len(yrr) else None
    res["arms"] = arms
    C.save("res_dbt.json", res)
    C.log("REP-DECAY-DBT", ov, {k: (parts[k]["median"], parts[k]["p_reg"], parts[k]["n"]) for k in parts})
    return res


if __name__ == "__main__":
    for p in sys.argv[1:] or ["dbt", "refit"]:
        {"refit": refit, "dbt": dbt}[p]()
        gc.collect()
