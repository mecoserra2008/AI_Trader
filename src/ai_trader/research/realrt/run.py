"""TRT-V11-RRBETA-XREG run (REALRT; frozen in the premise commit, executed once after registration and the ledger entries).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name realrt --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.realrt.run

Registered statistic: b = the DFII10 coefficient in v ~ 1 + x + es + t (common.py's module doc), per cell. Lines per cell = the
widest centred q025 / q975 over four families (x shifted by every admissible 104 .. n - 104 weeks; planted zero-beta worlds with
V11's residual after the controls re-drawn in 8-week blocks; the 8-week block bootstrap of the rows centred on b; x reordered in
52-week blocks), 2,000 draws each. llm_in_sample supports iff b_IS > hi_IS and b > 0 in at least two of P1, P2, P3; contradicts iff
b_IS < lo_IS. clean_holdout supports iff IS supports and b_HO > hi_HO; contradicts iff b_HO < lo_HO. Arms carry no verdict weight.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import common as C


def gate() -> tuple[dict, pd.DataFrame]:
    pr = C.load("premise.json")
    if not pr.get("all_pass"):
        raise SystemExit(f"REALRT: premise checks did not pass (RB-1): {[k for k, v in pr['checks'].items() if not v]}")
    W = pd.read_parquet(C.OUT / "weeks.parquet")
    if C.weeks_sha(W) != pr["weeks_sha16"]:
        raise SystemExit("REALRT: weeks.parquet changed since the premise (RB-1)")
    return pr, W


def cell_stat(v, x, Cm, rng, B=C.N_BOOT) -> dict:
    fams = C.cell_families(v, x, Cm, rng, B=B)
    ln = C.lines(fams)
    b = C.slope(v, x, Cm)
    X = np.column_stack([x, Cm])
    coef = C.ols(v, X)
    r2 = 1.0 - float(((v - X @ coef) ** 2).sum() / ((v - v.mean()) ** 2).sum())
    return {"n": int(len(v)), "b": b, "lo": ln["lo"], "hi": ln["hi"], "per_family": ln["per_family"], **C.pvals(b, fams),
            "hac_t": C.nw_t(X, v, 0, 4), "coef_controls": coef[1:].tolist(), "r2": r2}


def arm(W, sd, rng, cell="IS", **kw) -> dict:
    v, x, Cm, m = C.design(W, cell, sd=sd, **kw)
    if len(v) < 20:
        return {"n": int(len(v))}
    return cell_stat(v, x, Cm, rng)


def four_week(W: pd.DataFrame, sd: dict, rng) -> dict:
    """Non-overlapping 4-week blocks of consecutive IS weeks: y4 = sum ret / sqrt(sum h_prev n), regressors summed."""
    Wi = W[W["cell_IS"]].reset_index(drop=True)
    g = np.arange(len(Wi)) // 4
    keep = pd.Series(g).map(pd.Series(g).value_counts()) == 4
    Wi, g = Wi[keep.to_numpy()], g[keep.to_numpy()]
    Wi = Wi.assign(tv=Wi["h_prev"] * Wi["n"])
    a = Wi.groupby(g)[["ret", "tv", "d_DFII10", "es", "d_T10YIE"]].sum()
    v = (a["ret"] / np.sqrt(a["tv"])).to_numpy()
    x = a["d_DFII10"].to_numpy() / sd["d_DFII10"]
    Cm = C.controls(len(v), a["es"].to_numpy() / sd["es"], a["d_T10YIE"].to_numpy() / sd["d_T10YIE"])
    out = cell_stat(v, x, Cm, rng)
    out["note"] = "blocks of 4 weeks; family units are blocks (shift >= 104 blocks, bootstrap block 8 blocks, blockz 52 blocks)"
    return out


def placebo_splits(v, x, Cm, lens: list[int], b_real: dict) -> dict:
    """Matched placebo splits: rows rolled by every 4th offset and cut into contiguous pieces of the real period lengths; the
    dispersion (sd) of the three piece b's and the count of positive pieces, vs the real periods'."""
    n = len(v)
    real_sd = float(np.std(list(b_real.values()), ddof=1))
    real_pos = sum(1 for z in b_real.values() if z > 0)
    sds, pos = [], []
    for o in range(4, n, 4):
        vv, xx, cc = np.roll(v, o), np.roll(x, o), np.roll(Cm, o, axis=0)
        bs, a = [], 0
        for L in lens:
            bs.append(C.slope(vv[a: a + L], xx[a: a + L], cc[a: a + L]))
            a += L
        sds.append(float(np.std(bs, ddof=1)))
        pos.append(sum(1 for z in bs if z > 0))
    sds, pos = np.array(sds), np.array(pos)
    return {"real_sd_of_period_b": real_sd, "placebo_sd_q50": C.q(sds, 0.5), "placebo_sd_q95": C.q(sds, 0.95),
            "p_sd_ge_real": float((sds >= real_sd).mean()), "real_n_positive": real_pos,
            "placebo_share_n_positive_ge_real": float((pos >= real_pos).mean()), "n_offsets": int(len(sds))}


def sleeves(rng) -> dict:
    """Descriptive, 2021-26H1 (v1c's IS weeks, Mon..Sun, MACRODEC's stored innovations = Friday-close changes): each sleeve's
    standardised week (MACRODEC's week_std) on DFII10 with ES and T10YIE controls (regressors scaled by their own sd on the rows)."""
    from ai_trader.research.macrodec import common as MD

    wk = MD.v1c_weeks()
    Z = pd.read_parquet(MD.OUT / "innovations.parquet")
    Z.index = MD.ns_index(Z.index)
    Z = Z.reindex(wk.index)
    ys = {"crypto": MD.week_std(wk["contrib_CRYPTO"]), "futures": MD.week_std(wk["contrib_FUT"]),
          "book_net": MD.week_std(wk["contrib_CRYPTO"] + wk["contrib_FUT"])}
    out = {}
    for k, y in ys.items():
        m = (wk["seg"] == "IS").to_numpy() & np.isfinite(y.to_numpy()) & Z[["DFII10", "ES", "T10YIE"]].notna().all(axis=1).to_numpy()
        v = y.to_numpy()[m]
        x = Z["DFII10"].to_numpy()[m]
        x = x / x.std(ddof=1)
        e, t = Z["ES"].to_numpy()[m], Z["T10YIE"].to_numpy()[m]
        Cm = C.controls(int(m.sum()), e / e.std(ddof=1), t / t.std(ddof=1))
        X = np.column_stack([x, Cm])
        out[k] = {"n": int(m.sum()), "b": C.slope(v, x, Cm), "hac_t": C.nw_t(X, v, 0, 4)}
    return out


def main() -> dict:
    t0 = time.time()
    pr, W = gate()
    rng = np.random.default_rng(C.SEED + 1)
    sd = C.sds(W)
    res = {"version": C.VERSION, "premise_weeks_sha16": pr["weeks_sha16"], "sd_IS": sd, "cells": {}}
    for cell in C.CELLS:
        v, x, Cm, m = C.design(W, cell, sd=sd)
        res["cells"][cell] = cell_stat(v, x, Cm, rng)
        C.log("[cell]", cell, round(res["cells"][cell]["b"], 4), round(res["cells"][cell]["lo"], 4), round(res["cells"][cell]["hi"], 4))
    c = res["cells"]
    b_per = {p: c[p]["b"] for p in C.PERIODS}
    v_is = C.verdict_is(c["IS"]["b"], b_per, c["IS"])
    v_ho = C.verdict_ho(v_is, c["HO"]["b"], c["HO"])
    res["verdicts"] = {"llm_in_sample": v_is, "clean_holdout": v_ho}
    res["holm_IS"] = {"TRT-V11-RRBETA-XREG": c["IS"]["p_hi"]}
    # ---------------------------------------------------------------- arms (no verdict weight)
    A = {}
    A["fri_close"] = {cl: arm(W, sd, rng, cl, x="d_DFII10_fri", ctrl=("es", "d_T10YIE_fri")) for cl in ("IS", "P1", "P2", "P3", "HO")}
    A["raw_logret"] = {cl: arm(W, sd, rng, cl, y="ret") for cl in ("IS", "P1", "P2", "P3")}
    A["dgs10_es"] = {cl: arm(W, sd, rng, cl, x="d_DGS10", ctrl=("es",)) for cl in ("IS", "P1", "P2", "P3")}
    A["t10yie_es"] = {cl: arm(W, sd, rng, cl, x="d_T10YIE", ctrl=("es",)) for cl in ("IS", "P1", "P2", "P3")}
    A["dfii10_es_only"] = {cl: arm(W, sd, rng, cl, x="d_DFII10", ctrl=("es",)) for cl in ("IS", "P1", "P2", "P3")}
    classes = sorted({k[2:] for k in W.columns if k.startswith("v_")})
    A["class"] = {k: {cl: arm(W, sd, rng, cl, y=f"v_{k}") for cl in ("IS", "P1", "P2", "P3")} for k in classes}
    A["four_week"] = four_week(W, sd, rng)
    t_ = pd.DatetimeIndex(W["t"])
    for nm, yrs in (("ex_2022", (2022,)), ("ex_2008", (2008,)), ("ex_2008_2022", (2008, 2022))):
        W2 = W.copy()
        W2["cell_IS"] = W["cell_IS"].to_numpy() & ~np.isin(t_.year, yrs)
        A[nm] = arm(W2, sd, rng, "IS")
    by_year = {}
    for y in range(2005, 2027):
        mm = W["cell_IS"].to_numpy() & (t_.year == y)
        if mm.sum() >= 20:
            W2 = W.copy()
            W2["cell_IS"] = mm
            v, x, Cm, _ = C.design(W2, "IS", sd=sd)
            by_year[str(y)] = {"n": int(len(v)), "b": C.slope(v, x, Cm)}
    A["by_year"] = by_year
    v, x, Cm, m = C.design(W, "IS", sd=sd)
    Wi = W[m].reset_index(drop=True)
    tt = pd.DatetimeIndex(Wi["t"])
    for nm, (a, b) in (("P3a_2019_20", ("2019-01-01", "2020-12-31")), ("P3b_2021_26H1", ("2021-01-01", "2026-06-30"))):
        mk = np.asarray((tt >= pd.Timestamp(a)) & (tt <= pd.Timestamp(b)))
        A[nm] = {"n": int(mk.sum()), "b": C.slope(v[mk], x[mk], Cm[mk])}
    roll = []
    for e in range(156, len(v) + 1, 4):
        roll.append(C.slope(v[e - 156: e], x[e - 156: e], Cm[e - 156: e]))
    A["rolling_156w"] = {"q10": C.q(roll, 0.1), "q50": C.q(roll, 0.5), "q90": C.q(roll, 0.9), "share_pos": float(np.mean(np.array(roll) > 0)),
                         "n": len(roll)}
    lens = [int(Wi[f"cell_{p}"].sum()) for p in C.PERIODS]
    A["placebo_splits"] = placebo_splits(v, x, Cm, lens, b_per)
    A["sleeves_2021_26"] = sleeves(rng)
    res["arms"] = A
    res["secs"] = round(time.time() - t0, 1)
    C.save("res.json", res)
    C.log("[run]", res["verdicts"], {p: round(b_per[p], 4) for p in b_per}, res["secs"])
    return res


if __name__ == "__main__":
    main()
