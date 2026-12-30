"""TRT-V11-MKT (block TRENDHS in research/hypotheses.yaml; code frozen at the premise commit). RB-1: refuses to start unless
data/research/trendhs/premise.json exists with all_pass true.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name trendhs --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.trendhs.run

IS (llm_in_sample): per-market Sharpe of the official V11's daily net contribution in 2005-01-04 .. 2015-12-31 vs
2016-01-01 .. 2026-06-30 across the eligible markets (common.eligible): raw Spearman and the partial (residuals on [group
dummies, vov, mean |forecast|] within each half), market and class-block bootstraps, permutation p, Fisher companions;
common.is_rule. HO (clean_holdout): IS full-period per-market Sharpe vs 2026-07-01 .. 2026-12-22 (frozen cache end), units
with >= 60 active HO sessions; common.rank_test. Overall: supports iff both segments pass; contradicts iff either segment's
contra condition holds; else inconclusive. Arms are reported with their own labels, never the verdict.
"""

from __future__ import annotations

import numpy as np

from . import common as C
from . import panel as P


def _sh(tab: dict, units: list) -> np.ndarray:
    return np.array([tab[n]["sharpe"] for n in units], float)


def v0_tables(units: list) -> dict:
    """V0 arm: per-market net Sharpe of TRENDSR's stored V0 book in each half (same row rule: from the first session with a
    position held into it, zeros kept)."""
    d, names, frac, N = P.v0_inst()
    T, K = frac.shape
    held = np.zeros((T, K), bool)
    held[1:] = np.nan_to_num(N[:-1]) != 0
    out = {}
    for h, (lo, hi) in (("H1", C.H1), ("H2", C.H2), ("IS", (C.IS0, C.IS1)), ("HO", C.HO)):
        out[h] = {}
        for n in units:
            if n not in names:
                continue
            k = names.index(n)
            last = int(np.flatnonzero(np.isfinite(frac[:, k]))[-1]) if np.isfinite(frac[:, k]).any() else -1
            rows = C.market_rows(d, held[:, k], last, lo, hi)
            x = np.nan_to_num(frac[rows, k])
            out[h][n] = {"sharpe": C.sharpe(x) if len(rows) else None, "active": int(held[rows, k].sum()) if len(rows) else 0}
    return out


def weekly(Pf: dict, units: list) -> dict:
    out = {}
    T, K = Pf["inst"].shape
    held = np.zeros((T, K), bool)
    held[1:] = Pf["N"][:-1] != 0
    for h, (lo, hi) in (("H1", C.H1), ("H2", C.H2)):
        out[h] = {}
        for n in units:
            k = Pf["names"].index(n)
            hb = np.flatnonzero(Pf["has_bar"][:, k])
            rows = C.market_rows(Pf["dates"], held[:, k], int(hb[-1]), lo, hi)
            out[h][n] = C.weekly_sharpe(Pf["dates"][rows], Pf["inst"][rows, k])
    return out


def run() -> dict:
    pr = C.gate()
    Pf = P.official("frozen")
    tabs = P.tables(Pf, {"H1": C.H1, "H2": C.H2, "IS": (C.IS0, C.IS1), "HO": C.HO})
    groups = {n: C.GROUP.get(c, c) for n, c in zip(Pf["names"], Pf["cls"], strict=True)}
    units = C.eligible(tabs, outcome=True)
    assert units == pr["c"]["units"], "eligible units differ from the premise's"
    X1, X2, g = C.controls(tabs, units, groups)
    s1, s2 = _sh(tabs["H1"], units), _sh(tabs["H2"], units)
    prim = C.halves_test(s1, s2, X1, X2, g)
    rule = C.is_rule(prim)
    ho_units = [n for n in units if tabs["HO"][n]["active"] >= C.MIN_ACTIVE_HO and tabs["HO"][n]["sharpe"] is not None]
    ho = C.rank_test(_sh(tabs["IS"], ho_units), _sh(tabs["HO"], ho_units), seed=C.SEED + 100)
    overall = ("supports" if (rule["pass"] and ho["pass"]) else "contradicts" if (rule["contra"] or ho["contra"]) else "inconclusive")
    res = {"ts": C.iso_now(), "units": units, "groups": {n: groups[n] for n in units}, "primary": prim, "is_rule": rule, "ho_units": ho_units, "ho": ho,
           "verdict_IS": rule["verdict"], "verdict_HO": ho["verdict"], "verdict": overall,
           "per_market": {n: {h: tabs[h][n] for h in ("H1", "H2", "IS", "HO")} | {"group": groups[n]} for n in Pf["names"]}}
    arms = {}
    nD = X1.shape[1] - 2
    arms["partial_dummies_only"] = C.partial(s1, X1[:, :nD], s2, X2[:, :nD])
    arms["partial_vov_fc_only"] = C.partial(s1, X1[:, nD:], s2, X2[:, nD:])
    arms["per_group"] = {}
    for gg in sorted(set(g.tolist())):
        m = g == gg
        arms["per_group"][gg] = {"n": int(m.sum()), "rho": C.spearman(s1[m], s2[m]) if m.sum() >= 5 else None,
                                 "mean_H1": float(np.mean(s1[m])), "mean_H2": float(np.mean(s2[m])), "mean_IS": float(np.mean(_sh(tabs["IS"], list(np.array(units)[m]))))}
    gm = sorted(arms["per_group"])
    arms["group_means_spearman"] = C.spearman([arms["per_group"][x]["mean_H1"] for x in gm], [arms["per_group"][x]["mean_H2"] for x in gm])
    w = weekly(Pf, units)
    w1, w2 = np.array([w["H1"][n] for n in units]), np.array([w["H2"][n] for n in units])
    wt = C.halves_test(w1, w2, X1, X2, g, seed=C.SEED + 200)
    arms["weekly"] = {"test": wt, "rule": C.is_rule(wt)}
    v0 = v0_tables(units)
    vu = [n for n in units if n in v0["H1"] and v0["H1"][n]["sharpe"] is not None and v0["H2"][n]["sharpe"] is not None]
    ix = [units.index(n) for n in vu]
    vt = C.halves_test(_sh(v0["H1"], vu), _sh(v0["H2"], vu), X1[ix], X2[ix], g[ix], seed=C.SEED + 210)
    arms["V0"] = {"units": len(vu), "test": vt, "rule": C.is_rule(vt), "per_market": {n: {h: v0[h][n] for h in v0} for n in vu}}
    vho = [n for n in vu if v0["HO"][n]["sharpe"] is not None and v0["HO"][n]["active"] >= C.MIN_ACTIVE_HO]
    arms["V0_HO"] = C.rank_test(_sh(v0["IS"], vho), _sh(v0["HO"], vho), seed=C.SEED + 220)
    ru = [i for i, n in enumerate(units) if n not in C.ROLL_EXCLUDE]
    rt = C.halves_test(s1[ru], s2[ru], X1[ru], X2[ru], g[ru], seed=C.SEED + 230)
    arms["roll_exclude"] = {"excluded": [n for n in units if n in C.ROLL_EXCLUDE], "test": rt, "rule": C.is_rule(rt)}
    arms["HO_vs_H2_ranks"] = C.rank_test(_sh(tabs["H2"], ho_units), _sh(tabs["HO"], ho_units), seed=C.SEED + 240)
    wide = [n for n in Pf["names"] if tabs["IS"][n]["active"] >= C.MIN_ACTIVE_HALF and tabs["HO"][n]["active"] >= C.MIN_ACTIVE_HO
            and tabs["IS"][n]["sharpe"] is not None and tabs["HO"][n]["sharpe"] is not None]
    arms["HO_wide_units"] = {"units": wide, "test": C.rank_test(_sh(tabs["IS"], wide), _sh(tabs["HO"], wide), seed=C.SEED + 250)}
    res["arms"] = arms
    C.save("res_mkt.json", res)
    C.log("IS", rule, "HO", {k: ho.get(k) for k in ("n", "rho", "decisive_p", "verdict")}, "overall", overall)
    return res


if __name__ == "__main__":
    run()
