"""SWEEP runs (registered block SWEEP). Every run refuses to start before premise.json has all_pass (RB-1).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name sweep --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.sweep.run trt|liq|cluster|osa|d3|take

Each step writes data/research/sweep/res_<step>.json with the registered statistic, its part rules and the arms.
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import polars as pl

from ai_trader.research.sweep import common as C
from ai_trader.research.sweep import data as DT


def _decisive(parts: dict, key: str) -> float | None:
    v = [parts[p].get(key) for p in ("A", "B")]
    return None if any(x is None for x in v) else float(max(v))


def _verdict(parts: dict, key: str, key_a: str) -> dict:
    v, seg = C.overall(parts)
    return {"verdict": v, "segment_verdicts": seg, "pass_": all(parts[p].get("pass") for p in ("A", "B")), "contra": any(parts[p].get("contra") for p in ("A", "B")),
            "decisive_p": _decisive(parts, key), "decisive_p_analytic": _decisive(parts, key_a)}


def _fe_parts(df: pl.DataFrame, y: str, flag: str, h0: float, mat: float, seed: int, lower: bool = True) -> dict:
    out = {}
    for k, p in enumerate(("A", "B")):
        g = df.filter((pl.col("part") == p) & pl.col(y).is_finite())
        s, h, na, no = C.within_parts(g[y].to_numpy(), g[flag].to_numpy(), g["sd"].to_numpy())
        r = (C.test_lower if lower else C.test_upper)(s, h, h0, mat, seed=seed + k)
        r.update(symbol_days=len(h), n_flag=int(na.sum()), n_other=int(no.sum()), symbols=int(g.filter(pl.col(flag))["symbol"].n_unique()))
        out[p] = r
    return out


# ============================================================================ TRT-SWEEP-SHARE
def _mats(fl: pl.DataFrame, units: list[str], part: str, val: str, cnt: str | None = None):
    g = fl.filter((pl.col("part") == part) & pl.col("symbol").is_in(units))
    ds = sorted(g["day"].unique().to_list())
    ui, di = {u: k for k, u in enumerate(units)}, {d: k for k, d in enumerate(ds)}
    agg = g.group_by("symbol", "day").agg(pl.col(val).cast(pl.Float64).sum().alias("s"), (pl.len() if cnt is None else pl.col(cnt).sum()).alias("n"))
    S, N = np.zeros((len(units), len(ds))), np.zeros((len(units), len(ds)))
    r = np.array([ui[u] for u in agg["symbol"].to_list()], np.int64)
    c = np.array([di[d] for d in agg["day"].to_list()], np.int64)
    np.add.at(S, (r, c), agg["s"].to_numpy().astype(float))
    np.add.at(N, (r, c), agg["n"].to_numpy().astype(float))
    return S, N


def trt(F: pl.DataFrame) -> dict:
    from ai_trader.research.costaud.premise import session_of
    from ai_trader.research.costsess.common import crypto_session
    from ai_trader.research.microrep.common import spearman_trait

    cr = DT.crypto(F)
    fl = cr.filter(pl.col("filled"))
    per = fl.group_by("symbol", "part").agg(pl.len().alias("n"), pl.col("sw").sum().alias("s"))
    wide = per.pivot(on="part", index="symbol", values=["n", "s"]).fill_null(0)
    units = sorted(wide.filter((pl.col("n_A") >= C.MIN_FILLS) & (pl.col("n_B") >= C.MIN_FILLS))["symbol"].to_list())
    W = wide.filter(pl.col("symbol").is_in(units)).sort("symbol")
    shA, shB = (W["s_A"] / W["n_A"]).to_numpy(), (W["s_B"] / W["n_B"]).to_numpy()
    ca = (cr.filter((pl.col("part") == "A") & pl.col("cost").is_finite() & pl.col("symbol").is_in(units))
          .group_by("symbol").agg(pl.col("cost").mean().alias("c"), pl.col("tier").mode().sort().first().alias("tier")).sort("symbol"))
    assert ca["symbol"].to_list() == units
    costA, tierA = ca["c"].to_numpy(), ca["tier"].to_numpy()
    SA, NA = _mats(fl, units, "A", "sw")
    SB, NB = _mats(fl, units, "B", "sw")
    crc = cr.filter(pl.col("cost").is_finite())
    CsA, CnA = _mats(crc, units, "A", "cost")
    t = C.trait_test(shA, shB, costA, tierA, SA, NA, SB, NB, CsA, CnA, seed=C.SEED + 1)
    v = C.trait_verdict(t)
    res = {"primary": t, "units": units, "shares": {"A": shA.tolist(), "B": shB.tolist()}, "costA": costA.tolist(), "tierA": tierA.tolist()} | v
    res["decisive_p_analytic"] = max(x for x in (t["rho_fisher_p_le_bar"], t["partial_fisher_p_le_0"]) if x is not None) if t["rho_fisher_p_le_bar"] is not None else None
    res["describe"] = {"share_A_quartiles": np.percentile(shA, [25, 50, 75]).tolist(), "share_B_quartiles": np.percentile(shB, [25, 50, 75]).tolist(),
                       "spearman_costA_shareA": C.spearman(costA, shA), "spearman_costA_shareB": C.spearman(costA, shB)}
    arms = {}
    # per-symbol penalty D_i persistence (VAR)
    m = fl.filter(pl.col("mark60").is_finite())
    Ds = {}
    for p in ("A", "B"):
        d = {}
        for (sym,), g in m.filter(pl.col("part") == p).group_by(["symbol"]):
            s, h, na, no = C.within_parts(g["mark60"].to_numpy(), g["sw"].to_numpy(), g["sd"].to_numpy())
            if na.sum() >= 10 and no.sum() >= 10 and h.sum() > 0:
                d[str(sym)] = float(s.sum() / h.sum())
        Ds[p] = d
    pu = sorted(set(Ds["A"]) & set(Ds["B"]))
    arms["penalty_persistence"] = spearman_trait([Ds["A"][u] for u in pu], [Ds["B"][u] for u in pu], C.LOW_BAR, seed=C.SEED + 3) | {"units": len(pu)}
    # 30 s adverse-candle window share (EXECCOST's fill_adv) as the trait
    per2 = fl.group_by("symbol", "part").agg(pl.col("fill_adv").mean().alias("sh")).pivot(on="part", index="symbol", values="sh")
    q = per2.filter(pl.col("symbol").is_in(units)).sort("symbol")
    arms["fill_adv_window_share"] = spearman_trait(q["A"].to_numpy(), q["B"].to_numpy(), C.LOW_BAR, seed=C.SEED + 5)
    # forecast MAE of the Part A share against the Part A tier share (COSTTRT's arm)
    tsh = fl.filter(pl.col("part") == "A").group_by("tier").agg(pl.col("sw").mean().alias("t"))
    tmap = dict(zip(tsh["tier"].to_list(), tsh["t"].to_list(), strict=True))
    arms["mae_vs_tier"] = C.mae_ratio_units(shA, shB, np.array([tmap.get(int(x), np.nan) for x in tierA]), seed=C.SEED + 7)
    # per tier (descriptive)
    arms["by_tier"] = {name: {"n": int((tierA == k).sum()), "rho": C.spearman(shA[tierA == k], shB[tierA == k])} for k, name in enumerate(C.TIER_NAMES)}
    # sessions (VAR; COST-SESS predicts none): crypto Asia vs US; TradFi stock / ETF cash vs off-hours
    fs = fl.with_columns(pl.Series("sess", crypto_session(fl["t"].to_numpy())))
    sess = {}
    for p in ("A", "B"):
        sess[p] = {}
        for s in ("asia", "us"):
            g = fs.filter((pl.col("part") == p) & (pl.col("sess") == s))
            k_, n_ = int(g["sw"].sum()), g.height
            sess[p][s] = {"fills": n_, "share": k_ / n_ if n_ else None, "wilson95": C.wilson(k_, n_)}
        g = fs.filter(pl.col("part") == p).filter(pl.col("sess").is_in(["asia", "us"])).group_by("symbol", "sess").agg(pl.len().alias("n"), pl.col("sw").mean().alias("sh"))
        w = g.filter(pl.col("n") >= C.MIN_FILLS).pivot(on="sess", index="symbol", values="sh").drop_nulls()
        sess[p]["per_symbol_asia_vs_us_spearman"] = {"n": w.height, "rho": C.spearman(w["asia"].to_numpy(), w["us"].to_numpy()) if w.height and "asia" in w.columns and "us" in w.columns else None}
    tf = DT.tradfi_se(F).filter(pl.col("filled"))
    tfs = {}
    if tf.height:
        tf = tf.with_columns(pl.Series("ss", session_of(tf["t"].to_numpy())))
        for p in ("A", "B"):
            tfs[p] = {}
            for name, cond in (("cash", pl.col("ss") == "us_cash"), ("off", pl.col("ss") != "us_cash")):
                g = tf.filter((pl.col("part") == p) & cond)
                k_, n_ = int(g["sw"].sum()), g.height
                tfs[p][name] = {"fills": n_, "share": k_ / n_ if n_ else None, "wilson95": C.wilson(k_, n_)}
    arms["sessions"] = {"crypto": sess, "tradfi_stock_etf": tfs}
    res["arms"] = arms
    return res


# ============================================================================ MEC-SWEEP-LIQ
def liq(F: pl.DataFrame) -> dict:
    cl = DT.clusters()
    L = DT.liq_labels(F, cl)
    Pi = DT.print_in_candle(F)
    G = F.join(L, on=["symbol", "i", "side"], how="inner").join(Pi, on=["symbol", "i", "side"], how="left").with_columns(pl.col("print_in").fill_null(False))
    cr = DT.crypto(G)
    prim = _fe_parts(cr, "mark60", "liq", C.H0_LIQ, C.MAT_LIQ, C.SEED + 11)
    res = {"primary": prim} | _verdict(prim, "p_ge_h0", "p_ge_h0_analytic")
    arms = {f"h{h}": _fe_parts(cr, f"mark{h}", "liq", C.H0_LIQ, C.MAT_LIQ, C.SEED + 13 + h) for h in (30, 300)}
    adv = cr.filter((pl.col("liq_side") == "adverse") | ~pl.col("liq")).with_columns((pl.col("liq_side") == "adverse").fill_null(False).alias("fl"))
    same = cr.filter((pl.col("liq_side") == "same") | ~pl.col("liq")).with_columns((pl.col("liq_side") == "same").fill_null(False).alias("fl"))
    arms["cluster_side_adverse"] = _fe_parts(adv, "mark60", "fl", C.H0_LIQ, C.MAT_LIQ, C.SEED + 17)
    arms["cluster_side_same"] = _fe_parts(same, "mark60", "fl", C.H0_LIQ, C.MAT_LIQ, C.SEED + 19)
    arms["after60_vs_neither"] = _fe_parts(cr.filter(~pl.col("liq")), "mark60", "after60", C.H0_LIQ, C.MAT_LIQ, C.SEED + 23)
    arms["sweep_fill_with_print_vs_without"] = _fe_parts(cr.filter(pl.col("sw")), "mark60", "print_in", C.H0_LIQ, C.MAT_LIQ, C.SEED + 29)
    tf = DT.tradfi_se(G)
    arms["tradfi_stock_etf"] = _fe_parts(tf, "mark60", "liq", C.H0_LIQ, C.MAT_LIQ, C.SEED + 31) if tf.filter(pl.col("liq")).height else None
    scale = C.load("premise.json")["c_dchecks"]["touch_scale"]["ratio"]
    per = {}
    for p in ("A", "B"):
        g = cr.filter((pl.col("part") == p) & pl.col("mark60").is_finite())
        sh = float(g["liq"].mean()) if g.height else None
        D = prim[p].get("mean")
        per[p] = {"share_fills_in_cluster": sh, "cost_per_average_fill_bp": sh * D if (sh is not None and D is not None) else None,
                  "touch_scaled_bp": sh * D * scale if (sh is not None and D is not None) else None,
                  "sweep_share_in_cluster": float(g.filter(pl.col("liq"))["sw"].mean()) if g.filter(pl.col("liq")).height else None,
                  "sweep_share_outside": float(g.filter(~pl.col("liq"))["sw"].mean()) if g.filter(~pl.col("liq")).height else None}
    res.update(arms=arms, per_fill=per, touch_scale=scale)
    return res


# ============================================================================ MEC-AS1-CLUSTER
def _or_tables(g: pl.DataFrame, exp, ref) -> pl.DataFrame:
    g = g.with_columns(exp.alias("E"), ref.alias("R")).filter(pl.col("E") | pl.col("R"))
    return g.group_by("sd").agg((pl.col("sw") & pl.col("E")).sum().alias("a"), (~pl.col("sw") & pl.col("E")).sum().alias("b"),
                                (pl.col("sw") & pl.col("R")).sum().alias("c"), (~pl.col("sw") & pl.col("R")).sum().alias("d"))


def _or_parts(df: pl.DataFrame, exp, ref, seed: int, h0: float = C.H0_OR, mat: float = C.MAT_OR, up: bool = True) -> dict:
    out = {}
    for k, p in enumerate(("A", "B")):
        t = _or_tables(df.filter(pl.col("part") == p), exp, ref)
        a, b, c, d = (t[x].to_numpy() for x in ("a", "b", "c", "d"))
        m = C.mh_or(a, b, c, d)
        dr = C.boot_or_strata(a, b, c, d, seed=seed + k)
        r = C.draw_test(m["or"], dr, h0, mat, up, se_ln=m["se_ln"])
        cl = C.cl_or(a, a + b, c + d, a + c)
        r.update(mh=m, cond_logit=cl, exposed=int((a + b).sum()), reference=int((c + d).sum()), exposed_sweeps=int(a.sum()), reference_sweeps=int(c.sum()),
                 rate_exposed=float(a.sum() / max((a + b).sum(), 1)), rate_reference=float(c.sum() / max((c + d).sum(), 1)))
        if cl["or"] and cl["se_ln"]:
            from scipy.stats import norm

            z0 = (math.log(cl["or"]) - math.log(h0)) / cl["se_ln"]
            r["p_h0_analytic_cond_logit"] = float(norm.sf(z0)) if up else float(norm.cdf(z0))
        out[p] = r
    return out


def cluster(F: pl.DataFrame) -> dict:
    cr = DT.crypto(F)
    prim = _or_parts(cr, pl.col("k_adv") >= 2, pl.col("k_adv") == 0, C.SEED + 41)
    res = {"primary": prim} | _verdict(prim, "p_h0", "p_h0_analytic")
    arms = {"exactly_one_vs_none": _or_parts(cr, pl.col("k_adv") == 1, pl.col("k_adv") == 0, C.SEED + 43),
            "supportive_two_plus_vs_none": _or_parts(cr, pl.col("k_sup") >= 2, pl.col("k_sup") == 0, C.SEED + 47),
            "last_30s_any_vs_none": _or_parts(cr, pl.col("k30") >= 1, pl.col("k30") == 0, C.SEED + 53),
            "by_tier": {name: _or_parts(cr.filter(pl.col("tier") == k), pl.col("k_adv") >= 2, pl.col("k_adv") == 0, C.SEED + 59 + k) for k, name in enumerate(C.TIER_NAMES)}}
    tf = DT.tradfi_se(F)
    arms["tradfi_stock_etf"] = _or_parts(tf, pl.col("k_adv") >= 2, pl.col("k_adv") == 0, C.SEED + 67) if tf.height else None
    res["arms"] = arms
    return res


# ============================================================================ OSA-SWEEP-OWN
def osa_table(cr: pl.DataFrame, part: str, k: int) -> pl.DataFrame:
    """Eligible target symbol-days of one part: y = the day's sweep share (>= 10 fills), own = the pooled share over calendar
    days d - k .. d - 1 inside the part (>= 10 fills there), tier_ref = the Part A pooled share of the symbol-day's modal tier;
    cost_y / cost_own / cost_ref likewise for the mean decision-side peg cost (all decision-sides with a finite cost)."""
    fl = cr.filter(pl.col("filled"))
    tA = fl.filter(pl.col("part") == "A").group_by("tier").agg(pl.col("sw").mean().alias("tier_ref"))
    cA = cr.filter((pl.col("part") == "A") & pl.col("cost").is_finite()).group_by("tier").agg(pl.col("cost").mean().alias("cost_ref"))
    g = (fl.filter(pl.col("part") == part).group_by("symbol", "day").agg(pl.len().alias("n"), pl.col("sw").sum().alias("s"), pl.col("tier").mode().sort().first().alias("tier")))
    cc = cr.filter((pl.col("part") == part) & pl.col("cost").is_finite()).group_by("symbol", "day").agg(pl.col("cost").sum().alias("cs"), pl.len().alias("cn"))
    g = g.join(cc, on=["symbol", "day"], how="left").with_columns(pl.col("cs").fill_null(0.0), pl.col("cn").fill_null(0)).sort("symbol", "day")
    lo = int(cr.filter(pl.col("part") == part)["day"].min())
    out = []
    for (sym,), h in g.group_by(["symbol"], maintain_order=True):
        d = h["day"].to_numpy()
        own, nn = C.trailing_share(d, h["s"].to_numpy(), h["n"].to_numpy(), k, lo)
        cown, cnn = C.trailing_share(d, h["cs"].to_numpy(), h["cn"].to_numpy().astype(float), k, lo)
        out.append(h.with_columns(pl.Series("own", own), pl.Series("nn", nn), pl.Series("cost_own", cown), pl.Series("cnn", cnn)))
    T = pl.concat(out).join(tA, on="tier", how="left").join(cA, on="tier", how="left")
    T = T.with_columns((pl.col("s") / pl.col("n")).alias("y"), (pl.col("cs") / pl.col("cn")).alias("cost_y"))
    return T.filter((pl.col("n") >= C.MIN_DAY_FILLS) & (pl.col("nn") >= C.MIN_TRAIL_FILLS) & pl.col("own").is_finite() & pl.col("tier_ref").is_finite())


def _mae_parts(Ts: dict, own: str, ref: str, y: str, seed: int) -> dict:
    out = {}
    for k, p in enumerate(("A", "B")):
        T = Ts[p].filter(pl.col(own).is_finite() & pl.col(ref).is_finite() & pl.col(y).is_finite())
        r, dr, info = C.mae_ratio_days((T[y] - T[own]).to_numpy(), (T[y] - T[ref]).to_numpy(), T["day"].to_numpy(), seed=seed + k)
        out[p] = C.draw_test(r, dr, C.H0_MAE, C.MAT_MAE, up=False, se_ln=info["se_delta"], log_scale=False) | info | {"symbols": int(T["symbol"].n_unique())}
    return out


def osa(F: pl.DataFrame) -> dict:
    cr = DT.crypto(F)
    Ts = {p: osa_table(cr, p, C.TRAIL) for p in ("A", "B")}
    prim = _mae_parts(Ts, "own", "tier_ref", "y", C.SEED + 71)
    res = {"primary": prim} | _verdict(prim, "p_h0", "p_h0_analytic")
    arms = {}
    for k in C.TRAIL_ARMS:
        Tk = {p: osa_table(cr, p, k) for p in ("A", "B")}
        arms[f"trailing_{k}d"] = _mae_parts(Tk, "own", "tier_ref", "y", C.SEED + 73 + k)
    # the monthly-refresh analogue: trailing 3 days against the symbol's own Part A share (Part B targets only)
    fl = cr.filter(pl.col("filled") & (pl.col("part") == "A")).group_by("symbol").agg(pl.col("sw").mean().alias("shA"), pl.len().alias("nA"))
    TB = Ts["B"].join(fl.filter(pl.col("nA") >= C.MIN_FILLS), on="symbol", how="inner")
    r, dr, info = C.mae_ratio_days((TB["y"] - TB["own"]).to_numpy(), (TB["y"] - TB["shA"]).to_numpy(), TB["day"].to_numpy(), seed=C.SEED + 79)
    arms["own3d_vs_own_partA_share_B"] = C.draw_test(r, dr, C.H0_MAE, C.MAT_MAE, up=False, se_ln=info["se_delta"], log_scale=False) | info
    Tc = {p: Ts[p].filter((pl.col("cn") >= 10) & (pl.col("cnn") >= 10)) for p in ("A", "B")}
    arms["peg_cost_trailing3d_vs_tier"] = _mae_parts(Tc, "cost_own", "cost_ref", "cost_y", C.SEED + 83)
    res["arms"] = arms
    return res


# ============================================================================ MEC-SWEEP-D3
def _rr_mats(g: pl.DataFrame, flag: str, outcome: str = "sw"):
    us = sorted(g["symbol"].unique().to_list())
    ds = sorted(g["day"].unique().to_list())
    ui, di = {u: k for k, u in enumerate(us)}, {d: k for k, d in enumerate(ds)}
    c = g.group_by("symbol", "day").agg((pl.col(outcome) & pl.col(flag)).sum().alias("a"), pl.col(flag).sum().alias("n1"),
                                        (pl.col(outcome) & ~pl.col(flag)).sum().alias("c"), (~pl.col(flag)).sum().alias("n0"))
    r = np.array([ui[u] for u in c["symbol"].to_list()], np.int64)
    k = np.array([di[d] for d in c["day"].to_list()], np.int64)
    out = []
    for col in ("a", "n1", "c", "n0"):
        M = np.zeros((len(us), len(ds)))
        np.add.at(M, (r, k), c[col].to_numpy().astype(float))
        out.append(M)
    return tuple(out) + (c,)


def _rr_parts(G: pl.DataFrame, flag: str, seed: int, outcome: str = "sw") -> dict:
    from ai_trader.research.tfrisk.stats import mh_rr

    out = {}
    for k, p in enumerate(("A", "B")):
        g = G.filter(pl.col("part") == p)
        if g.height == 0 or g[flag].sum() == 0:
            out[p] = {"point": None, "pass": False, "contra": False, "p_h0": None, "p_mat": None}
            continue
        A_, N1, Cc, N0, cells = _rr_mats(g, flag, outcome)
        rr = C.mh_rr_cells(A_.sum(1), N1.sum(1), Cc.sum(1), N0.sum(1))
        dr = C.boot_rr_daymatrix(A_, N1, Cc, N0, seed=seed + k)
        hour = ((g["t"] // C.H1) % 24).cast(pl.Utf8)
        rr_h, se_h = mh_rr(g[outcome].to_numpy(), g[flag].to_numpy(), (g["symbol"] + "|" + hour).to_numpy())
        r = C.draw_test(rr, dr, C.H0_RR, C.MAT_RR, True, se_ln=se_h)
        sdr = C.boot_rr_cells(cells["a"].to_numpy(), cells["n1"].to_numpy(), cells["c"].to_numpy(), cells["n0"].to_numpy(), cells["symbol"].to_numpy(), seed=seed + 50 + k)
        r.update(mh_symbol_hour={"rr": rr_h, "se_ln": se_h}, symbol_day_boot=C.draw_test(rr, sdr, C.H0_RR, C.MAT_RR, True),
                 decision_sides=g.height, elevated=int(g[flag].sum()), elevated_share=float(g[flag].mean()), days=int(g["day"].n_unique()),
                 rate_elevated=float(g.filter(pl.col(flag))[outcome].mean()), rate_other=float(g.filter(~pl.col(flag))[outcome].mean()))
        out[p] = r
    return out


def d3(F: pl.DataFrame) -> dict:
    cr = DT.crypto(F)
    D, cnt = DT.d3_labels(cr)
    G = DT.d3_part(cr.join(D, on=["symbol", "i", "side"], how="inner").filter(pl.col("d3_ok")))
    prim = _rr_parts(G, "el", C.SEED + 91)
    res = {"primary": prim, "labelling": cnt} | _verdict(prim, "p_h0", "p_h0_analytic")
    arms = {"own_coins": _rr_parts(G.filter(pl.col("d3_src") == "own"), "el", C.SEED + 93),
            "fallback_symbols": _rr_parts(G.filter(pl.col("d3_src") == "fallback"), "el", C.SEED + 97)}
    fl = cr.filter(pl.col("filled"))
    Df, _ = DT.d3_labels(fl, at="fmin")
    Gf = DT.d3_part(fl.join(Df, on=["symbol", "i", "side"], how="inner").filter(pl.col("d3_ok")))
    arms["state_at_fill_minute_fills"] = _rr_parts(Gf, "el", C.SEED + 101)
    Gm = G.filter(pl.col("filled"))
    arms["markout_posted_elevated_vs_not"] = _fe_parts(Gm, "mark60", "el", 0.0, -0.3, C.SEED + 103)
    res["arms"] = arms
    return res


# ============================================================================ MON-SWEEP-TAKE
def _saving_parts(J: pl.DataFrame, syms: list[str], col: str, seed: int, part: str = "B") -> dict:
    g = J.filter((pl.col("part") == part) & pl.col("symbol").is_in(syms) & pl.col(col).is_finite())
    if g.height == 0:
        return {"decisions": 0, "pass": False, "contra": False, "p_le_h0": None}
    sd = g.group_by("sd").agg(pl.col(col).sum().alias("s"), pl.len().alias("n"))
    r = C.test_upper(sd["s"].to_numpy(), sd["n"].to_numpy(), C.H0_TAKE, C.MAT_TAKE, seed=seed)
    allp = J.filter(pl.col("part") == part)
    r.update(decisions=g.height, symbol_days=sd.height, symbols=len(syms), all_decision_mean_saving_bp=float(g[col].sum() / max(allp.height, 1)),
             all_decisions=allp.height, fill_rate=float(g["filled"].mean()))
    return r


def take(F: pl.DataFrame) -> dict:
    J = DT.take_frame(F)
    cr = DT.crypto(J)
    rule = DT.take_rule(cr, "A")
    syms = rule.filter(pl.col("switch"))["symbol"].to_list()
    res = {"rule": rule.to_dicts(), "switch_symbols": syms}
    g8 = C.load("premise.json")["g_pilots"]["ip1"]["MON-SWEEP-TAKE_run_gate"]
    if not syms or not g8["run"]:
        res.update(verdict="inconclusive", run=False, pass_=False, contra=False, decisive_p=None, decisive_p_analytic=None, run_gate=g8,
                   note="the premise's run gate failed (switch set below 3 symbols or Part B power below 0.5 at 0.5 bp): closed, not tested (as registered)")
        return res
    B = _saving_parts(cr, syms, "saving", C.SEED + 111)
    ok = bool(B.get("pass") and (B.get("all_decision_mean_saving_bp") or 0) >= 0)
    v = "supports" if ok else "contradicts" if B.get("contra") else "inconclusive"
    res.update(primary={"B": B}, verdict=v, segment_verdicts={"B": v}, run=True, pass_=ok, contra=bool(B.get("contra")),
               decisive_p=B.get("p_le_h0"), decisive_p_analytic=B.get("p_le_h0_analytic"))
    arms = {"partA_rule_sample": _saving_parts(cr, syms, "saving", C.SEED + 115, part="A")}
    tf = DT.tradfi_se(J)
    if tf.height:
        rt = DT.take_rule(tf, "A")
        ts = rt.filter(pl.col("switch"))["symbol"].to_list()
        arms["tradfi_stock_etf"] = {"rule_symbols": rt.height, "switch_symbols": ts} | (_saving_parts(tf, ts, "saving", C.SEED + 117) if ts else {"decisions": 0})
    fsyms = C.load("premise.json")["f_counts"]["MON-SWEEP-TAKE"]["flag_arm_symbols"]
    arms["flag_switch_set"] = {"switch_symbols": fsyms} | (_saving_parts(cr, fsyms, "saving", C.SEED + 119) if fsyms else {"decisions": 0})
    res["arms"] = arms
    return res


STEPS = {"trt": trt, "liq": liq, "cluster": cluster, "osa": osa, "d3": d3, "take": take}


def step(name: str) -> dict:
    C.gate()
    F = DT.base_frame()
    r = STEPS[name](F)
    C.save(f"res_{name}.json", r)
    return r


if __name__ == "__main__":
    r = step(sys.argv[1])
    print(json.dumps(C.jsonable({k: r.get(k) for k in ("verdict", "segment_verdicts", "decisive_p", "decisive_p_analytic", "pass_", "contra", "run")}), indent=1))
