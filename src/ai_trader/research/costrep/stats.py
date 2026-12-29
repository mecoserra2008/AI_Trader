"""COSTREP pass 3: the registered statistics (block COSTREP) from the c1m / spot outputs and COSTAUD's frozen files. Light.
Refuses unless D-COSTREP-0 passed (RB-1).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.costrep.stats
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from ai_trader.research.costaud import common as CA
from ai_trader.research.costaud.premise import session_of
from ai_trader.research.costrep import common as C
from ai_trader.research.costtrt import common as TT


def _load(base, kind: str, columns=None) -> pl.DataFrame:
    fs = sorted((base / kind).glob("*.parquet"))
    return pl.concat([pl.read_parquet(f, columns=columns) for f in fs], how="diagonal_relaxed")


def _fin(c: str) -> pl.Expr:
    return pl.col(c).is_not_null() & pl.col(c).is_not_nan()


# ====================================================================== H-MEC-C1M
def _mean_arm(df: pl.DataFrame, pcol: str = "proxy", tcol: str = "truth") -> dict:
    d = df.filter(_fin(pcol) & _fin(tcol)).with_columns(pl.Series("part", C.part_of(df.filter(_fin(pcol) & _fin(tcol))["t"].to_numpy())))
    out = {}
    for p in ("A", "B"):
        g = (d.filter(pl.col("part") == p).group_by("unit").agg(pl.len().alias("n"), pl.col(pcol).mean().alias("p"), pl.col(tcol).mean().alias("t"),
                                                               pl.col("cls").first(), pl.col("tier").first())
             .filter(pl.col("n") >= C.MIN_DEC).sort("unit"))
        r = C.agreement(g["p"].to_numpy(), g["t"].to_numpy(), "mae", C.MAE_BAR)
        r["decisions"] = int(g["n"].sum())
        r["by_class"] = {k: {"units": int(x.height), "mae": float((x["p"] - x["t"]).abs().mean()), "bias": float((x["p"] - x["t"]).mean()),
                             "rho": C.spearman(x["p"].to_numpy(), x["t"].to_numpy())}
                         for k, x in (("crypto_liquid", g.filter((pl.col("cls") == "crypto") & (pl.col("tier") == 0))),
                                      ("crypto_mid", g.filter((pl.col("cls") == "crypto") & (pl.col("tier") == 1))),
                                      ("crypto_illiquid", g.filter((pl.col("cls") == "crypto") & (pl.col("tier") == 2))),
                                      ("tradfi", g.filter(pl.col("cls") == "tradfi"))) if x.height}
        g2 = g.with_columns((pl.col("p") - pl.col("t")).alias("err"))
        r["worst_units"] = g2.sort(pl.col("err").abs(), descending=True).head(8).select("unit", "n", "p", "t", "err").to_dicts()
        out[p] = r
    return out


def _stop_arm() -> dict:
    T = _load(C.MEAS, "taker", ["symbol", "i", "tier", "cls"])
    T = T.filter(((pl.col("cls") == "crypto") & (pl.col("tier") >= 0)) | (pl.col("cls") == "tradfi"))
    T = T.with_columns(pl.when(pl.col("cls") == "tradfi").then(pl.col("symbol") + "|tf").otherwise(pl.col("symbol") + "|" + pl.col("tier").cast(pl.Utf8)).alias("unit"))
    St = _load(C.MEAS, "stop", ["symbol", "i", "j", "slip"]).filter((pl.col("j") >= 0) & _fin("slip"))
    St = St.join(T.select("symbol", "i", "unit", "tier", "cls"), on=["symbol", "i"], how="inner")
    St = St.with_columns(pl.Series("part", C.part_of(CA.ms(CA.DAY0) + St["j"].to_numpy().astype(np.int64) * CA.S3)))
    Sp = _load(C.C1M, "stop", ["unit", "tier", "cls", "j", "t_trig", "slip"]).filter((pl.col("j") >= 0) & _fin("slip"))
    Sp = Sp.with_columns(pl.Series("part", C.part_of(Sp["t_trig"].to_numpy())))

    def p95(df):
        return df.group_by("unit", "part").agg(pl.len().alias("n"), pl.col("slip").quantile(0.95, "nearest").alias("p95"))

    a, b = p95(St), p95(Sp)
    out = {}
    for p in ("A", "B"):
        j = (a.filter((pl.col("part") == p) & (pl.col("n") >= C.MIN_TRIG)).select("unit", pl.col("n").alias("n_t"), pl.col("p95").alias("t"))
             .join(b.filter((pl.col("part") == p) & (pl.col("n") >= C.MIN_TRIG)).select("unit", pl.col("n").alias("n_p"), pl.col("p95").alias("p")), on="unit")
             .sort("unit"))
        r = C.agreement(j["p"].to_numpy(), j["t"].to_numpy(), "mare", C.MARE_BAR)
        r["triggers_truth"], r["triggers_proxy"] = int(j["n_t"].sum()), int(j["n_p"].sum())
        tiers = {}
        for code, name in list(enumerate(CA.TIER_NAMES)) + [(-9, "tradfi")]:
            ft = St.filter((pl.col("part") == p) & ((pl.col("cls") == "tradfi") if code == -9 else ((pl.col("cls") == "crypto") & (pl.col("tier") == code))))
            fp = Sp.filter((pl.col("part") == p) & ((pl.col("cls") == "tradfi") if code == -9 else ((pl.col("cls") == "crypto") & (pl.col("tier") == code))))
            if ft.height and fp.height:
                tiers[name] = {"p99_truth": float(ft["slip"].quantile(0.99, "nearest")), "p99_proxy": float(fp["slip"].quantile(0.99, "nearest")),
                               "median_truth": float(ft["slip"].median()), "median_proxy": float(fp["slip"].median()),
                               "n_truth": ft.height, "n_proxy": fp.height}
        r["tier_p99"] = tiers
        out[p] = r
    return out


def c1m() -> dict:
    tk = _load(C.C1M, "taker")
    pg = _load(C.C1M, "peg")
    arms = {"taker": _mean_arm(tk), "peg": _mean_arm(pg), "stop": _stop_arm()}
    dec = {k: C.decisive(v) for k, v in arms.items()}
    adj = C.holm(dec)
    verd = {k: C.arm_rule(arms[k], adj[k]) for k in arms}
    if verd["taker"] == "supports" and verd["peg"] == "supports":
        v = "supports"
    elif "contradicts" in (verd["taker"], verd["peg"]):
        v = "contradicts"
    else:
        v = "inconclusive"
    analytic = {k: C.decisive(arms[k], "p_analytic") for k in arms}
    rec = {"taker_prev_minute": _mean_arm(tk, "proxy_prev"),
           "peg_fill_rate": {p: x for p, x in _mean_arm(pg.with_columns(pl.col("fill_truth").alias("ft")), "fill_proxy", "ft").items()}}
    return {"arms": arms, "decisive": dec, "holm": adj, "arm_verdicts": verd, "verdict": v, "analytic_decisive": analytic,
            "p_id": max(adj["taker"], adj["peg"]) if adj["taker"] is not None and adj["peg"] is not None else None,
            "p_id_analytic": max(analytic["taker"], analytic["peg"]) if analytic["taker"] is not None and analytic["peg"] is not None else None,
            "recorded": rec}


# ====================================================================== shared: clustered mean test vs 1.3
def _peg_test(df: pl.DataFrame, col: str = "cost") -> dict:
    d = df.filter(_fin(col))
    d = d.with_columns(pl.Series("part", C.part_of(d["t"].to_numpy())), (pl.col("t") // C.MS_D).alias("day"))
    out = {}
    for p in ("A", "B"):
        g = d.filter(pl.col("part") == p)
        r = C.t_test(C.cluster2_mean(g[col].to_numpy(), g["day"].to_numpy(), g["symbol"].to_numpy()), C.PEG_SLIP)
        r["median"] = float(g[col].median()) if g.height else None
        r["fill"] = float(g["filled"].cast(pl.Float64).mean()) if g.height else None
        out[p] = {k: v for k, v in r.items()}
    pg = [out[p].get("p_gt") for p in ("A", "B")]
    out["p_dec"] = max(pg) if all(x is not None for x in pg) else None
    out["contra"] = any(out[p].get("p_lt") is not None and out[p]["p_lt"] < 0.05 for p in ("A", "B"))
    return out


def _trait(dec: pl.DataFrame, unit: str, min_n: int) -> dict:
    """COSTTRT's trait rule on per-unit means of `cost` (unit + day bootstraps) with the Fisher-z companion."""
    udt = TT.unit_day_table(dec, unit, "cost")
    units = TT.eligible(udt, unit, min_n)
    if len(units) < 10:
        return {"units": len(units), "rho": None, "rule": {"verdict": "inconclusive", "p_decisive": None}}
    xa = udt.filter(pl.col("part") == "A").group_by(unit).agg((pl.col("s").sum() / pl.col("n").sum()).alias("m"))
    xb = udt.filter(pl.col("part") == "B").group_by(unit).agg((pl.col("s").sum() / pl.col("n").sum()).alias("m"))
    ma = dict(zip(xa[unit].to_list(), xa["m"].to_list(), strict=True))
    mb = dict(zip(xb[unit].to_list(), xb["m"].to_list(), strict=True))
    a = np.array([ma[u] for u in units])
    b = np.array([mb[u] for u in units])
    rho = TT.rank_rho(a, b)
    ub = TT.boot_summary(TT.unit_boot(a, b))
    da, db_ = TT.day_index(dec, "A"), TT.day_index(dec, "B")
    SA, NA = TT.sum_matrices(udt, unit, units, "A", da)
    SB, NB = TT.sum_matrices(udt, unit, units, "B", db_)
    dbs = TT.boot_summary(TT.rho_draws(TT.day_draws_means(SA, NA, seed=C.SEED + 1), TT.day_draws_means(SB, NB, seed=C.SEED + 2)))
    rule = TT.trait_rule(rho, ub, dbs)
    return {"units": len(units), "unit_list": units, "rho": rho, "unit_boot": ub, "day_boot": dbs, "rule": rule,
            "p_analytic": C.fisher_p_gt(rho, len(units), C.TRAIT_LOW), "values": {"A": dict(zip(units, a.tolist(), strict=True)), "B": dict(zip(units, b.tolist(), strict=True))},
            "contra": rule["contradicts_flag"]}


# ====================================================================== H-REP-TFPEG
def tfpeg() -> dict:
    T = _load(C.MEAS, "taker", ["symbol", "i", "t", "cls"]).filter(pl.col("cls") == "tradfi")
    P = _load(C.MEAS, "peg", ["symbol", "i", "side", "filled", "cost"]).join(T, on=["symbol", "i"], how="inner")
    P = P.with_columns(pl.Series("session", session_of(P["t"].to_numpy())))
    main = P.filter(~pl.col("symbol").is_in(list(C.TF_EXCLUDE)))
    prim = _peg_test(main)
    v = "supports" if (prim["p_dec"] is not None and prim["p_dec"] < 0.05) else ("contradicts" if prim["contra"] else "inconclusive")
    # S1 session (decision means, symbol-paired)
    D = (main.group_by("symbol", "i", "t", "session").agg(pl.col("cost").filter(pl.col("cost").is_not_nan()).mean().alias("cost"),
                                                          pl.col("cost").is_not_nan().sum().alias("k"), pl.col("filled").cast(pl.Float64).mean().alias("filled"))
         .filter(pl.col("k") == 2).drop("k"))
    D = D.with_columns(pl.Series("part", C.part_of(D["t"].to_numpy())), pl.col("session").is_in(["closed_weekday", "weekend"]).alias("off"))
    s1 = {}
    from scipy.stats import t as tt

    for p in ("A", "B"):
        g = D.filter((pl.col("part") == p) & (pl.col("off") | (pl.col("session") == "us_cash")))
        ps = g.group_by("symbol", "off").agg(pl.len().alias("n"), pl.col("cost").mean().alias("m"))
        on = ps.filter(pl.col("off")).select("symbol", pl.col("n").alias("n_off"), pl.col("m").alias("m_off"))
        ca = ps.filter(~pl.col("off")).select("symbol", pl.col("n").alias("n_cash"), pl.col("m").alias("m_cash"))
        j = on.join(ca, on="symbol").filter((pl.col("n_off") >= 30) & (pl.col("n_cash") >= 30))
        dd = (j["m_off"] - j["m_cash"]).to_numpy()
        if len(dd) >= 3:
            tstat = dd.mean() / (dd.std(ddof=1) / np.sqrt(len(dd)))
            s1[p] = {"symbols": len(dd), "mean_diff": float(dd.mean()), "median_diff": float(np.median(dd)), "t": float(tstat),
                     "p_gt": float(tt.sf(tstat, len(dd) - 1)), "p_lt": float(tt.cdf(tstat, len(dd) - 1))}
        else:
            s1[p] = {"symbols": len(dd), "p_gt": None}
    s1_p = max(s1[p]["p_gt"] for p in ("A", "B")) if all(s1[p].get("p_gt") is not None for p in ("A", "B")) else None
    s2 = _trait(D.select("symbol", "t", "cost"), "symbol", C.MIN_TF_PEG)
    s2_p = s2["rule"].get("p_decisive")
    hs = C.holm({"S1": s1_p, "S2": s2_p})
    s1_pass = s1_p is not None and hs["S1"] < 0.05
    s2_pass = bool(s2.get("rho") is not None and s2["rho"] >= C.TRAIT_RHO and hs["S2"] is not None and hs["S2"] < C.LEVEL_TRAIT)
    arms = {"all37": _peg_test(P), "h4_closes": _peg_test(main.filter(pl.col("t") % (4 * 3_600_000) == 0)),
            "per_symbol": main.filter(_fin("cost")).group_by("symbol").agg(pl.len().alias("n"), pl.col("cost").mean().alias("mean"),
                                                                           pl.col("cost").median().alias("median"), pl.col("filled").cast(pl.Float64).mean().alias("fill")).sort("mean").to_dicts(),
            "by_session": main.filter(_fin("cost")).group_by("session").agg(pl.len().alias("n"), pl.col("cost").mean().alias("mean"),
                                                                            pl.col("cost").median().alias("median"), pl.col("filled").cast(pl.Float64).mean().alias("fill")).sort("session").to_dicts()}
    s2_small = {k: v for k, v in s2.items() if k != "values"}
    return {"primary": prim, "verdict": v, "p_dec": prim["p_dec"], "S1": s1, "S1_p": s1_p, "S2": s2_small, "S2_values": s2.get("values"),
            "holm_secondaries": hs, "S1_pass": s1_pass, "S2_pass": s2_pass, "arms": arms, "symbols": main["symbol"].n_unique()}


# ====================================================================== H-REP-COST-SPOT / -P
def spot() -> dict:
    T = _load(C.SPOT, "taker", ["symbol", "t", "slip"]).rename({"slip": "cost"})
    tr = _trait(T, "symbol", C.MIN_SPOT)
    P = _load(C.SPOT, "peg", ["symbol", "i", "t", "side", "filled", "slip_fill", "chase", "cost"])
    pt = _peg_test(P)
    P0 = P.with_columns(pl.when(pl.col("filled")).then(pl.col("slip_fill")).otherwise(pl.col("chase")).alias("cost0"))
    pt0 = _peg_test(P0, "cost0")
    hs = C.holm({"H-REP-COST-SPOT": tr["rule"].get("p_decisive"), "H-REP-COST-SPOT-P": pt["p_dec"]})
    r = tr.get("rho")
    v_tr = ("supports" if (r is not None and r >= C.TRAIT_RHO and hs["H-REP-COST-SPOT"] is not None and hs["H-REP-COST-SPOT"] < C.LEVEL_TRAIT)
            else ("contradicts" if tr.get("contra") else "inconclusive"))
    v_pg = ("supports" if (hs["H-REP-COST-SPOT-P"] is not None and hs["H-REP-COST-SPOT-P"] < 0.05) else ("contradicts" if pt["contra"] else "inconclusive"))
    per = P.filter(_fin("cost")).group_by("symbol").agg(pl.len().alias("n"), pl.col("cost").mean().alias("peg_mean"),
                                                        pl.col("filled").cast(pl.Float64).mean().alias("fill"))
    perT = T.filter(_fin("cost")).group_by("symbol").agg(pl.col("cost").mean().alias("taker_mean"), pl.col("cost").median().alias("taker_median"))
    bigtwo = {"btc_eth": _peg_test(P.filter(pl.col("symbol").is_in(["BTCUSDT", "ETHUSDT"])))["A"],
              "btc_eth_B": _peg_test(P.filter(pl.col("symbol").is_in(["BTCUSDT", "ETHUSDT"])))["B"]}
    # MAE ratio (recorded): Part A pair mean vs the Part A pooled mean as a December forecast
    va, vb = tr.get("values", {}).get("A", {}), tr.get("values", {}).get("B", {})
    pooledA = float(np.mean(list(va.values()))) if va else None
    mae = None
    if va:
        u = list(va)
        e1 = np.mean([abs(vb[x] - va[x]) for x in u])
        e0 = np.mean([abs(vb[x] - pooledA) for x in u])
        mae = {"mae_pair": float(e1), "mae_pooled": float(e0), "ratio": float(e1 / e0) if e0 > 0 else None}
    return {"trait": {k: v for k, v in tr.items()}, "peg": pt, "peg_fee_free": pt0, "holm": hs, "verdicts": {"H-REP-COST-SPOT": v_tr, "H-REP-COST-SPOT-P": v_pg},
            "per_pair": per.join(perT, on="symbol", how="full", coalesce=True).sort("symbol").to_dicts(), "btc_eth": bigtwo, "mae_ratio": mae}


def posthoc() -> dict:
    """POST HOC, descriptive only (written after seeing H-MEC-C1M's registered result, which two dead TradFi books drive):
    the taker and peg agreement statistics without CORZUSDT / MARAUSDT units, and on crypto units only. No verdict."""
    tk = _load(C.C1M, "taker")
    pg = _load(C.C1M, "peg")
    out = {}
    for name, flt in (("no_corz_mara", ~pl.col("symbol").is_in(list(C.TF_EXCLUDE))), ("crypto_only", pl.col("cls") == "crypto"),
                      ("tradfi_no_corz_mara", (pl.col("cls") == "tradfi") & ~pl.col("symbol").is_in(list(C.TF_EXCLUDE)))):
        out[name] = {}
        for arm, df in (("taker", tk), ("peg", pg)):
            r = _mean_arm(df.filter(flt))
            out[name][arm] = {p: {k: r[p].get(k) for k in ("n", "rho", "rho_p10", "L", "L_p90", "bias_mean", "bias_median", "pass_point", "fail_flag", "p_boot", "p_analytic")}
                              for p in ("A", "B")}
    C.save("posthoc.json", out)
    return out


def run() -> dict:
    rep = C.load("repro_all.json")
    if not rep.get("pass"):
        raise RuntimeError("RB-1: D-COSTREP-0 has not passed")
    res = {"H-MEC-C1M": c1m(), "H-REP-TFPEG": tfpeg(), "SPOT": spot()}
    C.save("stats_results.json", res)
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps(C.jsonable({"C1M": r["H-MEC-C1M"]["verdict"], "C1M_arms": r["H-MEC-C1M"]["arm_verdicts"], "TFPEG": r["H-REP-TFPEG"]["verdict"],
                                 "SPOT": r["SPOT"]["verdicts"]})))
