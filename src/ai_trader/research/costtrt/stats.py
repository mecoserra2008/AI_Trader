"""COSTTRT pass 3: the registered statistics of block COSTTRT. Two steps, run in this order:

    fit   Part A (November) only: per-unit values, their ranks, the Part A tier references and H-TRT-PEGWIN's per-coin
          window choice; written to scratchpad/costtrt/out/fit_A.json (frozen; its sha256 goes into every result row).
    test  Part B (December): reloads fit_A.json, checks that Part A recomputes to the frozen values, then computes the
          persistence tests, the forecast arm, the robustness arms and H-TRT-PEGWIN's paired difference.

Both refuse to start unless D-COSTTRT-0 passed (RB-1); H-TRT-PEGWIN additionally needs the W = 300 reproduction item.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name costtrt_stats --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.costtrt.stats fit|test
"""

from __future__ import annotations

import hashlib
import json
import sys

import numpy as np
import polars as pl

from ai_trader.research.costaud import common as CA
from ai_trader.research.costtrt import common as C

TIERS = (0, 1, 2)


def _rb1(need_pegwin: bool = False) -> None:
    r = C.load("repro_all.json")
    if not r.get("pass_core"):
        raise RuntimeError("RB-1: D-COSTTRT-0 core reproductions have not passed")
    if need_pegwin and not r.get("pass_pegwin"):
        raise RuntimeError("RB-1: D-COSTTRT-0 pegwin_w300 has not passed")


def _tier_of(units: list) -> np.ndarray:
    return np.array([int(u.split("|")[1]) for u in units], np.int64)


# ====================================================================== observation tables per trait
def table(trait: str) -> tuple[pl.DataFrame, str, str, int, bool]:
    """(observations, unit column, value column, min per part, tiered) for a trait arm."""
    if trait == "TAKSLIP":
        return pl.read_parquet(C.DATA / "taker.parquet"), "unit", "slip", C.MIN_TAKER, True
    if trait == "PEGCOST":
        return pl.read_parquet(C.DATA / "peg.parquet"), "unit", "cost", C.MIN_PEG, True
    if trait == "PEGCOST_4h":
        return pl.read_parquet(C.DATA / "peg4h.parquet"), "symbol", "cost", C.MIN_PEG4H, False
    if trait == "TFSLIP":
        return pl.read_parquet(C.DATA / "tf.parquet"), "symbol", "slip", C.MIN_TF, False
    if trait == "TFSLIP_median":
        return pl.read_parquet(C.DATA / "tf.parquet"), "symbol", "slip", C.MIN_TF, False
    if trait == "STOPSLIP":
        return pl.read_parquet(C.DATA / "stop.parquet", columns=["unit", "tier", "t", "slip"]), "unit", "slip", C.MIN_STOP, True
    if trait == "STOPSLIP_mid":
        return pl.read_parquet(C.DATA / "stop_mid.parquet", columns=["unit", "tier", "t", "slip"]), "unit", "slip", C.MIN_STOP, True
    raise KeyError(trait)


def _finite(df: pl.DataFrame, value: str) -> pl.DataFrame:
    return df.filter(pl.col(value).is_not_null() & pl.col(value).is_not_nan())


# ---------------------------------------------------------------------- mean traits
def mean_part(df: pl.DataFrame, unit: str, value: str, units: list, part: str, tiered: bool) -> dict:
    udt = C.unit_day_table(df, unit, value)
    days = C.day_index(df, part)
    S, N = C.sum_matrices(udt, unit, units, part, days)
    x = S.sum(1) / N.sum(1)
    out = {"udt": udt, "days": days, "S": S, "N": N, "x": x, "n": N.sum(1)}
    if tiered:
        tdt = C.unit_day_table(df, "tier", value)
        TS, TN = C.sum_matrices(tdt, "tier", list(TIERS), part, days)
        out.update({"TS": TS, "TN": TN, "ref": TS.sum(1) / np.where(TN.sum(1) > 0, TN.sum(1), np.nan)})
    return out


def quant_part(df: pl.DataFrame, unit: str, value: str, units: list, part: str, tiered: bool, q: float = 0.95) -> dict:
    d = df.with_columns(pl.Series("part", C.part_of(df["t"].to_numpy())), (pl.col("t") // C.MS_D).alias("day")).filter(pl.col("part") == part)
    days = np.unique(d["day"].to_numpy())
    pos = {int(x): j for j, x in enumerate(days)}
    vals, dpos = [], []
    keys = list(units) + ([f"tier:{k}" for k in TIERS] if tiered else [])
    for k in keys:
        g = d.filter(pl.col("tier") == int(k.split(":")[1])) if k.startswith("tier:") else d.filter(pl.col(unit) == k)
        v = g[value].to_numpy()
        o = np.argsort(v, kind="stable")
        vals.append(v[o])
        dpos.append(np.array([pos[int(x)] for x in g["day"].to_numpy()], np.int64)[o])
    xs = np.array([C.weighted_quantile_sorted(v, np.ones(len(v)), q) for v in vals])
    U = len(units)
    out = {"days": days, "vals": vals, "dpos": dpos, "x": xs[:U], "n": np.array([len(v) for v in vals[:U]])}
    if tiered:
        out["ref"] = xs[U:]
    return out


def persistence(trait: str, A: dict, B: dict, units: list, tiered: bool, kind: str, q: float = 0.95) -> dict:
    """The trait rule on the pooled per-unit values (unit and day bootstraps); with tiers, the within-tier arm (deviation
    from the part's pooled tier value) and the forecast arm (MAE vs the Part A tier value)."""
    xa, xb = A["x"], B["x"]
    U = len(units)
    res = {"units": U, "rho": C.rank_rho(xa, xb)}
    res["unit_boot"] = C.boot_summary(C.unit_boot(xa, xb))
    if kind == "mean":
        SA = np.vstack([A["S"], A["TS"]]) if tiered else A["S"]
        NA = np.vstack([A["N"], A["TN"]]) if tiered else A["N"]
        SB = np.vstack([B["S"], B["TS"]]) if tiered else B["S"]
        NB = np.vstack([B["N"], B["TN"]]) if tiered else B["N"]
        XA = C.day_draws_means(SA, NA, seed=C.SEED + 1)
        XB = C.day_draws_means(SB, NB, seed=C.SEED + 2)
    else:
        XA = C.day_draws_quantile(A["vals"], A["dpos"], len(A["days"]), q, seed=C.SEED + 1)
        XB = C.day_draws_quantile(B["vals"], B["dpos"], len(B["days"]), q, seed=C.SEED + 2)
    res["day_boot"] = C.boot_summary(C.rho_draws(XA[:, :U], XB[:, :U]))
    res["rule"] = C.trait_rule(res["rho"], res["unit_boot"], res["day_boot"])
    if tiered:
        ti = _tier_of(units)
        da, db = xa - A["ref"][ti], xb - B["ref"][ti]
        w = {"rho": C.rank_rho(da, db), "unit_boot": C.boot_summary(C.unit_boot(da, db)),
             "day_boot": C.boot_summary(C.rho_draws(XA[:, :U] - XA[:, U + ti], XB[:, :U] - XB[:, U + ti]))}
        w["rule"] = C.trait_rule(w["rho"], w["unit_boot"], w["day_boot"])
        res["within_tier"] = w
        res["forecast_mae"] = C.mae_arm(xa, xb, A["ref"][ti])
        res["tier_ref"] = {"A": A["ref"], "B": B["ref"]}
        res["units_by_tier"] = {str(k): int((ti == k).sum()) for k in TIERS}
    res["desc"] = {p: {"median_unit": float(np.nanmedian(X["x"])), "p10_unit": float(np.nanquantile(X["x"], 0.1)),
                       "p90_unit": float(np.nanquantile(X["x"], 0.9)), "obs": int(np.sum(X["n"])), "days": len(X["days"])}
                   for p, X in (("A", A), ("B", B))}
    return res


def subpart_sensitivity(trait: str, kind: str, q: float = 0.95) -> dict:
    """Dec 1-14 (B1) vs Dec 15-28 (B2), units with >= min / 2 observations in each; unit bootstrap only (reported)."""
    df, unit, value, min_n, _tiered = table(trait)
    df = _finite(df, value)
    sp = C.subpart_of(df["t"].to_numpy())
    d = df.with_columns(pl.Series("sub", sp)).filter(pl.col("sub") != "A")
    c = d.group_by(unit, "sub").agg(pl.len().alias("n"))
    ok = set(c.filter((pl.col("sub") == "B1") & (pl.col("n") >= min_n // 2))[unit]) & set(c.filter((pl.col("sub") == "B2") & (pl.col("n") >= min_n // 2))[unit])
    units = sorted(ok)
    if kind == "mean":
        g = d.filter(pl.col(unit).is_in(units)).group_by(unit, "sub").agg(pl.col(value).mean().alias("x"))
    else:
        g = d.filter(pl.col(unit).is_in(units)).group_by(unit, "sub").agg(pl.col(value).quantile(q, "lower").alias("x"))
    w = g.pivot(on="sub", index=unit, values="x").sort(unit)
    r = C.rank_rho(w["B1"].to_numpy(), w["B2"].to_numpy())
    return {"units": len(units), "rho": r, "unit_boot": C.boot_summary(C.unit_boot(w["B1"].to_numpy(), w["B2"].to_numpy(), reps=2000))}


# ====================================================================== H-TRT-TFSLIP session arm (Part B)
def tf_session_arm() -> dict:
    tf = _finite(pl.read_parquet(C.DATA / "tf.parquet"), "slip")
    b = tf.filter(pl.Series(C.part_of(tf["t"].to_numpy())) == "B")
    g = b.group_by("symbol", "session").agg(pl.len().alias("n"), pl.col("slip").median().alias("med"))
    ok = g.filter(pl.col("n") >= C.MIN_TF_SESSION).group_by("symbol").agg(pl.len().alias("k"), pl.col("med").max().alias("mx"),
                                                                          pl.col("med").min().alias("mn")).filter(pl.col("k") == 4)
    ok = ok.with_columns(pl.when(pl.col("mn") > 0).then(pl.col("mx") / pl.col("mn") - 1).otherwise(None).alias("R"))
    R = ok["R"].drop_nulls().to_numpy()
    rng = np.random.default_rng(C.SEED + 3)
    draws = np.array([np.median(R[rng.integers(len(R), size=len(R))]) for _ in range(C.REPS_UNIT)]) if len(R) else np.array([])
    stat = float(np.median(R)) if len(R) else None
    p95 = float(np.quantile(draws, 0.95)) if len(draws) else None
    return {"symbols": len(R), "median_R": stat, "p5": float(np.quantile(draws, 0.05)) if len(draws) else None, "p95": p95,
            "pass": bool(p95 is not None and p95 < 0.20), "share_R_lt_0.2": float((R < 0.2).mean()) if len(R) else None,
            "worst": ok.sort("R", descending=True, nulls_last=True).head(8).to_dicts()}


# ====================================================================== H-TRT-PEGWIN
def pegwin_table() -> pl.DataFrame:
    """Common-sample decisions with all four window costs (side means, both sides finite), one row per decision."""
    fs = sorted((C.DATA / "pegwin").glob("*.parquet"))
    rows = []
    for f in fs:
        d = pl.read_parquet(f, columns=["symbol", "i", "t", "tier", "side", "W", "cost", "common"])
        if d.height == 0:                                   # a symbol with no decision valid for the 60-min window
            continue
        d = d.filter(pl.col("common").cast(pl.Boolean))
        d = d.filter(pl.col("cost").is_not_nan() & pl.col("cost").is_not_null())
        g = d.group_by("symbol", "i", "t", "tier", "W").agg(pl.col("cost").mean(), pl.len().alias("ns")).filter(pl.col("ns") == 2).drop("ns")
        w = g.pivot(on="W", index=["symbol", "i", "t", "tier"], values="cost")
        cols = [str(x) for x in C.PEGWIN_W]
        if not all(c in w.columns for c in cols):
            continue
        rows.append(w.drop_nulls(cols).rename({c: f"c{c}" for c in cols}).select(["symbol", "i", "t", "tier"] + [f"c{c}" for c in cols]))
    T = pl.concat(rows) if rows else pl.DataFrame()
    return T.with_columns(pl.Series("part", C.part_of(T["t"].to_numpy())), (pl.col("t") // C.MS_D).alias("day"))


def pegwin_choice(cA: dict) -> tuple[int, str]:
    """Per coin: argmin of the Part A mean cost over the grid; TW-1: an edge argmin (5 or 60 min) on a monotone curve is
    a failed tuning and falls back to the a priori 15 min."""
    W = list(C.PEGWIN_W)
    c = np.array([cA[w] for w in W])
    k = int(np.argmin(c))
    if k in (0, len(W) - 1):
        d = np.diff(c)
        mono = bool(np.all(d <= 0) or np.all(d >= 0))
        if mono:
            return 300, f"edge_monotone_{W[k]}"
    return W[k], "chosen"


def pegwin_fit(T: pl.DataFrame) -> dict:
    cols = [f"c{w}" for w in C.PEGWIN_W]
    cnt = T.group_by("symbol", "part").agg(pl.len().alias("n"))
    ok = set(cnt.filter((pl.col("part") == "A") & (pl.col("n") >= C.MIN_PEGWIN))["symbol"]) & set(cnt.filter((pl.col("part") == "B") & (pl.col("n") >= C.MIN_PEGWIN))["symbol"])
    A = T.filter((pl.col("part") == "A") & pl.col("symbol").is_in(sorted(ok))).group_by("symbol").agg([pl.col(c).mean() for c in cols] + [pl.len().alias("n")]).sort("symbol")
    choice = {}
    for r in A.iter_rows(named=True):
        cA = {w: r[f"c{w}"] for w in C.PEGWIN_W}
        w, why = pegwin_choice(cA)
        k = int(np.argmin([cA[x] for x in C.PEGWIN_W]))
        choice[r["symbol"]] = {"W": w, "why": why, "argmin_unrestricted": C.PEGWIN_W[k], "n_A": r["n"], "cA": cA}
    return choice


def pegwin_test(T: pl.DataFrame, choice: dict) -> dict:
    B = T.filter((pl.col("part") == "B") & pl.col("symbol").is_in(list(choice)))
    wmap = {s: v["W"] for s, v in choice.items()}
    umap = {s: v["argmin_unrestricted"] for s, v in choice.items()}
    cw = np.array([wmap[s] for s in B["symbol"].to_list()])
    cu = np.array([umap[s] for s in B["symbol"].to_list()])
    M = {w: B[f"c{w}"].to_numpy() for w in C.PEGWIN_W}
    pick = lambda arr: np.select([arr == w for w in C.PEGWIN_W], [M[w] for w in C.PEGWIN_W])
    diff = pick(cw) - M[300]
    diff_u = pick(cu) - M[300]
    r = CA.cluster2_mean(diff, B["day"].to_numpy(), B["symbol"].to_numpy())
    t0 = CA.t_test(r, 0.0)
    tb = CA.t_test(r, C.PEGWIN_BAR)
    ru = CA.t_test(CA.cluster2_mean(diff_u, B["day"].to_numpy(), B["symbol"].to_numpy()), 0.0)
    byw = {str(w): {"A": float(T.filter(pl.col("part") == "A")[f"c{w}"].mean()), "B": float(B[f"c{w}"].mean())} for w in C.PEGWIN_W}
    bytier = (B.group_by("tier").agg([pl.col(f"c{w}").mean().alias(str(w)) for w in C.PEGWIN_W] + [pl.len().alias("n")]).sort("tier").to_dicts())
    why = {}
    for v in choice.values():
        why[v["why"] if v["why"] != "chosen" else f"chosen_{v['W']}"] = why.get(v["why"] if v["why"] != "chosen" else f"chosen_{v['W']}", 0) + 1
    return {"coins": len(choice), "decisions_B": int(B.height), "mean_diff": t0.get("mean"), "se": t0.get("se"), "df": t0.get("df"),
            "t": t0.get("t"), "p_lt0": t0.get("p_lt"), "p_gt_bar": tb.get("p_gt"), "choices": why,
            "unrestricted": {"mean_diff": ru.get("mean"), "t": ru.get("t"), "p_lt0": ru.get("p_lt")},
            "by_window_mean_cost": byw, "by_tier_B": bytier,
            "share_coins_moved": float(np.mean([v["W"] != 300 for v in choice.values()])) if choice else None}


# ====================================================================== steps
TRAITS = {"TAKSLIP": "mean", "PEGCOST": "mean", "PEGCOST_4h": "mean", "TFSLIP": "mean", "STOPSLIP": "quant", "STOPSLIP_mid": "quant"}


def _part(trait: str, kind: str, part: str, units: list):
    df, unit, value, _min_n, tiered = table(trait)
    df = _finite(df, value)
    return (mean_part if kind == "mean" else quant_part)(df, unit, value, units, part, tiered)


def _eligible_units(trait: str) -> list:
    df, unit, value, min_n, _tiered = table(trait)
    df = _finite(df, value)
    return C.eligible(C.unit_day_table(df, unit, value), unit, min_n)


def fit() -> dict:
    _rb1()
    out = {}
    for trait, kind in TRAITS.items():
        units = _eligible_units(trait)
        A = _part(trait, kind, "A", units)
        order = np.argsort(np.argsort(A["x"]))
        out[trait] = {"units": units, "xA": A["x"].tolist(), "rankA": order.tolist(), "refA": A.get("ref", np.array([])).tolist()}
    try:
        _rb1(need_pegwin=True)
        out["PEGWIN"] = pegwin_fit(pegwin_table())
    except RuntimeError as e:
        out["PEGWIN"] = {"not_run": str(e)}
    p = C.save("fit_A.json", out)
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    C.save("fit_A.sha256.json", {"sha256": sha})
    return {"sha256": sha, "units": {k: len(v["units"]) for k, v in out.items() if isinstance(v, dict) and "units" in v},
            "pegwin_coins": len(out["PEGWIN"]) if "not_run" not in out["PEGWIN"] else 0}


def test() -> dict:
    _rb1()
    fitA = C.load("fit_A.json")
    sha = C.load("fit_A.sha256.json")["sha256"]
    if hashlib.sha256((C.OUT / "fit_A.json").read_bytes()).hexdigest() != sha:
        raise RuntimeError("fit_A.json changed after the fit")
    res = {"fit_sha256": sha}
    for trait, kind in TRAITS.items():
        units = fitA[trait]["units"]
        A = _part(trait, kind, "A", units)
        if not np.allclose(A["x"], np.array(fitA[trait]["xA"]), rtol=0, atol=1e-12, equal_nan=True):
            raise RuntimeError(f"{trait}: Part A does not recompute to the frozen fit")
        B = _part(trait, kind, "B", units)
        tiered = "ref" in A
        res[trait] = persistence(trait, A, B, units, tiered, "mean" if kind == "mean" else "quant")
        res[trait]["subpart_B1_B2"] = subpart_sensitivity(trait, "mean" if kind == "mean" else "quant")
        print(trait, "done", flush=True)
    # TFSLIP median robustness (ranks of per-symbol medians)
    tf = _finite(pl.read_parquet(C.DATA / "tf.parquet"), "slip")
    tf = tf.with_columns(pl.Series("part", C.part_of(tf["t"].to_numpy())))
    med = tf.filter(pl.col("symbol").is_in(fitA["TFSLIP"]["units"])).group_by("symbol", "part").agg(pl.col("slip").median()).pivot(on="part", index="symbol", values="slip").sort("symbol")
    res["TFSLIP"]["median_robustness"] = {"rho": C.rank_rho(med["A"].to_numpy(), med["B"].to_numpy()),
                                          "unit_boot": C.boot_summary(C.unit_boot(med["A"].to_numpy(), med["B"].to_numpy()))}
    res["TFSLIP"]["session_arm"] = tf_session_arm()
    if "not_run" not in fitA["PEGWIN"]:
        _rb1(need_pegwin=True)
        res["PEGWIN"] = pegwin_test(pegwin_table(), fitA["PEGWIN"])
    else:
        res["PEGWIN"] = {"not_run": fitA["PEGWIN"]["not_run"]}
    # verdicts: primary at its raw level; Holm over the four secondaries' decisive p
    dec = {"H-TRT-PEGCOST": res["PEGCOST"]["rule"]["p_decisive"], "H-TRT-TFSLIP": res["TFSLIP"]["rule"]["p_decisive"],
           "H-TRT-STOPSLIP": res["STOPSLIP"]["rule"]["p_decisive"], "H-TRT-PEGWIN": res["PEGWIN"].get("p_lt0")}
    adj = C.holm(dec)
    res["holm_secondaries"] = {"decisive": dec, "adjusted": adj}
    v = {"H-TRT-TAKSLIP": res["TAKSLIP"]["rule"]["verdict"]}
    for hid, tr in (("H-TRT-PEGCOST", "PEGCOST"), ("H-TRT-TFSLIP", "TFSLIP"), ("H-TRT-STOPSLIP", "STOPSLIP")):
        r = res[tr]
        v[hid] = C.trait_rule(r["rho"], r["unit_boot"], r["day_boot"], p_adj=adj[hid])["verdict"]
    pw = res["PEGWIN"]
    if pw.get("mean_diff") is None:
        v["H-TRT-PEGWIN"] = "inconclusive"
    elif pw["mean_diff"] <= C.PEGWIN_BAR and adj["H-TRT-PEGWIN"] is not None and adj["H-TRT-PEGWIN"] < C.LEVEL_PEGWIN:
        v["H-TRT-PEGWIN"] = "supports"
    elif pw.get("p_gt_bar") is not None and pw["p_gt_bar"] < 0.05:
        v["H-TRT-PEGWIN"] = "contradicts"
    else:
        v["H-TRT-PEGWIN"] = "inconclusive"
    res["verdicts"] = v
    C.save("stats_results.json", res)
    return res


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "fit":
        print(json.dumps(C.jsonable(fit()), indent=1))
    elif cmd == "test":
        r = test()
        print(json.dumps(C.jsonable(r["verdicts"]), indent=1))
        print(json.dumps(C.jsonable(r["holm_secondaries"]), indent=1))
    sys.exit(0)
