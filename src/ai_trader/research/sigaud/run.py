"""SIGAUD tests (block SIGAUD in research/hypotheses.yaml; frozen at the premise commit). RB-1: refuses to start unless
every data/research/sigaud/premise_<step>.json exists with all its checks passed.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.sigaud.run [sigbias xsv3 young]
"""

from __future__ import annotations

import sys

import numpy as np
import polars as pl

from . import common as C
from . import data as DA
from . import stats as ST

PREMISE = ("comparator", "counts", "sanity", "power")
MIN_ORIGINS_HALF = 30
FLOOR = 0.01           # b = ln(RV / s24^2 + 0.01): the PS-1 (d) floor (RV + (0.1 s24)^2)
STALE_MIN = 120.0      # D-XS3-PIN's stale-line threshold


def rb1() -> None:
    bad = []
    for p in PREMISE:
        if not C.exists(f"premise_{p}.json"):
            bad.append(f"{p}: missing")
            continue
        ch = C.load(f"premise_{p}.json").get("checks", {})
        bad += [f"{p}.{k}" for k, v in ch.items() if not v]
    if bad:
        raise SystemExit(f"RB-1: premise checks not all passed: {bad}")


# ========================================================================================================= TRT-SIGBIAS
def half_table(F: pl.DataFrame, lo: int, hi: int) -> pl.DataFrame:
    g = F.filter((pl.col("t") >= lo) & (pl.col("t") + C.DAY <= hi))
    g = g.with_columns((24 * pl.col("s1") ** 2).alias("s2"))
    return g.group_by("sym").agg(
        pl.len().alias("n"),
        (pl.col("rv") / pl.col("s2") + FLOOR).log().mean().alias("b"),
        (pl.col("rv").sum() / pl.col("s2").sum()).log().alias("b_level"),
        pl.col("qv").mean().alias("qv"),
        (0.5 * pl.col("s2").log()).mean().alias("lsig"),
        pl.col("age_d").mean().alias("age"))


def sigbias() -> dict:
    rb1()
    D = DA.daily()
    F = D.filter(pl.col("full") & pl.col("age_d").is_not_null())
    z4 = pl.read_parquet(C.OUT / "z4.parquet")
    out = {"segments": {}}
    for seg, (h1, h2) in C.HALVES.items():
        a, b = half_table(F, *h1), half_table(F, *h2)
        j = a.join(b, on="sym", suffix="_2").filter((pl.col("n") >= MIN_ORIGINS_HALF) & (pl.col("n_2") >= MIN_ORIGINS_HALF)
                                                     & (pl.col("qv") > 0) & (pl.col("qv_2") > 0) & (pl.col("age") > 0) & (pl.col("age_2") > 0))
        X1 = np.column_stack([np.log(j["qv"].to_numpy()), j["lsig"].to_numpy(), np.log(j["age"].to_numpy())])
        X2 = np.column_stack([np.log(j["qv_2"].to_numpy()), j["lsig_2"].to_numpy(), np.log(j["age_2"].to_numpy())])
        prim = ST.partial_spearman(j["b"].to_numpy(), X1, j["b_2"].to_numpy(), X2)
        lev = ST.partial_spearman(j["b_level"].to_numpy(), X1, j["b_level_2"].to_numpy(), X2, seed=C.SEED + 1)
        # VAR arm: the coin's segment b against its segment 1h 4-sigma rate (house z)
        lo, hi = (C.IS_SEG if seg == "IS" else C.HO_SEG)
        sb = half_table(F, lo, hi).filter(pl.col("n") >= 2 * MIN_ORIGINS_HALF)
        zz = z4.filter(pl.col("seg") == seg).with_columns((pl.col("n4") / pl.col("n_valid")).alias("rate4")).select("sym", "rate4", "n_valid")
        sz = sb.join(zz, on="sym").filter(pl.col("n_valid") > 0)
        rho4 = ST.spearman(sz["b"].to_numpy(), sz["rate4"].to_numpy())
        p4 = ST.perm_p(sz["b"].to_numpy(), sz["rate4"].to_numpy(), rho4, seed=C.SEED + 2) if rho4 is not None else None
        rho4l = ST.spearman(sz["b_level"].to_numpy(), sz["rate4"].to_numpy())
        out["segments"][seg] = {
            "coins": j.height, "halves": [[C.iso(x) for x in h1], [C.iso(x) for x in h2]],
            "primary": prim, "level_arm": lev,
            "pooled": {"mean_b_h1": float(j["b"].mean()), "mean_b_h2": float(j["b_2"].mean()), "mean_b_level_h1": float(j["b_level"].mean()),
                       "mean_b_level_h2": float(j["b_level_2"].mean()), "sd_b_h1": float(j["b"].std()), "sd_b_h2": float(j["b_2"].std()),
                       "origins_median_h1": float(j["n"].median()), "origins_median_h2": float(j["n_2"].median())},
            "var_arm_rate4": {"coins": sz.height, "rho_b_rate4": rho4, "p_perm_pos": p4, "rho_blevel_rate4": rho4l,
                              "median_rate4": float(sz["rate4"].median()) if sz.height else None},
        }
    C.save("res_sigbias.json", out)
    return out


# ======================================================================================================= AUD-XSV3-Q90
def _seqs(df: pl.DataFrame, col: str, step_h: int) -> list[np.ndarray]:
    seqs = []
    for (_s,), g in df.sort("S").group_by("sym", maintain_order=True):
        S, y = g["S"].to_numpy(), g[col].to_numpy()
        cut = np.where(np.diff(S) != step_h * C.H1)[0] + 1
        seqs += [s.astype(np.int64) for s in np.split(y, cut) if len(s) >= 2]
    return seqs


def xsv3() -> dict:
    rb1()
    lines, jinfo = DA.journal_lines()
    T = DA.token_lines(lines)
    T = T.filter(pl.col("dmax_ms").is_null() | (pl.col("dmax_ms") <= 5 * C.MIN))
    syms = DA.xs_tokens(lines)
    cl = DA.lake_closes(syms, C.XS_A[0] - C.H1, C.XS_END)
    T = DA.realised(T, cl)
    T = T.with_columns(pl.Series("rel4_bp", DA.signed_rel(T, cl)))
    T = T.with_columns(
        pl.when(pl.col("r4").is_nan() | pl.col("v3_4h_q90").is_null()).then(None).otherwise((pl.col("r4") > pl.col("v3_4h_q90")).cast(pl.Float64)).alias("y4"),
        pl.when(pl.col("r1").is_nan() | pl.col("v3_1h_q90").is_null()).then(None).otherwise((pl.col("r1") > pl.col("v3_1h_q90")).cast(pl.Float64)).alias("y1"),
        pl.when(pl.col("r4").is_nan() | pl.col("har_4h_q90").is_null()).then(None).otherwise((pl.col("r4") > pl.col("har_4h_q90")).cast(pl.Float64)).alias("h4"),
        pl.when(pl.col("r1").is_nan() | pl.col("har_1h_q90").is_null()).then(None).otherwise((pl.col("r1") > pl.col("har_1h_q90")).cast(pl.Float64)).alias("h1"),
        pl.when(pl.col("r4").is_nan() | pl.col("v3_4h_q50").is_null()).then(None).otherwise((pl.col("r4") > pl.col("v3_4h_q50")).cast(pl.Float64)).alias("y4_q50"),
        pl.when(pl.col("rel4_bp").is_nan() | pl.col("aci_lo").is_null()).then(None)
          .otherwise(((pl.col("rel4_bp") < pl.col("aci_lo")) | (pl.col("rel4_bp") > pl.col("aci_hi"))).cast(pl.Float64)).alias("aci_miss"),
        pl.when(pl.col("rel4_bp").is_nan() | pl.col("raw_lo").is_null()).then(None)
          .otherwise(((pl.col("rel4_bp") < pl.col("raw_lo")) | (pl.col("rel4_bp") > pl.col("raw_hi"))).cast(pl.Float64)).alias("raw_miss"),
        (pl.col("S") // C.DAY).alias("day"), (((pl.col("S") // C.H1) % 4) == 0).alias("origin4"), (pl.col("lag_ms") <= 60 * C.MIN).alias("timely"))
    T.write_parquet(C.guard(C.OUT / "xs_token_lines.parquet"))
    out = {"journal": jinfo, "parts": {}, "printed": {}}

    def rule(g: pl.DataFrame, col: str, h0=0.10, target=0.13, seed=C.SEED):
        x = g.filter(pl.col(col).is_not_null())
        return ST.share_rule(x[col].to_numpy(), x["day"].to_numpy(), h0, target, seed=seed)

    for part, (lo, hi) in (("A", C.XS_A), ("B", C.XS_B)):
        g = T.filter((pl.col("S") >= lo) & (pl.col("S") < hi))
        r = {"primary_4h": rule(g, "y4"), "v3_1h": rule(g, "y1", seed=C.SEED + 1), "har_4h": rule(g, "h4", seed=C.SEED + 2),
             "har_1h": rule(g, "h1", seed=C.SEED + 3), "v3_4h_q50_exceed": rule(g, "y4_q50", 0.5, 0.5, seed=C.SEED + 4),
             "timely_lines_4h": rule(g.filter(pl.col("timely")), "y4", seed=C.SEED + 5),
             "rel_aci80_miss_all": rule(g, "aci_miss", 0.20, 0.20, seed=C.SEED + 6),
             "rel_aci80_miss_origins": rule(g.filter(pl.col("origin4")), "aci_miss", 0.20, 0.20, seed=C.SEED + 7),
             "rel_raw80_miss_origins": rule(g.filter(pl.col("origin4")), "raw_miss", 0.20, 0.20, seed=C.SEED + 8)}
        both = g.filter(pl.col("y4").is_not_null() & pl.col("h4").is_not_null())
        r["paired_v3_minus_har_4h"] = float((both["y4"] - both["h4"]).mean()) if both.height else None
        r["christoffersen_1h"] = ST.christoffersen(_seqs(g.filter(pl.col("y1").is_not_null()), "y1", 1))
        r["christoffersen_4h_nonoverlap"] = ST.christoffersen(_seqs(g.filter(pl.col("y4").is_not_null() & pl.col("origin4")), "y4", 4))
        r["per_token_4h"] = {s: float(x) for s, x in g.filter(pl.col("y4").is_not_null()).group_by("sym").agg(pl.col("y4").mean()).sort("sym").iter_rows()}
        r["lines"] = int(g["id"].n_unique())
        out["parts"][part] = r
    # the printed reading: each desk snapshot's band (the line it printed, of age a) against the move from its bar close
    sn, sinfo = DA.snapshots()
    sn = sn.unique(["sym", "Tf", "id"], keep="first")
    ref = np.array([cl.get(s, {}).get(int(t), np.nan) for s, t in zip(sn["sym"].to_list(), sn["Tf"].to_list(), strict=True)])
    sn = DA.realised(sn.with_columns(pl.Series("ref", ref)), cl, ref_col="ref", start_col="Tf")
    sn = sn.with_columns(
        pl.when(pl.col("r4").is_nan() | pl.col("p_4h_q90").is_null()).then(None).otherwise((pl.col("r4") > pl.col("p_4h_q90")).cast(pl.Float64)).alias("y4"),
        pl.when(pl.col("r1").is_nan() | pl.col("p_1h_q90").is_null()).then(None).otherwise((pl.col("r1") > pl.col("p_1h_q90")).cast(pl.Float64)).alias("y1"),
        (pl.col("Tf") // C.DAY).alias("day"), (pl.col("age_min") > STALE_MIN).alias("stale"))
    sn.write_parquet(C.guard(C.OUT / "xs_printed.parquet"))
    out["printed"]["info"] = sinfo
    for part, (lo, hi) in (("A", C.XS_A), ("B", C.XS_B), ("all", (C.XS_A[0], C.XS_B[1]))):
        g = sn.filter((pl.col("Tf") >= lo) & (pl.col("Tf") < hi))
        out["printed"][part] = {"fresh_4h": rule(g.filter(~pl.col("stale")), "y4", seed=C.SEED + 10),
                                "stale_4h": rule(g.filter(pl.col("stale")), "y4", seed=C.SEED + 11),
                                "fresh_1h": rule(g.filter(~pl.col("stale")), "y1", seed=C.SEED + 12),
                                "stale_1h": rule(g.filter(pl.col("stale")), "y1", seed=C.SEED + 13)}
    C.save("res_xsv3.json", out)
    return out


# ====================================================================================================== AUD-SIG-YOUNG
def young_eval(Y: pl.DataFrame, lo: int, hi: int, seed: int = C.SEED) -> dict:
    g = Y.filter((pl.col("t") >= lo) & (pl.col("t") + C.DAY <= hi))
    if g.height == 0:
        return {"n": 0, "pass": False, "fail": False}
    rv, hh, hs = g["rv"].to_numpy(), g["h_house"].to_numpy(), g["h_shrunk"].to_numpy()
    qh, qs = DA.qlike(rv, hh, hh), DA.qlike(rv, hs, hh)
    r = ST.mean_rule(qh - qs, (g["t"] // C.DAY).to_numpy(), seed=seed)
    r.update({"coins": int(g["sym"].n_unique()), "mean_qlike_house": float(qh.mean()), "mean_qlike_shrunk": float(qs.mean()),
              "rel_gain": float((qh - qs).mean() / qh.mean()), "share_d_pos": float(np.mean(qh - qs > 0)),
              "median_abs_log_shift": float(np.median(np.abs(0.5 * np.log(hs / hh)))), "w_median": float(g["w"].median()),
              "mean_ln_rv_over_house": float(np.mean(np.log((rv + 0.01 * hh) / hh)))})
    return r


def young() -> dict:
    rb1()
    D = DA.daily()
    Y = DA.young_panel(D)
    Y.write_parquet(C.guard(C.OUT / "young_panel.parquet"))
    out = {"segments": {}}
    for seg, (lo, hi) in (("IS", C.IS_SEG), ("HO", C.HO_SEG)):
        r = {"primary": young_eval(Y, lo, hi)}
        for b, (a, z) in enumerate(DA.AGE_BUCKETS):
            r[f"bucket_{a}_{z}"] = young_eval(Y.filter(pl.col("bucket") == b), lo, hi, seed=C.SEED + 1 + b)
        r["early_w_below_0.5"] = young_eval(Y.filter(pl.col("w") < 0.5), lo, hi, seed=C.SEED + 5)
        # coins whose first BY1H bar is within 2 days of the listing time (80 % of young coins; the premise found a tail
        # where the panel starts up to months after launch_ts)
        r["first_bar_within_2d"] = young_eval(Y.filter(((pl.col("first_ms") - (pl.col("t") - pl.col("age_d") * C.DAY)).abs() <= 2 * C.DAY)),
                                              lo, hi, seed=C.SEED + 7)
        # clock arm (reported): w from hours since the first BY1H bar instead of valid house-sigma hours
        nh = (Y["t"] - Y["first_ms"]).to_numpy() / C.H1
        w2 = nh / (nh + DA.SHRINK_K)
        ls = w2 * Y["lsig"].to_numpy() + (1 - w2) * Y["lpool"].to_numpy()
        r["clock_arm"] = young_eval(Y.with_columns(pl.Series("w", w2), pl.Series("h_shrunk", np.exp(2 * ls))), lo, hi, seed=C.SEED + 6)
        out["segments"][seg] = r
    C.save("res_young.json", out)
    return out


if __name__ == "__main__":
    for step in (sys.argv[1:] or ["sigbias", "xsv3", "young"]):
        res = globals()[step]()
        C.log(step, "done")
