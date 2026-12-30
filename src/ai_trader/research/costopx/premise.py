"""COSTOPX premise step D-COSTOPX-P (charter v4 PS-1 / PS-1(d) / RB-1 / IP-1), committed alone before the registration.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name costopx --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.costopx.premise

(a) RB-1: D-COSTOP-ERA's eight cells (three IS eras and the HO per venue: ratio, 90 % interval) rebuilt exactly from the frozen rows
    with KILLFUT's code and seeds (killfut.costop.ratio_boot, gateaud.corr.segment_stat), and this module's per-origin aggregates
    give the same pooled ratios; input hashes.
(b) Counts only (no co-stop outcome is read): blocks and origins per venue x era, trailing-window origin counts, TRT units per row
    (design floors), the fixed coin sets, trend entries and BTC stress coverage for D-COSTOP-CAP.
(c) PS-1(d) MEC-COSTOP-TRAIL: co-stop counts drawn Binomial(btc_down_hours, p_class) on the real rows (real classes, real BTC down
    hours) under a constant-ratio world and a sliding world (ln ratio linear from 0.87 at 2021-04 to 0.55 at 2026-06, the slide's
    published ends): mean forecast error, pass / contra rates (the sliding world's joint pass rate is the stated power).
(d) PS-1(d) TRT-COSTOP-XR: a class-rate null (published era x class rates), a linear-in-correlation null (no coin trait beyond
    its 720 h correlation) and a planted coin trait; the partial under the ideation's controls and under the registered controls.
(e) Power (analytic and simulated) for MEC-COSTOP-TRAIL, TRT-COSTOP-XR, REP-COSTOP-L and the IP-1 decision.
(f) The later reads' pins.
No co-stop rate, ratio or forecast error of any unit or block is computed on the real outcome column outside (a)'s published
reproductions.
"""

from __future__ import annotations

import math
import sys

import numpy as np
import polars as pl

from . import common as C
from . import data as D

S_MEC = 200
S_TRT = 100


# ============================================================================ (a) RB-1
def part_a() -> dict:
    from ai_trader.research.gateaud import corr as G
    from ai_trader.research.killfut import common as KC
    from ai_trader.research.killfut import costop as K

    ref = KC.load("D-COSTOP-ERA.json")["venues"]
    out, ok = {}, True
    for venue, key, base, segs in (
        ("bn", "binance", KC.SEED + 600, (("2021-04_2022", C.BN_IS[0], C.ms(2023, 1, 1)), ("2023_2024", C.ms(2023, 1, 1), C.ms(2025, 1, 1)),
                                          ("2025_2026H1", C.ms(2025, 1, 1), C.BN_IS[1]), ("IS_all", *C.BN_IS), ("HO", *C.BN_HO))),
        ("by", "bybit", KC.SEED + 700, (("2021_2022", C.BY_IS[0], C.ms(2023, 1, 1)), ("2023_2024", C.ms(2023, 1, 1), C.ms(2025, 1, 1)),
                                        ("2025_2026H1", C.ms(2025, 1, 1), C.BY_IS[1]), ("IS_all", *C.BY_IS), ("HO", *C.BY_HO)))):
        df = D.rows(venue, crypto_only=False)
        A = D.per_origin(df)
        cells = {}
        for k, (nm, lo, hi) in enumerate(segs):
            rb = K.ratio_boot(df, lo, hi, base + k)
            s = G.segment_stat(df, lo, hi)
            mine, n = C.window_ratio(*D.agg_arrays(A), lo, hi)
            r0 = ref[key][nm]
            same = (abs(rb["ratio"] - r0["co_stop_ratio"]) < 1e-12 and abs(rb["ratio_q05"] - r0["co_stop_ratio_q05"]) < 1e-12
                    and abs(rb["ratio_q95"] - r0["co_stop_ratio_q95"]) < 1e-12 and abs(s["co_stop_ratio"] - r0["co_stop_ratio"]) < 1e-12
                    and abs(mine - r0["co_stop_ratio"]) < 1e-12 and rb["origins"] == n and s["origins"] == r0["origins"])
            ok &= bool(same)
            cells[nm] = {"ratio": rb["ratio"], "q05": rb["ratio_q05"], "q95": rb["ratio_q95"], "ref": [r0["co_stop_ratio"], r0["co_stop_ratio_q05"], r0["co_stop_ratio_q95"]],
                         "origins_all": n, "origins_non_btc_beta": s["origins"], "per_origin_ratio": mine, "exact": bool(same)}
        out[key] = cells
    out["inputs"] = {"rep_rows_sha256": C.file_sha(D.BN_ROWS), "corr_rows_sha256": C.file_sha(D.BY_ROWS), "bn_daily_sha256": C.file_sha(D.BN_DAILY),
                     "er_fund_sha256": C.file_sha(D.ER_FUND), "d_costop_era_sha256": C.file_sha(KC.OUT / "D-COSTOP-ERA.json")}
    out["ok"] = bool(ok)
    C.log("[a] RB-1 eight cells exact:", ok)
    return out


# ============================================================================ (b) counts
def venue_design(venue: str) -> dict:
    df = D.rows(venue)
    A = D.per_origin(df)
    o = A["o"]
    lo, hi = (C.BN_IS if venue == "bn" else C.BY_IS)
    blks = C.blocks(int(o.min()), lo, hi)
    info = []
    for s, t in blks:
        m = (o >= s) & (o < t)
        mt = (o > s - C.W_OUT - C.TRAIL_W) & (o <= s - C.W_OUT)
        info.append({"start": C.iso(s), "end": C.iso(t), "era": "A" if s < C.SEG_SPLIT else "B", "origins": int(m.sum()), "trail_origins": int(mt.sum()),
                     "exp_origins": int((o <= s - C.W_OUT).sum()), "scored": bool(m.sum() >= C.MIN_BLOCK_ORIGINS)})
    return {"first_origin": C.iso(int(o.min())), "origins": int(len(o)), "blocks": info,
            "scored_blocks": {e: sum(1 for b in info if b["era"] == e and b["scored"]) for e in ("A", "B")}}


def part_b() -> dict:
    out = {"mec": {v: venue_design(v) for v in ("bn", "by")}}
    bn = D.rows("bn")
    out["trt_units"] = {}
    for row in ("R1", "R2"):
        t = D.trt_table(bn, row)
        out["trt_units"][row] = {"n": t.height, "units": t["symbol"].to_list(), "median_orig": [float(t["n_orig_1"].median()), float(t["n_orig_2"].median())]}
    # fixed sets (D-COSTOP-FIXSET): coins with a scored row in each of the three IS eras
    eras = ((C.BN_IS[0], C.ms(2023, 1, 1)), (C.ms(2023, 1, 1), C.ms(2025, 1, 1)), (C.ms(2025, 1, 1), C.BN_IS[1]))
    fx = {}
    for v, df in (("bn", bn), ("by", D.rows("by"))):
        e0 = (C.BY_IS[0] if v == "by" else C.BN_IS[0])
        ee = ((e0, eras[0][1]),) + eras[1:]
        sets = [set(df.filter((pl.col("origin") >= a) & (pl.col("origin") < b) & pl.col("stress_corr").is_not_null())["symbol"].unique().to_list()) for a, b in ee]
        fx[v] = {"per_era": [len(s) for s in sets], "fixed": sorted(set.intersection(*sets)), "n_fixed": len(set.intersection(*sets))}
    out["fixed_sets"] = fx
    out["bybit_L_set"] = D.bybit_fixed_set()
    er = D.er_fund()
    out["er_fund"] = {"trades": er.height, "by_spec_seg": er.group_by(["spec", "seg"]).len().sort(["spec", "seg"]).to_dicts(),
                      "first_entry": C.iso(int(er["entry_ms"].min())), "last_entry": C.iso(int(er["entry_ms"].max())), "symbols": er["symbol"].n_unique()}
    ts, st = D.btc_stress_hours()
    out["btc_stress"] = {"grid_from": C.iso(int(ts[0])), "grid_to": C.iso(int(ts[-1])), "stress_share": float(st.mean()),
                         "first_flag": C.iso(int(ts[np.argmax(st)]))}
    C.log("[b] counts", {v: out["mec"][v]["scored_blocks"] for v in out["mec"]}, {r: out["trt_units"][r]["n"] for r in out["trt_units"]},
          {v: fx[v]["n_fixed"] for v in fx}, len(out["bybit_L_set"]))
    return out


# ============================================================================ (c) MEC null simulations
PUB = {"bn": {"A21": (0.4545, 0.5276), "A23": (0.3880, 0.4991), "A25": (0.2668, 0.5094), "HO": (0.2455, 0.3982)},
       "by": {"A21": (0.4893, 0.5528), "A23": (0.4307, 0.5257), "A25": (0.3407, 0.5407), "HO": (0.3557, 0.4594)}}   # D-COSTOP-ERA (published)


def era_key(o: np.ndarray) -> np.ndarray:
    o = np.asarray(o, np.int64)
    return np.where(o < C.ms(2023, 1, 1), "A21", np.where(o < C.ms(2025, 1, 1), "A23", np.where(o < C.CUT, "A25", "HO")))


def sim_rows(df: pl.DataFrame, p: np.ndarray, rng: np.random.Generator) -> pl.DataFrame:
    """co_stops replaced by Binomial(btc_down_hours, p) (rows with stress_corr null keep 0; they are never scored)."""
    n = df["btc_down_hours"].to_numpy().astype(np.int64)
    return df.with_columns(pl.Series("co_stops", rng.binomial(np.maximum(n, 0), np.clip(p, 0, 1))))


def mec_eval(df: pl.DataFrame, venue: str, seed: int, B: int = 500) -> dict:
    A = D.per_origin(df)
    o = A["o"]
    lo, hi = (C.BN_IS if venue == "bn" else C.BY_IS)
    hlo, hhi = (C.BN_HO if venue == "bn" else C.BY_HO)
    blks = C.blocks(int(o.min()), lo, hi)
    res = {}
    for era, bl in (("A", [b for b in blks if b[0] < C.SEG_SPLIT]), ("B", [b for b in blks if b[0] >= C.SEG_SPLIT])):
        res[era] = C.trail_cell(*D.agg_arrays(A), bl, seed)
    res["HO"] = C.ho_cell(*D.agg_arrays(A), hlo, hhi, seed + 1, B=B)
    return res


def ratio_path(world: str, o: np.ndarray, venue: str) -> np.ndarray:
    """The true non-btc_beta / btc_beta co-stop ratio by origin in each simulated world: constant 0.77; slide = ln ratio linear from
    0.87 (2021-04) to 0.55 (2026-06), flat after; steps = the published era ratios (D-COSTOP-ERA) held within each era."""
    o = np.asarray(o, np.int64)
    if world == "constant":
        return np.full(len(o), 0.77)
    if world == "slide":
        t0, t1 = C.ms(2021, 4, 1), C.ms(2026, 6, 1)
        w = np.clip((o - t0) / (t1 - t0), 0, 1)
        return np.exp(math.log(0.87) + w * (math.log(0.55) - math.log(0.87)))
    ek = era_key(o)
    return np.array([PUB[venue][e][0] / PUB[venue][e][1] for e in ek])


def origin_effects(o_rows: np.ndarray, sigma: float, rng: np.random.Generator, phi: float = 0.75) -> np.ndarray:
    """Per-origin log shocks to the ratio, AR(1) over consecutive weekly origins (phi 0.75: consecutive 720 h windows share three
    quarters of their hours), marginal sd sigma, mapped to rows; mean-corrected (exp(u - sigma^2 / 2))."""
    uo = np.unique(o_rows)
    u = np.empty(len(uo))
    u[0] = rng.normal(0, sigma) if sigma > 0 else 0.0
    for i in range(1, len(uo)):
        u[i] = phi * u[i - 1] + (rng.normal(0, sigma * math.sqrt(1 - phi ** 2)) if sigma > 0 else 0.0)
    return np.exp(u[np.searchsorted(uo, o_rows)] - sigma ** 2 / 2)


def sim_world(df: pl.DataFrame, venue: str, world: str, sigma: float, rng: np.random.Generator, pb: float = 0.52) -> pl.DataFrame:
    o = df["origin"].to_numpy()
    beta = df["btc_beta"].to_numpy()
    p = np.where(beta, pb, pb * ratio_path(world, o, venue) * origin_effects(o, sigma, rng))
    return sim_rows(df, p, rng)


def seg_se(df: pl.DataFrame, lo: int, hi: int, seed: int, B: int = 300) -> float:
    """Circular block bootstrap SE of the ln pooled ratio over origins in [lo, hi) (killfut.costop.ratio_boot's design, B draws)."""
    from ai_trader.research.stresscorr import common as SC

    A = D.per_origin(df, lo, hi)
    a, b, c, d = A["cn"], A["dn"], A["cb"], A["db"]
    T = len(a)
    L = SC.block_len(T)
    rng = np.random.default_rng(seed)
    x = np.array([C.ratio_of(a[ix], b[ix], c[ix], d[ix]) for ix in (SC.circ_block_index(T, L, rng) for _ in range(B))])
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.std(np.log(x), ddof=1))


PUB_CI = {"bn": {"A21": (0.7982, 0.9214), "A23": (0.7388, 0.8235), "A25": (0.4842, 0.5678)},
          "by": {"A21": (0.8072, 0.9749), "A23": (0.7701, 0.8702), "A25": (0.5865, 0.6775)}}   # D-COSTOP-ERA 90 % intervals (published)
ERAS = {"bn": {"A21": (C.BN_IS[0], C.ms(2023, 1, 1)), "A23": (C.ms(2023, 1, 1), C.ms(2025, 1, 1)), "A25": (C.ms(2025, 1, 1), C.BN_IS[1])},
        "by": {"A21": (C.BY_IS[0], C.ms(2023, 1, 1)), "A23": (C.ms(2023, 1, 1), C.ms(2025, 1, 1)), "A25": (C.ms(2025, 1, 1), C.BY_IS[1])}}


def calibrate_sigma(frames: dict, rng: np.random.Generator, grid=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5), sims: int = 10) -> dict:
    """Choose the origin-shock sd whose simulated era-segment SEs (steps world) best match D-COSTOP-ERA's published interval widths
    (SE = ln(q95 / q05) / 3.29), in mean squared log ratio over the six IS era cells. Published numbers only."""
    target = {(v, e): math.log(hi / lo) / (2 * 1.6449) for v in PUB_CI for e, (lo, hi) in PUB_CI[v].items()}
    tab = {}
    for sg in grid:
        ses = {k: [] for k in target}
        for s in range(sims):
            for v in ("bn", "by"):
                x = sim_world(frames[v], v, "steps", sg, rng)
                for e, (lo, hi) in ERAS[v].items():
                    ses[(v, e)].append(seg_se(x, lo, hi, C.SEED + 60 + s))
        m = {k: float(np.mean(x)) for k, x in ses.items()}
        tab[sg] = {"se": {f"{k[0]}_{k[1]}": m[k] for k in m}, "loss": float(np.mean([math.log(m[k] / target[k]) ** 2 for k in target]))}
    best = min(tab, key=lambda q: tab[q]["loss"])
    return {"target_se": {f"{k[0]}_{k[1]}": v for k, v in target.items()}, "grid": {str(k): v for k, v in tab.items()}, "sigma": best}


def part_c() -> dict:
    rng = np.random.default_rng(C.SEED + 30)
    frames = {v: D.rows(v) for v in ("bn", "by")}
    cal = calibrate_sigma(frames, rng)
    sigma = cal["sigma"]
    C.log(f"[c] origin-shock sd calibrated to the published era intervals: {sigma}", {k: round(v["loss"], 3) for k, v in cal["grid"].items()})
    out = {"calibration": cal, "sigma": sigma}
    for world in ("constant", "slide", "steps", "constant_binomial"):
        stats = {v: {"A": [], "B": [], "HO": []} for v in ("bn", "by")}
        for s in range(S_MEC):
            for v in ("bn", "by"):
                x = sim_world(frames[v], v, "constant" if world == "constant_binomial" else world, 0.0 if world == "constant_binomial" else sigma, rng)
                r = mec_eval(x, v, C.SEED + 31 + s, B=300)
                for k in ("A", "B"):
                    stats[v][k].append((r[k]["interval"].get("mean"), r[k]["pass"], r[k]["contra"], r[k]["n_blocks"], r[k]["interval"].get("hac_se"),
                                        r[k]["mae_trail"] is not None and r[k]["mae_trail"] < r[k]["mae_exp"], r[k]["interval"].get("inside")))
                stats[v]["HO"].append((r["HO"].get("e_trail"), r["HO"]["pass"], r["HO"]["contra"], r["HO"].get("origins"), None,
                                       r["HO"].get("e_trail") is not None and abs(r["HO"]["e_trail"]) < abs(r["HO"]["e_exp"]),
                                       r["HO"].get("ci90") is not None and C.LO < r["HO"]["ci90"][0] and r["HO"]["ci90"][1] < C.HI))
        summ = {}
        for v in stats:
            for k, xs in stats[v].items():
                arr = np.array([np.nan if x[0] is None else x[0] for x in xs], float)
                summ[f"{v}_{k}"] = {"mean_e": float(np.nanmean(arr)), "sd_e": float(np.nanstd(arr)), "pass_rate": float(np.mean([x[1] for x in xs])),
                                    "contra_rate": float(np.mean([x[2] for x in xs])), "n_blocks": xs[0][3],
                                    "mean_hac_se": float(np.nanmean([np.nan if x[4] is None else x[4] for x in xs])),
                                    "trail_beats_exp_rate": float(np.mean([x[5] for x in xs])), "inside_band_rate": float(np.mean([bool(x[6]) for x in xs]))}
        is_joint = float(np.mean([all(stats[v][k][s][1] for v in ("bn", "by") for k in ("A", "B")) for s in range(S_MEC)]))
        ho_joint = float(np.mean([all(stats[v]["HO"][s][1] for v in ("bn", "by")) for s in range(S_MEC)]))
        both = float(np.mean([all(stats[v][k][s][1] for v in ("bn", "by") for k in ("A", "B", "HO")) for s in range(S_MEC)]))
        is_contra = float(np.mean([any(stats[v][k][s][2] for v in ("bn", "by") for k in ("A", "B")) for s in range(S_MEC)]))
        out[world] = {"cells": summ, "is_joint_pass": is_joint, "ho_joint_pass": ho_joint, "overall_pass": both, "is_any_contra": is_contra}
        C.log(f"[c] MEC {world}: IS joint {is_joint:.3f}, HO joint {ho_joint:.3f}, overall {both:.3f}, IS contra {is_contra:.3f}",
              {k: (round(v["mean_e"], 3), round(v["pass_rate"], 2)) for k, v in summ.items()})
    out["sims"] = S_MEC
    return out


# ============================================================================ (d) TRT null simulations
def _trt_once(df: pl.DataFrame, ctl: dict, row: str, controls, seed: int, reps: int = 200) -> dict:
    (a0, a1), (b0, b1) = C.TRT_R1 if row == "R1" else C.TRT_R2
    m1, m2 = C.TRT_MIN_ORIG[row]
    parts = []
    for k, (lo, hi), mn in ((1, (a0, a1), m1), (2, (b0, b1), m2)):
        cb = D.coin_block(df, lo, hi).filter((pl.col("n_orig") >= mn) & (pl.col("down") >= C.TRT_MIN_DOWN))
        x = cb.join(ctl[k], on="symbol", how="inner")
        parts.append(x.rename({c: f"{c}_{k}" for c in x.columns if c != "symbol"}))
    t = parts[0].join(parts[1], on="symbol", how="inner").filter(pl.col("symbol").is_in(ctl["units"])).sort("symbol")
    g1, X1, g2, X2 = D.trt_xy(t, "rate", controls)
    return C.trt_test(g1, X1, g2, X2, seed, reps=reps, n_perm=200)


def part_d() -> dict:
    bn = D.rows("bn")
    o = bn["origin"].to_numpy()
    beta = bn["btc_beta"].to_numpy()
    corr = bn["corr"].fill_null(np.nan).to_numpy().astype(float)
    ek = era_key(o)
    pn = np.array([PUB["bn"][e][0] for e in ek])
    pb = np.array([PUB["bn"][e][1] for e in ek])
    # linear-in-corr null: p = a_e + b_e corr with class means equal to the published class rates in each era (predictor-only means)
    pl_lin = np.full(len(o), np.nan)
    lin = {}
    for e in np.unique(ek):
        m = ek == e
        sc = m & bn["stress_corr"].is_not_null().to_numpy() & ~bn["unknown"].to_numpy()
        mn, mb = float(np.nanmean(corr[sc & ~beta])), float(np.nanmean(corr[sc & beta]))
        b_ = (PUB["bn"][e][1] - PUB["bn"][e][0]) / (mb - mn)
        a_ = PUB["bn"][e][0] - b_ * mn
        lin[e] = {"a": a_, "b": b_, "mean_corr_non": mn, "mean_corr_beta": mb}
        pl_lin[m] = a_ + b_ * np.nan_to_num(corr[m], nan=mb)
    pl_lin = np.clip(pl_lin, 0.005, 0.95)
    rng = np.random.default_rng(C.SEED + 40)
    ctl = {}
    for row in ("R1", "R2"):
        t = D.trt_table(bn, row)
        ctl[row] = {"units": t["symbol"].to_list(),
                    1: t.select("symbol", *[pl.col(f"{c}_1").alias(c) for c in ("lsig", "lturn", "n_days")]),
                    2: t.select("symbol", *[pl.col(f"{c}_2").alias(c) for c in ("lsig", "lturn", "n_days")])}
    syms = bn["symbol"].to_numpy()
    usyms = np.unique(syms)
    out = {"linear_null_params": lin}
    for world in ("class", "linear", "planted"):
        acc = {f"{row}_{cs}": [] for row in ("R1", "R2") for cs in ("spec", "registered")}
        for s in range(S_TRT):
            if world == "class":
                p = np.where(beta, pb, pn)
            elif world == "linear":
                p = pl_lin
            else:
                z = dict(zip(usyms, rng.normal(0, 1, len(usyms)), strict=True))
                p = np.where(beta, pb, pn) * np.exp(0.35 * np.array([z[q] for q in syms]) - 0.35 ** 2 / 2)
            sim = sim_rows(bn, p, rng)
            for row in ("R1", "R2"):
                for cs, controls in (("spec", D.CONTROLS_SPEC), ("registered", D.CONTROLS)):
                    r = _trt_once(sim, ctl[row], row, controls, C.SEED + 41 + s)
                    acc[f"{row}_{cs}"].append((r.get("rho"), r["pass"], r["fail"]))
        out[world] = {k: {"mean_rho": float(np.nanmean([np.nan if x[0] is None else x[0] for x in v])), "sd_rho": float(np.nanstd([np.nan if x[0] is None else x[0] for x in v])),
                          "pass_rate": float(np.mean([x[1] for x in v])), "fail_rate": float(np.mean([x[2] for x in v]))} for k, v in acc.items()}
        C.log(f"[d] TRT {world}:", {k: (round(v['mean_rho'], 3), v['pass_rate']) for k, v in out[world].items()})
    out["sims"] = S_TRT
    out["units"] = {r: len(ctl[r]["units"]) for r in ctl}
    return out


# ============================================================================ (e) power and IP-1
def part_e(c: dict, d: dict, b: dict) -> dict:
    from ai_trader.research.tftrait.common import power_trait

    out = {}
    out["MEC-COSTOP-TRAIL"] = {"slide_world": {k: c["slide"][k] for k in ("is_joint_pass", "ho_joint_pass", "overall_pass", "is_any_contra")},
                               "constant_world": {k: c["constant"][k] for k in ("is_joint_pass", "ho_joint_pass", "overall_pass", "is_any_contra")},
                               "stated_power_is": c["slide"]["is_joint_pass"], "stated_power_ho": c["slide"]["ho_joint_pass"],
                               "note": "stated power = the sliding world's pass rates (the published slide's ends; real classes and BTC down hours)"}
    k = len(D.CONTROLS)
    n1, n2 = d["units"]["R1"], d["units"]["R2"]
    out["TRT-COSTOP-XR"] = {"n": [n1, n2], "k": k, "power_rho_0.30": [power_trait(0.30, n1, 0.30, 0.10, 1.2816, k), power_trait(0.30, n2, 0.30, 0.10, 1.2816, k)],
                            "power_rho_0.35": [power_trait(0.35, n1, 0.30, 0.10, 1.2816, k), power_trait(0.35, n2, 0.30, 0.10, 1.2816, k)],
                            "power_rho_0.14": [power_trait(0.14, n1, 0.30, 0.10, 1.2816, k), power_trait(0.14, n2, 0.30, 0.10, 1.2816, k)],
                            "planted_sim_pass": [d["planted"]["R1_registered"]["pass_rate"], d["planted"]["R2_registered"]["pass_rate"]]}
    # REP-COSTOP-L: SE of ln ratio from D-COSTOP-ERA's Bybit HO interval [0.686, 0.860] (20 origins), scaled to 26 origins
    se20 = (math.log(0.8602853753842873) - math.log(0.686179050894835)) / (2 * 1.6449)
    se26 = se20 * math.sqrt(20 / 26)
    pw = {f"{r:.2f}": C.norm_cdf((math.log(C.L_BAR / r) - 1.6449 * se26) / se26) for r in (0.60, 0.63, 0.70, 0.77, 0.80)}
    out["REP-COSTOP-L"] = {"se_ln_20": se20, "se_ln_26": se26, "power_at_true_ratio": pw, "stated_power": pw["0.70"] * 0.5 + pw["0.77"] * 0.5,
                           "coins": len(b["bybit_L_set"])}
    ho = out["MEC-COSTOP-TRAIL"]["stated_power_ho"]
    out["ip1"] = {"MEC-COSTOP-TRAIL_ho_power": ho, "MEC-COSTOP-TRAIL-L": bool(ho < 0.5),
                  "TRT-COSTOP-XR_ho_power": out["TRT-COSTOP-XR"]["power_rho_0.30"][1], "TRT-COSTOP-XR-L": False,
                  "note": "IP-1: a later read is registered when the stated holdout power is < 0.5; TRT's holdout row (R2) needs a 2027 block 2 "
                          "of Binance rows, which needs a bn1h refresh (a download; user), so no TRT later read is registered"}
    C.log("[e] power", {k: v for k, v in out.items() if k != "ip1"}, out["ip1"])
    return out


# ============================================================================ (f) pins
def pins() -> dict:
    from ai_trader.research.gateaud import common as GC
    from ai_trader.research.gateaud import corr as G
    from ai_trader.research.killfut import costop as K
    from ai_trader.research.stresscorr import common as SC

    from . import later as L

    fns = {"costopx.common.ratio_of": C.ratio_of, "costopx.common.window_ratio": C.window_ratio, "costopx.common.trailing": C.trailing,
           "costopx.common.ho_cell": C.ho_cell, "costopx.data.per_origin": D.per_origin, "costopx.later.lake_panel": L.lake_panel,
           "costopx.later.lake_rows": L.lake_rows, "costopx.later.read_l": L.read_l, "gateaud.corr.classify_all": G.classify_all,
           "gateaud.corr.outcomes": G.outcomes, "gateaud.corr.stress_flags": G.stress_flags, "gateaud.corr._pearson_cols": G._pearson_cols,
           "gateaud.common.mondays": GC.mondays, "killfut.costop.ratio_boot": K.ratio_boot, "stresscorr.common.block_len": SC.block_len,
           "stresscorr.common.circ_block_index": SC.circ_block_index}
    p = {k: C.src_sha(f) for k, f in fns.items()}
    p["constants"] = (f"L_ORIGINS={C.L_ORIGINS};L_READ={C.L_READ};L_BAR={C.L_BAR};L_MIN_ORIGINS={C.L_MIN_ORIGINS};L_MIN_COINS={C.L_MIN_COINS};"
                      f"LO={C.LO};HI={C.HI};TRAIL_W={C.TRAIL_W};W_OUT={C.W_OUT};SEED={C.SEED};B={C.N_BOOT};SET={','.join(L.L_SET)};"
                      f"CORR_W={GC.CORR_W};CORR_MIN_OBS={GC.CORR_MIN_OBS};CORR_THR={GC.CORR_THR};CORR_STRESS_LOOKBACK={GC.CORR_STRESS_LOOKBACK};"
                      f"CORR_MIN_STRESS={GC.CORR_MIN_STRESS}")
    return p


def part_f(b: dict) -> dict:
    from . import later as L

    return {"pins": pins(), "L_SET_equals_HO_set": L.L_SET == tuple(b["bybit_L_set"]), "n_set": len(L.L_SET)}


def run() -> dict:
    a = part_a()
    C.save("premise_a.json", a)
    b = part_b()
    C.save("premise_b.json", b)
    c = part_c()
    C.save("premise_c.json", c)
    d = part_d()
    C.save("premise_d.json", d)
    e = part_e(c, d, b)
    C.save("premise_e.json", e)
    f = part_f(b)
    C.save("premise_f.json", f)
    checks = {
        "a_rb1_eight_cells_exact": a["ok"],
        "b_blocks_scored_each_cell_ge_5": all(b["mec"][v]["scored_blocks"][e_] >= 5 for v in ("bn", "by") for e_ in ("A", "B")),
        "b_trt_units_R1_ge_25": b["trt_units"]["R1"]["n"] >= 25,
        "b_trt_units_R2_ge_100": b["trt_units"]["R2"]["n"] >= 100,
        "c_constant_null_mean_error_within_0.03": all(abs(v["mean_e"]) < 0.03 for k, v in c["constant"]["cells"].items()),
        "c_constant_null_is_contra_le_0.10": c["constant"]["is_any_contra"] <= 0.10,
        "c_slide_null_lag_bias_positive_era_B": all(c["slide"]["cells"][f"{v}_B"]["mean_e"] > 0 for v in ("bn", "by")),
        "d_class_null_registered_bias_within_0.05": all(abs(d["class"][f"{r}_registered"]["mean_rho"]) < 0.05 for r in ("R1", "R2")),
        "d_class_null_registered_pass_le_0.10": all(d["class"][f"{r}_registered"]["pass_rate"] <= 0.10 for r in ("R1", "R2")),
        "d_linear_null_registered_upward_bias_lt_0.05": all(d["linear"][f"{r}_registered"]["mean_rho"] < 0.05 for r in ("R1", "R2")),
        "d_linear_null_registered_pass_le_0.10": all(d["linear"][f"{r}_registered"]["pass_rate"] <= 0.10 for r in ("R1", "R2")),
        "d_planted_detected_R2": d["planted"]["R2_registered"]["mean_rho"] > 0.15,
        "f_later_set_equals_ho_set": f["L_SET_equals_HO_set"],
    }
    pr = {"id": "D-COSTOPX-P", "checks": checks, "all_pass": all(checks.values()), "inputs": a["inputs"], "pins": f["pins"],
          "trt_units": {r: b["trt_units"][r]["units"] for r in ("R1", "R2")}, "power": e}
    C.save("premise.json", pr)
    C.log("[premise] all_pass", pr["all_pass"], {k: v for k, v in checks.items() if not v})
    return pr


if __name__ == "__main__":
    run()
    sys.exit(0)
