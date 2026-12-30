"""CRYTRAIT premise D-CRYTRAIT-P (charter v3 PS-1 / RB-1): reproductions, panel QA, counts per half, floors from counts,
synthetic metric checks and power. No statistic on any CRYTRAIT target (no weekend ratio, no variance ratio and no
persistence correlation of any coin is computed or printed).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 \
        --name crytrait -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.crytrait.premise all

  a  RB-1 H-W1 (R-VOL-1, the pooled weekend multiplier the desk's weekend calls lean on): studies.weekend_study +
     verdicts.h_w1 at H-W1's run time; clean_holdout median rv_ratio 0.8178811 over 18 weekends must be exact (OLDREAD's
     reproduction); the llm_in_sample row is OLDREAD's allowed failure (H-W1 predates the repo) and is reported only.
  b  RB-1 TRT-SIGBIAS (the parent trait number and the trait method this programme follows): partial rho 0.343171 (IS) /
     0.511627 (HO) and the permutation p rebuilt from SIGAUD's daily table with sigaud.run.half_table and
     sigaud.stats.partial_spearman, and equal through crytrait.common.trait_test's estimator.
  c  RB-1 D-ALLPERP-PIT: its eligibility counts (424 coins, 99 closed, in both IS halves; 0 in the HO halves) rebuilt with this
     module's raw loader.
  d  Panel QA and counts: symbol types (TradFi perps sit inside allperp), burn-in, eligible coins per segment at the spec floors
     and at the registered floors, TRX C membership variants, the lake 1h arm, the daily VR(5) arm.
  e  Synthetic metric sanity: the weekend ratio's two estimators (sampling sd under iid Student-t(4) and GARCH-t(5) at the
     counts; the primary is chosen by a fixed rule), Lo-MacKinlay VR on iid / AR(1) / gapped series and z* under the null,
     floors, the trait test on degenerate inputs.
  f  Power (PS-1 e) and IP-1: the synthetic sampling sd at the counts with the ideation's in-sample reliabilities.
"""

from __future__ import annotations

import math
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.crytrait import common as C
from ai_trader.research.crytrait import data as D

W1_AS_OF = datetime(2026, 11, 7, 17, 16, 56, tzinfo=UTC)          # H-W1's run time (OLDREAD premise)
W1_REC = {"llm_in_sample": (0.7734733787524156, 326), "clean_holdout": (0.8178811407761732, 18)}
SIGBIAS_REC = {"IS": 0.343171, "HO": 0.511627}
PIT_REC = {"eligible_both_IS": 424, "eligible_both_IS_closed": 99, "eligible_both_HO": 0, "IS1": 541, "IS2": 579, "HO1": 0, "HO2": 0}
SWITCH_RATIO = 1.25        # the primary weekend statistic becomes w_abs iff sd(w_sq) / sd(w_abs) >= 1.25 (iid t(4), HO counts)
REL_IDEATION = {"TRT-WKND-COIN": 0.4, "TRT-VR-COIN": 0.5}   # the ideation's per-coin in-sample reliabilities
RHO_TRUE = 0.5                                             # the ideation's true persistence behind its MDE


def _close(a, b, tol=1e-9) -> bool:
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol


# ============================================================================ a: H-W1
def part_a() -> dict:
    from ai_trader.research import verdicts
    from ai_trader.research.studies import weekend_study
    from ai_trader.research.trend_zoo_study import UNIVERSE

    wk = weekend_study(list(UNIVERSE), W1_AS_OF)
    v = verdicts.h_w1(wk)
    got = {s: v[s][1] for s in v}
    ho = got.get("clean_holdout", {})
    is_ = got.get("llm_in_sample", {})
    res = {"h_w1": got, "recorded": W1_REC,
           "ho_exact": bool(_close(ho.get("median_rv_ratio"), W1_REC["clean_holdout"][0]) and ho.get("n_weekends") == W1_REC["clean_holdout"][1]),
           "is_note": f"allowed failure (OLDREAD): rebuilt {is_.get('median_rv_ratio')} / {is_.get('n_weekends')} weekends vs recorded 0.77347 / 326"}
    res["checks"] = {"h_w1_ho_exact": res["ho_exact"]}
    C.save("premise_a.json", res)
    return res


# ============================================================================ b: TRT-SIGBIAS
def part_b() -> dict:
    from ai_trader.research.sigaud import common as SC
    from ai_trader.research.sigaud import data as SD
    from ai_trader.research.sigaud import run as SR
    from ai_trader.research.sigaud import stats as SS

    Dd = SD.daily()
    stored = C.TC.read_json(SC.OUT / "res_sigbias.json")["segments"]
    F = Dd.filter(pl.col("full") & pl.col("age_d").is_not_null())
    rep = {}
    for seg, (h1, h2) in SC.HALVES.items():
        a, b = SR.half_table(F, *h1), SR.half_table(F, *h2)
        j = a.join(b, on="sym", suffix="_2").filter((pl.col("n") >= SR.MIN_ORIGINS_HALF) & (pl.col("n_2") >= SR.MIN_ORIGINS_HALF)
                                                     & (pl.col("qv") > 0) & (pl.col("qv_2") > 0) & (pl.col("age") > 0) & (pl.col("age_2") > 0))
        X1 = np.column_stack([np.log(j["qv"].to_numpy()), j["lsig"].to_numpy(), np.log(j["age"].to_numpy())])
        X2 = np.column_stack([np.log(j["qv_2"].to_numpy()), j["lsig_2"].to_numpy(), np.log(j["age_2"].to_numpy())])
        p = SS.partial_spearman(j["b"].to_numpy(), X1, j["b_2"].to_numpy(), X2)
        mine = C.trait_test(j["b"].to_numpy(), X1, j["b_2"].to_numpy(), X2, "TRT-WKND-COIN", reps=50, n_perm=10)
        rep[seg] = {"coins": j.height, "rho": p["rho"], "stored_rho": stored[seg]["primary"]["rho"], "p_perm": p["p_perm"],
                    "stored_p_perm": stored[seg]["primary"]["p_perm"], "crytrait_rho": mine["rho"], "recorded_6dp": SIGBIAS_REC[seg],
                    "exact": bool(_close(p["rho"], stored[seg]["primary"]["rho"]) and _close(p["p_perm"], stored[seg]["primary"]["p_perm"])
                                  and j.height == stored[seg]["coins"] and _close(mine["rho"], p["rho"]) and abs(p["rho"] - SIGBIAS_REC[seg]) < 5e-7)}
    res = {"sigbias": rep, "checks": {"sigbias_exact": all(v["exact"] for v in rep.values())}}
    C.save("premise_b.json", res)
    return res


# ============================================================================ c: D-ALLPERP-PIT
def part_c() -> dict:
    got = D.pit_counts()
    ok = (got["eligible_both_IS"] == PIT_REC["eligible_both_IS"] and got["eligible_both_IS_closed"] == PIT_REC["eligible_both_IS_closed"]
          and got["eligible_both_HO"] == PIT_REC["eligible_both_HO"] and all(got["eligible_per_half"][h] == PIT_REC[h] for h in ("IS1", "IS2", "HO1", "HO2")))
    stored = C.TC.read_json(C.ROOT / "data" / "research" / "ideation13" / "D-ALLPERP-PIT.json")
    res = {"rebuilt": got, "recorded": PIT_REC, "stored_file_counts": {k: stored.get(k) for k in ("eligible_both_IS", "eligible_both_IS_closed", "eligible_both_HO")},
           "checks": {"allperp_pit_counts_exact": bool(ok)}}
    C.save("premise_c.json", res)
    return res


# ============================================================================ d: QA and counts
def _counts_daily(P: pl.DataFrame, halves, fl) -> dict:
    """Coins with >= floors of finite weekend / weekday returns in both halves, a nonzero |r| on both sides, positive
    turnover and age (counts only)."""
    lo, mid, hi = halves

    def side(a, b):
        g = P.filter((pl.col("t") >= a) & (pl.col("t") < b) & pl.col("r").is_finite())
        g = g.with_columns(pl.Series("wk", C.is_weekend(g["t"].to_numpy())))
        return g.group_by("sym").agg(pl.col("wk").sum().alias("n_wk"), (~pl.col("wk")).sum().alias("n_wd"),
                                     ((pl.col("r") != 0) & pl.col("wk")).sum().alias("nz_wk"), ((pl.col("r") != 0) & ~pl.col("wk")).sum().alias("nz_wd"),
                                     pl.col("turnover").mean().alias("turn"), pl.col("age_d").mean().alias("age"), pl.col("closed").first().alias("closed"),
                                     pl.col("age_d").min().alias("age_min"))
    a, b = side(lo, mid), side(mid, hi)
    j = a.join(b, on="sym", suffix="_2")
    ok = ((pl.col("n_wk") >= fl["wk1"]) & (pl.col("n_wd") >= fl["wd1"]) & (pl.col("n_wk_2") >= fl["wk2"]) & (pl.col("n_wd_2") >= fl["wd2"])
          & (pl.col("nz_wk") > 0) & (pl.col("nz_wd") > 0) & (pl.col("nz_wk_2") > 0) & (pl.col("nz_wd_2") > 0)
          & (pl.col("turn") > 0) & (pl.col("turn_2") > 0) & (pl.col("age") > 0) & (pl.col("age_2") > 0))
    e = j.filter(ok)
    return {"n": e.height, "closed": int(e["closed"].sum()) if e.height else 0, "young_lt180d": int((e["age_min"] < C.YOUNG_D).sum()) if e.height else 0,
            "median_n_wk": [float(e["n_wk"].median()) if e.height else None, float(e["n_wk_2"].median()) if e.height else None],
            "median_n_wd": [float(e["n_wd"].median()) if e.height else None, float(e["n_wd_2"].median()) if e.height else None]}


def _counts_vr(P: pl.DataFrame, halves, n1: int, n2: int, member_h1: bool, member_start: bool = False) -> dict:
    lo, mid, hi = halves

    def side(a, b):
        g = P.filter((pl.col("t") >= a) & (pl.col("t") < b))
        agg = [pl.col("r").is_finite().sum().alias("n"), pl.col("turnover").mean().alias("turn"), pl.col("age_d").mean().alias("age")]
        if "member" in P.columns:
            agg += [pl.col("member").any().alias("member_any"), pl.col("member").filter(pl.col("t") < a + C.DAY).any().alias("member_start")]
        return g.group_by("sym").agg(agg)
    a, b = side(lo, mid), side(mid, hi)
    j = a.join(b, on="sym", suffix="_2")
    ok = (pl.col("n") >= n1) & (pl.col("n_2") >= n2) & (pl.col("turn") > 0) & (pl.col("turn_2") > 0) & (pl.col("age") > 0) & (pl.col("age_2") > 0)
    if member_h1:
        ok &= pl.col("member_any")
    if member_start:
        ok &= pl.col("member_start").fill_null(False) & pl.col("member_start_2").fill_null(False)
    e = j.filter(ok)
    return {"n": e.height, "median_returns": [float(e["n"].median()) if e.height else None, float(e["n_2"].median()) if e.height else None]}


def part_d() -> dict:
    u = D.universe()
    types = {}
    for m in u["symbols"].values():
        types[m.get("type") or "(crypto, blank)"] = types.get(m.get("type") or "(crypto, blank)", 0) + 1
    snap = D.snapshot_daily()
    Pall = D.daily_panel(types=None, burn=False)
    P = pl.read_parquet(D.SNAP)
    Praw = D.daily_panel(burn=False)
    res = {"allperp_as_of": u["as_of"], "types": types, "rows_all_types": Pall.height, "rows_crypto": P.height, "rows_crypto_no_burn": Praw.height,
           "crypto_symbols": int(P["sym"].n_unique()), "burn_removed_rows": Praw.height - P.height,
           "last_bar_utc": C.iso(int(P["t"].max())), "first_bar_utc": C.iso(int(P["t"].min()))}
    p_rows, p_tmax = P.height, int(P["t"].max())
    # TradFi inside the D-ALLPERP-PIT count rule
    res["pit_rule_by_type_IS"] = D.pit_counts()["eligible_both_IS_by_type"]
    floors = {"wknd": {}, "vr": {}, "vr_daily": {}}
    counts = {"wknd": {}, "wknd_spec_floor": {}, "wknd_alt_ho_floor": {}, "wknd_all_types": {}, "vr_member_h1": {}, "vr_member_start": {},
              "vr_all_c": {}, "vr2": {}, "vr_daily": {}, "lake_1h": {}}
    for seg in C.SEGMENTS:
        h = C.D_HALVES[seg]
        fl = D.floors_daily(h)
        floors["wknd"][seg] = fl
        counts["wknd"][seg] = _counts_daily(P, h, fl)
        spec = {"wk1": C.SPEC_WK, "wd1": C.SPEC_WD, "wk2": C.SPEC_WK, "wd2": C.SPEC_WD}
        counts["wknd_spec_floor"][seg] = _counts_daily(P, h, spec)
        counts["wknd_all_types"][seg] = _counts_daily(Pall, h, fl)
        if seg == "clean_holdout":
            counts["wknd_alt_ho_floor"] = {str(f): _counts_daily(P, h, {"wk1": f, "wd1": fl["wd1"], "wk2": f, "wd2": fl["wd2"]})["n"] for f in (16, 18, 20, 22, 24, 26)}
        lo, mid, hi = h
        fd = {"n1": C.floor(C.SPEC_VR, C.calendar_days(lo, mid)["days"]), "n2": C.floor(C.SPEC_VR, C.calendar_days(mid, hi)["days"])}
        floors["vr_daily"][seg] = fd
        counts["vr_daily"][seg] = _counts_vr(P, h, fd["n1"], fd["n2"], member_h1=False)
    del Pall, Praw
    P4 = D.c4_panel()
    res["c4"] = {"symbols": int(P4["sym"].n_unique()), "rows": P4.height, "in_allperp": int(P4.filter(pl.col("in_allperp"))["sym"].n_unique()),
                 "last_bar_utc": C.iso(int(P4["t"].max())), "members_per_day_2025_on": "30 (premise exploration: every day 2025-01-01 .. 2026-12-18)"}
    for seg in C.SEGMENTS:
        lo, mid, hi = C.V_HALVES[seg]
        fv = {"n1": C.floor(C.SPEC_VR, D.calendar_bars(lo, mid, C.H4)), "n2": C.floor(C.SPEC_VR, D.calendar_bars(mid, hi, C.H4)),
              "calendar_bars": [D.calendar_bars(lo, mid, C.H4), D.calendar_bars(mid, hi, C.H4)]}
        floors["vr"][seg] = fv
        counts["vr_member_h1"][seg] = _counts_vr(P4, C.V_HALVES[seg], fv["n1"], fv["n2"], member_h1=True)
        counts["vr_member_start"][seg] = _counts_vr(P4, C.V_HALVES[seg], fv["n1"], fv["n2"], member_h1=False, member_start=True)
        counts["vr_all_c"][seg] = _counts_vr(P4, C.V_HALVES[seg], fv["n1"], fv["n2"], member_h1=False)
    del P4, P
    syms = D.lake_crypto_symbols("1h")
    L = D.lake_panel(syms, "1h")
    res["lake_1h"] = {"crypto_symbols": len(syms), "rows": L.height}
    for seg in C.SEGMENTS:
        flh = D.floors_hourly(C.D_HALVES[seg])
        counts["lake_1h"][seg] = _counts_daily(L, C.D_HALVES[seg], flh) | {"floors": flh}
    syms4 = D.lake_crypto_symbols("4h")
    L4 = D.lake_panel(syms4, "4h")
    first4 = L4.group_by("sym").agg(pl.col("t").min().alias("first"))
    res["lake_4h"] = {"crypto_symbols": len(syms4), "listed_before_cutoff": int((first4["first"] < C.CUT).sum()),
                      "listed_by_2026_11_01": int((first4["first"] <= C.ms(2026, 11, 1)).sum()), "symbols": syms4}
    res["panel_daily"] = snap
    res["floors"] = floors
    res["counts"] = counts
    res["lake_1h_symbols"] = syms
    res["checks"] = {"crypto_panel_nonempty": p_rows > 0, "complete_daily_bars_only": p_tmax + C.DAY <= int(datetime.fromisoformat(u["as_of"]).timestamp() * 1000),
                     "units_wknd_ge_30": all(counts["wknd"][s]["n"] >= 30 for s in C.SEGMENTS),
                     "units_vr_ge_30": all(counts["vr_member_h1"][s]["n"] >= 30 for s in C.SEGMENTS)}
    C.save("premise_d.json", res)
    return res


# ============================================================================ e: synthetic metric sanity
def sim_w_sd(n_wk: int, n_wd: int, nu: float = 4.0, reps: int = 4000, garch: bool = False, seed: int = C.SEED) -> dict:
    """Sampling sd of w_sq and w_abs for one coin-half with n_wk weekend and n_wd weekday days and no true weekend effect."""
    rng = np.random.default_rng(seed)
    n = n_wk + n_wd
    wk = np.zeros(n, bool)
    wk[np.linspace(0, n - 1, n_wk).round().astype(int)] = True
    out = {"w_sq": [], "w_abs": []}
    for _ in range(reps):
        z = rng.standard_t(nu, n) / math.sqrt(nu / (nu - 2))
        if garch:
            om, al, be = 0.05, 0.10, 0.85
            h = np.empty(n)
            r = np.empty(n)
            h[0] = om / (1 - al - be)
            for t in range(n):
                if t:
                    h[t] = om + al * r[t - 1] ** 2 + be * h[t - 1]
                r[t] = math.sqrt(h[t]) * z[t]
        else:
            r = z
        w = C.wknd_ratio(r, wk)
        out["w_sq"].append(w["w_sq"])
        out["w_abs"].append(w["w_abs"])
    a, b = np.asarray(out["w_sq"]), np.asarray(out["w_abs"])
    return {"sd_w_sq": float(np.nanstd(a)), "sd_w_abs": float(np.nanstd(b)), "mean_w_sq": float(np.nanmean(a)), "mean_w_abs": float(np.nanmean(b)),
            "ratio": float(np.nanstd(a) / np.nanstd(b))}


def sim_vr_sd(n: int, q: int, nu: float = 4.0, reps: int = 2000, seed: int = C.SEED) -> dict:
    rng = np.random.default_rng(seed)
    v, z = [], []
    st = np.zeros(n, bool)
    st[0] = True
    for _ in range(reps):
        r = rng.standard_t(nu, n)
        o = C.lo_mackinlay(r, st, q)
        v.append(o["ln_vr"])
        z.append(o["z_star"])
    v, z = np.asarray(v), np.asarray(z)
    return {"sd_ln_vr": float(np.nanstd(v)), "mean_ln_vr": float(np.nanmean(v)), "sd_z_star": float(np.nanstd(z)), "mean_z_star": float(np.nanmean(z))}


def _control_check(n_coins: int = 300, seed: int = C.SEED + 61) -> dict:
    rng = np.random.default_rng(seed)
    lo, mid, hi = C.D_HALVES["llm_in_sample"]
    t = np.arange(lo, hi, C.DAY, dtype=np.int64)
    wk = C.is_weekend(t)
    rows = []
    for i in range(n_coins):
        m = math.exp(rng.normal(0, 0.25))
        sc = np.where(wk, m, 1.0) * 0.04 * math.exp(rng.normal(0, 0.5))
        r = rng.standard_t(4, len(t)) * sc
        r[0] = np.nan
        rows.append(pl.DataFrame({"sym": f"S{i:04d}", "t": t, "r": r, "turnover": np.full(len(t), math.exp(rng.normal(15, 1.5))),
                                  "age_d": 100.0 + rng.uniform(0, 900) + (t - t[0]) / C.DAY, "closed": False}))
    T = D.wknd_table(pl.concat(rows), (lo, mid, hi), D.floors_daily((lo, mid, hi)))
    a = C.trait_test(T["w_abs"].to_numpy(), D.X(T, "", D.CTRL_W), T["w_abs_2"].to_numpy(), D.X(T, "_2", D.CTRL_W), "TRT-WKND-COIN", reps=100, n_perm=100)
    b = C.trait_test(T["w_abs"].to_numpy(), D.X(T, "", D.CTRL), T["w_abs_2"].to_numpy(), D.X(T, "_2", D.CTRL), "TRT-WKND-COIN", reps=100, n_perm=100)
    return {"n": T.height, "rho_weekday_control": a["rho"], "rho_allday_control": b["rho"], "true_multiplier_sd_ln": 0.25}


def part_e(d: dict) -> dict:
    rng = np.random.default_rng(C.SEED + 7)
    chk = {}
    # Lo-MacKinlay on iid, AR(1) and gapped series
    r = rng.standard_normal(200_000)
    st = np.zeros(len(r), bool)
    st[0] = True
    iid = C.lo_mackinlay(r, st, 6)
    e = rng.standard_normal(200_000)
    x = np.empty_like(e)
    x[0] = e[0]
    for t in range(1, len(e)):
        x[t] = 0.2 * x[t - 1] + e[t]
    ar = C.lo_mackinlay(x, st, 6)
    chk["vr_iid_near_1"] = abs(iid["vr"] - 1) < 0.02
    chk["vr_ar1_matches_theory"] = abs(ar["vr"] - C.vr_ar1(0.2, 6)) < 0.03
    # a gap: two runs of an AR(1) concatenated with the run flag equals the pooled windows of the separate runs
    st2 = st.copy()
    st2[100_000] = True
    g = C.lo_mackinlay(x, st2, 6)
    chk["vr_gap_handled"] = abs(g["vr"] - ar["vr"]) < 0.01 and g["windows"] == ar["windows"] - 5
    nul = sim_vr_sd(600, 6, reps=600)
    chk["z_star_null_sd_near_1"] = 0.8 < nul["sd_z_star"] < 1.2
    # floors and degenerate inputs
    w0 = C.wknd_ratio(np.zeros(10), np.array([True, False] * 5))
    w1 = C.wknd_ratio(np.ones(4), np.zeros(4, bool))
    chk["wknd_floors_nan"] = not np.isfinite(w0["w_sq"]) and not np.isfinite(w0["w_abs"]) and not np.isfinite(w1["w_abs"])
    chk["vr_short_nan"] = not np.isfinite(C.lo_mackinlay(np.ones(5), np.array([True] + [False] * 4), 6)["vr"])
    chk["vr_constant_nan"] = not np.isfinite(C.lo_mackinlay(np.ones(100), np.array([True] + [False] * 99), 6)["vr"])
    b = rng.standard_normal(60)
    Xc = np.column_stack([b, b])        # a collinear control pair
    t = C.trait_test(b, Xc, rng.standard_normal(60), Xc, "TRT-WKND-COIN", reps=50, n_perm=50)
    chk["trait_collinear_finite_or_nan"] = t.get("rho") is None or np.isfinite(t["rho"]) or np.isnan(t["rho"])
    t9 = C.trait_test(b[:9], Xc[:9], b[:9], Xc[:9], "TRT-WKND-COIN", reps=10, n_perm=10)
    chk["trait_small_n_none"] = t9.get("rho") is None and t9["verdict"] == "inconclusive"
    # the vol-level control: on synthetic coins whose only persistent feature is a weekend multiplier (base scales random), an
    # all-day vol level contains the weekend numerator and partials out part of the trait; the weekday level does not
    ctl = _control_check()
    chk["control_check_finite"] = bool(np.isfinite(ctl["rho_weekday_control"]) and np.isfinite(ctl["rho_allday_control"]))   # descriptive
    # the weekend estimators at the counts
    cw = d["counts"]["wknd"]
    sims = {}
    for seg in C.SEGMENTS:
        mk, md = cw[seg]["median_n_wk"], cw[seg]["median_n_wd"]
        sims[seg] = {f"half{i + 1}": {"n_wk": int(mk[i]), "n_wd": int(md[i]), "t4": sim_w_sd(int(mk[i]), int(md[i]), seed=C.SEED + 11 + i),
                                      "garch_t5": sim_w_sd(int(mk[i]), int(md[i]), nu=5.0, reps=1500, garch=True, seed=C.SEED + 21 + i)} for i in range(2)}
    ho_ratio = float(np.mean([sims["clean_holdout"][h]["t4"]["ratio"] for h in ("half1", "half2")]))
    primary = "w_abs" if ho_ratio >= SWITCH_RATIO else "w_sq"
    chk["w_abs_unbiased_null"] = all(abs(sims[s][h]["t4"]["mean_w_abs"]) < 0.1 for s in C.SEGMENTS for h in ("half1", "half2"))
    res = {"vr_iid": iid, "vr_ar1": ar | {"theory": C.vr_ar1(0.2, 6)}, "vr_gap": g, "z_star_null": nul, "wknd_sims": sims, "control_check": ctl,
           "ho_sd_ratio_t4": ho_ratio, "wknd_primary": primary,
           "rule": f"primary = w_abs iff sd(w_sq) / sd(w_abs) >= {SWITCH_RATIO} under iid t(4) at the clean_holdout median counts (mean of the two halves); else the ideation's w_sq",
           "checks": chk}
    C.save("premise_e.json", res)
    return res


# ============================================================================ f: power and IP-1
def _atten(s1: float, s2: float, s1_is: float, s2_is: float, rel_is: float, rho_true: float = RHO_TRUE) -> dict:
    """True trait variance tau^2 calibrated so the in-sample per-half reliability is rel_is (mean of the two IS halves); the
    observed correlation of a segment is rho_true x sqrt(rel_1 rel_2)."""
    s_is2 = 0.5 * (s1_is ** 2 + s2_is ** 2)
    tau2 = rel_is / (1 - rel_is) * s_is2
    r1, r2 = tau2 / (tau2 + s1 ** 2), tau2 / (tau2 + s2 ** 2)
    return {"tau": math.sqrt(tau2), "rel1": r1, "rel2": r2, "rho_obs": rho_true * math.sqrt(r1 * r2)}


def part_f(d: dict, e: dict) -> dict:
    prim = e["wknd_primary"]
    key = "sd_w_abs" if prim == "w_abs" else "sd_w_sq"
    sims = e["wknd_sims"]
    s = {seg: [sims[seg][h]["t4"][key] for h in ("half1", "half2")] for seg in C.SEGMENTS}
    out = {"wknd": {}, "vr": {}}
    for seg in C.SEGMENTS:
        n = d["counts"]["wknd"][seg]["n"]
        a = _atten(s[seg][0], s[seg][1], s["llm_in_sample"][0], s["llm_in_sample"][1], REL_IDEATION["TRT-WKND-COIN"])
        out["wknd"][seg] = {"n": n, "sd_trait": s[seg], **a,
                            "power_at_rho_obs": C.power_trait(a["rho_obs"], n, C.TARGET["TRT-WKND-COIN"], C.LB_BAR["TRT-WKND-COIN"], 1.2816, 3),
                            "power_at_0.2": C.power_trait(0.2, n, C.TARGET["TRT-WKND-COIN"], C.LB_BAR["TRT-WKND-COIN"], 1.2816, 3),
                            "power_at_0.3": C.power_trait(0.3, n, C.TARGET["TRT-WKND-COIN"], C.LB_BAR["TRT-WKND-COIN"], 1.2816, 3)}
    sv = {}
    for seg in C.SEGMENTS:
        med = d["counts"]["vr_member_h1"][seg]["median_returns"]
        sv[seg] = [sim_vr_sd(int(med[i]), C.Q_4H, reps=800, seed=C.SEED + 31 + i)["sd_ln_vr"] for i in range(2)]
    for seg in C.SEGMENTS:
        n = d["counts"]["vr_member_h1"][seg]["n"]
        a = _atten(sv[seg][0], sv[seg][1], sv["llm_in_sample"][0], sv["llm_in_sample"][1], REL_IDEATION["TRT-VR-COIN"])
        out["vr"][seg] = {"n": n, "sd_trait": sv[seg], **a,
                          "power_at_rho_obs": C.power_trait(a["rho_obs"], n, C.TARGET["TRT-VR-COIN"], C.LB_BAR["TRT-VR-COIN"], 1.2816, 3),
                          "power_at_0.2": C.power_trait(0.2, n, C.TARGET["TRT-VR-COIN"], C.LB_BAR["TRT-VR-COIN"], 1.2816, 3),
                          "power_at_0.3": C.power_trait(0.3, n, C.TARGET["TRT-VR-COIN"], C.LB_BAR["TRT-VR-COIN"], 1.2816, 3)}
    # later reads: an 18-month predictor window (2025-07-01 .. 2027-01-01) into a forward 6-month window (2027-01-01 .. 07-01);
    # synthetic sd at 90 % coverage of each window; units assumed: the holdout's count (daily) and the lake's crypto 4h perps
    # listed by 2026-11-01 (>= 120 4h returns before 2027-01-01)
    c1, c2 = C.calendar_days(C.L_WINDOWS[0], C.L_WINDOWS[1]), C.calendar_days(C.L_WINDOWS[1], C.L_WINDOWS[2])
    lw = [sim_w_sd(int(0.9 * c["weekend"]), int(0.9 * c["weekday"]), reps=2000, seed=C.SEED + 41 + i)[key] for i, c in enumerate((c1, c2))]
    nl = d["counts"]["wknd"]["clean_holdout"]["n"]
    al = _atten(lw[0], lw[1], s["llm_in_sample"][0], s["llm_in_sample"][1], REL_IDEATION["TRT-WKND-COIN"])
    later_w = {"n_assumed": nl, "windows": [c1, c2], "sd_trait": lw, **al, "power_at_rho_obs": C.power_trait(al["rho_obs"], nl, 0.2, 0.1, 1.2816, 3),
               "power_at_0.2": C.power_trait(0.2, nl, 0.2, 0.1, 1.2816, 3), "power_at_0.3": C.power_trait(0.3, nl, 0.2, 0.1, 1.2816, 3)}
    nb = [int(0.9 * 6 * c["days"]) for c in (c1, c2)]
    lv = [sim_vr_sd(n_, C.Q_4H, reps=600, seed=C.SEED + 51 + i)["sd_ln_vr"] for i, n_ in enumerate(nb)]
    nv = d["lake_4h"]["listed_by_2026_11_01"]
    av = _atten(lv[0], lv[1], sv["llm_in_sample"][0], sv["llm_in_sample"][1], REL_IDEATION["TRT-VR-COIN"])
    later_v = {"n_assumed": nv, "bars": nb, "sd_trait": lv, **av, "power_at_rho_obs": C.power_trait(av["rho_obs"], nv, 0.2, 0.05, 1.2816, 3),
               "power_at_0.2": C.power_trait(0.2, nv, 0.2, 0.05, 1.2816, 3), "power_at_0.3": C.power_trait(0.3, nv, 0.2, 0.05, 1.2816, 3)}
    ho_w, ho_v = out["wknd"]["clean_holdout"], out["vr"]["clean_holdout"]
    ip1 = {"TRT-WKND-COIN": bool(min(ho_w["power_at_rho_obs"], ho_w["power_at_0.2"]) < 0.5),
           "TRT-VR-COIN": bool(min(ho_v["power_at_rho_obs"], ho_v["power_at_0.2"]) < 0.5)}
    res = {"power": out, "later_power": {"TRT-WKND-COIN-L": later_w, "TRT-VR-COIN-L": later_v}, "ip1_later_read_needed": ip1,
           "rule": "IP-1: a later read is registered iff the clean_holdout power at the attenuated effect (true persistence 0.5, the ideation's IS reliability, synthetic sampling sd at the counts) or at an observed 0.2 is below 0.5",
           "checks": {"power_computed": all(np.isfinite(out[k][sg]["power_at_0.2"]) for k in out for sg in C.SEGMENTS)}}
    C.save("premise_f.json", res)
    return res


# ============================================================================ all
def main(argv: list[str]) -> None:
    what = argv[0] if argv else "all"
    parts = {}
    if what in ("all", "a"):
        parts["a"] = part_a()
    if what in ("all", "b"):
        parts["b"] = part_b()
    if what in ("all", "c"):
        parts["c"] = part_c()
    if what in ("all", "d", "e", "f"):
        parts["d"] = part_d() if what in ("all", "d") or not C.exists("premise_d.json") else C.load("premise_d.json")
    if what in ("all", "e", "f"):
        parts["e"] = part_e(parts["d"]) if what in ("all", "e") or not C.exists("premise_e.json") else C.load("premise_e.json")
    if what in ("all", "f"):
        parts["f"] = part_f(parts["d"], parts["e"])
    if what != "all":
        C.log("part", what, {k: v.get("checks") for k, v in parts.items()})
        return
    checks = {}
    for k, v in parts.items():
        for c, ok in v["checks"].items():
            checks[f"{k}.{c}"] = bool(ok)
    d, e, f = parts["d"], parts["e"], parts["f"]
    pr = {"all_pass": all(checks.values()), "checks": checks, "wknd_primary": e["wknd_primary"], "floors": d["floors"],
          "lake_1h_symbols": d["lake_1h_symbols"], "panel_daily": d["panel_daily"], "ip1_later_read_needed": f["ip1_later_read_needed"], "version": C.VERSION,
          "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
          "inputs_sha256": {"C_4h.parquet": C.sha256_file(C.C4H)[:16], "allperp/universe.json": C.sha256_file(C.ALLPERP / "universe.json")[:16]}}
    C.save("premise.json", pr)
    C.log("premise all_pass", pr["all_pass"], [k for k, v in checks.items() if not v])


if __name__ == "__main__":
    main(sys.argv[1:])
