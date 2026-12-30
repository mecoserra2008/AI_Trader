"""XREGCRY premise D-XREGCRY-P (charter v4 PS-1 / PS-1(d) / RB-1 / IP-1; committed alone before the registration). Counts,
reproductions, mechanics, null simulations and power only: no coin's cash-hour share is compared across blocks, no partial of
the share is computed on real data, and no 2,160 h vs 720 h ranking gain is computed on Binance outcomes.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 \\
        --name xregcry -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.xregcry.premise [a b c d e f assemble]

a  RB-1: TRT-USHRVAR-CRY's 0.337 / 0.304 rebuilt with CRYSESS's frozen code on its stored tables; STRESSCORR's Bybit window-length
   arm (+0.004 IS / +0.014 HO, p 0.28 / 0.06) rebuilt from its stored rows with its frozen osa_segment; the live same-bet rule on
   data/live/corr_cache.json (gateaud.corr.corr_at on the lake); the calendar (labels equal crysess.common.labels on 2024-07 ..
   2027-12, holidays equal features.seasonality 2020-2027, DST / holiday / early-close spot checks 2021-2023, open bars equal
   tftrait.data.open_flags in 2026).
b  REP-CORRST-BN rebuilt from raw bn1h (0.725 / 0.485; co-stop 0.63 / 0.62) with STRESSCORR's panel and GATEAUD's builders; the
   rows equal STRESSCORR's stored rep_rows; H-AUD-CORR's stored rows reproduce 0.859 / 0.717; this module's OSA row builder
   equals stresscorr.data.osa_rows on the Binance panel (L, L2160, nY, kY, Yp at 12 origins, without the target).
c  Binance day / block tables on the extended calendar (equal CRYSESS's days_bn on every row from 2024-07; earlier rows differ
   only on 2021-2024H1 NYSE holidays and early closes, which CRYSESS's calendar did not carry), panel QA, the lake arm's tables.
d  counts: REP-USHRVAR-XR units per row and arm; OSA origins / coin-origins per segment and era (target-free); BTC stress hours
   per era; the later read's universe.
e  PS-1(d): a constant-share null with persistent tails and vol (the real row designs) gives partial ~0 under the registered
   controls; a planted share trait is detected; OSA's rule on a homogeneous-beta null of the real Binance design (real BTC
   returns, stress clock, listing and missingness pattern) passes <= 10 % with mean gain ~0, detects a constant-beta world
   (positive) and a fast-drifting-beta world (negative); hand checks of the share and the rules.
f  power (IP-1 from the premise pilot): REP-USHRVAR-XR at the stated observed rho per row; OSA from the null simulation's
   per-segment SE at the stated gains; the later reads' power.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.xregcry import common as C
from ai_trader.research.xregcry import data as D

SHRINK = 2.0 / 3.0                          # META3: replications show smaller effects
STATED_RHO = {"R1": 0.21, "R2": 0.225}     # R1: the ideation's 0.21 after a two-year gap; R2: 2/3 x TRT-USHRVAR-CRY's IS 0.337
STATED_DELTA = 0.01                        # OSA: the ideation's expected gain (about 0.01); arms at 2/3 x Bybit's +0.004 / +0.014
NULL_WORLDS_SHARE = 200
NULL_WORLDS_OSA = 20


def _seed(k: int) -> int:
    return C.SEED + 7000 + k


# ============================================================================ a. RB-1 (CRYSESS, STRESSCORR's Bybit arm, live rule, calendar)
def part_a() -> dict:
    from ai_trader.research.crysess import common as CC
    from ai_trader.research.crysess import data as CD
    from ai_trader.research.crysess import run as CR
    from ai_trader.research.stresscorr import common as SC
    from ai_trader.research.stresscorr import run as SR

    res, checks = {}, {}
    # 1. TRT-USHRVAR-CRY (CRYSESS's frozen ushrvar_segment on its stored, sha-checked tables; seeds as registered)
    pr = json.loads((C.CRYSESS_OUT / "premise.json").read_text(encoding="utf-8"))
    ref = json.loads((C.CRYSESS_OUT / "res_ushrvar.json").read_text(encoding="utf-8"))["segments"]
    Dy, Hv, F = CD.load(CD.DAYS, pr["days_sha256"]), CD.load(CD.HALVES_T, pr["halves_sha256"]), CD.sigaud_frame()
    res["ushrvar"] = {}
    for k, seg in enumerate(("IS", "HO")):
        r = CR.ushrvar_segment(Dy, Hv, F, seg, CC.SEED + 1000 + 100 * k)
        p0 = ref[seg]["primary"]
        res["ushrvar"][seg] = {"n": r["n_units"], "rho": r["primary"]["rho"], "boot_p_le_bar": r["primary"]["boot"]["p_le_bar"],
                               "fisher_p": r["primary"]["fisher_lb"]["p_le_bar"], "ref_rho": p0["rho"], "ref_n": ref[seg]["n_units"],
                               "arms": {a: v.get("rho") for a, v in r["arms"].items()}, "ref_arms": {a: v.get("rho") for a, v in ref[seg]["arms"].items()}}
        checks[f"a.ushrvar_{seg}_exact"] = bool(r["primary"]["rho"] == p0["rho"] and r["n_units"] == ref[seg]["n_units"]
                                                and r["primary"]["boot"]["p_le_bar"] == p0["boot"]["p_le_bar"] and r["units"] == ref[seg]["units"])
        checks[f"a.ushrvar_{seg}_arms_exact"] = all(res["ushrvar"][seg]["arms"][a] == res["ushrvar"][seg]["ref_arms"][a] for a in res["ushrvar"][seg]["ref_arms"])
    del Dy, Hv, F
    # 2. STRESSCORR's Bybit window-length arm (frozen osa_segment on its stored rows; seed as in stresscorr.run.osa)
    o_ref = json.loads((C.STRESSCORR_OUT / "res_osa.json").read_text(encoding="utf-8"))["segments"]
    res["bybit_window_arm"] = {}
    for k, seg in enumerate(("IS", "HO")):
        rows = pl.read_parquet(C.STRESSCORR_OUT / f"osa_rows_{seg}.parquet")
        r = SR.osa_segment(rows, SC.SEED + 10 + 100 * k, None)
        a, a0 = r["arms"]["L2160_vs_L (window length)"], o_ref[seg]["arms"]["L2160_vs_L (window length)"]
        res["bybit_window_arm"][seg] = {"mean": a["test"]["mean"], "decisive_p": a["test"]["decisive_p"], "p_hac": a["test"]["p_hac"],
                                        "se_hac": a["test"]["se_hac"], "sd": a["test"]["sd"], "origins": a["origins"],
                                        "coin_origins": r["coin_origins"], "ref_mean": a0["test"]["mean"], "ref_decisive_p": a0["test"]["decisive_p"],
                                        "primary_mean": r["test"]["mean"], "ref_primary_mean": o_ref[seg]["test"]["mean"]}
        checks[f"a.bybit_window_arm_{seg}_exact"] = bool(a["test"]["mean"] == a0["test"]["mean"] and a["test"]["decisive_p"] == a0["test"]["decisive_p"]
                                                         and r["test"]["mean"] == o_ref[seg]["test"]["mean"])
    # 3. the live same-bet rule (corr_cache.json rows reproduced from the lake; STRESSCORR's 6.7e-15)
    from ai_trader.research.gateaud import corr as G
    from ai_trader.research.sigaud.data import universe

    cache = json.loads((C.ROOT / "data" / "live" / "corr_cache.json").read_text(encoding="utf-8"))
    syms, _ = universe()
    rows = []
    for s, v in sorted(cache.items()):
        if s not in syms and s != C.BTC:
            continue
        c, n = G.corr_at(s, int(v["ts_ms"]))
        if c is not None:
            rows.append({"symbol": s, "ts": C.iso(int(v["ts_ms"])), "cache": v["corr"], "lake": c, "n": n, "diff": abs(c - v["corr"])})
    res["live_rule"] = {"rows": rows, "max_diff": max((r["diff"] for r in rows), default=None)}
    checks["a.live_same_bet_rule_reproduced"] = bool(len(rows) >= 3 and max(r["diff"] for r in rows) < 1e-10)
    # 4. calendar
    from ai_trader.features.seasonality import NYSE_HOLIDAYS
    from ai_trader.research.tftrait.data import open_flags

    seas = {d.isoformat() for d in NYSE_HOLIDAYS if "2020-01-01" <= d.isoformat() <= "2027-12-31"}
    res["calendar"] = {"holidays_only_here": sorted(C.HOLIDAYS - seas), "holidays_only_seasonality": sorted(seas - C.HOLIDAYS)}
    checks["a.holidays_equal_seasonality_2020_2027"] = C.HOLIDAYS == seas
    checks["a.calendar_equals_crysess_2024H2_2027"] = bool({d for d in C.HOLIDAYS if d >= "2024-07-01"} == set(CC.HOLIDAYS)
                                                           and {d for d in C.EARLY if d >= "2024-07-01"} == set(CC.EARLY))
    hh = np.arange(C.ms(2024, 7, 1), C.ms(2028, 1, 1), C.H1, dtype=np.int64)
    a1, b1 = C.labels(hh), CC.labels(hh)
    checks["a.labels_equal_crysess_2024H2_2027"] = all(np.array_equal(a1[k], b1[k]) for k in b1)
    h26 = np.arange(C.ms(2026, 1, 1), C.ms(2027, 1, 1), C.H1, dtype=np.int64)
    checks["a.open_equals_tftrait_open_flags_2026"] = bool(np.array_equal(C.labels(h26)["open"], open_flags(h26)))
    spots = {"2021-03-12 EST open 14 UTC": (C.ms(2021, 3, 12, 14), True), "2021-03-15 EDT open 13 UTC": (C.ms(2021, 3, 15, 13), True),
             "2021-03-15 14 UTC not open": (C.ms(2021, 3, 15, 14), False), "2021-11-08 EST open 14 UTC": (C.ms(2021, 11, 8, 14), True),
             "2022-03-14 EDT open 13 UTC": (C.ms(2022, 3, 14, 13), True), "2022-11-07 EST open 14 UTC": (C.ms(2022, 11, 7, 14), True),
             "2023-03-13 EDT open 13 UTC": (C.ms(2023, 3, 13, 13), True), "2021-04-02 Good Friday": (C.ms(2021, 4, 2, 13), False),
             "2021-12-24 observed Christmas": (C.ms(2021, 12, 24, 14), False), "2022-06-20 Juneteenth observed": (C.ms(2022, 6, 20, 13), False),
             "2022-12-26 observed Christmas": (C.ms(2022, 12, 26, 14), False), "2023-01-02 observed New Year": (C.ms(2023, 1, 2, 14), False),
             "2021-12-31 trading day": (C.ms(2021, 12, 31, 14), True), "2023-07-03 early close keeps open": (C.ms(2023, 7, 3, 13), True),
             "2022-01-01 Saturday": (C.ms(2022, 1, 1, 14), False)}
    sp = {k: bool(C.labels([t])["open"][0] == want) for k, (t, want) in spots.items()}
    res["calendar"]["open_spots"] = sp
    checks["a.dst_holiday_spots_2021_2023"] = all(sp.values())
    e = C.labels(np.arange(C.ms(2023, 7, 3, 13), C.ms(2023, 7, 3, 21), C.H1, dtype=np.int64))
    e2 = C.labels(np.arange(C.ms(2021, 11, 26, 14), C.ms(2021, 11, 26, 22), C.H1, dtype=np.int64))
    res["calendar"]["early_cash_et_hours"] = {"2023-07-03": e["et_hour"][e["cash"]].tolist(), "2021-11-26": e2["et_hour"][e2["cash"]].tolist()}
    checks["a.early_close_cash_bars_2021_2023"] = e["et_hour"][e["cash"]].tolist() == [10, 11, 12] and e2["et_hour"][e2["cash"]].tolist() == [10, 11, 12]
    yrs = {}
    for y in range(2021, 2027):
        hy = np.arange(C.ms(y, 1, 1), C.ms(y + 1, 1, 1), C.H1, dtype=np.int64)
        L = C.labels(hy)
        yrs[y] = {"nyse_days": int(L["open"].sum()), "early": sorted({d for d in C.EARLY if d.startswith(str(y))})}
    res["calendar"]["per_year"] = yrs
    checks["a.nyse_days_per_year_250_253"] = all(250 <= v["nyse_days"] <= 253 for v in yrs.values())
    res["checks"] = checks
    C.save("premise_a.json", res)
    return res


# ============================================================================ b. REP-CORRST-BN, H-AUD-CORR, the OSA builder
def part_b() -> dict:
    from ai_trader.research.gateaud import corr as G
    from ai_trader.research.stresscorr import common as SC
    from ai_trader.research.stresscorr import data as SD
    from ai_trader.research.stresscorr import run as SR

    res, checks = {}, {}
    P = D.bn_panel()
    st = D.stress(P)
    res["panel"] = {"symbols": len(P["symbols"]), "hours": len(P["ts"]), "first": C.iso(int(P["ts"][0])), "last": C.iso(int(P["ts"][-1]))}
    # 1. REP-CORRST-BN from raw (stresscorr.run.rep without its writes)
    Q = {"symbols": P["symbols"], "ts": P["ts"], "R": P["R"], "first": P["first"]}
    cls = G.classify_all(Q, C.REP_IS[0], C.REP_HO[1])
    df = G.outcomes(Q, cls)
    df.write_parquet(C.guard(D.REP_ROWS), compression="zstd")
    stored = pl.read_parquet(C.STRESSCORR_OUT / "rep_rows.parquet")
    a = df.sort(["origin", "symbol"])
    b = stored.sort(["origin", "symbol"])
    checks["b.rep_rows_equal_stored"] = bool(a.shape == b.shape and a.columns == b.columns and a.equals(b, null_equal=True))
    ref = json.loads((C.STRESSCORR_OUT / "res_rep.json").read_text(encoding="utf-8"))["segments"]
    res["rep"] = {}
    for k, (seg, (lo, hi)) in enumerate((("IS", C.REP_IS), ("HO", C.REP_HO))):
        r = SR.rep_segment(df, lo, hi, SC.SEED + 50 + 100 * k)
        s0 = ref[seg]
        res["rep"][seg] = {"share": r["stat"]["share"], "co_stop_ratio": r["stat"]["co_stop_ratio"], "decisive_p": r["decisive_p"], "n": r["stat"]["n"],
                           "symbols": r["stat"]["symbols"], "ref_share": s0["stat"]["share"], "ref_co_stop_ratio": s0["stat"]["co_stop_ratio"]}
        checks[f"b.rep_{seg}_exact"] = bool(r["stat"]["share"] == s0["stat"]["share"] and r["stat"]["co_stop_ratio"] == s0["stat"]["co_stop_ratio"]
                                            and r["decisive_p"] == s0["decisive_p"] and r["boot"]["lb05"] == s0["boot"]["lb05"])
    # 2. H-AUD-CORR's stored rows (GATEAUD; rebuilt exactly by STRESSCORR's premise) reproduce 0.8593 / 0.7175
    from ai_trader.research.gateaud import common as GC

    hr = pl.read_parquet(C.GATEAUD_OUT / "corr_rows.parquet")
    h0 = json.loads((C.GATEAUD_OUT / "res_corr.json").read_text(encoding="utf-8"))
    res["h_aud_corr"] = {}
    for seg, (lo, hi) in (("IS", GC.CORR_IS), ("HO", GC.CORR_HO)):
        s = G.segment_stat(hr, lo, hi)
        res["h_aud_corr"][seg] = {"share": s["share"], "co_stop_ratio": s["co_stop_ratio"], "ref_share": h0[seg]["share"], "ref_co_stop_ratio": h0[seg]["co_stop_ratio"]}
        checks[f"b.h_aud_corr_{seg}_exact"] = bool(s["share"] == h0[seg]["share"] and s["co_stop_ratio"] == h0[seg]["co_stop_ratio"])
    res["h_aud_corr"]["rows_sha256"] = C.sha_file(C.GATEAUD_OUT / "corr_rows.parquet")
    # 3. this module's OSA row builder equals STRESSCORR's frozen osa_rows (target-free columns) on the Binance panel
    crypto = set(P["symbols"]) - {C.BTC}
    mons = SD.mondays(*C.OSA_SEG["IS"])
    pick = [int(mons[i]) for i in np.linspace(0, len(mons) - 1, 10).astype(int)] + [int(x) for x in SD.mondays(*C.OSA_SEG["HO"])[[0, -1]]]
    diffs = {"L": 0.0, "L2160": 0.0, "Yp": 0.0, "kY": 0.0}
    cnt = {"rows": 0, "nY_mismatch": 0, "missing": 0}
    for o in pick:
        x = D.osa_rows(P, st, o, o + 1, with_target=False)
        y = SD.osa_rows(P, st, o, o + 1, crypto, with_target=False)
        j = x.join(y, on=["origin", "sym"], how="full", suffix="_s")
        cnt["rows"] += j.height
        cnt["missing"] += int(j["L"].is_null().sum() + j["L_s"].is_null().sum())
        cnt["nY_mismatch"] += int((j["nY"] != j["nY_s"]).sum())
        for c, cs in (("L", "L_s"), ("L2160", "L2160_s"), ("Yp", "Yp_s"), ("kY", "kY_s")):
            u, v = j[c].to_numpy().astype(float), j[cs].to_numpy().astype(float)
            both = np.isfinite(u) & np.isfinite(v)
            if (np.isfinite(u) != np.isfinite(v)).any():
                diffs[c] = float("inf")
            elif both.any():
                diffs[c] = max(diffs[c], float(np.max(np.abs(u[both] - v[both]))))
    res["osa_builder"] = {"origins": [C.iso(o) for o in pick], "max_abs_diff": diffs, **cnt}
    checks["b.osa_builder_equals_stresscorr"] = bool(cnt["missing"] == 0 and cnt["nY_mismatch"] == 0 and all(v == 0.0 for v in diffs.values()) and cnt["rows"] > 500)
    # 4. bn1h QA (STRESSCORR's counts): filler bars, refresh agreement, TradFi / pegged in bn1h
    qa = P["qa"]
    res["qa"] = {"bars_in_grid": int(sum(q.get("in_grid", 0) for q in qa)), "invalid_filler_or_price": int(sum(q.get("invalid_filler_or_price", 0) for q in qa)),
                 "refresh_overlap_equal": all(v.get("overlap_bars", 0) == v.get("overlap_equal_close", -1) for v in P["merge"].values()),
                 "refresh_files": len(P["merge"]), "pegged_in_bn1h": sorted(C.PEGGED & set(P["symbols"])), "tradfi_in_bn1h": sorted(G.tradfi_set() & set(P["symbols"]))}
    res["qa"]["filler_share"] = res["qa"]["invalid_filler_or_price"] / max(res["qa"]["bars_in_grid"], 1)
    by_sym = sorted(((q["sym"], q.get("invalid_filler_or_price", 0)) for q in qa), key=lambda x: -x[1])[:8]
    res["qa"]["top_filler_symbols"] = by_sym
    checks["b.bn1h_no_tradfi_or_pegged"] = not res["qa"]["pegged_in_bn1h"] and not res["qa"]["tradfi_in_bn1h"]
    checks["b.bn1h_refresh_agrees"] = bool(res["qa"]["refresh_overlap_equal"] and res["qa"]["refresh_files"] == 7)
    res["qa"]["filler_coins_in_top8"] = sorted(set(C.FILLER_COINS) & {s for s, _ in by_sym})
    res["checks"] = checks
    C.save("premise_b.json", res)
    return res


# ============================================================================ c. tables and QA
def part_c() -> dict:
    res, checks = {}, {}
    info = D.build_bn()
    res["bn"] = info
    Dy = D.load(D.DAYS_BN)
    cr = pl.read_parquet(C.CRYSESS_OUT / "days_bn.parquet")
    j = Dy.join(cr, on=["sym", "eday"], how="full", suffix="_c")
    lo = pl.col("d_lo").fill_null(pl.col("d_lo_c"))
    cols = [k for k in D.DAY_SCHEMA if k not in ("sym", "eday")]

    def neq(f: pl.DataFrame) -> int:
        bad = 0
        for k in cols:
            a, b = f[k].to_numpy(), f[k + "_c"].to_numpy()
            if a.dtype.kind == "f":
                bad += int((~((a == b) | (np.isnan(a) & np.isnan(b)))).sum())
            else:
                bad += int((a != b).sum())
        return bad

    post = j.filter(lo >= C.ms(2024, 7, 1))
    pre_both = j.filter((lo < C.ms(2024, 7, 1)) & pl.col("d_lo").is_not_null() & pl.col("d_lo_c").is_not_null())
    pre_early = pre_both.filter(pl.col("early"))
    pre_other = pre_both.filter(~pl.col("early"))
    only_c = j.filter(pl.col("d_lo").is_null())
    only_m = j.filter(pl.col("d_lo_c").is_null())
    only_c_dates = sorted({C.iso(int(x))[:10] for x in only_c["d_lo_c"].to_list()})
    res["vs_crysess"] = {"rows_here": Dy.height, "rows_crysess": cr.height, "post_2024H2_rows": post.height, "post_mismatch_cells": neq(post),
                         "pre_both_non_early_rows": pre_other.height, "pre_non_early_mismatch_cells": neq(pre_other), "pre_early_rows": pre_early.height,
                         "only_crysess_rows": only_c.height, "only_crysess_dates": only_c_dates, "only_here_rows": only_m.height}
    hol_pre = {d for d in C.HOLIDAYS if "2021-01-01" <= d < "2024-07-01"}
    checks["c.tables_equal_crysess_from_2024H2"] = bool(post.height > 50_000 and neq(post) == 0)
    checks["c.tables_equal_crysess_before_except_early"] = bool(neq(pre_other) == 0)
    checks["c.crysess_only_rows_are_holidays"] = bool(set(only_c_dates) <= hol_pre and only_m.height == 0)
    full = Dy.filter((pl.col("day_n") == 24) & ~pl.col("early"))
    res["qa"] = {"coins": int(Dy["sym"].n_unique()), "first_day": C.iso(int(Dy["d_lo"].min())), "last_day": C.iso(int(Dy["d_lo"].max())),
                 "day_n_24_share": float((Dy["day_n"] == 24).mean()), "open_valid_share": float(Dy["open_z"].is_not_nan().mean()),
                 "cash_n_values_full_days": full["cash_n"].unique().sort().to_list(),
                 "coins_with_days_per_year": {y: int(Dy.filter((pl.col("d_lo") >= C.ms(y, 1, 1)) & (pl.col("d_lo") < C.ms(y + 1, 1, 1)))["sym"].n_unique())
                                              for y in range(2021, 2027)}}
    checks["c.full_day_cash_bars_6"] = res["qa"]["cash_n_values_full_days"] == [6]
    vp = json.loads((C.VOVREP_OUT / "premise.json").read_text(encoding="utf-8"))
    checks["c.vovrep_bn_daily_frozen"] = C.sha_file(C.VOVREP_OUT / "bn_daily.parquet") == vp["bn_daily_sha256"]
    # lake arm (Bybit LAST 1h; crypto symbols with bars before 2023)
    ls = D.lake_symbols()
    res["lake_symbols"] = ls
    res["lake"] = D.build_lake(ls)
    checks["c.lake_arm_ge_15_symbols"] = len(ls) >= 15
    res["checks"] = checks
    C.save("premise_c.json", res)
    return res


# ============================================================================ d. counts
def _cnt(j: pl.DataFrame) -> dict:
    o = {"units": j.height}
    for c in ("n_all", "n_days", "n_open", "n"):
        if j.height:
            o[f"median_{c}"] = [float(j[c].median()), float(j[f"{c}_2"].median())]
            o[f"min_{c}"] = [int(j[c].min()), int(j[f"{c}_2"].min())]
    return o


def part_d() -> dict:
    res, checks = {}, {}
    Dy, Hv, F = D.load(D.DAYS_BN), D.load(D.HALVES_BN), D.bn_frame()
    res["share"] = {}
    for row in ("R1", "R2"):
        j = D.units(Dy, Hv, F, row)
        ja = j.filter((pl.col("n_asia") >= C.MIN_ASIA) & (pl.col("n_asia_2") >= C.MIN_ASIA))
        jf = D.units(Dy, Hv, F, row, universe=D.bn_symbols())
        res["share"][row] = {"primary": _cnt(j) | {"coins": j["sym"].to_list()}, "asia_open_arm_units": ja.height,
                             "with_filler_coins_units": jf.height, "blocks": [[C.iso(x) for x in h] for h in C.ROWS[row]],
                             "nyse_full_days_cap": [int(Dy.filter((pl.col("d_lo") >= lo) & (pl.col("d_hi") <= hi))["eday"].n_unique()) for lo, hi in C.ROWS[row]]}
        checks[f"d.share_{row}_units_ge_{30 if row == 'R1' else 100}"] = j.height >= (30 if row == "R1" else 100)
    # lake arm units (same rule; the lake's own controls)
    pc = C.load("premise_c.json")
    Dl, Hl, Fl = D.load(D.DAYS_LK), D.load(D.HALVES_LK), D.lake_frame()
    res["share"]["lake_arm"] = {row: _cnt(D.units(Dl, Hl, Fl, row, universe=pc["lake_symbols"])) for row in ("R1", "R2")}
    # OSA: origins and coin-origins per segment (rows with L and L2160 finite and >= 30 stress pairs in the outcome; no target)
    P = D.bn_panel()
    st = D.stress(P)
    res["osa"] = {}
    for seg, (lo, hi) in C.OSA_SEG.items():
        r = D.osa_rows(P, st, lo, hi, with_target=False)
        e = r.filter(pl.col("L").is_not_nan() & pl.col("L2160").is_not_nan() & (pl.col("nY") >= C.MIN_STRESS_Y))
        per = e.group_by("origin").agg(pl.len().alias("n")).filter(pl.col("n") >= C.MIN_COINS).sort("origin")
        res["osa"][seg] = {"origins": per.height, "coin_origins": int(per["n"].sum()), "coins_per_origin_median": float(per["n"].median()) if per.height else None,
                           "coins_per_origin_min": int(per["n"].min()) if per.height else None, "coins_per_origin_max": int(per["n"].max()) if per.height else None,
                           "symbols": int(e["sym"].n_unique()), "first_origin": C.iso(int(per["origin"].min())) if per.height else None,
                           "last_origin": C.iso(int(per["origin"].max())) if per.height else None,
                           "switch_share_L2160_vs_L_at_0.7": float(np.mean((e["L2160"].to_numpy() > C.CORR_THR) != (e["L"].to_numpy() > C.CORR_THR))) if e.height else None}
        if seg == "IS":
            res["osa"]["IS_eras"] = {k: int(per.filter((pl.col("origin") >= a) & (pl.col("origin") < b)).height) for k, (a, b) in C.ERAS_OSA.items()}
        r.write_parquet(C.guard(C.OUT / f"osa_frame_{seg}.parquet"), compression="zstd")
    checks["d.osa_IS_origins_ge_200"] = res["osa"]["IS"]["origins"] >= 200
    checks["d.osa_HO_origins_ge_15"] = res["osa"]["HO"]["origins"] >= 15
    # BTC stress hours per year on Binance (the ideation's pilot: 614 / 782 / 958 / 978 / 869 / 958)
    res["stress_hours_per_year"] = {y: int(st[(P["ts"] >= C.ms(y, 1, 1)) & (P["ts"] < C.ms(y + 1, 1, 1))].sum()) for y in range(2021, 2027)}
    res["checks"] = checks
    C.save("premise_d.json", res)
    return res


# ============================================================================ e. PS-1(d) null simulations and hand checks
PROFILE = np.array([1.10, 1.10, 1.10, 1.10, 1.10, 1.10, 0.85, 0.85, 0.95, 1.60, 1.35, 1.35, 1.35, 1.35, 1.35, 1.35, 0.95, 0.85, 0.85,
                    0.85, 0.85, 0.85, 0.85, 0.85])          # an illustrative common intraday variance profile by ET hour (sim only)
CASH_H = np.arange(10, 16)


def _sim_blocks(rng, n: int, days: tuple[int, int], tail_corr: float, vol_corr: float, share_sd: float, share_corr: float) -> dict:
    """One world of the share design: n coins, two blocks of full NYSE days; per coin a persistent vol level, a persistent tail
    df (3 .. 10) and, when share_sd > 0, a persistent multiplier exp(a_i) on the cash hours' variance (a planted share trait).
    Returns per block: u (mean daily cash share), g (open-bar mean |z|), other (mean |z| other bars), lsig, lqv, lage."""
    from scipy.stats import norm

    x1 = rng.standard_normal(n)
    x2 = tail_corr * x1 + math.sqrt(1 - tail_corr ** 2) * rng.standard_normal(n)
    v1 = rng.standard_normal(n)
    v2 = vol_corr * v1 + math.sqrt(1 - vol_corr ** 2) * rng.standard_normal(n)
    a1 = rng.standard_normal(n)
    a2 = share_corr * a1 + math.sqrt(1 - share_corr ** 2) * rng.standard_normal(n)
    age0 = rng.uniform(30, 900, n)
    out = {}
    for b, (x, v, a, nd) in enumerate(((x1, v1, a1, days[0]), (x2, v2, a2, days[1]))):
        df = 3.0 + 7.0 * norm.cdf(x)
        sig = np.exp(np.log(0.008) + 0.4 * v)
        prof = np.tile(PROFILE, (n, 1))
        prof[:, CASH_H] *= np.exp(share_sd * a)[:, None]
        T = rng.standard_t(df[:, None, None], size=(n, nd, 24))
        T = T / np.sqrt(df / (df - 2.0))[:, None, None]
        dayv = np.exp(0.3 * rng.standard_normal((n, nd, 1)))
        r = sig[:, None, None] * dayv * np.sqrt(prof)[:, None, :] * T
        z = np.abs(r / (sig[:, None, None] * dayv))
        r2 = r ** 2
        u = (r2[:, :, CASH_H].sum(2) / r2.sum(2)).mean(1)
        g = z[:, :, 9].mean(1)
        oth = (z.sum(2) - z[:, :, 9]).mean(1) / 23.0
        out[b] = {"u": u, "g": g, "other": oth, "lsig": np.log(sig), "lqv": 0.6 * v + 0.8 * rng.standard_normal(n), "lage": np.log(age0 + 730.0 * b + nd / 2)}
    return out


def _sim_rule(w: dict, cols: tuple[str, ...], reps: int, seed: int) -> dict:
    X1 = np.column_stack([w[0][c] for c in cols])
    X2 = np.column_stack([w[1][c] for c in cols])
    t = C.share_test(w[0]["u"], X1, w[1]["u"], X2, reps=reps, n_perm=50, seed=seed)
    return {"rho": t["rho"], "pass": t["pass"], "fail": t["fail"]}


def _osa_sim_panel(P: dict, rng, mode: str) -> dict:
    """Simulated coin returns on the real Binance design: r_i = beta_i(t) r_btc + e_i with the real BTC series and missingness.
    homog: beta 1, idio sd giving correlation ~0.6 for every coin (no cross-sectional information: true gain 0);
    const: beta_i ~ U(0.4, 1.6), constant (the longer window should rank better);
    drift: beta_i(t) an AR(1) per hour around 1 with a 300 h half-life and sd 0.5 (the shorter window should rank better)."""
    R = P["R"]
    T, N = R.shape
    rb = np.nan_to_num(R[:, 0])
    sb = float(np.nanstd(R[:, 0]))
    S = np.empty_like(R)
    S[:, 0] = R[:, 0]
    for j in range(1, N):
        if mode == "homog":
            beta = np.ones(T)
            s = sb * 1.33
        elif mode == "const":
            beta = np.full(T, rng.uniform(0.4, 1.6))
            s = sb * rng.uniform(0.8, 1.8)
        else:
            from scipy.signal import lfilter

            phi = 0.5 ** (1 / 300)
            e = rng.standard_normal(T) * 0.5 * math.sqrt(1 - phi ** 2)
            e[0] = rng.standard_normal() * 0.5
            beta = 1.0 + lfilter([1.0], [1.0, -phi], e)
            s = sb * 1.33
        S[:, j] = beta * rb + s * rng.standard_normal(T)
    S[~np.isfinite(R)] = np.nan
    return {"symbols": P["symbols"], "ts": P["ts"], "R": S, "first": P["first"]}


def _osa_sim_stats(Ps: dict, st: np.ndarray, seed: int) -> dict:
    out = {}
    for k, (seg, (lo, hi)) in enumerate(C.OSA_SEG.items()):
        r = D.osa_rows(Ps, st, lo, hi, with_target=True)
        e = r.filter(pl.col("L").is_not_nan() & pl.col("L2160").is_not_nan() & pl.col("Y").is_not_nan())
        o, a, b = D.per_origin(e, "L2160")
        t = C.mean_test(a - b, reps=400, seed=seed + k)
        out[seg] = {"mean": t["mean"], "se_hac": t["se_hac"], "sd": t["sd"], "n": t["n_origins"], "pass": t["pass_mean"], "contra": t["contra"],
                    "decisive_p": t["decisive_p"]}
    return out


def part_e() -> dict:
    res, checks = {}, {}
    pd = C.load("premise_d.json")
    # (1) share: constant-share null with persistent tails and vol, the real row designs
    designs = {row: (pd["share"][row]["primary"]["units"], tuple(int(x) for x in pd["share"][row]["primary"]["median_n_days"])) for row in ("R1", "R2")}
    res["share_designs"] = {k: {"n": v[0], "days": v[1]} for k, v in designs.items()}
    res["share_null"] = {}
    for row, (n, days) in designs.items():
        rng = np.random.default_rng(_seed(1 if row == "R1" else 2))
        acc = {"registered": [], "parent_controls": [], "no_other_no_g": []}
        for w_i in range(NULL_WORLDS_SHARE):
            w = _sim_blocks(rng, n, days, tail_corr=0.8, vol_corr=0.8, share_sd=0.0, share_corr=0.0)
            acc["registered"].append(_sim_rule(w, C.SHARE_COLS, 200, _seed(100 + w_i)))
            acc["parent_controls"].append(_sim_rule(w, C.PARENT_COLS, 200, _seed(500 + w_i)))
            acc["no_other_no_g"].append(_sim_rule(w, ("lsig", "lqv", "lage"), 200, _seed(900 + w_i)))
        res["share_null"][row] = {k: {"mean_rho": float(np.mean([x["rho"] for x in v])), "sd_rho": float(np.std([x["rho"] for x in v])),
                                      "p_pass": float(np.mean([x["pass"] for x in v])), "p_fail": float(np.mean([x["fail"] for x in v]))} for k, v in acc.items()}
        reg = res["share_null"][row]["registered"]
        checks[f"e.share_null_{row}_partial_about_0"] = bool(abs(reg["mean_rho"]) < 0.05 and reg["p_pass"] <= 0.10)
        # planted share trait (cash multiplier SD 0.10, persistence 0.7): the rule should detect it more often than the null
        rng = np.random.default_rng(_seed(3 if row == "R1" else 4))
        pl_ = [_sim_rule(_sim_blocks(rng, n, days, 0.8, 0.8, 0.10, 0.7), C.SHARE_COLS, 200, _seed(1300 + i)) for i in range(60)]
        res["share_planted"] = res.get("share_planted", {}) | {row: {"mean_rho": float(np.mean([x["rho"] for x in pl_])), "p_pass": float(np.mean([x["pass"] for x in pl_]))}}
        checks[f"e.share_planted_{row}_detected_more_than_null"] = bool(res["share_planted"][row]["mean_rho"] > reg["mean_rho"] + 0.1)
    # (2) OSA: homogeneous / constant / drifting betas on the real Binance design
    P = D.bn_panel()
    st = D.stress(P)
    rng = np.random.default_rng(_seed(5))
    homog = [_osa_sim_stats(_osa_sim_panel(P, rng, "homog"), st, _seed(2000 + i)) for i in range(NULL_WORLDS_OSA)]
    const = [_osa_sim_stats(_osa_sim_panel(P, rng, "const"), st, _seed(3000 + i)) for i in range(3)]
    drift = [_osa_sim_stats(_osa_sim_panel(P, rng, "drift"), st, _seed(4000 + i)) for i in range(3)]

    def summ(ws):
        return {seg: {"mean_gain": float(np.mean([w[seg]["mean"] for w in ws])), "sd_gain_across_worlds": float(np.std([w[seg]["mean"] for w in ws])),
                      "mean_se_hac": float(np.mean([w[seg]["se_hac"] for w in ws])), "p_pass": float(np.mean([w[seg]["pass"] for w in ws])),
                      "p_contra": float(np.mean([w[seg]["contra"] for w in ws])), "origins": int(ws[0][seg]["n"])} for seg in C.OSA_SEG}

    res["osa_null_homog"] = summ(homog)
    res["osa_null_homog"]["p_pass_both"] = float(np.mean([w["IS"]["pass"] and w["HO"]["pass"] for w in homog]))
    res["osa_const_beta"] = summ(const)
    res["osa_drift_beta"] = summ(drift)
    h = res["osa_null_homog"]
    checks["e.osa_null_gain_about_0"] = bool(all(abs(h[s]["mean_gain"]) < 3 * max(h[s]["sd_gain_across_worlds"], 1e-6) / math.sqrt(NULL_WORLDS_OSA) + 0.005 for s in C.OSA_SEG))
    checks["e.osa_null_pass_both_le_0.10"] = h["p_pass_both"] <= 0.10
    checks["e.osa_const_beta_positive"] = bool(res["osa_const_beta"]["IS"]["mean_gain"] > 0)
    checks["e.osa_drift_beta_negative"] = bool(res["osa_drift_beta"]["IS"]["mean_gain"] < 0)
    # (3) hand checks: share on a hand day table, the rules, Forbes-Rigobon rank invariance within an origin
    d0 = C.ms(2021, 3, 15)                                  # a Monday (EDT from 03-14)
    ev = np.arange(d0, d0 + 2 * C.DAY, C.H1, dtype=np.int64)
    L = C.labels(ev)
    ret = np.where(L["cash"], 0.02, 0.01)
    dd, _ = D.coin_tables("A", {"ev": ev, "ret": ret, "z": ret / 0.01, "valid": np.ones(len(ev), bool)}, {"W": (d0, d0 + 2 * C.DAY)})
    from ai_trader.research.crysess.data import share_half

    sh = share_half(dd, d0 - C.DAY, d0 + 3 * C.DAY)
    full = dd.filter(pl.col("day_n") == 24)
    want = float((full["cash_r2"] / full["day_r2"]).mean()) if full.height else float("nan")
    res["hand_share"] = {"full_days": full.height, "u": float(sh["u"][0]) if sh.height else None, "want": want, "expected": 6 * 4e-4 / (6 * 4e-4 + 18 * 1e-4)}
    checks["e.hand_share"] = bool(sh.height == 1 and abs(float(sh["u"][0]) - res["hand_share"]["expected"]) < 1e-12)
    from ai_trader.research.stresscorr.common import fr_adjust, spearman

    y = np.random.default_rng(1).uniform(0.1, 0.95, 50)
    checks["e.fr_adjust_rank_invariant_within_origin"] = bool(abs(spearman(y, fr_adjust(y, np.full(50, 7.0))) - 1.0) < 1e-12)
    checks["e.mean_test_cases"] = bool(C.mean_test(np.r_[np.full(30, 0.02), np.full(30, 0.03)] + np.random.default_rng(2).normal(0, 0.005, 60), reps=300)["pass_mean"]
                                       and C.mean_test(np.random.default_rng(3).normal(-0.02, 0.005, 60), reps=300)["contra"])
    res["checks"] = checks
    C.save("premise_e.json", res)
    return res


# ============================================================================ f. power (IP-1)
def part_f() -> dict:
    res, checks = {}, {}
    pd, pe = C.load("premise_d.json"), C.load("premise_e.json")
    k = len(C.SHARE_COLS)
    res["REP-USHRVAR-XR"] = {}
    for row in ("R1", "R2"):
        n = pd["share"][row]["primary"]["units"]
        res["REP-USHRVAR-XR"][row] = {"n": n, "k": k, "fisher_se_z": math.sqrt(1.06 / (n - 3 - k)) if n > 3 + k else None,
                                      "stated_rho": STATED_RHO[row], "power_stated": C.power_trait(STATED_RHO[row], n, k),
                                      "power_grid": {str(x): C.power_trait(x, n, k) for x in (0.15, 0.2, 0.25, 0.3, 0.337, 0.4, 0.5)},
                                      "mde_rho_at_power_0.8": next((x for x in np.arange(0.2, 0.95, 0.005) if C.power_trait(float(x), n, k) >= 0.8), None)}
    pw = res["REP-USHRVAR-XR"]
    res["REP-USHRVAR-XR"]["joint_stated"] = pw["R1"]["power_stated"] * pw["R2"]["power_stated"]
    # OSA: the stated SE scales STRESSCORR's published Bybit per-origin dispersion of the same difference (reproduced in part a)
    # to Binance's coins per origin and origins, with Bybit's own HAC inflation: se = sd_by x sqrt(coins_by / coins_bn) /
    # sqrt(origins_bn) x (se_hac_by / (sd_by / sqrt(origins_by))). The simulations bound it: the homogeneous null (no
    # cross-sectional signal, the two Spearmans nearly independent) gives the upper bound, the constant-beta world (a strong,
    # stable signal, the two Spearmans almost equal) the lower bound.
    by = C.load("premise_a.json")["bybit_window_arm"]
    h = pe["osa_null_homog"]

    def se_scaled(seg_by: str, coins_bn: float, origins_bn: int) -> float:
        b_ = by[seg_by]
        infl = b_["se_hac"] / (b_["sd"] / math.sqrt(b_["origins"]))
        return b_["sd"] * math.sqrt((b_["coin_origins"] / b_["origins"]) / coins_bn) / math.sqrt(origins_bn) * infl

    se = {s: se_scaled(s, pd["osa"][s]["coins_per_origin_median"], pd["osa"][s]["origins"]) for s in C.OSA_SEG}
    deltas = {"ideation_0.01": {"IS": STATED_DELTA, "HO": STATED_DELTA},
              "bybit_shrunk": {"IS": SHRINK * by["IS"]["ref_mean"], "HO": SHRINK * by["HO"]["ref_mean"]},
              "bybit_unshrunk": {"IS": by["IS"]["ref_mean"], "HO": by["HO"]["ref_mean"]}}
    res["OSA-CORR-2160"] = {"se_stated": se, "se_sim_upper_homog_null": {s: h[s]["mean_se_hac"] for s in C.OSA_SEG},
                            "se_sim_lower_const_beta": {s: pe["osa_const_beta"][s]["mean_se_hac"] for s in C.OSA_SEG},
                            "power": {k_: {s: C.power_mean(v[s], se[s]) for s in C.OSA_SEG} for k_, v in deltas.items()},
                            "power_at_sim_upper_se": {s: C.power_mean(STATED_DELTA, h[s]["mean_se_hac"]) for s in C.OSA_SEG},
                            "power_at_sim_lower_se": {s: C.power_mean(STATED_DELTA, pe["osa_const_beta"][s]["mean_se_hac"]) for s in C.OSA_SEG},
                            "deltas": deltas}
    po = res["OSA-CORR-2160"]["power"]
    for k_ in po:
        po[k_]["joint"] = po[k_]["IS"] * po[k_]["HO"]
    res["OSA-CORR-2160"]["stated"] = "ideation_0.01"
    # IP-1
    res["ip1"] = {"REP-USHRVAR-XR_HO_power": pw["R2"]["power_stated"], "REP-USHRVAR-XR_later_read": bool(pw["R2"]["power_stated"] < 0.5),
                  "OSA-CORR-2160_HO_power": po["ideation_0.01"]["HO"], "OSA-CORR-2160_later_read": bool(po["ideation_0.01"]["HO"] < 0.5)}
    # the later read's design (counts only) and power: the same scaling from Bybit's HO arm to the later read's coins and origins
    from ai_trader.research.xregcry import later as LT

    li = LT.premise_info()
    n_l = max(li["n_with_720h_by_2027_01_04"], 1)
    se_l = se_scaled("HO", n_l, max(li["origins"], 1))
    res["OSA-CORR-2160-L"] = {"info": li, "se_scaled": se_l, "power": {k_: C.power_mean(v["HO"], se_l) for k_, v in deltas.items()},
                              "note": "SE = Bybit HO per-origin sd x sqrt(Bybit coins per origin / later coins) / sqrt(later origins) x Bybit's HAC inflation"}
    # priors (charter v4)
    res["priors"] = {"REP-USHRVAR-XR": {"analyst": 0.40, "rule": "min(analyst / 1.5, 0.15)", "prior": min(0.40 / 1.5, 0.15)},
                     "OSA-CORR-2160": {"analyst": 0.45, "rule": "min(analyst / 3, 0.03)", "prior": min(0.45 / 3, 0.03)}}
    checks["f.power_computed"] = all(np.isfinite(pw[r]["power_stated"]) for r in ("R1", "R2")) and all(np.isfinite(po["ideation_0.01"][s]) for s in C.OSA_SEG)
    res["checks"] = checks
    C.save("premise_f.json", res)
    return res


# ============================================================================ assemble
def frozen_pins() -> dict:
    from ai_trader.research.crysess import common as CC
    from ai_trader.research.crysess import data as CD
    from ai_trader.research.gateaud import corr as G
    from ai_trader.research.sigaud import data as SGD
    from ai_trader.research.sigaud import run as SGR
    from ai_trader.research.stresscorr import common as SC
    from ai_trader.research.stresscorr import data as SD
    from ai_trader.research.stresscorr import run as SR
    from ai_trader.research.tailx import data as TD
    from ai_trader.research.tftrait import common as TC
    from ai_trader.research.vovrep import data as VD
    from ai_trader.research.xregcry import later as LT
    from ai_trader.research.xregcry import run as R

    fns = {"crysess.common.trait_test": CC.trait_test, "crysess.common.rule": CC.rule, "crysess.common.two_part": CC.two_part,
           "crysess.common.power_trait": CC.power_trait, "crysess.data.units": CD.units, "crysess.data.half_stats": CD.half_stats,
           "crysess.data.open_half": CD.open_half, "crysess.data.share_half": CD.share_half, "crysess.data.controls_half": CD.controls_half,
           "sigaud.data.house_series": SGD.house_series, "sigaud.run.half_table": SGR.half_table, "tailx.data.house_frame": TD.house_frame,
           "tailx.data.standardise": TD.standardise, "tftrait.common.halves_trait": TC.halves_trait, "tftrait.common.resid": TC.resid,
           "tftrait.common.spearman": TC.spearman, "tftrait.common.boot_summary": TC.boot_summary, "tftrait.common.fisher": TC.fisher,
           "tftrait.common.perm_p": TC.perm_p, "vovrep.data.bn_bars": VD.bn_bars, "vovrep.data.coin_daily_from_bars": VD.coin_daily_from_bars,
           "vovrep.data.bybit_launches": VD.bybit_launches, "stresscorr.common.mean_test": SC.mean_test, "stresscorr.common.hac_se_mean": SC.hac_se_mean,
           "stresscorr.common.circ_block_index": SC.circ_block_index, "stresscorr.common.fr_adjust": SC.fr_adjust,
           "stresscorr.data.build_panel": SD.build_panel, "stresscorr.data.read_bn1h": SD.read_bn1h, "stresscorr.data.valid_bars": SD.valid_bars,
           "stresscorr.data.stress_for": SD.stress_for, "stresscorr.data.pearson_cols": SD.pearson_cols, "stresscorr.data.pair_counts": SD.pair_counts,
           "stresscorr.data._var_ratio": SD._var_ratio, "stresscorr.data.mondays": SD.mondays, "stresscorr.run.rep_segment": SR.rep_segment,
           "stresscorr.run._fr_share": SR._fr_share, "stresscorr.common.ratio_block_boot": SC.ratio_block_boot,
           "gateaud.corr.classify_all": G.classify_all, "gateaud.corr.outcomes": G.outcomes, "gateaud.corr.segment_stat": G.segment_stat,
           "gateaud.corr.stress_flags": G.stress_flags, "gateaud.corr._pearson_cols": G._pearson_cols,
           "xregcry.common.labels": C.labels, "xregcry.common._hour_label": C._hour_label, "xregcry.common.eday_start_ms": C.eday_start_ms,
           "xregcry.common.share_test": C.share_test, "xregcry.common.mean_test": C.mean_test, "xregcry.common.two_part": C.two_part,
           "xregcry.common.holm": C.holm, "xregcry.data.coin_tables": D.coin_tables, "xregcry.data.units": D.units, "xregcry.data.X": D.X,
           "xregcry.data.bn_frame": D.bn_frame, "xregcry.data.osa_rows": D.osa_rows, "xregcry.data.per_origin": D.per_origin,
           "xregcry.data.lake_frame": D.lake_frame, "xregcry.data.bn_panel": D.bn_panel, "xregcry.data.share_universe": D.share_universe,
           "xregcry.run.share_row": R.share_row, "xregcry.run.ushrvar": R.ushrvar, "xregcry.run.osa_segment": R.osa_segment, "xregcry.run.corr2160": R.corr2160,
           "xregcry.run.verdicts": R.verdicts, "xregcry.run.breakeven_share": R.breakeven_share,
           "xregcry.later.corr_l": LT.corr_l, "xregcry.later.lake_panel": LT.lake_panel}
    out = {k: C.src_sha(f) for k, f in fns.items()}
    out["constants"] = C.src_sha(C)
    for name, p in (("days_bn", D.DAYS_BN), ("halves_bn", D.HALVES_BN), ("days_lk", D.DAYS_LK), ("halves_lk", D.HALVES_LK), ("daily_lk", D.DAILY_LK),
                    ("rep_rows", D.REP_ROWS)):
        out[f"file.{name}"] = C.sha_file(p)
    out["file.vovrep_bn_daily"] = C.sha_file(C.VOVREP_OUT / "bn_daily.parquet")
    out["file.gateaud_corr_rows"] = C.sha_file(C.GATEAUD_OUT / "corr_rows.parquet")
    out["manifest.bn1h"] = C.manifest(C.BN1H)
    out["manifest.bn1h_refresh"] = C.manifest(C.BN1H_REF)
    return out


def assemble() -> dict:
    parts = {q: C.load(f"premise_{q}.json") for q in "abcdef"}
    checks = {}
    for q in "abcdef":
        checks |= parts[q]["checks"]
    d, f = parts["d"], parts["f"]
    pr = {"all_pass": all(checks.values()), "checks": checks, "pins": frozen_pins(), "built": datetime.now(UTC).isoformat(timespec="seconds"),
          "ip1": f["ip1"], "priors": f["priors"],
          "units": {row: d["share"][row]["primary"]["units"] for row in ("R1", "R2")},
          "units_coins": {row: d["share"][row]["primary"]["coins"] for row in ("R1", "R2")},
          "osa_origins": {s: d["osa"][s]["origins"] for s in C.OSA_SEG},
          "lake_symbols": parts["c"]["lake_symbols"],
          "days_bn_sha256": C.sha_file(D.DAYS_BN), "halves_bn_sha256": C.sha_file(D.HALVES_BN), "days_lk_sha256": C.sha_file(D.DAYS_LK),
          "halves_lk_sha256": C.sha_file(D.HALVES_LK), "daily_lk_sha256": C.sha_file(D.DAILY_LK), "rep_rows_sha256": C.sha_file(D.REP_ROWS)}
    pr["later"] = f["OSA-CORR-2160-L"]
    C.save("premise.json", pr)
    return pr


def main(argv: list[str]) -> None:
    todo = argv or ["all"]
    if todo == ["all"]:
        todo = list("abcdef") + ["assemble"]
    fn = {"a": part_a, "b": part_b, "c": part_c, "d": part_d, "e": part_e, "f": part_f, "assemble": assemble}
    for q in todo:
        C.log("premise", q)
        r = fn[q]()
        C.log(q, json.dumps(C.jsonable(r.get("checks", r)), default=str)[:3000])


if __name__ == "__main__":
    main(sys.argv[1:])
