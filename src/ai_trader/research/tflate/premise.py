"""TFLATE premise D-TFLATE-P (charter v3 PS-1 / RB-1), before registration. Counts, reproductions and power only: no
pre-market, close-hour or 2027 statistic of a TFLATE target is computed here.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 \
        --name tflate -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.tflate.premise [a b c d e f g | all]

a  RB-1: TRT-TFGAP (0.622) and REP-VOV-TF (0.441) rebuilt exactly from TFTRAIT's pinned tables with TFTRAIT's frozen code;
   TFTRAIT's tables still match their sha256.
b  RB-1: SESSIG's post hoc pre-open hit rates (posthoc_hit_by_hour.json, both segments) rebuilt exactly from SESSIG's cached
   panel; tflate.data.preopen_rows equals SESSIG's y_house_4_3 on the same origins; the 2026 pre / mid ratio (the post hoc
   parent of MEC-TFPREOPEN-L) and its cluster bootstraps on the 30 stock / ETF symbols.
c  TFRISK / JANREP session function: tflate.common.session_of equals janrep.common.session_of on every bar of TFTRAIT's panel
   and on every hour 2026-12-01 .. 2027-02-28; TFTRAIT's open / sess flags equal the ET labels; 2027-H1 holidays and DST.
d  D-TF-LAKE30: the lake's 30 TradFi stock / ETF perps at 1h (first / last bar, gaps, filler, removed share), klines = lake
   on the overlap, overlap with TFTRAIT's units, W1 eligibility (TFTRAIT tables) per later read, the lake pipeline on December.
e  Counts: TRT-TFPREMKT and TRT-TFCLOSE eligible symbols on TFTRAIT's halves (frozen lists), bars per unit, NYSE days.
f  Metric sanity on synthetic data (trait rule, cluster ratio, pre-open rule, collinear control).
g  Power from the counts (traits at the ideation's effect sizes; later reads at shrunk effects; MEC-TFPREOPEN-L from b).
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.tflate import common as C
from ai_trader.research.tflate import data as D


def _now_ms() -> int:
    return int(datetime.now(UTC).timestamp() * 1000)


# ============================================================================ a
def part_a() -> dict:
    from ai_trader.research.tftrait import common as TC
    from ai_trader.research.tftrait.premise import gap_units, vov_units

    ok = C.tftrait_inputs_ok()
    tp = json.loads((C.TFT_OUT / "premise.json").read_text(encoding="utf-8"))
    sp = int(tp["vov_gap_split_ms"])
    h1, h2 = (TC.HO_LO, sp), (sp, TC.HO_HI)
    B = pl.read_parquet(C.TFT_OUT / "bars_screen.parquet")
    days = pl.read_parquet(C.TFT_OUT / "days_screen.parquet")
    Dd = pl.read_parquet(C.TFT_OUT / "daily_screen.parquet")
    g0 = json.loads((C.TFT_OUT / "res_gap.json").read_text(encoding="utf-8"))
    v0 = json.loads((C.TFT_OUT / "res_vov.json").read_text(encoding="utf-8"))
    j = gap_units(B, days, h1, h2).sort("sym")
    X1 = np.column_stack([j["L_cash"].to_numpy(), j["lsig"].to_numpy()])
    X2 = np.column_stack([j["L_cash_2"].to_numpy(), j["lsig_2"].to_numpy()])
    tg = TC.halves_trait(j["g"].to_numpy(), X1, j["g_2"].to_numpy(), X2, TC.GAP_TARGET, TC.CONTRA_BAR, lb_bar=TC.GAP_LB, seed=TC.SEED + 41)
    k = vov_units(Dd, B, days, h1, h2).sort("sym")

    def Xv(sfx):
        return np.column_stack([np.log(k[f"qv{sfx}"].to_numpy()), k[f"lsig{sfx}"].to_numpy(), np.log(k[f"age{sfx}"].to_numpy()), k[f"L_cash{sfx}"].to_numpy()])

    tv = TC.halves_trait(k["b"].to_numpy(), Xv(""), k["b_2"].to_numpy(), Xv("_2"), TC.VOV_TARGET, TC.CONTRA_BAR, seed=TC.SEED + 31)
    res = {"tftrait_inputs_sha_ok": ok, "split": C.iso(sp),
           "gap": {"rho": tg["rho"], "rho_tftrait": g0["primary"]["rho"], "p10": tg["boot"]["p10"], "p10_tftrait": g0["primary"]["boot"]["p10"], "n": tg["n"],
                   "units_equal": j["sym"].to_list() == sorted(tp["gap_symbols"])},
           "vov": {"rho": tv["rho"], "rho_tftrait": v0["primary"]["rho"], "p10": tv["boot"]["p10"], "p10_tftrait": v0["primary"]["boot"]["p10"], "n": tv["n"],
                   "units_equal": k["sym"].to_list() == sorted(tp["vov_symbols"])}}
    res["checks"] = {"a.tftrait_tables_sha": all(ok.values()),
                     "a.tfgap_exact": bool(abs(tg["rho"] - g0["primary"]["rho"]) < 1e-12 and abs(tg["boot"]["p10"] - g0["primary"]["boot"]["p10"]) < 1e-12 and res["gap"]["units_equal"]),
                     "a.vov_tf_exact": bool(abs(tv["rho"] - v0["primary"]["rho"]) < 1e-12 and abs(tv["boot"]["p10"] - v0["primary"]["boot"]["p10"]) < 1e-12 and res["vov"]["units_equal"])}
    C.save("premise_a.json", res)
    return res


# ============================================================================ b
def part_b() -> dict:
    from ai_trader.research.janrep.common import NY
    from ai_trader.research.sessig import run as SR

    ref = json.loads((C.SESSIG_OUT / "posthoc_hit_by_hour.json").read_text(encoding="utf-8"))
    o = SR.origins()
    got = {}
    for seg in ("IS", "HO"):
        g = o.filter((pl.col("seg") == seg) & (pl.col("arm") == "stock_etf") & pl.col("ok_4"))
        got[f"{seg}_by_class"] = {k: {"rate": float(x["y_house_4_3"].mean()), "rate_sess": float(x["y_sess_4_3"].mean()), "n": x.height} for (k,), x in g.group_by(["ses"])}
        hr = np.array([datetime.fromtimestamp(int(t) / 1000, UTC).astimezone(NY).hour for t in g["ts"].to_numpy()])
        wd = np.array([datetime.fromtimestamp(int(t) / 1000, UTC).astimezone(NY).isoweekday() for t in g["ts"].to_numpy()])
        w = g.with_columns(pl.Series("hr", hr), pl.Series("wd", wd)).filter(pl.col("wd") <= 5)
        got[f"{seg}_weekday_by_ny_hour"] = {str(int(k)): {"rate": round(float(x["y_house_4_3"].mean()), 4), "n": x.height} for (k,), x in w.group_by(["hr"])}
    exact = all(got[k] == {str(kk): vv for kk, vv in ref[k].items()} for k in ("IS_weekday_by_ny_hour", "HO_weekday_by_ny_hour"))
    cls_exact = all(abs(got[k][c]["rate"] - ref[k][c]["rate"]) < 1e-12 and got[k][c]["n"] == ref[k][c]["n"] for k in ("IS_by_class", "HO_by_class") for c in ref[k])
    # tflate.data.preopen_rows vs SESSIG's y_house_4_3 on the same origins (HO, stock / ETF)
    from ai_trader.research.sessig import data as SD

    P = SD.all_1h()
    stock = sorted(o.filter(pl.col("arm") == "stock_etf")["symbol"].unique().to_list())
    from ai_trader.research.sessig import common as SC

    rows, mism, comp = [], 0, 0
    for s in stock:
        p = P.filter(pl.col("symbol") == s)
        r = D.preopen_rows(p, *SC.HO)
        if r.height == 0:
            continue
        ref_s = o.filter((pl.col("symbol") == s) & pl.col("ok_4")).select("ts", "y_house_4_3")
        m = r.join(ref_s, on="ts", how="left")
        comp += m.height
        mism += int((m["y_house_4_3"].is_null() | ((m["y"] - m["y_house_4_3"]).abs() > 1e-12)).sum())
        rows.append(r)
    R = pl.concat(rows)
    parent = D.preopen_test(R, seed=C.SEED + 91)
    # per-day pilot for MEC-TFPREOPEN-L's power: day-cluster SE of ln R, scaled by NYSE days
    n_days = int(R["ny_date"].n_unique())
    res = {"posthoc_exact": exact, "posthoc_class_exact": cls_exact, "posthoc_HO_by_hour": got["HO_weekday_by_ny_hour"], "stock_symbols": stock,
           "preopen_rows_compared": comp, "preopen_rows_mismatch": mism, "parent_2026_HO": parent, "parent_days": n_days,
           "note": "post hoc parent (SESSIG): stops placed at 06-09 ET opens vs 10-14 ET opens, 2026-07-01 .. 12-28, 30 stock / ETF perps"}
    res["checks"] = {"b.sessig_posthoc_exact": bool(exact and cls_exact), "b.preopen_rows_equal_sessig": bool(comp > 1000 and mism == 0)}
    C.save("premise_b.json", res)
    return res


# ============================================================================ c
def part_c() -> dict:
    from ai_trader.research.janrep.common import session_of as js

    B = pl.read_parquet(C.TFT_OUT / "bars_screen.parquet", columns=["ev", "sess", "open"])
    ev = np.unique(B["ev"].to_numpy().astype(np.int64))
    a = C.session_of(ev)
    b = js(ev)
    hrs = np.arange(C.ms(2026, 12, 1), C.ms(2027, 3, 1), C.H1, dtype=np.int64)
    a2, b2 = C.session_of(hrs), js(hrs)
    L = D.add_labels(B.with_columns(pl.lit("x").alias("sym")))
    open_eq = bool(((L["et_hour"] == C.OPEN_HOUR) & L["nyse"] == L["open"]).all())
    sess_eq = bool((pl.Series(C.session_codes(L["ev"].to_numpy())) == L["sess"].cast(pl.Int8)).all())
    hol = {d: datetime.fromisoformat(d).isoweekday() for d in sorted(C.HOLIDAYS) if d.startswith("2027")}
    probes = {"2027-03-12T14:00Z": C.hour_labels([C.ms(2027, 3, 12, 14)])["et_hour"][0], "2027-03-15T13:00Z": C.hour_labels([C.ms(2027, 3, 15, 13)])["et_hour"][0],
              "2026-11-02T14:00Z": C.hour_labels([C.ms(2026, 11, 2, 14)])["et_hour"][0], "2027-03-26T14:00Z_session": str(C.session_of([C.ms(2027, 3, 26, 14)])[0]),
              "2027-06-18T14:00Z_session": str(C.session_of([C.ms(2027, 6, 18, 14)])[0]), "2027-06-17T14:00Z_session": str(C.session_of([C.ms(2027, 6, 17, 14)])[0])}
    res = {"bars_unique_hours": int(len(ev)), "mismatch_2026": int((a != b).sum()), "hours_dec_feb": int(len(hrs)), "mismatch_dec_feb": int((a2 != b2).sum()),
           "open_flag_equal": open_eq, "sess_code_equal": sess_eq, "holidays_2027_weekday": hol, "probes": {k: (int(v) if not isinstance(v, str) else v) for k, v in probes.items()}}
    dst_ok = probes["2027-03-12T14:00Z"] == 9 and probes["2027-03-15T13:00Z"] == 9 and probes["2026-11-02T14:00Z"] == 9
    res["checks"] = {"c.session_equals_janrep": bool(res["mismatch_2026"] == 0 and res["mismatch_dec_feb"] == 0), "c.tftrait_flags_equal_labels": bool(open_eq and sess_eq),
                     "c.holidays_2027_weekdays_dst": bool(all(1 <= w <= 5 for w in hol.values()) and len(hol) == 6 and dst_ok
                                                          and probes["2027-03-26T14:00Z_session"] == "closed_weekday" and probes["2027-06-18T14:00Z_session"] == "closed_weekday"
                                                          and probes["2027-06-17T14:00Z_session"] == "us_cash")}
    C.save("premise_c.json", res)
    return res


# ============================================================================ d  (D-TF-LAKE30)
def part_d() -> dict:
    from ai_trader.research.tftrait import common as TC
    from ai_trader.research.tftrait import data as TD
    now = _now_ms()
    end = now // C.H1 * C.H1
    P = D.lake_panel(C.LATER_UNIVERSE, now, end)
    per = {}
    for s in C.LATER_UNIVERSE:
        d = P.get(s)
        if d is None or d.height == 0:
            per[s] = {"bars": 0}
            continue
        t = d["t"].to_numpy()
        fl = TC.filler_flags(d["o"], d["h"], d["l"], d["c"], d["v"])
        rem = TC.run_removal(t, fl)
        w1 = t >= C.W1[0]
        span = int((t[-1] - t[0]) // C.H1) + 1
        per[s] = {"first_bar": C.iso(t[0]), "last_bar": C.iso(t[-1]), "bars": int(len(t)), "missing_hours": span - int(len(t)), "filler_share": float(fl.mean()),
                  "removed_share_w1": float(rem[w1].mean()) if w1.any() else None}
    # klines = lake on the overlap (OHLC within 1e-6 relative, TFTRAIT premise c's tolerance), 2026-07-01 .. the klines' end
    eq, tot = 0, 0
    for s in C.LATER_UNIVERSE:
        if s not in P or not (TC.KL / f"{s}.parquet").exists():
            continue
        k = TD.raw(s).filter((pl.col("t") >= C.W1[0]) & (pl.col("t") < TC.DATA_END)).select("t", "o", "h", "l", "c").rename({"o": "ko", "h": "kh", "l": "kl", "c": "kc"})
        m = P[s].join(k, on="t", how="inner")
        tot += m.height
        ok = None
        for a_, b_ in (("o", "ko"), ("h", "kh"), ("l", "kl"), ("c", "kc")):
            e = (m[a_] - m[b_]).abs() <= 1e-6 * m[a_].abs()
            ok = e if ok is None else ok & e
        eq += int(ok.sum())
    # the lake pipeline (TFTRAIT's panel rule on lake bars) runs, and W2-style counts on December 2026 so far
    T = D.build_tables(P, end)
    dec = (C.ms(2026, 12, 1), end)
    lake_dec = {"gap_eligible_dec": D.gap_win(T["B"], T["days"], *dec).height, "valid_bars": T["B"].height,
                "symbols_with_valid_bars": int(T["B"]["sym"].n_unique()) if T["B"].height else 0}
    # W1 eligibility from TFTRAIT's tables (the later reads' predictor window), restricted to the universe
    W1 = D.tftrait_w1()
    u = sorted(C.LATER_UNIVERSE)
    w1 = {"gap": D.gap_win(W1["B"], W1["days"], *C.W1).filter(pl.col("sym").is_in(u))["sym"].to_list(),
          "close": D.close_win(W1["B"], W1["days"], *C.W1).filter(pl.col("sym").is_in(u))["sym"].to_list(),
          "vov": D.vov_win(W1["Dd"], W1["B"], W1["days"], *C.W1, C.MIN_ORIGINS_L).filter(pl.col("sym").is_in(u))["sym"].to_list()}
    tp = json.loads((C.TFT_OUT / "premise.json").read_text(encoding="utf-8"))
    last = max((int(d["t"].max()) for d in P.values() if d.height), default=0)
    lake_first_nov = sorted(s for s, v in per.items() if v.get("first_bar") and v["first_bar"] >= "2026-11-01")
    res = {"read_at": C.iso(now), "symbols_with_bars": sorted(P), "per_symbol": per, "klines_vs_lake": {"compared": tot, "equal_ohlc": eq, "share": eq / tot if tot else None},
           "overlap_tftrait": {"gap_units": len(set(tp["gap_symbols"]) & set(C.LATER_UNIVERSE)), "vov_units": len(set(tp["vov_symbols"]) & set(C.LATER_UNIVERSE))},
           "w1_eligible_in_universe": {k: len(v) for k, v in w1.items()}, "w1_units": w1, "lake_first_bar_after_2026-11-01": lake_first_nov, "lake_december": lake_dec,
           "lake_last_bar": C.iso(last), "lake_last_bar_age_h": (now - last) / C.H1 if last else None,
           "note": ("W1 comes from TFTRAIT's stored klines tables because the lake holds 20 of the 30 symbols only from 2026-11-05 (after the 30-day "
                    "burn-in, from about 12-05); W2 needs the collector to keep writing bybit LAST 1h TradFi bars to the lake through 2027-06-25 "
                    "(IDEATION-14 data gaps 2 and 3)")}
    res["checks"] = {"d.lake30_present": bool(len(P) == 30 and all(per[s]["bars"] > 0 for s in C.LATER_UNIVERSE)),
                     "d.klines_equal_lake_ge_99pct": bool(tot > 10000 and eq / tot >= 0.99),
                     "d.collector_recent": bool(res["lake_last_bar_age_h"] is not None and res["lake_last_bar_age_h"] <= 6),
                     "d.lake_pipeline_runs": bool(lake_dec["symbols_with_valid_bars"] >= 25),
                     "d.w1_units_ge_15": bool(min(len(v) for v in w1.values()) >= C.MIN_UNITS_L)}
    C.save("premise_d.json", res)
    return res


# ============================================================================ e
def part_e() -> dict:
    from ai_trader.research.tflate import run as R

    B, days, h1, h2 = R.load_inputs()
    jp = D.premkt_units(B, days, h1, h2)
    jc = D.close_units(B, days, h1, h2)
    jpost = jc.filter((pl.col("n_post") >= C.MIN_POST) & (pl.col("n_post_2") >= C.MIN_POST))
    nyse = {}
    for lab, (lo, hi) in (("h1", h1), ("h2", h2)):
        hrs = np.arange(lo, hi, C.H1, dtype=np.int64)
        L = C.hour_labels(hrs)
        nyse[lab] = {"nyse_days": int((L["nyse"] & (L["et_hour"] == 9)).sum()), "full_days": int((L["nyse"] & ~L["early"] & (L["et_hour"] == 9)).sum())}
    res = {"halves": [C.iso(h1[0]), C.iso(h1[1]), C.iso(h2[1])], "premkt_symbols": jp["sym"].to_list(), "close_symbols": jc["sym"].to_list(),
           "n_premkt": jp.height, "n_close": jc.height, "n_post_arm": jpost.height,
           "premkt_bars_median": [float(jp["n_pre"].median()), float(jp["n_pre_2"].median())], "close_bars_median": [float(jc["n_close"].median()), float(jc["n_close_2"].median())],
           "nyse": nyse, "stocks_etfs": {t: int(sum(1 for s in jp["sym"].to_list() if R._types().get(s) == t)) for t in C.TYPES}}
    res["checks"] = {"e.premkt_units_ge_100": jp.height >= 100, "e.close_units_ge_100": jc.height >= 100}
    C.save("premise_e.json", res)
    return res


# ============================================================================ f
def part_f() -> dict:
    rng = np.random.default_rng(7)
    n = 120
    z = rng.normal(size=n)
    X1, X2 = rng.normal(size=(n, 3)), rng.normal(size=(n, 3))
    t_pos = C.halves_trait(z + 0.3 * rng.normal(size=n), X1, z + 0.3 * rng.normal(size=n), X2, C.TARGET, C.CONTRA_BAR, lb_bar=C.LB_BAR, reps=300, n_perm=300)
    t_null = C.halves_trait(rng.normal(size=n), X1, rng.normal(size=n), X2, C.TARGET, C.CONTRA_BAR, lb_bar=C.LB_BAR, reps=300, n_perm=300)
    Xc = np.column_stack([X1[:, 0], X1[:, 0], X1[:, 1]])
    t_col = C.halves_trait(z, Xc, z, Xc, C.TARGET, C.CONTRA_BAR, lb_bar=C.LB_BAR, reps=100, n_perm=100)
    # cluster ratio on a synthetic panel with true rates 0.15 / 0.03 (ratio 5) and 0.03 / 0.03 (ratio 1)
    m = 4000
    pre = rng.random(m) < 0.4
    mid = ~pre
    cl = rng.integers(0, 400, m)
    y5 = np.where(pre, rng.random(m) < 0.15, rng.random(m) < 0.03).astype(float)
    y1 = (rng.random(m) < 0.03).astype(float)
    r5 = C.cluster_ratio(y5, pre, mid, cl, reps=300)
    r1 = C.cluster_ratio(y1, pre, mid, cl, reps=300)
    res = {"trait_pos": C.trait_rule(t_pos), "trait_null": C.trait_rule(t_null), "collinear_rho": t_col.get("rho"),
           "ratio5": {k: r5[k] for k in ("ratio",)} | {"p05": r5["boot"]["p05"], "an_lb": r5["analytic"]["lb95"]},
           "ratio1": {"ratio": r1["ratio"], "p95": r1["boot"]["p95"]}}
    res["checks"] = {"f.trait_rule_detects": res["trait_pos"]["verdict"] == "supports" and res["trait_null"]["verdict"] != "supports",
                     "f.collinear_finite": t_col.get("rho") is not None and bool(np.isfinite(t_col["rho"])),
                     "f.cluster_ratio_recovers": bool(3.5 < r5["ratio"] < 7 and r5["boot"]["p05"] > 1.5 and 0.6 < r1["ratio"] < 1.6 and r1["boot"]["p95"] < 3.0)}
    C.save("premise_f.json", res)
    return res


# ============================================================================ g
def part_g() -> dict:
    e, d, b = C.load("premise_e.json"), C.load("premise_d.json"), C.load("premise_b.json")
    z90 = 1.2816

    def pw(rho, n, k):
        return C.power_trait(rho, n, C.TARGET, C.LB_BAR, z_lb=z90, k=k)

    n_l = d["w1_eligible_in_universe"]["gap"]
    n_v = d["w1_eligible_in_universe"]["vov"]
    n_c = d["w1_eligible_in_universe"]["close"]
    res = {"TRT-TFPREMKT": {"n": e["n_premkt"], "k": 3, "power_at_0.45": pw(0.45, e["n_premkt"], 3), "power_at_0.35": pw(0.35, e["n_premkt"], 3)},
           "TRT-TFCLOSE": {"n": e["n_close"], "k": 3, "power_at_0.40": pw(0.40, e["n_close"], 3), "power_at_0.30": pw(0.30, e["n_close"], 3)},
           "REP-TFGAP-L": {"n_lake": n_l, "power_lake_at_0.45": pw(0.45, n_l, 2), "power_refresh_n200_at_0.45": pw(0.45, 200, 2)},
           "REP-VOV-TF-L": {"n_lake": n_v, "power_lake_at_0.30": pw(0.30, n_v, 4),
                            "power_refresh_n159_at_0.30": pw(0.30, 159, 4)},
           "TRT-TFCLOSE-L": {"n_lake": n_c, "power_lake_at_0.35": pw(0.35, n_c, 3),
                             "power_refresh_n200_at_0.35": pw(0.35, 200, 3)}}
    # MEC-TFPREOPEN-L: the 2026 parent's ln R and day-cluster SE, scaled to W2's NYSE days; truth = the parent ratio and a
    # shrunk ratio (ln R x 2/3, META3: replications show smaller effects)
    par = b["parent_2026_HO"]
    se26 = par["day"]["analytic"]["se_log"]
    days26 = b["parent_days"]
    hrs = np.arange(C.W2[0], C.W2[1], C.H1, dtype=np.int64)
    L = C.hour_labels(hrs)
    days27 = int((L["nyse"] & (L["et_hour"] == 9)).sum())
    se27 = se26 * math.sqrt(days26 / days27)
    from scipy.stats import norm

    out = {}
    for lab, lr in (("parent", math.log(par["ratio"])), ("shrunk_2_3", math.log(par["ratio"]) * 2 / 3)):
        cut = max(math.log(C.PREOPEN_RATIO), math.log(C.PREOPEN_LB) + 1.6449 * se27)
        out[lab] = {"true_ratio": math.exp(lr), "power": float(norm.sf((cut - lr) / se27))}
    res["MEC-TFPREOPEN-L"] = {"parent_ratio_2026": par["ratio"], "se_log_2026_day": se26, "days_2026": days26, "nyse_days_W2": days27, "se_log_2027": se27} | out
    res["checks"] = {"g.power_computed": all(np.isfinite(v) for v in (res["TRT-TFPREMKT"]["power_at_0.45"], res["TRT-TFCLOSE"]["power_at_0.40"], out["parent"]["power"]))}
    C.save("premise_g.json", res)
    return res


# ============================================================================ assemble
def assemble() -> dict:
    from ai_trader.research.tflate import later as LT
    from ai_trader.research.tftrait import common as TC

    parts = {q: C.load(f"premise_{q}.json") for q in "abcdefg"}
    checks = {}
    for q in "abcdefg":
        checks |= parts[q]["checks"]
    e = parts["e"]
    sha = {"tftrait/bars_screen.parquet": C.sha_file(C.TFT_OUT / "bars_screen.parquet"), "tftrait/days_screen.parquet": C.sha_file(C.TFT_OUT / "days_screen.parquet"),
           "tftrait/daily_screen.parquet": C.sha_file(C.TFT_OUT / "daily_screen.parquet"), "tftrait/premise.json": C.sha_file(C.TFT_OUT / "premise.json"),
           "sessig/panel_1h.parquet": C.sha_file(C.SESSIG_OUT / "panel_1h.parquet"), "sessig/posthoc_hit_by_hour.json": C.sha_file(C.SESSIG_OUT / "posthoc_hit_by_hour.json"),
           "eq/instruments_info.csv": C.sha_file(TC.INFO)}
    pins_now = LT.pins()
    checks["pins_frozen"] = bool(LT.PINS) and pins_now == LT.PINS
    pr = {"all_pass": all(checks.values()), "checks": checks, "premkt_symbols": e["premkt_symbols"], "close_symbols": e["close_symbols"],
          "halves": e["halves"], "later_universe": list(C.LATER_UNIVERSE), "sha256": sha, "n_pins": len(LT.PINS), "built": datetime.now(UTC).isoformat(timespec="seconds")}
    C.save("premise.json", pr)
    return pr


def main(argv: list[str]) -> None:
    todo = argv or ["all"]
    if todo == ["all"]:
        todo = list("abcdefg") + ["assemble"]
    fn = {"a": part_a, "b": part_b, "c": part_c, "d": part_d, "e": part_e, "f": part_f, "g": part_g, "assemble": assemble}
    for q in todo:
        C.log("premise", q)
        r = fn[q]()
        C.log(q, json.dumps(C.jsonable(r.get("checks", r)), default=str)[:1500])


if __name__ == "__main__":
    main(sys.argv[1:])
