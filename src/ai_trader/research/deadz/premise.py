"""DEADZ premise (D-DEADZ-P; committed alone, before any registration and before any statistic of PH-V11-DEADZ-0509 or of the
dead-zone overlay is computed on 2005-09 or 2027).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 700 --slots light --threads 1 --name deadz --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.deadz.premise build nulls fwd assemble

  * build: RB-1 (V11U's official stream 0.566309 / sha16 1392e4c88ee00ff1; the V11SIG panel file sha16 bbba91f754cd5876;
    V11SIG's stored IS [0, 5) bin (per unit -0.00647 on 9,277 market-weeks, level -0.0167) from its frozen resp_bins; FUTHZ's
    XS 12-1 IS +0.0173 (code check, xsfut.premise.futhz_xs_b)); date units and week counts; D-DEADZ-P counts (forecasts only):
    2005-09 bins, S == 0, the demeaned target's coverage, per year / class, live markets; the share of position-time with
    |SIGNAL| < 5 and the turnover attributable to it (positions only: V11's and the flattened run's position paths, no P&L
    read); the grep for any printed 2005-09 bin.
  * nulls: PS-1(d) for PH-V11-DEADZ-0509 on the 2005-09 cell: V11SIG's five families (shifted-signal, common-shift on live
    weeks, forecast-shuffle, sign-randomised, planted-linear), 1,000 worlds each, through the registered pipeline (demean
    inside each world); lines; held-out false rates; naive rules; IP-1 power on planted dead-zone worlds (x 0.5, DCHK22).
  * fwd: OVL-V11-DEADZ-F: the forward feed (trendsr.forward merged cache: span, per-market last bar, V11 on it vs the frozen
    stream on sessions <= 2026-12-22; no 2027 number read) and the forward rule's calibration and power on calendar-year proxy
    windows 2010-2025 (the lead's own IS years; the flatten mask starts 2010-01-01 so no 2005-09 outcome of the overlay is
    computed), 40 random-flatten engine runs (masks shifted within each year) and the paired week bootstrap.
"""

from __future__ import annotations

import re
import sys
import time

import numpy as np
import pandas as pd

from ai_trader.research.v11sig import common as V
from ai_trader.research.v11u import fastv11 as F

from . import common as C

N_W = 1000
N_SUB = 60
N_BOOT_SUB = 300
N_PLANT = 300
PLANT_C = (0.0085, 0.017, 0.034)               # half / equal to / twice V11SIG's seen IS level (raw -0.0167)
N_RF_POW = 40
N_BOOT_POW = 1000
POW_YEARS = tuple(range(2010, 2026))
POW_DELTAS = (0.05, 0.10, 0.20)


# ============================================================================ build
def build() -> dict:
    t0 = time.time()
    from ai_trader.research.futhz import common as FH
    from ai_trader.research.v11hrp import common as H
    from ai_trader.research.v11u import common as VC
    from ai_trader.research.xsfut.premise import futhz_xs_b

    res = {"checks": {}}
    ck = res["checks"]
    pre, M, SIG = C.base()
    s0 = F.simulate(pre, M, SIGNAL=SIG, keep_inst=True)
    off = s0["net"]
    st = VC.stats(off)
    rb1 = {"is_sharpe": st["IS"]["sharpe"], "sha16": C.sha16_series(off),
           "panel_sha16": C.sha16_file(C.ROOT / "data" / "research" / "v11sig" / "panel.npz")}
    ck["rb1_v11u_0.566309"] = abs(rb1["is_sharpe"] - C.RB1_IS_SHARPE) < 5e-7
    ck["rb1_sha16"] = rb1["sha16"] == C.RB1_SHA16
    ck["rb1_v11sig_panel_sha"] = rb1["panel_sha16"] == C.RB1_PANEL_SHA16
    # V11SIG's IS [0, 5) bin from the frozen panel and frozen resp_bins, against res.json
    P = C.load_panel()
    S, Z = P["S"], P["Z"]
    cells = V.week_cells(P["d"], P["e"])
    r, n = V.resp_bins(S, Z, cells["IS"])
    vs = V.load("res.json")
    st0 = vs["curve"]["bins"]["IS"]["[0,5)"]
    okis = np.isfinite(S) & np.isfinite(Z) & cells["IS"][:, None]
    A = np.abs(S)
    b0 = okis & (A >= 0) & (A < 5)
    lvl = float(np.mean(np.sign(S[b0]) * Z[b0]))
    lvl_st = vs["curve"]["arms"]["heteroskedasticity_by_bin_IS"]["[0,5)"]["mean_sign_z"]
    rb1["v11sig_bin0"] = {"r": float(r[0]), "n": int(n[0]), "level": lvl, "stored_r": st0["r"], "stored_n": st0["n"], "stored_level": lvl_st}
    ck["rb1_v11sig_bin0_exact"] = abs(r[0] - st0["r"]) < 1e-12 and int(n[0]) == st0["n"] and abs(lvl - lvl_st) < 1e-12
    ck["rb1_v11sig_bin0_printed"] = abs(r[0] - C.RB1_V11SIG_BIN0["r"]) < 5e-6 and abs(lvl - C.RB1_V11SIG_BIN0["level"]) < 5e-4 and int(n[0]) == C.RB1_V11SIG_BIN0["n"]
    # FUTHZ XS 12-1 IS (code check)
    Pf = FH.weekly_panel(pre)
    Yf = FH.target(Pf["Z"])
    tdf = FH.target_dates(Pf["dates"])
    X121 = FH.skip_regressor(Pf["Z"], 52, 4, "level")
    xs_is = futhz_xs_b(X121, Yf, FH.in_cell(tdf, "IS"))
    xs_st = FH.load("res_tsm.json")["arms"]["xs_week_fe"]["52skip4"]["IS"]
    rb1["futhz_xs121_IS"] = {"reproduced": xs_is, "stored": xs_st}
    ck["rb1_futhz_xs121_IS_+0.017"] = abs(xs_is - xs_st) < 1e-12 and abs(xs_is - C.RB1_FUTHZ_XS121_IS) < 1e-4
    del Pf, Yf, X121
    res["rb1"] = rb1
    C.log("[rb1]", rb1, {k: v for k, v in ck.items()})
    # date units and week counts
    pc = cells["PRE"]
    units = {"d_dtype": str(P["d"].to_numpy().dtype), "e_dtype": str(P["e"].to_numpy().dtype), "weeks": len(P["d"]),
             "first_week": str(P["d"][0].date()), "last_week": str(P["d"][-1].date()),
             "pre_weeks": int(pc.sum()), "pre_first": str(P["d"][pc][0].date()), "pre_last": str(P["d"][pc][-1].date()),
             "pre_last_target_end": str(P["e"][pc].max().date()), "is_weeks": int(cells["IS"].sum()), "ho_weeks": int(cells["HO"].sum())}
    ck["units_ns"] = units["d_dtype"] == "datetime64[ns]" and units["e_dtype"] == "datetime64[ns]"
    ck["pre_targets_end_2009"] = pd.Timestamp(units["pre_last_target_end"]) <= C.PRE1
    ck["pre_weeks_260"] = units["pre_weeks"] == 260
    ck["no_overlap_pre_is"] = not (pc & cells["IS"]).any() and not (pc & cells["HO"]).any()
    # D-DEADZ-P counts (forecasts only; the demeaned target's finiteness is a count of trailing targets, not an outcome)
    mu = C.trail_mu(Z)
    fs = np.isfinite(S) & pc[:, None]
    fz = fs & np.isfinite(Z)
    fd = fz & np.isfinite(mu)
    bins = {}
    for nm, lo_, hi_ in (("(0,5)", 0.0, 5.0), ("[5,10)", 5.0, 10.0), ("[10,15)", 10.0, 15.0), ("[15,20]", 15.0, 20.0 + 1e-9)):
        sel = (A > lo_) & (A < hi_) if nm == "(0,5)" else (A >= lo_) & (A < hi_)
        bins[nm] = {"S_only": int((fs & sel).sum()), "S_and_z": int((fz & sel).sum()), "S_and_demeaned_z": int((fd & sel).sum())}
    yr = P["d"].year.to_numpy()
    dz_bin = fd & (A > 0) & (A < 5)
    counts = {"bins": bins, "S_eq_0": {"S_only": int((fs & (A == 0)).sum()), "S_and_z": int((fz & (A == 0)).sum())},
              "S_only_all": int(fs.sum()), "S_and_z_all": int(fz.sum()), "demeaned_all": int(fd.sum()),
              "bin_by_year": {int(y): int(dz_bin[yr == y].sum()) for y in C.YEARS_PRE},
              "bin_by_class": {str(c): int(dz_bin[:, np.asarray(P["cls"]) == c].sum()) for c in sorted(set(P["cls"]))},
              "live_markets_median": float(np.median(fs[pc].sum(axis=1))),
              "markets_with_demeaned_rows": int((fd.any(axis=0)).sum()),
              "first_demeaned_week": str(P["d"][np.flatnonzero(fd.any(axis=1))[0]].date()),
              "mean_abs_S_bin": float(A[dz_bin].mean())}
    res["counts"] = counts
    C.log("[counts]", counts)
    # position-time and turnover (positions only; the flattened run's P&L is never read)
    rows = np.asarray((pre.dates >= C.PRE0) & (pre.dates <= C.PRE1))
    uni = H.universe(pre, M, SIG)
    u05 = uni & rows[:, None] & np.isfinite(SIG)
    low = np.abs(np.where(np.isfinite(SIG), SIG, 99.0)) < C.DZ
    N0 = s0["N"]
    held = u05 & (N0 != 0)
    mask = C.dz_mask(SIG, rows)
    s1 = F.simulate(pre, M, SIGNAL=C.flatten(SIG, mask), keep_inst=True)
    N1 = s1["N"]
    tr0 = C.traded_risk(N0, pre.sigma, rows)
    pos = {"market_days_in_universe": int(u05.sum()), "share_in_universe_abs_lt5": float((u05 & low).sum() / max(u05.sum(), 1)),
           "share_held_days_abs_lt5": float((held & low).sum() / max(held.sum(), 1)),
           "gross_risk_share_abs_lt5": float(np.where(u05 & low, np.abs(N0) * np.nan_to_num(pre.sigma), 0).sum()
                                             / max(np.where(u05, np.abs(N0) * np.nan_to_num(pre.sigma), 0).sum(), 1e-12)),
           "traded_risk_share_on_abs_lt5_days": C.traded_risk(N0, pre.sigma, rows, sel=low) / tr0 if tr0 > 0 else float("nan"),
           "traded_risk_ratio_flat_over_v11": C.traded_risk(N1, pre.sigma, rows) / tr0 if tr0 > 0 else float("nan"),
           "gross_risk_ratio_flat_over_v11": C.gross_risk(N1, pre.sigma, rows) / max(C.gross_risk(N0, pre.sigma, rows), 1e-12),
           "flattened_cells": int(mask.sum()), "flat_share_live": float(mask.sum() / max((np.isfinite(SIG) & rows[:, None]).sum(), 1))}
    # the same position-time shares on IS 2010-26H1 for reference (forecasts and V11's positions only)
    ris = np.asarray((pre.dates >= pd.Timestamp("2010-01-01")) & (pre.dates <= pd.Timestamp("2026-06-30")))
    uis = uni & ris[:, None] & np.isfinite(SIG)
    pos["IS_share_in_universe_abs_lt5"] = float((uis & low).sum() / max(uis.sum(), 1))
    pos["IS_traded_risk_share_on_abs_lt5_days"] = C.traded_risk(N0, pre.sigma, ris, sel=low) / max(C.traded_risk(N0, pre.sigma, ris), 1e-12)
    res["positions"] = pos
    ck["flattened_positions_zero"] = bool((N1[mask] == 0).all())
    C.log("[positions]", pos)
    del s1, N1
    # was any 2005-09 bin printed? (V11SIG's res.json and premise files; every report)
    import glob
    import json as _json

    hits = []
    for f in glob.glob(str(C.ROOT / "data" / "research" / "v11sig" / "*.json")):
        txt = open(f, encoding="utf-8").read()
        js = _json.loads(txt)
        cur = js.get("curve", {}) if isinstance(js, dict) else {}
        if "PRE" in cur.get("bins", {}) or "PRE" in cur.get("D", {}):
            hits.append(f)
    rep_hits = []
    pat = re.compile(r"(2005-09|2005-2009|2005 \.\. 2009).*(\[0, ?5\)|dead zone|\|S(IGNAL)?\| < 5)", re.I)
    for f in sorted(glob.glob(str(C.ROOT / "research" / "reports" / "*.md"))):
        for ln in open(f, encoding="utf-8", errors="replace"):
            if pat.search(ln) and re.search(r"[-+]0\.0\d", ln):
                rep_hits.append((f.replace("\\", "/").split("/")[-1], ln.strip()[:200]))
    res["printed_2005_09"] = {"v11sig_json_hits": hits, "report_lines": rep_hits}
    ck["no_printed_2005_09_bin"] = not hits
    res["units"] = units
    res["elapsed_s"] = round(time.time() - t0)
    C.save("premise_build.json", res)
    C.log("[build] done", res["elapsed_s"], "s; report lines to review:", len(rep_hits))
    return res


# ============================================================================ nulls (PH-V11-DEADZ-0509)
def nulls() -> dict:
    t0 = time.time()
    P = C.load_panel()
    S, Z = P["S"], P["Z"]
    m = C.pre_cell(P)
    vix = V.valid_idx(S, Z)
    Zd = C.demean(Z)
    rng = np.random.default_rng(C.SEED)
    fam = {k: [] for k in ("shift", "shift_common", "shuffle", "sign", "plant_lin")}
    for _ in range(N_W):
        for k, v in C.families_world(S, Z, m, vix, rng, Zd=Zd).items():
            fam[k].append(v)
    fam = {k: np.array(v) for k, v in fam.items()}
    lo, hi, per = C.lines_sets(fam)
    per_q = {k: {"q05": C.q(v, 0.05), "q50": C.q(v, 0.5), "q95": C.q(v, 0.95), "sd": float(np.nanstd(v))} for k, v in fam.items()}
    C.log("[nulls] lines", lo, hi, per_q)
    # held-out false rates: each family judged by lines from the other four (raw and centred); before the fix (q05) and after
    def heldout(q_lo):
        out_ = {}
        for k, v in fam.items():
            lo_k, hi_k, _ = C.lines_sets({j: a for j, a in fam.items() if j != k}, q_lo=q_lo)
            vv = [C.rule(x, lo_k, hi_k) for x in v]
            out_[k] = {"supports": float(np.mean([x == "supports" for x in vv])), "contradicts": float(np.mean([x == "contradicts" for x in vv]))}
        return out_

    rates = heldout(C.Q_LO)
    rates_before_fix = heldout(0.05)
    lo_q05 = C.lines_sets(fam, q_lo=0.05)[0]
    reg = {k: {"supports": float(np.mean([C.rule(x, lo, hi) == "supports" for x in v])),
               "contradicts": float(np.mean([C.rule(x, lo, hi) == "contradicts" for x in v]))} for k, v in fam.items()}
    # naive rules: M < 0 alone; a week-block-bootstrap-only line (centred) on planted-linear worlds
    naive_neg = {k: float(np.mean(v < 0)) for k, v in fam.items()}
    naive_boot = []
    for _ in range(N_SUB):
        Sp = C.shift_common_live(S, rng)
        Zp = C.demean(C.planted_Z(Z, Sp, 0.0, C.B0))
        m0 = C.m_stat(Sp, Zp, m)
        bt = C.boot_weeks_m(Sp, Zp, m, N_BOOT_SUB, rng)
        naive_boot.append(bool(m0 < 0 and m0 < C.q(bt, 0.05)))
    # boot widths on null worlds (the run adds the real cell's week and market bootstraps, centred)
    # power: planted dead-zone worlds (common-shift base on live weeks), fixed lines; and with each world's own bootstraps
    power = {}
    for lin in (0.0, C.B0):
        for c in PLANT_C:
            sup, sup_b, con, med = [], [], [], []
            for i in range(N_PLANT):
                Sp = C.shift_common_live(S, rng)
                Zp = C.demean(C.planted_Z(Z, Sp, c, lin))
                x = C.m_stat(Sp, Zp, m)
                med.append(x)
                sup.append(C.rule(x, lo, hi) == "supports")
                con.append(C.rule(x, lo, hi) == "contradicts")
                if i < N_SUB:
                    bw = C.boot_weeks_m(Sp, Zp, m, N_BOOT_SUB, rng)
                    bm = C.boot_markets_m(Sp, Zp, m, N_BOOT_SUB, rng)
                    lo2 = min(lo, C.q(bw, C.Q_LO), C.q(bm, C.Q_LO))
                    sup_b.append(bool(x < 0 and x < lo2))
            key = f"c{c:g}_lin{lin:g}"
            power[key] = {"c": c, "b_lin": lin, "supports": float(np.mean(sup)), "supports_with_boot": float(np.mean(sup_b)),
                          "haircut_x05": C.HAIRCUT * float(np.mean(sup_b)), "contradicts": float(np.mean(con)),
                          "M_median": float(np.median(med))}
    # the real cell's count through the same mask (a count, not an outcome)
    n_bin = int(C.bin_mask(S, Zd, m).sum())
    out = {"families": per_q, "lines": {"lo": lo, "hi": hi, "per_set": per, "q_lo": C.Q_LO, "q_hi": C.Q_HI},
           "fix": {"before": {"q_lo": 0.05, "lo": lo_q05, "rates_heldout": rates_before_fix}}, "rates_heldout": rates, "rates_registered": reg,
           "naive_M_lt_0": naive_neg, "naive_weekboot_only_plantlin": float(np.mean(naive_boot)), "power": power,
           "n_bin_PRE": n_bin, "n_worlds": N_W, "n_plant": N_PLANT, "elapsed_s": round(time.time() - t0)}
    C.save("premise_nulls.json", out)
    np.savez_compressed(C.guard(C.OUT / "premise_worlds.npz"), **fam)
    C.log("[nulls] rates", rates, "naive", naive_neg, float(np.mean(naive_boot)))
    C.log("[nulls] power", {k: (v["supports"], v["supports_with_boot"], v["M_median"]) for k, v in power.items()})
    return out


# ============================================================================ fwd (OVL-V11-DEADZ-F)
def fwd() -> dict:
    t0 = time.time()
    from ai_trader.research.v11hrp import later as LT

    out = {}
    # (a) the forward feed: span, per-market last bar, V11 on the forward engine vs the frozen stream (sessions <= 2026-12-22)
    pre, M, SIG = C.base()
    off = F.simulate(pre, M, SIGNAL=SIG)["net"]
    pf, Mf = LT.setup_forward()
    last_bar = {}
    for k, nm in enumerate(pf.names):
        r = pf.rows[k]
        last_bar[str(nm)] = str(pf.dates[r[-1]].date()) if len(r) else None
    SIGf = F.signals(pf, Mf)
    offf = F.simulate(pf, Mf, SIGNAL=SIGf)["net"]
    j = pd.concat({"f": offf[offf.index <= pd.Timestamp("2026-12-22")], "o": off}, axis=1).dropna()
    j = j[j.index >= pd.Timestamp("2005-02-01")]
    from ai_trader.research.v11u import common as VC

    names_eq = sorted(str(x) for x in pf.names) == sorted(str(x) for x in VC.official_names(pre.names))
    late = [k for k, v in last_bar.items() if v is None or pd.Timestamp(v) < pd.Timestamp("2026-12-24")]
    out["feed"] = {"forward_first": str(pf.dates[0].date()), "forward_last": str(pf.dates[-1].date()), "n_markets": len(pf.names),
                   "names_equal_official": names_eq, "markets_last_bar_before_2026_12_24": late,
                   "corr_v11_forward_vs_frozen_to_2026_12_22": float(j["f"].corr(j["o"])), "n_sessions_compared": int(len(j)),
                   "max_abs_diff": float((j["f"] - j["o"]).abs().max()),
                   "producer": "ai_trader.research.trendsr.forward cycle (desk loop trendsr_fwd, daily about 23:15 UTC; passive)",
                   "rows_after_2026_12_31": int((pf.dates > pd.Timestamp("2026-12-31")).sum())}
    C.log("[feed]", out["feed"])
    del pf, Mf, SIGf, offf
    # (b) calibration and power on calendar-year proxy windows (the lead's IS years; mask from 2010-01-01 only)
    rng = np.random.default_rng(C.SEED + 7)
    a0, a1 = pd.Timestamp("2010-01-01"), pd.Timestamp(f"{POW_YEARS[-1]}-12-31")
    rows = np.asarray((pre.dates >= a0) & (pre.dates <= a1))
    yrs = np.asarray(pre.dates.year)
    mask = C.dz_mask(SIG, rows)
    dz = F.simulate(pre, M, SIGNAL=C.flatten(SIG, mask))["net"]
    fam = {"rf": {y: [] for y in POW_YEARS}, "rm": {y: [] for y in POW_YEARS}}
    for i in range(N_RF_POW):
        rm = C.rand_mask(mask, SIG, rows, rng, groups=yrs)
        s_rf = F.simulate(pre, M, SIGNAL=C.flatten(SIG, rm))["net"]
        s_rm = F.simulate(pre, M, SIGNAL=C.risk_matched(SIG, rm, mask, rows, groups=yrs))["net"]
        for y in POW_YEARS:
            fam["rf"][y].append(C.d_sr(s_rf, off, f"{y}-01-01", f"{y}-12-31"))
            fam["rm"][y].append(C.d_sr(s_rm, off, f"{y}-01-01", f"{y}-12-31"))
    SETS = {"spec_q95": ("rf", 0.95), "spec_q975": ("rf", 0.975), "rm_q95": ("rm", 0.95), "rm_q975": ("rm", 0.975)}
    per = {}
    for y in POW_YEARS:
        a, b = f"{y}-01-01", f"{y}-12-31"
        u, v = C.pair_weeks(dz, off, a, b)
        D = C.sharpe_w(u) - C.sharpe_w(v)
        bt = C.pair_boot_dsr(u, v, N_BOOT_POW, rng)
        py = {"D": D, "boot_sd": float(np.std(bt)), "weeks": int(len(u))}
        for f in ("rf", "rm"):
            r_ = np.asarray(fam[f][y])
            py[f] = {"q05": C.q(r_, 0.05), "q50": C.q(r_, 0.5), "q95": C.q(r_, 0.95), "sd": float(np.std(r_)), "share_gt0": float(np.mean(r_ > 0))}
        for s, (f, qh) in SETS.items():
            r_ = np.asarray(fam[f][y])
            hi = max(C.q(r_, qh), C.q(bt, qh))
            lo = min(C.q(r_, 0.05), C.q(bt, 0.05))
            fs = [bool(r_[i] > max(C.q(np.delete(r_, i), qh), C.q(bt, qh))) for i in range(len(r_))]
            py[s] = {"lo": lo, "hi": hi, "above_hi": bool(D > hi), "heldout_false_support": float(np.mean(fs)),
                     "power_planted": {str(d): float(np.mean(bt + d > hi)) for d in POW_DELTAS}}
        per[str(y)] = py
    n = len(POW_YEARS)
    summ = {}
    for s in SETS:
        summ[s] = {"share_years_above_hi": float(np.mean([per[str(y)][s]["above_hi"] for y in POW_YEARS])),
                   "heldout_false_support_mean": float(np.mean([per[str(y)][s]["heldout_false_support"] for y in POW_YEARS])),
                   "heldout_false_support_max": float(np.max([per[str(y)][s]["heldout_false_support"] for y in POW_YEARS])),
                   "hi_median": float(np.median([per[str(y)][s]["hi"] for y in POW_YEARS])),
                   "power_planted_mean": {str(d): float(np.mean([per[str(y)][s]["power_planted"][str(d)] for y in POW_YEARS])) for d in POW_DELTAS}}
        summ[s]["power_planted_x05"] = {k: C.HAIRCUT * v for k, v in summ[s]["power_planted_mean"].items()}
    fam_summ = {f: {"median_of_year_medians": float(np.median([per[str(y)][f]["q50"] for y in POW_YEARS])),
                    "median_sd": float(np.median([per[str(y)][f]["sd"] for y in POW_YEARS])),
                    "share_gt0_mean": float(np.mean([per[str(y)][f]["share_gt0"] for y in POW_YEARS]))} for f in ("rf", "rm")}
    out["proxy"] = {"per_year": per, "sets": summ, "families": fam_summ,
                    "boot_sd_median": float(np.median([per[str(y)]["boot_sd"] for y in POW_YEARS])), "n_years": n, "n_rf": N_RF_POW,
                    "note": "in-sample years of the seen lead (V11SIG IS); the real-D share is an upper bound for an out-of-sample year"}
    out["elapsed_s"] = round(time.time() - t0)
    C.save("premise_fwd.json", out)
    C.log("[fwd] proxy", {k: v for k, v in out["proxy"].items() if k != "per_year"})
    return out


# ============================================================================ assemble
def assemble() -> dict:
    b, nl, fw = C.load("premise_build.json"), C.load("premise_nulls.json"), C.load("premise_fwd.json")
    ck = dict(b["checks"])
    ck["nulls_heldout_support_le_5pct"] = max(v["supports"] for v in nl["rates_heldout"].values()) <= 0.05
    ck["nulls_heldout_contradict_le_5pct"] = max(v["contradicts"] for v in nl["rates_heldout"].values()) <= 0.05
    ck["fwd_feed_names_official"] = bool(fw["feed"]["names_equal_official"])
    ck["fwd_feed_corr_gt_0.999"] = fw["feed"]["corr_v11_forward_vs_frozen_to_2026_12_22"] > 0.999
    ck["fwd_heldout_false_support_le_5pct"] = fw["proxy"]["sets"]["rm_q975"]["heldout_false_support_max"] <= 0.05
    out = {"version": C.VERSION, "checks": ck, "n_pass": int(sum(bool(v) for v in ck.values())), "n_checks": len(ck),
           "all_pass": all(bool(v) for v in ck.values()), "panel_sha16": b["rb1"]["panel_sha16"], "lines": nl["lines"],
           "build": b, "nulls": nl, "fwd": fw}
    C.save("premise.json", out)
    C.log("[assemble]", out["n_pass"], "/", out["n_checks"], {k: v for k, v in ck.items() if not v})
    return out


if __name__ == "__main__":
    for step in (sys.argv[1:] or ["build", "nulls", "fwd", "assemble"]):
        {"build": build, "nulls": nulls, "fwd": fwd, "assemble": assemble}[step]()
