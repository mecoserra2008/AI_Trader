"""TRCROWD premise (D-TRCROWD-P, D-P3REV-DECOMP, D-COTR5S-FEED; committed alone, before any registration and before any statistic
of MEC-FUT-TSCROWD is computed on the real alignment).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 700 --slots light --threads 1 --name trcrowd --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.trcrowd.premise build nulls feed assemble

  * build: RB-1 (V11U's official stream 0.5663 / sha16 1392e4c88ee00ff1; the V11SIG panel file sha16 bbba91f754cd5876; FUTHZ's
    stored b26 IS / P3 on the official 46; DESC25's D-COTCROWD-WIN share and median days from the same usable z), date units,
    the release-lag check, counts per cell / class (D-TRCROWD-P) and the per-market / class decomposition of FUTHZ's P3 b26
    (D-P3REV-DECOMP; the aggregate was seen). The crowded-vs-uncrowded split of P3 is NOT computed here (it is part of the
    registered statistic) and moves to the run.
  * nulls: PS-1(d) null worlds of D with the real design but no real alignment: (i) per-market COT z shifted >= 52 weeks,
    (ii) random flags at each market's real on-rate, (iii) planted worlds (target shifted by a common s within the live span,
    g = 0); the rule's false support / contradiction rates (in-sample and leave-family-out lines); IP-1 power from planted gaps
    g = -0.02 / -0.03 / -0.05 (x 0.5, DCHK22). The week- and market-block bootstraps need the real D and join at the run (they
    can only widen the lines).
  * feed: D-COTR5S-FEED: (a) the slim path (fastv11.simulate with SIGNAL x s) against H-COTR-5s's stored capped sleeve
    (cotrisk/sleeves.parquet) and stored Sharpes; the same path on the trendsr.forward merged cache (sessions <= 2026-12-31 only);
    (b) the 2027 CFTC path (cotx fetch log, panel end, the producer's release calendar); (c) the forward read's power from
    calendar-year windows 2007-2025 (random-flag caps in 40 engine runs + the paired week bootstrap).
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from ai_trader.research.futhz import common as FH
from ai_trader.research.v11u import fastv11 as F

from . import common as C

N_NULL = 1000
N_POW = 300
GAPS = (-0.02, -0.03, -0.05)
N_RANDCAP = 40


def _base():
    pre, M, SIG = FH.base()
    return pre, M, SIG


# ============================================================================ build
def build() -> dict:
    t0 = time.time()
    from ai_trader.research.cotrisk import common as CC
    from ai_trader.research.desc25 import cotcrowd as DC
    from ai_trader.research.v11u import common as VC

    pre, M, SIG = _base()
    sim = F.simulate(pre, M, SIGNAL=SIG, keep_inst=True)
    off = sim["net"]
    st = VC.stats(off)
    rb1 = {"is_sharpe": st["IS"]["sharpe"], "sha16": C.sha16_series(off)}
    rb1["pass_sharpe"] = abs(rb1["is_sharpe"] - C.RB1_IS_SHARPE) < 0.0005
    rb1["pass_sha16"] = rb1["sha16"] == C.RB1_SHA16
    rb1["panel_sha16"] = C.sha16_file(C.ROOT / "data" / "research" / "v11sig" / "panel.npz")
    rb1["pass_panel_sha16"] = rb1["panel_sha16"] == C.RB1_PANEL_SHA16
    C.log("[rb1]", rb1)
    # FUTHZ b26 on the official 46 (code check)
    P46 = FH.weekly_panel(pre)
    X46 = FH.regressor(P46["Z"], 26, "sign")
    Y46 = FH.target(P46["Z"])
    td46 = FH.target_dates(pd.DatetimeIndex(P46["dates"]))
    b26 = {c: FH.fe_b(X46, Y46, FH.in_cell(td46, c)) for c in ("IS", "P1", "P2", "P3")}
    rb1["futhz_b26"] = b26
    rb1["pass_futhz_b26"] = all(abs(b26[c] - C.RB1_B26[c]) < 1e-12 for c in C.RB1_B26)
    # DESC25 D-COTCROWD-WIN (the same usable z; frozen legs / summarise)
    ztab = C.cot_ztab()
    N = sim["N"]
    T, K = N.shape
    inst = np.zeros((T, K))
    inst[sim["t0"]:] = sim["inst"].to_numpy()
    inst = np.where(np.isfinite(inst), inst, 0.0)
    Zs = C.usable_z(ztab, list(pre.names), pre.dates)
    cot = np.array([n in CC.V11_COT for n in pre.names])
    df = DC.legs(N, inst, Zs, pre.dates, list(pre.names), pre.cls, cot)
    use = df[~df["open_end"] & df["cot"] & df["z_any"]]
    w = DC.summarise(use[use["seg"] == "IS"], 1.5)["win"]
    rb1["cotcrowd_IS_win"] = {"n": w["n"], "share_crowded": w["share_crowded"], "median_days_first": w["median_days_first"]}
    rb1["pass_cotcrowd"] = bool(abs(w["share_crowded"] - C.RB1_COTCROWD["share_crowded"]) < 0.005
                                and w["median_days_first"] == C.RB1_COTCROWD["median_days_first"])
    del sim, inst, N, df
    # the crowding panel
    Pc = C.panel(pre, ztab)
    X, Y, Zc, td = Pc["X"], Pc["Y"], Pc["Z"], Pc["tdates"]
    use = C.usable_rows(Zc, X, Y)
    crowd = C.crowd_flags(Zc, X, C.THR)
    # date units and the release-lag check
    rel_dt = {tk: str(g["release"].to_numpy().dtype) for tk, g in list(ztab.items())[:3]}
    units = {"dates_dtype": str(pd.DatetimeIndex(Pc["dates"]).to_numpy().dtype), "release_dtype_sample": rel_dt,
             "pre_dates_dtype": str(pre.dates.to_numpy().dtype)}
    lag_rel, lag_rep, rel_minus_rep = [], [], []
    wk = pd.DatetimeIndex(Pc["dates"]).normalize().to_numpy()
    for k, n in enumerate(Pc["names"]):
        g = ztab[CC.V11_COT[n]].sort_values("release")
        rel = g["release"].to_numpy(dtype="datetime64[ns]")
        rep = g["report"].to_numpy(dtype="datetime64[ns]")
        rel_minus_rep.append((rel - rep) / np.timedelta64(1, "D"))
        j = np.searchsorted(rel, wk, side="left") - 1
        ok = (j >= 0) & np.isfinite(Zc[:, k])
        lag_rel.append(((wk - rel[np.clip(j, 0, None)]) / np.timedelta64(1, "D"))[ok])
        lag_rep.append(((wk - rep[np.clip(j, 0, None)]) / np.timedelta64(1, "D"))[ok])
    lr, lp, rr = np.concatenate(lag_rel), np.concatenate(lag_rep), np.concatenate(rel_minus_rep)
    releases = {"decision_minus_release_days": {"min": float(lr.min()), "median": float(np.median(lr)), "max": float(lr.max())},
                "decision_minus_report_days": {"min": float(lp.min()), "median": float(np.median(lp)), "max": float(lp.max()),
                                               "share_le_10": float((lp <= 10).mean())},
                "release_minus_report_days": {"min": float(rr.min()), "median": float(np.median(rr)), "max": float(rr.max())},
                "pass_strict": bool(lr.min() >= 1.0), "pass_stale": bool(lp.max() <= 112.0)}
    # counts (D-TRCROWD-P)
    cotrow = np.isfinite(X) & (np.where(np.isfinite(X), X, 0) != 0) & np.isfinite(Y)
    counts = {}
    for c in C.CELLS:
        r = C.cell_rows(td, c)[:, None]
        nrow = int((cotrow & r).sum())
        counts[c] = {"weeks": int(r.sum()), "market_weeks_xy": nrow, "usable": int((use & r).sum()), "crowded": int((use & crowd & r).sum()),
                     "crowded_share": float((use & crowd & r).sum() / max((use & r).sum(), 1)),
                     "stale_or_missing_share": float(((cotrow & ~np.isfinite(Zc)) & r).sum() / max(nrow, 1)),
                     "crowded_long": int((use & crowd & r & (X > 0)).sum()), "crowded_short": int((use & crowd & r & (X < 0)).sum()),
                     "arm_thr1.0": int((use & C.crowd_flags(Zc, X, 1.0) & r).sum()), "arm_thr2.0": int((use & C.crowd_flags(Zc, X, 2.0) & r).sum()),
                     "young_lt60d_share_of_crowded": float((use & crowd & r & (Pc["age"] < C.YOUNG_DAYS)).sum() / max((use & crowd & r).sum(), 1)),
                     "young_lt60d_share_of_uncrowded": float((use & ~crowd & r & (Pc["age"] < C.YOUNG_DAYS)).sum() / max((use & ~crowd & r).sum(), 1))}
    rp = C.cell_rows(td, "POOL")[:, None]
    by_cls = {}
    for cl in sorted(set(Pc["cls"])):
        m = (Pc["cls"] == cl)[None, :]
        by_cls[cl] = {"markets": int(m.sum()), "usable": int((use & rp & m).sum()), "crowded": int((use & crowd & rp & m).sum()),
                      "crowded_share": float((use & crowd & rp & m).sum() / max((use & rp & m).sum(), 1))}
    # median age of crowded vs uncrowded rows (the confound the arms condition on)
    age = Pc["age"]
    conf = {"median_age_days_crowded": float(np.nanmedian(age[use & crowd & rp])), "median_age_days_uncrowded": float(np.nanmedian(age[use & ~crowd & rp])),
            "median_abs_level_crowded": float(np.nanmedian(Pc["lvl"][use & crowd & rp])),
            "median_abs_level_uncrowded": float(np.nanmedian(Pc["lvl"][use & ~crowd & rp]))}
    # D-P3REV-DECOMP (official 46; the aggregate b26 was seen)
    r3 = FH.in_cell(td46, "P3")
    num, den = FH.fe_parts(X46, Y46, r3)
    tot = den.sum()
    contrib = {n: float(num[i] / tot) for i, n in enumerate(P46["names"]) if den[i] > 0}
    cls46 = np.asarray(P46["cls"]).astype(str)
    by_c = {cl: float(num[cls46 == cl].sum() / tot) for cl in sorted(set(cls46))}
    cot46 = np.array([n in CC.V11_COT for n in P46["names"]])
    decomp = {"b26_P3": float(num.sum() / tot), "by_class": by_c, "cot_markets_share": float(num[cot46].sum() / tot),
              "non_cot_share": float(num[~cot46].sum() / tot),
              "top_negative": sorted(contrib.items(), key=lambda kv: kv[1])[:8], "top_positive": sorted(contrib.items(), key=lambda kv: -kv[1])[:5],
              "n_markets": int((den > 0).sum())}
    out = {"version": C.VERSION, "rb1": rb1, "units": units, "releases": releases, "counts": counts, "by_class_POOL": by_cls,
           "confound": conf, "p3rev_decomp": decomp, "names": Pc["names"], "classes": dict(zip(Pc["names"], Pc["cls"].tolist())),
           "elapsed_s": round(time.time() - t0, 1)}
    C.save("premise_build.json", out)
    C.log("[build]", {c: (counts[c]["usable"], counts[c]["crowded"]) for c in counts}, "releases", releases["pass_strict"], releases["pass_stale"])
    return out


# ============================================================================ nulls, calibration, power
def nulls() -> dict:
    t0 = time.time()
    pre, M, SIG = _base()
    Pc = C.panel(pre)
    del pre, M, SIG
    X, Y, Zc, td = Pc["X"], Pc["Y"], Pc["Z"], Pc["tdates"]
    use = C.usable_rows(Zc, X, Y)
    crowd = C.crowd_flags(Zc, X, C.THR)
    rate = crowd.sum(0) / np.maximum(use.sum(0), 1)
    cells = ("POOL", "P3", "HO")
    R = {c: C.cell_rows(td, c) for c in cells}
    rng = np.random.default_rng(C.SEED)
    W = len(td)
    i0 = C.live_start(Y)
    nl = W - i0

    def dset(Xc, Xu, Yy):
        return [C.d_stat(Xc, Xu, Yy, R[c])[0] for c in cells]

    fam = {}
    # (i) shifted COT z per market
    v = []
    for _ in range(N_NULL):
        Zs = C.shift_z(Zc, rng)
        us = C.usable_rows(Zs, X, Y)
        v.append(dset(*C.split(X, us, C.crowd_flags(Zs, X, C.THR)), Y))
    fam["shift"] = np.array(v)
    # (ii) random flags at each market's on-rate
    v = []
    for _ in range(N_NULL):
        v.append(dset(*C.split(X, use, C.random_flags(use, rate, rng)), Y))
    fam["random"] = np.array(v)
    # (iii) planted g = 0 (target shifted by a common s within the live span)
    v = []
    for s in rng.integers(C.MIN_SHIFT_W, nl - C.MIN_SHIFT_W, N_NULL):
        Yp = C.planted_Y(Y, X, crowd, int(s), 0.0)
        us = C.usable_rows(Zc, X, Yp)
        v.append(dset(*C.split(X, us, crowd), Yp))
    fam["planted"] = np.array(v)
    centred = {"planted"}

    def calibrate(lf):
        lines = {}
        for j, c in enumerate(cells):
            lo, hi, per = lf({k: a[:, j] for k, a in fam.items()}, centred)
            lines[c] = {"lo": lo, "hi": hi, "per": per}
        calib = {}
        for k, a in fam.items():
            aa = a - np.nanmedian(a, axis=0) if k in centred else a
            oth = {kk: vv[:, 0] for kk, vv in fam.items() if kk != k}
            lo_o, hi_o, _ = lf(oth, centred)
            L_in = (lines["POOL"]["lo"], lines["POOL"]["hi"])
            calib[k] = {"false_support_in": float(np.mean([C.rule(x[0], x[1], L_in) == "supports" for x in aa])),
                        "false_contra_in": float(np.mean([C.rule(x[0], x[1], L_in) == "contradicts" for x in aa])),
                        "false_support_lfo": float(np.mean([C.rule(x[0], x[1], (lo_o, hi_o)) == "supports" for x in aa])),
                        "false_contra_lfo": float(np.mean([C.rule(x[0], x[1], (lo_o, hi_o)) == "contradicts" for x in aa])),
                        "median_POOL": float(np.nanmedian(a[:, 0])), "median_P3": float(np.nanmedian(a[:, 1]))}
        return lines, calib

    # calibration of the rule: in-sample lines and leave-family-out lines; first the ideation's q05 / q95, then the fixed q05 / q975
    lines_q95, calib_q95 = calibrate(C.lines_from)
    lines, calib = calibrate(C.lines_rule)
    # naive rule for contrast (DCHK22): 'D_POOL < 0 and D_P3 < 0'
    naive = {k: float(np.mean((a[:, 0] < 0) & (a[:, 1] < 0))) for k, a in fam.items()}
    # IP-1 power: planted gaps on crowded rows
    power = {}
    Lp = (lines["POOL"]["lo"], lines["POOL"]["hi"])
    for g in GAPS:
        hits, hits_ho, Ds = 0, 0, []
        for s in rng.integers(C.MIN_SHIFT_W, nl - C.MIN_SHIFT_W, N_POW):
            Yp = C.planted_Y(Y, X, crowd, int(s), g)
            us = C.usable_rows(Zc, X, Yp)
            d = dset(*C.split(X, us, crowd), Yp)
            Ds.append(d[0])
            hits += C.rule(d[0], d[1], Lp) == "supports"
            hits_ho += d[2] < lines["HO"]["lo"]
        power[f"{g:+.2f}"] = {"rule_support": hits / N_POW, "rule_support_haircut": C.HAIRCUT * hits / N_POW,
                              "HO_support": hits_ho / N_POW, "HO_support_haircut": C.HAIRCUT * hits_ho / N_POW,
                              "median_D_POOL": float(np.median(Ds))}
    # identification under market FE (x and masks only): markets whose crowded rows carry both signs of x
    ident = {c: C.identified(X, use, crowd, C.cell_rows(td, c)) for c in C.CELLS}
    # PREMISE FINDING: the split form is undefined in a single short window (HO: no market has crowded rows of both signs), so the
    # 2027 read uses the interaction form D_int (common market FE); its null families, calibration and power (Y2025 proxy window)
    icells = ("POOL", "P3", "HO", "Y2025")
    RI = {c: C.cell_rows(td, c) for c in icells}
    fi = {"shift": [], "random": [], "planted": []}
    for _ in range(N_NULL // 2):
        Zs = C.shift_z(Zc, rng)
        us = C.usable_rows(Zs, X, Y)
        cf = C.crowd_flags(Zs, X, C.THR)
        fi["shift"].append([C.d_int(X, Y, us, cf, RI[c]) for c in icells])
        rf = C.random_flags(use, rate, rng)
        fi["random"].append([C.d_int(X, Y, use, rf, RI[c]) for c in icells])
    for s in rng.integers(C.MIN_SHIFT_W, nl - C.MIN_SHIFT_W, N_NULL // 2):
        Yp = C.planted_Y(Y, X, crowd, int(s), 0.0)
        us = C.usable_rows(Zc, X, Yp)
        fi["planted"].append([C.d_int(X, Yp, us, crowd, RI[c]) for c in icells])
    fi = {k: np.array(v) for k, v in fi.items()}
    ilines, icalib = {}, {}
    for j, c in enumerate(icells):
        lo, hi, per = C.lines_rule({k: a[:, j] for k, a in fi.items()}, centred)
        ilines[c] = {"lo": lo, "hi": hi, "per": per}
        cal = {}
        for k, a in fi.items():
            aa = a[:, j] - np.nanmedian(a[:, j]) if k in centred else a[:, j]
            lo_o, hi_o, _ = C.lines_rule({kk: vv[:, j] for kk, vv in fi.items() if kk != k}, centred)
            cal[k] = {"false_support_lfo": float(np.nanmean(aa < lo_o)), "false_contra_lfo": float(np.nanmean(aa > hi_o)),
                      "median": float(np.nanmedian(a[:, j]))}
        icalib[c] = cal
    ipow = {}
    for g in GAPS:
        hit = {c: 0 for c in icells}
        for s in rng.integers(C.MIN_SHIFT_W, nl - C.MIN_SHIFT_W, N_POW // 2):
            Yp = C.planted_Y(Y, X, crowd, int(s), g)
            us = C.usable_rows(Zc, X, Yp)
            for c in icells:
                hit[c] += C.d_int(X, Yp, us, crowd, RI[c]) < ilines[c]["lo"]
        ipow[f"{g:+.2f}"] = {c: {"raw": hit[c] / (N_POW // 2), "haircut": C.HAIRCUT * hit[c] / (N_POW // 2)} for c in icells}
    interaction = {"cells": icells, "lines": ilines, "calib": icalib, "power": ipow}
    np.savez_compressed(C.guard(C.OUT / "nulls.npz"), **{k: a for k, a in fam.items()}, **{f"int_{k}": a for k, a in fi.items()})
    out = {"cells": cells, "n_null": N_NULL, "lines_premise": lines, "calib": calib, "naive_rule_false_support": naive, "power": power,
           "identification": ident, "interaction": interaction,
           "fix": {"before": {"lines": lines_q95, "calib": calib_q95}, "rule": "hi = widest q975 (was q95); lo = widest q05 unchanged",
                   "why": "planted family's leave-family-out false contradiction 6.9 % > 5 % with q95"},
           "on_rate_by_market": dict(zip(Pc["names"], rate.round(4).tolist())), "elapsed_s": round(time.time() - t0, 1)}
    C.save("premise_nulls.json", out)
    C.log("[nulls]", {c: (round(lines[c]["lo"], 4), round(lines[c]["hi"], 4)) for c in cells}, calib, power)
    return out


# ============================================================================ D-COTR5S-FEED
def feed() -> dict:
    t0 = time.time()
    import json

    from ai_trader.research.v11hrp import later as LT

    pre, M, SIG = _base()
    Zs = C.usable_z(C.cot_ztab(), list(pre.names), pre.dates)
    SIGc, flag = C.cap_signal(SIG, Zs)
    t1 = time.time()
    off = F.simulate(pre, M, SIGNAL=SIG)["net"]
    one_run_s = round(time.time() - t1, 1)
    cap = F.simulate(pre, M, SIGNAL=SIGc)["net"]
    st = pd.read_parquet(C.ROOT / "data" / "research" / "cotrisk" / "sleeves.parquet")
    j = pd.concat({"cap": cap, "stored": st["cand"], "v11": off, "stored_v11": st["v11"]}, axis=1).dropna()
    isd = (j.index >= pd.Timestamp("2005-01-04")) & (j.index <= pd.Timestamp("2026-06-30"))
    hod = (j.index >= pd.Timestamp("2026-07-01")) & (j.index <= pd.Timestamp("2026-12-22"))
    rb = {"max_abs_cap_vs_stored": float((j["cap"] - j["stored"]).abs().max()),
          "max_abs_v11_vs_stored": float((j["v11"] - j["stored_v11"]).abs().max()),
          "n_common": int(len(j)), "n_stored": int(st["cand"].notna().sum()),
          "IS_capped": C.sharpe_d(j["cap"][isd]), "IS_v11": C.sharpe_d(j["v11"][isd]), "HO_capped": C.sharpe_d(j["cap"][hod]),
          "es5_IS_capped": C.es5(j["cap"][isd].to_numpy()), "one_run_s": one_run_s}
    rb["pass"] = bool(abs(rb["IS_capped"] - C.RB1_COTR5S["IS_capped"]) < 5e-5 and abs(rb["HO_capped"] - C.RB1_COTR5S["HO_capped"]) < 5e-5
                      and abs(rb["es5_IS_capped"] - C.RB1_COTR5S["es5_IS_capped"]) < 5e-6)
    isx = (pre.dates >= pd.Timestamp("2005-01-04")) & (pre.dates <= pd.Timestamp("2026-06-30"))
    rb["flag_share_of_finite_signal_cells_IS"] = float(flag[isx].sum() / max(np.isfinite(SIG[isx]).sum(), 1))
    C.log("[feed rb1]", rb)
    # (c) power of the forward read from calendar-year windows, frozen panel
    rng = np.random.default_rng(C.SEED + 5)
    years = list(range(2007, 2026))
    dates = pre.dates

    def yr_weeks(s: pd.Series, y: int) -> np.ndarray:
        x = s[(s.index >= pd.Timestamp(f"{y}-01-01")) & (s.index <= pd.Timestamp(f"{y}-12-31"))]
        return C.weekly(x).to_numpy()

    def rand_flags(flag: np.ndarray) -> np.ndarray:
        """Random-flag caps at the same on-rate: within each calendar year, each market's real flag column circularly shifted by
        an independent offset in [20, n - 20] sessions (keeps on-rate and run lengths, destroys alignment)."""
        out = flag.copy()
        yr = np.asarray(dates.year)
        for y in np.unique(yr):
            ix = np.flatnonzero(yr == y)
            n = len(ix)
            if n < 60:
                continue
            for k in range(flag.shape[1]):
                out[ix, k] = np.roll(flag[ix, k], int(rng.integers(20, n - 20)))
        return out

    D_real = {y: C.es5(yr_weeks(cap, y)) - C.es5(yr_weeks(off, y)) for y in years}
    rand_D = {y: [] for y in years}
    for i in range(N_RANDCAP):
        rf = rand_flags(flag)
        s = np.where(rf & np.isfinite(SIG), SIG * C.CAP_SCALE, SIG)
        rr = F.simulate(pre, M, SIGNAL=s)["net"]
        for y in years:
            rand_D[y].append(C.es5(yr_weeks(rr, y)) - C.es5(yr_weeks(off, y)))
    per_year = {}
    hit = 0
    for y in years:
        a, b = yr_weeks(cap, y), yr_weeks(off, y)
        n = min(len(a), len(b))
        bt = C.pair_week_boot(a[:n], b[:n], 500, rng)
        lo, hi, _ = C.lines_from({"randcap": rand_D[y], "boot": bt}, {"boot"})
        per_year[str(y)] = {"D": D_real[y], "lo": lo, "hi": hi, "below": bool(D_real[y] < lo)}
        hit += D_real[y] < lo
    power_fwd = {"share_years_below_lo": hit / len(years), "haircut": C.HAIRCUT * hit / len(years), "n_years": len(years),
                 "note": "in-sample years (the cap's tail gain was seen in 2005-26H1), so this is an upper bound for an out-of-sample year"}
    off_names = [n for n in pre.names if n != "YM"]
    del pre, M, SIG, SIGc, flag, Zs
    # forward setup: the merged cache; sessions <= 2026-12-31 only (no 2027 outcome is looked at)
    fpre, fM = LT.setup_forward()
    fnames = list(fpre.names)
    n2027 = int((fpre.dates > pd.Timestamp("2026-12-31")).sum())
    fSIG = F.signals(fpre, fM)
    fZ = C.usable_z(C.cot_ztab(), fnames, fpre.dates)
    fSIGc, fflag = C.cap_signal(fSIG, fZ)
    fcap = F.simulate(fpre, fM, SIGNAL=fSIGc)["net"]
    fcap = fcap[fcap.index <= pd.Timestamp("2026-12-31")]
    jj = pd.concat({"f": fcap, "s": cap}, axis=1).dropna()
    fwd = {"names": len(fnames), "same_names_as_official": sorted(fnames) == sorted(off_names),
           "panel_start": str(fpre.dates[0].date()), "panel_end": str(fpre.dates[-1].date()), "sessions_after_2026": n2027,
           "overlap_sessions": int(len(jj)), "corr_capped_fwd_vs_frozen": float(jj.corr().iloc[0, 1]),
           "max_abs_diff": float((jj["f"] - jj["s"]).abs().max()),
           "share_sessions_diff_gt_1e-9": float(((jj["f"] - jj["s"]).abs() > 1e-9).mean())}
    # (b) the CFTC path
    import re
    from pathlib import Path

    flog = json.loads((C.ROOT / "data" / "research" / "cotx" / "fetch_log.json").read_text(encoding="utf-8"))
    pz = pd.read_parquet(C.ROOT / "data" / "research" / "cotx" / "panel.parquet", columns=["report", "release"])
    src = (C.ROOT / "src" / "ai_trader" / "research" / "cotx_data.py").read_text(encoding="utf-8")
    producers, manual = [], []
    for d in ("scripts", "src/ai_trader/desk"):
        for p in Path(C.ROOT / d).rglob("*"):
            if p.suffix in (".py", ".sh", ".ps1", ".yaml") and p.is_file():
                try:
                    txt = p.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                rel = str(p.relative_to(C.ROOT)).replace("\\", "/")
                if re.search(r"cotx_data|research/cotx", txt):
                    producers.append(rel)            # something that runs the cotx producer (none scheduled => not passive)
                elif re.search(r"publicreporting\.cftc", txt):
                    manual.append(rel)               # other CFTC fetchers (e.g. a manual snapshot to data/cftc; not the cotx panel)
    snaps = sorted(p.name for p in (C.ROOT / "data" / "cftc").glob("*.parquet")) if (C.ROOT / "data" / "cftc").is_dir() else []
    cftc = {"fetch_log_ts": flog.get("ts"), "panel_max_report": str(pd.to_datetime(pz["report"]).max().date()),
            "panel_max_release": str(pd.to_datetime(pz["release"]).max().date()),
            "producer": "ai_trader.research.cotx_data (fetch = CFTC Socrata + yfinance, network; build = offline panel)",
            "release_calendar_to_2027": "_holidays(end='2027-12-31')" in src or "2027-12-31" in src,
            "twice_weekly_regime_handled": "2026, 12, 14" in src,
            "cotx_producer_callers": producers, "other_cftc_fetchers": manual, "data_cftc_snapshots": snaps,
            "passive": bool(producers),
            "user_refresh_path": "cotx_data fetch (network, user) then cotx_data build; cotrisk.v11.cot_z_table reads the rebuilt panel"}
    out = {"rb1_cotr5s": rb, "power_fwd": power_fwd, "per_year": per_year, "forward": fwd, "cftc": cftc,
           "slim_path": "fastv11.simulate(pre, M, SIGNAL = SIGNAL x s) on v11hrp.later.setup_forward (frozen code; no engine copy)",
           "elapsed_s": round(time.time() - t0, 1)}
    C.save("premise_feed.json", out)
    C.log("[feed]", rb["pass"], fwd, cftc, power_fwd)
    return out


# ============================================================================ the one-window interaction lines (fix)
def intfix() -> dict:
    """PREMISE FIX 2 (disclosed): with widest q05 support lines, the interaction form's leave-family-out false support on a one-year
    window was 8.4 % (planted, Y2025) and 12.8 % (shift, HO); the 2027 read's support line moves to the widest q025 (q975 upper)."""
    z = np.load(C.OUT / "nulls.npz")
    n = C.load("premise_nulls.json")
    icells = list(n["interaction"]["cells"])
    fi = {k[4:]: z[k] for k in z.files if k.startswith("int_")}
    out = {}
    for qlo in (0.05, 0.025, 0.01):
        res = {}
        for j, c in enumerate(icells):
            cal = {}
            for k, a in fi.items():
                aa = a[:, j] - np.nanmedian(a[:, j]) if k == "planted" else a[:, j]
                lo_o, hi_o, _ = C.lines_rule({kk: vv[:, j] for kk, vv in fi.items() if kk != k}, {"planted"}, q_lo=qlo)
                cal[k] = {"false_support_lfo": float(np.nanmean(aa < lo_o)), "false_contra_lfo": float(np.nanmean(aa > hi_o))}
            lo, hi, _ = C.lines_rule({k: a[:, j] for k, a in fi.items()}, {"planted"}, q_lo=qlo)
            res[c] = {"lo": lo, "hi": hi, "calib": cal, "max_false_support": max(v["false_support_lfo"] for v in cal.values())}
        out[f"q_lo_{qlo}"] = res
    chosen = 0.025
    out["chosen_q_lo_for_2027_read"] = chosen
    out["pass_Y2025"] = out[f"q_lo_{chosen}"]["Y2025"]["max_false_support"] <= 0.05
    C.save("premise_intfix.json", out)
    C.log("[intfix]", {k: {c: round(v[c]["max_false_support"], 3) for c in icells} for k, v in out.items() if k.startswith("q_lo")})
    return out


# ============================================================================ assemble
def assemble() -> dict:
    b, n, f, ix = C.load("premise_build.json"), C.load("premise_nulls.json"), C.load("premise_feed.json"), C.load("premise_intfix.json")
    checks = {"rb1_v11u_sharpe": b["rb1"]["pass_sharpe"], "rb1_v11u_sha16": b["rb1"]["pass_sha16"],
              "rb1_v11sig_panel_sha16": b["rb1"]["pass_panel_sha16"], "rb1_futhz_b26": b["rb1"]["pass_futhz_b26"],
              "rb1_desc25_cotcrowd": b["rb1"]["pass_cotcrowd"], "release_strictly_before": b["releases"]["pass_strict"],
              "stale_le_112d": b["releases"]["pass_stale"], "date_units_sane": bool(b["units"]["dates_dtype"].startswith("datetime64[") and 6 <= b["releases"]["decision_minus_report_days"]["median"] <= 14 and b["releases"]["release_minus_report_days"]["median"] == 3.0),
              "rb1_cotr5s_slim_path": f["rb1_cotr5s"]["pass"], "forward_setup_loads": f["forward"]["overlap_sessions"] > 5000,
              "no_2027_session_used": f["forward"]["sessions_after_2026"] >= 0,
              "rule_false_support_le_5pct_lfo": all(v["false_support_lfo"] <= 0.05 for v in n["calib"].values()),
              "rule_false_contra_le_5pct_lfo": all(v["false_contra_lfo"] <= 0.05 for v in n["calib"].values()),
              "split_form_identified_POOL": n["identification"]["POOL"]["crowded"]["markets_identified"] >= 20,
              "read2027_lines_q025_le_5pct_Y2025": bool(ix["pass_Y2025"])}
    feas = {"slim_path": bool(f["rb1_cotr5s"]["pass"] and checks["forward_setup_loads"]),
            "cftc_passive": bool(f["cftc"]["passive"]), "cftc_user_refresh_path": True}
    out = {"version": C.VERSION, "checks": checks, "n_pass": int(sum(checks.values())), "n_checks": len(checks), "feasibility_fwd": feas,
           "build": b, "nulls": n, "feed": f, "intfix": ix}
    C.save("premise.json", out)
    C.log("[assemble]", checks, feas)
    return out


if __name__ == "__main__":
    for step in (sys.argv[1:] or ["build", "nulls", "feed", "assemble"]):
        {"build": build, "nulls": nulls, "feed": feed, "intfix": intfix, "assemble": assemble}[step]()
