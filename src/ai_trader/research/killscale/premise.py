"""KILLSCALE / RISKDEC premise D-KILLSCALE-P (charter v4 PS-1 / PS-1(d) / RB-1 / IP-1; committed alone before the registration).
Reproductions, counts, null simulations and power only: no hold-time correlation by era, no per-quarter variance of R, no
studentized or re-calibrated SPRT operating characteristic, no calendar-unit kill rate, no margin-rule blocking share, no basket
move and no MM leverage is computed on real outcomes here.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 \\
        --name killscale -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.killscale.premise [a b c d e assemble]

a  RB-1: KILLMON's pooled SPRT c 249.53 / 206.36 R (all 1,000 m = +0.10 paths' max(-S) equal seq_summary.npz) and KILLFUT's
   D-SPRT-XREG era c 160.4 / 315.3 and 128.8 / 251.6 R rebuilt exactly with killfut.sprt.sequences; seqs.sequences_ext gives the
   same max(-S) on all 1,000 pooled m = +0.10 paths; D-KILL-FUT's calibration (h 38.3, c 27.8, b 1.00) rebuilt exactly with
   killfut.fut; D-ER-GATE-NET's 12 arm cells rebuilt exactly; D-MM-LIQ's 116 / 144 pairs rebuilt with liqall.liq; D-KILL-1R's
   pooled corr(R, hold) 0.65 / 0.62 (deskfix9 diag_order) rebuilt; er_fund's R equals trend_sleeves.net_r on every trade.
b  counts: MEC-HOLDR-XR trades and weeks per spec x era; OSA-RSD-ROLL trades per quarter and forecast sample sizes; KILLMON
   trades per SPRT era; D-XMARGIN-STRESS hours with open trades and with 3 same-direction trades per spec x era; MM pairs.
c  PS-1(d) nulls: OSA-RSD-ROLL's L on the real trade timings with iid normal / Student-t(3) R at a known constant variance (the
   small-sample and Jensen bias of a log variance ratio), at a piecewise-constant yearly variance and at a linearly drifting
   variance (the trailing window's lag bias); MEC-HOLDR-XR's interval on within-cell permutations (rho 0, lb90 coverage); a
   studentized SPRT on a known-scale null with two eras of different rate and per-trade sd (b transfers, a fixed c does not).
d  IP-1 power: MEC-HOLDR-XR at true Spearman 0.45 / 0.55 / 0.62 (Gaussian copula on each cell's n and weeks); OSA-RSD-ROLL in a
   world whose per-trade sd follows KILLFUT's published era sds (3.27 / 3.70 -> 4.48 / 4.25) with the real R marginal, and at a
   constant variance.
e  pins: sha256 of every registered function (osa, seqs, stud, rollc, cryday, riskdec, later) and the constants.
"""

from __future__ import annotations

import json
import math
import sys
import time
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C
from . import osa as O

W_NULL = 200
B_NULL = 300
N_SIM_NULL = 300
W_POW_MEC = 150
W_POW_OSA = 200


def _seed(k) -> list:
    return [C.SEED, 7000, *([k] if isinstance(k, int) else k)]


def _part(name: str) -> dict:
    p = C.OUT / f"premise_{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


# ============================================================================ a. RB-1
def part_a() -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.deskfix9 import kill as K
    from ai_trader.research.killfut import common as KFC
    from ai_trader.research.killfut import fut as KF
    from ai_trader.research.killfut import sprt as KFS
    from ai_trader.research.killmon import cohort as KC

    from . import riskdec as RD
    from . import seqs as Q

    res, checks = {}, {}
    z = np.load(C.R / "killmon" / "seq_summary.npz")
    km = C.load_json(C.R / "killmon" / "D-KILL-COHORT_SEQ.json")["seq"]
    xreg = C.load_json(C.R / "killfut" / "D-SPRT-XREG.json")["sleeves"]
    for si, sleeve in enumerate(KC.SLEEVES):
        trades, offs, vals = Q.sleeve_inputs(sleeve)
        S = K.DaySampler(trades, TS.MIN_BLOCK_DAYS)
        t0 = time.time()
        mx, _am, _hz, short = KFS.sequences(S, offs, vals, 0.10, K.B_SEQ, [K.SEED, 0])
        ref = z[f"{sleeve}|m_+0.10|max_negS"].astype(np.float32)
        c = float(np.quantile(mx.astype(np.float64), 0.9))
        res[f"pooled_{sleeve}"] = {"max_abs_diff": float(np.max(np.abs(mx - ref))), "c": c, "c_ref": km[sleeve]["sprt_c"]}
        checks[f"a.pooled_c_{sleeve}_exact"] = bool(np.array_equal(mx, ref) and abs(c - km[sleeve]["sprt_c"]) < 1e-6)
        # killscale.seqs on the same 1,000 draws (the RNG stream depends on the batch size, so the full batch is rebuilt; only
        # max(-S) is kept: the studentized statistics of these paths are neither stored nor printed here)
        rows, _ = Q.sequences_ext(S, offs, vals, 0.10, K.B_SEQ, [K.SEED, 0])
        ext = np.array([r["max_negS"] for r in rows], np.float32)
        del rows
        checks[f"a.seqs_ext_1000_{sleeve}_equal"] = bool(np.array_equal(ext, ref))
        C.log(f"[a] pooled {sleeve}: c {c:.4f} vs {km[sleeve]['sprt_c']:.4f} ({time.time() - t0:.0f}s)")
        for ei, (era, (lo, hi)) in enumerate(KFS.ERAS.items()):
            Se, o2, v2, _sub = KFS.era_sampler(trades, offs, vals, lo, hi)
            mx, _am, _hz, short = KFS.sequences(Se, o2, v2, 0.10, KFS.B_ERA, [KFC.SEED + 500, si, ei, 0])
            ce = float(np.quantile(mx.astype(np.float64), 0.9))
            cref = xreg[sleeve]["c_own"][era]
            res[f"era_{era[0]}_{sleeve}"] = {"c": ce, "c_ref": cref, "trades": len(_sub), "rate": Se.rate, "short": short}
            checks[f"a.era_{era[0]}_c_{sleeve}_exact"] = bool(abs(ce - cref) < 1e-9)
            C.log(f"[a] era {era[0]} {sleeve}: c {ce:.4f} vs {cref:.4f}")
    # D-KILL-FUT calibration
    ref = C.load_json(C.R / "killfut" / "D-KILL-FUT.json")["calibration"]
    I = KF.fut_inputs()
    u = I["u"].to_numpy()
    ppy = len(u) / ((I["u"].index[-1] - I["u"].index[0]).days / 365.25)
    zf, _, _ = KF.standardise(u)
    t_cal = int(round(KF.FUT_CAL_YEARS * ppy))
    looks = [int(round(k * ppy)) for k in range(1, KF.FUT_T_YEARS + 1)]
    cal = KF.calibrate(zf, ppy, 0.47, -0.30, t_cal, looks, KF.SEED_CAL)
    res["kill_fut_calibration"] = {k: (cal[k], ref[k]) for k in ("h", "c", "b")}
    checks["a.kill_fut_calibration_exact"] = all(cal[k] == ref[k] for k in ("h", "c", "b"))
    C.log(f"[a] D-KILL-FUT calibration {res['kill_fut_calibration']}")
    # D-ER-GATE-NET arms and D-MM-LIQ pairs
    g = RD.rb_gate()
    res["er_gate_net"] = g
    checks["a.er_gate_net_12_cells_exact"] = bool(g["ok"])
    mmq = RD.rb_mmliq()
    mmq.pop("table")
    res["mm_liq"] = mmq
    checks["a.mm_liq_116_of_144"] = bool(mmq["ok"])
    # D-KILL-1R pooled corr(R, hold) (diag_order.json) and er_fund's R definition
    dg = C.load_json(C.R / "deskfix9" / "diag_order.json")
    d = KC.er_frame()
    fs = int(TS.FORWARD_START.timestamp() * 1000)
    cor = {}
    for sleeve in KC.SLEEVES:
        tr = K.sleeve_trades(d, sleeve, fs)
        r = np.array([t["R"] for t in tr])
        h = np.array([t["hold_days"] for t in tr])
        cor[sleeve] = {"corr": float(np.corrcoef(r, h)[0, 1]), "ref": dg[sleeve]["corr_R_hold"]}
    res["dkill1r_corr_R_hold"] = cor
    checks["a.dkill1r_corr_exact"] = all(abs(v["corr"] - v["ref"]) < 1e-12 for v in cor.values())
    ef = C.er_fund()
    nr = np.array([TS.net_r(int(s), float(e), float(st), float(x)) for s, e, st, x in ef.select("side", "entry", "stop", "exit").iter_rows()])
    res["er_fund_R_vs_net_r_max_abs_diff"] = float(np.max(np.abs(nr - ef["R"].to_numpy())))
    checks["a.er_fund_R_is_net_r"] = res["er_fund_R_vs_net_r_max_abs_diff"] < 1e-9
    out = {"res": res, "checks": checks}
    C.save("premise_a.json", out)
    return out


# ============================================================================ b. counts (no outcome)
def part_b() -> dict:
    from ai_trader.research.killmon import cohort as KC

    from . import riskdec as RD

    ef = C.er_fund()
    res = {"holdr": {}, "rsd": {}, "stress_hours": {}}
    for sp in ("A", "B"):
        x = ef.filter(pl.col("spec") == sp)
        t = x["entry_ms"].to_numpy()
        for era, (lo, hi) in C.ERAS_HOLD.items():
            m = O.era_mask(t, lo, hi)
            res["holdr"][f"{sp}|{era}"] = {"trades": int(m.sum()), "weeks": int(len(np.unique(x["week"].to_numpy()[m])))}
        ent, ext = x["entry_ms"].to_numpy(), x["exit_ms"].to_numpy()
        rows = []
        for q0 in O.quarter_starts():
            a, b = C.ms(q0), C.ms(O._next_q(q0))
            rows.append({"q": q0.date().isoformat(), "n": int(((ent >= a) & (ent < b)).sum()),
                         "n_f": int(((ent >= a - 365 * C.DAY_MS) & (ent < a) & (ext < a)).sum()), "n_e": int((ext < a).sum()),
                         "open_at_q_excluded_from_f": int(((ent >= a - 365 * C.DAY_MS) & (ent < a) & (ext >= a)).sum())})
        res["rsd"][sp] = rows
        hours = np.arange(C.ms(RD.STRESS_START), C.ms(RD.STRESS_END), C.H1_MS, dtype=np.int64)
        bk = RD.baskets(x, hours, 3)
        era = RD.era_of(hours)
        nb = np.array([len(b) for b in bk])
        res["stress_hours"][sp] = {e: {"hours": int((era == e).sum()), "with_open": int(((era == e) & (nb > 0)).sum()),
                                       "with_3_same_dir": int(((era == e) & (nb >= 3)).sum())} for e in RD.ERAS_GATE if e != "2020"}
    xreg = C.load_json(C.R / "killfut" / "D-SPRT-XREG.json")["sleeves"]
    res["sprt_eras"] = {s: {e: {k: v[k] for k in ("trades", "days", "rate_per_day")} for e, v in xreg[s]["eras"].items()} for s in KC.SLEEVES}
    out = {"res": res, "checks": {"b.counts_done": True,
                                  "b.holdr_min_cell_ge_150": min(v["trades"] for v in res["holdr"].values()) >= 150,
                                  "b.rsd_IS_quarters_ge_10_trades": all(r["n"] >= O.MIN_Q_TRADES for sp in res["rsd"] for r in res["rsd"][sp] if r["q"] < "2026-07-01")}}
    C.save("premise_b.json", out)
    return out


# ============================================================================ c. PS-1(d) null simulations
def _timings() -> dict:
    ef = C.er_fund()
    return {sp: (a, b, r) for sp, (a, b, r) in O.rsd_data(ef).items()}


def sd_path(ent: np.ndarray, kind: str, sp: str) -> np.ndarray:
    """Known per-trade sd at entry time for the null / power worlds."""
    yrs = 1970 + ent / (365.2425 * C.DAY_MS)
    if kind == "const":
        return np.full(len(ent), 4.0)
    if kind == "yearly":
        tab = {2020: 3.0, 2021: 3.2, 2022: 3.4, 2023: 3.8, 2024: 4.3, 2025: 4.5, 2026: 4.3}
        return np.array([tab.get(int(y), 4.3) for y in np.floor(yrs)])
    if kind == "linear":
        return np.interp(yrs, [2020.5, 2026.5], [3.3, 4.5])
    if kind == "break_ho":                           # constant sd 4 to 2026-06-30, then x1.5 (power of the holdout rule to contradict)
        return np.where(yrs >= 2026.5, 6.0, 4.0)
    if kind == "killfut_eras":                       # KILLFUT's published era sds, linear between the era midpoints
        a, b = {"A": (3.27, 4.48), "B": (3.70, 4.25)}[sp]
        return np.interp(yrs, [2021.87, 2024.99], [a, b])
    raise ValueError(kind)


def osa_world(tm: dict, kind: str, dist: str, rng, real_r: dict | None = None) -> dict:
    out = {}
    for sp, (ent, ext, _r) in tm.items():
        sd = sd_path(ent, kind, sp)
        if dist == "normal":
            e = rng.standard_normal(len(ent))
        elif dist == "t3":
            e = rng.standard_t(3, len(ent)) / math.sqrt(3.0)
        else:                                       # the real R marginal, shuffled and standardised (power worlds)
            rr = real_r[sp]
            e = rng.permutation((rr - rr.mean()) / rr.std(ddof=1))
        out[sp] = (ent, ext, e * sd)
    return out


def osa_null(tm: dict, kind: str, dist: str, n: int, seed, real_r: dict | None = None) -> dict:
    rng = np.random.default_rng(seed)
    L = {}
    inside, outside, cover0 = {}, {}, {}
    ver = {"llm_in_sample": [], "clean_holdout": [], "clean_holdout_ideation_band_rule_reported": []}
    hs = {}
    for w in range(n):
        res = O.rsd_from_arrays(osa_world(tm, kind, dist, rng, real_r), B=B_NULL, seed_base=900 + w, n_sim=N_SIM_NULL)
        for sp, c in res["ho_sim"].items():
            hs.setdefault(sp, []).append((c["L"], c["consistent"], c["contradicts"], c["in_band"], c["null_range95"][1] - c["null_range95"][0]))
        for k, c in res["cells"].items():
            if c["L"] is None:
                continue
            L.setdefault(k, []).append(c["L"])
            inside.setdefault(k, []).append(c["inside"])
            outside.setdefault(k, []).append(c["outside"])
            cover0.setdefault(k, []).append(c["ci90"][0] < 0 < c["ci90"][1])
        for kk in ver:
            ver[kk].append(res["verdict"][kk])
    return {"worlds": n, "cells": {k: {"mean_L": float(np.mean(v)), "sd_L": float(np.std(v, ddof=1)), "P_inside": float(np.mean(inside[k])),
                                       "P_outside": float(np.mean(outside[k])), "P_ci_covers_0": float(np.mean(cover0[k]))} for k, v in L.items()},
            "verdicts": {kk: {x: float(np.mean([y == x for y in v])) for x in ("supports", "inconclusive", "contradicts")} for kk, v in ver.items()},
            "ho_sim": {sp: {"P_consistent": float(np.mean([v[1] for v in vv])), "P_contradicts": float(np.mean([v[2] for v in vv])),
                            "P_in_band": float(np.mean([v[3] for v in vv])), "median_range_width": float(np.median([v[4] for v in vv]))} for sp, vv in hs.items()}}


def stud_null(rate: float, sd: float, m: float, n_paths: int, rng, k: int = 1000) -> dict:
    """Known-scale null: Poisson(rate) trades per day, R ~ N(m, sd), closed at entry; S(d) = sum (R + 0.05); weekly scale from the
    path's own trades (expanding, >= 50; deff over day clusters, floored at 1); Z = S / (s sqrt(N deff)). Returns max(-S), min Z."""
    nd = int(math.ceil(1.4 * k / rate)) + 30
    mxS, mnZ = np.empty(n_paths), np.empty(n_paths)
    for p in range(n_paths):
        cnt = rng.poisson(rate, nd)
        cs = np.cumsum(cnt)
        last = int(np.searchsorted(cs, k))
        cnt = cnt[: last + 1].copy()
        cnt[-1] -= cs[last] - k if cs[last] > k else 0
        r = rng.normal(m, sd, int(cnt.sum()))
        day = np.repeat(np.arange(len(cnt)), cnt)
        G = np.bincount(day, weights=r, minlength=len(cnt))
        Qd = np.bincount(day, weights=r * r, minlength=len(cnt))
        N, SR, SQ = np.cumsum(cnt), np.cumsum(G), np.cumsum(Qd)
        SG2, SNG, SN2 = np.cumsum(G * G), np.cumsum(cnt * G), np.cumsum(cnt * cnt.astype(float))
        S = SR + 0.05 * N
        mxS[p] = float(np.max(-S))
        d = np.arange(len(cnt))
        u = (d + 1) // 7 * 7 - 1                                # last update index (day ends 7, 14, ...) at or before d
        ok = u >= 0
        uu = np.where(ok, u, 0)
        Nu = N[uu]
        rb = SR[uu] / np.maximum(Nu, 1)
        ss = SQ[uu] - Nu * rb * rb
        s = np.sqrt(np.maximum(ss, 1e-300) / np.maximum(Nu - 1, 1))
        de = np.maximum(1.0, (SG2[uu] - 2 * rb * SNG[uu] + rb * rb * SN2[uu]) / np.maximum(ss, 1e-300))
        valid = ok & (Nu >= 50) & (N > 0)
        Z = np.where(valid, S / (s * np.sqrt(np.maximum(N, 1) * de)), np.inf)
        mnZ[p] = float(Z.min())
    return {"max_negS": mxS, "min_Z": mnZ}


def part_c() -> dict:
    res, checks = {"osa": {}, "holdr": {}, "stud": {}}, {}
    tm = _timings()
    for k, (kind, dist) in enumerate((("const", "normal"), ("const", "t3"), ("yearly", "normal"), ("linear", "normal"))):
        t0 = time.time()
        res["osa"][f"{kind}|{dist}"] = osa_null(tm, kind, dist, W_NULL, _seed([1, k]))
        C.log(f"[c] osa null {kind}|{dist}: " + ", ".join(f"{c}: {v['mean_L']:+.3f}" for c, v in res["osa"][f"{kind}|{dist}"]["cells"].items())
              + f" ({time.time() - t0:.0f}s)")
    cn = res["osa"]["const|normal"]["cells"]
    checks["c.osa_const_normal_bias_small"] = all(abs(v["mean_L"]) < 0.05 for v in cn.values())
    checks["c.osa_const_normal_ci_covers_0_ge_0.80"] = all(v["P_ci_covers_0"] >= 0.80 for v in cn.values())
    # MEC-HOLDR-XR: permutation null on the real cells (rho 0)
    ef = C.er_fund()
    rng = np.random.default_rng(_seed(2))
    for sp in ("A", "B"):
        x = ef.filter(pl.col("spec") == sp)
        t = x["entry_ms"].to_numpy()
        for era, (lo, hi) in C.ERAS_HOLD.items():
            m = O.era_mask(t, lo, hi)
            h, r, wk = x["hold_h"].to_numpy()[m].astype(float), x["R"].to_numpy()[m].astype(float), x["week"].to_numpy()[m]
            rr, lb, cov = [], [], []
            for w in range(60):
                rp = rng.permutation(r)
                cnull = O.holdr_cell(h, rp, wk, _seed([3, w]), 200)
                rr.append(cnull["rho"])
                lb.append(cnull["lb90"])
                cov.append(cnull["ci90"][0] < 0 < cnull["ci90"][1])
            res["holdr"][f"{sp}|{era}"] = {"mean_rho": float(np.mean(rr)), "P_lb90_gt_0": float(np.mean(np.array(lb) > 0)), "P_lb90_gt_0.30": float(np.mean(np.array(lb) > 0.30)),
                                           "P_ci90_covers_0": float(np.mean(cov))}
    checks["c.holdr_null_never_passes"] = all(v["P_lb90_gt_0.30"] == 0.0 for v in res["holdr"].values())
    checks["c.holdr_null_lb90_gt0_le_0.20"] = all(v["P_lb90_gt_0"] <= 0.20 for v in res["holdr"].values())
    # studentized SPRT on a known-scale null: era 1 (rate 0.66, sd 3.27) vs era 2 (rate 1.16, sd 4.48), KILLFUT's era A / B values
    rng = np.random.default_rng(_seed(4))
    E = {"e1": (0.66, 3.27), "e2": (1.16, 4.48)}
    sims = {(e, m): stud_null(rt, sd, m, 1500, rng) for e, (rt, sd) in E.items() for m in (0.10, -0.30)}
    b = {e: float(-np.quantile(sims[(e, 0.10)]["min_Z"], 0.10)) for e in E}
    c = {e: float(np.quantile(sims[(e, 0.10)]["max_negS"], 0.90)) for e in E}
    cells = {}
    for cal in E:
        for rd in E:
            cells[f"{cal}->{rd}"] = {"b": b[cal], "c": c[cal],
                                     "Z_false_kill": float(np.mean(sims[(rd, 0.10)]["min_Z"] <= -b[cal])), "Z_power_-0.30": float(np.mean(sims[(rd, -0.30)]["min_Z"] <= -b[cal])),
                                     "fixed_c_false_kill": float(np.mean(sims[(rd, 0.10)]["max_negS"] >= c[cal])),
                                     "fixed_c_power_-0.30": float(np.mean(sims[(rd, -0.30)]["max_negS"] >= c[cal]))}
    res["stud"] = {"eras": E, "b": b, "c": c, "c_ratio_e1_over_e2": c["e1"] / c["e2"], "cells": cells, "paths": 1500}
    checks["c.stud_known_scale_b_transfers"] = all(abs(cells[f"{a}->{bb}"]["Z_false_kill"] - 0.10) < 0.035 for a in E for bb in E)
    checks["c.stud_fixed_c_does_not_transfer"] = cells["e1->e2"]["fixed_c_false_kill"] > 0.20
    C.log(f"[c] stud null: {cells}")
    out = {"res": res, "checks": checks}
    C.save("premise_c.json", out)
    return out


# ============================================================================ d. IP-1 power
def mec_power_cell(n_weeks: np.ndarray, h_real: np.ndarray, rho_s: float, n_sim: int, seed) -> float:
    rng = np.random.default_rng(seed)
    rho_p = 2 * math.sin(math.pi * rho_s / 6)
    n = len(n_weeks)
    hs = np.sort(h_real)
    ok = 0
    for s in range(n_sim):
        z1 = rng.standard_normal(n)
        z2 = rho_p * z1 + math.sqrt(1 - rho_p**2) * rng.standard_normal(n)
        h = hs[np.argsort(np.argsort(z1))]
        c = O.holdr_cell(h, z2, n_weeks, [*seed, s], 250)
        ok += c["passes"]
    return ok / n_sim


def part_d() -> dict:
    res, checks = {"holdr": {}, "rsd": {}}, {}
    ef = C.er_fund()
    for rho in (0.45, 0.55, 0.62):
        cells = {}
        for si, sp in enumerate(("A", "B")):
            x = ef.filter(pl.col("spec") == sp)
            t = x["entry_ms"].to_numpy()
            for ei, (era, (lo, hi)) in enumerate(C.ERAS_HOLD.items()):
                m = O.era_mask(t, lo, hi)
                cells[f"{sp}|{era}"] = mec_power_cell(x["week"].to_numpy()[m], x["hold_h"].to_numpy()[m].astype(float), rho, W_POW_MEC, _seed([5, int(rho * 100), si, ei]))
        is_p = float(np.prod([v for k, v in cells.items() if not k.endswith("|HO")]))
        ho_p = float(np.prod([v for k, v in cells.items() if k.endswith("|HO")]))
        res["holdr"][f"rho_{rho:.2f}"] = {"cells": cells, "P_IS_row_supports": is_p, "P_HO_row_supports": ho_p}
        C.log(f"[d] holdr power rho {rho}: IS {is_p:.3f} HO {ho_p:.3f} {cells}")
    tm = _timings()
    real_r = {sp: v[2] for sp, v in tm.items()}
    for k, kind in enumerate(("killfut_eras", "const", "break_ho")):
        t0 = time.time()
        r = osa_null(tm, kind, "real", W_POW_OSA, _seed([6, k]), real_r)
        res["rsd"][kind] = r
        C.log(f"[d] rsd power {kind}: {r['verdicts']} ({time.time() - t0:.0f}s)")
    res["stated"] = {"MEC-HOLDR-XR": {"at_rho_0.62": res["holdr"]["rho_0.62"]["P_IS_row_supports"], "at_rho_0.55": res["holdr"]["rho_0.55"]["P_IS_row_supports"],
                                      "HO_at_0.62": res["holdr"]["rho_0.62"]["P_HO_row_supports"], "HO_at_0.55": res["holdr"]["rho_0.55"]["P_HO_row_supports"]},
                     "OSA-RSD-ROLL": {"IS_supports_killfut_eras_world": res["rsd"]["killfut_eras"]["verdicts"]["llm_in_sample"]["supports"],
                                      "HO_supports_killfut_eras_world": res["rsd"]["killfut_eras"]["verdicts"]["clean_holdout"]["supports"],
                                      "IS_supports_const_world": res["rsd"]["const"]["verdicts"]["llm_in_sample"]["supports"],
                                      "HO_supports_const_world": res["rsd"]["const"]["verdicts"]["clean_holdout"]["supports"],
                                      "HO_contradicts_const_world": res["rsd"]["const"]["verdicts"]["clean_holdout"]["contradicts"],
                                      "HO_contradicts_break_x1.5_world": res["rsd"]["break_ho"]["verdicts"]["clean_holdout"]["contradicts"],
                                      "IS_contradicts_const_world": res["rsd"]["const"]["verdicts"]["llm_in_sample"]["contradicts"]}}
    res["later_read_needed"] = {"OSA-RSD-ROLL": res["stated"]["OSA-RSD-ROLL"]["HO_supports_killfut_eras_world"] < 0.5,
                                "MEC-HOLDR-XR": res["stated"]["MEC-HOLDR-XR"]["HO_at_0.55"] < 0.5}
    checks["d.power_done"] = True
    out = {"res": res, "checks": checks}
    C.save("premise_d.json", out)
    return out


# ============================================================================ e. pins
def pin_map() -> dict:
    from . import cryday, riskdec, rollc, seqs, stud

    fns = {"osa.holdr_cell": O.holdr_cell, "osa.holdr": O.holdr, "osa.holdr_verdict": O.holdr_verdict, "osa.week_boot_rho": O.week_boot_rho,
           "osa._rank_corr_fast": O._rank_corr_fast, "osa.spearman": O.spearman, "osa.quarter_table": O.quarter_table, "osa.era_L": O.era_L,
           "osa.boot_L": O.boot_L, "osa.rsd_cell": O.rsd_cell, "osa.msle": O.msle, "osa.rsd_from_arrays": O.rsd_from_arrays, "osa.deff": O.deff,
           "seqs.path_stats": seqs.path_stats, "seqs.sequences_ext": seqs.sequences_ext, "seqs._scale": seqs._scale, "seqs.window_sampler": seqs.window_sampler,
           "stud.run_sleeve": stud.run_sleeve, "stud.summarise": stud.summarise, "rollc.run_sleeve": rollc.run_sleeve, "rollc.summarise": rollc.summarise,
           "cryday.daily_unit": cryday.daily_unit, "cryday.s_map": cryday.s_map, "cryday.run": cryday.run,
           "riskdec.gate_inputs": riskdec.gate_inputs, "riskdec.sleeve_lb80": riskdec.sleeve_lb80, "riskdec.d_priornet_margin": riskdec.d_priornet_margin,
           "riskdec.baskets": riskdec.baskets, "riskdec.pos_moves": riskdec.pos_moves, "riskdec.d_xmargin_stress": riskdec.d_xmargin_stress,
           "riskdec.d_mmlev_set": riskdec.d_mmlev_set}
    out = {k: C.src_sha(f) for k, f in fns.items()}
    out["constants"] = C.src_sha(C)
    return out


def assemble() -> dict:
    from . import later as LT

    parts = {k: _part(k) for k in ("a", "b", "c", "d")}
    checks = {}
    for p in parts.values():
        checks.update(p.get("checks", {}))
    out = {"id": "D-KILLSCALE-P", "checks": checks, "n_checks": len(checks), "n_pass": sum(bool(v) for v in checks.values()),
           "all_pass": all(bool(v) for v in checks.values()), "parts": {k: v.get("res") for k, v in parts.items()},
           "pins": pin_map(), "pins_later": LT.pin_map(), "er_fund_sha256": C.sha_file(C.ER_FUND)}
    C.save("D-KILLSCALE-P.json", out)
    C.log(f"[premise] {out['n_pass']} / {out['n_checks']} checks pass; failing: {[k for k, v in checks.items() if not v]}")
    return out


if __name__ == "__main__":
    for a in sys.argv[1:]:
        {"a": part_a, "b": part_b, "c": part_c, "d": part_d, "assemble": assemble}[a]()
