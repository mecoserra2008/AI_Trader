"""TRCROWD run (frozen at the premise commit; executed only after the registration commit): MEC-FUT-TSCROWD's statistic, lines,
verdicts and arms, plus D-P3REV-DECOMP's crowded / uncrowded split of P3.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.trcrowd.run main arms

  * main: D = b_c - b_u per cell (POOL 2007-26H1 decisive, E07, P1, P2, P3, HO); lines = widest q05 / q975 (premise fix) over
    1,000 shifted-z, 1,000 random-flag and 1,000 planted (centred) worlds and 2,000 week-block and 2,000 market-block bootstrap
    draws (centred); llm_in_sample supports iff D_POOL < lo_POOL and D_P3 < 0; contradicts iff D_POOL > hi_POOL; clean_holdout
    supports iff D_HO < lo_HO, contradicts iff D_HO > hi_HO. Diagnostics (iid / market-clustered / Driscoll-Kraay t of each slope)
    are never a rule.
  * arms (reported, never a verdict): trend age < 60 / >= 60 days; the age x strength stratified D_cond; |z| >= 1.0 / 2.0; the
    52-week signal; per class; speculator z from one report type only (L156: disaggregated managed money / TFF leveraged funds;
    G_L156: legacy non-commercial). Arm lines: widest q05 / q975 over 300 shifted-z worlds and 1,000 centred week-block draws.
"""

from __future__ import annotations

import sys
import time

import numpy as np

from ai_trader.research.futhz import common as FH

from . import common as C

N_NULL = 1000
N_BOOT = 2000
N_ARM_SHIFT = 300
N_ARM_BOOT = 1000


def _setup(ztab=None, L: int = C.L_SIG):
    pre, M, SIG = FH.base()
    Pc = C.panel(pre, ztab, L=L)
    return Pc


def _families(X, Y, Zc, use, crowd, td, cells, rng, n_null=N_NULL, n_boot=N_BOOT, full=True, thr=C.THR, base=None) -> dict:
    R = {c: C.cell_rows(td, c) for c in cells}
    rate = crowd.sum(0) / np.maximum(use.sum(0), 1)
    W = len(td)
    nl = W - C.live_start(Y)
    fam = {c: {} for c in cells}
    sh = []
    for _ in range(n_null):
        Zs = C.shift_z(Zc, rng)
        us = C.usable_rows(Zs, X, Y) if base is None else C.usable_rows(Zs, X, Y) & base
        Xc, Xu = C.split(X, us, C.crowd_flags(Zs, X, thr))
        sh.append([C.d_stat(Xc, Xu, Y, R[c])[0] for c in cells])
    sh = np.array(sh)
    for j, c in enumerate(cells):
        fam[c]["shift"] = sh[:, j]
    if full:
        rd, pl = [], []
        for _ in range(n_null):
            Xc, Xu = C.split(X, use, C.random_flags(use, rate, rng))
            rd.append([C.d_stat(Xc, Xu, Y, R[c])[0] for c in cells])
        for s in rng.integers(C.MIN_SHIFT_W, nl - C.MIN_SHIFT_W, n_null):
            Yp = C.planted_Y(Y, X, crowd, int(s), 0.0)
            us = C.usable_rows(Zc, X, Yp)
            Xc, Xu = C.split(X, us, crowd)
            pl.append([C.d_stat(Xc, Xu, Yp, R[c])[0] for c in cells])
        rd, pl = np.array(rd), np.array(pl)
        for j, c in enumerate(cells):
            fam[c]["random"] = rd[:, j]
            fam[c]["planted"] = pl[:, j]
    Xc, Xu = C.split(X, use, crowd)
    for c in cells:
        fam[c]["wboot"] = C.week_boot_d(Xc, Xu, Y, R[c], n_boot, rng)
        if full:
            fam[c]["mboot"] = C.market_boot_d(Xc, Xu, Y, R[c], n_boot, rng)
    return fam


CENTRED = {"planted", "wboot", "mboot"}


def main() -> dict:
    t0 = time.time()
    Pc = _setup()
    X, Y, Zc, td = Pc["X"], Pc["Y"], Pc["Z"], Pc["tdates"]
    use = C.usable_rows(Zc, X, Y)
    crowd = C.crowd_flags(Zc, X, C.THR)
    Xc, Xu = C.split(X, use, crowd)
    D = C.d_cells(Xc, Xu, Y, td)
    rng = np.random.default_rng(C.SEED + 1)
    cells = ("POOL", "P3", "HO")
    fam = _families(X, Y, Zc, use, crowd, td, cells, rng)
    lines, p = {}, {}
    for c in cells:
        lo, hi, per = C.lines_rule(fam[c], CENTRED)
        lines[c] = {"lo": lo, "hi": hi, "per": per}
        p[c] = {"lower": C.tail_p(D[c]["D"], fam[c], CENTRED, "neg"), "upper": C.tail_p(D[c]["D"], fam[c], CENTRED, "pos")}
    v_is = C.rule(D["POOL"]["D"], D["P3"]["D"], (lines["POOL"]["lo"], lines["POOL"]["hi"]))
    v_ho = C.rule_ho(D["HO"]["D"], (lines["HO"]["lo"], lines["HO"]["hi"]))
    diag = {c: C.diag_t(Xc, Xu, Y, C.cell_rows(td, c)) for c in ("POOL", "P3")}
    # D-P3REV-DECOMP part 2: crowded vs uncrowded within P3 (raw signed continuation x * y, no FE; descriptive)
    dec = {}
    for c in ("POOL", "P3", "HO"):
        r = C.cell_rows(td, c)[:, None]
        xy = np.where(use & r, X * Y, np.nan)
        tot = np.nansum(xy)
        mc, mu = use & r & crowd, use & r & ~crowd
        dec[c] = {"mean_xy_crowded": float(np.nanmean(xy[mc])), "mean_xy_uncrowded": float(np.nanmean(xy[mu])),
                  "share_rows_crowded": float(mc.sum() / max((use & r).sum(), 1)),
                  "share_sum_xy_from_crowded": float(np.nansum(xy[mc]) / tot) if tot != 0 else float("nan"),
                  "b_all_cot27": FH.fe_b(np.where(use, X, np.nan), Y, C.cell_rows(td, c))}
    # interaction-form arm (common market FE; the 2027 read's statistic): D_int per cell with its own families
    rate = crowd.sum(0) / np.maximum(use.sum(0), 1)
    nl = len(td) - C.live_start(Y)
    icells = ("POOL", "P3", "HO")
    RI = {c: C.cell_rows(td, c) for c in icells}
    fi = {"shift": [], "random": [], "planted": []}
    for _ in range(300):
        Zs = C.shift_z(Zc, rng)
        fi["shift"].append([C.d_int(X, Y, C.usable_rows(Zs, X, Y), C.crowd_flags(Zs, X, C.THR), RI[c]) for c in icells])
        rf = C.random_flags(use, rate, rng)
        fi["random"].append([C.d_int(X, Y, use, rf, RI[c]) for c in icells])
    for s in rng.integers(C.MIN_SHIFT_W, nl - C.MIN_SHIFT_W, 300):
        Yp = C.planted_Y(Y, X, crowd, int(s), 0.0)
        us = C.usable_rows(Zc, X, Yp)
        fi["planted"].append([C.d_int(X, Yp, us, crowd, RI[c]) for c in icells])
    dint = {}
    for j, c in enumerate(icells):
        fc = {k: np.array(v)[:, j] for k, v in fi.items()}
        fc["wboot"] = C.week_boot_dint(X, Y, use, crowd, RI[c], 1000, rng)
        fc["mboot"] = C.market_boot_dint(X, Y, use, crowd, RI[c], 1000, rng)
        lo, hi, _ = C.lines_rule(fc, CENTRED, q_lo=0.05 if c != "HO" else 0.025)
        d = C.d_int(X, Y, use, crowd, RI[c])
        dint[c] = {"D_int": d, "lo": lo, "hi": hi, "below_lo": bool(d < lo), "above_hi": bool(d > hi),
                   "p_lower": C.tail_p(d, fc, CENTRED, "neg")}
    fam_l = C.ledger_family(C.FAM_M)
    res = {"version": C.VERSION, "D": D, "lines": lines, "p": p, "verdicts": {"llm_in_sample": v_is, "clean_holdout": v_ho},
           "diag": diag, "p3rev_split": dec, "interaction_arm": dint, "ledger_family": fam_l, "registry_family": C.FAM_M,
           "n_trials": {"family": C.n_trials(fam_l), "programme_ids": 1},
           "family_medians": {c: {k: float(np.nanmedian(v)) for k, v in fam[c].items()} for c in cells},
           "elapsed_s": round(time.time() - t0, 1)}
    C.save("res_main.json", res)
    C.log("[main]", {c: round(D[c]["D"], 4) for c in D}, {c: (round(lines[c]["lo"], 4), round(lines[c]["hi"], 4)) for c in cells}, v_is, v_ho)
    return res


def _arm_d(X, Y, Zc, use, crowd, td, rng, cells=("POOL", "P3"), thr=C.THR) -> dict:
    Xc, Xu = C.split(X, use, crowd)
    D = {c: C.d_stat(Xc, Xu, Y, C.cell_rows(td, c)) for c in cells}
    fam = _families(X, Y, Zc, use, crowd, td, ("POOL",), rng, n_null=N_ARM_SHIFT, n_boot=N_ARM_BOOT, full=False, thr=thr, base=use)
    lo, hi, _ = C.lines_rule(fam["POOL"], CENTRED)
    return {c: {"D": D[c][0], "b_c": D[c][1], "b_u": D[c][2], "n_c": int((np.isfinite(Xc) & C.cell_rows(td, c)[:, None]).sum())} for c in cells} | {
        "lines_POOL": [lo, hi], "below_lo": bool(D["POOL"][0] < lo), "above_hi": bool(D["POOL"][0] > hi)}


def arms() -> dict:
    t0 = time.time()
    rng = np.random.default_rng(C.SEED + 2)
    Pc = _setup()
    X, Y, Zc, td, age, lvl = Pc["X"], Pc["Y"], Pc["Z"], Pc["tdates"], Pc["age"], Pc["lvl"]
    use = C.usable_rows(Zc, X, Y)
    crowd = C.crowd_flags(Zc, X, C.THR)
    out = {}
    young = np.where(np.isfinite(age), age < C.YOUNG_DAYS, False)
    out["age_young_lt60d"] = _arm_d(X, Y, Zc, use & young, crowd, td, rng)
    out["age_old_ge60d"] = _arm_d(X, Y, Zc, use & ~young & np.isfinite(age), crowd, td, rng)
    rp = C.cell_rows(td, "POOL")
    cuts = C.tercile_cuts(lvl, use, rp)
    dc = {c: C.d_cond(X, Y, use, crowd, age, lvl, C.cell_rows(td, c), cuts) for c in ("POOL", "P3")}
    # D_cond's null: shifted-z worlds and the week bootstrap of D_cond
    sh = []
    for _ in range(N_ARM_SHIFT):
        Zs = C.shift_z(Zc, rng)
        us = C.usable_rows(Zs, X, Y)
        sh.append(C.d_cond(X, Y, us, C.crowd_flags(Zs, X, C.THR), age, lvl, rp, cuts)["D_cond"])
    bt = C.week_boot_dcond(X, Y, use, crowd, age, lvl, rp, cuts, N_ARM_BOOT, rng)
    lo, hi, _ = C.lines_rule({"shift": sh, "wboot": bt}, {"wboot"})
    out["D_cond"] = {"cuts_abs_level": cuts, "POOL": dc["POOL"], "P3": dc["P3"], "lines_POOL": [lo, hi],
                     "below_lo": bool(dc["POOL"]["D_cond"] < lo), "above_hi": bool(dc["POOL"]["D_cond"] > hi)}
    for thr in (1.0, 2.0):
        out[f"thr_{thr}"] = _arm_d(X, Y, Zc, use, C.crowd_flags(Zc, X, thr), td, rng, thr=thr)
    for cl in sorted(set(Pc["cls"])):
        m = (Pc["cls"] == cl)[None, :]
        out[f"class_{cl}"] = _arm_d(X, Y, Zc, use & m, crowd, td, rng)
    for col in ("L156", "G_L156"):
        zt = C.cot_ztab(col)
        Zv = C.usable_z(zt, Pc["names"], Pc["dates"])
        uv = C.usable_rows(Zv, X, Y)
        out[f"z_{col}"] = _arm_d(X, Y, Zv, uv, C.crowd_flags(Zv, X, C.THR), td, rng) | {"usable_POOL": int((uv & rp[:, None]).sum())}
    del Pc
    P52 = _setup(L=52)
    X2, Y2, Z2, td2 = P52["X"], P52["Y"], P52["Z"], P52["tdates"]
    u2 = C.usable_rows(Z2, X2, Y2)
    out["signal_52w"] = _arm_d(X2, Y2, Z2, u2, C.crowd_flags(Z2, X2, C.THR), td2, rng)
    out["elapsed_s"] = round(time.time() - t0, 1)
    C.save("res_arms.json", out)
    C.log("[arms]", {k: (round(v["POOL"]["D"], 4) if isinstance(v, dict) and "POOL" in v and "D" in v["POOL"] else v.get("POOL", {}).get("D_cond") if isinstance(v, dict) else v)
                     for k, v in out.items()})
    return out


if __name__ == "__main__":
    for step in (sys.argv[1:] or ["main", "arms"]):
        {"main": main, "arms": arms}[step]()
