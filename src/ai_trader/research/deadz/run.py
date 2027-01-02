"""DEADZ run (frozen at the premise commit; executed only after registration).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.deadz.run

PH-V11-DEADZ-0509: M = mean of sign(S) x (z - mu) over V11SIG's PRE-cell market-weeks (2005-09) with 0 < |S| < 5, mu = the
  market's trailing 260-week mean target (>= 52 finite; V11SIG's drift arm verbatim), on the frozen panel (sha256 checked against
  premise.json). Lines: lo = the widest q025 (premise fix) and hi = the widest q95 over the premise's fixed families (shifted-
  signal, common-shift on live weeks, forecast-shuffle, sign-randomised, planted-linear; raw and centred; 1,000 worlds each) and two
  run-time centred families (the cell's stationary week-block bootstrap, mean block 13 weeks, all markets jointly; the market
  bootstrap), 2,000 draws each. Supports iff M < 0 and M < lo; contradicts iff M > hi; inconclusive otherwise. Decisive p = the
  largest one-sided lower tail over families.
Arms (no verdict weight): M on the raw (not demeaned) z, with lines from 300 common-shift and 300 sign worlds of the raw target;
  per-unit responses and levels of all four bins (raw and demeaned) and D = r_[15,20] - r_[5,10); per class (the class split,
  VAR 11); per year and leave-one-year-out; the overlay on 2005-09 (common.overlay_window: V11 with |SIGNAL| < 5 set to 0 vs V11,
  weekly net Sharpe difference vs 100 risk-matched random-flatten engine runs + 2,000 paired week-bootstrap draws, q025 / q975,
  with the plain random-flatten arm; turnover and gross risk).
"""

from __future__ import annotations

import time

import numpy as np

from ai_trader.research.v11sig import common as V

from . import common as C

N_BOOT = 2000
N_ARM = 300
N_RF_ARM = 100


def gate() -> dict:
    p = C.OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("DEADZ: premise.json missing (RB-1)")
    pr = C.load("premise.json")
    if not pr.get("all_pass"):
        raise SystemExit(f"DEADZ: premise checks failed: {[k for k, v in pr['checks'].items() if not v]}")
    if C.sha16_file(C.ROOT / "data" / "research" / "v11sig" / "panel.npz") != pr["panel_sha16"]:
        raise SystemExit("DEADZ: the V11SIG panel changed since the premise (RB-1)")
    return pr


def levels(S, Y, m) -> dict:
    """Mean signed Y and per-unit response per bin ((0,5), [5,10), [10,15), [15,20]) and D = r_top - r_mid."""
    A = np.abs(S)
    ok = np.isfinite(S) & np.isfinite(Y) & m[:, None]
    out = {}
    edges = ((0.0, 5.0, True), (5.0, 10.0, False), (10.0, 15.0, False), (15.0, 20.0 + 1e-9, False))
    names = ("(0,5)", "[5,10)", "[10,15)", "[15,20]")
    r = []
    for nm, (a, b, strict) in zip(names, edges):
        sel = ok & ((A > a) if strict else (A >= a)) & (A < b)
        sz = np.sign(S[sel]) * Y[sel]
        ru = float(sz.sum() / A[sel].sum()) if sel.any() else float("nan")
        r.append(ru)
        out[nm] = {"n": int(sel.sum()), "level": float(sz.mean()) if sel.any() else float("nan"), "per_unit": ru}
    out["D_top_mid"] = r[3] - r[1]
    return out


def main() -> dict:
    t0 = time.time()
    pr = gate()
    P = C.load_panel()
    S, Z = P["S"], P["Z"]
    m = C.pre_cell(P)
    Zd = C.demean(Z)
    Mv = C.m_stat(S, Zd, m)
    n_bin = int(C.bin_mask(S, Zd, m).sum())
    rng = np.random.default_rng(C.SEED + 1)
    wz = np.load(C.OUT / "premise_worlds.npz")
    fixed = {k: wz[k] for k in wz.files}
    fl = pr["lines"]
    bw = C.boot_weeks_m(S, Zd, m, N_BOOT, rng)
    bm = C.boot_markets_m(S, Zd, m, N_BOOT, rng)
    lo = min(fl["lo"], C.q(bw, C.Q_LO), C.q(bm, C.Q_LO))
    hi = max(fl["hi"], C.q(bw, C.Q_HI), C.q(bm, C.Q_HI))
    p = C.pvals(Mv, fixed)
    p["p_lo"] = max(p["p_lo"], float(np.mean(bw <= Mv)), float(np.mean(bm <= Mv)))
    p["p_hi"] = max(p["p_hi"], float(np.mean(bw >= Mv)), float(np.mean(bm >= Mv)))
    verdict = C.rule(Mv, lo, hi)
    main_ = {"M": Mv, "n_bin": n_bin, "lines": {"lo": lo, "hi": hi, "fixed_lo": fl["lo"], "fixed_hi": fl["hi"],
                                                 "weekboot": [C.q(bw, C.Q_LO), C.q(bw, C.Q_HI)], "mktboot": [C.q(bm, C.Q_LO), C.q(bm, C.Q_HI)]},
             "p": p, "verdict": verdict}
    C.log("[main]", main_)
    # ---------------------------------------------------------------- arms
    arms = {}
    vix = V.valid_idx(S, Z)
    Mr = C.m_stat(S, Z, m)
    sc, sg = [], []
    for _ in range(N_ARM):
        sc.append(C.m_stat(C.shift_common_live(S, rng), Z, m))
        sg.append(C.m_stat(S, V.sign_world(Z, rng), m))
    lo_r, hi_r, _ = C.lines_sets({"shift_common": np.array(sc), "sign": np.array(sg)})
    arms["raw_z"] = {"M": Mr, "n": int(C.bin_mask(S, Z, m).sum()), "lo": lo_r, "hi": hi_r, "rule": C.rule(Mr, lo_r, hi_r)}
    arms["bins_demeaned"] = levels(S, Zd, m)
    arms["bins_raw"] = levels(S, Z, m)
    cls = np.asarray(P["cls"])
    arms["by_class"] = {}
    for c in sorted(set(cls)):
        kc = cls == c
        Sc = np.where(kc[None, :], S, np.nan)
        arms["by_class"][str(c)] = {"M": C.m_stat(Sc, Zd, m), "n": int(C.bin_mask(Sc, Zd, m).sum()),
                                    "M_raw": C.m_stat(Sc, Z, m), "D_top_mid_demeaned": levels(Sc, Zd, m)["D_top_mid"]}
    yr = P["d"].year.to_numpy()
    arms["by_year"] = {int(y): {"M": C.m_stat(S, Zd, m & (yr == y)), "n": int(C.bin_mask(S, Zd, m & (yr == y)).sum())}
                       for y in C.YEARS_PRE}
    loyo = {int(y): C.m_stat(S, Zd, m & (yr != y)) for y in C.YEARS_PRE if (m & (yr == y)).any()}
    arms["leave_one_year_out"] = {"by_year": loyo, "min": min(v for v in loyo.values() if np.isfinite(v)),
                                  "max": max(v for v in loyo.values() if np.isfinite(v))}
    arms["share_weeks_mu_missing"] = float(1 - n_bin / max(int(C.bin_mask(S, Z, m).sum()), 1))
    C.log("[arms] panel", {k: arms[k] for k in ("raw_z", "by_class", "by_year")})
    # the overlay on 2005-09 (engine; arm)
    pre, Mk, SIG = C.base()
    ov = C.overlay_window(pre, Mk, SIG, "2005-01-01", "2009-12-31", N_RF_ARM, N_BOOT, rng)
    arms["overlay_2005_09"] = ov
    C.log("[arms] overlay", ov)
    res = {"version": C.VERSION, "PH-V11-DEADZ-0509": main_, "arms": arms, "elapsed_s": round(time.time() - t0)}
    C.save("res.json", res)
    C.log("[run] done", res["elapsed_s"], "s")
    return res


if __name__ == "__main__":
    main()
