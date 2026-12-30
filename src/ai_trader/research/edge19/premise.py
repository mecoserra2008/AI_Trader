"""D-VENUE-P (EDGE19 premise; descriptive): RB-1 reproductions, counts, PS-1(d) null simulations and IP-1 power for both EDGE19 ids,
committed alone before registration and before any EDGE19 statistic.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.edge19.premise v | s | assemble

v  OVL-VENUE-SWITCH: RB-1 = FUTCARRY's yearly carry table and era cells rebuilt by the frozen futcarry.run.carry and compared with
   data/research/futcarry/res_carry.json; decision / state / switch / roll counts (inputs only: funding and the CME basis); PS-1(d):
   (i) zero venue differential (each segment's -c demeaned) with the rule's states and with the rule's states permuted within the era
   gives the switching cost alone; (ii) the timing null: the rule's monthly states permuted within each era on the real c (the
   per-era venue cost is FUTCARRY's, seen); IP-1 power at +3 %/yr by month-block parametric resampling. The rule's own saving is
   never computed here.
s  OVL-STOP44-WS16: RB-1 = STOPBN's era-end caps, winner counts, replay trades and 6-sigma truth q90s rebuilt by the frozen
   stopbn.run.cell and compared with data/research/stopbn/res.json; trade counts per arm and era; PS-1(d): the arm labels swapped on a
   random half of the calendar-day blocks (arms exchangeable under H0) for block lengths 1 and 10 days, the rule's false pass, and
   power at +0.02 R per trade. The observed difference D is never computed here.
assemble  checks, the registered choices (block length; timing clause), sha256 of the inputs -> premise.json.
"""

from __future__ import annotations

import sys

import numpy as np

from . import common as C

N_BOOT_SIM = 500


# ============================================================================ v
def part_v() -> dict:
    from ai_trader.research.futcarry import run as FR

    from . import venue as V

    I = V.inputs()
    # ---- RB-1
    r = FR.carry(I["panel"], I["ft"], I["fr"])
    ref = C.ROOT / "data" / "research" / "futcarry" / "res_carry.json"
    import json

    st = json.loads(ref.read_text(encoding="utf-8"))
    dy = max(abs((r["years"][y][k] or 0) - (st["years"][y][k] or 0)) for y in st["years"] for k in ("carry_ann", "cme_rolldown_ann", "perp_funding_ann"))
    dc = max(abs((r["cells"][s][k] or 0) - (st["cells"][s][k] or 0)) for s in st["cells"] for k in ("mean", "lb90", "ub90", "lb90_t", "ub90_t"))
    rb1 = {"years_max_abs_diff": dy, "cells_max_abs_diff": dc, "n_intervals": r["n_intervals"], "n_intervals_stored": st["n_intervals"],
           "years": {y: round(v["carry_ann"] * 100, 2) for y, v in r["years"].items()},
           "cells": {s: round((v["mean"] or 0) * 100, 2) for s, v in r["cells"].items()}}
    C.log("[v] RB-1", rb1)
    # ---- counts (inputs only)
    b = V.build(I)
    cnt = V.counts(b)
    first_fund = str(np.datetime64(int(I["ft"][0]), "ms"))
    C.log("[v] counts", {s: {k: v for k, v in c.items() if k != "cme_months_list"} for s, c in cnt.items()})
    # ---- PS-1(d)
    nc0 = V.demeaned_c(b)
    sav0 = b["s_iv"] * nc0
    mech = V.cells(b, seed_off=100, B=2000, saving=sav0)
    rng = np.random.default_rng(C.SEED + 200)
    seg = b["dec_seg"]
    sims = {"zero_diff_perm": {s: [] for s in C.V_SEGS}, "timing_real": {s: [] for s in C.V_SEGS}}
    passes = {"zero_diff_perm": {s: 0 for s in C.V_SEGS}, "timing_real": {s: 0 for s in C.V_SEGS}}
    joint = {"zero_diff_perm": 0, "timing_real": 0}
    for _ in range(C.V_NSIM):
        stp = b["state"].copy()
        for s in C.V_SEGS:
            m = np.where(seg == s)[0]
            stp[m] = rng.permutation(stp[m])
        bp = V.restate(b, stp)
        for name, sav in (("zero_diff_perm", bp["s_iv"] * nc0), ("timing_real", None)):
            ok = []
            for s in C.V_SEGS:
                _, num, den = V.seg_sums(bp, s, sav)
                c = C.v_cell(num, den, int(rng.integers(1 << 30)), B=N_BOOT_SIM)
                sims[name][s].append(c["S"] if c["S"] is not None else np.nan)
                passes[name][s] += bool(c["pass"])
                ok.append(bool(c["pass"]))
            joint[name] += bool(ok[0] and ok[1])
    null = {name: {"pass": {s: passes[name][s] / C.V_NSIM for s in C.V_SEGS}, "joint_IS_pass": joint[name] / C.V_NSIM,
                   "S_mean": {s: float(np.nanmean(sims[name][s])) for s in C.V_SEGS},
                   "S_q95": {s: float(np.nanpercentile(sims[name][s], 95)) for s in C.V_SEGS}} for name in sims}
    # DISCLOSED PREMISE MISTAKE (found after the first run, kept as run): this cell keeps the rule's own states on demeaned c, so it is
    # not a null; it carries the rule's timing value net of costs and, with FUTCARRY's per-era mean, makes the rule's IS saving derivable.
    null["zero_diff_rule_states"] = {s: {"S": mech[s].get("S"), "pass": mech[s].get("pass")} for s in C.V_SEGS}
    C.log("[v] null", null)
    # ---- IP-1 power at +3 %/yr: demeaned data with the rule's states, CME intervals shifted so that S = V_EFFECT, months resampled
    power = {}
    for k, s in enumerate(C.V_SEGS):
        u, num, den = V.seg_sums(b, s, sav0)
        m = b["iv_seg"] == s
        cme_days = float((b["iv"]["e"][m] * b["s_iv"][m]).sum())
        if len(num) < 3 or cme_days <= 0:
            power[s] = {"power": 0.0, "note": "no CME month in the segment (saving identically 0): no test possible", "cme_days": cme_days}
            continue
        S0 = 365.0 * num.sum() / den.sum()
        a = (C.V_EFFECT - S0) * den.sum() / 365.0 / cme_days
        sav = sav0.copy()
        sav[m] = sav[m] + a * b["iv"]["e"][m] * b["s_iv"][m]
        _, num1, den1 = V.seg_sums(b, s, sav)
        r2 = np.random.default_rng(C.SEED + 300 + k)
        G = len(num1)
        hits = 0
        n_pw = 400
        for _ in range(n_pw):
            j = r2.integers(0, G, size=G)
            c = C.v_cell(num1[j], den1[j], int(r2.integers(1 << 30)), B=N_BOOT_SIM)
            hits += bool(c["pass"])
        power[s] = {"power": hits / n_pw, "S_injected": 365.0 * num1.sum() / den1.sum(), "S0_zero_diff": S0, "months": G, "cme_days": cme_days}
    power["joint_IS"] = power["E1"]["power"] * power["E2"]["power"]
    C.log("[v] power", power)
    out = {"rb1": rb1, "counts": cnt, "first_funding": first_fund, "null": null, "power": power,
           "costs_bp": {"perp_leg": C.PERP_LEG_BP, "cme_leg": C.CME_LEG_BP, "cme_leg_arm": C.CME_LEG_BP_ARM, "switch": C.PERP_LEG_BP + C.CME_LEG_BP,
                        "roll_on_cme": 2 * C.CME_LEG_BP},
           "decisions": [{"ds": str(d), "fund_ann": f, "basis_ann": bb, "spread": sp, "n_settle": int(n), "state": int(z)} for d, f, bb, sp, n, z in
                         zip(b["dec"]["ds"], b["dec"]["fund_ann"], b["dec"]["basis_ann"], b["dec"]["spread"], b["dec"]["n_settle"], b["state"], strict=True)]}
    C.save("premise_v.json", out)
    return out


# ============================================================================ s
def part_s() -> dict:
    import json

    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.stopbn import run as SR

    from . import stop as S

    st = S.stream()
    C.log(f"[s] bn stream {len(st['symbols'])} symbols")
    ref = json.loads((C.ROOT / "data" / "research" / "stopbn" / "res.json").read_text(encoding="utf-8"))
    rb1 = {}
    for e in C.S_SEGS:
        c, _ = SR.cell(st, e, "exit", 0.05, with_truth=True)
        p = ref["primary"][e]
        rb1[e] = {"cap": c["cap"], "cap_diff": abs(c["cap"] - p["cap"]), "n": c["n"], "n_stored": p["n"], "trades": c["trades"], "trades_stored": p["trades"],
                  "truth_q90": c.get("truth_q90_6sigma"), "truth_diff": abs((c.get("truth_q90_6sigma") or 0) - (p.get("truth_q90_6sigma") or 0))}
    C.log("[s] RB-1", rb1)
    costs = TS._costs()
    a0 = S.walk_arm(st, C.S_K0, costs)
    a1 = S.walk_arm(st, C.S_K1, costs)
    cnt = {"k4.0": S.seg_counts(a0), "k4.4": S.seg_counts(a1)}
    C.log("[s] counts", cnt)
    null, power = {}, {}
    for L in C.BLOCK_CANDIDATES:
        null[L], power[L] = {}, {}
        for k, e in enumerate(C.S_SEGS):
            M = S.seg_matrix(a0, a1, e, L)
            null[L][e] = {**C.swap_null(M, C.S_NSIM, N_BOOT_SIM, C.SEED + 400 + 10 * L + k), "blocks": int(M.shape[0])}
            power[L][e] = C.swap_null(M, 500, N_BOOT_SIM, C.SEED + 600 + 10 * L + k, shift_n1=C.S_EFFECT)
            C.log(f"[s] L {L} {e}: null pass {null[L][e]['pass']:.3f} contra {null[L][e]['contra']:.3f} sd {null[L][e]['boot_sd_mean']:.4f}; "
                  f"power {power[L][e]['pass']:.3f}")
        power[L]["joint_IS"] = float(np.prod([power[L][e]["pass"] for e in C.S_IS]))
    out = {"symbols": st["symbols"], "rb1": rb1, "costs": costs, "counts": cnt, "null": {str(k): v for k, v in null.items()},
           "power": {str(k): v for k, v in power.items()}}
    C.save("premise_s.json", out)
    return out


# ============================================================================ assemble
def assemble() -> dict:
    pv, ps, ps2 = C.load("premise_v.json"), C.load("premise_s.json"), C.load("premise_s2.json")
    nv, ns = pv["null"], ps["null"]
    # part s: the percentile block bootstrap over-rejects at L 1 and 10 (5.8-8.8 % per segment) -> the registered stop reading is the
    # block label-swap randomisation test at the block length part s2 chose (variance check), calibrated in s2.
    L_reg = int(ps2["L_reg"])
    timing_clause = bool(nv["timing_real"]["joint_IS_pass"] > 0.05)
    checks = {
        "v_rb1_years_exact": pv["rb1"]["years_max_abs_diff"] < 1e-9,
        "v_rb1_cells_exact": pv["rb1"]["cells_max_abs_diff"] < 1e-9,
        "v_rb1_intervals": pv["rb1"]["n_intervals"] == pv["rb1"]["n_intervals_stored"],
        "v_decisions_monthly": all(pv["counts"][s]["decisions"] >= 5 for s in C.V_SEGS),
        "v_funding_window_IS": all((pv["counts"][s]["min_settlements"] or 0) >= 80 for s in ("E2", "GAP", "HO")),
        # random switch dates with the rule's frequency on a zero venue differential give the switching cost alone (negative)
        "v_zero_diff_cost_negative": all(nv["zero_diff_perm"]["S_mean"][s] < 0 for s in ("E1", "E2")),
        "v_zero_diff_perm_joint_le_5pct": nv["zero_diff_perm"]["joint_IS_pass"] <= 0.05,
        "v_timing_null_joint_le_5pct": nv["timing_real"]["joint_IS_pass"] <= 0.05,
        "s_rb1_caps_exact": all(ps["rb1"][e]["cap_diff"] < 1e-9 for e in C.S_SEGS),
        "s_rb1_counts_exact": all(ps["rb1"][e]["n"] == ps["rb1"][e]["n_stored"] and ps["rb1"][e]["trades"] == ps["rb1"][e]["trades_stored"] for e in C.S_SEGS),
        "s_rb1_truth_exact": all(ps["rb1"][e]["truth_diff"] < 1e-9 for e in C.S_SEGS),
        "s_stream_20": len(ps["symbols"]) == 20,
        "s_trades_ge_100": all(ps["counts"][a][e]["trades"] >= 100 for a in ("k4.0", "k4.4") for e in C.S_SEGS),
        "s_paired_entries_IS": all(ps2["paired"][e]["same_entries"] for e in C.S_IS),
        # nominal 5 %; Monte Carlo SE about 1 pp at 500 outer draws
        "s_flip_null_calibrated": all(ps2["null"][e]["pass"] <= 0.07 and ps2["null"][e]["contra"] <= 0.07 for e in C.S_SEGS),
    }
    rel = ["data/research/cotx/raw/BTC_F.parquet", "data/research/futcarry/res_carry.json", "data/research/stopbn/res.json"]
    rel += [f"data/research/casclong/bn1h/{s}.parquet" for s in ps["symbols"]]
    out = {"id": "D-VENUE-P", "checks": checks, "all_pass": all(checks.values()), "n_checks": len(checks), "n_pass": sum(checks.values()),
           "registered": {"stop_block_days": L_reg, "stop_reading": "block label-swap randomisation test, 10,000 swaps, one-sided 0.05",
                          "stop_bootstrap_false_pass_L1_L10": {L: {e: ns[L][e]["pass"] for e in C.S_SEGS} for L in ns},
                          "venue_timing_clause": timing_clause},
           "power": {"venue": {s: pv["power"][s]["power"] for s in C.V_SEGS} | {"joint_IS": pv["power"]["joint_IS"]},
                     "stop": {e: ps2["power"][e]["pass"] for e in C.S_SEGS} | {"joint_IS": ps2["power"]["joint_IS"]}},
           "sha256": {r: C.sha_file(C.ROOT / r) for r in rel}}
    out["ip1"] = {"OVL-VENUE-SWITCH-L": out["power"]["venue"]["HO"] < 0.5, "OVL-STOP44-WS16-L": out["power"]["stop"]["HO"] < 0.5}
    C.save("premise.json", out)
    C.log("[assemble]", out["n_pass"], "/", out["n_checks"], {k: v for k, v in checks.items() if not v}, out["registered"], out["power"], out["ip1"])
    return out


# ============================================================================ s2 (amendment after part s: the percentile bootstrap over-rejects)
def part_s2() -> dict:
    """Part s showed the block bootstrap's false pass at 5.8-8.8 % per era (L 1 and 10) on label-swapped data: the registered
    reading is replaced by the block label-swap randomisation test (common.flip_test). Here: the sign-flip variance of D at blocks
    of 1 / 10 / 30 days (magnitudes only; the registered L is the shortest whose variance is >= 90 % of the 30-day one in every
    segment), the flip reading's false pass on label-swapped data, and its power at +0.02 R per trade. D itself is not computed."""
    from ai_trader.agent import trend_sleeves as TS

    from . import stop as S

    st = S.stream()
    costs = TS._costs()
    a0 = S.walk_arm(st, C.S_K0, costs)
    a1 = S.walk_arm(st, C.S_K1, costs)
    paired = {}
    for e in C.S_SEGS:
        from ai_trader.research.stopbn import common as SC

        lo, hi = SC.ERAS[e]
        m0 = (a0["entry_ms"] >= lo) & (a0["entry_ms"] < hi)
        m1 = (a1["entry_ms"] >= lo) & (a1["entry_ms"] < hi)
        paired[e] = {"same_entries": bool(m0.sum() == m1.sum() and np.array_equal(a0["entry_ms"][m0], a1["entry_ms"][m1]))}
    var = {L: {e: C.flip_var(S.seg_matrix(a0, a1, e, L)) for e in C.S_SEGS} for L in C.S_BLOCKS2}
    ratio = {L: {e: var[L][e] / var[30][e] for e in C.S_SEGS} for L in C.S_BLOCKS2}
    okL = [L for L in C.S_BLOCKS2 if all(ratio[L][e] >= 0.9 for e in C.S_SEGS)]
    L_reg = okL[0] if okL else 30
    C.log("[s2] paired entries", paired, "var ratio to 30d", ratio, "L_reg", L_reg)
    null, power = {}, {}
    for k, e in enumerate(C.S_SEGS):
        M = S.seg_matrix(a0, a1, e, L_reg)
        null[e] = {**C.flip_null_sim(M, 500, 2000, C.SEED + 700 + k), "blocks": int(M.shape[0])}
        power[e] = C.flip_null_sim(M, 400, 2000, C.SEED + 800 + k, shift_n1=C.S_EFFECT)
        C.log(f"[s2] L {L_reg} {e}: flip null pass {null[e]['pass']:.3f} contra {null[e]['contra']:.3f}; power {power[e]['pass']:.3f}")
    power["joint_IS"] = float(np.prod([power[e]["pass"] for e in C.S_IS]))
    out = {"paired": paired, "flip_var": {str(k): v for k, v in var.items()}, "var_ratio_to_30d": {str(k): v for k, v in ratio.items()},
           "L_reg": L_reg, "null": null, "power": power}
    C.save("premise_s2.json", out)
    return out


if __name__ == "__main__":
    for part in sys.argv[1:] or ["v", "s", "s2", "assemble"]:
        {"v": part_v, "s": part_s, "s2": part_s2, "assemble": assemble}[part]()
