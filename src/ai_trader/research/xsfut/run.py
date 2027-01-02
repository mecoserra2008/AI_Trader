"""XSFUT run (frozen at the premise commit): MEC-FUT-XS121-CLS, DIR-FUT-XSSLV, OVL-V11-XSTILT with their registered rules.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.xsfut.run [xs|sleeve|tilt|multi ...]

Gate: premise.json all_pass. Lines: the premise's fixed families (data/research/xsfut/nulls.npz, sleeve_nulls.npz, tilt_nulls.npz,
V11CAP's stored random-cap D) plus the real data's centred bootstraps computed here (week-block and class-stratified market-block for
the XS term; the sleeve's week-block bootstrap; the tilt pair's stationary bootstrap of daily pairs, mean block 65 sessions).
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from ai_trader.research.futhz import common as FH
from ai_trader.research.v11u import fastv11 as F

from . import common as C
from . import premise as PR

B = C.N_BOOT
CEN = {"planted", "wboot", "mboot"}


def gate() -> dict:
    pr = C.load("premise.json")
    if not pr.get("all_pass"):
        raise SystemExit(f"XSFUT: premise checks failed: {[k for k, v in pr['checks'].items() if not v]}")
    return pr


def shift_lines(make_X, Y, rows_by_cell: dict, grp, shifts, W) -> dict:
    vals = {c: [] for c in rows_by_cell}
    for s in shifts:
        Xs = make_X(int(s))
        for c, rows in rows_by_cell.items():
            vals[c].append(C.fe_b(Xs, Y, rows, grp))
    return {c: [C.q(v, 0.05), C.q(v, 0.95)] for c, v in vals.items()}


# ============================================================================ MEC-FUT-XS121-CLS
def xs() -> dict:
    t0 = time.time()
    gate()
    pre, M, SIG, P, grp, X = PR.setup()
    Y = P["Y"]
    cells = P["cells"]
    W = len(P["d"])
    arr = dict(np.load(C.OUT / "nulls.npz"))
    rng = np.random.default_rng(C.SEED + 100)
    b, lines, perfam, pv, diag = {}, {}, {}, {}, {}
    for c in C.XCELLS:
        b[c], L, per, fams = PR.cell_lines(X, Y, c, cells, grp, arr, rng, B)
        lines[c], perfam[c] = L, per
        pv[c] = {"pos": C.tail_p(b[c], fams, CEN, "pos"), "neg": C.tail_p(b[c], fams, CEN, "neg")}
        diag[c] = C.fe_diag(X, Y, cells[c], grp)
    v_is = C.xs_rule(b["PRE"], b["IS"], lines["PRE"], lines["IS"])
    v_ho = "supports" if b["HO"] > lines["HO"][1] else ("contradicts" if b["HO"] < lines["HO"][0] else "inconclusive")
    # arms (no verdict weight); lines from 200 own-series shifts of each arm's regressor
    shifts = rng.integers(C.MIN_SHIFT_W, W - C.MIN_SHIFT_W, 200)
    ac = {c: cells[c] for c in ("PRE", "PRE_X08", "IS", "P1", "P2", "P3")}
    one = np.array(["ALL"] * len(grp))
    arms = {}

    def arm(name, Xa, Ya, g, mk):
        arms[name] = {"b": {c: C.fe_b(Xa, Ya, r, g) for c, r in ac.items()},
                      "shift_lines": shift_lines(mk, Ya, ac, g, shifts, W),
                      "dk_t": {c: C.fe_diag(Xa, Ya, r, g)["t_dk"] for c, r in ac.items()}}

    L121, L52, live = P["L121"], P["L52"], P["live"]
    arm("all_market_rank", C.ranks(L121, live, one), Y, one, lambda s: C.ranks(np.roll(L121, s, 0), live, one))
    arm("all_market_level_weekFE", np.where(live, L121, np.nan), Y, one, lambda s: np.where(live, np.roll(L121, s, 0), np.nan))
    arm("class_level", C.class_demeaned_level(L121, live, grp), Y, grp,
        lambda s: C.class_demeaned_level(np.roll(L121, s, 0), live, grp))
    sgn = lambda Lv: 0.5 * np.sign(C.class_demeaned_level(Lv, live, grp))
    arm("class_sign", sgn(L121), Y, grp, lambda s: sgn(np.roll(L121, s, 0)))
    arm("rank_52_noskip", C.ranks(L52, live, grp), Y, grp, lambda s: C.ranks(np.roll(L52, s, 0), live, grp))
    arm("target_4wk", X, P["Y4"], grp, lambda s: C.ranks(np.roll(L121, s, 0), live, grp))
    per_class = {}
    for k in sorted(set(grp)):
        cm = grp == k
        Yk = np.where(cm[None, :], Y, np.nan)
        vals = {c: [] for c in ("PRE", "IS")}
        for s in shifts[:100]:
            Xs = C.ranks(np.roll(L121, int(s), 0), live, grp)
            for c in vals:
                vals[c].append(C.fe_b(Xs, Yk, cells[c], grp))
        per_class[k] = {c: {"b": C.fe_b(X, Yk, cells[c], grp), "lo": C.q(vals[c], 0.05), "hi": C.q(vals[c], 0.95)}
                        for c in ("PRE", "IS")}
    arms["per_class"] = per_class
    # year-by-year inside PRE (descriptive)
    yrs = np.asarray(P["d"].year)
    arms["pre_by_year"] = {int(y): C.fe_b(X, Y, cells["PRE"] & (yrs == y), grp) for y in range(2005, 2010)}
    res = {"b": b, "lines": {c: list(lines[c]) for c in C.XCELLS},
           "per_family": {c: {k: list(v) for k, v in perfam[c].items()} for c in C.XCELLS}, "p": pv, "diag": diag,
           "rule": {"verdict": v_is, "cond_pre": b["PRE"] > lines["PRE"][1], "cond_is": b["IS"] > lines["IS"][1],
                    "decisive_p": max(pv["PRE"]["pos"], pv["IS"]["pos"])},
           "ho": {"verdict": v_ho}, "arms": arms, "verdicts": {"llm_in_sample": v_is, "clean_holdout": v_ho},
           "used_market_weeks": {c: int((np.isfinite(X) & np.isfinite(Y) & cells[c][:, None]).sum()) for c in C.XCELLS},
           "secs": round(time.time() - t0, 1)}
    C.save("res_xs.json", res)
    C.log("xs", res["verdicts"], {c: round(b[c], 4) for c in C.XCELLS}, {c: [round(x, 4) for x in lines[c]] for c in ("PRE", "IS")})
    return res


# ============================================================================ DIR-FUT-XSSLV
def sleeve() -> dict:
    t0 = time.time()
    gate()
    pre, M, SIG, P, grp, X = PR.setup()
    nul = dict(np.load(C.OUT / "sleeve_nulls.npz"))
    rng = np.random.default_rng(C.SEED + 300)
    bk = PR.sleeve_world(P, P["L121"], grp)
    bk2 = PR.sleeve_world(P, P["L121"], grp, cost_mult=2.0)
    bkm = PR.sleeve_world(P, P["L121"], grp, every=4)
    S = C.sleeve_sharpes(bk["net"])
    boot = PR.boot_cells(bk["net"], rng, B)
    fams = {f: {c: nul[f"{f}|{c}"] for c in C.SCELLS} for f in ("shift", "bperm")}
    qs = tuple(C.load("premise.json")["sleeve"]["registered_q"])
    L = PR.sleeve_lines(fams, boot, qs=qs)
    pv = {}
    for c in C.SCELLS:
        ff, cen = PR.sleeve_fams(fams, boot, c)
        pv[c] = {"pos": C.tail_p(S[c], ff, cen, "pos"), "neg": C.tail_p(S[c], ff, cen, "neg")}
    v_is = C.sleeve_rule(S, L)
    v_ho = "supports" if (S["HO"] > 0 and S["HO"] > L["HO"][1]) else ("contradicts" if S["HO"] < L["HO"][0] else "inconclusive")
    # V11 weekly (W-FRI sums of the official daily net) vs the sleeve
    off = F.simulate(pre, M, SIGNAL=SIG)["net"]
    ow = off.groupby(off.index.to_period("W-FRI")).sum()
    nw = bk["net"].dropna()
    nw.index = nw.index.to_period("W-FRI")
    jj = pd.concat({"s": nw, "v": ow}, axis=1, join="inner").dropna()
    st = jj.index.start_time
    corr, blend = {}, {}
    for nm, a in (("ISS", pd.Timestamp("2005-01-01")), ("IS2010", C.IS0)):
        m = (st >= a) & (st <= C.IS1)
        x = jj[m]
        corr[nm] = float(np.corrcoef(x["s"], x["v"])[0, 1])
        k = x["v"].std(ddof=1) / x["s"].std(ddof=1)             # ex-post equal-vol scaling (arm only)
        blend[nm] = {"v11": C.sharpe_w(x["v"].to_numpy()), "sleeve": C.sharpe_w(x["s"].to_numpy()),
                     "blend_5050_eqvol": C.sharpe_w((0.5 * x["v"] + 0.5 * k * x["s"]).to_numpy())}
    isw = C.s_cell(bk["net"].index, "ISS")
    res = {"sharpe": S, "sharpe_cost2x": C.sleeve_sharpes(bk2["net"]), "sharpe_gross": C.sleeve_sharpes(bk["gross"]),
           "sharpe_monthly": C.sleeve_sharpes(bkm["net"]), "lines": {c: list(L[c]) for c in C.SCELLS}, "p": pv,
           "rule": {"verdict": v_is, "decisive_p": pv["ISS"]["pos"], "periods_ge_lo": {p: bool(S[p] >= L[p][0]) for p in C.SPER}},
           "corr_v11_weekly": corr, "blend": blend,
           "ann_vol_ISS": float(np.nanstd(bk["net"].to_numpy()[isw], ddof=1) * np.sqrt(52)),
           "cost_per_year_ISS": float(np.nanmean(bk["cost"].to_numpy()[isw]) * 52),
           "verdicts": {"llm_in_sample": v_is, "clean_holdout": v_ho}, "secs": round(time.time() - t0, 1)}
    C.save("res_sleeve.json", res)
    pd.DataFrame({"net": bk["net"], "gross": bk["gross"], "cost": bk["cost"]}).to_parquet(C.guard(C.OUT / "sleeve_stream.parquet"))
    C.log("sleeve", res["verdicts"], {c: round(S[c], 3) for c in C.SCELLS}, L["ISS"])
    return res


# ============================================================================ OVL-V11-XSTILT
def tilt() -> dict:
    t0 = time.time()
    gate()
    pre, M, SIG = C.base()
    off = F.simulate(pre, M, SIGNAL=SIG)["net"]
    tl = C.tilt_stream(pre, M, C.XS_TILT)
    from ai_trader.research.v11hrp import common as H

    tl2 = C.tilt_stream(pre, M, C.XS_TILT, cost_mult=2.0)
    off2 = H.simulate_w(pre, M, SIG, cost_mult=2.0)
    cells = ("IS", "P1", "P2", "P3", "HO")
    D = C.d_cells(tl, off, cells)
    nul = dict(np.load(C.OUT / "tilt_nulls.npz"))
    rc = np.load(C.ROOT / "data" / "research" / "v11cap" / "premise_worlds.npz")
    rcap = {c: rc["rcap_D"][:, i] for i, c in enumerate(cells)}
    rng = np.random.default_rng(C.SEED + 200)
    lines, pv, perf = {}, {}, {}
    j = pd.concat({"t": tl, "v": off}, axis=1).dropna()
    for c in cells:
        bs = C.pair_boot(tl, off, c, B, rng)
        fams = {"rw": nul[f"rw|{c}"], "rw75_c": nul[f"rw75|{c}"], "rcap": rcap[c], "boot": bs}
        cen = {"rw75_c", "boot"}
        lo, hi, per = C.lines_from(fams, cen)
        lines[c] = {"lo": lo, "hi": hi, "per_family": {k: list(v) for k, v in per.items()}}
        pv[c] = {"pos": C.tail_p(D[c], fams, cen, "pos"), "neg": C.tail_p(D[c], fams, cen, "neg")}
        x = j[FH.in_cell(j.index, c)]
        perf[c] = {"tilt": C.sharpe_d(x["t"]), "v11": C.sharpe_d(x["v"]), "corr": float(np.corrcoef(x["t"], x["v"])[0, 1]),
                   "vol_tilt": float(x["t"].std(ddof=1) * C.SQ), "vol_v11": float(x["v"].std(ddof=1) * C.SQ)}
    D2 = C.d_cells(tl2, off2, ("IS",))["IS"]
    rule = lambda c: "supports" if D[c] > lines[c]["hi"] else ("contradicts" if D[c] < lines[c]["lo"] else "inconclusive")
    pre_arm = C.sharpe_d(tl.loc[C.PRE0:C.PRE1]) - C.sharpe_d(off.loc[C.PRE0:C.PRE1])
    res = {"D": D, "lines": lines, "p": pv, "perf": perf, "D_cost2x_IS": D2, "D_2005_09_arm": pre_arm,
           "rule": {"decisive_p": pv["IS"]["pos"]}, "verdicts": {"llm_in_sample": rule("IS"), "clean_holdout": rule("HO")},
           "secs": round(time.time() - t0, 1)}
    C.save("res_tilt.json", res)
    pd.DataFrame({"tilt": tl, "v11": off}).to_parquet(C.guard(C.OUT / "tilt_streams.parquet"))
    C.log("tilt", res["verdicts"], {c: round(D[c], 3) for c in cells}, {k: round(lines["IS"][k], 3) for k in ("lo", "hi")})
    return res


# ============================================================================ multiplicity
def multi() -> dict:
    x, s, t = C.load("res_xs.json"), C.load("res_sleeve.json"), C.load("res_tilt.json")
    p = {"MEC-FUT-XS121-CLS": x["rule"]["decisive_p"], "DIR-FUT-XSSLV": s["rule"]["decisive_p"], "OVL-V11-XSTILT": t["rule"]["decisive_p"]}
    hm = C.holm(p)
    nT, nP = C.n_trials("TREND"), C.n_trials("PROGRAM")
    sid = {h: {"TREND": 1 - (1 - min(max(v, 0), 1)) ** nT, "PROGRAM": 1 - (1 - min(max(v, 0), 1)) ** nP} for h, v in p.items()}
    out = {"decisive_p": p, "holm": hm, "n_trials": {"TREND": nT, "PROGRAM": nP}, "sidak": sid}
    C.save("res_multi.json", out)
    C.log("multi", out)
    return out


STEPS = {"xs": xs, "sleeve": sleeve, "tilt": tilt, "multi": multi}

if __name__ == "__main__":
    for s_ in (sys.argv[1:] or list(STEPS)):
        STEPS[s_]()
