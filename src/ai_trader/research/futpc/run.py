"""FUTPC run (frozen at the premise commit): MEC-FUT-PCTSM and DIR-FUT-PCTREND with their registered rules.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.futpc.run [pctsm|pctrend|multi ...]

Gate: premise.json all_pass. Lines: the premise's fixed families (data/research/futpc/nulls.npz: own-series shift and sign-flip
worlds of D; book_nulls.npz: random-rotation and variance-weighted random-frame books) plus the families computed here on the real
data: the random-rotation (Haar, 500) and variance-weighted (500) frame families of the PC average (raw; D* = their PC-average minus
the real market average) and the week-block bootstrap of D (2,000, centred); the real book's centred stationary bootstrap (mean block
20 sessions, 2,000).
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np
import pandas as pd

from ai_trader.research.futhz import common as FH
from ai_trader.research.v11u import fastv11 as F

from . import common as C
from . import premise as PR

N_FR = 500
ALLC = ("IS", "P1", "P2", "P3", "HO", "PRE")
CEN = {"wboot", "boot"}


def gate() -> dict:
    pr = C.load("premise.json")
    if not pr.get("all_pass"):
        raise SystemExit(f"FUTPC: premise checks failed: {[k for k, v in pr['checks'].items() if not v]}")
    return pr


def _lines(D: dict, fams: dict) -> tuple[dict, dict, dict]:
    lines, pv, per = {}, {}, {}
    for c, f in fams.items():
        lo, hi, pf = C.lines_from(f, CEN)
        lines[c] = (lo, hi)
        per[c] = pf
        pv[c] = {"pos": C.tail_p(D[c], f, CEN, "pos"), "neg": C.tail_p(D[c], f, CEN, "neg")}
    return lines, pv, per


def d_families(Z, T, sched, Xp, Yp, Xm, Ym, cellrows, inc, rng, arr=None, n_fr: int = N_FR, k: int = C.K) -> tuple[dict, dict]:
    D, parts = {}, {}
    for c in cellrows:
        r = C.d_stat(Xp, Yp, Xm, Ym, cellrows[c], c)
        D[c] = r["D"]
        parts[c] = r
    rot = C.family_frames(Z, T, sched, lambda s, N, B, g: C.haar_frames(s, N, B, g, k=k), n_fr, rng, cellrows)
    spec = C.family_frames(Z, T, sched, lambda s, N, B, g: C.spec_frames(s, N, B, g, k=k), n_fr, rng, cellrows)
    fams = {}
    for c, rows in cellrows.items():
        ma = parts[c]["mkt_avg"]
        f = {"rot": rot[c] - ma, "spec": spec[c] - ma,
             "wboot": C.week_boot(Xp, Yp, Xm, Ym, rows, inc[c], C.N_BOOT, rng)}
        if arr is not None:
            f["shift"] = arr[f"shift|{c}"]
            f["flip"] = arr[f"flip|{c}"]
        fams[c] = f
    return D, {"fams": fams, "parts": parts, "rot_q": {c: (C.q(rot[c], 0.05), C.q(rot[c], 0.5), C.q(rot[c], 0.95)) for c in cellrows},
               "spec_q": {c: (C.q(spec[c], 0.05), C.q(spec[c], 0.5), C.q(spec[c], 0.95)) for c in cellrows}}


# ============================================================================ MEC-FUT-PCTSM
def pctsm() -> dict:
    t0 = time.time()
    gate()
    pre, M, SIG, P, Z, T, td, sched, cellrows = PR.setup()
    Xp, Yp, _ = C.factor_xy(Z, T, sched)
    Xm, Ym = C.market_xy(Z)
    inc = PR.incl_sets(Xm, Z, cellrows)
    arr = dict(np.load(C.OUT / "nulls.npz"))
    rng = np.random.default_rng(C.SEED + 100)
    D, ex = d_families(Z, T, sched, Xp, Yp, Xm, Ym, cellrows, inc, rng, arr)
    lines, pv, per = _lines(D, ex["fams"])
    v = C.pctsm_verdict(D, lines)
    ho_v = ("supports" if (v["verdict"] == "supports" and D["HO"] > lines["HO"][1]) else
            ("contradicts" if D["HO"] < lines["HO"][0] else "inconclusive"))
    naive = C.pctsm_verdict(D, {c: (C.q(ex["fams"][c]["rot"], 0.05), C.q(ex["fams"][c]["rot"], 0.95)) for c in ALLC})
    parts = {c: {"pc_avg": ex["parts"][c]["pc_avg"], "mkt_avg": ex["parts"][c]["mkt_avg"], "n_mkt": ex["parts"][c]["n_mkt"],
                 "b_pc_by_slot": ex["parts"][c]["b_pc"]} for c in ALLC}
    C.log("pctsm", {c: round(D[c], 4) for c in ALLC}, v["verdict"], ho_v, round(time.time() - t0))
    # arms -----------------------------------------------------------------
    arms = {}
    # k = 3
    s3 = C.pc_schedule(Z, P["dates"], k=3)
    X3, Y3, _ = C.factor_xy(Z, T, s3)
    D3, ex3 = d_families(Z, T, s3, X3, Y3, Xm, Ym, cellrows, inc, rng, None, n_fr=300, k=3)
    l3, p3, _ = _lines(D3, ex3["fams"])
    arms["k3"] = {"D": D3, "lines": l3, "p": p3, "verdict_rule": C.pctsm_verdict(D3, l3)["verdict"],
                  "pc_avg": {c: ex3["parts"][c]["pc_avg"] for c in ALLC}}
    # Ward clusters (equal-weight cluster portfolios), against the main families' lines (descriptive)
    wf = C.ward_frames(Z, sched)
    Xw, Yw, _ = C.factor_xy(Z, T, sched, [U[None] for U in wf])
    Dw = {c: C.d_stat(Xw, Yw, Xm, Ym, cellrows[c], c)["D"] for c in ALLC}
    arms["ward"] = {"D": Dw, "above_main_hi": {c: bool(Dw[c] > lines[c][1]) for c in ALLC}}
    # the ideation's literal chained series (largest-loading signs) and the sign-aligned chain
    W, N = Z.shape
    z0 = C.zero(Z)
    chain = np.full((W, C.K), np.nan)
    chain_al = np.full((W, C.K), np.nan)
    acc = np.ones(C.K)
    for m, r in enumerate(sched):
        if m > 0:
            s = np.sign(np.sum(r["V"] * sched[m - 1]["V"], axis=0))
            s[s == 0] = 1
            acc = acc * s
        h = r["hold"] + 1
        h = h[h < W]
        chain[h] = z0[h] @ r["V"] / np.maximum(1e-12, np.sqrt(np.maximum(r["lamk"], 1e-12)))
        chain_al[h] = z0[h] @ (r["V"] * acc[None, :]) / np.maximum(1e-12, np.sqrt(np.maximum(r["lamk"], 1e-12)))
    for nm, ch in (("chained_literal", chain), ("chained_aligned", chain_al)):
        Xc = FH.regressor(ch, C.LAG, "sign")[None]
        Yc = FH.target(ch)[None]
        arms[nm] = {"D": {c: float(C.pc_avg(Xc, Yc, cellrows[c])[0]) - parts[c]["mkt_avg"] for c in ALLC}}
    # per-PC descriptive and diagnostics
    diag = {}
    for c in ALLC:
        rows = cellrows[c]
        bw = ex["fams"][c]["wboot"]
        diag[c] = {"D_over_boot_sd": D[c] / np.nanstd(bw) if np.nanstd(bw) > 0 else None}
    verdicts = {"llm_in_sample": v["verdict"], "clean_holdout": ho_v}
    out = {"D": D, "lines": lines, "p": pv, "per_family": per, "rule": v, "ho": {"verdict": ho_v}, "naive_rule": naive["verdict"],
           "parts": parts, "rot_q": ex["rot_q"], "spec_q": ex["spec_q"], "arms": arms, "diag": diag, "verdicts": verdicts,
           "decisive_p": pv["IS"]["pos"], "secs": round(time.time() - t0, 1)}
    C.save("res_pctsm.json", out)
    C.log("pctsm done", verdicts, out["secs"])
    return out


# ============================================================================ DIR-FUT-PCTREND
def pctrend() -> dict:
    t0 = time.time()
    gate()
    pre, M, SIG, P, Z, T, td, sched, cellrows = PR.setup()
    A = C.daily_arrays(pre)
    Dm = C.ewmac_markets(A["zd"])
    n = C.book_positions(A, Dm, sched, P["ends"])
    br = C.book_returns(A, n)
    br2 = C.book_returns(A, n, cost_mult=2.0)
    dates = A["dates"]
    net = pd.Series(br["net"][0], index=dates)
    cells = ("IS", "P1", "P2", "P3", "HO", "PRE")
    S = C.cell_sharpe(net.to_numpy(), dates, cells)
    Sg = C.cell_sharpe(br["gross"][0], dates, cells)
    S2 = C.cell_sharpe(br2["net"][0], dates, cells)
    bk = dict(np.load(C.OUT / "book_nulls.npz"))
    rng = np.random.default_rng(C.SEED + 200)
    fams = {}
    for c in ("IS", "P1", "P2", "P3", "HO"):
        x = net.to_numpy()[C.in_cell(dates, c)]
        fams[c] = {"rot": bk[f"rot|{c}"], "spec": bk[f"spec|{c}"], "boot": C.boot_sharpe_centred(x, C.N_BOOT, rng)}
    lines, pv, per = _lines(S, fams)
    v = C.pctrend_verdict(S, lines)
    ho_v = ("supports" if (v["verdict"] == "supports" and S["HO"] > 0 and S["HO"] > lines["HO"][1]) else
            ("contradicts" if S["HO"] < lines["HO"][0] else "inconclusive"))
    # arms
    off = F.simulate(pre, M, SIGNAL=SIG)["net"]
    j = pd.concat({"pc": net, "v11": off}, axis=1).dropna()
    isj = C.in_cell(j.index, "IS")
    corr = float(np.corrcoef(j["pc"][isj], j["v11"][isj])[0, 1])
    scale = float(j["v11"][isj].std() / j["pc"][isj].std())
    blend = 0.5 * j["v11"] + 0.5 * scale * j["pc"]
    Sb = C.cell_sharpe(blend.to_numpy(), j.index, cells)
    Sv = C.cell_sharpe(j["v11"].to_numpy(), j.index, cells)
    s3 = C.pc_schedule(Z, P["dates"], k=3)
    b3 = C.book_returns(A, C.book_positions(A, Dm, s3, P["ends"]))
    isd = C.in_cell(dates, "IS")
    arms = {"gross": Sg, "cost2x": S2, "corr_v11_daily_IS": corr, "blend_50_50_volmatched": Sb, "v11": Sv,
            "blend_scale_note": "the PC book scaled by V11's IS vol / its own IS vol (an in-sample scalar; arm only)",
            "k3": C.cell_sharpe(b3["net"][0], dates, cells),
            "ann_vol_IS": float(np.nanstd(br["net"][0][isd], ddof=1) * math.sqrt(252)),
            "cost_per_year_IS": float(np.nanmean(br["cost"][0][isd]) * 252),
            "turnover_per_year_IS": float(np.mean(br["turn"][0][isd]) * 252),
            "max_dd_IS": float((lambda c: (c - np.maximum.accumulate(c)).min())(np.cumsum(np.nan_to_num(br["net"][0][isd]))))}
    verdicts = {"llm_in_sample": v["verdict"], "clean_holdout": ho_v}
    out = {"sharpe": S, "lines": lines, "p": pv, "per_family": per, "rule": v, "ho": {"verdict": ho_v}, "arms": arms,
           "fam_q": {c: {nm: (C.q(fams[c][nm], 0.05), C.q(fams[c][nm], 0.5), C.q(fams[c][nm], 0.95)) for nm in ("rot", "spec")}
                     for c in fams},
           "verdicts": verdicts, "decisive_p": pv["IS"]["pos"], "secs": round(time.time() - t0, 1)}
    net.to_frame("pc_book").assign(gross=br["gross"][0], cost=br["cost"][0]).to_parquet(C.guard(C.OUT / "pctrend_stream.parquet"))
    C.save("res_pctrend.json", out)
    C.log("pctrend", {c: round(S[c], 3) for c in S}, verdicts, out["secs"])
    return out


def multi() -> dict:
    a, b = C.load("res_pctsm.json"), C.load("res_pctrend.json")
    ps = {"MEC-FUT-PCTSM": a["decisive_p"], "DIR-FUT-PCTREND": b["decisive_p"]}
    out = {"decisive_p": ps, "holm": FH.holm(ps), "n_trials": {"TREND": C.n_trials("TREND"), "PROGRAM": C.n_trials("PROGRAM")}}
    C.save("res_multi.json", out)
    C.log("multi", out)
    return out


STEPS = {"pctsm": pctsm, "pctrend": pctrend, "multi": multi}

if __name__ == "__main__":
    for s in (sys.argv[1:] or list(STEPS)):
        STEPS[s]()
