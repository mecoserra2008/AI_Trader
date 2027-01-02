"""ROBTIME run (frozen at the premise commit; refuses unless premise.json passed and the sleeve file is unchanged).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.robtime.run trait filter

trait: TRT-FUT-TRENDPERSIST. R = mean over the six 3-year transitions of the Spearman rho of consecutive blocks' per-market
  Sharpes (live >= 100 weeks in both blocks). Lines: widest of the registered PERM and AR0 families (premise_tworlds.npz, raw)
  and the real data's centred week bootstrap (2,000 draws, 13-week mean blocks within blocks). IS supports iff R > 0 and R > hi;
  contradicts iff R < lo. HO (2023-25 vs 2026-07 .. 12, >= 20 live weeks): supports iff IS supports and rho_HO > 0 and > hi_HO;
  contradicts iff rho_HO < lo_HO. Arms (no verdict weight): within-class (class-block demeaned), 2- and 5-year blocks, the
  2026H1 stub, per class, gross of costs (the engine with zero costs).
filter: OVL-V11-PERSISTFILT, run only if the trait's IS reading is not 'contradicts'. D per cell vs V11; lines = widest of the
  registered RX / RXC placebo families (raw and centred) and the real pair's centred week bootstrap; v11hrp's verdict rules.
  Arms: no tau re-fit; V11's full-universe signals kept (only the traded set changes).
"""

from __future__ import annotations

import dataclasses
import sys
import time

import numpy as np
import pandas as pd

from ai_trader.research.v11u import fastv11 as F

from . import common as C
from . import premise as P


def gate() -> dict:
    pr = C.load("premise.json")
    if not pr.get("all_pass"):
        raise SystemExit(f"ROBTIME: premise checks failed (RB-1): {[k for k, v in pr['checks'].items() if not v]}")
    if C.sha16_file(C.SLEEVE) != pr["registered"]["sleeve_sha16"]:
        raise SystemExit("ROBTIME: the weekly sleeve changed since the premise (RB-1)")
    return pr


def p_upper(R: float, *fams) -> float:
    return max(float((np.sum(np.asarray(f) >= R) + 1) / (len(f) + 1)) for f in fams)


def p_lower(R: float, *fams) -> float:
    return max(float((np.sum(np.asarray(f) <= R) + 1) / (len(f) + 1)) for f in fams)


def trait() -> dict:
    t0 = time.time()
    pr = gate()
    A = dict(np.load(C.OUT / "premise_tworlds.npz"))
    pre, M, SIG = C.base()
    W0 = pd.read_parquet(C.SLEEVE)
    names46 = list(W0.columns)
    kk = [pre.names.index(n) for n in names46]
    cls = np.array([pre.cls[k] for k in kk])
    mondays = pd.DatetimeIndex(W0.index)
    uni = C.universe(pre, M, SIG)
    Lv = C.weekly_live(pre.dates, uni[:, kk], names46, mondays)
    Wv, Lvv = W0.to_numpy(float), Lv.to_numpy(bool)
    D = P.designs(mondays)
    rng = np.random.default_rng(C.SEED + 11)
    res = {"version": C.VERSION}
    # ---------------------------------------------------------------- primary (B3) and HO
    S3 = C.block_sharpes(Wv, Lvv, D["B3"][0], C.MIN_LIVE3)
    r3 = C.rhos(S3)
    R = float(np.nanmean(r3))
    bs = C.boot_stats(Wv, Lvv, D["B3"][0], C.MIN_LIVE3, C.N_BOOT, rng)
    bc = bs - np.median(bs)
    perm, ar0 = A["B3__perm"], A["B3__ar0"]
    L3 = {"lo": min(C.q(perm, 0.05), C.q(ar0, 0.05), C.q(bc, 0.05)), "hi": max(C.q(perm, 0.95), C.q(ar0, 0.95), C.q(bc, 0.95)),
          "perm": (C.q(perm, 0.05), C.q(perm, 0.5), C.q(perm, 0.95)), "ar0": (C.q(ar0, 0.05), C.q(ar0, 0.5), C.q(ar0, 0.95)),
          "boot_centred": (C.q(bc, 0.05), C.q(bc, 0.95)), "boot_raw": (C.q(bs, 0.05), C.q(bs, 0.5), C.q(bs, 0.95))}
    v_is = C.trait_verdict(R, L3)
    SH = P.sharpes_of(Wv, Lvv, D["HO"][0], None)
    rho_ho = float(C.rhos(SH)[0])
    elig = np.isfinite(SH)
    bh = np.empty(C.N_BOOT)
    for j in range(C.N_BOOT):
        idx = [C.sb_index(int(m.sum()), C.BOOT_BLOCK_W, rng) for m in D["HO"][0]]
        bh[j] = C.stat(C.block_sharpes(Wv, Lvv, D["HO"][0], 0, elig=elig, idx=idx))
    bhc = bh - np.median(bh)
    ph, ah = A["HO__perm"], A["HO__ar0"]
    LH = {"lo": min(C.q(ph, 0.05), C.q(ah, 0.05), C.q(bhc, 0.05)), "hi": max(C.q(ph, 0.95), C.q(ah, 0.95), C.q(bhc, 0.95)),
          "perm": (C.q(ph, 0.05), C.q(ph, 0.5), C.q(ph, 0.95)), "ar0": (C.q(ah, 0.05), C.q(ah, 0.5), C.q(ah, 0.95)),
          "boot_centred": (C.q(bhc, 0.05), C.q(bhc, 0.95))}
    if v_is == "supports" and rho_ho > 0 and rho_ho > LH["hi"]:
        v_ho = "supports"
    elif rho_ho < LH["lo"]:
        v_ho = "contradicts"
    else:
        v_ho = "inconclusive"
    res["primary"] = {"R": R, "rhos": r3.tolist(), "n_per_transition": [int((np.isfinite(S3[b]) & np.isfinite(S3[b + 1])).sum()) for b in range(6)],
                      "lines": L3, "verdict_is": v_is, "p_hi": p_upper(R, perm, ar0), "p_lo": p_lower(R, perm, ar0),
                      "p_boot_le0": float(np.mean(bs <= 0)),
                      "block_sharpe_dispersion": [float(np.nanstd(S3[b])) for b in range(S3.shape[0])],
                      "block_sharpe_median": [float(np.nanmedian(S3[b])) for b in range(S3.shape[0])],
                      "share_positive_per_block": [float(np.nanmean(S3[b][np.isfinite(S3[b])] > 0)) for b in range(S3.shape[0])]}
    res["ho"] = {"rho": rho_ho, "n": int((elig[0] & elig[1]).sum()), "lines": LH, "verdict_ho": v_ho, "p_hi": p_upper(rho_ho, ph, ah)}
    # ---------------------------------------------------------------- arms
    arms = {}
    Sw = C.demean_class(S3, cls)
    Rw = C.stat(Sw)
    bw = C.boot_stats(Wv, Lvv, D["B3"][0], C.MIN_LIVE3, 500, rng, within_cls=cls)
    bwc = bw - np.median(bw)
    pw_, aw_ = A["B3__perm_w"], A["B3__ar0_w"]
    Lw = {"lo": min(C.q(pw_, 0.05), C.q(aw_, 0.05), C.q(bwc, 0.05)), "hi": max(C.q(pw_, 0.95), C.q(aw_, 0.95), C.q(bwc, 0.95))}
    arms["within_class"] = {"R": Rw, "rhos": C.rhos(Sw).tolist(), "lines": Lw, "reading": C.trait_verdict(Rw, Lw), "p_hi": p_upper(Rw, pw_, aw_)}
    for k in ("B2", "B5", "STUB"):
        masks, ml = D[k]
        S = P.sharpes_of(Wv, Lvv, masks, ml)
        Rk = C.stat(S)
        pk, ak = A[f"{k}__perm"], A[f"{k}__ar0"]
        Lk = {"lo": min(C.q(pk, 0.05), C.q(ak, 0.05)), "hi": max(C.q(pk, 0.95), C.q(ak, 0.95))}
        arms[k] = {"R": Rk, "rhos": C.rhos(S).tolist(), "lines": Lk, "reading": C.trait_verdict(Rk, Lk), "p_hi": p_upper(Rk, pk, ak)}
    pc = {}
    for c in sorted({k.split("__perm_c_")[1] for k in A if "__perm_c_" in k}):
        rc = P.class_rho(S3, cls, c)
        pp, aa = A[f"B3__perm_c_{c}"], A[f"B3__ar0_c_{c}"]
        Lc = {"lo": min(C.q(pp, 0.05), C.q(aa, 0.05)), "hi": max(C.q(pp, 0.95), C.q(aa, 0.95))}
        pc[c] = {"R": rc, "n_markets": int((cls == c).sum()), "lines": Lc, "reading": C.trait_verdict(rc, Lc)}
    arms["per_class"] = pc
    # gross of costs: the engine with zero costs (its own positions), same weeks and live flags
    pre0 = dataclasses.replace(pre, cost_side=np.zeros_like(pre.cost_side))
    o0 = F.simulate(pre0, M, SIGNAL=SIG, keep_inst=True)
    Wg = C.weekly_from_inst(o0["inst"][names46], mondays).to_numpy(float)
    del o0, pre0
    Sg = C.block_sharpes(Wg, Lvv, D["B3"][0], C.MIN_LIVE3)
    Rg = C.stat(Sg)
    arms["gross"] = {"R": Rg, "rhos": C.rhos(Sg).tolist(), "lines_as_primary": {"lo": L3["lo"], "hi": L3["hi"]},
                     "reading": C.trait_verdict(Rg, L3), "median_block_sharpe": [float(np.nanmedian(Sg[b])) for b in range(7)]}
    res["arms"] = arms
    res["verdicts"] = {"llm_in_sample": v_is, "clean_holdout": v_ho}
    res["elapsed_s"] = round(time.time() - t0)
    C.save("res_trait.json", res)
    C.log("trait", {"R": R, "rhos": [round(x, 3) for x in r3], "lines": (round(L3["lo"], 3), round(L3["hi"], 3)), "verdict": v_is,
                    "p_hi": res["primary"]["p_hi"]})
    C.log("ho", res["ho"])
    C.log("arms", {k: (round(v["R"], 3), v["reading"]) for k, v in arms.items() if k != "per_class"},
          {c: (round(v["R"], 3), v["reading"]) for c, v in pc.items()})
    return res


def filter_() -> dict:
    t0 = time.time()
    pr = gate()
    tr = C.load("res_trait.json")
    if tr["verdicts"]["llm_in_sample"] == "contradicts":
        out = {"skipped": True, "reason": "TRT-FUT-TRENDPERSIST contradicts (spec: if it contradicts, skip)"}
        C.save("res_filter.json", out)
        C.log("filter skipped", out)
        return out
    from ai_trader.research.v11cap import common as VK

    pre, M, SIG = C.base()
    W0 = pd.read_parquet(C.SLEEVE)
    names46 = list(W0.columns)
    kk = [pre.names.index(n) for n in names46]
    cls = np.array([pre.cls[k] for k in kk])
    uni = C.universe(pre, M, SIG)
    Lv = C.weekly_live(pre.dates, uni[:, kk], names46, pd.DatetimeIndex(W0.index))
    sch = C.filter_schedule(W0, Lv, pre.dates, uni[:, kk])
    off = F.simulate(pre, M, SIGNAL=SIG)["net"]
    target = pr["registered"]["target_p1_vol"]
    drops = {Y: P.expand(d["drop"], kk, len(pre.names)) for Y, d in sch.items()}
    s, m = C.filtered_stream(pre, M, drops, target)
    cells = C.d_cells(s, off)
    ff = np.load(C.OUT / "premise_fworlds.npz")
    FA = {k: ff[f"{k}_D"] for k in ("rx", "rxc")}
    bf = C.boot_family(s, off, B=C.N_BOOT, seed=C.SEED + 5)
    lines = {}
    for i, c in enumerate(C.CELLS):
        fam = {}
        for k, a in FA.items():
            fam[f"{k}_raw"] = a[:, i]
            fam[f"{k}_c"] = a[:, i] - np.median(a[:, i])
        pl = C.trait_lines(fam)
        bb = np.r_[bf[c]["plus"], bf[c]["minus"]]
        lines[c] = {"lo": min(pl["lo"], C.q(bb, 0.05)), "hi": max(pl["hi"], C.q(bb, 0.95)), "placebo_lo": pl["lo"], "placebo_hi": pl["hi"],
                    "boot_lo": C.q(bb, 0.05), "boot_hi": C.q(bb, 0.95)}
    v_is = C.verdict_is(cells, lines)
    v_ho = C.verdict_ho(v_is, cells, lines)
    p = {}
    for i, c in enumerate(C.CELLS):
        d = cells[c]["D"]
        p[c] = {"p_hi": max(float((np.sum(FA[k][:, i] >= d) + 1) / (len(FA[k]) + 1)) for k in FA),
                "p_lo": max(float((np.sum(FA[k][:, i] <= d) + 1) / (len(FA[k]) + 1)) for k in FA)}
    from ai_trader.research.v11u import common as VC

    perf = {"filtered": {c: {"sharpe": cells[c]["sa"]} for c in C.CELLS}, "v11": {c: {"sharpe": cells[c]["sb"]} for c in C.CELLS}}
    for nm, x in (("filtered", s), ("v11", off)):
        for c in ("IS", "HO"):
            xx = x[C.cell_rows(x.index, c)].dropna()
            eq = np.cumprod(1 + xx.to_numpy())
            perf[nm][c].update({"ann_vol": float(xx.std(ddof=1) * C.SQ), "max_dd": float((1 - eq / np.maximum.accumulate(eq)).max()),
                                "cost_frac": float(s.attrs.get("cost_frac", np.nan)) if nm == "filtered" else None})
    jj = pd.concat([s, off], axis=1, join="inner").dropna().loc[C.IS0:C.IS1]
    arms = {}
    s_nr = VK.simulate_c(pre, C.mask_of(pre.dates, M, drops), F.signals(pre, C.mask_of(pre.dates, M, drops)))
    arms["no_tau_refit"] = {"cells": C.d_cells(s_nr, off)}
    s_fs = VK.simulate_c(pre, C.mask_of(pre.dates, M, drops), SIG, tau_mult=m)
    arms["full_universe_signals"] = {"cells": C.d_cells(s_fs, off)}
    for k in arms:
        arms[k]["reading_is"] = C.verdict_is(arms[k]["cells"], lines)
    fp = {Y: {"n_dropped": int(d["drop"].sum()), "by_class": {c: int((d["drop"] & (cls == c)).sum()) for c in sorted(set(cls))},
              "dropped": [names46[i] for i in np.flatnonzero(d["drop"])]} for Y, d in sch.items()}
    out = {"version": C.VERSION, "cells": cells, "lines": lines, "verdicts": {"llm_in_sample": v_is, "clean_holdout": v_ho}, "p": p,
           "tau_mult": m, "corr_IS": float(np.corrcoef(jj.iloc[:, 0], jj.iloc[:, 1])[0, 1]), "perf": perf, "arms": arms, "schedule": fp,
           "vs_v11_cost_frac": float(VK.simulate_c(pre, M, SIG).attrs.get("cost_frac", np.nan)), "elapsed_s": round(time.time() - t0)}
    C.save("res_filter.json", out)
    C.log("filter", {c: round(cells[c]["D"], 3) for c in C.CELLS}, {c: (round(lines[c]["lo"], 3), round(lines[c]["hi"], 3)) for c in C.CELLS},
          out["verdicts"], p["IS"], m)
    C.log("arms", {k: ({c: round(v["cells"][c]["D"], 3) for c in C.CELLS}, v["reading_is"]) for k, v in arms.items()})
    return out


STEPS = {"trait": trait, "filter": filter_}

if __name__ == "__main__":
    for step in sys.argv[1:]:
        C.log("step", step)
        STEPS[step]()
