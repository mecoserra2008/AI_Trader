"""AUD-BIAS-HALFLIFE run (frozen at the premise commit; refuses unless premise.json all_pass and the stream file's sha is the
registered one).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.hlaud.run [main] [arms]

main: panel 1 (BOOKX, 322 streams), IS origins 2005-01 .. 2026-03 (month ends; targets end by 2026-06-29) and HO origins
      2026-07 .. 09. dL = L_180 - L_inf, G = L_60 - L_180. Lines: the widest centred quantiles (the premise's registered pair)
      over F1 (no-information worlds, registered numbers), F2 (circular block bootstrap of origins, 6-origin blocks, 2,000
      draws, centred) and F3 (equal-accuracy pair swap in 3-origin blocks, 2,000 draws). Supports iff dL > hi and G > 0;
      contradicts iff dL < lo. DM t reported as a diagnostic only.
arms: L for every memory; the ledger's two-speed scheme (60 d for intraday / MM streams, 180 d otherwise) vs full memory; the
      family-mean shrinkage target; cross-sectional Spearman per origin; per family; per period (2005-09, 2010-18, 2019-26H1);
      30- and 365-day targets; panel 2 (V11's 46 per-market weekly sleeves, ROBTIME's feed with the engine's live flags) and
      panel 3 (spec A's Bybit-only stream, coin x side, R per exit day; entry after 180 days) with their own F2 / F3 lines.
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import common as C

N_B = 2000
PERIODS = {"2005-09": ("2005-01-01", "2009-12-31"), "2010-18": ("2010-01-01", "2018-12-31"), "2019-26H1": ("2019-01-01", "2026-06-30")}


def gate() -> dict:
    pr = C.load("premise.json")
    if not pr.get("all_pass"):
        raise SystemExit(f"HLAUD: premise checks failed: {[k for k, v in pr['checks'].items() if not v]}")
    if C.sha16_file(C.ROOT / "data" / "research" / "bookx" / "streams.parquet") != pr["registered"]["bookx_sha16"]:
        raise SystemExit("HLAUD: bookx/streams.parquet changed since the premise (RB-1)")
    if C.sha16_file(C.SLEEVE) != pr["registered"]["sleeve_sha16"]:
        raise SystemExit("HLAUD: the weekly sleeve changed since the premise (RB-1)")
    return pr


def qpair(pr: dict) -> tuple[float, float]:
    return (0.05, 0.95) if pr["quantiles"] == "q050_q950" else (0.025, 0.975)


def lines_for(s: dict, f1: dict | None, plo: float, phi: float, rng, boot_block: int = C.BOOT_BLOCK_O, swap_block: int = C.SWAP_BLOCK_O,
              c0: float = 0.0):
    """Lines = c0 (the registered no-information centre; premise fix 6) + the widest centred quantile over the families.
    p = the larger one-sided tail probability of dL - c0 under the run-time families."""
    f2 = C.boot_F2(s["sd_o"], s["n_o"], N_B, rng, block=boot_block)
    f3 = C.swap_F3(s["sd_o"], s["n_o"], N_B, rng, block=swap_block)
    fam = {"F2_boot": {"lo": C.q(f2, plo), "hi": C.q(f2, phi)}, "F3_swap": {"lo": C.q(f3, plo), "hi": C.q(f3, phi)}}
    if f1 is not None:
        fam["F1_registered"] = {"lo": f1["lo"], "hi": f1["hi"]}
    lo, hi = c0 + min(v["lo"] for v in fam.values()), c0 + max(v["hi"] for v in fam.values())
    x = s["dL"] - c0
    p_hi = float(max(np.mean(f2 >= x), np.mean(f3 >= x)))
    p_lo = float(max(np.mean(f2 <= x), np.mean(f3 <= x)))
    return {"families": fam, "centre": c0, "lo": lo, "hi": hi, "p_upper_runtime": p_hi, "p_lower_runtime": p_lo}


def summary(s: dict) -> dict:
    return {"L": dict(zip(C.HNAMES, s["L"].tolist())), "dL": s["dL"], "G": s["G"], "n_pairs": s["n_pairs"], "n_orig": s["n_orig"],
            "dm_t_diagnostic": C.dm_t(s["sd_o"], s["n_o"])}


def panel_run(P: C.Panel, D: dict, f1: dict | None, plo: float, phi: float, rng, boot_block=C.BOOT_BLOCK_O, min_orig=C.MIN_K_ORIG, c0: float = 0.0) -> tuple[dict, np.ndarray, np.ndarray]:
    K, nc = C.walk_k(D["F"], D["Y"], D["E"], D["od"], D["tend"], min_orig=min_orig)
    e2 = C.errors(D, K)
    out = {}
    for seg in ("is", "ho"):
        m = D[seg] & np.isfinite(K).all(0)
        if not m.any():
            continue
        s = C.seg_stats(e2, m)
        r = summary(s)
        if s["n_orig"] >= 2:
            ln = lines_for(s, f1 if seg == "is" else None, plo, phi, rng, boot_block=boot_block if seg == "is" else 1,
                           swap_block=C.SWAP_BLOCK_O if seg == "is" else 1, c0=c0)
            r.update(ln)
            r["verdict"] = C.verdict(s["dL"], s["G"], ln["lo"], ln["hi"])
        out[seg] = r
    out["k_last_is"] = dict(zip(C.HNAMES, K[:, np.where(D["is"])[0][-1]].tolist()))
    return out, K, e2


def main() -> dict:
    t0 = time.time()
    pr = gate()
    plo, phi = qpair(pr)
    rng = np.random.default_rng(C.SEED + 1)
    P = C.load_bookx()
    D = C.design(P)
    res, K, e2 = panel_run(P, D, pr["registered_F1_lines"], plo, phi, rng, c0=pr["registered_null_centre"])
    res["quantiles"] = [plo, phi]
    res["first_scored"] = D["od"][D["is"] & np.isfinite(K).all(0)][0]
    C.save("res_main.json", res)
    np.savez_compressed(C.guard(C.OUT / "main_e2.npz"), e2=e2.astype(np.float32), od=D["od"].asi8, is_=D["is"], ho=D["ho"])
    C.log("[main]", {k: (v.get("dL"), v.get("G"), v.get("lo"), v.get("hi"), v.get("verdict")) for k, v in res.items() if k in ("is", "ho")},
          f"{time.time() - t0:.0f}s")
    return res


def arms() -> dict:
    t0 = time.time()
    pr = gate()
    plo, phi = qpair(pr)
    rng = np.random.default_rng(C.SEED + 2)
    P = C.load_bookx()
    D = C.design(P)
    K, _ = C.walk_k(D["F"], D["Y"], D["E"], D["od"], D["tend"])
    e2 = C.errors(D, K)
    sc = np.isfinite(K).all(0)
    out = {}
    # two-speed (the ledger's scheme) vs full memory
    F2s = np.where(P.fast[None, :], D["F"][C.I60], D["F"][C.I180])
    Ftw = np.stack([F2s, D["F"][C.IINF]])
    Kt, _ = C.walk_k(Ftw, D["Y"], D["E"], D["od"], D["tend"])
    et = (D["Y"][None] - Kt[:, :, None] * Ftw) ** 2
    okt = D["E"] & np.isfinite(Kt).all(0)[:, None] & D["is"][:, None] & sc[:, None]
    out["two_speed"] = {"L_two_speed": float(et[0][okt].mean()), "L_inf": float(et[1][okt].mean()),
                        "d": float(et[0][okt].mean() - et[1][okt].mean()), "n_fast": int(P.fast.sum())}
    sdo = np.where(okt, et[0] - et[1], 0).sum(1)
    no = okt.sum(1)
    m = no > 0
    out["two_speed"].update({k: v for k, v in lines_for({"sd_o": sdo[m], "n_o": no[m], "dL": out["two_speed"]["d"]}, None, plo, phi, rng).items()
                             if k in ("lo", "hi", "p_upper_runtime", "p_lower_runtime")})
    # family-mean shrinkage target
    base = C.fam_base(D["Y"], D["E"], P.fam, D["od"], D["tend"])
    Kb, _ = C.walk_k(D["F"], D["Y"], D["E"], D["od"], D["tend"], base=base)
    eb = C.errors(D, Kb, base=base)
    sb = C.seg_stats(eb, D["is"] & np.isfinite(Kb).all(0) & sc)
    out["shrink_family_mean"] = summary(sb)
    out["shrink_family_mean"].update({k: v for k, v in lines_for(sb, None, plo, phi, rng).items() if k in ("lo", "hi")})
    # rank arm
    rk = {}
    for h, nm in enumerate(C.HNAMES):
        rr = []
        for o in np.where(D["is"] & sc)[0]:
            e = D["E"][o]
            if e.sum() >= 10:
                rr.append(spearmanr(D["F"][h, o, e], D["Y"][o, e]).statistic)
        rk[nm] = float(np.nanmean(rr))
    out["rank_mean_spearman"] = rk
    # per family and per period
    fam = {}
    for f in np.unique(P.fam):
        cols = P.fam == f
        E = np.isfinite(e2[0]) & (D["is"] & sc)[:, None] & cols[None, :]
        if E.sum() >= 200:
            fam[str(f)] = {"dL": float(e2[C.I180][E].mean() - e2[C.IINF][E].mean()), "G": float(e2[C.I60][E].mean() - e2[C.I180][E].mean()),
                           "n": int(E.sum())}
    out["by_family"] = fam
    per = {}
    for k, (a, b) in PERIODS.items():
        mm = (D["od"] >= pd.Timestamp(a)) & (D["tend"] <= pd.Timestamp(b) + pd.Timedelta(days=90)) & D["is"] & sc
        s = C.seg_stats(e2, mm)
        per[k] = summary(s)
    out["by_period"] = per
    # other horizons
    for td in (30, 365):
        Dt = C.design(P, tgt_days=td)
        Ktt, _ = C.walk_k(Dt["F"], Dt["Y"], Dt["E"], Dt["od"], Dt["tend"])
        s = C.seg_stats(C.errors(Dt, Ktt), Dt["is"] & np.isfinite(Ktt).all(0))
        out[f"target_{td}d"] = summary(s)
        out[f"target_{td}d"].update({k: v for k, v in lines_for(s, None, plo, phi, rng, boot_block=max(2, 2 * td // 30)).items() if k in ("lo", "hi")})
    del D, e2, K
    # panel 2: V11 per-market weekly sleeves
    lv = np.load(C.OUT / "sleeve_live.npz")
    P2 = C.load_sleeve(lv["live"])
    D2 = C.design(P2)
    out["panel2_v11_sleeves"], _, _ = panel_run(P2, D2, None, plo, phi, rng)
    # panel 3: Bybit-only
    P3 = C.load_bystream()
    D3 = C.design(P3, first_month=C.BY_IS_M0, hist=C.BY_HIST, min_nz=C.BY_MIN_NZ)
    D3["is"] = (D3["od"] >= C.BY_IS_M0) & (D3["od"] <= C.IS_M[1]) & (D3["tend"] < C.CUT)
    out["panel3_bystream"], _, _ = panel_run(P3, D3, None, plo, phi, rng, boot_block=3, min_orig=3)
    out["panel3_bystream"]["note"] = "k_h needs 3 completed origins here (12 elsewhere): the stream starts 2024-07 and units enter after 180 days"
    C.save("res_arms.json", out)
    C.log("[arms]", f"{time.time() - t0:.0f}s")
    return out


if __name__ == "__main__":
    for st in (sys.argv[1:] or ["main"]):
        {"main": main, "arms": arms}[st]()
