"""TRT-BASISCTR: is each coin's printed basis centre persistent beyond turnover?

TRT-BASISSD's reader, split and eligibility (microrep.premise.xs_files / basis_values): every first-seen
research/desk/<date>/<HHMM>/xs.json, Part A = snapshots 2026-12-06 .. 12-17, Part B = 12-18 .. 2026-12-29 20:00 UTC (by the
snapshot directory's time); crypto tokens with >= 100 basis prints in each part and finite mean ln turnover_24h_usd.
centre_p = the median of basis_bp.mark_index (1e4 ln(mark / index), xs.basis_bp) over the part's snapshots; turnover_p = the
mean ln turnover. Partial Spearman of centre_A and centre_B given the ranks of turnover_A and turnover_B
(v1ccost.common.trait_test: permutation p over 2,000 permutations of the B residuals; Fisher z SE 1 / sqrt(n - 5)).
Supports iff p_perm < 0.05, rho >= 0.5 and the Fisher 90 % lower bound > 0.3; contradicts iff the Fisher p of rho < 0.3 is
< 0.05. Analytic companion: the Fisher p of rho > 0.3. Reported: raw Spearman; the mean as the centre; TradFi tokens
(descriptive); Part B flag counts of a per-coin rule centred on centre_A vs centred on 0 (both scaled by sd_A, k matching
Part A's flat-25 bp flag rate as TRT-BASISSD); the cross-token spread of centre_A against the median sd_A.
"""

from __future__ import annotations

import json
import math

import numpy as np
from scipy.stats import norm, spearmanr

from ai_trader.research.xvbasis import common as C


def eligible(vA: dict, vB: dict) -> tuple[list[str], list[str]]:
    elig = sorted(s for s in vA if s in vB and vA[s]["cls"] == "crypto" and len(vA[s]["b"]) >= 100 and len(vB[s]["b"]) >= 100
                  and np.isfinite(np.nanmean(vA[s]["lt"])) and np.isfinite(np.nanmean(vB[s]["lt"])))
    tf = sorted(s for s in vA if s in vB and vA[s]["cls"] != "crypto" and len(vA[s]["b"]) >= 100 and len(vB[s]["b"]) >= 100)
    return elig, tf


def read_parts():
    from ai_trader.research.microrep.premise import basis_values, xs_files

    files = xs_files(C.BS_A[0], C.BS_B[1])
    A = [f for f in files if f[0] < C.BS_A[1]]
    B = [f for f in files if f[0] >= C.BS_B[0]]
    return A, B, basis_values(A), basis_values(B)


def ctr_rule(r: dict) -> dict:
    """Registered rule on a trait_test output: pass = p_perm < 0.05, rho >= 0.5, Fisher lb90 > 0.3; contra = Fisher p(rho <
    0.3) < 0.05. Adds the analytic companion p(rho > 0.3)."""
    if r.get("rho") is None:
        return r | {"pass_rule": False, "contra_rule": False, "p_gt_h0_fisher": None}
    n = r["n"]
    se = 1.0 / math.sqrt(max(n - 5, 1))
    z = math.atanh(max(min(r["rho"], 0.999999), -0.999999))
    p_h0 = float(norm.sf((z - math.atanh(C.RHO_H0)) / se))
    lo90 = r["fisher_lo95"]                 # trait_test labels its 90 % band lo95 / hi95 (MICROREP mistake 5)
    ok = bool(r["p_perm"] < 0.05 and r["rho"] >= C.RHO_MAT and lo90 > C.RHO_H0)
    return r | {"fisher_lo90": lo90, "fisher_hi90": r["fisher_hi95"], "p_gt_h0_fisher": p_h0, "pass_rule": ok, "contra_rule": bool(r["p_lt_rho_min_fisher"] < 0.05)}


def run() -> dict:
    from ai_trader.research.v1ccost.common import trait_test

    pr = C.gate()
    A, B, vA, vB = read_parts()
    elig, tf = eligible(vA, vB)
    if elig != pr["b_basissd"]["eligible_crypto"]:
        raise SystemExit("TRT-BASISCTR: eligible tokens differ from the premise (RB-1)")
    cA = np.array([np.median(vA[s]["b"]) for s in elig])
    cB = np.array([np.median(vB[s]["b"]) for s in elig])
    tA = np.array([np.nanmean(vA[s]["lt"]) for s in elig])
    tB = np.array([np.nanmean(vB[s]["lt"]) for s in elig])
    r = ctr_rule(trait_test(cA, cB, tA, tB, seed=C.SEED, rho_min=C.RHO_H0))
    mA = np.array([np.mean(vA[s]["b"]) for s in elig])
    mB = np.array([np.mean(vB[s]["b"]) for s in elig])
    r_mean = ctr_rule(trait_test(mA, mB, tA, tB, seed=C.SEED + 1, rho_min=C.RHO_H0))
    sdA = np.array([np.std(vA[s]["b"], ddof=1) for s in elig])
    # flags in B: centred on centre_A vs on 0, both scaled by sd_A; k matches Part A's flat-25 rate (TRT-BASISSD's k)
    rateA = float(np.mean(np.concatenate([np.abs(vA[s]["b"]) >= 25 for s in elig])))
    zA = np.concatenate([np.abs((np.array(vA[s]["b"]) - np.median(vA[s]["b"])) / max(np.std(vA[s]["b"], ddof=1), 1e-9)) for s in elig])
    k = float(np.quantile(zA, 1 - rateA)) if rateA > 0 else None
    fl_c = {s: int(np.sum(np.abs((np.array(vB[s]["b"]) - np.median(vA[s]["b"])) / max(np.std(vA[s]["b"], ddof=1), 1e-9)) >= k)) for s in elig} if k else {}
    fl_0 = {s: int(np.sum(np.abs(np.array(vB[s]["b"]) / max(np.std(vA[s]["b"], ddof=1), 1e-9)) >= k)) for s in elig} if k else {}
    nB = sum(len(vB[s]["b"]) for s in elig)
    top5 = lambda d: sorted(d, key=lambda s: -d[s])[:5]  # noqa: E731
    tf_rho = None
    if len(tf) >= 5:
        tf_rho = float(spearmanr([np.median(vA[s]["b"]) for s in tf], [np.median(vB[s]["b"]) for s in tf]).statistic)
    out = {"verdict": "supports" if r["pass_rule"] else "contradicts" if r["contra_rule"] else "inconclusive", "pass_": r["pass_rule"], "contra": r["contra_rule"],
           "decisive_p": r["p_perm"], "decisive_p_analytic": r["p_gt_h0_fisher"], "test": r, "mean_centre_arm": r_mean, "n_tokens": len(elig),
           "snapshots": {"A": len(A), "B": len(B)},
           "centre_bp": {"A_median_over_tokens": float(np.median(cA)), "B_median_over_tokens": float(np.median(cB)),
                         "A_iqr": [float(np.percentile(cA, 25)), float(np.percentile(cA, 75))], "B_iqr": [float(np.percentile(cB, 25)), float(np.percentile(cB, 75))],
                         "A_sd_over_tokens": float(np.std(cA, ddof=1)), "median_sd_A": float(np.median(sdA))},
           "per_token": {s: {"cA": float(a), "cB": float(b), "sdA": float(d), "lnTA": float(x), "lnTB": float(y)} for s, a, b, d, x, y in zip(elig, cA, cB, sdA, tA, tB, strict=True)},
           "flags_B_descriptive": {"k": k, "rate_A_flat25": rateA, "prints_B": nB, "centred_on_centre_A": int(sum(fl_c.values())), "centred_on_0": int(sum(fl_0.values())),
                                   "top5_share_centre_A": float(sum(fl_c[s] for s in top5(fl_c)) / max(sum(fl_c.values()), 1)) if fl_c else None,
                                   "top5_share_0": float(sum(fl_0[s] for s in top5(fl_0)) / max(sum(fl_0.values()), 1)) if fl_0 else None},
           "tradfi_descriptive": {"n": len(tf), "spearman_centre": tf_rho},
           "basisprint_void_flag": not pr["c_basisprint"]["pass"]}
    C.save("res_ctr.json", out)
    return out


if __name__ == "__main__":
    r = run()
    print(json.dumps(C.jsonable({k: r[k] for k in ("verdict", "n_tokens", "snapshots", "centre_bp", "flags_B_descriptive", "tradfi_descriptive")}
                                | {"test": {k: r["test"][k] for k in ("rho", "rho_raw_spearman", "p_perm", "fisher_lo90", "p_gt_h0_fisher", "pass_rule", "contra_rule")}}), indent=1))
