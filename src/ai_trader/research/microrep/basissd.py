"""TRT-BASISSD: is the dispersion of a coin's printed basis a persistent coin trait beyond turnover?

Per crypto token and part (A: snapshots 2026-12-06 .. 12-17, B: 12-18 .. 2026-12-29 20:00 UTC, by the snapshot directory's
time; every research/desk/<date>/<HHMM>/xs.json, read one file at a time, equal to origin's blob: premise g): sd_p = the
sample sd of basis_bp.mark_index over the part's snapshots; turnover_p = the mean of ln turnover_24h_usd. Tokens with >= 100
basis prints in each part. Partial Spearman of sd_A and sd_B given the ranks of turnover_A and turnover_B (v1ccost.common
.trait_test: permutation p over 2,000 permutations of the B residuals, Fisher z SE 1 / sqrt(n - 5)); supports iff p_perm <
0.05 and rho >= 0.3; contradicts iff the Fisher p of rho < 0.3 is < 0.05. Reported: raw Spearman, the TradFi tokens
(descriptive), the flag counts under |basis| >= 25 bp and under a per-coin |basis - centre_A| / sd_A >= k (k matching the
pooled flag rate in A; descriptive, Part B counts).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.microrep.basissd
"""

from __future__ import annotations

import json

import numpy as np

from ai_trader.research.microrep import common as C
from ai_trader.research.microrep.premise import basis_values, xs_files


def run() -> dict:
    from ai_trader.research.v1ccost.common import trait_test

    pr = C.gate()
    files = xs_files(C.BS_A[0], C.BS_B[1])
    A = [f for f in files if f[0] < C.BS_A[1]]
    B = [f for f in files if f[0] >= C.BS_B[0]]
    vA, vB = basis_values(A), basis_values(B)
    elig = pr["g_basis"]["eligible_crypto"]
    sdA = np.array([np.std(vA[s]["b"], ddof=1) for s in elig])
    sdB = np.array([np.std(vB[s]["b"], ddof=1) for s in elig])
    tA = np.array([np.nanmean(vA[s]["lt"]) for s in elig])
    tB = np.array([np.nanmean(vB[s]["lt"]) for s in elig])
    r = trait_test(sdA, sdB, tA, tB, seed=C.SEED, rho_min=C.RHO_MIN_BASIS)
    # descriptive: flags in B under the flat 25 bp rule vs a per-coin rule calibrated on A's pooled flag rate
    allA = np.concatenate([np.abs(vA[s]["b"]) >= 25 for s in elig])
    rateA = float(allA.mean())
    zA = np.concatenate([np.abs((np.array(vA[s]["b"]) - np.median(vA[s]["b"])) / max(np.std(vA[s]["b"], ddof=1), 1e-9)) for s in elig])
    k = float(np.quantile(zA, 1 - rateA)) if rateA > 0 else None
    flat_B = {s: int(np.sum(np.abs(vB[s]["b"]) >= 25)) for s in elig}
    coin_B = {s: int(np.sum(np.abs((np.array(vB[s]["b"]) - np.median(vA[s]["b"])) / max(np.std(vA[s]["b"], ddof=1), 1e-9)) >= k)) for s in elig} if k else {}
    top5 = lambda d: sorted(d, key=lambda s: -d[s])[:5]  # noqa: E731
    tf = pr["g_basis"]["eligible_tradfi"]
    tf_rho = None
    if len(tf) >= 5:
        from scipy.stats import spearmanr

        tf_rho = float(spearmanr([np.std(vA[s]["b"], ddof=1) for s in tf], [np.std(vB[s]["b"], ddof=1) for s in tf]).statistic)
    out = {"verdict": "supports" if r["pass"] else "contradicts" if r["contra"] else "inconclusive", "pass_": r["pass"], "contra": r["contra"],
           "decisive_p": r["p_perm"], "decisive_p_analytic": r["p_fisher"], "test": r, "n_tokens": len(elig),
           "snapshots": {"A": len(A), "B": len(B)}, "median_sd_bp": {"A": float(np.median(sdA)), "B": float(np.median(sdB))},
           "per_token": {s: {"sdA": float(a), "sdB": float(b), "lnTA": float(x), "lnTB": float(y), "nA": len(vA[s]["b"]), "nB": len(vB[s]["b"])}
                         for s, a, b, x, y in zip(elig, sdA, sdB, tA, tB, strict=True)},
           "flags_descriptive": {"rate_A_flat25": rateA, "k_matching_rate_A": k, "B_flat25_total": int(sum(flat_B.values())),
                                 "B_per_coin_total": int(sum(coin_B.values())), "B_flat25_top5": top5(flat_B),
                                 "B_flat25_top5_share": float(sum(flat_B[s] for s in top5(flat_B)) / max(sum(flat_B.values()), 1)),
                                 "B_per_coin_top5_share": float(sum(coin_B[s] for s in top5(coin_B)) / max(sum(coin_B.values()), 1)) if coin_B else None},
           "tradfi_descriptive": {"n": len(tf), "spearman_sd": tf_rho}}
    C.save("res_basis.json", out)
    return out


if __name__ == "__main__":
    r = run()
    print(json.dumps(C.jsonable({k: r[k] for k in ("verdict", "n_tokens", "snapshots", "median_sd_bp", "flags_descriptive")} | {"test": r["test"]}), indent=1))
