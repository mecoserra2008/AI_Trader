"""H-TRT-BASIS (redesigned in the premise step): is the perp-index basis the desk prints (xs.json basis_bp.mark_index, the
number the |basis| >= 25 bp flag reads; desk/xs.py:43, :227, :347) a persistent coin trait? Recorded snapshots only:
per-token mean printed basis in Part A (2026-11-15 .. 12-06) against Part B (12-07 .. 12-29), Spearman across crypto tokens.
"""

from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np
from scipy import stats

from ai_trader.research.readaud import common as C

PART_B = C.utc(2026, 12, 21)
END = C.utc(2026, 12, 30)
MIN_OBS = 100
FLAG_BP = 25.0
RHO_MIN, RHO_LB = 0.5, 0.3


def collect() -> tuple[dict, dict]:
    vals = {"A": defaultdict(list), "B": defaultdict(list)}
    cls = {}
    for _s, d in C.iter_xs(hi=END):
        a = C.datetime.fromisoformat(d["as_of"])
        part = "A" if a < PART_B else "B"
        for t in d["tokens"]:
            b = (t.get("basis_bp") or {}).get("mark_index")
            if b is None:
                continue
            vals[part][t["symbol"]].append(float(b))
            cls[t["symbol"]] = t["asset_class"]
    return vals, cls


def spearman_boot(a: np.ndarray, b: np.ndarray, B: int = 10_000, seed: int = C.SEED) -> dict:
    rho = float(stats.spearmanr(a, b).statistic)
    rng = np.random.default_rng(seed)
    n = len(a)
    draws = np.empty(B)
    for k in range(B):
        i = rng.integers(0, n, n)
        draws[k] = stats.spearmanr(a[i], b[i]).statistic if len(np.unique(a[i])) > 2 else np.nan
    d = draws[np.isfinite(draws)]
    return {"n": n, "rho": rho, "q10": float(np.quantile(d, 0.10)), "q05": float(np.quantile(d, 0.05)), "q95": float(np.quantile(d, 0.95)),
            "p_reg": float((1 + np.sum(d <= RHO_LB)) / (1 + len(d))), "p_opp": float((1 + np.sum(d >= RHO_MIN)) / (1 + len(d)))}


def study() -> dict:
    vals, cls = collect()
    res = {}
    for group in ("crypto", "tradfi"):
        syms = sorted(s for s in cls if cls[s] == group and len(vals["A"][s]) >= MIN_OBS and len(vals["B"][s]) >= MIN_OBS)
        if len(syms) < 5:
            res[group] = {"n": len(syms)}
            continue
        a = np.array([np.mean(vals["A"][s]) for s in syms])
        b = np.array([np.mean(vals["B"][s]) for s in syms])
        r = spearman_boot(a, b)
        fa = np.array([np.mean(np.abs(vals["A"][s]) >= FLAG_BP) for s in syms])
        fb = np.array([np.mean(np.abs(vals["B"][s]) >= FLAG_BP) for s in syms])
        r["flag_rate"] = {"A": float(np.mean(np.concatenate([np.abs(vals["A"][s]) >= FLAG_BP for s in syms]))),
                          "B": float(np.mean(np.concatenate([np.abs(vals["B"][s]) >= FLAG_BP for s in syms])))}
        tot = fa * [len(vals["A"][s]) for s in syms] + fb * [len(vals["B"][s]) for s in syms]
        top = np.argsort(-tot)[:5]
        r["top5_share_of_flags"] = float(tot[top].sum() / tot.sum()) if tot.sum() > 0 else None
        r["top5"] = [syms[i] for i in top]
        r["flag_rate_spearman"] = float(stats.spearmanr(fa, fb).statistic) if fa.std() > 0 and fb.std() > 0 else None
        r["mean_basis_bp"] = {"A_median": float(np.median(a)), "B_median": float(np.median(b))}
        res[group] = r
    C.save("basis.json", res)
    return res


if __name__ == "__main__":
    print(study())
    _ = sys
