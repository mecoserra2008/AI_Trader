"""MODX stage 2A: scale models on the stage-1 harness (H-MODX-21..24; registration research/hypotheses_pending/MODX_S2.yaml).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.modx.stage2_scale <group> <SYM>

Same series, folds, targets, baselines and row layout as stage 1 (stage1.run_series with a stage-2 variant list and a
fold hook that adds the HAR-standardised input e_t = z_t / s_{t-1}, s_t = sd of z_{t+1} under the fold's HAR-t).
"""

from __future__ import annotations

import pickle
import sys
import time

import numpy as np

from ai_trader.research.modx import data as D
from ai_trader.research.modx import models as Mo
from ai_trader.research.modx import models2 as M2
from ai_trader.research.modx import stage1 as S

OUT = D.OUT / "stage2" / "scale"
SEED = S.SEED


def variants() -> list:
    V = S.Variant
    return [
        V("S-THMM2-har", "S", "ehar", lambda: Mo.HMM(2, "t", n_starts=10, max_iter=500, seed=SEED), gate="state"),
        V("S-THMM3-har", "S", "ehar", lambda: Mo.HMM(3, "t", n_starts=10, max_iter=500, seed=SEED), gate="state"),
        V("S-STICKY-T2-z", "S", "z", lambda: Mo.HMM(2, "t", n_starts=10, max_iter=500, seed=SEED, kappa_frac=0.1), gate="state"),
        V("S-STICKY-T2-r", "S", "r", lambda: Mo.HMM(2, "t", n_starts=10, max_iter=500, seed=SEED, kappa_frac=0.1), gate="state"),
        V("K-LL-z-t", "S", "z", lambda: M2.KalmanT(Mo.LocalLevel("mle"))),
        V("K-TVB2-z-t", "S", "z", lambda: M2.KalmanT(Mo.TVBeta("mle")), X="ar1zoo"),
        V("S-GARCH-t", "S", "r", lambda: M2.GARCHt()),
        V("S-MSGARCH-t", "S", "r", lambda: M2.MSGARCHt(n_starts=3, maxiter=60, seed=SEED), gate="state"),
    ]


def har_hook(I: dict, base: dict, tr: np.ndarray) -> None:
    """Fold-dependent HAR-standardised input: s_t = sd of z_{t+1} under the fold's HAR-t; o_t = z_t / s_{t-1};
    z_{t+1} = s_t x o_{t+1} (affine with shift 0, scale s_t)."""
    har = base["HAR-t"]
    nu = har.nu[:, 0]
    s = har.s[:, 0] * np.sqrt(nu / (nu - 2))
    z = I["o"]["z"]
    o = np.full_like(z, np.nan)
    o[1:] = z[1:] / s[:-1]
    I["o"]["ehar"] = o
    I["affine"]["ehar"] = (np.zeros_like(s), s)


def run(group: str, sym: str) -> None:
    fq = "4h" if group == "crypto_4h" else "1d"
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{sym}_{fq}.pkl"
    if p.exists():
        print("skip (done)", sym, fq, flush=True)
        return
    t0 = time.time()
    r = S.run_series(group, sym, fq, vlist=variants(), hook=har_hook)
    r["secs"] = time.time() - t0
    rows = r.pop("rows")
    if rows is not None:
        rows.write_parquet(OUT / f"{sym}_{fq}_rows.parquet")
    with open(p, "wb") as fh:
        pickle.dump(r, fh)
    print(f"{sym} {fq} done in {r['secs']:.0f}s", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
