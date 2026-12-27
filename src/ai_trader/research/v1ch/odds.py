"""V1CH forward-read odds (D-V1CH-5 / -6) and the frozen predictive distributions for H-V1CH-F1 (registered 7653dfc).

Paths: 20,000 x 182 book days; daily returns = stationary bootstrap (mean block 20) of the standardised official v1cP IS
daily returns (2021-01-01 .. 2026-06-30), rescaled to the v1cP IS daily sd with the mean set to the scenario Sharpe.
The same index matrix is used for every scenario (common random numbers).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1500 --slots light --threads 1 --name v1ch_odds -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.v1ch.odds      # -> data/research/v1ch/odds.json, forward_expectation.json
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ai_trader.research.v1ch import common as V

N_PATHS = 20_000
BX_STATIC, BX_STATIC_HO, BX_WF, BX_F2_WF = 2.23, 1.02, 0.40, 1.026122      # BOOKX report / wf_Ub.json grid HRP|R15|Q|ALL vt_IS


def path_idx(n_base: int, length: int, reps: int, block: float = V.BLOCK, seed: int = V.SEED) -> np.ndarray:
    """(reps, length) stationary-bootstrap indices into a base series of n_base days (Politis-Romano, mean block `block`)."""
    rng = np.random.default_rng(seed)
    st = rng.integers(0, n_base, size=(reps, length))
    nw = rng.random((reps, length)) < 1.0 / block
    nw[:, 0] = True
    out = np.empty((reps, length), dtype=np.int64)
    cur = st[:, 0].copy()
    out[:, 0] = cur
    for t in range(1, length):
        cur = np.where(nw[:, t], st[:, t], (cur + 1) % n_base)
        out[:, t] = cur
    return out


def simulate(z: np.ndarray, sd_d: float, idx: np.ndarray, S: float | np.ndarray) -> np.ndarray:
    """Paths of daily returns with annualised Sharpe S (scalar or one per path)."""
    mu = np.asarray(S, float) * sd_d / math.sqrt(365)
    mu = mu[:, None] if np.ndim(mu) else mu
    return z[idx] * sd_d + mu


def rules(X: np.ndarray, thr: float | None) -> dict:
    sr = V.sharpe_rows(X)
    t = V.nw_t_rows(X)
    dd = V.maxdd_rows(X)
    k2 = dd > thr if thr is not None else np.zeros(len(sr), bool)
    ok_dd = dd <= thr if thr is not None else np.ones(len(sr), bool)
    succ = (sr > 0) & (t >= V.T_BAR) & ok_dd
    con = ((sr < 0) & (t <= -V.T_BAR)) | (k2 & (sr < 0))
    return {"P_success": float(succ.mean()), "P_contradicts": float(con.mean()), "P_inconclusive": float(1 - succ.mean() - con.mean()),
            "P_K2": float(k2.mean()), "P_K2_and_success_blocked": float((k2 & (sr > 0) & (t >= V.T_BAR)).mean()),
            "realised_sharpe": V.q(sr), "realised_maxdd": V.q(dd), "_sr": sr}


def run() -> dict:
    from ai_trader.research.bookv1 import v1c as VC

    bk = json.loads((V.OUT / "book.json").read_text(encoding="utf-8"))
    deb = bk["debias"]
    o = VC.books("v1bP")["v1c"].loc[V.OFF0:V.CUT - pd.Timedelta(days=1)].fillna(0.0).to_numpy(float)
    sd_d = float(o.std(ddof=1))
    z = (o - o.mean()) / sd_d
    idx = path_idx(len(z), V.H_DAYS, N_PATHS)
    boot = np.load(V.OUT / "S_d_boot_primary.npy")
    boot = boot[np.isfinite(boot)]
    rng = np.random.default_rng(V.SEED + 1)
    S_pred = rng.choice(boot, size=N_PATHS, replace=True)
    p = deb["primary"]
    S_off = deb["S_off_v1cP_IS2022"]
    scen = {"S_off (official v1cP IS 2022-2026H1)": S_off, "S_off_2021 (frozen backtest v1cP)": deb["S_off_v1cP_IS2021"],
            "S_d (primary de-biased)": p["S_d"], "S_d interval p10": p["interval80"][0], "S_d interval p90": p["interval80"][1],
            "S_d random-set mean": p["random_mean_S_d"], "S_d DSR13 futures haircut": deb["by_rule"]["LIQ6-H|DSR13"]["S_d"],
            "BOOKX honest walk-forward 0.40": BX_WF, "zero": 0.0}
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "n_paths": N_PATHS, "days": V.H_DAYS, "base": "official v1cP IS 2021-01-01..2026-06-30 standardised",
           "sd_daily": sd_d, "vol_ann": sd_d * math.sqrt(365), "thr_Fc": V.THR_C, "thr_Fb": V.THR_B, "Fc": {}, "Fb": {}, "BOOKX": {}}
    keep = {}
    for nm, S in scen.items():
        X = simulate(z, sd_d, idx, S)
        r = rules(X, V.THR_C)
        keep[nm] = r.pop("_sr")
        res["Fc"][nm] = {"S": S, **r}
        rb = rules(X, V.THR_B)
        rb.pop("_sr")
        res["Fb"][nm] = {"S": S, **{k: rb[k] for k in ("P_success", "P_contradicts", "P_inconclusive", "P_K2")}}
    Xp = simulate(z, sd_d, idx, S_pred)
    rp = rules(Xp, V.THR_C)
    sr_pred = rp.pop("_sr")
    res["Fc"]["PREDICTIVE (S ~ S_d bootstrap)"] = {"S_mean": float(S_pred.mean()), **rp}
    rpb = rules(Xp, V.THR_B)
    rpb.pop("_sr")
    res["Fb"]["PREDICTIVE (S ~ S_d bootstrap)"] = {k: rpb[k] for k in ("P_success", "P_contradicts", "P_inconclusive", "P_K2")}
    for nm, S in (("static full-sample 2.23", BX_STATIC), ("static HO 1.02", BX_STATIC_HO), ("F2 recipe WF grid 1.03", BX_F2_WF),
                  ("honest WF 0.40 (F1-P expectation)", BX_WF), ("zero", 0.0)):
        X = simulate(z, sd_d, idx, S)
        r = rules(X, None)
        r.pop("_sr")
        res["BOOKX"][nm] = {"S": S, **{k: r[k] for k in ("P_success", "P_contradicts", "P_inconclusive", "realised_sharpe")}}
    # power: the true Sharpe needed for P(success) = 0.5 / 0.8 under Fc
    grid = np.round(np.arange(0.0, 4.01, 0.1), 2)
    ps = []
    for S in grid:
        r = rules(simulate(z, sd_d, idx, S), V.THR_C)
        ps.append(r["P_success"])
    res["power_curve_Fc"] = dict(zip(map(float, grid), ps))
    res["S_for_P50"] = float(np.interp(0.5, ps, grid))
    res["S_for_P80"] = float(np.interp(0.8, ps, grid))
    # frozen predictive distributions (H-V1CH-F1)
    fe = {"hypothesis": "H-V1CH-F1", "frozen_ts": res["ts"], "read_with": "H-BOOKV1-Fc (after the 2027-06-26 book day)", "statistic": "annualised Sharpe of v1c raw first-seen marks over 182 book days",
          "debiased": {"centre_S_d": p["S_d"], "samples": np.round(sr_pred, 4).tolist()},
          "official": {"centre_S_off": S_off, "samples": np.round(keep["S_off (official v1cP IS 2022-2026H1)"], 4).tolist()},
          "scoring": "Gaussian KDE (scipy.stats.gaussian_kde, bw_method='silverman') of each sample; supports iff log density(debiased) - log density(official) > 0 at the realised Sharpe"}
    raw = json.dumps(fe, separators=(",", ":")).encode()
    (V.OUT / "forward_expectation.json").write_bytes(raw)
    res["forward_expectation_sha256"] = hashlib.sha256(raw).hexdigest()
    res["crossover_sharpe"] = crossover(np.asarray(fe["debiased"]["samples"]), np.asarray(fe["official"]["samples"]))
    (V.OUT / "odds.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def crossover(deb: np.ndarray, off: np.ndarray) -> float | None:
    """Realised Sharpe above which the official distribution scores better (information for the read)."""
    from scipy.stats import gaussian_kde

    kd, ko = gaussian_kde(deb, bw_method="silverman"), gaussian_kde(off, bw_method="silverman")
    xs = np.linspace(-3, 6, 901)
    d = np.log(kd(xs)) - np.log(ko(xs))
    s = np.flatnonzero(np.diff(np.sign(d)) != 0)
    mid = [float(xs[i]) for i in s if -1 < xs[i] < 4]
    return mid[0] if mid else None


def score(realised_sharpe: float, path=None) -> dict:
    """H-V1CH-F1 read: log density difference at the realised Sharpe under the frozen distributions."""
    from scipy.stats import gaussian_kde

    fe = json.loads((path or V.OUT / "forward_expectation.json").read_text(encoding="utf-8"))
    d, o = np.asarray(fe["debiased"]["samples"]), np.asarray(fe["official"]["samples"])
    ld = float(np.log(gaussian_kde(d, bw_method="silverman")(realised_sharpe)[0]))
    lo = float(np.log(gaussian_kde(o, bw_method="silverman")(realised_sharpe)[0]))
    return {"logdens_debiased": ld, "logdens_official": lo, "diff": ld - lo, "pct_debiased": float(np.mean(d <= realised_sharpe)),
            "pct_official": float(np.mean(o <= realised_sharpe)), "verdict": "supports" if ld > lo else ("contradicts" if ld < lo else "inconclusive")}


if __name__ == "__main__":
    r = run()
    show = {k: {n: {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if a.startswith("P_") or a in ("S", "S_mean")} for n, v in r[k].items()}
            for k in ("Fc", "Fb", "BOOKX")}
    print(json.dumps({**show, "S50": r["S_for_P50"], "S80": r["S_for_P80"], "cross": r["crossover_sharpe"], "sha": r["forward_expectation_sha256"]}, indent=1))
