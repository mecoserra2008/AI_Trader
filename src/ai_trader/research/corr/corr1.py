"""CORR-1 / 1b / 1c: forecasting the next-7-day mean pairwise L-universe correlation (block CORR, bbbbc9e).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1100 --slots light --threads 1 --name corr -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.corr.corr1
        -> data/research/corr/corr1_forecasts.parquet, data/research/corr/corr1.json
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ai_trader.research.corr import common as C
from ai_trader.research.corr import models as M

HORIZONS = {"7d": (168, 7), "1d": (24, 1), "3d": (72, 3), "14d": (336, 14)}
REFIT_YEARS = (2022, 2023, 2024, 2025, 2026)
XCOLS = ("ldvol", "fd", "oi72", "babs")


def load():
    P = dict(np.load(C.OUT / "panel.npz", allow_pickle=False))
    O = pd.read_parquet(C.OUT / "origins.parquet")
    return P, O


def grid_row(P, d: pd.Timestamp) -> int:
    return int((d.value // 10**6 - int(P["G"][0])) // C.HOUR_MS)


def member_mask(O: pd.DataFrame, syms: list[str]) -> np.ndarray:
    pos = {s: i for i, s in enumerate(syms)}
    out = np.zeros((len(O), len(syms)), bool)
    for r, m in enumerate(O["members"].fillna("")):
        for s in m.split(","):
            if s:
                out[r, pos[s]] = True
    return out


def mean_pairs(vals_pairs: np.ndarray, mem: np.ndarray) -> float:
    iu, ju = M.pairs(len(mem))
    sel = mem[iu] & mem[ju] & np.isfinite(vals_pairs)
    return float(vals_pairs[sel].mean()) if sel.any() else float("nan")


def ewma_forecasts(P, O, MEM, eval_idx) -> np.ndarray:
    Z = P["Z"]
    rows = np.array([grid_row(P, O.index[t]) - 2 for t in eval_idx])
    R = M.ewma_corr_at(Z, rows)
    iu, ju = M.pairs(Z.shape[1])
    out = np.full(len(O), np.nan)
    for k, t in enumerate(eval_idx):
        out[t] = mean_pairs(R[k][iu, ju], MEM[t])
    return out


def dcc_forecasts(P, O, MEM, eval_idx) -> tuple[dict, list]:
    Z = P["Z"]
    nvalid = np.isfinite(Z).sum(1)
    r0 = int(np.flatnonzero(nvalid >= 3)[0])
    out = {h: np.full(len(O), np.nan) for h in HORIZONS}
    fits = []
    years = np.array([O.index[t].year for t in eval_idx])
    for Y in REFIT_YEARS:
        sel = eval_idx[years == Y]
        if not len(sel):
            continue
        r1 = grid_row(P, pd.Timestamp(f"{Y}-01-01"))
        t0 = time.time()
        fit = M.fit_dcc(Z, r0, r1)
        upto = max(grid_row(P, O.index[t]) - 1 for t in sel)
        yd, yo = M.dcc_state(Z, fit, upto)
        iu, ju = M.pairs(Z.shape[1])
        qbo = fit["Qbar"][iu, ju]
        for t in sel:
            tl = grid_row(P, O.index[t]) - 2 - r0
            for h, (hh, _) in HORIZONS.items():
                rp = M.dcc_window_mean(yd[tl], yo[tl], qbo, fit["phi"], 2, hh + 1)
                out[h][t] = mean_pairs(rp, MEM[t])
        fits.append({"year": Y, "a": fit["a"], "b": fit["b"], "phi": fit["phi"], "nll": fit["nll"], "converged": fit["converged"],
                     "rows": fit["rows"], "secs": round(time.time() - t0, 1)})
        print("DCC", fits[-1], flush=True)
        del yd, yo
    return out, fits


def features(O: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    F = pd.DataFrame(index=O.index)
    F["ldvol"] = np.log(O["dvol"])
    F["fd"] = O["fd"]
    F["oi72"] = O["oi72"]
    F["babs"] = O["babs"]
    ok = O["n_mem"] >= C.MIN_MEMBERS
    fit_sample = ok & (O.index <= C.IS_LAST)
    st = {}
    for c in XCOLS:
        s = C.stationarity(F.loc[fit_sample, c].to_numpy())
        st[c] = s
        if s["fails_both"]:
            F[c] = F[c] - F[c].rolling(90, min_periods=60).mean()
            st[c]["transform"] = "minus trailing 90-origin mean"
    for c in ("rho_1d", "rho_7d", "rho_30d"):
        st[f"z_{c}"] = C.stationarity(C.fisher(O.loc[fit_sample, c].to_numpy()))
    st["z_target"] = C.stationarity(C.fisher(O.loc[fit_sample, "rho_fwd7d"].to_numpy()))
    return F, st


def losses(y, f):
    return (y - f) ** 2


def seg_tests(L: dict[str, np.ndarray], seg: np.ndarray, lag: int = C.NW_LAG, mask: np.ndarray | None = None) -> dict:
    out = {}
    for sname in ("llm_in_sample", "clean_holdout"):
        m = (seg == sname) if mask is None else ((seg == sname) & mask)
        t = {
            "H-CORR-1": {b: C.dm(L["harx"][m], L[b][m], lag) for b in ("ewma", "dcc")},
            "H-CORR-1b": {b: C.dm(L["har"][m], L[b][m], lag) for b in ("ewma", "dcc")},
            "H-CORR-1c": {"har": C.dm(L["harx"][m], L["har"][m], lag)},
        }
        out[sname] = {k: {"tests": v, **C.seg_verdict(v)} for k, v in t.items()}
        out[sname]["mean_loss"] = {k: float(np.mean(v[m])) for k, v in L.items()}
        out[sname]["n"] = int(m.sum())
    return out


def run() -> dict:
    P, O = load()
    syms = [str(s) for s in P["syms"]]
    MEM = member_mask(O, syms)
    ok = (O["n_mem"] >= C.MIN_MEMBERS).to_numpy()
    seg = np.array([C.segment_of(d) for d in O.index])
    origins_ns = O.index.as_unit("ns").asi8
    eval_cand = np.flatnonzero(ok & (seg != ""))
    F, st = features(O)
    ylag = np.column_stack([C.fisher(O[c].to_numpy()) for c in ("rho_1d", "rho_7d", "rho_30d")])
    Xx = np.column_stack([ylag, F[list(XCOLS)].to_numpy()])
    fc = {h: {} for h in HORIZONS}
    coefs = {}
    for h, (hh, hd) in HORIZONS.items():
        y = C.fisher(O[f"rho_fwd{h}"].to_numpy())
        y = np.where(ok, y, np.nan)
        evm = np.zeros(len(O), bool)
        evm[eval_cand] = True
        fc[h]["y"] = y
        fc[h]["har"], _ = M.har_forecasts(y, ylag, origins_ns, hd, evm)
        fc[h]["harx"], cx = M.har_forecasts(y, Xx, origins_ns, hd, evm)
        if h == "7d":
            fc[h]["har_hub"], _ = M.har_forecasts(y, ylag, origins_ns, hd, evm, huber=True)
            fc[h]["harx_hub"], _ = M.har_forecasts(y, Xx, origins_ns, hd, evm, huber=True)
            coefs["harx_first"], coefs["harx_last_is"], coefs["harx_last"] = cx[0], [c for c in cx if O.index[c[0]] <= C.IS_LAST][-1], cx[-1]
    ew = C.fisher(ewma_forecasts(P, O, MEM, eval_cand))
    dcc, fits = dcc_forecasts(P, O, MEM, eval_cand)
    for h in HORIZONS:
        fc[h]["ewma"] = ew
        fc[h]["dcc"] = C.fisher(dcc[h])

    res = {"stationarity": st, "dcc_fits": fits, "coefs": coefs, "horizons": {}}
    fr = pd.DataFrame(index=O.index)
    fr["segment"] = seg
    fr["n_mem"] = O["n_mem"]
    for h in HORIZONS:
        f = fc[h]
        common = (seg != "") & ok & np.isfinite(f["y"]) & np.isfinite(f["har"]) & np.isfinite(f["harx"]) & np.isfinite(f["ewma"]) & np.isfinite(f["dcc"])
        L = {k: np.where(common, losses(f["y"], f[k]), np.nan) for k in ("ewma", "dcc", "har", "harx")}
        Lc = {k: v[common] for k, v in L.items()}
        sg = seg[common]
        out = {"primary_nw7": seg_tests(Lc, sg)}
        if h == "7d":
            out["nw14"] = seg_tests(Lc, sg, lag=14)
            mondays = np.array([d.dayofweek == 0 for d in O.index[common]])
            out["monday_nw1"] = seg_tests(Lc, sg, lag=1, mask=mondays)
            La = {k: np.abs(f["y"] - f[k])[common] for k in ("ewma", "dcc", "har", "harx")}
            out["mae"] = seg_tests(La, sg)
            Lr = {k: ((np.tanh(f["y"]) - np.tanh(f[k])) ** 2)[common] for k in ("ewma", "dcc", "har", "harx")}
            out["mse_corr_scale"] = seg_tests(Lr, sg)
            hub_ok = np.isfinite(f["har_hub"][common]) & np.isfinite(f["harx_hub"][common])
            Lh = {"ewma": Lc["ewma"], "dcc": Lc["dcc"], "har": losses(f["y"], f["har_hub"])[common], "harx": losses(f["y"], f["harx_hub"])[common]}
            out["huber"] = seg_tests(Lh, sg, mask=hub_ok)
            years = np.array([d.year for d in O.index[common]])
            out["per_year"] = {}
            for Y in sorted(set(years)):
                m = years == Y
                out["per_year"][int(Y)] = {"n": int(m.sum()), **{k: float(v[m].mean()) for k, v in Lc.items()},
                                           "dm_harx_ewma": C.dm(Lc["harx"][m], Lc["ewma"][m]).get("t"),
                                           "dm_harx_dcc": C.dm(Lc["harx"][m], Lc["dcc"][m]).get("t"),
                                           "dm_harx_har": C.dm(Lc["harx"][m], Lc["har"][m]).get("t")}
            out["mcs90"] = {s: C.mcs({k: v[sg == s] for k, v in Lc.items()}) for s in ("llm_in_sample", "clean_holdout")}
            out["corr_forecast_target"] = {k: float(np.corrcoef(f["y"][common & (seg == "llm_in_sample")], f[k][common & (seg == "llm_in_sample")])[0, 1]) for k in ("ewma", "dcc", "har", "harx")}
            out["target_desc"] = {s: {"mean_rho": float(np.tanh(f["y"][common & (seg == s)]).mean()), "sd_z": float(f["y"][common & (seg == s)].std()),
                                      "n_weeks": float((common & (seg == s)).sum() / 7)} for s in ("llm_in_sample", "clean_holdout")}
        res["horizons"][h] = out
        for k in ("y", "ewma", "dcc", "har", "harx") + (("har_hub", "harx_hub") if h == "7d" else ()):
            fr[f"{k}_{h}"] = f[k]
        fr[f"common_{h}"] = common
    fr.to_parquet(C.guard(C.OUT / "corr1_forecasts.parquet"))
    res["built"] = datetime.now(UTC).isoformat()
    C.guard(C.OUT / "corr1.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def main(argv=None) -> int:
    r = run()
    p = r["horizons"]["7d"]["primary_nw7"]
    for s in ("llm_in_sample", "clean_holdout"):
        print(s, p[s]["n"], {k: (p[s][k]["verdict"], p[s][k]["p_iut"]) for k in ("H-CORR-1", "H-CORR-1b", "H-CORR-1c")}, p[s]["mean_loss"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
