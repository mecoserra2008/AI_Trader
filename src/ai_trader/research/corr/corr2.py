"""CORR-2: next-7-day cross-sectional dispersion of perp returns (TRENDX point-in-time panel), HAR-disp vs HAR-disp+X
(block CORR, bbbbc9e). Needs corr.data (origins.parquet: DVOL, OI72, BABS at each origin).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name corr -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.corr.corr2
        -> data/research/corr/corr2.json, data/research/corr/corr2_forecasts.parquet

Timing: the panel has no known_ts; day t's bar closes at (t + 1) 00:00 UTC, so at origin d the days <= d - 1 are complete
(the registered 'days ending <= d - 1'); the target days are d .. d + 6.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ai_trader.research.corr import common as C

PANEL = C.ROOT / "data" / "research" / "trendx" / "daily_panel.parquet"
FLOOR = 20e6
MIN_MEM = 20
HO_LAST = pd.Timestamp("2026-12-10")
XCOLS = ("ldvol", "fdp", "babs", "oi72")


def pivot() -> tuple[pd.DatetimeIndex, list[str], dict]:
    p = pd.read_parquet(PANEL, columns=["sym", "ts", "c", "turnover", "fund"])
    p["day"] = pd.to_datetime(p["ts"], unit="ms").dt.normalize()
    days = pd.date_range(p["day"].min(), p["day"].max(), freq="D")
    syms = sorted(p["sym"].unique())
    A = {}
    for col in ("c", "turnover", "fund"):
        A[col] = p.pivot_table(index="day", columns="sym", values=col, aggfunc="last").reindex(index=days, columns=syms).to_numpy(float)
    return days, syms, A


def winsor_var(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if len(x) < 10:
        return float("nan")
    lo, hi = np.quantile(x, [0.025, 0.975])
    return float(np.var(np.clip(x, lo, hi), ddof=1))


def build(days, syms, A, origins: pd.DatetimeIndex, zclip: float | None = None) -> pd.DataFrame:
    c, tu, fu = A["c"], A["turnover"], A["fund"]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.log(c[1:] / c[:-1])
    r = np.vstack([np.full((1, c.shape[1]), np.nan), r])
    has = np.isfinite(c)
    nbars = np.cumsum(has, 0)                              # bars up to and including day t
    med = pd.DataFrame(tu).rolling(30, min_periods=20).median().to_numpy()
    di = {d: i for i, d in enumerate(days)}
    rows = []
    for d in origins:
        if d not in di:
            continue
        t = di[d]                                          # day index of d; days <= t - 1 are known
        if t < 31 or t + 7 > len(days):
            rows.append({"origin": d})
            continue
        mem = (np.nan_to_num(med[t - 1]) >= FLOOR) & (nbars[t - 1] >= 30)
        row = {"origin": d, "n_mem": int(mem.sum())}
        if mem.sum() >= MIN_MEM:
            csv = lambda k: winsor_var(r[k, mem])
            past = np.array([csv(k) for k in range(t - 30, t)])
            fut = np.array([csv(k) for k in range(t, t + 7)])
            row["d1"] = past[-1]
            row["d7"] = float(np.nanmean(past[-7:]))
            row["d30"] = float(np.nanmean(past))
            row["target"] = float(np.nanmean(fut)) if np.isfinite(fut).sum() >= 5 else float("nan")
            F = fu[t - 31:t, mem]                          # days t-31 .. t-1
            last, hist = F[-1], F[:-1]
            n_ok = np.isfinite(hist).sum(0)
            mu, sd = np.nanmean(hist, 0), np.nanstd(hist, 0, ddof=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                z = np.where((n_ok >= 20) & (sd > 0), (last - mu) / sd, np.nan)
            if zclip is not None:
                z = np.clip(z, -zclip, zclip)
            row["fdp"] = float(np.nanstd(z, ddof=1)) if np.isfinite(z).sum() >= 5 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows).set_index("origin")


def lake_arm(origins: pd.DatetimeIndex) -> pd.DataFrame:
    """Robustness: dispersion of the lake L-universe (daily log returns of the 00:00 UTC closes), members as CORR-1."""
    from ai_trader.research.corr import corr1 as K

    P, O = K.load()
    syms = [str(s) for s in P["syms"]]
    MEM = K.member_mask(O, syms)
    CL = P["CL"]
    out = []
    for d in origins:
        if d not in O.index:
            continue
        t = O.index.get_loc(d)
        i_d = K.grid_row(P, d)
        mem = MEM[t]
        if mem.sum() < 6 or i_d + 7 * 24 > len(CL):
            out.append({"origin": d})
            continue
        ends = lambda k: CL[i_d - 1 + 24 * k, mem]        # close of the bar with event (d + k days) - 1h, i.e. at d + k days
        with np.errstate(invalid="ignore", divide="ignore"):
            dr = lambda k: np.log(ends(k + 1) / ends(k))   # return of day d + k
        past = np.array([winsor_var_small(dr(k)) for k in range(-30, 0)])
        fut = np.array([winsor_var_small(dr(k)) for k in range(0, 7)])
        out.append({"origin": d, "d1": past[-1], "d7": float(np.nanmean(past[-7:])), "d30": float(np.nanmean(past)),
                    "target": float(np.nanmean(fut)) if np.isfinite(fut).sum() >= 5 else float("nan")})
    return pd.DataFrame(out).set_index("origin")


def winsor_var_small(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if len(x) < 5:
        return float("nan")
    lo, hi = np.quantile(x, [0.025, 0.975])
    return float(np.var(np.clip(x, lo, hi), ddof=1))


def har_log(D: pd.DataFrame, X: np.ndarray, evm: np.ndarray) -> np.ndarray:
    """Purged expanding OLS of log target on X; forecast exp(fit + s^2 / 2)."""
    y = np.log(D["target"].to_numpy())
    ns = D.index.as_unit("ns").asi8
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    f = np.full(len(y), np.nan)
    day = 86_400 * 10**9
    for t in np.flatnonzero(evm):
        if not np.all(np.isfinite(X[t])):
            continue
        tr = ok & (ns + 7 * day <= ns[t])
        if tr.sum() < C.HAR_MIN_ROWS:
            continue
        beta, s2 = C.ols_fit(X[tr], y[tr])
        f[t] = float(np.exp(beta[0] + X[t] @ beta[1:] + 0.5 * s2))
    return f


def qlike(D, f):
    q = D / f
    return q - np.log(q) - 1


def segs(idx: pd.DatetimeIndex) -> np.ndarray:
    return np.array(["llm_in_sample" if C.EVAL0 <= d <= C.IS_LAST else ("clean_holdout" if C.HO0 <= d <= HO_LAST else "") for d in idx])


def evaluate(D: pd.DataFrame, X0: np.ndarray, X1: np.ndarray, seg: np.ndarray) -> dict:
    evm = seg != ""
    f0 = har_log(D, X0, evm)
    f1 = har_log(D, X1, evm)
    y = D["target"].to_numpy()
    common = evm & np.isfinite(y) & np.isfinite(f0) & np.isfinite(f1)
    out = {"n": {}, "f0": f0, "f1": f1, "common": common}
    for s in ("llm_in_sample", "clean_holdout"):
        m = common & (seg == s)
        t = {"har_disp": C.dm(qlike(y[m], f1[m]), qlike(y[m], f0[m]))}
        tl = {"har_disp": C.dm((np.log(y[m]) - np.log(f1[m])) ** 2, (np.log(y[m]) - np.log(f0[m])) ** 2)}
        out[s] = {"qlike": {"tests": t, **C.seg_verdict(t)}, "mse_log": {"tests": tl, **C.seg_verdict(tl)},
                  "mean_qlike": [float(qlike(y[m], f0[m]).mean()), float(qlike(y[m], f1[m]).mean())], "n": int(m.sum()),
                  "n_weeks": float(m.sum() / 7)}
    return out


def run() -> dict:
    O = pd.read_parquet(C.OUT / "origins.parquet")
    days, syms, A = pivot()
    D = build(days, syms, A, O.index)
    D["ldvol"] = np.log(O["dvol"].reindex(D.index))
    D["babs"] = O["babs"].reindex(D.index)
    D["oi72"] = O["oi72"].reindex(D.index)
    fit_sample = D["n_mem"].fillna(0).ge(MIN_MEM) & (D.index <= C.IS_LAST)
    st = {}
    for c in XCOLS:
        s = C.stationarity(D.loc[fit_sample, c].to_numpy())
        st[c] = s
        if s["fails_both"]:
            D[c] = D[c] - D[c].rolling(90, min_periods=60).mean()
            st[c]["transform"] = "minus trailing 90-origin mean"
    for c in ("d1", "d7", "d30", "target"):
        st[f"log_{c}"] = C.stationarity(np.log(D.loc[fit_sample, c].to_numpy()))
    lags = np.log(D[["d1", "d7", "d30"]].to_numpy())
    X1 = np.column_stack([lags, D[list(XCOLS)].to_numpy()])
    seg = segs(D.index)
    ev = evaluate(D, lags, X1, seg)
    res = {"stationarity": st, "primary": {s: ev[s] for s in ("llm_in_sample", "clean_holdout")},
           "desc": {"n_mem_median_is": float(D.loc[seg == "llm_in_sample", "n_mem"].median()),
                    "n_mem_median_ho": float(D.loc[seg == "clean_holdout", "n_mem"].median()),
                    "corr_log_target_ldvol_is": float(D.loc[seg == "llm_in_sample", ["target", "ldvol"]].assign(target=lambda x: np.log(x["target"])).corr().iloc[0, 1])}}
    fr = D.copy()
    fr["seg"] = seg
    fr["f_har"], fr["f_harx"], fr["common"] = ev["f0"], ev["f1"], ev["common"]
    # robustness: lake L-universe
    Lk = lake_arm(D.index)
    Lk = Lk.reindex(D.index)
    lagk = np.log(Lk[["d1", "d7", "d30"]].to_numpy())
    X1k = np.column_stack([lagk, D[list(XCOLS)].to_numpy()])
    evk = evaluate(Lk, lagk, X1k, seg)
    res["lake_L_arm"] = {s: evk[s] for s in ("llm_in_sample", "clean_holdout")}
    # EXPLORATORY (post hoc, diary 'mistake' entry): each perp's funding z clipped at +/-6 before the cross-sectional sd
    Dx = build(days, syms, A, O.index, zclip=C.WINSOR)
    fdp_c = Dx["fdp"].reindex(D.index)
    if st["fdp"].get("transform"):
        fdp_c = fdp_c - fdp_c.rolling(90, min_periods=60).mean()
    X1c = np.column_stack([lags, D[["ldvol"]].to_numpy(), fdp_c.to_numpy()[:, None], D[["babs", "oi72"]].to_numpy()])
    evc = evaluate(D, lags, X1c, seg)
    res["exploratory_fdp_clip6"] = {s: evc[s] for s in ("llm_in_sample", "clean_holdout")}
    res["exploratory_fdp_clip6"]["fdp_clip_max"] = float(Dx["fdp"].max())
    fr["f_harx_clip6"] = evc["f1"]
    fr.to_parquet(C.guard(C.OUT / "corr2_forecasts.parquet"))
    res["built"] = datetime.now(UTC).isoformat()
    C.guard(C.OUT / "corr2.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def main(argv=None) -> int:
    r = run()
    for s in ("llm_in_sample", "clean_holdout"):
        p = r["primary"][s]
        print(s, p["n"], p["qlike"]["verdict"], p["qlike"]["tests"]["har_disp"].get("t"), p["qlike"]["p_iut"], p["mean_qlike"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
