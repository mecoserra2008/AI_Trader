"""V11VT run (frozen at the premise commit; executed only after registration).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.v11vt.run

AUD-V11-VOLCAL: VR5 of V11's official net daily book return per cell; lines = widest q05 / q95 over (i) the stationary block
  bootstrap of the cell's daily returns (mean block 20) centred on VR 1 (computed here), (ii) lag-destroyed worlds, (iii) AAFT
  surrogates and (iv) planted-a worlds (no serial dependence, the real vol path; added by the premise) (fixed numbers in
  premise.json). IS supports iff VR_IS > 1 and VR_IS > hi_IS and VR_P > 1 in P1, P2, P3; contradicts
  iff VR_IS < lo_IS. HO supports iff IS supports and VR_HO > hi_HO; contradicts iff VR_HO < lo_HO. Lo-MacKinlay z diagnostic.
OSA-V11-IDMWK: d = QLIKE(h_daily) - QLIKE(h_week) at W-FRI week ends against the next 13 weeks' realised variance (daily scale);
  statistic = Newey-West t (lag 13 weeks); lines fixed in premise.json (widest over no-signal worlds vs h_daily and equal-accuracy
  pairs of no-signal and of noise worlds). IS supports iff t_IS > hi_IS and mean d > 0 in P1, P2, P3; contradicts iff t_IS < lo_IS.
  HO supports iff IS supports and t_HO > hi_HO; contradicts iff t_HO < lo_HO.
OVL-V11-WKVT: V11 with the IDM on held weekly correlations and tau re-fitted on P1 to V11's weekly-sampled vol; D = CVaR5 week
  loss(V11) - CVaR5 week loss(WKVT); lines = widest of the premise's placebo lines (no-signal and noise IDM worlds, raw and
  centred) and the real pair's centred stationary week bootstrap (13-week blocks, both skews). IS supports iff D_IS > 0 and
  D_IS > hi_IS; contradicts iff D_IS < lo_IS; HO supports iff IS supports and D_HO > hi_HO; contradicts iff D_HO < lo_HO.
"""

from __future__ import annotations

import hashlib
import json
import math
import time

import numpy as np
import pandas as pd

from ai_trader.research.v11u import fastv11 as F

from . import common as C
from . import premise as P


def gate() -> dict:
    p = C.OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("V11VT: premise.json missing (RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"V11VT: premise checks failed: {[k for k, v in pr['checks'].items() if not v]}")
    return pr


def sha16(s: pd.Series) -> str:
    return hashlib.sha256(np.ascontiguousarray(s.to_numpy(float)).tobytes()).hexdigest()[:16]


def boot_family(a: pd.Series, b: pd.Series, seed: int, B: int = C.N_BOOT) -> dict:
    """Centred stationary bootstrap of paired W-FRI weeks (mean block 13 weeks): D_b - D per cell, D = CVaR5 loss(b) - loss(a)."""
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    rng = np.random.default_rng(seed)
    out = {}
    for c in C.CELLS:
        x = j[C.cell_mask(j.index, c)]
        Sa, _ = C.weekly(x.a)
        Sb, _ = C.weekly(x.b)
        A, Bv = Sa.to_numpy(), Sb.to_numpy()
        d0 = C.cvar5_loss(Bv) - C.cvar5_loss(A)
        ix = C.sb_index(len(A), B, C.BOOT_BLOCK_W, rng)
        XA, XB = A[ix], Bv[ix]
        k = max(1, int(np.ceil(0.05 * len(A))))
        la = -np.sort(XA, axis=1)[:, :k].mean(axis=1)
        lb = -np.sort(XB, axis=1)[:, :k].mean(axis=1)
        out[c] = (lb - la) - d0
    return out


def perf(x: pd.Series) -> dict:
    x = x.dropna()
    eq = np.cumprod(1 + x.to_numpy())
    S, _ = C.weekly(x)
    return {"n": int(len(x)), "sharpe": float(x.mean() / x.std(ddof=1) * C.SQ), "ann_vol": float(x.std(ddof=1) * math.sqrt(252)),
            "wk_vol": float(S.std(ddof=1) * math.sqrt(52)), "max_dd": float((1 - eq / np.maximum.accumulate(eq)).max()),
            "cvar5_week_loss": C.cvar5_loss(S.to_numpy())}


def pmax(v: float, fams: list[np.ndarray]) -> dict:
    return {"p_hi": max(float(np.mean(f >= v)) for f in fams), "p_lo": max(float(np.mean(f <= v)) for f in fams)}


# ============================================================================ AUD-V11-VOLCAL
def volcal(pre, M, SIG, pr, o) -> dict:
    off, inst = o["net"], o["inst"]
    vr = {f"q{5 * qw}": C.vr_cells(off, qw) for qw in P.QWS}
    lg = np.load(C.OUT / "premise_lag.npz")
    af = np.load(C.OUT / "premise_aaft.npz")
    rng = np.random.default_rng(C.SEED + 101)
    cells, lines, pv = {}, {}, {}
    for i, c in enumerate(C.CELLS):
        x = off[C.cell_mask(off.index, c)]
        bt = C.boot_vr_centred(x, C.N_BOOT, rng)
        fx = pr["registered"]["vr_lines_q5"][c]
        lines[c] = {"lo": min(fx["lo"], C.q(bt, 0.05)), "hi": max(fx["hi"], C.q(bt, 0.95)), "fixed_lo": fx["lo"], "fixed_hi": fx["hi"],
                    "boot_lo": C.q(bt, 0.05), "boot_hi": C.q(bt, 0.95)}
        cells[c] = {"VR5": vr["q5"][c], "VR10": vr["q10"][c], "VR20": vr["q20"][c], "n_days": int(len(x)), "lm_z": C.lo_mackinlay_z(x.to_numpy())}
        pv[c] = pmax(vr["q5"][c], [lg["q5"][:, i], af["q5"][:, i], af["plant_a"][:, i], bt])
    v = cells["IS"]["VR5"]
    if v > 1 and v > lines["IS"]["hi"] and all(cells[p]["VR5"] > 1 for p in C.PERIODS):
        v_is = "supports"
    elif v < lines["IS"]["lo"]:
        v_is = "contradicts"
    else:
        v_is = "inconclusive"
    vh = cells["HO"]["VR5"]
    v_ho = "supports" if (v_is == "supports" and vh > lines["HO"]["hi"]) else ("contradicts" if vh < lines["HO"]["lo"] else "inconclusive")
    # arms (no verdict weight)
    arms = {}
    groups = {c: [n for n in inst.columns if pre.cls[pre.names.index(n)] == c] for c in sorted(set(pre.cls))}
    groups["US_equity(ES,NQ,RTY,SXF)"] = [n for n in C.US_EQ if n in inst.columns]
    groups["nonNA_equity"] = [n for n in C.NONNA if n in inst.columns]
    groups["book_ex_nonNA"] = [n for n in inst.columns if n not in C.NONNA]
    for g, cols in groups.items():
        s = inst[cols].sum(axis=1)
        arms[g] = {c: C.vr_series(s[C.cell_mask(s.index, c)]) for c in ("IS", "P1", "P2", "P3", "HO", "PRE")}
    q_, u_ = P.sleeves(inst, pre.names)
    m = C.cell_mask(q_.index, "IS")
    qq, uu = q_[m].to_numpy(), u_[m].to_numpy()
    X = np.column_stack([np.ones(len(uu) - 1), uu[:-1]])
    beta = np.linalg.lstsq(X, qq[1:], rcond=None)[0]
    e = qq[1:] - X @ beta
    # Newey-West se of the slope (lag 5)
    xe = (uu[:-1] - uu[:-1].mean()) * e
    s = xe @ xe
    for L in range(1, 6):
        s += 2 * (1 - L / 6) * (xe[L:] @ xe[:-L])
    se = math.sqrt(s) / ((uu[:-1] - uu[:-1].mean()) @ (uu[:-1] - uu[:-1].mean()))
    arms["leadlag_nonNA_on_lag_NA_IS"] = {"b": float(beta[1]), "nw_t": float(beta[1] / se), "corr0": float(np.corrcoef(qq, uu)[0, 1])}
    arms["PRE_2005_09"] = {"VR5": C.vr_series(off[C.cell_mask(off.index, "PRE")])}
    return {"cells": cells, "lines": lines, "p": pv, "verdicts": {"llm_in_sample": v_is, "clean_holdout": v_ho}, "arms": arms}


# ============================================================================ OSA-V11-IDMWK
def idmwk(pre, M, SIG, pr) -> dict:
    K = len(pre.names)
    sx, uni, rows, mats, rv, tgt_end = P.idm_inputs(pre, M, SIG)
    dates = pre.dates[rows]
    cells = P.idm_cells(dates, tgt_end, pre.dates[-1])
    use = np.flatnonzero((dates >= C.IS0) & np.isfinite(rv))
    hd = np.full(len(rows), np.nan)
    for i in use:
        t = int(rows[i])
        hd[i] = C.exante_var(pre, sx["N"], sx["nav"], t, C.mat_from_pairs(K, pre.iu, pre.ju, pre.corr[t]))
    hw = P.h_of(pre, sx, rows, mats, K, None, use)
    d = C.qlike(hd, rv) - C.qlike(hw, rv)
    tc = P.tcells(d, cells)
    iw = np.load(C.OUT / "premise_idmw.npz")
    L = pr["registered"]["idm_lines"]
    out = {c: {"t": tc[c][0], "mean_d": tc[c][1], "n": int(cells[c].sum()), "qlike_daily": float(np.nanmean(C.qlike(hd, rv)[cells[c]])),
               "qlike_week": float(np.nanmean(C.qlike(hw, rv)[cells[c]])),
               "ratio_h_over_rv_daily": float(np.nanmean((hd / rv)[cells[c]])), "ratio_h_over_rv_week": float(np.nanmean((hw / rv)[cells[c]])),
               "median_rv_over_h_daily": float(np.nanmedian((rv / hd)[cells[c]])), "median_rv_over_h_week": float(np.nanmedian((rv / hw)[cells[c]]))}
           for c in C.CELLS}
    t_is = out["IS"]["t"]
    if t_is > L["IS"]["hi"] and all(out[p]["mean_d"] > 0 for p in C.PERIODS):
        v_is = "supports"
    elif t_is < L["IS"]["lo"]:
        v_is = "contradicts"
    else:
        v_is = "inconclusive"
    th = out["HO"]["t"]
    v_ho = "supports" if (v_is == "supports" and np.isfinite(th) and th > L["HO"]["hi"]) else ("contradicts" if (np.isfinite(th) and th < L["HO"]["lo"]) else "inconclusive")
    ci = {c: i for i, c in enumerate(C.CELLS)}
    pv = {c: pmax(out[c]["t"], [iw[f"{k}_t"][:, ci[c]] for k in ("nosig_vs_daily", "eq_nosig", "eq_noise")]) for c in ("IS", "HO")}
    # arms: a level scalar on h_daily fitted on P1 (is the gain a level or a timing gain?); Ledoit-Wolf weekly; stationarity of d
    p1 = cells["P1"]
    cs = float(np.nanmean(rv[p1]) / np.nanmean(hd[p1]))
    d_lvl = C.qlike(hd * cs, rv) - C.qlike(hw, rv)
    arms = {"level_scalar_P1": cs, "weekly_vs_scaled_daily": {c: {"t": x[0], "mean_d": x[1]} for c, x in P.tcells(d_lvl, cells).items()}}
    from ai_trader.research.v11hrp import common as H

    try:
        from sklearn.covariance import ledoit_wolf

        hl = np.full(len(rows), np.nan)
        for i in use:
            t = int(rows[i])
            x = sx["N"][t] * pre.sigma[t] / sx["nav"][t]
            a = np.flatnonzero(np.isfinite(x) & (x != 0))
            W = H.weekly_sums(pre, t, a)
            Z = (W - np.nanmean(W, 0)) / np.nanstd(W, 0)
            Z = np.where(np.isfinite(Z), Z, 0.0)
            S, _ = ledoit_wolf(Z)
            sd = np.sqrt(np.diag(S))
            R = S / np.outer(sd, sd)
            hl[i] = float(x[a] @ R @ x[a] / pre.cfg.ppy)
        d_lw = C.qlike(hd, rv) - C.qlike(hl, rv)
        arms["ledoit_wolf_weekly_vs_daily"] = {c: {"t": x[0], "mean_d": x[1]} for c, x in P.tcells(d_lw, cells).items()}
    except Exception as ex:  # noqa: BLE001
        arms["ledoit_wolf_weekly_vs_daily"] = {"error": str(ex)}
    try:
        from statsmodels.tsa.stattools import adfuller, kpss

        dd = d[cells["IS"]]
        dd = dd[np.isfinite(dd)]
        arms["stationarity_d_IS"] = {"adf_p": float(adfuller(dd, autolag="AIC")[1]), "kpss_p": float(kpss(dd, nlags="auto")[1]),
                                     "kurtosis": float(pd.Series(dd).kurt())}
    except Exception as ex:  # noqa: BLE001
        arms["stationarity_d_IS"] = {"error": str(ex)}
    return {"cells": out, "lines": L, "p": pv, "verdicts": {"llm_in_sample": v_is, "clean_holdout": v_ho}, "arms": arms}


# ============================================================================ OVL-V11-WKVT
def wkvt(pre, M, SIG, pr, off) -> dict:
    f = np.load(C.OUT / "premise_idm.npz")
    idm_w = f["idm_w"]
    target = pr["registered"]["wkvt_target_p1_wkvol"]
    s, m = P.refit(pre, M, SIG, idm_w, target, lambda ix: C.cell_mask(ix, "P1"))
    dc = P.d_cells_cvar(s, off)
    bf = boot_family(s, off, seed=C.SEED + 202)
    wv = np.load(C.OUT / "premise_wkvt.npz")
    lines, pv = {}, {}
    for i, c in enumerate(C.CELLS):
        pl = pr["registered"]["wkvt_placebo_lines"][c]
        v = np.r_[bf[c], -bf[c]]
        lines[c] = {"lo": min(pl["lo"], C.q(v, 0.05)), "hi": max(pl["hi"], C.q(v, 0.95)), "placebo_lo": pl["lo"], "placebo_hi": pl["hi"],
                    "boot_lo": C.q(v, 0.05), "boot_hi": C.q(v, 0.95)}
        fams = []
        for k in ("nosig", "noise"):
            a = wv[k][:, i]
            fams += [a, a - np.median(a)]
        fams += [bf[c], -bf[c]]
        pv[c] = pmax(dc[c], fams)
    d = dc["IS"]
    v_is = "supports" if (d > 0 and d > lines["IS"]["hi"]) else ("contradicts" if d < lines["IS"]["lo"] else "inconclusive")
    dh = dc["HO"]
    v_ho = "supports" if (v_is == "supports" and dh > 0 and dh > lines["HO"]["hi"]) else ("contradicts" if dh < lines["HO"]["lo"] else "inconclusive")
    pf = {nm: {c: perf(x[C.cell_mask(x.index, c)]) for c in C.CELLS} for nm, x in (("wkvt", s), ("v11", off))}
    j = pd.concat([s.rename("a"), off.rename("b")], axis=1).dropna().loc[C.IS0:C.IS1]
    return {"D": dc, "lines": lines, "p": pv, "tau_mult": m, "verdicts": {"llm_in_sample": v_is, "clean_holdout": v_ho}, "perf": pf,
            "corr_IS": float(np.corrcoef(j.a, j.b)[0, 1]), "stream": s}


def holm(ps: dict) -> dict:
    items = sorted(ps.items(), key=lambda kv: kv[1])
    n = len(items)
    out, run = {}, 0.0
    for r, (k, p) in enumerate(items):
        run = max(run, min(1.0, (n - r) * p))
        out[k] = run
    return out


def main() -> dict:
    t0 = time.time()
    pr = gate()
    pre, M, SIG = C.base()
    o = F.simulate(pre, M, SIGNAL=SIG, keep_inst=True)
    off = o["net"]
    if sha16(off) != pr["registered"]["official_sha16"]:
        raise SystemExit("V11VT: the official V11 stream changed since the premise (RB-1)")
    res = {"version": C.VERSION, "ts": pd.Timestamp.now("UTC").isoformat(timespec="seconds")}
    res["volcal"] = volcal(pre, M, SIG, pr, o)
    C.log("volcal", {c: round(v["VR5"], 4) for c, v in res["volcal"]["cells"].items()}, res["volcal"]["verdicts"])
    res["idmwk"] = idmwk(pre, M, SIG, pr)
    C.log("idmwk", {c: (round(v["t"], 2), round(v["mean_d"], 4)) for c, v in res["idmwk"]["cells"].items()}, res["idmwk"]["verdicts"])
    wk = wkvt(pre, M, SIG, pr, off)
    stream = wk.pop("stream")
    res["wkvt"] = wk
    C.log("wkvt", {c: round(v, 5) for c, v in wk["D"].items()}, wk["verdicts"])
    res["holm_IS"] = holm({"AUD-V11-VOLCAL": res["volcal"]["p"]["IS"]["p_hi"], "OSA-V11-IDMWK": res["idmwk"]["p"]["IS"]["p_hi"],
                           "OVL-V11-WKVT": res["wkvt"]["p"]["IS"]["p_hi"]})
    res["elapsed_s"] = round(time.time() - t0)
    C.save("res.json", res)
    pd.DataFrame({"wkvt": stream, "v11": off}).to_parquet(C.guard(C.OUT / "streams.parquet"))
    C.log("done", res["holm_IS"], res["elapsed_s"])
    return res


if __name__ == "__main__":
    main()
