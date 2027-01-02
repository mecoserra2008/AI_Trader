"""VIXST run (frozen at the premise commit; executed only after registration).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.vixst.run

AUD-V11-VIXCAL: Delta = mean z (top ex-ante VIX tercile weeks) - mean z (bottom), z_w = log(RV_{w+1} / target_w) (common's module
  doc). Lines per cell = widest centred 2.5 % / 97.5 % quantiles over (i) the VIX labels shifted >= 104 weeks, (ii) planted
  calibrated Student-t worlds (nu from the premise), (iii) the 8-week circular block bootstrap of the (z, label) pairs centred on
  the cell's delta and (iv) z reordered in 52-week blocks against the real labels (premise fix). IS supports iff Delta_IS > hi_IS
  and Delta > 0 in at least two of P1 (2005-09), P2 (2010-18), P3 (2019-26H1); contradicts iff Delta_IS < lo_IS. HO supports iff
  IS supports and Delta_HO > hi_HO; contradicts iff Delta_HO < lo_HO. Arms: Friday-close VIX, ES-EWM-vol state, VIX / VIX3M
  state, per-class sleeves, two-week horizon; bare t as a diagnostic only.
OVL-V11-VIXSCALE (only if the audit's IS verdict is not 'contradicts'): V11 with the engine's IDM multiplied by the week's
  multiplier exp(-/+ Delta_t / 2) (top / bottom tercile weeks from 2010-01-01; Delta_t the expanding purged estimate), held from the
  week-end close to the next; dSR = Sharpe(scaled) - Sharpe(V11) of daily net returns. Lines = widest centred 2.5 % / 97.5 % over
  (i) 200 random-state scalings (the real labels shifted >= 104 weeks over the scaled rows, the real Delta_t path, each a full
  engine run) and (ii) the centred stationary bootstrap of the paired daily returns (mean block 40 sessions = 8 weeks). IS
  (2010-01 .. 2026-06) supports iff dSR > 0 and dSR > hi and the max drawdown of the scaled stream, rescaled to V11's realised vol
  on the cell (the tau re-fit as an ex-post risk match; Sharpe is scale-free), is not worse than V11's; contradicts iff dSR < lo.
  HO supports iff IS supports and dSR_HO > hi_HO; contradicts iff dSR_HO < lo_HO.
"""

from __future__ import annotations

import hashlib
import json
import time

import numpy as np
import pandas as pd

from ai_trader.research.v11u import fastv11 as F
from ai_trader.research.v11vt import common as VT

from . import common as C

N_RAND = 200
BLOCK_D = 40.0


def gate() -> dict:
    p = C.OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("VIXST: premise.json missing (RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"VIXST: premise checks failed: {[k for k, v in pr['checks'].items() if not v]}")
    W = pd.read_parquet(C.OUT / "weeks.parquet")
    sh = hashlib.sha256(pd.util.hash_pandas_object(W[["row", "z", "lab"]], index=False).to_numpy().tobytes()).hexdigest()[:16]
    if sh != pr["build"]["weeks_sha16"]:
        raise SystemExit("VIXST: weeks.parquet changed since the premise (RB-1)")
    return pr


def cell(W: pd.DataFrame, c: str, zcol: str = "z", lcol: str = "lab"):
    m = W[f"cell_{c}"].to_numpy() & np.isfinite(W[zcol].to_numpy()) & np.isfinite(W[lcol].to_numpy())
    return W.loc[m, zcol].to_numpy(), W.loc[m, lcol].to_numpy(), W.loc[m, "n_next"].to_numpy().astype(int)


def stat_cells(W, nu, rng, zcol="z", lcol="lab", cells=C.CELLS, B=C.N_BOOT) -> dict:
    out = {}
    for c in cells:
        z, lab, nw = cell(W, c, zcol, lcol)
        if len(z) < 8 or (lab == 1).sum() == 0 or (lab == -1).sum() == 0:
            out[c] = {"n": int(len(z)), "delta": float("nan")}
            continue
        fams = C.cell_families(z, lab, nw, nu, rng, B=B, nshift=C.N_SHIFT_MAX)
        ln = C.lines(fams)
        d = C.delta(z, lab)
        t_, b_ = z[lab == 1], z[lab == -1]
        se = float(np.sqrt(t_.var(ddof=1) / len(t_) + b_.var(ddof=1) / len(b_))) if len(t_) > 1 and len(b_) > 1 else float("nan")
        out[c] = {"n": int(len(z)), "n_top": int((lab == 1).sum()), "n_bottom": int((lab == -1).sum()), "delta": d,
                  "mean_z_top": float(t_.mean()), "mean_z_mid": float(z[lab == 0].mean()) if (lab == 0).any() else float("nan"),
                  "mean_z_bottom": float(b_.mean()), "mean_z_all": float(z.mean()),
                  "ratio_top": float(np.exp(t_.mean())), "ratio_bottom": float(np.exp(b_.mean())),
                  "bare_t": d / se if se > 0 else float("nan"), "lo": ln["lo"], "hi": ln["hi"], "per_family": ln["per_family"],
                  **C.pvals(d, fams)}
    return out


def verdicts(sc: dict) -> dict:
    per = {p: sc[p]["delta"] for p in C.PERIODS}
    v_is = C.verdict_is(sc["IS"]["delta"], per, sc["IS"])
    v_ho = C.verdict_ho(v_is, sc["HO"].get("delta", float("nan")), sc["HO"]) if "lo" in sc["HO"] else "inconclusive"
    return {"llm_in_sample": v_is, "clean_holdout": v_ho}


def vix3m_state(W: pd.DataFrame) -> np.ndarray:
    """VIX / VIX3M (yfinance ^VIX, ^VIX3M on disk) at the last close strictly before the week-end session date, tercile on its
    trailing 156 weeks (the engine's weeks; labels from mid-2009)."""
    def px(nm):
        x = pd.read_parquet(C.ROOT / "data" / "raw" / "ext" / f"{nm}.parquet", columns=["ts", "close"])
        ix = pd.DatetimeIndex(x["ts"]).tz_convert("UTC").tz_localize(None).normalize()
        return pd.Series(x["close"].to_numpy(float), index=ix).sort_index()

    r = (px("IDX_VIX_1d") / px("IDX_VIX3M_1d")).dropna()
    t = pd.DatetimeIndex(W["t"])
    k = np.searchsorted(r.index.to_numpy(), t.to_numpy(), side="left") - 1          # strictly before t
    v = np.where(k >= 0, r.to_numpy()[np.maximum(k, 0)], np.nan)
    age = (t.to_numpy() - r.index.to_numpy()[np.maximum(k, 0)]) / np.timedelta64(1, "D")
    v = np.where((k >= 0) & (age <= C.STALE_D), v, np.nan)
    return C.tercile_labels(v)


def audit(pr: dict) -> dict:
    rng = np.random.default_rng(C.SEED + 1)
    W = pd.read_parquet(C.OUT / "weeks.parquet")
    nu = float(pr["build"]["nu"])
    sc = stat_cells(W, nu, rng)
    res = {"cells": sc, "verdicts": verdicts(sc), "nu": nu}
    C.log("[audit]", {c: (round(sc[c].get("delta", np.nan), 4), round(sc[c].get("lo", np.nan), 4), round(sc[c].get("hi", np.nan), 4)) for c in C.CELLS},
          res["verdicts"])
    # ---------------------------------------------------------------- arms (no verdict weight)
    arms = {}
    W["lab_v3m"] = vix3m_state(W)
    for nm, zc, lc in (("vix_fri", "z", "lab_fri"), ("es_vol", "z", "lab_es"), ("vix_over_vix3m", "z", "lab_v3m"), ("two_week", "z2", "lab")):
        a = stat_cells(W, nu, rng, zc, lc, cells=("IS", "P1", "P2", "P3"), B=1000)
        arms[nm] = {c: {k: a[c].get(k) for k in ("n", "delta", "lo", "hi", "p_hi", "p_lo")} for c in a}
    for c in pr["build"]["classes"]:
        a = stat_cells(W, nu, rng, f"z_{c}", "lab", cells=("IS",), B=1000)
        arms[f"class_{c}"] = {k: a["IS"].get(k) for k in ("n", "delta", "lo", "hi", "p_hi", "p_lo")}
    res["arms"] = arms
    C.log("[arms]", {k: (v["IS"]["delta"] if "IS" in v else v["delta"]) for k, v in arms.items()})
    return res


# ============================================================================ overlay
def overlay(pr: dict, aud: dict) -> dict:
    rng = np.random.default_rng(C.SEED + 2)
    pre, M, SIG = VT.base()
    o = F.simulate(pre, M, SIGNAL=SIG)
    off = o["net"]
    if hashlib.sha256(np.ascontiguousarray(off.to_numpy(float)).tobytes()).hexdigest()[:16] != C.RB1_SHA16:
        raise SystemExit("VIXST: the official stream changed (RB-1)")
    idm0 = np.asarray(o["idm"], float)
    W = pd.read_parquet(C.OUT / "weeks.parquet")
    t_ = pd.DatetimeIndex(W["t"])
    z, lab = W["z"].to_numpy(), W["lab"].to_numpy()
    valid = np.isfinite(z) & np.isfinite(lab) & (t_ >= C.IS0)
    dlt = C.expanding_delta(z, lab, valid)
    active = (t_ >= C.OV0) & np.isfinite(lab)
    rows = W["row"].to_numpy()
    T = len(pre.dates)

    def run_with(lab_use):
        mw = C.week_mult(lab_use, dlt, active)
        sm = C.session_mult(T, rows, mw)
        return VT.simulate_x(pre, M, SIG, idm=idm0 * sm)["net"], mw

    s, mw = run_with(lab)
    cells = {"IS": (C.OV0, C.IS1), "HO": (C.CUT, pre.dates[-1])}

    def dsr(a, b, c):
        lo, hi = cells[c]
        return C.sharpe(a.loc[lo:hi].to_numpy()) - C.sharpe(b.loc[lo:hi].to_numpy())

    D = {c: dsr(s, off, c) for c in cells}
    perf = {}
    for c, (lo, hi) in cells.items():
        a, b = s.loc[lo:hi], off.loc[lo:hi]
        a_m = a * (b.std(ddof=1) / a.std(ddof=1))
        perf[c] = {"sharpe_scaled": C.sharpe(a.to_numpy()), "sharpe_v11": C.sharpe(b.to_numpy()), "vol_scaled": float(a.std(ddof=1) * C.SQ),
                   "vol_v11": float(b.std(ddof=1) * C.SQ), "maxdd_scaled_riskmatched": C.max_dd(a_m.to_numpy()), "maxdd_scaled_raw": C.max_dd(a.to_numpy()),
                   "maxdd_v11": C.max_dd(b.to_numpy()), "corr": float(np.corrcoef(a, b)[0, 1])}
    # random-state scalings (labels shifted >= 104 weeks over the active rows; the real Delta_t path)
    act_ix = np.flatnonzero(active)
    na = len(act_ix)
    rand = {c: [] for c in cells}
    t0 = time.time()
    for _ in range(N_RAND):
        sh = int(rng.integers(C.MIN_SHIFT, na - C.MIN_SHIFT))
        lr = lab.copy()
        lr[act_ix] = np.roll(lab[act_ix], sh)
        sr, _ = run_with(lr)
        for c in cells:
            rand[c].append(dsr(sr, off, c))
    C.log("[overlay] random worlds", N_RAND, f"{time.time() - t0:.0f}s")
    lines, pv = {}, {}
    for c, (lo, hi) in cells.items():
        a, b = s.loc[lo:hi].to_numpy(), off.loc[lo:hi].to_numpy()
        ix = C.sb_daily_idx(len(a), C.N_BOOT, BLOCK_D, rng)
        bs = np.array([C.sharpe(a[i]) - C.sharpe(b[i]) for i in ix]) - D[c]
        fams = {"random_state": C.centred(np.array(rand[c])), "boot": bs}
        lines[c] = C.lines(fams)
        pv[c] = C.pvals(D[c], fams)
        lines[c]["random_state_median_raw"] = float(np.median(rand[c]))
    dd_ok = perf["IS"]["maxdd_scaled_riskmatched"] <= perf["IS"]["maxdd_v11"]
    if D["IS"] > 0 and D["IS"] > lines["IS"]["hi"] and dd_ok:
        v_is = "supports"
    elif D["IS"] < lines["IS"]["lo"]:
        v_is = "contradicts"
    else:
        v_is = "inconclusive"
    v_ho = C.verdict_ho(v_is, D["HO"], lines["HO"])
    mw_act = mw[active]
    res = {"D": D, "lines": lines, "p": pv, "perf": perf, "dd_ok": bool(dd_ok), "verdicts": {"llm_in_sample": v_is, "clean_holdout": v_ho},
           "delta_t": {"first_finite": str(t_[np.isfinite(dlt)].min().date()), "at_2010": float(dlt[np.searchsorted(t_, C.OV0)]),
                       "last": float(dlt[np.isfinite(dlt)][-1]), "q10": C.q(dlt[active], 0.1), "q50": C.q(dlt[active], 0.5), "q90": C.q(dlt[active], 0.9)},
           "mult": {"share_scaled": float((mw_act != 1).mean()), "q05": C.q(mw_act, 0.05), "q95": C.q(mw_act, 0.95)},
           "n_rand": N_RAND}
    C.log("[overlay]", D, res["verdicts"], perf["IS"])
    return res


def main() -> None:
    pr = gate()
    aud = audit(pr)
    out = {"version": C.VERSION, "audit": aud}
    C.save("res_audit.json", out)
    if aud["verdicts"]["llm_in_sample"] != "contradicts":
        out["overlay"] = overlay(pr, aud)
    else:
        out["overlay"] = {"not_run": True, "reason": "AUD-V11-VIXCAL contradicts in llm_in_sample (registered condition)"}
    ps = {"AUD-V11-VIXCAL": aud["cells"]["IS"]["p_hi"]}
    if not out["overlay"].get("not_run"):
        ps["OVL-V11-VIXSCALE"] = out["overlay"]["p"]["IS"]["p_hi"]
    order = sorted(ps, key=ps.get)
    holm, run_max = {}, 0.0
    for i, h in enumerate(order):
        run_max = max(run_max, min(1.0, (len(order) - i) * ps[h]))
        holm[h] = run_max
    out["holm_IS"] = holm
    C.save("res.json", out)
    C.log("[done]", aud["verdicts"], out["overlay"].get("verdicts"))


if __name__ == "__main__":
    main()
