"""D-MACROPC-P: the MACROPC premise (before registration; no statistic of macro factors against BTC variance on the real
alignment is computed here).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.macropc.premise

a  coverage and point-in-time: the 26 files (22 used, 4 excluded and why), effective_ts vs period ends and release lags, ALFRED
   vintages for the four revised monthly series (first vintage, pseudo-real-time share, file-vs-ALFRED feature gaps), panel NaNs
b  assumption checks on inputs: ADF + KPSS per candidate transform (the rule's window, origins before 2015) and on the IS window;
   BTC target and HAR terms (target side only); VIF and condition numbers before / after cluster compression; clusters per origin
c  RB-1: macro_models m1's stored evaluation re-evaluated from frozen code (m1_res.pkl -> evaluate_m1 == m1_eval.json) and m1
   re-run on the lake's vintages; the daily BTC series equals OSA-COTR-BTC's (tffbtc.data.btc_daily) and its 348 / 21 origins
d  PS-1(d): the DM HAC t of the primary on no-signal factor panels (every circular shift of the panel rows by >= 24 months and
   400 multivariate AAFT panels), bare-rule sizes and the registered lines (pooled, eras, HO, 12-month later blocks); arms'
   lines on every 4th shift
e  IP-1: power on planted worlds (partial r 0.2 / 0.3 / 0.4 on the real design); family label check on origin's ledger
"""

from __future__ import annotations

import json
import pickle
import sys
from datetime import date

import numpy as np
import pandas as pd

from . import common as C
from . import data as D
from . import models as M


def _flat(d, p=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flat(v, f"{p}/{k}"))
    elif isinstance(d, (list, tuple)):
        for i, v in enumerate(d):
            out.update(_flat(v, f"{p}[{i}]"))
    else:
        out[p] = d
    return out


def _cmp(a: dict, b: dict) -> dict:
    fa, fb = _flat(a), _flat(b)
    common = set(fa) & set(fb)
    mx, diff_keys = 0.0, []
    for k in sorted(common):
        x, y = fa[k], fb[k]
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
            if np.isnan(x) and np.isnan(y):
                continue
            dd = abs(float(x) - float(y))
            if dd > 0:
                diff_keys.append(k)
            mx = max(mx, dd)
        elif x != y:
            diff_keys.append(k)
    return {"leaves_a": len(fa), "leaves_b": len(fb), "common": len(common), "max_abs_diff": mx, "n_diff": len(diff_keys),
            "diff_keys": diff_keys[:25]}


# ============================================================================ a
def part_a(src: D.Sources, P: dict, Pf: dict, rows) -> dict:
    out = {"series": {}, "excluded": C.EXCLUDED}
    import polars as pl

    man = json.loads((C.MACRO / "manifest.json").read_text(encoding="utf-8"))["series"]
    for s, meta in man.items():
        df = pl.read_parquet(C.MACRO / f"{s}.parquet").to_pandas()
        monthly = meta["frequency"] == "monthly"
        obs = np.array([d for d in df.obs_date])
        eff = df.effective_ts.dt.tz_convert("UTC").dt.date.to_numpy()
        pend = np.array([D.month_add(o, 1) if monthly else date.fromordinal(o.toordinal() + 1) for o in obs])
        early = int(np.sum(eff < pend))
        lag = np.array([(e - p).days for e, p in zip(eff, pend, strict=True)])
        out["series"][s] = {"frequency": meta["frequency"], "rule": meta["known_ts_rule"], "rows": len(df),
                            "first_obs": str(obs.min()), "last_obs": str(obs.max()), "used": s in C.SERIES,
                            "source_in_primary": "ALFRED (lake)" if s in C.ALFRED else "file", "known_before_period_end": early,
                            "lag_days_median": float(np.median(lag)), "lag_days_min": int(lag.min()),
                            "revised_rows": int((df.revision > 0).sum())}
    out["n_files"], out["n_used"] = len(man), len(C.SERIES)
    # ALFRED: first vintage and pseudo-real-time share at the BTC origins
    alf = {}
    btc_orig = [m for m in rows.month]
    for s in C.ALFRED:
        fv0 = int(src.V.vintage_ts(s).min())
        fv = pd.Timestamp(fv0, unit="s" if fv0 < 10 ** 11 else ("ms" if fv0 < 10 ** 14 else "us" if fv0 < 10 ** 17 else "ns"))
        ps = [src.V.asof(s, D.utc(m))[2] for m in btc_orig]
        ki = [P["origins"].index(m) for m in btc_orig]
        a, f = P["Z"][ki, P["cols"].index(s)], Pf["Z"][ki, Pf["cols"].index(s)]
        ok = np.isfinite(a) & np.isfinite(f)
        alf[s] = {"first_vintage": str(fv.date()), "pseudo_share_btc_origins": float(np.mean(ps)),
                  "feature_mean_abs_gap_file_vs_alfred": float(np.mean(np.abs(a[ok] - f[ok]))),
                  "feature_sd": float(np.std(a[ok])), "corr_file_alfred": float(np.corrcoef(a[ok], f[ok])[0, 1])}
    out["alfred"] = alf
    Z = P["Z"]
    out["panel"] = {"origins": [str(P["origins"][0]), str(P["origins"][-1])], "rows": int(Z.shape[0]), "cols": int(Z.shape[1]),
                    "nan_cells_below_row0": int(np.isnan(Z[1:]).sum()),
                    "max_age_days_at_btc_origins": {s: float(np.nanmax(P["raw"][s]["age"][[P["origins"].index(m) for m in btc_orig]]))
                                                    for s in C.SERIES}}
    return out


# ============================================================================ b
def part_b(P: dict, rows) -> dict:
    origins = P["origins"]
    is_sel = np.array([date(2009, 2, 1) <= o < date.fromisoformat(C.CUT) for o in origins])
    st_is = {s: D.stationarity(P["Z"][is_sel, j]) for j, s in enumerate(P["cols"])}
    r = rows[rows.seg == "IS"]
    st_btc = {c: D.stationarity(r[c].to_numpy(float)) for c in ("y", "xw", "xm", "xq")}
    ki = origins.index(date(2026, 6, 1))
    mf = M.MacroFit(P["Z"][: ki + 1])
    S = mf.std(P["Z"][1: ki + 1])
    v_all, v_rep = M.vif(S), M.vif(S[:, mf.reps])
    cn_all, cn_rep = float(np.linalg.cond(np.corrcoef(S, rowvar=False))), float(np.linalg.cond(np.corrcoef(S[:, mf.reps], rowvar=False)))
    cols = [P["cols"][j] for j in mf.keep]
    members = {}
    for c in sorted(set(mf.labels)):
        mem = [cols[j] for j in np.where(mf.labels == c)[0]]
        rep = [cols[j] for j in mf.reps if mf.labels[j] == c][0]
        members[rep] = mem
    rk = M.row_k(rows, origins)
    oos = M.oos_index(rows)
    nreps = [len(M.MacroFit(P["Z"][: rk[i] + 1]).reps) for i in oos]
    return {"choice": P["choice"], "tests_spec_window": P["tests"], "tests_is_window_chosen": st_is, "btc_is": st_btc,
            "is_end_origin": "2026-06-01", "kept": cols, "n_reps_is_end": len(mf.reps), "clusters_is_end": members,
            "vif_all": {cols[j]: float(v_all[j]) for j in range(len(cols))}, "vif_reps": {cols[j]: float(v_rep[k]) for k, j in enumerate(mf.reps)},
            "vif_max_all": float(v_all.max()), "vif_max_reps": float(v_rep.max()), "cond_all": cn_all, "cond_reps": cn_rep,
            "pca_evr_is_end": mf.evr.tolist(), "n_reps_per_origin": {"min": int(min(nreps)), "median": float(np.median(nreps)),
                                                                     "max": int(max(nreps))}}


# ============================================================================ c
def part_c(daily) -> dict:
    from ai_trader.research import macro_models as MM

    res = pickle.load(open(C.ROOT / "data/research/macro_models/m1_res.pkl", "rb"))
    V = MM.Vintages(MM.M1_VAR + sorted({s for v in MM.BRIDGE_SETS.values() for s in v}) + ["GDPC1", "PCEPI"])
    res["_V"] = V
    st = json.loads((C.ROOT / "data/research/macro_models/m1_eval.json").read_text(encoding="utf-8"))["eval"]
    ev = json.loads(json.dumps(MM._strip(MM.evaluate_m1(res)), default=float))
    stored = _cmp(ev, st)
    r2 = MM.run_m1(V, log=lambda *a: None)
    ev2 = json.loads(json.dumps(MM._strip(MM.evaluate_m1(r2)), default=float))
    rerun = _cmp(ev2, st)
    n_st, n_re = len(res["recs"]), len(r2["recs"])
    del V, res, r2
    import gc

    gc.collect()
    h0 = lambda e: e["horizons"]["0"]["AR12"]  # noqa: E731
    key = {"stored": {k: h0(st)[k] for k in ("test_rmse", "n_test", "holdout_rmse", "n_holdout")},
           "rerun": {k: h0(ev2)[k] for k in ("test_rmse", "n_test", "holdout_rmse", "n_holdout")},
           "selected": [st["selected"], ev2["selected"]], "origins_stored": n_st, "origins_rerun": n_re}
    from ai_trader.research.tffbtc import data as TD

    td = TD.btc_daily()
    a = daily.set_index("d").r
    b = td.set_index("d").r
    com = a.index.intersection(b.index)
    dr = np.abs(a.loc[com].to_numpy(float) - b.loc[com].to_numpy(float))
    dr = dr[np.isfinite(dr)]
    cp = TD.cotr_panel(TD.tff_weekly(), td)
    return {"m1_stored_eval": stored, "m1_rerun": rerun, "m1_key": key,
            "btc_daily_vs_cotr": {"days_a": len(a), "days_b": len(b), "common": len(com), "max_abs_diff_r": float(dr.max()) if len(dr) else None,
                                  "same_dates": bool(len(a) == len(b) == len(com))},
            "cotr_origins": cp.groupby("seg").size().to_dict()}


# ============================================================================ d
def _lines(ts_by_family: dict, key: str, floor: float = 1.645) -> dict:
    """Registered lines = the null's own 5 % quantiles, the more conservative over the families (no +-1.645 floor: the DM t of
    a nested model is centred near -1 on no-signal panels, so the bare +-1.645 rule is undersized on the pass side and falsely
    contradicts about a fifth of null panels; the bare sizes are reported beside)."""
    qs = {f: (float(np.nanquantile(v[key], 0.95)), float(np.nanquantile(v[key], 0.05))) for f, v in ts_by_family.items() if len(v[key])}
    return {"pass": max(q[0] for q in qs.values()), "contra": min(q[1] for q in qs.values()),
            "q": {f: {"q95": q[0], "q05": q[1]} for f, q in qs.items()},
            "bare_size_pass": {f: float(np.nanmean(np.asarray(v[key]) > floor)) for f, v in ts_by_family.items()},
            "bare_size_contra": {f: float(np.nanmean(np.asarray(v[key]) < -floor)) for f, v in ts_by_family.items()}}


def part_d(P: dict, rows, rows_h, rk_h) -> dict:
    Z = P["Z"]
    oos, rk = M.oos_index(rows), M.row_k(rows, P["origins"])
    base = M.forecasts(rows, oos, "har")
    masks = M.seg_masks(rows, oos)
    K = Z.shape[0] - 1
    shifts = list(range(C.SHIFT_MIN, K - C.SHIFT_MIN + 1))
    rng = np.random.default_rng(C.SEED)
    fam = {"shift": {k: [] for k in ("pooled", "E1", "E2", "HO", "later", "mse_pooled")},
           "aaft": {k: [] for k in ("pooled", "E1", "E2", "HO", "later", "mse_pooled")}}

    def world(Zw, f):
        des = M.designs(Zw, rk, oos, ("pc3",))
        fc = M.forecasts(rows, oos, "ols", des)
        c = M.dm_cells(rows, oos, base, fc)
        for s in ("pooled", "E1", "E2", "HO"):
            fam[f][s].append(c[s]["t"])
        fam[f]["later"].extend(M.blocks_t(c["_d"], masks["pooled"]))
        fam[f]["mse_pooled"].append(M.dm_cells(rows, oos, base, fc, loss="mse")["pooled"]["t"])

    for j, s in enumerate(shifts):
        world(M.shift_panel(Z, s), "shift")
        if j % 40 == 0:
            C.log(f"  shift world {j + 1}/{len(shifts)}")
    for j in range(C.N_AAFT):
        world(M.aaft_panel(Z, rng), "aaft")
        if j % 100 == 0:
            C.log(f"  aaft world {j + 1}/{C.N_AAFT}")
    L = {"pooled": _lines(fam, "pooled"), "E1": _lines(fam, "E1"), "E2": _lines(fam, "E2"), "HO": _lines(fam, "HO"),
         "later": _lines(fam, "later"), "mse_pooled": _lines(fam, "mse_pooled")}
    lines = {"pass": L["pooled"]["pass"], "contra": L["pooled"]["contra"],
             "era_contra": {e: L[e]["contra"] for e in C.ERAS}, "ho_pass": L["HO"]["pass"], "ho_contra": L["HO"]["contra"],
             "later_pass": L["later"]["pass"], "later_contra": L["later"]["contra"]}
    # null verdict rates of the registered rule (the rule's real size)
    rate = {}
    for f, v in fam.items():
        sup = con = 0
        for w in range(len(v["pooled"])):
            cells = {"pooled": {"n": 114, "t": v["pooled"][w], "d": 1.0 if v["pooled"][w] > 0 else -1.0},
                     **{e: {"n": 60, "t": v[e][w]} for e in C.ERAS}}
            vv = M.is_verdict(cells, lines)
            sup += vv == "supports"
            con += vv == "contradicts"
        rate[f] = {"supports": sup / len(v["pooled"]), "contradicts": con / len(v["pooled"]), "worlds": len(v["pooled"])}
    # arms (no verdict weight): every ARM_SHIFT_STEP-th shift
    arms = {k: {"pooled": [], "E2": [], "HO": []} for k in ("inter", "nocomp", "ridge", "pls", "gbt", "hourly")}
    oos_h = M.oos_index(rows_h)
    base_h = M.forecasts(rows_h, oos_h, "har")
    for j, s in enumerate(shifts[:: C.ARM_SHIFT_STEP]):
        Zw = M.shift_panel(Z, s)
        des = M.designs(Zw, rk, oos, ("pc3", "reps", "nocomp"))
        for k in ("inter", "nocomp", "ridge", "pls", "gbt"):
            c = M.dm_cells(rows, oos, base, M.forecasts(rows, oos, k, des))
            for sg in arms[k]:
                arms[k][sg].append(c[sg]["t"])
        dh = M.designs(Zw, rk_h, oos_h, ("pc3",))
        c = M.dm_cells(rows_h, oos_h, base_h, M.forecasts(rows_h, oos_h, "ols", dh))
        for sg in arms["hourly"]:
            arms["hourly"][sg].append(c[sg]["t"])
        if j % 10 == 0:
            C.log(f"  arm world {j + 1}/{len(shifts[:: C.ARM_SHIFT_STEP])}")
    arm_lines = {k: {sg: _lines({"shift": {sg: v[sg]}}, sg) for sg in v} for k, v in arms.items()}
    return {"n_shift": len(shifts), "n_aaft": C.N_AAFT, "detail": L, "lines": lines, "null_rule_rates": rate,
            "arm_lines": arm_lines, "n_arm_worlds": len(shifts[:: C.ARM_SHIFT_STEP]),
            "t_null_summary": {f: {s: {"mean": float(np.nanmean(v[s])), "sd": float(np.nanstd(v[s]))} for s in ("pooled", "E1", "E2", "HO")}
                               for f, v in fam.items()}}


# ============================================================================ e
def part_e(P: dict, rows, lines: dict) -> dict:
    oos, rk = M.oos_index(rows), M.row_k(rows, P["origins"])
    des = M.designs(P["Z"], rk, oos, ("pc3",))
    ki = P["origins"].index(date(2026, 6, 1))
    mf = M.MacroFit(P["Z"][: ki + 1])
    z = mf.pc3(P["Z"][rk])[:, 0]
    isr = (rows.seg == "IS").to_numpy()
    z = (z - z[isr].mean()) / z[isr].std()
    y = rows.y.to_numpy(float)
    X = D.har_X(rows)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    se = e.std()
    rng = np.random.default_rng(C.SEED + 5)
    masks = M.seg_masks(rows, oos)
    out = {}
    for rho in C.RHOS:
        sup = ho = ho_alone = 0
        later = []
        for _ in range(C.N_POWER):
            es = np.roll(e, int(rng.integers(1, len(e))))
            ys = X @ b + rho * se * z + np.sqrt(1 - rho ** 2) * es
            base = M.forecasts(rows, oos, "har", y=ys)
            fc = M.forecasts(rows, oos, "ols", des, y=ys)
            c = M.dm_cells(rows, oos, base, fc, y=ys)
            v = M.is_verdict(c, lines)
            sup += v == "supports"
            ho += M.ho_verdict(c, lines, v) == "supports"
            ho_alone += bool(c["HO"]["d"] > 0 and c["HO"]["t"] > lines["ho_pass"])
            bt = M.blocks_t(c["_d"], masks["pooled"])
            later.extend([t > lines["later_pass"] for t in bt])
        out[str(rho)] = {"is_support": sup / C.N_POWER, "ho_support_joint": ho / C.N_POWER, "ho_alone": ho_alone / C.N_POWER,
                         "later_12m": float(np.mean(later))}
    return {"power": out, "planted": "z = PC1 of the representatives fitted at 2026-06-01 (standardized on IS rows); y* = HAR fit "
            "+ rho sd(e) z + sqrt(1 - rho^2) e shifted circularly (real HAR residuals); target only, HAR terms real"}


def family_check() -> dict:
    from ai_trader.research import ledger as LG

    root = C.ledger_root()
    return {"family_of": LG.family_of(C.FAMILY, root=root), "n_forecast": LG.n_trials("FORECAST", root=root),
            "n_program": LG.n_trials("PROGRAM", root=root)}


def checks(a, b, c, d, e, fam, rows, rows_h) -> dict:
    m = M.seg_masks(rows, M.oos_index(rows))
    ck = {
        "a_22_used_4_excluded": a["n_files"] == 26 and a["n_used"] == 22 and len(C.EXCLUDED) == 4,
        "a_no_value_before_period_end": all(v["known_before_period_end"] == 0 for k, v in a["series"].items() if k in C.SERIES),
        "a_alfred_vintages": all(k in a["alfred"] for k in C.ALFRED),
        "a_panel_complete": a["panel"]["nan_cells_below_row0"] == 0,
        "b_transforms_chosen": len(b["choice"]) == 22,
        "c_m1_stored_eval_exact": c["m1_stored_eval"]["max_abs_diff"] == 0 and c["m1_stored_eval"]["n_diff"] == 0
        and c["m1_stored_eval"]["common"] == c["m1_stored_eval"]["leaves_b"],
        "c_btc_daily_equal": c["btc_daily_vs_cotr"]["same_dates"] and (c["btc_daily_vs_cotr"]["max_abs_diff_r"] or 0) == 0,
        "c_cotr_origins_348_21": c["cotr_origins"].get("IS") == 348 and c["cotr_origins"].get("HO") == 21,
        "d_rows": int(m["pooled"].sum()) >= C.MIN_N["pooled"] and all(int(m[e_].sum()) >= C.MIN_N["era"] for e_ in C.ERAS)
        and int(m["HO"].sum()) >= C.MIN_N["HO"],
        "d_null_worlds": d["n_shift"] >= 150 and d["n_aaft"] == C.N_AAFT,
        "d_lines_finite": all(C.finite(v) for k, v in d["lines"].items() if k != "era_contra") and all(C.finite(v) for v in d["lines"]["era_contra"].values()),
        "e_power": all(C.finite(v["is_support"]) for v in e["power"].values()),
        "f_family_forecast": fam["family_of"] == "FORECAST",
        "h_hourly_rows": len(rows_h) >= 30,
    }
    return ck


def main(argv: list[str]) -> int:
    C.log("MACROPC premise: panel")
    src = D.Sources(alfred=True)
    P = D.panel(src)
    Pf = D.panel(D.Sources(alfred=False), choice=P["choice"])
    bn = D.bn_hourly()
    daily = D.btc_daily(bn=bn)
    rows = D.monthly_rows(D.daily_sq(daily))
    dvh = {k: v for k, v in D.hourly_daily_rv(bn).items() if k >= date(2021, 1, 1)}
    rows_h = D.monthly_rows(dvh, lo="2021-04-01")
    rk_h = M.row_k(rows_h, P["origins"])
    C.log("part a")
    a = part_a(src, P, Pf, rows)
    C.log("part b")
    b = part_b(P, rows)
    import gc

    del src, Pf
    gc.collect()
    C.log("part c")
    c = part_c(daily)
    gc.collect()
    C.log("part d")
    d = part_d(P, rows, rows_h, rk_h)
    C.log("part e")
    e = part_e(P, rows, d["lines"])
    fam = family_check()
    # descriptive, target side only: daily- vs hourly-measured monthly log RV (no macro)
    j = rows.merge(rows_h[["month", "y"]], on="month", suffixes=("", "_h"))
    rvcmp = {"months": len(j), "corr_logrv": float(np.corrcoef(j.y, j.y_h)[0, 1]), "mean_diff_log": float((j.y_h - j.y).mean())}
    ck = checks(a, b, c, d, e, fam, rows, rows_h)
    m = M.seg_masks(rows, M.oos_index(rows))
    out = {"version": C.VERSION, "a": a, "b": b, "c": c, "d": d, "e": e, "family": fam, "rv_daily_vs_hourly": rvcmp,
           "rows": {"btc_rows": len(rows), "oos": {k: int(v.sum()) for k, v in m.items()}, "first": str(rows.month.min()),
                    "last": str(rows.month.max()), "hourly_rows": len(rows_h), "hourly_first": str(rows_h.month.min())},
           "checks": ck, "all_pass": all(ck.values()), "pins": C.pins(), "inputs": C.input_hashes()}
    C.save("premise.json", out)
    C.log("checks", ck, "all_pass", out["all_pass"])
    C.log("lines", d["lines"])
    C.log("power", e["power"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
