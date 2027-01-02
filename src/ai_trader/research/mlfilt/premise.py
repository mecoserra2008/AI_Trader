"""D-MLFILT-P (MLFILT premise; descriptive): point-in-time features, RB-1 reproductions, feature coverage per origin, PS-1(d) null
families of the registered statistic with the real design, IP-1 power and the pipeline's RAM / runtime under the light slot,
committed alone before registration and before any MLFILT statistic.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.mlfilt.premise features | rb1 | timing | nulls | assemble

features  the eight entry features (common.FEATS) per stream trade from read-only inputs -> features.npz, features.json (coverage
          and conditioner counts only; no outcome is read). Also the stop distance (shown to be a function of sigma and side).
rb1       D-BYSTREAM-P's stored counts from the frozen stream; SPECLIQ's tercile counts and per-trade labels recomputed; the entry rule
          (|s| >= 0.30, sign = side) and sigma re-derived from captrue.data.coin_stream; H-WS12-6's IS / HO trade counts on bn from
          ws12_meta.trades() with its quarterly fold rule (a code check).
timing    one walk-forward pipeline per learner on SHUFFLED labels (never the real ones): seconds per fit, peak RSS.
nulls     the primary (logistic) pipeline re-run on labels permuted within entry months (perm_month, centred; D on permuted R),
          the same fits read on real R (shufm_real) and globally shuffled labels read on real R (shufg_real); whole-block
          bootstraps of both skews on placebo kept sets (shuffled-label fits); lines, sizes, the ideation rule, the bare CR1 t, and
          IP-1 power. Also for the two arms (hedged R, liquid tercile). The real filter is NOT fitted here.
assemble  checks, registered choices, sha256 of the inputs -> premise.json.
"""

from __future__ import annotations

import sys
import time

import numpy as np

from . import common as C


def _stream():
    from ai_trader.research.bystream import common as BS

    C.upstream_gate()
    return BS.read_stream(), BS.load("premise.json")


def _rss_mb() -> float:
    try:
        import psutil

        return psutil.Process().memory_info().peak_wset / 2**20
    except Exception:  # noqa: BLE001
        return float("nan")


# ============================================================================ features
def features() -> dict:
    from ai_trader.research.captrue import data as CD

    S, _ = _stream()
    syms = sorted(set(S["symbol"].tolist()))
    n = len(S["entry_ms"])
    d0 = C.GRID_START // C.DAY
    nd = int((C.BS.BY_END - C.GRID_START) // C.DAY) + 1
    t0 = C.GRID_START
    nh = int((C.BS.BY_END - C.GRID_START) // C.H1) + 24
    Q = np.zeros((len(syms), nd))
    first = np.full(len(syms), 10**9, np.int64)
    last = np.full(len(syms), -1, np.int64)
    first_ms = np.full(n, C.INF, np.int64)
    s_ent = np.full(n, np.nan)
    sig_ent = np.full(n, np.nan)
    beta = np.full(n, np.nan)
    btc_b = C.SQ.read_bars("BTCUSDT")
    rb = C.SQ.coin_returns(btc_b, t0, nh, burn=0)
    st, _, _ = CD.coin_stream("BTCUSDT")
    db = st["data"]["BTCUSDT"]
    btc_s = dict(zip(np.asarray(db["close_ms"], np.int64).tolist(), np.asarray(db["s"], float).tolist()))
    missing, no_stream = [], []
    h_end = ((S["entry_ms"].astype(np.int64) - t0) // C.H1).astype(np.int64)
    for k, s in enumerate(syms):
        ii = np.flatnonzero(S["symbol"] == s)
        b = C.SQ.read_bars(s)
        if b is None:
            missing.append(s)
            continue
        Q[k], first[k], last[k] = C.SQ.qv_days(b, d0, nd)
        first_ms[ii] = b["first_ms"]
        r = C.SQ.coin_returns(b, t0, nh)
        for i in ii:
            beta[i] = C.beta_at(r, rb, int(h_end[i]))
        cs, _, _ = CD.coin_stream(s)
        if cs is None:
            no_stream.append(s)
        else:
            d = cs["data"][s]
            cm = np.asarray(d["close_ms"], np.int64)
            j = np.searchsorted(cm, S["entry_ms"][ii])
            ok = (j < len(cm)) & (cm[np.minimum(j, len(cm) - 1)] == S["entry_ms"][ii])
            s_ent[ii[ok]] = np.asarray(d["s"], float)[j[ok]]
            sig_ent[ii[ok]] = np.asarray(d["sigma"], float)[j[ok]]
        if k % 100 == 0:
            C.log(f"[features] {k}/{len(syms)}")
    lab_t, T = C.SQ.tercile_table(Q, first, last)
    P = C.pct_rank(T)
    row = np.asarray([syms.index(s) for s in S["symbol"]], np.int64)
    dg = (S["entry_ms"] // C.DAY - d0).astype(np.int64)
    liq = P[row, dg]
    lab = lab_t[row, dg]
    side = S["side"].astype(float)
    btc = side * np.asarray([btc_s.get(int(t), np.nan) for t in S["entry_ms"]], float)
    btc_missing = int(np.isnan(btc).sum())
    btc = np.nan_to_num(btc, nan=0.0)
    cb = np.load(C.ROOT / "data" / "research" / "clusbr" / "features.npz")
    brd = np.where(cb["qual"], cb["B"], 0.5)
    sq = np.load(C.ROOT / "data" / "research" / "specliq" / "features.npz")
    young = C.young_flag(S["entry_ms"].astype(np.int64), first_ms)
    young_old = (S["entry_ms"] // C.DAY - first_ms // C.DAY) < C.YOUNG_D          # SPECLIQ's definition (censored at the file start)
    sigma = np.asarray(S["sigma"], float)
    X = np.c_[np.abs(s_ent), np.log(sigma), liq, young.astype(float), side, brd, btc, beta]
    entry, stop = np.asarray(S["entry"], float), np.asarray(S["stop"], float)
    stopd = np.abs(entry - stop) / entry
    stopd_fn = np.where(side > 0, 1 - np.exp(-C.BS.K_STOP * sigma), np.exp(C.BS.K_STOP * sigma) - 1)
    C.guard(C.OUT / "features.npz")
    np.savez_compressed(C.OUT / "features.npz", X=X, stopd=stopd, lab=lab, lab_sq=sq["lab"], hR=sq["hR"], s_ent=s_ent, sig_ent=sig_ent,
                        young_old=young_old, first_ms=first_ms)
    seg = np.where(S["entry_ms"] < C.BS.CUT, "IS", "HO")
    cen = {sg: {"trades": int((seg == sg).sum()), "finite": {f: int(np.isfinite(X[seg == sg, j]).sum()) for j, f in enumerate(C.FEATS)},
                "young_registered": int((young & (seg == sg)).sum()), "young_specliq_censored": int((young_old & (seg == sg)).sum()),
                "brd_qualified": int((cb["qual"] & (seg == sg)).sum()), "shorts": int(((side < 0) & (seg == sg)).sum())} for sg in C.SEG_LIST}
    out = {"census": cen, "syms": len(syms), "missing_by1h": missing, "no_coin_stream": no_stream, "btc_missing_at_entry_close": btc_missing,
           "stop_distance": {"max_abs_diff_vs_fn_of_sigma_side": float(np.nanmax(np.abs(stopd - stopd_fn))),
                             "corr_log_stopd_log_sigma": float(np.corrcoef(np.log(stopd), np.log(sigma))[0, 1])},
           "grid": {"d0": int(d0), "nd": nd, "t0": t0, "nh": nh}}
    C.save("features.json", out)
    C.log("[features]", out)
    return out


# ============================================================================ rb1
def rb1() -> dict:
    import json

    S, bp = _stream()
    F = C.load_features()
    closed = S["exit_i"] < C.INF
    seg = np.where(S["entry_ms"] < C.BS.CUT, "IS", "HO")
    bys = {sg: {"trades": int((seg == sg).sum()), "closed": int(((seg == sg) & closed).sum()), "open_at_end": int(((seg == sg) & ~closed).sum()),
                "coins_with_trades": int(len(set(S["symbol"][seg == sg].tolist())))} for sg in C.SEG_LIST}
    bys_ok = all(bys[s][k] == bp["counts"][s][k] for s in C.SEG_LIST for k in bys[s])
    sqf = json.loads((C.ROOT / "data" / "research" / "specliq" / "features.json").read_text(encoding="utf-8"))
    terc = {sg: {str(t): int(((seg == sg) & (F["lab"] == t)).sum()) for t in (-1, 0, 1, 2)} for sg in C.SEG_LIST}
    terc_ok = all(terc[sg] == sqf["census"][sg]["tercile"] for sg in C.SEG_LIST) and bool(np.all(F["lab"] == F["lab_sq"]))
    young_sq = {sg: int(((seg == sg) & F["young_old"]).sum()) for sg in C.SEG_LIST}
    young_ok = young_sq["IS"] == sqf["census"]["IS"]["young"] and young_sq["HO"] == sqf["census"]["HO"]["young"]
    s = F["s_ent"]
    rule = {"found": int(np.isfinite(s).sum()), "abs_ge_030": int((np.abs(s) >= 0.30 - 1e-12).sum()),
            "sign_eq_side": int((np.sign(s) == S["side"]).sum()),
            "sigma_max_rel_diff": float(np.nanmax(np.abs(F["sig_ent"] / np.asarray(S["sigma"], float) - 1)))}
    rule_ok = rule["found"] == len(s) and rule["abs_ge_030"] == len(s) and rule["sign_eq_side"] == len(s) and rule["sigma_max_rel_diff"] < 1e-9
    # H-WS12-6 (bn stress trades, zoo_ensemble + trend_4h, base, closed) with ws12_meta's quarterly fold rule: a code check
    ws = {}
    try:
        from ai_trader.research import ws12_meta as WM

        d = WM.trades()
        ent = d["entry_ts"].dt.replace_time_zone(None).cast(__import__("polars").Datetime("us")).to_numpy()
        ex = d["exit_ts"].dt.replace_time_zone(None).cast(__import__("polars").Datetime("us")).to_numpy()
        cut = np.datetime64("2026-07-01")
        asof = np.datetime64("2026-11-25")
        qs = np.arange(np.datetime64("2023-01"), np.datetime64("2027-01"), np.timedelta64(3, "M")).astype("datetime64[us]")
        cov = np.zeros(len(ent), bool)
        for qi in range(len(qs) - 1):
            a, b = qs[qi], qs[qi + 1]
            te = (ent >= a) & (ent < b)
            tr = (ex < a - np.timedelta64(1, "D")) & (ent < a)
            if te.sum() and tr.sum() >= 200:
                cov |= te
        ws = {"rows": int(len(ent)), "IS_all": int((cov & (ent < cut)).sum()), "HO_all": int((cov & (ent >= cut)).sum()),
              "HO_all_before_asof": int((cov & (ent >= cut) & (ent < asof)).sum()), "stored": {"IS_all": 4172, "HO_all": 293},
              "note": "meta_features.parquet (data/research/ws12) is not on disk, so accepted / rejected counts (1,521 / 2,651; 121 / 172) cannot be re-fitted without writing outside data/research/mlfilt; the fold-covered trade counts are the check"}
        ws["match"] = ws["IS_all"] == 4172 and (ws["HO_all"] == 293 or ws["HO_all_before_asof"] == 293)
    except Exception as ex:  # noqa: BLE001 - reported, not hidden
        ws = {"error": f"{type(ex).__name__}: {ex}", "match": False}
    out = {"bystream": bys, "bystream_ok": bys_ok, "specliq_terciles": terc, "specliq_terciles_ok": bool(terc_ok), "specliq_young": young_sq,
           "specliq_young_ok": bool(young_ok), "entry_rule": rule, "entry_rule_ok": bool(rule_ok), "ws12_6": ws}
    C.save("premise_rb1.json", out)
    C.log("[rb1]", out)
    return out


# ============================================================================ the design shared by nulls / run
def setup() -> dict:
    S, _ = _stream()
    F = C.load_features()
    dz = C.design(S)
    e = S["entry_ms"].astype(np.int64)
    ex = np.where(dz["closed"], S["exit_i"], C.INF).astype(np.int64)
    orgs = C.origins(e, ex, dz["closed"], C.BS.BY_END)
    return {"S": S, "F": F, "dz": dz, "e": e, "ex": ex, "orgs": orgs, "R": S["R"], "X": F["X"]}


def coverage(ds: dict) -> dict:
    X, e, orgs, closed = ds["X"], ds["e"], ds["orgs"], ds["dz"]["closed"]
    rows = []
    for k, o in enumerate(orgs):
        o1 = orgs[k + 1] if k + 1 < len(orgs) else C.INF
        te = closed & (e >= o) & (e < o1)
        tr = C.train_mask(e, ds["ex"], closed, o)
        rows.append({"origin": C.iso(o), "n_train": int(tr.sum()), "n_test": int(te.sum()),
                     "finite_share_test": {f: float(np.mean(np.isfinite(X[te, j]))) for j, f in enumerate(C.FEATS)},
                     "young_test": int(X[te, 3].sum()), "short_share_test": float(np.mean(X[te, 4] < 0))})
    return {"origins": rows, "n_origins": len(orgs), "first_origin": C.iso(orgs[0]), "last_origin": C.iso(orgs[-1])}


def metric_masks(ds: dict, tested: np.ndarray, sg: str) -> dict:
    """Evaluation masks for one segment: all tested closed trades (net), those with finite hedged R (hed), the top tercile (liq)."""
    seg = ds["dz"]["seg"] == sg
    allm = tested & seg & ds["dz"]["closed"]
    return {"net": allm, "hed": allm & np.isfinite(ds["F"]["hR"]), "liq": allm & (ds["F"]["lab"] == 2)}


def eval_world(ds: dict, kept: np.ndarray, tested: np.ndarray, R: np.ndarray, hR: np.ndarray) -> dict:
    out = {}
    for sg in C.SEG_LIST:
        mm = metric_masks(ds, tested, sg)
        blk = ds["dz"]["blk"]
        for met, y in (("net", R), ("hed", hR), ("liq", R)):
            a = mm[met]
            ix = np.flatnonzero(a)
            st = C.dstat(y[ix], kept[ix], np.ones(len(ix), bool), blk[ix])
            out[(sg, met)] = (st["D"], st["se"], st["t"])
    return out


# ============================================================================ timing (shuffled labels only)
def timing() -> dict:
    ds = setup()
    rng = np.random.default_rng(C.SEED + 1)
    closed = ds["dz"]["closed"]
    Rs = ds["R"].copy()
    ci = np.flatnonzero(closed)
    Rs[ci] = Rs[ci][rng.permutation(len(ci))]
    out = {"n_origins": len(ds["orgs"])}
    for model in ("logit", "ridge", "lgbm", "mlp"):
        t = time.time()
        w = C.walk(ds["X"], Rs, ds["e"], ds["ex"], closed, ds["orgs"], model=model, seed=0)
        dt = time.time() - t
        out[model] = {"seconds_per_pipeline": dt, "seconds_per_fit": dt / len(ds["orgs"]), "tested": int(w["tested"].sum()), "peak_rss_mb": _rss_mb()}
        C.log("[timing]", model, out[model])
    C.save("premise_timing.json", out)
    return out


# ============================================================================ nulls
def nulls(n_world: int = C.N_WORLD) -> dict:
    ds = setup()
    rng = np.random.default_rng(C.SEED + 10)
    closed = ds["dz"]["closed"]
    ci = np.flatnonzero(closed)
    mon = ds["dz"]["month"][ci]
    R, hR = ds["R"], ds["F"]["hR"]
    keys = [(sg, met) for sg in C.SEG_LIST for met in ("net", "hed", "liq")]
    res = {f: {k: [] for k in keys} for f in C.FAMS}
    placebo = []
    t_start = time.time()
    for w in range(n_world):
        # perm_month: outcomes permuted within entry months (training labels and evaluation alike); shufm_real: the same fit read on real R
        p = C.perm_within(np.arange(len(ci)), mon, rng)
        Rp, hRp = R.copy(), hR.copy()
        Rp[ci], hRp[ci] = R[ci][p], hR[ci][p]
        wk = C.walk(ds["X"], Rp, ds["e"], ds["ex"], closed, ds["orgs"])
        ev_p = eval_world(ds, wk["kept"], wk["tested"], Rp, hRp)
        ev_r = eval_world(ds, wk["kept"], wk["tested"], R, hR)
        # shufg_real: labels shuffled over the whole stream, read on real R
        g = rng.permutation(len(ci))
        Rg = R.copy()
        Rg[ci] = R[ci][g]
        wg = C.walk(ds["X"], Rg, ds["e"], ds["ex"], closed, ds["orgs"])
        ev_g = eval_world(ds, wg["kept"], wg["tested"], R, hR)
        for k in keys:
            res["perm_month"][k].append(ev_p[k])
            res["shufm_real"][k].append(ev_r[k])
            res["shufg_real"][k].append(ev_g[k])
        if w < 20:
            placebo.append((wg["kept"].copy(), wg["tested"].copy()))
        if w % 50 == 0:
            C.log(f"[nulls] world {w}/{n_world} ({time.time() - t_start:.0f} s)")
    arr = {f: {k: np.asarray(v, float) for k, v in res[f].items()} for f in ("perm_month", "shufm_real", "shufg_real")}
    # perm_month enters centred at its own mean (the between-month part; SPECLIQ's fix 2); the raw draws kept for the ideation rule
    raw_pm = {k: arr["perm_month"][k][:, 0].copy() for k in keys}
    centre_sign = {}
    for k in keys:
        D, se = arr["perm_month"][k][:, 0], arr["perm_month"][k][:, 1]
        mu = np.nanmean(D)
        centre_sign[f"{k[0]}_{k[1]}"] = int(np.sign(mu))
        arr["perm_month"][k] = np.c_[D - mu, se, (D - mu) / se]
    # whole-block bootstraps (both skews) on placebo kept sets
    per = max(C.N_BOOT // len(placebo), 1)
    for sgn, fam in ((1.0, "blockboot+"), (-1.0, "blockboot-")):
        arr[fam] = {}
        for k in keys:
            sg, met = k
            Ds, ses, ts = [], [], []
            for kept, tested in placebo:
                mm = metric_masks(ds, tested, sg)
                ix = np.flatnonzero(mm[met])
                y = (hR if met == "hed" else R)[ix]
                bb = C.blockboot(y, kept[ix], ds["dz"]["blk"][ix], rng, per, sgn)
                Ds.append(bb["D"])
                ses.append(bb["se"])
                ts.append(bb["t"])
            arr[fam][k] = np.c_[np.concatenate(Ds), np.concatenate(ses), np.concatenate(ts)]
    out, store = {"n_world": n_world, "n_boot_per_skew": per * len(placebo), "centre_sign_perm_month": centre_sign, "cells": {}}, {}
    for k in keys:
        name = f"{k[0]}_{k[1]}"
        tn = {f: arr[f][k][:, 2] for f in C.FAMS}
        thr = C.lines(tn)
        size = {f: {"false_pass": float(np.nanmean(tn[f] > thr["hi"])), "false_contra": float(np.nanmean(tn[f] < thr["lo"])),
                    "bare_t_false_pass": float(np.nanmean(tn[f] > 1.645)), "bare_t_false_contra": float(np.nanmean(tn[f] < -1.645)),
                    "t_q05": float(np.nanpercentile(tn[f], 5)), "t_q95": float(np.nanpercentile(tn[f], 95)),
                    "D_sd": float(np.nanstd(arr[f][k][:, 0], ddof=1)), "se_median": float(np.nanmedian(arr[f][k][:, 1]))} for f in C.FAMS}
        q95, q05 = float(np.nanpercentile(raw_pm[k], 95)), float(np.nanpercentile(raw_pm[k], 5))
        ide = {f: {"false_pass_vs_perm_q95": float(np.nanmean(arr[f][k][:, 0] > q95)), "false_contra_vs_perm_q05": float(np.nanmean(arr[f][k][:, 0] < q05))}
               for f in C.FAMS if f != "perm_month"}
        pw = {str(d): {f: C.power(arr[f][k][:, 0], arr[f][k][:, 1], thr["hi"], d) for f in C.FAMS} for d in C.EFFECTS}
        for d in C.EFFECTS:
            pw[str(d)]["min"] = min(pw[str(d)][f] for f in C.FAMS)
            pw[str(d)]["min_haircut"] = C.HAIRCUT * pw[str(d)]["min"]
        out["cells"][name] = {"lines": thr, "size": size, "ideation_rule": ide, "power": pw}
        store[name] = {f: arr[f][k][:, 2] for f in C.FAMS}
        C.log(f"[nulls] {name}: lines {thr}; power {pw}")
    out["seconds"] = time.time() - t_start
    out["peak_rss_mb"] = _rss_mb()
    C.save("premise_nulls.json", out)
    C.save("premise_nulls_t.json", store)
    return out


# ============================================================================ assemble
def assemble() -> dict:
    ds = setup()
    fj, rb, tm, nl = C.load("features.json"), C.load("premise_rb1.json"), C.load("premise_timing.json"), C.load("premise_nulls.json")
    cov = coverage(ds)
    F = ds["F"]
    Xs = F["X"][ds["dz"]["closed"]]
    vf = dict(zip(C.FEATS, C.vif(Xs)))
    vf_stop = dict(zip((*C.FEATS, "log_stopd"), C.vif(np.c_[Xs, np.log(F["stopd"][ds["dz"]["closed"]])])))
    checks = {
        "bystream_gate_and_counts": bool(rb["bystream_ok"]),
        "specliq_terciles_reproduced": bool(rb["specliq_terciles_ok"]),
        "specliq_young_reproduced": bool(rb["specliq_young_ok"]),
        "entry_rule_and_sigma_rederived": bool(rb["entry_rule_ok"]),
        "no_by1h_missing": len(fj["missing_by1h"]) == 0 and len(fj["no_coin_stream"]) == 0,
        "features_finite_except_beta": all(fj["census"][sg]["finite"][f] == fj["census"][sg]["trades"] for sg in C.SEG_LIST for f in C.FEATS if f != "beta"),
        "beta_coverage_ge_90pct": all(fj["census"][sg]["finite"]["beta"] >= 0.9 * fj["census"][sg]["trades"] for sg in C.SEG_LIST),
        "origins_ge_12_IS": sum(1 for r in cov["origins"] if r["origin"] < "2026-07") >= 12,
        "vif_le_5": max(vf.values()) <= 5.0,
        "lines_calibrated": all(max(v["false_pass"] for v in c["size"].values()) <= 0.055 and max(v["false_contra"] for v in c["size"].values()) <= 0.055
                                for c in nl["cells"].values()),
        "fits_light_slot": max(tm[m]["peak_rss_mb"] for m in ("logit", "ridge", "lgbm", "mlp")) < 1200 and nl["peak_rss_mb"] < 1200,
    }
    sha = {rel: C.sha_file(C.ROOT / rel) for rel in ("data/research/bystream/stream.parquet", "data/research/bystream/premise.json",
                                                      "data/research/specliq/features.npz", "data/research/clusbr/features.npz",
                                                      "data/research/mlfilt/features.npz", "data/research/mlfilt/premise_nulls_t.json")}
    reg = {"lines": {k: v["lines"] for k, v in nl["cells"].items()},
           "rule": "IS supports iff D_net > 0 and t > hi_IS; contradicts iff t < lo_IS; HO supports iff IS supports and HO D_net > 0 and t > hi_HO; "
                   "HO contradicts iff t < lo_HO; else inconclusive. hi / lo = the widest of the five premise families and the run-time whole-block "
                   "bootstrap (both skews) on the real kept set.",
           "features": list(C.FEATS), "origins": [r["origin"] for r in cov["origins"]], "embargo_days": C.EMBARGO_D, "min_train": C.MIN_TRAIN,
           "threshold": "training-fold median score", "effects": list(C.EFFECTS)}
    hp = {k: nl["cells"][k]["power"] for k in nl["cells"]}
    out = {"id": "D-MLFILT-P", "checks": checks, "all_pass": all(checks.values()), "n_checks": len(checks), "n_pass": sum(checks.values()),
           "registered": reg, "coverage": cov, "vif": vf, "vif_with_stop_distance": vf_stop, "power": hp,
           "ip1_later_read_needed": max(hp["HO_net"][str(d)]["min"] for d in C.EFFECTS) < 0.5, "timing": tm, "sha256": sha,
           "stream_sha256": C.BS.load("premise.json")["stream_sha256"]}
    C.save("premise.json", out)
    C.log("[assemble]", checks, out["all_pass"])
    return out


if __name__ == "__main__":
    for part in sys.argv[1:]:
        {"features": features, "rb1": rb1, "timing": timing, "nulls": nulls, "assemble": assemble}[part]()
