"""SPREADS3 summary: ranked scoreboard, failure reasons, deflated Sharpe, and the registered H-SP3-1..6 tests.

    python -m ai_trader.research.spreads3.study summary [--record]

Primary out-of-sample stream per candidate: the clean_holdout of the IS-selected rule for long-protocol candidates, the
K-fold OOS concatenation for short / exploratory ones; realistic level = TT for cash legs, MT ii_taker for Bybit 5m.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from ai_trader.research import econ_gate as GT
from ai_trader.research.spreads3 import universe as U
from ai_trader.research.spreads3.study import METHODS, N_TRIALS, OUT, REAL, ckey

SEED = 20261209


def nw_p(x: np.ndarray, lag: int = 5) -> tuple[float, float]:
    """One-sided (mean > 0) Newey-West t and p on a daily series."""
    import statsmodels.api as sm
    from scipy.stats import norm

    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 10 or np.std(x) == 0:
        return float("nan"), float("nan")
    r = sm.OLS(x, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lag})
    t = float(r.tvalues[0])
    return t, float(1 - norm.cdf(t))


def load() -> dict[str, dict]:
    out = {}
    for c in U.C:
        p = OUT / "cands" / f"{c.pid}.json"
        out[c.pid] = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {"pid": c.pid, "error": "not run"}
    return out


def streams(pid: str) -> pd.DataFrame:
    p = OUT / "streams" / f"{pid}.parquet"
    return pd.read_parquet(p) if p.is_file() else pd.DataFrame(columns=["date", "r", "method", "seg", "combo"])


def get_stream(S: pd.DataFrame, m: str, seg: str, combo: str) -> pd.Series:
    x = S[(S.method == m) & (S.seg == seg) & (S.combo == combo)]
    return pd.Series(x.r.to_numpy(), index=pd.DatetimeIndex(x.date))


def _g(d: dict, *ks, default=None):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def reason(row: dict) -> str:
    if row.get("error"):
        return "no data" if "missing" in str(row["error"]) or "not run" in str(row["error"]) else "error"
    if (row.get("n_trades") or 0) == 0:
        seg = "in the holdout" if row.get("protocol") == "long" else "out of sample"
        return f"abstains {seg}: no deviation large enough to pay the round trip"
    if (row.get("n_trades") or 0) < 5 and (row.get("sharpe") or 0) > 0:
        return "too few trades (< 5) to count"
    if row.get("stale_thin", 0) >= 0.10 and (row.get("sharpe_po") or 0) <= 0 < (row.get("sharpe") or 0):
        return "stale thin-leg prices: printed-only variant loses"
    if (row.get("sharpe") or 0) > 0:
        if row.get("protocol") == "long" and (row.get("cv_sharpe") or 0) <= 0:
            return "holdout positive but the purged in-sample CV was not (no ex-ante reason to trade it)"
        return ""
    if row.get("sharpe_mt_i") is not None and row["sharpe_mt_i"] > 0 and row.get("src") == "bybit5":
        return "realistic fills (ii_taker) kill an i-level edge"
    if row.get("is_adf_reject") is False and not (row.get("hl_hi_days") or math.inf) < math.inf:
        return "no mean reversion in level (unit root / breaks)"
    if row.get("dev_to_rt") is not None and row["dev_to_rt"] < 1.0:
        return "deviation smaller than the round-trip cost"
    if row.get("protocol") == "long" and (row.get("cv_sharpe") or 0) > 0 >= (row.get("sharpe") or 0):
        return "in-sample edge did not carry into the clean holdout"
    return "mean-reverts but net P&L <= 0 after costs"


def build_rows(R: dict[str, dict]) -> tuple[list[dict], dict]:
    rows, prim = [], {}
    for c in U.ranked():
        r = R[c.pid]
        row = {"pid": c.pid, "family": c.family, "src": c.src, "M": c.M, "T": c.T, "score": c.score, "venue": c.venue}
        if "error" in r:
            row["error"] = r["error"]
            row["reason"] = reason(row)
            rows.append(row)
            continue
        rk = ckey(REAL[c.src])
        sel = r["selected"]
        seg = "ho" if r["protocol"] == "long" else "cv"
        src_sheet = r["holdout"][sel] if seg == "ho" else r["cv"][sel]
        ts = src_sheet.get(rk, {})
        po = src_sheet.get("po", {})
        st_is, st_ho = r["stats"]["llm_in_sample"], r["stats"]["clean_holdout"]
        lv = REAL[c.src][0]
        ca, cb = r["levels"][lv]
        rt = 2 * (ca + cb)
        S = streams(c.pid)
        x = get_stream(S, sel, seg, rk)
        prim[c.pid] = x
        t, p = nw_p(x.to_numpy())
        row.update({
            "protocol": r["protocol"], "seg": "clean_holdout" if seg == "ho" else "kfold_oos(exploratory)", "selected": sel,
            "bars": r["bars"], "start": r["start"][:10], "is_bars": r["is_bars"], "ho_bars": r["ho_bars"],
            "rt_bp": rt, "stale_thin": r["stale_thin_share"],
            "is_adf_p": _g(st_is, "adf_kpss", "adf_p"), "is_adf_reject": st_is.get("adf_reject") if "skip" not in st_is else None,
            "is_kpss_p": _g(st_is, "adf_kpss", "kpss_p"), "is_verdict": _g(st_is, "adf_kpss", "verdict"),
            "ho_adf_p": _g(st_ho, "adf_kpss", "adf_p"), "ho_adf_reject": st_ho.get("adf_reject") if "skip" not in st_ho else None,
            "hl_days": _g(st_is, "half_life_days", "hl") if "skip" not in st_is else _g(st_ho, "half_life_days", "hl"),
            "hl_hi_days": _g(st_is, "half_life_days", "hi") if "skip" not in st_is else _g(st_ho, "half_life_days", "hi"),
            "ho_hl_days": _g(st_ho, "half_life_days", "hl"),
            "dev_sd_bp": st_is.get("dev_sd_bp") if "skip" not in st_is else st_ho.get("dev_sd_bp"),
            "eg_p": st_is.get("eg_p") if "skip" not in st_is else st_ho.get("eg_p"),
            "roll_share": _g(st_is, "rolling", "share") if "skip" not in st_is else _g(st_ho, "rolling", "share"),
            "breaks": _g(st_is, "breaks", "any") if "skip" not in st_is else _g(st_ho, "breaks", "any"),
            "break_dates": _g(st_is, "breaks", "dates"),
            "sharpe": ts.get("sharpe"), "cagr": ts.get("cagr"), "vol": ts.get("ann_vol"), "sortino": ts.get("sortino"),
            "maxdd": ts.get("maxdd"), "calmar": ts.get("calmar"), "hit": ts.get("hit_trades"),
            "trades_day": ts.get("trades_per_day"), "n_trades": ts.get("n_trades"), "exp_trade_bp": ts.get("exp_trade_bp"),
            "days": ts.get("days"), "sharpe_po": po.get("sharpe"), "n_trades_po": po.get("n_trades"),
            "sharpe_mt_i": (r["holdout"][sel] if seg == "ho" else r["cv"][sel]).get("MT_i", {}).get("sharpe"),
            "sharpe_mt_iit": (r["holdout"][sel] if seg == "ho" else r["cv"][sel]).get("MT_ii_taker", {}).get("sharpe"),
            "sharpe_mt_iim": (r["holdout"][sel] if seg == "ho" else r["cv"][sel]).get("MT_ii_miss", {}).get("sharpe"),
            "sharpe_tt": (r["holdout"][sel] if seg == "ho" else r["cv"][sel]).get("TT_i", {}).get("sharpe"),
            "cv_sharpe": r["cv"][sel].get(rk, {}).get("sharpe"), "cv_cagr": r["cv"][sel].get(rk, {}).get("cagr"),
            "cv_maxdd": r["cv"][sel].get(rk, {}).get("maxdd"), "cv_trades_day": r["cv"][sel].get(rk, {}).get("trades_per_day"),
            "cv_po": r["cv"][sel].get("po", {}).get("sharpe"),
            "cv_sharpe_S": r["cv"]["S"].get(rk, {}).get("sharpe"), "cv_sharpe_E": r["cv"]["E"].get(rk, {}).get("sharpe"),
            "cv_sharpe_ECM": r["cv"]["ECM"].get(rk, {}).get("sharpe"),
            "ho_sharpe_S": _g(r, "holdout", "S", rk, "sharpe"), "ho_sharpe_ECM": _g(r, "holdout", "ECM", rk, "sharpe"),
            "pbo_kfold": r["cv"][sel].get("pbo_kfold"), "nw_t": t, "nw_p": p,
            "gate": _g(r, "gate", "verdict"), "beta_is": _g(r, "fit_is", "beta"),
        })
        dev = row["dev_sd_bp"]
        row["dev_to_rt"] = dev / rt if dev is not None and rt else None
        rows.append(row)
    return rows, prim


def dsr_all(rows: list[dict], prim: dict[str, pd.Series], R: dict) -> float:
    srs = []
    for c in U.C:
        if "error" in R[c.pid]:
            continue
        S = streams(c.pid)
        rk = ckey(REAL[c.src])
        for m in METHODS:
            x = get_stream(S, m, "cv", rk).to_numpy()
            if len(x) > 20 and np.std(x) > 0:
                srs.append(np.mean(x) / np.std(x, ddof=1))
    var_sr = float(np.var(srs, ddof=1)) if len(srs) > 1 else 0.0
    for row in rows:
        x = prim.get(row["pid"])
        if x is None or len(x) < 20 or np.std(x.to_numpy()) == 0:
            row["dsr"] = None
            continue
        d = GT.deflated_sharpe(x.to_numpy(), N_TRIALS, var_sr)
        row["dsr"], row["psr0"] = d.get("dsr"), d.get("psr0")
    return var_sr


def survive(row: dict) -> bool:
    if row.get("error") or row.get("sharpe") is None:
        return False
    ok = (row["sharpe"] or 0) > 0 and (row.get("n_trades") or 0) >= 5
    if row.get("stale_thin", 0) >= 0.10:
        ok = ok and (row.get("sharpe_po") or 0) > 0
    if row.get("protocol") == "long":
        ok = ok and (row.get("cv_sharpe") or 0) > 0
    return bool(ok)


# ------------------------------------------------------------------------------------------------------------ tests
def fisher(rows: list[dict], key: str, nkey: str, nmin: int, R: dict) -> dict:
    from scipy.stats import fisher_exact

    seg = "llm_in_sample" if key.startswith("is") else "clean_holdout"
    t = np.zeros((2, 2), int)
    used = []
    for row in rows:
        if row.get("error"):
            continue
        st = R[row["pid"]]["stats"][seg]
        if st.get("bars", 0) < nmin or "skip" in st:
            continue
        g = 0 if row["M"] >= 3 else 1
        t[g, 0 if st.get("adf_reject") else 1] += 1
        used.append(row["pid"])
    if t[0].sum() == 0 or t[1].sum() == 0:
        return {"n": len(used), "table": t.tolist(), "p": float("nan")}
    _, p = fisher_exact(t, alternative="greater")
    s3, s2 = t[0, 0] / t[0].sum(), t[1, 0] / t[1].sum()
    return {"n": len(used), "table": t.tolist(), "share_M3": float(s3), "share_M2": float(s2), "diff": float(s3 - s2),
            "p": float(p), "pids": used}


def tests(rows: list[dict], prim: dict, R: dict) -> dict:
    from scipy.stats import spearmanr, ttest_1samp, wilcoxon

    out: dict = {}
    # H-SP3-1
    f_is, f_ho = fisher(rows, "is", "is_bars", 250, R), fisher(rows, "ho", "ho_bars", 60, R)
    v = "inconclusive"
    if np.isfinite(f_is.get("p", np.nan)) and f_is.get("diff", 0) <= 0:
        v = "contradicts"
    elif f_is.get("p", 1) < 0.05 and f_ho.get("diff", 0) > 0 and f_ho.get("p", 1) < 0.05:
        v = "supports"
    out["H-SP3-1"] = {"llm_in_sample": f_is, "clean_holdout": f_ho, "verdict": v}
    # H-SP3-2
    L = [r for r in rows if not r.get("error") and r["src"] in ("yfd", "h1") and r.get("protocol") == "long"]
    cv = np.array([r["cv_sharpe"] or 0 for r in L], float)
    ho = np.array([r["sharpe"] or 0 for r in L], float)
    pis = float(ttest_1samp(cv, 0, alternative="greater").pvalue) if len(cv) > 2 else float("nan")
    pho = float(ttest_1samp(ho, 0, alternative="greater").pvalue) if len(ho) > 2 else float("nan")
    hp = GT.holm({r["pid"]: (r["nw_p"] if r["nw_p"] is not None and np.isfinite(r["nw_p"]) else 1.0) for r in L})
    n_holm = sum(1 for k, q in hp.items() if q < 0.05)
    v = "contradicts" if cv.mean() <= 0 else ("supports" if pis < 0.05 and ho.mean() > 0 and pho < 0.05 and n_holm >= 1
                                               else "inconclusive")
    out["H-SP3-2"] = {"n": len(L), "is_mean_sharpe": float(cv.mean()) if len(cv) else None, "is_p": pis,
                      "ho_mean_sharpe": float(ho.mean()) if len(ho) else None, "ho_p": pho, "holm": hp,
                      "n_holm_sig": n_holm, "is_positive": int((cv > 0).sum()), "ho_positive": int((ho > 0).sum()),
                      "verdict": v}
    # H-SP3-3
    B = [r for r in rows if not r.get("error") and r["src"] == "bybit5"]
    parts = []
    for r in B:
        S = streams(r["pid"])
        x = get_stream(S, r["selected"], "cv", ckey(REAL["bybit5"]))
        parts.append(x.rename(r["pid"]))
    if parts:
        pool = pd.concat(parts, axis=1).mean(axis=1, skipna=True).dropna()
        t, p = nw_p(pool.to_numpy())
        srs = [np.mean(x) / np.std(x, ddof=1) for x in parts if len(x) > 20 and np.std(x) > 0]
        d = GT.deflated_sharpe(pool.to_numpy(), N_TRIALS, float(np.var(srs, ddof=1)) if len(srs) > 1 else 0.0)
        sh = float(pool.mean() / pool.std(ddof=1) * math.sqrt(365)) if pool.std() > 0 else 0.0
        v = "contradicts" if pool.mean() <= 0 else ("supports" if p < 0.05 and (d.get("dsr") or 0) > 0.95 else "inconclusive")
        out["H-SP3-3"] = {"n": len(B), "days": int(len(pool)), "mean_bp_day": float(pool.mean() * 1e4), "sharpe": sh,
                          "nw_t": t, "nw_p": p, "dsr": d.get("dsr"), "verdict": v, "pids": [r["pid"] for r in B]}
    # H-SP3-4
    el = [r for r in rows if not r.get("error") and (r.get("stale_thin") or 0) >= 0.10 and r.get("cv_po") is not None]
    diffs = np.array([(r["cv_sharpe"] or 0) - (r["cv_po"] or 0) for r in el], float)
    if len(el) >= 6 and np.any(diffs != 0):
        p4 = float(wilcoxon(diffs, alternative="greater").pvalue)
    else:
        p4 = float("nan")
    v = "inconclusive" if len(el) < 6 else ("contradicts" if np.median(diffs) <= 0 else ("supports" if p4 < 0.05 else "inconclusive"))
    elh = [r for r in el if r.get("protocol") == "long" and r.get("sharpe_po") is not None]
    out["H-SP3-4"] = {"n": len(el), "pids": [r["pid"] for r in el], "median_diff": float(np.median(diffs)) if len(diffs) else None,
                      "p": p4, "holdout_n": len(elh),
                      "holdout_diffs": {r["pid"]: (r["sharpe"] or 0) - (r["sharpe_po"] or 0) for r in elh}, "verdict": v}
    # H-SP3-5
    sc = [(r["score"], r["sharpe"]) for r in rows if not r.get("error") and r.get("sharpe") is not None]
    if len(sc) > 5:
        a, b = np.array(sc).T
        rho = float(spearmanr(a, b).correlation)
        rng = np.random.default_rng(SEED)
        perm = np.array([spearmanr(a, rng.permutation(b)).correlation for _ in range(10000)])
        p5 = float((1 + np.sum(perm >= rho)) / (1 + len(perm)))
        v = "contradicts" if rho <= 0 else ("supports" if p5 < 0.05 else "inconclusive")
        out["H-SP3-5"] = {"n": len(sc), "rho": rho, "p": p5, "verdict": v}
    # H-SP3-6
    d_is = [(r["cv_sharpe_ECM"] or 0) - (r["cv_sharpe_S"] or 0) for r in rows if not r.get("error")]
    d_ho = [(r["ho_sharpe_ECM"] or 0) - (r["ho_sharpe_S"] or 0) for r in rows
            if not r.get("error") and r.get("protocol") == "long" and r.get("ho_sharpe_S") is not None]
    d_is, d_ho = np.array(d_is, float), np.array(d_ho, float)
    p_is = float(wilcoxon(d_is, alternative="greater").pvalue) if np.any(d_is != 0) else float("nan")
    p_ho = float(wilcoxon(d_ho, alternative="greater").pvalue) if len(d_ho) > 5 and np.any(d_ho != 0) else float("nan")
    v = "contradicts" if np.median(d_is) <= 0 else ("supports" if p_is < 0.05 and np.median(d_ho) > 0 and p_ho < 0.05
                                                    else "inconclusive")
    out["H-SP3-6"] = {"n_is": len(d_is), "median_is": float(np.median(d_is)), "p_is": p_is, "n_ho": len(d_ho),
                      "median_ho": float(np.median(d_ho)) if len(d_ho) else None, "p_ho": p_ho, "verdict": v}
    return out


def record_all(T: dict) -> None:
    from ai_trader.research.hypotheses import record

    data = "data/research/spreads3/summary.json"
    r1 = T["H-SP3-1"]
    v_is = "contradicts" if r1["verdict"] == "contradicts" else ("supports" if r1["llm_in_sample"].get("p", 1) < 0.05 else "inconclusive")
    record("H-SP3-1", "llm_in_sample", v_is, {k: r1["llm_in_sample"].get(k) for k in ("n", "table", "share_M3", "share_M2", "p")},
           note="Fisher one-sided M=3 vs M<=2 x ADF reject", data=data)
    record("H-SP3-1", "clean_holdout", r1["verdict"], {k: r1["clean_holdout"].get(k) for k in ("n", "table", "share_M3", "share_M2", "p")},
           note="overall verdict per registration", data=data)
    r2 = T["H-SP3-2"]
    record("H-SP3-2", "llm_in_sample", "contradicts" if (r2["is_mean_sharpe"] or 0) <= 0 else ("supports" if r2["is_p"] < 0.05 else "inconclusive"),
           {k: r2[k] for k in ("n", "is_mean_sharpe", "is_p", "is_positive")}, note="purged K-fold OOS TT Sharpe across long candidates", data=data)
    record("H-SP3-2", "clean_holdout", r2["verdict"], {k: r2[k] for k in ("n", "ho_mean_sharpe", "ho_p", "ho_positive", "n_holm_sig")},
           note="holdout read once; overall verdict per registration", data=data)
    if "H-SP3-3" in T:
        r3 = T["H-SP3-3"]
        record("H-SP3-3", "pooled", r3["verdict"], {k: r3[k] for k in ("n", "days", "mean_bp_day", "sharpe", "nw_t", "nw_p", "dsr")},
               note="EXPLORATORY. Segment pooled, not clean_holdout as the registration said: the long-protocol bybit5 candidates (ETHBTC_TRI, USDC_TRI, BASIS_BTC) contribute K-fold OOS streams on llm_in_sample, the others post-cutoff exploratory folds", data=data)
    r4 = T["H-SP3-4"]
    record("H-SP3-4", "pooled", r4["verdict"], {k: r4[k] for k in ("n", "median_diff", "p", "holdout_n")},
           note="K-fold OOS streams, all segments", data=data)
    if "H-SP3-5" in T:
        r5 = T["H-SP3-5"]
        record("H-SP3-5", "pooled", r5["verdict"], {k: r5[k] for k in ("n", "rho", "p")},
               note="holdout Sharpe for long-protocol candidates, K-fold OOS for the rest", data=data)
    r6 = T["H-SP3-6"]
    record("H-SP3-6", "llm_in_sample", "contradicts" if r6["median_is"] <= 0 else ("supports" if r6["p_is"] < 0.05 else "inconclusive"),
           {k: r6[k] for k in ("n_is", "median_is", "p_is")}, note="ECM - S realistic K-fold OOS Sharpe", data=data)
    record("H-SP3-6", "clean_holdout", r6["verdict"], {k: r6[k] for k in ("n_ho", "median_ho", "p_ho")},
           note="overall verdict per registration", data=data)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main(record: bool = False) -> dict:
    R = load()
    rows, prim = build_rows(R)
    var_sr = dsr_all(rows, prim, R)
    for row in rows:
        row["survives"] = survive(row)
        row["reason"] = reason(row) if not row["survives"] else ""
    T = tests(rows, prim, R)
    order = sorted(rows, key=lambda r: (not r.get("survives"), -(r.get("sharpe") or -99)))
    res = _clean({"var_sr": var_sr, "n_trials": N_TRIALS, "rows": order, "tests": T})
    (OUT / "summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    pd.DataFrame(order).to_csv(OUT / "scoreboard.csv", index=False)
    if record:
        record_all(T)
    for r in order:
        print(f"{r['pid']:13s} {r.get('family',''):8s} sc={r['score']:4.1f} {r.get('protocol','-'):5s} {r.get('selected','-'):3s} "
              f"SR={_f(r.get('sharpe'))} cvSR={_f(r.get('cv_sharpe'))} PO={_f(r.get('sharpe_po'))} CAGR={_f(r.get('cagr'), 3)} "
              f"DD={_f(r.get('maxdd'), 3)} n={r.get('n_trades')} HL={_f(r.get('hl_days'))} adfIS={_f(r.get('is_adf_p'), 3)} "
              f"surv={r.get('survives')} {r.get('reason','')}")
    print(json.dumps(_clean({k: {kk: vv for kk, vv in v.items() if kk not in ('pids', 'holm')} for k, v in T.items()}), indent=1))
    return res


def _f(v, nd: int = 2) -> str:
    return "nan" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}f}"
