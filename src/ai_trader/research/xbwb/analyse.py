"""XBWB analysis: statistics, verdicts (registered rules, 1124aba), model-trust checks, claim comparison, result rows.

    python -m ai_trader.research.xbwb.analyse [--record]
"""

from __future__ import annotations

import json
import math
import sys
from datetime import date

import numpy as np
import polars as pl
from scipy import stats

from ai_trader.research.modx.harness import dsr, hac_t, holm, pbo_cscv
from ai_trader.research.xbwb import surface as S
from ai_trader.research.xbwb.build_btc import OUT
from ai_trader.research.xvb.analyse import boot_idx
from ai_trader.research.xvb.data import EXT, yf_daily

RUNS = OUT / "runs"
CUT = date(2026, 7, 1)
N_XBWB = 70
ARMS = ("BTC", "ETH", "SPX")
ANN = {"BTC": 365, "ETH": 365, "SPX": 252, "BTCMODEL": 365}
CLAIM = {"cagr": 0.20, "max_dd": -0.17, "sharpe": 1.32}


def load(arm: str, var: str):
    f = RUNS / f"{arm}__{var}.parquet"
    if not f.exists():
        return None
    x = pl.read_parquet(f).sort("date")
    eq = x["eq"].to_numpy()
    r = np.r_[0.0, eq[1:] / eq[:-1] - 1]
    return {"dates": np.array(x["date"].to_list(), dtype=object), "eq": eq, "r": r, "n_open": x["n_open"].to_numpy(),
            "margin": x["margin"].to_numpy()}


def trades(arm: str, var: str) -> pl.DataFrame | None:
    f = RUNS / f"{arm}__{var}__trades.parquet"
    return pl.read_parquet(f) if f.exists() else None


def seg(dates, s):
    return np.array([(d < CUT) if s == "IS" else (d >= CUT) for d in dates], bool)


def weekly(dates, eq):
    wk = np.array([d.isocalendar()[0] * 100 + d.isocalendar()[1] for d in dates])
    out = []
    prev = None
    for w in np.unique(wk):
        last = eq[wk == w][-1]
        if prev is not None:
            out.append(last / prev - 1)
        prev = last
    return np.array(out)


def stat(run: dict, mask: np.ndarray, ann: int) -> dict:
    r = run["r"][mask]
    eq = run["eq"][mask]
    d = run["dates"][mask]
    if len(r) < 10:
        return {"days": int(len(r))}
    t = hac_t(r)
    sd = r.std(ddof=1)
    yrs = len(r) / ann
    g = float(np.prod(1 + r))
    pk = np.maximum.accumulate(np.r_[eq[0] / (1 + r[0]) if r[0] > -1 else eq[0], eq])
    dd = float((np.r_[eq[0], eq] / pk - 1).min())
    w = weekly(d, eq)
    return {"days": int(len(r)), "mean_bp": float(r.mean() * 1e4), "t": float(t), "p": float(1 - stats.norm.cdf(t)) if np.isfinite(t) else float("nan"),
            "sharpe": float(r.mean() / sd * math.sqrt(ann)) if sd > 0 else float("nan"), "cagr": float(g ** (1 / yrs) - 1) if g > 0 else -1.0,
            "max_dd": dd, "worst_day": float(r.min()), "worst_week": float(w.min()) if len(w) else float("nan"),
            "cvar95_d": float(np.sort(r)[: max(1, int(0.05 * len(r)))].mean()), "cvar99_d": float(np.sort(r)[: max(1, int(0.01 * len(r)))].mean()),
            "cvar95_w": float(np.sort(w)[: max(1, int(0.05 * len(w)))].mean()) if len(w) else float("nan"),
            "cvar99_w": float(np.sort(w)[: max(1, int(0.01 * len(w)))].mean()) if len(w) else float("nan"),
            "time_in_market": float((run["n_open"][mask] > 0).mean())}


def tstat(tr: pl.DataFrame | None, s: str) -> dict:
    if tr is None or tr.height == 0:
        return {"trades": 0}
    x = tr.filter(pl.col("date0") < CUT) if s == "IS" else (tr.filter(pl.col("date0") >= CUT) if s == "HO" else tr)
    if x.height == 0:
        return {"trades": 0}
    rs = x["reason"].value_counts()
    sh = {r["reason"]: r["count"] / x.height for r in rs.iter_rows(named=True)}
    cost = (x["mid_credit"] - x["C0"]).to_numpy() if "mid_credit" in x.columns else None
    return {"trades": x.height, "share": sh, "pnl_mean": float(x["pnl"].mean()), "win": float((x["pnl"] > 0).mean()),
            "credit_mid_mean": float(x["mid_credit"].mean()) if "mid_credit" in x.columns else None,
            "credit_exec_mean": float(x["C0"].mean()), "entry_spread_cost_mean": float(np.mean(cost)) if cost is not None else None,
            "fees_mean": float((x["fee_out"] + 0).mean()), "pnl_tp_mean": float(x.filter(pl.col("reason") == "tp")["pnl"].mean() or 0)
            if (x["reason"] == "tp").any() else None, "maxloss_mean": float(x["maxloss"].mean()),
            "dte_mean": float(x["dte"].mean()) if "dte" in x.columns else None}


def _chunks(T, n_boot, block, seed, size=250):
    rng = np.random.default_rng(seed)
    done = 0
    while done < n_boot:
        m = min(size, n_boot - done)
        yield boot_idx(T, m, block, rng)
        done += m


def _sh(x, ann):
    s = x.std(axis=-1, ddof=1)
    return np.where(s > 0, x.mean(axis=-1) / np.where(s > 0, s, 1) * math.sqrt(ann), 0)


def sharpe_boot(r, ann, block=20, n_boot=4000, seed=20261222):
    sh = np.concatenate([_sh(r[idx], ann) for idx in _chunks(len(r), n_boot, block, seed)])
    return [float(np.percentile(sh, 5)), float(np.percentile(sh, 95))]


def diff_boot(a, b, ann, block, sharpe=True, n_boot=4000, seed=20261222):
    f = (lambda x: _sh(x, ann)) if sharpe else (lambda x: x.mean(axis=-1))
    d0 = float(f(a[None])[0] - f(b[None])[0])
    d = np.concatenate([f(a[idx]) - f(b[idx]) for idx in _chunks(len(a), n_boot, block, seed)])
    return {"diff": d0, "p": float(np.mean(d <= 0)), "ci90": [float(np.percentile(d, 5)), float(np.percentile(d, 95))]}


def v_rule(is_s, ho_s):
    vi = "inconclusive"
    if is_s.get("days", 0) >= 10 and np.isfinite(is_s.get("t", np.nan)):
        if is_s["mean_bp"] > 0 and is_s["p"] < 0.05:
            vi = "supports"
        elif is_s["mean_bp"] < 0 and 1 - is_s["p"] < 0.05:
            vi = "contradicts"
    vh = "inconclusive"
    if ho_s.get("days", 0) >= 10 and np.isfinite(ho_s.get("t", np.nan)):
        if ho_s["mean_bp"] > 0 and ho_s["p"] < 0.05:
            vh = "supports"
        elif ho_s["mean_bp"] < 0 and 1 - ho_s["p"] < 0.05:
            vh = "contradicts"
    return vi, vh


# ====================================================================== SPX snapshot check
def snapshot_check() -> dict:
    fs = sorted(EXT.glob("spx_chain_*.parquet"))
    if not fs:
        return {}
    ch = pl.read_parquet(fs[-1])
    snap_day = date.fromisoformat(fs[-1].stem.split("_")[-1])
    vals = {}
    for sym, nm in (("^VIX", "vix"), ("^VIX3M", "vix3m"), ("^VIX6M", "vix6m"), ("^SKEW", "skew"), ("^SPX", "spx")):
        d = yf_daily(sym).filter(pl.col("day") <= snap_day).sort("day")
        vals[nm] = float(d["close"][-1])
        vals[nm + "_day"] = str(d["day"][-1])
    cal = S.calib_spx_day(vals["vix"], vals["vix3m"], vals["vix6m"], vals["skew"], "half")
    out = {"inputs": vals, "calib": cal, "expiries": {}}
    ch = ch.filter((pl.col("bid") > 0) & (pl.col("ask") > 0)).with_columns(((pl.col("bid") + pl.col("ask")) / 2).alias("mid"))
    errs = {"30": [], "20": [], "5": []}
    cred = []
    for e in sorted(ch["expiry"].unique().to_list()):
        x = ch.filter(pl.col("expiry") == e)
        dte = int(x["dte"][0])
        if not 100 <= dte <= 200:
            continue
        T = dte / 365.0
        c = x.filter(pl.col("cp") == "C").select("strike", pl.col("mid").alias("c"))
        p = x.filter(pl.col("cp") == "P").select("strike", pl.col("mid").alias("p"), "openInterest", "volume")
        j = c.join(p, on="strike").filter((pl.col("strike") > 0.95 * vals["spx"]) & (pl.col("strike") < 1.05 * vals["spx"]))
        if j.height < 5:
            continue
        K = j["strike"].to_numpy()
        y = (j["c"] - j["p"]).to_numpy()
        A_ = np.c_[np.ones_like(K), K]
        b0, b1 = np.linalg.lstsq(A_, y, rcond=None)[0]
        DF = -b1
        F = b0 / DF
        pp = p.filter(pl.col("strike") < F).sort("strike")
        Kp = pp["strike"].to_numpy()
        ivp = S.implied_vol(pp["p"].to_numpy() / DF, F, Kp, T, -1)
        dlt = S.b76_delta(F, Kp, ivp, T, -1)
        sm = S.spx_smile(S.spx_s0_at(cal, dte), cal["b"], T, "half")
        rec = {"dte": dte, "F": float(F), "DF": float(DF)}
        Ks = {}
        for tgt in (0.30, 0.20, 0.05):
            i = int(np.argmin(np.abs(dlt + tgt)))
            Kc = float(Kp[i])
            Ks[tgt] = (Kc, float(pp["p"][i]) / DF)
            ivm = float(S.iv(sm, math.log(Kc / F)))
            rec[f"d{int(tgt * 100)}"] = {"K": Kc, "iv_chain": float(ivp[i]), "iv_model": ivm, "err_volpts": (ivm - float(ivp[i])) * 100,
                                         "oi": int(pp["openInterest"][i] or 0), "volume": int(pp["volume"][i] or 0)}
            errs[str(int(tgt * 100))].append((ivm - float(ivp[i])) * 100)
        # BWB credit on the chain strikes (chain mids) vs model prices at the same strikes
        k30, k20, k5 = Ks[0.30][0], Ks[0.20][0], Ks[0.05][0]
        chain_credit = 2 * Ks[0.20][1] - Ks[0.30][1] - Ks[0.05][1]
        mp = lambda Kx: float(S.b76(F, Kx, S.iv(sm, math.log(Kx / F)), T, -1))
        model_credit = 2 * mp(k20) - mp(k30) - mp(k5)
        rec["bwb_credit_chain"] = chain_credit
        rec["bwb_credit_model"] = model_credit
        rec["credit_ratio"] = model_credit / chain_credit if chain_credit != 0 else float("nan")
        rec["half_spread_model_vs_chain"] = {str(t): {"model": 0.10 + 0.005 * Ks[t][1], "chain": float(
            (pp.filter(pl.col("strike") == Ks[t][0])["p"][0]))} for t in Ks}
        cred.append(rec["credit_ratio"])
        out["expiries"][e] = rec
    out["summary"] = {k: {"mean_err": float(np.mean(v)), "max_abs": float(np.max(np.abs(v)))} for k, v in errs.items() if v}
    out["summary"]["credit_ratio_median"] = float(np.median(cred)) if cred else None
    # quoted half-spreads at the chain strikes (bid/ask) for the cost model check
    q = ch.filter((pl.col("cp") == "P") & (pl.col("dte") >= 100) & (pl.col("dte") <= 200) & (pl.col("strike") < vals["spx"])
                  & (pl.col("strike") > 0.6 * vals["spx"]))
    hs = ((q["ask"] - q["bid"]) / 2).to_numpy()
    md = q["mid"].to_numpy()
    out["quoted_half_spread"] = {"median_usd": float(np.median(hs)), "median_share": float(np.median(hs / md)),
                                 "model_median_usd": float(np.median(0.10 + 0.005 * md))}
    return out


# ====================================================================== main
def analyse() -> dict:
    res = {"runs": {}, "hyp": {}}
    info = json.loads((RUNS / "info.json").read_text()) if (RUNS / "info.json").exists() else {}
    names = sorted({f.stem for f in RUNS.glob("*.parquet") if "__trades" not in f.stem})
    for nm in names:
        arm, var = nm.split("__", 1)
        run = load(arm, var)
        ann = ANN[arm]
        tr = trades(arm, var)
        res["runs"][nm] = {s: stat(run, seg(run["dates"], s), ann) for s in ("IS", "HO")}
        res["runs"][nm]["all"] = stat(run, np.ones(len(run["r"]), bool), ann)
        res["runs"][nm]["trades"] = {s: tstat(tr, s) for s in ("IS", "HO", "all")}
        res["runs"][nm]["info"] = info.get(nm, {})
    R = res["runs"]
    h = {}
    for hid, arm in (("H-XBWB-1", "BTC"), ("H-XBWB-2", "ETH"), ("H-XBWB-3", "SPX")):
        x = R.get(f"{arm}__default")
        if x:
            vi, vh = v_rule(x["IS"], x["HO"])
            h[hid] = {"IS": vi, "HO": vh, "stats": {s: x[s] for s in ("IS", "HO", "all")}, "trades": x["trades"], "risk": x["info"]}
    # H4 claim check (SPX)
    spx = load("SPX", "default")
    if spx is not None:
        m = seg(spx["dates"], "IS")
        ci_is = sharpe_boot(spx["r"][m], 252)
        ci_ho = sharpe_boot(spx["r"][~m], 252) if (~m).sum() > 30 else [float("nan")] * 2
        sz = []
        for v, b in (("size05", 0.05), ("default", 0.10), ("size20", 0.20), ("size30", 0.30)):
            if f"SPX__{v}" in R:
                sz.append((b, R[f"SPX__{v}"]["IS"]["cagr"], R[f"SPX__{v}"]["IS"]["max_dd"], R[f"SPX__{v}"]["IS"]["sharpe"]))
        sz.sort()
        dd_at_20 = None
        cg = [s[1] for s in sz]
        if sz and max(cg) >= 0.20:
            for (b0, c0, d0, _), (b1, c1, d1, _) in zip(sz[:-1], sz[1:], strict=True):
                if (c0 - 0.2) * (c1 - 0.2) <= 0 and c1 != c0:
                    dd_at_20 = d0 + (0.2 - c0) / (c1 - c0) * (d1 - d0)
        in_ci = ci_is[0] <= CLAIM["sharpe"] <= ci_is[1]
        if in_ci and dd_at_20 is not None and dd_at_20 >= CLAIM["max_dd"] * 1.5:
            v4 = "supports"
        elif CLAIM["sharpe"] > ci_is[1]:
            v4 = "contradicts"
        else:
            v4 = "inconclusive"
        v4h = "contradicts" if (np.isfinite(ci_ho[1]) and CLAIM["sharpe"] > ci_ho[1]) else "inconclusive"
        h["H-XBWB-4"] = {"IS": v4, "HO": v4h, "sharpe_IS": R["SPX__default"]["IS"]["sharpe"], "ci90_IS": ci_is,
                         "sharpe_HO": R["SPX__default"]["HO"].get("sharpe"), "ci90_HO": ci_ho, "sizing_grid_IS": sz,
                         "dd_at_cagr20": dd_at_20, "claim": CLAIM,
                         "fills": {v: R.get(f"SPX__{v}", {}).get("IS", {}).get("sharpe") for v in ("g_E1_f0.5_default", "g_E1_f0.0_default", "g_E1_f0.0_alt")}}
    # H5 exits vs hold-10
    c5 = {}
    for arm in ARMS:
        a, b = load(arm, "default"), load(arm, "hold10")
        if a is None or b is None:
            continue
        c5[arm] = {s: diff_boot(a["r"][seg(a["dates"], s)], b["r"][seg(b["dates"], s)], ANN[arm], 10, sharpe=False)
                   for s in ("IS", "HO") if seg(a["dates"], s).sum() > 20}
    hp5 = holm({k: v["IS"]["p"] for k, v in c5.items()})
    ps = [k for k in hp5 if hp5[k] < 0.05 and c5[k]["IS"]["diff"] > 0]
    v5 = "supports" if any(c5[k].get("HO", {}).get("diff", -1) > 0 and c5[k]["HO"]["p"] < 0.05 for k in ps) else (
        "contradicts" if all(c5[k]["IS"]["diff"] < 0 and 1 - c5[k]["IS"]["p"] < 0.05 for k in c5) else "inconclusive")
    v5h = "supports" if any(v.get("HO", {}).get("diff", -1) > 0 and v["HO"]["p"] < 0.05 for v in c5.values()) else "inconclusive"
    h["H-XBWB-5"] = {"IS": v5, "HO": v5h, "holm": hp5, "cells": c5}
    # H6 backspread > 0 ; H7 backspread Sharpe > BWB ; H8 E2 vs E1
    c6 = {arm: {s: R[f"{arm}__backspread"][s] for s in ("IS", "HO")} for arm in ARMS if f"{arm}__backspread" in R}
    hp6 = holm({k: v["IS"]["p"] for k, v in c6.items()})
    ps = [k for k in hp6 if hp6[k] < 0.05 and c6[k]["IS"]["mean_bp"] > 0]
    v6 = "supports" if any(c6[k]["HO"].get("mean_bp", -1) > 0 and c6[k]["HO"]["p"] < 0.05 for k in ps) else (
        "contradicts" if all(v["IS"]["mean_bp"] < 0 for v in c6.values()) and any(1 - v["IS"]["p"] < 0.05 for v in c6.values()) else "inconclusive")
    v6h = "supports" if any(v["HO"].get("mean_bp", -1) > 0 and v["HO"].get("p", 1) < 0.05 for v in c6.values()) else (
        "contradicts" if all(v["HO"].get("mean_bp", 1) < 0 and 1 - v["HO"].get("p", 0) < 0.05 for v in c6.values()) else "inconclusive")
    h["H-XBWB-6"] = {"IS": v6, "HO": v6h, "holm": hp6, "cells": c6,
                     "ratio_spread": {arm: {s: R[f"{arm}__ratio"][s] for s in ("IS", "HO")} for arm in ARMS if f"{arm}__ratio" in R}}
    for hid, other, base, block in (("H-XBWB-7", "backspread", "default", 20), ("H-XBWB-8", "g_E2_f1.0_default", "default", 20)):
        cc = {}
        for arm in ARMS:
            a, b = load(arm, other), load(arm, base)
            if a is None or b is None:
                continue
            cc[arm] = {s: diff_boot(a["r"][seg(a["dates"], s)], b["r"][seg(b["dates"], s)], ANN[arm], block)
                       for s in ("IS", "HO") if seg(a["dates"], s).sum() > 20}
        hp = holm({k: v["IS"]["p"] for k, v in cc.items()})
        ps = [k for k in hp if hp[k] < 0.05 and cc[k]["IS"]["diff"] > 0]
        vi = "supports" if any(cc[k].get("HO", {}).get("diff", -1) > 0 and cc[k]["HO"]["p"] < 0.05 for k in ps) else (
            "contradicts" if all(cc[k]["IS"]["diff"] < 0 and 1 - cc[k]["IS"]["p"] < 0.05 for k in cc) else "inconclusive")
        vh = "supports" if any(v.get("HO", {}).get("diff", -1) > 0 and v["HO"]["p"] < 0.05 for v in cc.values()) else (
            "contradicts" if all(v.get("HO", {}).get("diff", 1) < 0 and 1 - v["HO"]["p"] < 0.05 for v in cc.values()) else "inconclusive")
        h[hid] = {"IS": vi, "HO": vh, "holm": hp, "cells": cc}
    # H9 model trust (BTC functional form)
    tm = {}
    for var in ("default", "g_E1_f0.0_default"):
        a, b = load("BTC", var), load("BTCMODEL", var)
        if a is None or b is None:
            continue
        tm[var] = {}
        for s in ("IS", "HO"):
            m = seg(a["dates"], s)
            ra, rb = a["r"][m], b["r"][m]
            ci = boot_ci_mean(ra)
            tm[var][s] = {"corr": float(np.corrcoef(ra, rb)[0, 1]), "mean_print_bp": float(ra.mean() * 1e4), "mean_model_bp": float(rb.mean() * 1e4),
                          "print_ci95_bp": [c * 1e4 for c in ci], "model_in_ci": bool(ci[0] <= rb.mean() <= ci[1])}
        ta, tb = trades("BTC", var), trades("BTCMODEL", var)
        if ta is not None and tb is not None:
            j = ta.select("date0", pl.col("mid_credit").alias("cp"), pl.col("units").alias("up")).join(
                tb.select("date0", pl.col("mid_credit").alias("cm"), pl.col("units").alias("um")), on="date0")
            if j.height:
                tm[var]["credit_ratio_median"] = float(((j["cm"] / j["um"]) / (j["cp"] / j["up"])).median())
                tm[var]["matched_entries"] = j.height
    d9 = tm.get("default", {})

    def ok9(s):
        return d9.get(s, {}).get("corr", 0) >= 0.7 and d9.get(s, {}).get("model_in_ci", False)
    v9 = "supports" if (ok9("IS") and ok9("HO")) else ("contradicts" if d9.get("IS", {}).get("corr", 1) < 0.4 else "inconclusive")
    v9h = "supports" if ok9("HO") else ("contradicts" if d9.get("HO", {}).get("corr", 1) < 0.4 else "inconclusive")
    h["H-XBWB-9"] = {"IS": v9, "HO": v9h, "btc_check": tm, "spx_snapshot": snapshot_check()}
    # H10 selection
    sel = {}
    gnames = ["default"] + [f"g_{sc}_f{f}_{ch}" for sc in ("E1", "E2", "E3") for f in (1.0, 0.5, 0.0) for ch in ("default", "alt")]
    for arm in ARMS:
        runs = {}
        for g in gnames:
            if g == "g_E1_f1.0_default":
                continue
            x = load(arm, g)
            if x is not None:
                runs[g] = x
        if not runs:
            continue
        m = seg(next(iter(runs.values()))["dates"], "IS")
        srs = {g: (x["r"][m].mean() / x["r"][m].std(ddof=1)) for g, x in runs.items() if x["r"][m].std(ddof=1) > 0}
        best = max(srs, key=srs.get)
        sv = float(np.var(list(srs.values()), ddof=1))
        M = np.column_stack([runs[g]["r"][m] for g in srs])
        sel[arm] = {"best": best, "best_IS": R[f"{arm}__{best}"]["IS"], "best_HO": R[f"{arm}__{best}"]["HO"],
                    "dsr": dsr(runs[best]["r"][m], N_XBWB, sv), "pbo": pbo_cscv(M), "share_IS_positive": float(np.mean([v > 0 for v in srs.values()]))}
    v10 = "supports" if any(s["dsr"]["dsr"] >= 0.95 and s["pbo"]["pbo"] < 0.5 and s["best_HO"].get("mean_bp", -1) > 0 and s["best_HO"].get("p", 1) < 0.05
                            for s in sel.values()) else ("contradicts" if all(s["dsr"]["dsr"] < 0.5 for s in sel.values()) else "inconclusive")
    v10h = "supports" if any(s["best_HO"].get("mean_bp", -1) > 0 and s["best_HO"].get("p", 1) < 0.05 for s in sel.values()) else "inconclusive"
    h["H-XBWB-10"] = {"IS": v10, "HO": v10h, "sel": sel}
    # flags (see the report's Mistakes and flags)
    eth = load("ETH", "default")
    if eth is not None and "H-XBWB-2" in h:
        bad = np.array([str(d) in ("2023-10-21", "2023-10-22") for d in eth["dates"]])
        for sg in ("IS", "HO"):
            m = seg(eth["dates"], sg) & ~bad
            rr = eth["r"][m]
            t = hac_t(rr)
            h["H-XBWB-2"][f"glitch_excluded_{sg}"] = {"mean_bp": float(rr.mean() * 1e4), "t": float(t),
                                                      "sharpe": float(rr.mean() / rr.std(ddof=1) * math.sqrt(365))}
        h["H-XBWB-2"]["flag"] = ("IS verdict produced by one bad lake SVI fit (ETH 90d, 2023-10-21: rr25 -0.156, bf25 0.125) -> +192 % "
                                 "day; excluding 2023-10-21/22 the IS mean is negative (see glitch_excluded_IS)")
    for hid in ("H-XBWB-3", "H-XBWB-4", "H-XBWB-10"):
        if hid in h:
            h[hid]["flag"] = ("SPX arm is a MODEL; it failed the trust checks (H-XBWB-9 corr ~0.09; 2026-12-22 chain snapshot: model "
                              "BWB credit ~0.34 x the chain's) - not evidence for or against the strategy")
    if "H-XBWB-7" in h:
        h["H-XBWB-7"]["flag"] = "supports because the BWB is strongly negative; the backspread itself is ~0 (H-XBWB-6)"
    res["hyp"] = h
    # per year (default per arm)
    res["per_year"] = {}
    for arm in ARMS + ("BTCMODEL",):
        x = load(arm, "default")
        if x is None:
            continue
        yrs = np.array([d.year for d in x["dates"]])
        res["per_year"][arm] = {int(y): stat(x, yrs == y, ANN[arm]) for y in np.unique(yrs)}
    return res


def boot_ci_mean(r, block=10, n_boot=4000, seed=20261222):
    m = np.concatenate([r[idx].mean(axis=1) for idx in _chunks(len(r), n_boot, block, seed)])
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def _js(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def record_all(res: dict) -> list:
    from ai_trader.research.hypotheses import record

    rows = []
    for hid, v in res["hyp"].items():
        m = json.loads(json.dumps({k: vv for k, vv in v.items() if k not in ("IS", "HO")}, default=_js))
        m["N_XBWB"] = N_XBWB
        for sg, key in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
            rows.append(record(hid, sg, v[key], m | {"segment_key": key}, note="XBWB block (1124aba); report research/reports/xbwb_2026-12-22.md",
                               data="data/research/xbwb"))
    return rows


if __name__ == "__main__":
    r = analyse()
    (OUT / "results.json").write_text(json.dumps(r, default=_js, indent=1))
    for hid, v in r["hyp"].items():
        print(hid, v["IS"], v["HO"])
    if "--record" in sys.argv:
        print("recorded", len(record_all(r)))
