"""XVB analysis: statistics, verdicts (registered rules, 1124aba), tables and result rows.

    python -m ai_trader.research.xvb.analyse [--record]
"""

from __future__ import annotations

import json
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

from ai_trader.research.modx.harness import dsr, hac_t, holm, pbo_cscv
from ai_trader.research.xvb.data import CUT, OUT, yf_daily

N_XVB = 408
ANN = {"crypto365": 365, "default": 252}
REPORT = Path(__file__).resolve().parents[4] / "research" / "reports"


# ====================================================================== loading
def load() -> pl.DataFrame:
    fs = sorted((OUT / "daily").glob("*.parquet"))
    return pl.concat([pl.read_parquet(f) for f in fs if f.name not in ("D_bounds.parquet", "diag.parquet")])


def books(df: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Book name -> frame (variant, date, R, n). Pooled crypto / TF books are equal-weight means per date."""
    out = {}
    for t in df["tier"].unique().to_list():
        out[t] = df.filter(pl.col("tier") == t).select("variant", "date", "R", "n")
    for pref, nm in (("C00_", "C00"), ("CUS_", "CUS"), ("CUS1430_", "CUS1430"), ("TF_", "TF")):
        sub = df.filter(pl.col("tier").str.starts_with(pref))
        if sub.height:
            out[nm] = sub.group_by("variant", "date").agg(pl.col("R").mean(), pl.col("n").sum()).sort("variant", "date")
    return out


def series(b: pl.DataFrame, variant: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = b.filter(pl.col("variant") == variant).sort("date")
    return np.array(s["date"].to_list(), dtype=object), s["R"].to_numpy(), s["n"].to_numpy()


def ann_of(book: str) -> int:
    return 365 if book.startswith("C00") else 252


# ====================================================================== statistics
def seg_mask(dates, seg: str) -> np.ndarray:
    return np.array([(d < CUT) if seg == "IS" else (d >= CUT) for d in dates], bool)


def basic(R: np.ndarray, n: np.ndarray | None, ann: int) -> dict:
    R = np.asarray(R, float)
    if len(R) < 5:
        return {"days": int(len(R)), "mean": float(np.mean(R)) if len(R) else float("nan"), "t": float("nan"), "p": float("nan"),
                "sharpe": float("nan"), "trades": int(n.sum()) if n is not None else None}
    t = hac_t(R)
    sd = R.std(ddof=1)
    return {"days": int(len(R)), "mean": float(R.mean()), "t": float(t), "p": float(1 - stats.norm.cdf(t)) if np.isfinite(t) else float("nan"),
            "sharpe": float(R.mean() / sd * math.sqrt(ann)) if sd > 0 else float("nan"),
            "trades": int(n.sum()) if n is not None else None, "active_days": int((R != 0).sum())}


def by_seg(dates, R, n, ann) -> dict:
    return {s: basic(R[seg_mask(dates, s)], None if n is None else n[seg_mask(dates, s)], ann) for s in ("IS", "HO")}


def boot_idx(T: int, n_boot: int, block: int, rng) -> np.ndarray:
    p = 1.0 / block
    idx = np.empty((n_boot, T), dtype=np.int64)
    for b in range(n_boot):
        i = 0
        while i < T:
            st = rng.integers(T)
            L = int(rng.geometric(p))
            take = min(L, T - i)
            idx[b, i:i + take] = (st + np.arange(take)) % T
            i += take
    return idx


def sharpe_diff_boot(a: np.ndarray, b: np.ndarray, ann: int, block: int = 5, n_boot: int = 4000, seed: int = 20261222) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    T = len(a)
    if T < 20:
        return {"diff": float("nan"), "p": float("nan")}
    rng = np.random.default_rng(seed)
    idx = boot_idx(T, n_boot, block, rng)

    def sh(x):
        m = x.mean(axis=-1)
        s = x.std(axis=-1, ddof=1)
        return np.where(s > 0, m / np.where(s > 0, s, 1) * math.sqrt(ann), 0.0)
    d0 = float(sh(a[None])[0] - sh(b[None])[0])
    d = sh(a[idx]) - sh(b[idx])
    return {"diff": d0, "p": float(np.mean(d <= 0)), "ci90": [float(np.percentile(d, 5)), float(np.percentile(d, 95))]}


def payoff(tr: pl.DataFrame) -> dict:
    if tr.height == 0:
        return {"trades": 0}
    R = tr["R"].to_numpy()
    tot = R.sum()
    k = max(1, int(math.ceil(0.10 * len(R))))
    top = np.sort(R)[::-1][:k].sum()
    return {"trades": int(len(R)), "hit": float((R > 0).mean()), "scratch": float((np.abs(R) <= 0.25).mean()),
            "small_loss": float(((R >= -1.1) & (R < -0.25)).mean()), "big_loss": float((R < -1.1).mean()),
            "stopped": float(tr["stopped"].mean()), "mean_R": float(R.mean()), "total_R": float(tot),
            "top10_R": float(top), "tail_share": float(top / tot) if tot != 0 else float("nan"),
            "max_R": float(R.max()), "gross_R": float(tr["gross_R"].mean()), "cost_R": float((tr["gross_R"] - tr["R"]).mean()),
            "net_bp": float(tr["net"].mean() * 1e4)}


def book_info(R: np.ndarray, r0: float = 0.005) -> dict:
    eq = np.cumprod(1 + r0 * np.asarray(R, float))
    peak = np.maximum.accumulate(eq)
    yrs = len(R) / 252
    return {"cagr": float(eq[-1] ** (1 / yrs) - 1) if yrs > 0 and eq[-1] > 0 else float("nan"),
            "max_dd": float((eq / peak - 1).min()), "final": float(eq[-1])}


def verdict(is_s: dict, ho_s: dict) -> tuple[str, str]:
    vi = "inconclusive"
    if np.isfinite(is_s.get("t", np.nan)):
        if is_s["mean"] > 0 and is_s["p"] < 0.05:
            vi = "supports"
        elif is_s["mean"] < 0 and (1 - is_s["p"]) < 0.05:
            vi = "contradicts"
    vh = "inconclusive"
    if np.isfinite(ho_s.get("t", np.nan)):
        if ho_s["mean"] > 0 and ho_s["p"] < 0.05:
            vh = "supports"
        elif ho_s["mean"] < 0 and (1 - ho_s["p"]) < 0.05:
            vh = "contradicts"
    return vi, vh


# ====================================================================== main analysis
def analyse() -> dict:
    df = load()
    B = books(df)
    meta = json.loads((OUT / "meta.json").read_text())
    res = {"books": {}, "hyp": {}}
    variants_of = {k: sorted(v["variant"].unique().to_list()) for k, v in B.items()}
    # ---- per book / variant stats
    for bk, b in B.items():
        ann = ann_of(bk)
        res["books"][bk] = {}
        for v in variants_of[bk]:
            d, R, n = series(b, v)
            res["books"][bk][v] = {"seg": by_seg(d, R, n, ann), "all": basic(R, n, ann)}
    # ---- trades (default)
    tr = {f.stem: pl.read_parquet(f) for f in (OUT / "trades").glob("*.parquet")}
    trp = {}
    for k, t in tr.items():
        trp[k] = {s: payoff(t.filter(pl.col("date") < CUT) if s == "IS" else t.filter(pl.col("date") >= CUT)) for s in ("IS", "HO")}
        trp[k]["all"] = payoff(t)
    for pref, nm in (("C00_", "C00"), ("CUS_", "CUS"), ("TF_", "TF")):
        ts = [t for k, t in tr.items() if k.startswith(pref)]
        if ts:
            t = pl.concat(ts)
            trp[nm] = {s: payoff(t.filter(pl.col("date") < CUT) if s == "IS" else t.filter(pl.col("date") >= CUT)) for s in ("IS", "HO")}
            trp[nm]["all"] = payoff(t)
    res["payoff"] = trp
    g = lambda bk, v="default": res["books"].get(bk, {}).get(v)

    # ---- H-XVB-1 (Q1) / H-XVB-2 (N1 IS, NQ5 HO)
    h = {}
    q = g("Q1")
    h["H-XVB-1"] = dict(zip(("IS", "HO"), verdict(q["seg"]["IS"], q["seg"]["HO"]), strict=True)) | {"Q1": q["seg"], "Q5_HO": g("Q5")["seg"]["HO"]}
    n1, nq = g("N1"), g("NQ5")
    vi, _ = verdict(n1["seg"]["IS"], {})
    _, vh = verdict({}, nq["seg"]["HO"])
    h["H-XVB-2"] = {"IS": vi, "HO": vh, "N1": n1["seg"], "NQ5_HO": nq["seg"]["HO"], "N1_cfd": g("N1", "sens_cfd")["seg"]}

    # ---- H-XVB-3 payoff profile
    def cond(p):
        return (p.get("trades", 0) > 0 and p["hit"] < 0.45 and (p["scratch"] + p["small_loss"]) >= 0.60
                and p["total_R"] > 0 and p["tail_share"] >= 1.0)
    pq, pn = trp["Q1"]["IS"], trp["N1"]["IS"]
    ho_tiers = [x for x in (trp["Q1"]["HO"], trp.get("NQ5", {}).get("HO", {})) if x.get("trades", 0) >= 30]
    if cond(pq) and cond(pn) and all(cond(x) for x in ho_tiers):
        v3 = "supports"
    elif any((p["total_R"] <= 0) or (p["tail_share"] < 0.5) for p in (pq, pn)):
        v3 = "contradicts"
    else:
        v3 = "inconclusive"
    v3h = "supports" if ho_tiers and all(cond(x) for x in ho_tiers) else (
        "contradicts" if any(x["total_R"] <= 0 for x in ho_tiers) else "inconclusive")
    h["H-XVB-3"] = {"IS": v3, "HO": v3h, "Q1": trp["Q1"], "N1": trp["N1"], "NQ5": trp.get("NQ5"), "Q5": trp.get("Q5")}

    # ---- H-XVB-4 vs buy-and-hold intraday; H-XVB-5 random null
    sd = {}
    for bk in ("Q1", "N1", "Q5", "NQ5", "I1", "S1", "C00", "CUS", "TF"):
        if bk not in B:
            continue
        d, R, _ = series(B[bk], "default")
        _, Rb, _ = series(B[bk], "bh")
        ann = ann_of(bk)
        sd[bk] = {s: sharpe_diff_boot(R[seg_mask(d, s)], Rb[seg_mask(d, s)], ann) for s in ("IS", "HO")}
        sd[bk]["bh_seg"] = by_seg(d, Rb, None, ann)
    hp = holm({"Q1": sd["Q1"]["IS"]["p"], "N1": sd["N1"]["IS"]["p"]})
    pass_is = [k for k in ("Q1", "N1") if hp[k] < 0.05]
    ho_ok = {"Q1": sd["Q1"]["HO"], "N1": sd["NQ5"]["HO"]}
    if any(ho_ok[k]["diff"] > 0 and ho_ok[k]["p"] < 0.05 for k in pass_is):
        v4 = "supports"
    elif all(sd[k]["IS"]["diff"] < 0 and (1 - sd[k]["IS"]["p"]) < 0.05 for k in ("Q1", "N1")):
        v4 = "contradicts"
    else:
        v4 = "inconclusive"
    v4h = "supports" if (sd["Q1"]["HO"]["diff"] > 0 and sd["Q1"]["HO"]["p"] < 0.05) else (
        "contradicts" if (sd["Q1"]["HO"]["diff"] < 0 and 1 - sd["Q1"]["HO"]["p"] < 0.05) else "inconclusive")
    h["H-XVB-4"] = {"IS": v4, "HO": v4h, "holm": hp, "diff": sd}

    nl = {}
    for bk in ("Q1", "N1"):
        f = OUT / "null" / f"{bk}.npy"
        if not f.exists():
            continue
        M = np.load(f)
        d, R, _ = series(B[bk], "default")
        nl[bk] = {}
        for s in ("IS", "HO"):
            m = seg_mask(d, s)
            if m.sum() == 0:
                continue
            obs = R[m].mean()
            nm = M[:, m].mean(axis=1)
            nl[bk][s] = {"obs": float(obs), "null_mean": float(nm.mean()), "null_p95": float(np.percentile(nm, 95)),
                         "null_median": float(np.median(nm)), "p": float(np.mean(nm >= obs))}
    if nl:
        hp5 = holm({k: nl[k]["IS"]["p"] for k in nl})
        pis = [k for k in nl if hp5[k] < 0.05]
        if any(k == "Q1" and nl["Q1"].get("HO", {}).get("p", 1) < 0.05 for k in pis):
            v5 = "supports"
        elif all(nl[k]["IS"]["obs"] < nl[k]["IS"]["null_median"] and nl[k]["IS"]["p"] > 0.95 for k in nl):
            v5 = "contradicts"
        else:
            v5 = "inconclusive"
        q5h = nl["Q1"].get("HO", {})
        v5h = "supports" if q5h.get("p", 1) < 0.05 else ("contradicts" if q5h.get("p", 0) > 0.95 else "inconclusive")
        h["H-XVB-5"] = {"IS": v5, "HO": v5h, "holm": hp5, "null": nl}

    # ---- H-XVB-6 filters
    cells = {}
    for bk in ("Q1", "N1"):
        d, R0, _ = series(B[bk], "default")
        for f in ("gap", "vixmed", "vix20", "hivol"):
            _, Rf, _ = series(B[bk], f)
            cells[f"{bk}:{f}"] = {s: sharpe_diff_boot(Rf[seg_mask(d, s)], R0[seg_mask(d, s)], 252) for s in ("IS", "HO")}
            cells[f"{bk}:{f}"]["filtered"] = g(bk, f)["seg"]
    hp6 = holm({k: v["IS"]["p"] for k, v in cells.items()})
    pis = [k for k in cells if hp6[k] < 0.05]
    if any(k.startswith("Q1") and cells[k]["HO"]["diff"] > 0 and cells[k]["HO"]["p"] < 0.05 for k in pis):
        v6 = "supports"
    elif all(cells[k]["IS"]["diff"] < 0 for k in cells) and any((1 - cells[k]["IS"]["p"]) < 0.05 for k in cells):
        v6 = "contradicts"
    else:
        v6 = "inconclusive"
    pq1 = [k for k in pis if k.startswith("Q1")]
    v6h = "supports" if any(cells[k]["HO"]["diff"] > 0 and cells[k]["HO"]["p"] < 0.05 for k in pq1) else "inconclusive"
    h["H-XVB-6"] = {"IS": v6, "HO": v6h, "holm": hp6, "cells": cells,
                    "flag": "ARTEFACT: Sharpe difference on a negative-mean base rises mechanically when a filter trades less; see H-XVB-6b"}

    # ---- H-XVB-6b (post-hoc): kept minus removed mean net R per trade
    c6b = {}
    rng = np.random.default_rng(20261222)
    for bk in ("Q1", "N1"):
        d, R0, n0 = series(B[bk], "default")
        for f in ("gap", "vixmed", "vix20", "hivol"):
            _, Rf, nf = series(B[bk], f)
            c6b[f"{bk}:{f}"] = {}
            for s in ("IS", "HO"):
                m = seg_mask(d, s)
                if m.sum() < 20:
                    continue
                a_r, a_n = Rf[m], nf[m].astype(float)
                b_r, b_n = (R0 - Rf)[m], (n0 - nf)[m].astype(float)
                if a_n.sum() == 0 or b_n.sum() == 0:
                    continue
                obs = a_r.sum() / a_n.sum() - b_r.sum() / b_n.sum()
                idx = boot_idx(int(m.sum()), 4000, 5, rng)
                kn, rn = a_n[idx].sum(1), b_n[idx].sum(1)
                diff = np.where((kn > 0) & (rn > 0), a_r[idx].sum(1) / np.maximum(kn, 1) - b_r[idx].sum(1) / np.maximum(rn, 1), np.nan)
                c6b[f"{bk}:{f}"][s] = {"diff": float(obs), "p": float(np.nanmean(diff <= 0)), "kept_mean": float(a_r.sum() / a_n.sum()),
                                       "removed_mean": float(b_r.sum() / b_n.sum()), "kept_trades": int(a_n.sum()),
                                       "removed_trades": int(b_n.sum()), "filtered_book": g(bk, f)["seg"][s]}
    hp6b = holm({k: v["IS"]["p"] for k, v in c6b.items() if "IS" in v})
    ok6 = [k for k in hp6b if hp6b[k] < 0.05 and c6b[k]["IS"]["filtered_book"]["mean"] > 0]
    if any(k.startswith("Q1") and c6b[k].get("HO", {}).get("diff", -1) > 0 and c6b[k]["HO"]["p"] < 0.05 for k in ok6):
        v6b = "supports"
    elif all(v["IS"]["diff"] < 0 for v in c6b.values()) and any(1 - v["IS"]["p"] > 0.95 for v in c6b.values()):
        v6b = "contradicts"
    else:
        v6b = "inconclusive"
    q1c = [k for k in ok6 if k.startswith("Q1")]
    v6bh = "supports" if any(c6b[k]["HO"]["diff"] > 0 and c6b[k]["HO"]["p"] < 0.05 for k in q1c) else "inconclusive"
    h["H-XVB-6b"] = {"IS": v6b, "HO": v6bh, "holm": hp6b, "cells": c6b}

    # ---- D-XVB-1 ordering diagnostic (no verdict)
    dg = pl.read_parquet(OUT / "daily" / "diag.parquet") if (OUT / "daily" / "diag.parquet").exists() else None
    res["diag_order"] = {}
    for bk in ("N1", "S1"):
        if dg is not None:
            x = dg.filter(pl.col("tier") == bk).sort("date")
            dd_ = np.array(x["date"].to_list(), dtype=object)
            res["diag_order"][bk] = {"ohlc_1m": by_seg(dd_, x["R"].to_numpy(), None, 252), "worst_1m": g(bk)["seg"],
                                     "worst_5m": g(bk, "det5")["seg"]}
    for bk in ("Q1", "I1"):
        res["diag_order"][bk] = {"ohlc_1h": g(bk, "ohlc")["seg"], "worst_1h": g(bk)["seg"]}

    # ---- H-XVB-7 S&P proxies
    i1, s1, e5 = g("I1"), g("S1"), g("E5")
    hp7 = holm({"I1": i1["seg"]["IS"]["p"], "S1": s1["seg"]["IS"]["p"]})
    ho7 = {"I1": i1["seg"]["HO"], "S1": e5["seg"]["HO"]}
    passed = [k for k in hp7 if hp7[k] < 0.05 and (i1 if k == "I1" else s1)["seg"]["IS"]["mean"] > 0]
    if any(ho7[k]["mean"] > 0 and ho7[k]["p"] < 0.05 for k in passed):
        v7 = "supports"
    elif all(x["seg"]["IS"]["mean"] < 0 and 1 - x["seg"]["IS"]["p"] < 0.05 for x in (i1, s1)):
        v7 = "contradicts"
    else:
        v7 = "inconclusive"
    _, v7h = verdict({}, i1["seg"]["HO"])
    h["H-XVB-7"] = {"IS": v7, "HO": v7h, "holm": hp7, "I1": i1["seg"], "S1": s1["seg"], "E5_HO": e5["seg"]["HO"]}

    # ---- H-XVB-8 / 9 / 10
    for hid, bk in (("H-XVB-8", "C00"), ("H-XVB-9", "CUS"), ("H-XVB-10", "TF")):
        if bk not in B:
            continue
        x = g(bk)
        vi, vh = verdict(x["seg"]["IS"], x["seg"]["HO"])
        if bk == "TF" and x["seg"]["IS"]["days"] < 30:
            vi = "inconclusive"
        h[hid] = {"IS": vi, "HO": vh, bk: x["seg"]}
        if bk == "CUS" and "CUS1430" in B:
            h[hid]["CUS1430"] = g("CUS1430")["seg"]
        if bk in ("C00", "CUS"):
            h[hid]["maker"] = g(bk, "sens_maker")["seg"]
            h[hid]["per_symbol"] = {k: res["books"][k]["default"]["seg"] for k in res["books"] if k.startswith(bk + "_")}
        if bk == "TF":
            h[hid]["per_symbol"] = {k: res["books"][k]["default"]["seg"] for k in res["books"] if k.startswith("TF_")}

    # ---- H-XVB-11 ZAB
    zs = {bk: g(bk, "zab")["seg"] for bk in ("Q1", "N1", "I1", "S1")}
    hp11 = holm({k: v["IS"]["p"] for k, v in zs.items()})
    pis = [k for k in zs if hp11[k] < 0.05 and zs[k]["IS"]["mean"] > 0]
    if any(k in ("Q1", "I1") and zs[k]["HO"]["mean"] > 0 and zs[k]["HO"]["p"] < 0.05 for k in pis):
        v11 = "supports"
    elif all(v["IS"]["mean"] < 0 for v in zs.values()) and any(1 - v["IS"]["p"] < 0.05 for v in zs.values()):
        v11 = "contradicts"
    else:
        v11 = "inconclusive"
    v11h = "supports" if any(zs[k]["HO"]["mean"] > 0 and zs[k]["HO"]["p"] < 0.05 for k in ("Q1", "I1")) else (
        "contradicts" if all(zs[k]["HO"]["mean"] < 0 and 1 - zs[k]["HO"]["p"] < 0.05 for k in ("Q1", "I1")) else "inconclusive")
    h["H-XVB-11"] = {"IS": v11, "HO": v11h, "holm": hp11, "zab": zs, "zab_crypto": {bk: g(bk, "zab")["seg"] for bk in ("C00", "CUS", "TF") if g(bk, "zab")}}

    # ---- H-XVB-12 selection / DSR / PBO
    sel = {}
    for bk in ("Q1", "N1", "I1", "S1", "C00", "CUS", "TF"):
        if bk not in B:
            continue
        b = B[bk]
        cand = [v for v in variants_of[bk] if v not in ("bh", "zab") and not v.startswith("sens_")]
        ann = ann_of(bk)
        srs = {}
        Ris = {}
        for v in cand:
            d, R, _ = series(b, v)
            m = seg_mask(d, "IS")
            x = R[m]
            if len(x) > 20 and x.std(ddof=1) > 0:
                srs[v] = x.mean() / x.std(ddof=1)
                Ris[v] = x
        if not srs:
            continue
        best = max(srs, key=srs.get)
        sr_var = float(np.var(list(srs.values()), ddof=1))
        dd = dsr(Ris[best], N_XVB, sr_var)
        dd0 = dsr(Ris["default"], N_XVB, sr_var) if "default" in Ris else None
        core = [v for v in cand if v.startswith("core_") and v in Ris]
        Mx = np.column_stack([Ris[v] for v in core]) if core else None
        pb = pbo_cscv(Mx) if Mx is not None and Mx.shape[1] >= 2 else {"pbo": float("nan")}
        hos = res["books"][bk][best]["seg"]["HO"]
        sel[bk] = {"best": best, "best_IS": res["books"][bk][best]["seg"]["IS"], "best_HO": hos, "dsr": dd, "dsr_default": dd0,
                   "pbo": pb, "sr_var": sr_var, "n_variants": len(cand), "share_core_IS_positive": float(np.mean([Ris[v].mean() > 0 for v in core]))}
    if any(s["dsr"]["dsr"] >= 0.95 and s["pbo"]["pbo"] < 0.5 and s["best_HO"]["mean"] > 0 and s["best_HO"]["p"] < 0.05 for s in sel.values()):
        v12 = "supports"
    elif all(s["dsr"]["dsr"] < 0.5 for s in sel.values()):
        v12 = "contradicts"
    else:
        v12 = "inconclusive"
    v12h = "supports" if any(s["best_HO"]["mean"] > 0 and s["best_HO"]["p"] < 0.05 for s in sel.values()) else "inconclusive"
    h["H-XVB-12"] = {"IS": v12, "HO": v12h, "sel": sel}
    for hid in ("H-XVB-1", "H-XVB-4", "H-XVB-5", "H-XVB-7", "H-XVB-3"):
        h[hid]["flag"] = ("1h tiers (Q1 / I1) cannot resolve a 0.2-ATR stop: under the registered worst-case ordering 85 % of trades "
                          "are stopped in the entry bar (OHLC heuristic +0.10 R/day, t 1.6); the verdict measures bar resolution, see "
                          "N1 (1m) and Q5 / NQ5 (5m) and D-XVB-1 in the report")
    res["hyp"] = h

    # ---- per year / per vol regime (default), book info, bounds
    res["per_year"] = {}
    res["per_regime"] = {}
    res["info"] = {}
    labs = {f.stem: pl.read_parquet(f) for f in (OUT / "labels").glob("*.parquet")}
    vix_terc = _vix_terciles()
    for bk in ("Q1", "N1", "I1", "S1", "C00", "CUS", "TF", "Q5", "NQ5", "E5"):
        if bk not in B:
            continue
        d, R, n = series(B[bk], "default")
        yrs = np.array([x.year for x in d])
        res["per_year"][bk] = {int(y): basic(R[yrs == y], n[yrs == y], ann_of(bk)) for y in np.unique(yrs)}
        res["info"][bk] = book_info(R) | {"bh": book_info(series(B[bk], "bh")[1])}
        if bk in ("Q1", "N1", "I1", "S1", "Q5", "NQ5", "E5"):
            reg = np.array([vix_terc.get(x, -1) for x in d])
        else:
            reg = _atr_terciles(bk, d, labs)
        res["per_regime"][bk] = {lbl: basic(R[reg == k], n[reg == k], ann_of(bk)) for k, lbl in ((0, "low"), (1, "mid"), (2, "high")) if (reg == k).sum() > 5}
    bd = pl.read_parquet(OUT / "daily" / "D_bounds.parquet")
    res["bounds"] = {}
    for t in bd["tier"].unique().to_list():
        x = bd.filter(pl.col("tier") == t)
        dd = x["date"].to_list()
        dec = np.array([(y.year // 10) * 10 for y in dd])
        res["bounds"][t] = {c: {int(k): basic(x[c].to_numpy()[dec == k], None, 252) for k in np.unique(dec)} | {"all": basic(x[c].to_numpy(), None, 252)}
                            for c in ("worst", "best")}
    res["meta"] = meta
    # sensitivities
    res["sens"] = {bk: {v: res["books"][bk][v]["seg"] for v in res["books"][bk] if v.startswith("sens_") or v in ("next", "ohlc", "det5", "one", "win2h", "atr5", "atr20")}
                   for bk in ("Q1", "N1", "I1", "S1", "C00", "CUS", "TF")}
    return res


def _vix_terciles() -> dict:
    import pandas as pd
    d = yf_daily("^VIX")
    s = pd.Series(d["open"].to_numpy(), index=d["day"].to_list())
    q1 = s.rolling(252, min_periods=126).quantile(1 / 3).shift(1)
    q2 = s.rolling(252, min_periods=126).quantile(2 / 3).shift(1)
    out = {}
    for k in s.index:
        if not np.isfinite(q1[k]):
            continue
        out[k] = 0 if s[k] < q1[k] else (1 if s[k] < q2[k] else 2)
    return out


def _atr_terciles(bk: str, dates, labs: dict) -> np.ndarray:
    import pandas as pd
    keys = [k for k in labs if k.startswith(bk + "_")] if bk in ("C00", "CUS", "TF") else [bk]
    if not keys:
        return np.full(len(dates), -1)
    # use the first symbol's (BTC / QQQUSDT) ATR series as the regime clock for pooled books
    lab = labs[sorted(keys)[0] if bk != "C00" else f"{bk}_BTCUSDT"].sort("date")
    s = pd.Series(lab["atr14"].to_numpy(), index=lab["date"].to_list())
    q1 = s.rolling(252, min_periods=60).quantile(1 / 3).shift(1)
    q2 = s.rolling(252, min_periods=60).quantile(2 / 3).shift(1)
    reg = {}
    for k in s.index:
        if np.isfinite(q1[k]):
            reg[k] = 0 if s[k] < q1[k] else (1 if s[k] < q2[k] else 2)
    return np.array([reg.get(x, -1) for x in dates])


def record_all(res: dict) -> list[dict]:
    from ai_trader.research.hypotheses import record

    rows = []
    for hid, v in res["hyp"].items():
        for seg, key in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
            m = {k: vv for k, vv in v.items() if k not in ("IS", "HO")}
            m = json.loads(json.dumps(m, default=_js))
            m["N_XVB"] = N_XVB
            m["segment_key"] = key
            rows.append(record(hid, seg, v[key], m, note="XVB block (1124aba); report research/reports/xvb_2026-12-22.md",
                               data="data/research/xvb"))
    return rows


def _js(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, date):
        return str(o)
    return str(o)


if __name__ == "__main__":
    r = analyse()
    (OUT / "results.json").write_text(json.dumps(r, default=_js, indent=1))
    for hid, v in r["hyp"].items():
        print(hid, v["IS"], v["HO"])
    if "--record" in sys.argv:
        rows = record_all(r)
        print("recorded", len(rows))
