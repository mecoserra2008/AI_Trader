"""TRB evaluation: H-TRB-1 (pair correlations, ENB), books (EW / IV / ERC / HRP + EW long basket), H-TRB-2 (alpha vs BTC and
the basket), H-TRB-3 (construction vs EW), H-TRB-4 (mixing with the other candidate streams). Block TRB, registered 87ab719.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.trb_run h1 4h        -> data/research/trb/eval/h1_4h.json
    ... books 4h                                                                     -> data/research/trb/books_4h.npz
    ... h2 | h3 | h4                                                                 -> eval/h2.json, h3.json, h4.json

Definitions are those of the TRB operational-clarification block in research/hypotheses.yaml.
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import polars as pl

from ai_trader.research import trb_core as K
from ai_trader.research import trb_data as TD
from ai_trader.research import trx_data as D
from ai_trader.research.shmm_stats import holm, nw_mean

EVAL = TD.OUT / "eval"
SEGS = ("llm_in_sample", "clean_holdout")
TFS = ("4h", "1d")
CONS = ("ew", "iv", "erc", "hrp")
MIN_OBS = {"4h": 180, "1d": 60}
WIN = {"4h": 540, "1d": 90}
BARS_YR = {"4h": 2190, "1d": 365}
BLOCK = 20
SEED = K.SEED
DSR_N = 8
LAG_D = 5
XSD_LAST_DAY = 20794            # 2026-12-07


def _f(o):
    if isinstance(o, dict):
        return {str(k): _f(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_f(v) for v in o]
    if isinstance(o, np.ndarray):
        return _f(o.tolist())
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, float | np.floating):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def save(name: str, obj: dict) -> None:
    EVAL.mkdir(parents=True, exist_ok=True)
    (EVAL / f"{name}.json").write_text(json.dumps(_f(obj), indent=1), encoding="utf-8")


def load(name: str) -> dict:
    return json.loads((EVAL / f"{name}.json").read_text(encoding="utf-8"))


def day_seg(day: np.ndarray) -> np.ndarray:
    return (np.asarray(day) * D.DAY >= D.CUTOFF_MS).astype(np.int8)


# ------------------------------------------------------------------ H-TRB-1


def _windows(ts: np.ndarray, tf: str) -> np.ndarray:
    """window key: calendar quarter (4h) or half-year (1d) of the bar open."""
    d = ts.astype("datetime64[ms]").astype("datetime64[M]").astype(int)        # months since 1970-01
    y, m = d // 12, d % 12
    return y * 4 + m // 3 if tf == "4h" else y * 2 + m // 6


def enb_window(Xt: np.ndarray, Xr: np.ndarray, A: np.ndarray, rng: np.random.Generator | None = None, reps: int = 0) -> dict | None:
    act_share = A.mean(0)
    cols = np.flatnonzero(act_share >= 0.9)
    if len(cols) < 5:
        return None
    rows = A[:, cols].all(1)
    xt, xr = Xt[rows][:, cols], Xr[rows][:, cols]
    ok = (xt.std(0) > 0) & (xr.std(0) > 0)
    xt, xr = xt[:, ok], xr[:, ok]
    if xt.shape[1] < 5 or xt.shape[0] < 60:
        return None
    Ct, Cr = np.corrcoef(xt, rowvar=False), np.corrcoef(xr, rowvar=False)
    out = {"pairs": xt.shape[1], "rows": xt.shape[0], "enb_trend": K.enb(Ct), "enb_ret": K.enb(Cr),
           "mean_corr_trend": float(K.upper(Ct).mean()), "mean_corr_ret": float(K.upper(Cr).mean())}
    out["ratio"] = out["enb_trend"] / out["enb_ret"]
    if reps:
        bs = np.empty(reps)
        for i in range(reps):
            ix = K.stat_boot_idx(xt.shape[0], BLOCK, rng)
            with np.errstate(invalid="ignore", divide="ignore"):
                a, b = np.corrcoef(xt[ix], rowvar=False), np.corrcoef(xr[ix], rowvar=False)
            bs[i] = K.enb(np.nan_to_num(a)) / K.enb(np.nan_to_num(b)) if np.isfinite(a).all() and np.isfinite(b).all() else np.nan
        out["boot_log_ratio"] = np.log(bs)
    return out


def h1(tf: str, reps: int = 500) -> dict:
    p = TD.load_panel(tf)
    S = TD.pair_stream(p)
    R = np.where(p["active"], p["ret"], 0.0)
    A = p["active"]
    seg = D.segment(p["ts"])
    out = {"tf": tf, "segments": {}}
    for si, sname in enumerate(SEGS):
        rows = seg == si
        Xt, Xr, M = S[rows], R[rows], A[rows]
        live = M.any(0)
        Xt, Xr, M = Xt[:, live], Xr[:, live], M[:, live]
        syms = p["syms"][live]
        Ct, n = K.masked_corr(Xt, M)
        Cr, _ = K.masked_corr(Xr, M)
        iu = np.triu_indices(len(syms), 1)
        sel = (n[iu] >= MIN_OBS[tf]) & np.isfinite(Ct[iu]) & np.isfinite(Cr[iu])
        ct, cr = Ct[iu][sel], Cr[iu][sel]
        med_t, med_r = float(np.median(ct)), float(np.median(cr))
        rng = np.random.default_rng(SEED + si)
        T = Xt.shape[0]
        bd = np.empty(reps)
        for b in range(reps):
            c = K.counts(K.stat_boot_idx(T, BLOCK, rng), T)
            bt, _ = K.masked_corr(Xt, M, c)
            br, _ = K.masked_corr(Xr, M, c)
            bd[b] = np.nanmedian(bt[iu][sel]) - np.nanmedian(br[iu][sel])
        # own-return correlation (trend stream vs its own pair's return) and vs BTC return
        own = [np.corrcoef(Xt[M[:, j], j], Xr[M[:, j], j])[0, 1] for j in range(len(syms)) if M[:, j].sum() >= MIN_OBS[tf]
               and Xt[M[:, j], j].std() > 0]
        jb = list(syms).index("BTCUSDT") if "BTCUSDT" in syms else None
        vs_btc_t = vs_btc_r = None
        if jb is not None:
            vs_btc_t = float(np.nanmedian([Ct[j, jb] for j in range(len(syms)) if j != jb and n[j, jb] >= MIN_OBS[tf]]))
            vs_btc_r = float(np.nanmedian([Cr[j, jb] for j in range(len(syms)) if j != jb and n[j, jb] >= MIN_OBS[tf]]))
        # eras within IS: majors 2021-24 vs PIT 2025-26H1
        eras = {}
        if si == 0:
            ts = p["ts"][rows]
            for ename, em in (("majors_2021_24", ts < D.PIT_MS), ("pit_2025_26h1", ts >= D.PIT_MS)):
                e_t, e_n = K.masked_corr(Xt[em], M[em])
                e_r, _ = K.masked_corr(Xr[em], M[em])
                es = (e_n[iu] >= MIN_OBS[tf]) & np.isfinite(e_t[iu]) & np.isfinite(e_r[iu])
                eras[ename] = {"pairs": int(es.sum()), "median_trend": float(np.median(e_t[iu][es])) if es.any() else None,
                               "median_ret": float(np.median(e_r[iu][es])) if es.any() else None}
        # ENB per window
        wk = _windows(p["ts"][rows], tf)
        wins, logs, boots = [], [], []
        for w in np.unique(wk):
            m = wk == w
            r = enb_window(Xt[m], Xr[m], M[m], np.random.default_rng(SEED + 1000 + int(w)), reps)
            if r is None:
                continue
            bl = r.pop("boot_log_ratio")
            boots.append(bl)
            logs.append(math.log(r["ratio"]))
            mm = int(w) * (3 if tf == "4h" else 6)
            r["window"] = f"{1970 + mm // 12}-{mm % 12 + 1:02d}"
            wins.append(r)
        if boots:
            B = np.nanmean(np.vstack(boots), axis=0)
            gm = math.exp(float(np.mean(logs)))
            p_enb = float(np.mean(np.exp(B) <= 2.0))
            ci = [float(np.exp(np.nanquantile(B, 0.05))), float(np.exp(np.nanquantile(B, 0.95)))]
        else:
            gm, p_enb, ci = None, None, None
        out["segments"][sname] = {
            "bars": int(T), "symbols": int(len(syms)), "pairs": int(sel.sum()),
            "median_corr_trend": med_t, "median_corr_ret": med_r, "diff": med_t - med_r,
            "iqr_trend": [float(np.quantile(ct, 0.25)), float(np.quantile(ct, 0.75))],
            "iqr_ret": [float(np.quantile(cr, 0.25)), float(np.quantile(cr, 0.75))],
            "mean_corr_trend": float(ct.mean()), "mean_corr_ret": float(cr.mean()),
            "share_trend_below_ret": float(np.mean(ct < cr)),
            "p_corr": float(np.mean(bd >= 0)), "diff_ci90": [float(np.quantile(bd, 0.05)), float(np.quantile(bd, 0.95))],
            "median_own_corr_trend_vs_ret": float(np.median(own)) if own else None,
            "median_corr_vs_btc_trend": vs_btc_t, "median_corr_vs_btc_ret": vs_btc_r,
            "eras": eras, "enb_windows": wins, "enb_ratio_gm": gm, "enb_ratio_ci90": ci, "p_enb": p_enb, "reps": reps,
            "enb_trend_gm": math.exp(float(np.mean([math.log(w["enb_trend"]) for w in wins]))) if wins else None,
            "enb_ret_gm": math.exp(float(np.mean([math.log(w["enb_ret"]) for w in wins]))) if wins else None,
        }
    save(f"h1_{tf}", out)
    return out


def h1_verdict() -> dict:
    r = {tf: load(f"h1_{tf}")["segments"] for tf in TFS}
    is_ok = all(r[tf][SEGS[0]]["p_corr"] < 0.05 and (r[tf][SEGS[0]]["p_enb"] is not None and r[tf][SEGS[0]]["p_enb"] < 0.05) for tf in TFS)
    contra_is = all(r[tf][SEGS[0]]["median_corr_trend"] >= r[tf][SEGS[0]]["median_corr_ret"] for tf in TFS)
    ho = {tf: r[tf][SEGS[1]] for tf in TFS}
    ho_points = all(ho[tf]["diff"] < 0 and (ho[tf]["enb_ratio_gm"] or 0) > 2 for tf in TFS)
    ho_tests = all(ho[tf]["p_corr"] < 0.05 and (ho[tf]["p_enb"] is not None and ho[tf]["p_enb"] < 0.05) for tf in TFS)
    v_is = "supports" if is_ok else ("contradicts" if contra_is else "inconclusive")
    contra_ho = all(ho[tf]["median_corr_trend"] >= ho[tf]["median_corr_ret"] for tf in TFS)
    v_ho = "supports" if (v_is == "supports" and ho_points and ho_tests) else ("contradicts" if contra_ho and v_is == "contradicts" else "inconclusive")
    reg_ho = "supports" if (v_is == "supports" and ho_points) else "inconclusive"
    return {SEGS[0]: v_is, SEGS[1]: v_ho, "registered_point_reading_ho": reg_ho, "ho_points_hold": ho_points, "ho_tests_pass": ho_tests}


# ------------------------------------------------------------------ books


def day_weights(S: np.ndarray, A: np.ndarray, i0: int, i1: int, W: int) -> dict[str, np.ndarray]:
    """Raw weights (length N, NaN = no weight) per construction from the W bars before i0, for pairs active in [i0, i1)."""
    N = S.shape[1]
    elig = A[i0:i1].any(0)
    lo = max(0, i0 - W)
    Sw, Aw = S[lo:i0], A[lo:i0]
    nact = Aw.sum(0)
    sd = np.full(N, np.nan)
    for j in np.flatnonzero(elig & (nact >= max(W // 3, 10))):
        x = Sw[Aw[:, j], j]
        s = x.std(ddof=1)
        if s > 0:
            sd[j] = s
    hist = np.flatnonzero(elig & np.isfinite(sd))
    out = {c: np.full(N, np.nan) for c in CONS}
    out["ew"][elig] = 1.0
    if len(hist) == 0:
        for c in ("iv", "erc", "hrp"):
            out[c][elig] = 1.0
        return out
    out["iv"][hist] = K.w_iv(sd[hist])
    if len(hist) == 1:
        out["erc"][hist] = 1.0
        out["hrp"][hist] = 1.0
    else:
        Rm, nn = K.masked_corr(Sw[:, hist], Aw[:, hist])
        Rm = np.where(nn >= 30, Rm, 0.0)
        Rs = K.shrink_psd(Rm, 0.5)
        Sig = Rs * np.outer(sd[hist], sd[hist])
        out["erc"][hist] = K.w_erc(Sig)
        out["hrp"][hist] = K.w_hrp(Sig)
    nohist = np.flatnonzero(elig & ~np.isfinite(sd))
    for c in ("iv", "erc", "hrp"):
        if len(nohist):
            out[c][nohist] = np.median(out[c][hist])
    return out


def books(tf: str) -> dict:
    p = TD.load_panel(tf)
    S = TD.pair_stream(p)
    A = p["active"]
    lev, ret, fund, cost = p["lev"], p["ret"], p["fund"], p["cost"]
    ts = p["ts"]
    T, N = S.shape
    day = ts // D.DAY
    ud, first = np.unique(day, return_index=True)
    bounds = np.r_[first, T]
    Wt = {c: np.zeros((T, N)) for c in CONS}
    for k in range(len(ud)):
        i0, i1 = bounds[k], bounds[k + 1]
        rw = day_weights(S, A, i0, i1, WIN[tf])
        for c in CONS:
            raw = np.nan_to_num(rw[c])
            blk = A[i0:i1] * raw[None, :]
            tot = blk.sum(1, keepdims=True)
            Wt[c][i0:i1] = np.where(tot > 0, blk / np.where(tot > 0, tot, 1), 0.0)
    carry = np.where(A, lev * ret - lev * fund, 0.0)
    out = {"ts": ts, "n_active": A.sum(1)}
    for c in CONS:
        pos = Wt[c] * lev
        dpos = np.abs(np.diff(np.vstack([np.zeros((1, N)), pos]), axis=0))
        out[c] = (Wt[c] * carry).sum(1) - (cost * dpos).sum(1)
        out[f"{c}_cost"] = (cost * dpos).sum(1)
        out[f"{c}_wmax"] = Wt[c].max(1)
    out["ew_nowc"] = (Wt["ew"] * S).sum(1)                                    # TRX-style (no weight-change / exit cost)
    wb = Wt["ew"]
    simple = np.where(A, np.expm1(ret) - fund, 0.0)
    out["bask_gross"] = (wb * simple).sum(1)
    dwb = np.abs(np.diff(np.vstack([np.zeros((1, N)), wb]), axis=0))
    out["bask_net"] = out["bask_gross"] - (cost * dwb).sum(1)
    np.savez_compressed(TD.OUT / f"books_{tf}.npz", **out)
    # reconciliation vs the TRX class book (daily, cfg ew, base costs)
    trx = pl.read_parquet(D.OUT / "books" / f"C_{tf}.parquet").filter((pl.col("cfg") == "ew") & (pl.col("var") == "v")).sort("day")
    mine = pl.DataFrame({"day": day, "r": out["ew_nowc"]}).group_by("day").agg(pl.col("r").sum()).sort("day")
    j = mine.join(trx, on="day", how="inner", suffix="_trx")
    diff = (j["r"] - j["r_trx"]).abs()
    rec = {"days": j.height, "max_abs_diff": float(diff.max()), "corr": float(np.corrcoef(j["r"], j["r_trx"])[0, 1])}
    print(json.dumps({"tf": tf, "reconcile_vs_trx": rec}))
    save(f"books_{tf}_meta", {"reconcile_vs_trx": rec, "bars": T, "pairs": N})
    return out


def load_books(tf: str) -> dict:
    z = np.load(TD.OUT / f"books_{tf}.npz")
    return {k: z[k] for k in z.files}


def daily(tf: str) -> pl.DataFrame:
    b = load_books(tf)
    day = b["ts"] // D.DAY
    cols = {k: b[k] for k in (*CONS, "ew_nowc", "bask_gross", "bask_net")}
    f = pl.DataFrame({"day": day, "n": b["n_active"], **cols}).group_by("day").agg(
        pl.col("n").max(), *[pl.col(k).sum() for k in cols]).sort("day")
    f = f.filter(pl.col("n") > 0)
    if tf == "1d":                                 # the last 1d bar has no next open (AS_OF 12-18 21:00): no P&L, dropped
        f = f.filter(pl.col("day") < int(b["ts"].max() // D.DAY))
    return f


# ------------------------------------------------------------------ H-TRB-2


def h2() -> dict:
    btc = TD.btc_daily()
    out = {"tfs": {}}
    alpha_is = {}
    for tf in TFS:
        f = daily(tf).join(btc, on="day", how="inner")
        seg = day_seg(f["day"].to_numpy())
        res = {"days": {s: int((seg == i).sum()) for i, s in enumerate(SEGS)}}
        isd = seg == 0
        y_all = {c: f[c].to_numpy() for c in CONS}
        Xb, Xk = f["btc"].to_numpy(), f["bask_gross"].to_numpy()
        scale = 0.10 / (y_all["ew"][isd].std(ddof=1) * math.sqrt(365))
        res["scale_10pct"] = scale
        regs = {}
        for si, s in enumerate(SEGS):
            m = seg == si
            y = y_all["ew"][m]
            rr = {}
            for name, X in (("btc", Xb[m][:, None]), ("basket", Xk[m][:, None]), ("both", np.column_stack([Xb[m], Xk[m]]))):
                o = K.ols_nw(y, X, LAG_D)
                o["alpha_ann_units"] = o["b"][0] * 365
                o["alpha_ann_pct_10vol"] = o["b"][0] * 365 * scale * 100
                rr[name] = o
            rr["book_sharpe_ann"] = K.sharpe(y) * math.sqrt(365)
            rr["basket_net_sharpe_ann"] = K.sharpe(f["bask_net"].to_numpy()[m]) * math.sqrt(365)
            rr["basket_gross_sharpe_ann"] = K.sharpe(Xk[m]) * math.sqrt(365)
            rr["btc_sharpe_ann"] = K.sharpe(Xb[m]) * math.sqrt(365)
            rr["book_vs_basket"] = K.boot_sharpe_diff(y, f["bask_net"].to_numpy()[m], BLOCK, 2000, SEED + si)
            rr["book_ann_ret_pct_10vol"] = float(y.mean() * 365 * scale * 100)
            regs[s] = rr
        res["regressions"] = regs
        # alpha series with IS betas (joint), every construction
        series = {}
        for c in CONS:
            o = K.ols_nw(y_all[c][isd], np.column_stack([Xb[isd], Xk[isd]]), LAG_D)
            bb = o["b"]
            series[c] = {"betas_is": bb[1:], "alpha": y_all[c] - bb[1] * Xb - bb[2] * Xk}
        res["alpha_series"] = {}
        for c in CONS:
            a = series[c]["alpha"]
            res["alpha_series"][c] = {"betas_is": series[c]["betas_is"],
                                      **{s: {**nw_mean(a[seg == i], LAG_D), "sharpe_ann": K.sharpe(a[seg == i]) * math.sqrt(365)}
                                         for i, s in enumerate(SEGS)}}
            alpha_is[(tf, c)] = a[isd]
        res["_alpha_ew"] = series["ew"]["alpha"]
        res["_seg"] = seg
        res["_alpha_M"] = np.column_stack([series[c]["alpha"][isd] for c in CONS])
        out["tfs"][tf] = res
    # std on the EW alpha series
    from ai_trader.research.trx_stage2 import dsr, pbo_cpcv

    trials = np.array([K.sharpe(v) for v in alpha_is.values()])
    ps = [out["tfs"][tf]["alpha_series"]["ew"][SEGS[0]]["p_gt"] for tf in TFS]
    hp = holm(ps)
    std = {}
    for tf, h in zip(TFS, hp, strict=True):
        r = out["tfs"][tf]
        a_is = alpha_is[(tf, "ew")]
        d = dsr(a_is, trials, DSR_N)
        pb = pbo_cpcv(r["_alpha_M"], groups=10, k=2, embargo=LAG_D)
        is_r, ho_r = r["alpha_series"]["ew"][SEGS[0]], r["alpha_series"]["ew"][SEGS[1]]
        ok = {"is": bool(is_r["mean"] > 0 and h < 0.05), "ho": bool(ho_r["mean"] > 0 and (ho_r["t"] or 0) >= 1),
              "dsr": bool(d["dsr"] >= 0.95), "pbo": bool(pb["pbo"] < 0.5)}
        std[tf] = {"holm_p": h, "dsr": d, "pbo": pb, "pass": ok, "std": all(ok.values()), "is_parts": ok["is"] and ok["dsr"] and ok["pbo"],
                   "ho_one_sided_p": ho_r["p_gt"]}
    for tf in TFS:
        for k in ("_alpha_ew", "_seg", "_alpha_M"):
            out["tfs"][tf].pop(k)
    out["std"] = std
    # verdict
    is_sup = any(std[tf]["is_parts"] for tf in TFS)
    ho_alpha_pos = all(out["tfs"][tf]["regressions"][SEGS[1]]["both"]["b"][0] > 0 for tf in TFS)
    ho_sup = any(std[tf]["std"] and std[tf]["ho_one_sided_p"] < 0.05 for tf in TFS) and ho_alpha_pos
    p_lt = [out["tfs"][tf]["regressions"][SEGS[0]]["both"]["p_lt"][0] for tf in TFS]
    contra_is = all(out["tfs"][tf]["regressions"][SEGS[0]]["both"]["b"][0] < 0 for tf in TFS) and all(x < 0.05 for x in holm(p_lt))
    v_is = "supports" if is_sup else ("contradicts" if contra_is else "inconclusive")
    contra_ho = contra_is and all(out["tfs"][tf]["regressions"][SEGS[1]]["both"]["b"][0] < 0 for tf in TFS)
    v_ho = "supports" if (is_sup and ho_sup) else ("contradicts" if contra_ho else "inconclusive")
    out["verdict"] = {SEGS[0]: v_is, SEGS[1]: v_ho, "ho_alpha_positive_both_tf": ho_alpha_pos, "intercept_holm_p_gt_is": holm(
        [out["tfs"][tf]["regressions"][SEGS[0]]["both"]["p_gt"][0] for tf in TFS])}
    save("h2", out)
    return out


# ------------------------------------------------------------------ H-TRB-3


def h3(reps: int = 2000) -> dict:
    out = {"tfs": {}}
    flat = []
    for tf in TFS:
        b = load_books(tf)
        live = b["n_active"] > 0
        seg = D.segment(b["ts"])[live]
        res = {}
        for si, s in enumerate(SEGS):
            m = seg == si
            rs = {c: {"sharpe_ann": K.sharpe(b[c][live][m]) * math.sqrt(BARS_YR[tf]),
                      "ann_cost_share": float(b[f"{c}_cost"][live][m].sum() / max(abs(b[c][live][m].sum() + b[f"{c}_cost"][live][m].sum()), 1e-12)),
                      "mean_wmax": float(b[f"{c}_wmax"][live][m].mean())} for c in CONS}
            for c in ("iv", "erc", "hrp"):
                bs = K.boot_sharpe_diff(b[c][live][m], b["ew"][live][m], BLOCK, reps, SEED + si)
                bs["diff_ann"] = bs["diff"] * math.sqrt(BARS_YR[tf])
                rs[c]["vs_ew"] = bs
                if si == 0:
                    flat.append((tf, c, bs["p_gt"], bs["p_lt"], bs["diff"]))
            res[s] = rs
        out["tfs"][tf] = res
    hp = holm([x[2] for x in flat])
    sup = []
    for (tf, c, _, _, _), h in zip(flat, hp, strict=True):
        out["tfs"][tf][SEGS[0]][c]["vs_ew"]["holm_p"] = h
        if h < 0.05 and out["tfs"][tf][SEGS[0]][c]["vs_ew"]["diff"] > 0:
            sup.append((tf, c))
    contra = all(x[4] < 0 and x[3] < 0.05 for x in flat)
    v_is = "supports" if sup else ("contradicts" if contra else "inconclusive")
    ho_sup = [(tf, c) for tf, c in sup if out["tfs"][tf][SEGS[1]][c]["vs_ew"]["diff"] > 0 and out["tfs"][tf][SEGS[1]][c]["vs_ew"]["p_gt"] < 0.05]
    ho_sign = [(tf, c) for tf, c in sup if out["tfs"][tf][SEGS[1]][c]["vs_ew"]["diff"] > 0]
    contra_ho = contra and all(out["tfs"][tf][SEGS[1]][c]["vs_ew"]["diff"] < 0 for tf in TFS for c in ("iv", "erc", "hrp"))
    v_ho = "supports" if ho_sup else ("contradicts" if contra_ho else "inconclusive")
    best = max(((tf, c, out["tfs"][tf][SEGS[0]][c]["sharpe_ann"]) for tf in TFS for c in CONS), key=lambda x: x[2])
    out["verdict"] = {SEGS[0]: v_is, SEGS[1]: v_ho, "is_supporting": sup, "registered_sign_reading_ho": "supports" if ho_sign else "inconclusive",
                      "best_is": best[:2]}
    save("h3", out)
    return out


# ------------------------------------------------------------------ H-TRB-4


def streams() -> pl.DataFrame:
    """Daily frame: day, T4, T1 (EW books), LV (XSD LV90), WK (weekend continuation), BTC, basket (4h panel, net)."""
    t4 = daily("4h").select("day", pl.col("ew").alias("T4"), pl.col("bask_net").alias("BASK"))
    t1 = daily("1d").select("day", pl.col("ew").alias("T1"))
    lv = TD.xsd_lv90()
    lv_first = int(lv.filter(pl.col("lv") != 0)["day"].min())
    lv = lv.filter((pl.col("day") >= lv_first) & (pl.col("day") <= XSD_LAST_DAY)).rename({"lv": "LV"})
    wk = TD.weekend_daily()
    d0, d1 = int(wk["day"].min()), int(wk["day"].max())
    wk = pl.DataFrame({"day": np.arange(d0, d1 + 1)}).join(wk.select("day", pl.col("wk").alias("WK")), on="day", how="left").with_columns(pl.col("WK").fill_null(0.0))
    f = t4.join(t1, on="day", how="full", coalesce=True)
    for o in (lv, wk, TD.btc_daily().rename({"btc": "BTC"})):
        f = f.join(o, on="day", how="full", coalesce=True)
    return f.sort("day")


def inv_vol_portfolio(F: np.ndarray, lookback: int = 90, min_hist: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """F: days x K (NaN = stream not defined). Weights from the trailing `lookback` days ending the previous day; a stream
    needs >= min_hist defined days in that window. Returns (portfolio return, weights)."""
    T, Kn = F.shape
    W = np.full((T, Kn), np.nan)
    port = np.full(T, np.nan)
    for t in range(T):
        lo = max(0, t - lookback)
        win = F[lo:t]
        ok = np.isfinite(win).sum(0) >= min_hist
        ok &= np.isfinite(F[t])
        if not ok.any():
            continue
        sd = np.array([np.nanstd(win[:, k], ddof=1) if ok[k] else np.nan for k in range(Kn)])
        ok &= np.nan_to_num(sd) > 0
        if not ok.any():
            continue
        w = np.zeros(Kn)
        w[ok] = 1 / sd[ok]
        w /= w.sum()
        W[t] = w
        port[t] = float(np.nansum(w * np.nan_to_num(F[t])))
    return port, W


def portfolio_eval(f: pl.DataFrame, names: list[str], last_day: int, reps: int = 2000) -> dict:
    F = f.select(names).to_numpy().astype(float)
    days = f["day"].to_numpy()
    port, W = inv_vol_portfolio(F)
    warm = (np.nan_to_num(W) > 0).all(1) & (days <= last_day)            # every stream has a warm (positive) weight
    idx = np.flatnonzero(warm)
    if len(idx) == 0:
        return {"names": names, "days": 0}
    i0 = idx[0]
    m = (np.arange(len(days)) >= i0) & (days <= last_day) & np.isfinite(port) & np.isfinite(F).all(1)
    seg = day_seg(days)
    res = {"names": names, "start_day": int(days[i0]), "end_day": int(days[m].max()), "segments": {}}
    is_m = m & (seg == 0)
    sh_is = {n: K.sharpe(F[is_m, k]) for k, n in enumerate(names)}
    best = max(sh_is, key=sh_is.get) if is_m.any() else names[0]
    kb = names.index(best)
    res["best_single_is"] = best
    for si, s in enumerate(SEGS):
        mm = m & (seg == si)
        if mm.sum() < 20:
            res["segments"][s] = {"days": int(mm.sum())}
            continue
        r = {"days": int(mm.sum()), "portfolio_sharpe_ann": K.sharpe(port[mm]) * math.sqrt(365),
             "single_sharpe_ann": {n: K.sharpe(F[mm, k]) * math.sqrt(365) for k, n in enumerate(names)},
             "mean_weights": {n: float(np.nanmean(W[mm, k])) for k, n in enumerate(names)}}
        bs = K.boot_sharpe_diff(port[mm], F[mm, kb], BLOCK, reps, SEED + 10 + si)
        bs["diff_ann"] = bs["diff"] * math.sqrt(365)
        r["vs_best"] = bs
        res["segments"][s] = r
    return res


def corr_tables(f: pl.DataFrame, names: list[str], m: np.ndarray) -> dict:
    seg = day_seg(f["day"].to_numpy())
    btc = f["BTC"].to_numpy()
    X = f.select(names).to_numpy().astype(float)
    out = {}
    for si, s in enumerate(SEGS):
        mm = m & (seg == si) & np.isfinite(X).all(1)
        if mm.sum() < 20:
            continue
        C, lo, hi = K.boot_corr_ci(X[mm], BLOCK, 1000, SEED + 20 + si)
        out[s] = {"days": int(mm.sum()), "corr": C, "lo90": lo, "hi90": hi}
        q = np.quantile(btc[mm], 0.10)
        st = mm & (btc <= q)
        Cs, los, his = K.boot_corr_ci(X[st], 5, 1000, SEED + 30 + si)
        out[f"{s}_btc_stress"] = {"days": int(st.sum()), "btc_q10": float(q), "corr": Cs, "lo90": los, "hi90": his}
        sun = mm & (((f["day"].to_numpy() + 3) % 7) == 6)               # 1970-01-01 was a Thursday (weekday 3): (day + 3) % 7 == 6 -> Sunday
        if sun.sum() >= 15:
            out[f"{s}_sundays"] = {"days": int(sun.sum()), "corr": np.corrcoef(X[sun], rowvar=False)}
    return out


def h4(reps: int = 2000) -> dict:
    f = streams()
    days = f["day"].to_numpy()
    main = ["T4", "T1", "LV", "WK"]
    out = {"names": main, "volx": "not available (no VOLX stream exists; draft only)",
           "dcx_paper": "dcx_paper_v1: 3 closed trades (2026-12-19 .. 12-20), outside every window; descriptive only"}
    out["main"] = portfolio_eval(f, main, XSD_LAST_DAY, reps)
    out["three"] = portfolio_eval(f, ["T4", "T1", "LV"], XSD_LAST_DAY, reps)
    out["two"] = portfolio_eval(f, ["T4", "T1"], int(days.max()), reps)
    out["trend_wk"] = portfolio_eval(f, ["T4", "T1", "WK"], int(days.max()), reps)
    cn = [*main, "BTC", "BASK"]
    m = (days >= out["main"]["start_day"]) & (days <= out["main"]["end_day"])
    out["corr_main_window"] = {"names": cn, **corr_tables(f, cn, m)}
    m3 = (days >= out["three"]["start_day"]) & (days <= out["three"]["end_day"])
    out["corr_three_window"] = {"names": ["T4", "T1", "LV", "BTC", "BASK"], **corr_tables(f, ["T4", "T1", "LV", "BTC", "BASK"], m3)}
    seg_r = out["main"]["segments"]
    is_r, ho_r = seg_r.get(SEGS[0], {}), seg_r.get(SEGS[1], {})
    is_sup = "vs_best" in is_r and is_r["vs_best"]["p_gt"] < 0.05
    is_con = "vs_best" in is_r and is_r["vs_best"]["p_lt"] < 0.05
    ho_sign = "vs_best" in ho_r and ho_r["vs_best"]["diff"] > 0
    ho_test = "vs_best" in ho_r and ho_r["vs_best"]["p_gt"] < 0.05
    v_is = "supports" if is_sup else ("contradicts" if is_con else "inconclusive")
    ho_con = is_con and "vs_best" in ho_r and ho_r["vs_best"]["diff"] < 0
    v_ho = "supports" if (is_sup and ho_sign and ho_test) else ("contradicts" if ho_con else "inconclusive")
    out["verdict"] = {SEGS[0]: v_is, SEGS[1]: v_ho, "registered_sign_reading_ho": "supports" if (is_sup and ho_sign) else "inconclusive"}
    save("h4", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["h1", "books", "h2", "h3", "h4"])
    ap.add_argument("tf", nargs="?")
    ap.add_argument("--reps", type=int, default=None)
    a = ap.parse_args()
    if a.cmd == "h1":
        r = h1(a.tf, a.reps or 500)
        print(json.dumps({s: {k: v for k, v in r["segments"][s].items() if k not in ("enb_windows", "eras")} for s in SEGS}, default=float)[:3000])
    elif a.cmd == "books":
        books(a.tf)
    elif a.cmd == "h2":
        print(json.dumps(_f(h2()["verdict"])))
    elif a.cmd == "h3":
        print(json.dumps(_f(h3(a.reps or 2000)["verdict"])))
    else:
        print(json.dumps(_f(h4(a.reps or 2000)["verdict"])))


if __name__ == "__main__":
    main()
