"""ACFR part 3a (H-ACFR-8): regime-dependent rough-kernel log-RV predictors vs log-HAR, single-H RFSV and the RVX ridge.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.acfr.p3vol fit [SYM ...]   -> p3/{SYM}.npz
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.acfr.p3vol eval            -> res/p3vol.json

Grid: RELX-R2b hourly panel (Bybit hourly rv = the RVX target series); row i = hour [ts_i, ts_i + 1h), origin = ts_i + 1h,
target Y = sum_{j=1..h} rv_{i+j}. x = log rv - expanding hour-of-week profile (weekly update, strictly earlier weeks); the
target is divided by the seasonal sum under the profile of the origin's week (point in time) and every model forecasts
log Y_ds; F = exp(pred + c) x seasonal sum with c = log mean(Y_ds / exp(pred)) on the training rows (per regime for the
c_g variants). Monthly expanding walk-forward: training rows have label-end month < forecast month (RVX scheme); first
forecast month >= 365 days after the symbol's first valid rv. Per-symbol fits (as RFSV2 / RVX M0).
Models: HAR_log, RFSV (GJR kernel, single H from the training structure function D = 1..48), RFSV_reg (OLS on the
kernel predictor, H by training SSE on HGRID), and per regime family f in {g2 (primary), g3, g7}: V1_f (H_g, single c),
V2_f (H_g, c_g), V3_f (single H, c_g), V4_f (regime-interacted RFSV_reg, H_g by SSE), V5_f (regime-interacted log-HAR).
Rows whose regime label is missing use the regime-free counterpart (RFSV / RFSV_reg / HAR_log).
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time

import numpy as np

from ai_trader.research.acfr import data as D
from ai_trader.research.acfr import stats as S

OUT = D.OUT / "p3"
RES = D.OUT / "res"
HOUR = 3_600_000
HORIZONS = (1, 4, 24)
H168_SYMS = ("BTCUSDT", "ETHUSDT")
HAR_W = {1: (1, 4, 24, 168), 4: (4, 24, 168), 24: (24, 168, 720), 168: (168, 720, 2160)}
HGRID = (0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
DS_H = np.arange(1, 49)
L_KERNEL = 500
FAMS = ("g2", "g3", "g7")
NVAL = {"g2": 3, "g3": 2, "g7": 2}
MIN_HIST_MS = 365 * 86_400_000
BASE = ("HAR_log", "RFSV", "RFSV_reg")
VAR = ("V1", "V2", "V3", "V4", "V5")


def model_names() -> list[str]:
    return list(BASE) + [f"{v}_{f}" for f in FAMS for v in VAR]


def gjr_wbar(H: float, h: int) -> np.ndarray:
    k = np.arange(L_KERNEL) + 0.5
    w = np.zeros(L_KERNEL)
    for Dd in range(1, h + 1):
        wd = Dd ** (H + 0.5) / ((k + Dd) * k ** (H + 0.5))
        w += wd / wd.sum()
    return w / h


def kernel_info(x: np.ndarray, w: np.ndarray, min_mass: float = 0.8) -> np.ndarray:
    """out[i] = sum_k w_k x[i-k] / sum_k w_k 1{finite}: information up to and including row i."""
    from scipy.signal import fftconvolve

    T = len(x)
    fin = np.isfinite(x)
    num = fftconvolve(np.where(fin, x, 0.0), w)[:T]
    den = fftconvolve(fin.astype(float), w)[:T]
    with np.errstate(invalid="ignore", divide="ignore"):
        v = num / den
    return np.where(den > min_mass, v, np.nan)


def back_mean(u: np.ndarray, w: int, min_cov: float = 0.8) -> np.ndarray:
    fin = np.isfinite(u)
    c = np.r_[0.0, np.cumsum(np.where(fin, u, 0.0))]
    cn = np.r_[0, np.cumsum(fin)]
    i = np.arange(len(u))
    lo = i + 1 - w
    out = np.full(len(u), np.nan)
    m = lo >= 0
    cov = cn[i[m] + 1] - cn[lo[m]]
    out[m] = np.where(cov >= min_cov * w, (c[i[m] + 1] - c[lo[m]]) / np.maximum(cov, 1), np.nan)
    return out


def month_of(ms: np.ndarray) -> np.ndarray:
    return np.asarray(ms, np.int64).astype("datetime64[ms]").astype("datetime64[M]").astype(np.int64)


def month_start(m: int) -> int:
    return int(np.datetime64(int(m), "M").astype("datetime64[ms]").astype(np.int64))


def load_sym(sym: str) -> dict:
    from ai_trader.research.relx_r2b_hourly import h1

    g = h1(["ts", "rv"], sym=sym).sort("ts")
    ts = g["ts"].to_numpy().astype(np.int64)
    t0 = int(ts[0])
    n = int((ts[-1] - t0) // HOUR + 1)
    rv = np.full(n, np.nan)
    rv[(ts - t0) // HOUR] = g["rv"].to_numpy().astype(float)
    rv = np.where(rv > 0, rv, np.nan)
    tsf = t0 + np.arange(n, dtype=np.int64) * HOUR
    # regime labels at the origin (= open of hour i+1) from the ACFR 1h bars
    b = D.load(sym, "1h", ("ts", "g2", "g3", "g7"))
    lab = {}
    for f in FAMS:
        a = np.full(n, -1, np.int8)
        j = np.searchsorted(b["ts"], tsf + HOUR)
        ok = (j < len(b["ts"])) & (b["ts"][np.minimum(j, len(b["ts"]) - 1)] == tsf + HOUR)
        a[ok] = b[f][j[ok]]
        lab[f] = a
    return {"ts": tsf, "rv": rv, **lab}


def struct_by_month(x: np.ndarray, ts: np.ndarray, labs: dict) -> dict:
    """Per label-end month sums / counts of (x_{t+D} - x_t)^2, D = 1..48, overall and per regime of the origin."""
    mo_end = month_of(ts)
    m0 = int(mo_end.min())
    nm = int(mo_end.max()) - m0 + 2
    out = {"all": (np.zeros((nm, len(DS_H))), np.zeros((nm, len(DS_H))))}
    for f in FAMS:
        for v in range(NVAL[f]):
            out[f"{f}:{v}"] = (np.zeros((nm, len(DS_H))), np.zeros((nm, len(DS_H))))
    T = len(x)
    for i, Dd in enumerate(DS_H):
        inc = (x[Dd:] - x[:-Dd]) ** 2
        ok = np.isfinite(inc)
        me = mo_end[Dd:] - m0
        Sv, Nv = out["all"]
        Sv[:, i] += np.bincount(me[ok], inc[ok], minlength=nm)[:nm]
        Nv[:, i] += np.bincount(me[ok], minlength=nm)[:nm]
        for f in FAMS:
            lo = labs[f][: T - Dd]
            for v in range(NVAL[f]):
                m = ok & (lo == v)
                Sv, Nv = out[f"{f}:{v}"]
                Sv[:, i] += np.bincount(me[m], inc[m], minlength=nm)[:nm]
                Nv[:, i] += np.bincount(me[m], minlength=nm)[:nm]
    for k in out:
        Sv, Nv = out[k]
        out[k] = (np.cumsum(Sv, 0), np.cumsum(Nv, 0))               # row j = months m0 .. m0+j inclusive
    out["m0"] = m0
    return out


def H_train(sm: dict, key: str, m: int) -> float:
    j = m - sm["m0"] - 1                                            # label-end months < m
    if j < 0:
        return float("nan")
    Sv, Nv = sm[key]
    s, n = Sv[j], Nv[j]
    if n.min() < 200:
        return float("nan")
    return S.slope_H(s / n, DS_H, 2.0)


def ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(X, y, rcond=None)[0]


def fit_sym(sym: str) -> None:
    t0 = time.time()
    a = load_sym(sym)
    ts, rv = a["ts"], a["rv"]
    T = len(ts)
    with np.errstate(divide="ignore"):
        lrv = np.log(rv)
    P, w0 = D.weekly_profile(ts, lrv, shape=True)
    s_i = D.profile_at(P, w0, ts)
    x = lrv - s_i
    u = np.exp(x)
    labs = {f: a[f] for f in FAMS}
    sm = struct_by_month(x, ts, labs)
    fin = np.flatnonzero(np.isfinite(rv))
    first_ms = int(ts[fin[0]])
    origin = ts + HOUR
    mo = month_of(origin)
    wk_o = D.week_index(origin) - w0
    hs = HORIZONS + ((168,) if sym in H168_SYMS else ())
    res = {"origin": origin}
    for f in FAMS:
        res[f] = labs[f]
    kcache: dict = {}

    def kp(H: float, h: int) -> np.ndarray:
        key = (round(float(H), 2), h)
        if key not in kcache:
            kcache[key] = kernel_info(x, gjr_wbar(key[0], h))
        return kcache[key]

    for h in hs:
        kcache.clear()
        # target and seasonal sum (origin-week profile)
        Y = np.zeros(T)
        Ss = np.zeros(T)
        okY = np.ones(T, bool)
        for j in range(1, h + 1):
            r = np.r_[rv[j:], np.full(j, np.nan)]
            okY &= np.isfinite(r)
            Y += np.where(np.isfinite(r), r, 0.0)
            how = D.hour_of_week(ts + j * HOUR)
            wi = np.clip(wk_o, 0, len(P) - 1)
            Ss += np.exp(np.nan_to_num(P[wi, how], nan=0.0))
        okY &= (wk_o >= 0) & (wk_o < len(P)) & np.isfinite(P[np.clip(wk_o, 0, len(P) - 1), 0])
        Y = np.where(okY, Y, np.nan)
        Yds = Y / Ss
        with np.errstate(divide="ignore", invalid="ignore"):
            ly = np.log(Yds)
            Xh = np.column_stack([np.ones(T)] + [np.log(back_mean(u, w)) for w in HAR_W[h]])
        bucket = month_of(origin + h * HOUR)
        base_ok = np.isfinite(ly) & np.isfinite(Xh).all(1)
        fm_first = month_of(np.array([first_ms + MIN_HIST_MS]))[0] + 1
        months = np.unique(mo[(mo >= fm_first)])
        preds = {nm: np.full(T, np.nan) for nm in model_names()}
        Hlog = []
        for m in months:
            te = np.flatnonzero(mo == m)
            tr_m = (bucket < m) & base_ok
            if tr_m.sum() < 2000:
                continue
            tr = np.flatnonzero(tr_m)

            def cfit(pred, rows):
                rr = rows[np.isfinite(pred[rows])]
                return math.log(np.mean(Yds[rr] / np.exp(pred[rr]))) if len(rr) > 50 else 0.0

            # HAR_log
            b = ols(Xh[tr], ly[tr])
            ph = Xh @ b
            preds["HAR_log"][te] = ph[te] + cfit(ph, tr)
            # RFSV single H
            H1 = H_train(sm, "all", int(m))
            if not np.isfinite(H1):
                continue
            k1 = kp(H1, h)
            c1 = cfit(k1, tr)
            preds["RFSV"][te] = k1[te] + c1
            # RFSV_reg (H by training SSE)
            best = None
            for Hg in HGRID:
                kk = kp(Hg, h)
                rr = tr[np.isfinite(kk[tr])]
                Xk = np.column_stack([np.ones(len(rr)), kk[rr]])
                bk = ols(Xk, ly[rr])
                sse = float(np.sum((ly[rr] - Xk @ bk) ** 2))
                if best is None or sse < best[0]:
                    best = (sse, Hg, bk)
            pr = best[2][0] + best[2][1] * kp(best[1], h)
            preds["RFSV_reg"][te] = pr[te] + cfit(pr, tr)
            hrec = {"m": int(m), "H": H1, "H_reg": best[1]}
            for f in FAMS:
                lab = labs[f]
                Hg = {v: H_train(sm, f"{f}:{v}", int(m)) for v in range(NVAL[f])}
                hrec[f] = Hg
                # V1 / V2 / V3
                pv = k1.copy()
                for v in range(NVAL[f]):
                    if np.isfinite(Hg[v]):
                        sel = lab == v
                        pv[sel] = kp(Hg[v], h)[sel]
                c_single = cfit(pv, tr)
                v1 = pv + c_single
                v2 = pv + c_single                                       # regimes with < 500 training rows
                v3 = k1 + c1
                for v in range(NVAL[f]):
                    rv_ = tr[lab[tr] == v]
                    sel = lab == v
                    if len(rv_) > 500:
                        v2 = np.where(sel, pv + cfit(pv, rv_), v2)
                        v3 = np.where(sel, k1 + cfit(k1, rv_), v3)
                na = lab < 0
                v1 = np.where(na, k1 + c1, v1)
                v2 = np.where(na, k1 + c1, v2)
                v3 = np.where(na, k1 + c1, v3)
                preds[f"V1_{f}"][te] = v1[te]
                preds[f"V2_{f}"][te] = v2[te]
                preds[f"V3_{f}"][te] = v3[te]
                # V4 regime-interacted RFSV_reg / V5 regime-interacted HAR
                v4 = pr + cfit(pr, tr)
                v5 = ph + cfit(ph, tr)
                for v in range(NVAL[f]):
                    rv_ = tr[lab[tr] == v]
                    sel = lab == v
                    if len(rv_) < 1000:
                        continue
                    bb = None
                    for Hq in HGRID:
                        kk = kp(Hq, h)
                        rr = rv_[np.isfinite(kk[rv_])]
                        Xk = np.column_stack([np.ones(len(rr)), kk[rr]])
                        bk = ols(Xk, ly[rr])
                        sse = float(np.sum((ly[rr] - Xk @ bk) ** 2))
                        if bb is None or sse < bb[0]:
                            bb = (sse, Hq, bk)
                    p4 = bb[2][0] + bb[2][1] * kp(bb[1], h)
                    v4 = np.where(sel, p4 + cfit(p4, rv_), v4)
                    b5 = ols(Xh[rv_], ly[rv_])
                    p5 = Xh @ b5
                    v5 = np.where(sel, p5 + cfit(p5, rv_), v5)
                preds[f"V4_{f}"][te] = v4[te]
                preds[f"V5_{f}"][te] = v5[te]
            Hlog.append(hrec)
        lss = np.log(Ss)
        res[f"h{h}_ly"] = np.log(Y).astype(np.float32)
        for nm, p in preds.items():
            res[f"h{h}_{nm}"] = (p + lss).astype(np.float32)               # log forecast of Y (level)
        res[f"h{h}_Hlog"] = np.array(json.dumps(Hlog, default=float))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{sym}.npz", **res)
    print(f"{sym} fitted {time.time() - t0:.0f}s, {len(kcache)} kernels", flush=True)


# ------------------------------------------------------------------ evaluation


def qlike_log(ly: np.ndarray, lf: np.ndarray) -> np.ndarray:
    d = ly - lf
    return np.exp(d) - d - 1


def dm_hln(d: np.ndarray, h: int) -> dict:
    from scipy import stats as st

    d = d[np.isfinite(d)]
    n = len(d)
    if n < 30:
        return {"n": n}
    lag = max(h, S.nw_auto(n))
    e = d - d.mean()
    v = S.nw_cov(e[:, None], lag)[0, 0] / n
    t = d.mean() / math.sqrt(max(v / n, 1e-300))
    hln = math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    t *= hln
    return {"n": n, "mean": float(d.mean()), "t": float(t), "p_lt0": float(st.t.cdf(t, n - 1)), "p_gt0": float(st.t.sf(t, n - 1))}


def evaluate() -> dict:
    """Memory-light: per symbol, rows where every ACFR model is finite are scored and summed onto a global hourly
    origin grid (per-origin mean over symbols = the DM unit, as RFSV2 / RVX)."""
    import pyarrow.parquet as pq

    names = model_names()
    out = {}
    syms = [s for s in D.A20 if (OUT / f"{s}.npz").exists()]
    T0 = D.T0_MS
    NG = int((1798761600000 - T0) // HOUR)                              # grid to 2027-01-01
    rvx_m = ("V2_g2", "HAR_log", "RFSV", "RVX_M0", "RVX_M2")
    for h in HORIZONS + (168,):
        Lq = np.zeros((len(names), NG))
        Lm = np.zeros((len(names), NG))
        C = np.zeros(NG)
        Rq = np.zeros((len(rvx_m), NG))
        RC = np.zeros(NG)
        g2s = {v: {nm: [0.0, 0] for nm in ("HAR_log", "RFSV", "V2_g2", "V3_g2")} for v in (0, 1, 2)}
        tmax = 0.0
        any_ = False
        for s in syms:
            z = np.load(OUT / f"{s}.npz", allow_pickle=False)
            if f"h{h}_ly" not in z.files:
                z.close()
                continue
            any_ = True
            org = z["origin"]
            ly = z[f"h{h}_ly"].astype(float)
            F = np.vstack([z[f"h{h}_{nm}"].astype(float) for nm in names])
            g2 = z["g2"]
            z.close()
            ok = np.isfinite(ly) & np.isfinite(F).all(0)
            gi = ((org - T0) // HOUR).astype(np.int64)
            ok &= (gi >= 0) & (gi < NG)
            gi, lyo, Fo, g2o = gi[ok], ly[ok], F[:, ok], g2[ok]
            q = qlike_log(lyo[None, :], Fo)
            m = (lyo[None, :] - Fo) ** 2
            for i in range(len(names)):
                Lq[i] += np.bincount(gi, q[i], minlength=NG)
                Lm[i] += np.bincount(gi, m[i], minlength=NG)
            C += np.bincount(gi, minlength=NG)
            for v in (0, 1, 2):
                mv = g2o == v
                for nm in g2s[v]:
                    g2s[v][nm][0] += float(q[names.index(nm), mv].sum())
                    g2s[v][nm][1] += int(mv.sum())
            if h in HORIZONS:
                t = pq.read_table(D.ROOT / "data" / "research" / "rvx" / f"pred_{h}.parquet",
                                  columns=["origin", "y", "m_M0", "s2_M0", "m_M2", "s2_M2"], filters=[("sym", "=", s)])
                ro = t.column("origin").to_numpy().astype(np.int64)
                ry = t.column("y").to_numpy().astype(float)
                f0 = t.column("m_M0").to_numpy().astype(float) + t.column("s2_M0").to_numpy().astype(float) / 2
                f2 = t.column("m_M2").to_numpy().astype(float) + t.column("s2_M2").to_numpy().astype(float) / 2
                del t
                oo = org[ok]
                j = np.searchsorted(ro, oo)
                hit = (j < len(ro)) & (ro[np.minimum(j, len(ro) - 1)] == oo)
                jj = j[hit]
                fin = np.isfinite(f0[jj]) & np.isfinite(f2[jj])
                sel = np.flatnonzero(hit)[fin]
                jj = jj[fin]
                if len(sel):
                    tmax = max(tmax, float(np.nanmax(np.abs(ry[jj] - lyo[sel]))))
                    cols = [Fo[names.index("V2_g2"), sel], Fo[names.index("HAR_log"), sel], Fo[names.index("RFSV"), sel], f0[jj], f2[jj]]
                    for i, fc in enumerate(cols):
                        Rq[i] += np.bincount(gi[sel], qlike_log(lyo[sel], fc), minlength=NG)
                    RC += np.bincount(gi[sel], minlength=NG)
        if not any_:
            continue
        seg_is = (T0 + np.arange(NG) * HOUR) < D.CUTOFF_MS
        res_h = {}
        for sg, sm in (("llm_in_sample", seg_is), ("clean_holdout", ~seg_is)):
            u = sm & (C > 0)
            if u.sum() == 0:
                continue
            Lo = {nm: Lq[i, u] / C[u] for i, nm in enumerate(names)}
            Mo = {nm: Lm[i, u] / C[u] for i, nm in enumerate(names)}
            r = {"n_rows": float(C[u].sum()), "n_origins": int(u.sum()),
                 "qlike": {nm: float(Lq[i, u].sum() / C[u].sum()) for i, nm in enumerate(names)},
                 "mse_log": {nm: float(Lm[i, u].sum() / C[u].sum()) for i, nm in enumerate(names)}, "dm": {}}
            pairs = [("V2_g2", "HAR_log"), ("V2_g2", "RFSV"), ("V1_g2", "HAR_log"), ("V3_g2", "HAR_log"),
                     ("V2_g2", "V3_g2"), ("V2_g2", "V5_g2"), ("V4_g2", "HAR_log"), ("V5_g2", "HAR_log"), ("RFSV", "HAR_log"),
                     ("RFSV_reg", "HAR_log"), ("V1_g2", "RFSV"), ("V2_g3", "HAR_log"), ("V2_g3", "RFSV"),
                     ("V2_g7", "HAR_log"), ("V2_g7", "RFSV"), ("V2_g2", "V4_g2"), ("V1_g3", "RFSV"), ("V1_g7", "RFSV")]
            for a_, b_ in pairs:
                r["dm"][f"q:{a_}-{b_}"] = dm_hln(Lo[a_] - Lo[b_], h)
                r["dm"][f"m:{a_}-{b_}"] = dm_hln(Mo[a_] - Mo[b_], h)
            ur = sm & (RC > 0)
            if h in HORIZONS and ur.sum() > 100:
                Lc = {nm: Rq[i, ur] / RC[ur] for i, nm in enumerate(rvx_m)}
                r["rvx_target_check_maxabs"] = tmax
                r["rvx_common"] = {"n_rows": float(RC[ur].sum()), "qlike": {nm: float(Rq[i, ur].sum() / RC[ur].sum()) for i, nm in enumerate(rvx_m)},
                                   "dm": {f"q:V2_g2-{k}": dm_hln(Lc["V2_g2"] - Lc[k], h) for k in ("RVX_M0", "RVX_M2", "HAR_log")}}
                r["rvx_common"]["dm"]["q:HAR_log-RVX_M2"] = dm_hln(Lc["HAR_log"] - Lc["RVX_M2"], h)
                r["rvx_common"]["dm"]["q:HAR_log-RVX_M0"] = dm_hln(Lc["HAR_log"] - Lc["RVX_M0"], h)
            try:
                from arch.bootstrap import MCS

                nmm = ["HAR_log", "RFSV", "RFSV_reg", "V1_g2", "V2_g2", "V3_g2", "V4_g2", "V5_g2"]
                mc = MCS(np.column_stack([Lo[k] for k in nmm]), size=0.10, reps=499, block_size=max(5, h), method="R", seed=20261222)
                mc.compute()
                r["mcs"] = {"included": [nmm[i] for i in mc.included],
                            "pvalues": {nmm[int(i)]: float(p) for i, p in zip(mc.pvalues.index, mc.pvalues.iloc[:, 0])}}
            except Exception as e:
                r["mcs"] = {"error": str(e)}
            res_h[sg] = r
        res_h["by_g2_all_segments"] = {str(v): {nm: (a_ / n_ if n_ else None) for nm, (a_, n_) in d.items()} for v, d in g2s.items()}
        out[str(h)] = res_h
        del Lq, Lm
        gc.collect()
    hl = {}
    for s in syms:
        z = np.load(OUT / f"{s}.npz", allow_pickle=False)
        hl[s] = json.loads(str(z["h1_Hlog"]))[-1] if "h1_Hlog" in z.files and len(json.loads(str(z["h1_Hlog"]))) else None
        z.close()
    out["H_last_fit_h1"] = hl
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "p3vol.json").write_text(json.dumps(out, default=float), encoding="utf-8")
    return out


def main(argv=None) -> int:
    a = argv if argv is not None else sys.argv[1:]
    if a and a[0] == "fit":
        for s in (a[1:] or D.A20):
            if (OUT / f"{s}.npz").exists():
                print("skip", s, flush=True)
                continue
            fit_sym(s)
            gc.collect()
        return 0
    if a and a[0] == "eval":
        evaluate()
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main())
