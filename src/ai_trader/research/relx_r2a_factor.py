"""RELX-R2a statistical factors: H-RELX-6 (PCA structure / stability), H-RELX-7 (Avellaneda-Lee s-score), H-RELX-8
(residual momentum 7-30 d), H-RELX-21 (leverage factor = PC1 of dlogOI). Registered c2fbbe6.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.relx_r2a_factor h6 | h7 | h8 | h21
"""

from __future__ import annotations

import argparse
import math

import numpy as np
from scipy import stats

from ai_trader.research import relx_r2a_data as R
from ai_trader.research import relx_r2a_stats as S
from ai_trader.research.relx_r2a_acf import save

T0 = R.START_MS
FIT_END = 1751328000000


def wide(tf: str, oi: bool = False, fund: bool = False) -> dict:
    """Wide matrices on the tf grid from 2021-01-01: r, z (= r / sig_t-1), member [, dlogOI, funding]."""
    step = R.TF_MS[tf]
    T = int((R.AS_OF_MS - T0) // step)
    names, rr, zz, mm, oo, ff, cl = [], [], [], [], [], [], []
    for s, g in R.iter_syms(tf, ["sym", "ts", "r", "sig", "member", "close"]):
        ts = g["ts"].to_numpy().astype(np.int64)
        keep = (ts >= T0) & (ts < T0 + T * step)
        if keep.sum() < 100:
            continue
        i = (ts[keep] - T0) // step
        r = np.full(T, np.nan, np.float32)
        r[i] = g["r"].to_numpy()[keep]
        sg = np.full(T, np.nan, np.float32)
        sg[i] = g["sig"].to_numpy()[keep]
        z = r / np.r_[np.nan, sg[:-1]]
        m = np.zeros(T, bool)
        m[i] = g["member"].to_numpy()[keep]
        c = np.full(T, np.nan)
        c[i] = g["close"].to_numpy()[keep]
        names.append(s)
        rr.append(r)
        zz.append(z.astype(np.float32))
        mm.append(m)
        cl.append(c)
        cts = T0 + (np.arange(T) + 1) * step
        if oi:
            oo.append(R.oi_features(s, cts)["dloi"].astype(np.float32))
        if fund:
            kn, v = R.funding_series(s)
            ff.append(R.asof(kn, v, cts).astype(np.float32) if len(kn) else np.full(T, np.nan, np.float32))
    out = {"names": np.array(names), "T": T, "step": step, "r": np.column_stack(rr), "z": np.column_stack(zz), "mem": np.column_stack(mm),
           "close": np.column_stack(cl)}
    if oi:
        out["dloi"] = np.column_stack(oo)
    if fund:
        out["fund"] = np.column_stack(ff)
    return out


def month_starts(step: int, T: int, first_ms: int) -> list[int]:
    from datetime import UTC, datetime

    out = []
    y, mo = 2021, 7
    while True:
        ms = int(datetime(y, mo, 1, tzinfo=UTC).timestamp() * 1000)
        if ms >= T0 + T * step:
            break
        if ms >= first_ms:
            out.append(ms)
        mo += 1
        if mo == 13:
            y, mo = y + 1, 1
    return out


def pca_window(Z: np.ndarray, mem: np.ndarray, min_cov: float = 0.9):
    """Columns with member and finite z on >= min_cov of rows; missing z = 0; correlation PCA."""
    ok = (mem & np.isfinite(Z)).mean(0) >= min_cov
    X = np.where(np.isfinite(Z[:, ok]), Z[:, ok], 0.0).astype(float)
    X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    C = np.cov(X.T)
    ev, vec = np.linalg.eigh(C)
    return ok, X, ev[::-1], vec[:, ::-1]


# ------------------------------------------------------------------ H-RELX-6


def h6() -> dict:
    out = {"id": "H-RELX-6", "cells": [], "tables": {}}
    rng = np.random.default_rng(20261221)
    for tf in ("1h", "1d"):
        Wd = wide(tf)
        step = Wd["step"]
        per = 180 * R.DAY // step
        rows = []
        prev = None
        for ms in month_starts(step, Wd["T"], T0 + 180 * R.DAY):
            e = (ms - T0) // step
            ok, X, ev, vec = pca_window(Wd["z"][e - per:e], Wd["mem"][e - per:e])
            N = ok.sum()
            if N < 8:
                continue
            k_on = S.onatski(ev, 8)
            pc1 = X @ vec[:, 0]
            ew = X.mean(1)
            c1 = abs(np.corrcoef(pc1, ew)[0, 1])
            mp = int((ev > S.mp_edge(X.shape[0], N, 1.0)).sum())
            idx = np.flatnonzero(ok)
            tc = {}
            if prev is not None:
                common = np.intersect1d(idx, prev[0])
                if len(common) >= 5:
                    a = np.searchsorted(idx, common)
                    b = np.searchsorted(prev[0], common)
                    for j in (1, 2):
                        tc[j] = S.tucker(vec[a, j], prev[1][b, j])
            rows.append({"month": ms, "seg": int(ms >= R.CUTOFF_MS), "N": int(N), "onatski": k_on, "pc1_ew_corr": float(c1), "mp_count": mp,
                         "pc1_share": float(ev[0] / ev.sum()), "pc2_share": float(ev[1] / ev.sum()), "pc3_share": float(ev[2] / ev.sum()),
                         "tucker2": tc.get(1), "tucker3": tc.get(2)})
            prev = (idx, vec)
        out["tables"][tf] = rows
        for segn, sg in (("IS", 0), ("HO", 1)):
            rs = [r_ for r_ in rows if r_["seg"] == sg]
            t2 = np.array([r_["tucker2"] for r_ in rs if r_["tucker2"] is not None])
            t3 = np.array([r_["tucker3"] for r_ in rs if r_["tucker3"] is not None])
            on = np.array([r_["onatski"] for r_ in rs])
            c1 = np.array([r_["pc1_ew_corr"] for r_ in rs])
            sh2, sh3 = float(np.mean(t2 > 0.8)) if len(t2) else np.nan, float(np.mean(t3 > 0.8)) if len(t3) else np.nan
            bs2, bs3 = [], []
            for _ in range(999):
                if len(t2):
                    bs2.append(np.mean(rng.choice(t2, len(t2)) > 0.8))
                if len(t3):
                    bs3.append(np.mean(rng.choice(t3, len(t3)) > 0.8))
            crit = {"onatski_median": float(np.median(on)) if len(on) else np.nan, "onatski_in_2_4": bool(len(on) and 2 <= np.median(on) <= 4),
                    "pc1_ew_median": float(np.median(c1)) if len(c1) else np.nan, "pc1_ew_ok": bool(len(c1) and np.median(c1) > 0.95),
                    "tucker2_share": sh2, "tucker3_share": sh3,
                    "tucker2_ci": [float(np.percentile(bs2, 2.5)), float(np.percentile(bs2, 97.5))] if bs2 else None,
                    "tucker3_ci": [float(np.percentile(bs3, 2.5)), float(np.percentile(bs3, 97.5))] if bs3 else None,
                    "tucker_ok": bool(sh2 >= 0.7 and sh3 >= 0.7), "contra": bool((sh2 < 0.4) or (sh3 < 0.4)), "months": len(rs),
                    "mp_median": float(np.median([r_["mp_count"] for r_ in rs])) if rs else np.nan,
                    "onatski_dist": {int(k): int((on == k).sum()) for k in np.unique(on)} if len(on) else {}}
            crit["all_ok"] = bool(crit["onatski_in_2_4"] and crit["pc1_ew_ok"] and crit["tucker_ok"])
            out.setdefault("criteria", {})[f"{tf}_{segn}"] = crit
        del Wd
    out["cells"].append({"cell": "criteria", "claim": True, "rule": "criteria"})
    save("H-RELX-6", out)
    return out


# ------------------------------------------------------------------ H-RELX-7


def rank01(x: np.ndarray) -> np.ndarray:
    r = stats.rankdata(x)
    return (r - 0.5) / len(x) - 0.5


def h7() -> dict:
    Wd = wide("1h")
    r, z, mem, names = Wd["r"].astype(float), Wd["z"], Wd["mem"], Wd["names"]
    T, N = r.shape
    bi = int(np.flatnonzero(names == "BTCUSDT")[0])
    win = 60 * 24
    rows = {4: [], 24: []}
    ic_rows = {4: [], 24: []}
    for t in range(win, T - 24, 4):
        Zw = z[t - win:t]
        Mw = mem[t - win:t]
        ok = ((Mw & np.isfinite(Zw)).mean(0) >= 0.9) & mem[t - 1] & np.isfinite(r[t - 60:t]).all(0)
        if ok.sum() < 10:
            continue
        idx = np.flatnonzero(ok)
        X = np.where(np.isfinite(Zw[:, idx]), Zw[:, idx], 0.0).astype(float)
        mu, sd = X.mean(0), X.std(0)
        sd = np.where(sd > 0, sd, 1)
        C = np.cov(((X - mu) / sd).T)
        ev, vec = np.linalg.eigh(C)
        V = vec[:, ::-1][:, :3]

        def fac(zrows):
            Zr = np.where(np.isfinite(zrows), zrows, 0.0)
            return ((Zr - mu) / sd) @ V

        F60 = fac(z[t - 60:t][:, idx])
        Y = r[t - 60:t][:, idx]
        Xf = np.column_stack([np.ones(60), F60])
        B = np.linalg.lstsq(Xf, Y, rcond=None)[0]
        E = Y - Xf @ B
        Xc = np.cumsum(E, 0)
        x0, x1 = Xc[:-1], Xc[1:]
        xm, ym = x0.mean(0), x1.mean(0)
        bb = ((x0 - xm) * (x1 - ym)).sum(0) / ((x0 - xm) ** 2).sum(0)
        aa = ym - bb * xm
        zeta = x1 - (aa + bb * x0)
        valid = (bb > 0) & (bb < 1)
        m_ = aa / np.where(valid, 1 - bb, 1)
        seq = np.sqrt(zeta.var(0) / np.where(valid, 1 - bb ** 2, 1))
        s = np.where(valid, -m_ / seq, np.nan)
        mom24 = r[t - 24:t][:, idx].sum(0)
        rb = r[t - win:t, bi]
        Rw = r[t - win:t][:, idx]
        okb = np.isfinite(rb)
        bbtc = np.array([np.polyfit(rb[okb & np.isfinite(Rw[:, j])], Rw[okb & np.isfinite(Rw[:, j]), j], 1)[0]
                         if (okb & np.isfinite(Rw[:, j])).sum() > 100 else np.nan for j in range(len(idx))])
        btcres = mom24 - bbtc * np.nansum(r[t - 24:t, bi])
        for h in (4, 24):
            Ff = fac(z[t:t + h][:, idx])
            Yf = r[t:t + h][:, idx]
            res = np.nansum(Yf - Ff @ B[1:], 0)                # betas only: the window drift (alpha) is not removed
            res = np.where(np.isfinite(Yf).all(0), res, np.nan)
            g = np.isfinite(s) & np.isfinite(res) & np.isfinite(mom24) & np.isfinite(btcres)
            if g.sum() < 8:
                continue
            Xr = np.column_stack([np.ones(g.sum()), rank01(s[g]), rank01(mom24[g]), rank01(btcres[g])])
            yr = rank01(res[g])
            bcs = np.linalg.lstsq(Xr, yr, rcond=None)[0]
            rows[h].append((t, bcs[1], bcs[2], bcs[3]))
            ic_rows[h].append((t, stats.spearmanr(s[g], res[g]).statistic, stats.spearmanr(mom24[g], res[g]).statistic,
                               stats.spearmanr(btcres[g], res[g]).statistic))
    out = {"id": "H-RELX-7", "cells": [], "tables": {}}
    for h in (4, 24):
        A = np.array(rows[h])
        I = np.array(ic_rows[h])
        tms = T0 + A[:, 0].astype(np.int64) * R.HOUR
        seg = R.segment(tms)
        cell = {"cell": f"{h}h", "sign": -1, "claim": True}
        lag = max(1, h // 4)
        for sg, segn in enumerate(("IS", "HO")):
            m = seg == sg
            rr = S.ols_nw(A[m, 1], np.ones((m.sum(), 1)), lag)
            b, se = float(rr["beta"][0]), float(rr["se"][0])
            ic = {k: float(np.nanmean(I[m, j])) for j, k in ((1, "ic_s"), (2, "ic_mom24"), (3, "ic_btcres"))}
            dm1 = S.dm_hln(I[m, 2] - I[m, 1], lag)       # > 0: s more negative (stronger reversal) than mom24
            dm2 = S.dm_hln(I[m, 3] - I[m, 1], lag)
            cell[segn] = {"est": b, "se": se, "lo": b - 1.96 * se, "hi": b + 1.96 * se, "z": b / se, "p": S.p_one(b / se, -1),
                          "p_opp": S.p_one(b / se, 1), "n": int(m.sum()), **ic, "fm_mom24": float(np.mean(A[m, 2])),
                          "fm_btcres": float(np.mean(A[m, 3])), "dm_ic_vs_mom24": dm1, "dm_ic_vs_btcres": dm2}
        out["cells"].append(cell)
    save("H-RELX-7", out)
    return out


# ------------------------------------------------------------------ H-RELX-8


def h8() -> dict:
    Wd = wide("1d")
    r, z, mem = Wd["r"].astype(float), Wd["z"], Wd["mem"]
    T, N = r.shape
    win = 180
    rows = []
    for d in range(win, T - 7):
        Zw, Mw = z[d - win + 1:d + 1], mem[d - win + 1:d + 1]
        ok = ((Mw & np.isfinite(Zw)).mean(0) >= 0.9) & mem[d] & np.isfinite(r[d - 30:d + 1]).all(0)
        if ok.sum() < 8:
            continue
        idx = np.flatnonzero(ok)
        X = np.where(np.isfinite(Zw[:, idx]), Zw[:, idx], 0.0).astype(float)
        mu, sd = X.mean(0), X.std(0)
        sd = np.where(sd > 0, sd, 1)
        ev, vec = np.linalg.eigh(np.cov(((X - mu) / sd).T))
        V = vec[:, ::-1][:, :3]

        def fac(zr):
            return ((np.where(np.isfinite(zr), zr, 0.0) - mu) / sd) @ V

        Fw = fac(Zw[:, idx])
        Y = np.where(np.isfinite(r[d - win + 1:d + 1][:, idx]), r[d - win + 1:d + 1][:, idx], 0.0)
        Xf = np.column_stack([np.ones(win), Fw])
        B = np.linalg.lstsq(Xf, Y, rcond=None)[0]
        E = Y - Xf @ B                                       # rows = days d-179 .. d
        sig = E[win - 31:win - 2].sum(0)                     # rows win-31 .. win-3 = days d-30 .. d-2
        raw = r[d - 30:d][:, idx].sum(0)                     # d-30 .. d-1
        m24 = r[d, idx]
        Ff = fac(z[d + 1:d + 8][:, idx])
        Yf = r[d + 1:d + 8][:, idx]
        tgt = np.where(np.isfinite(Yf).all(0), np.nansum(Yf - Ff @ B[1:], 0), np.nan)   # betas only
        g = np.isfinite(sig) & np.isfinite(raw) & np.isfinite(m24) & np.isfinite(tgt)
        if g.sum() < 8:
            continue
        Xr = np.column_stack([np.ones(g.sum()), rank01(sig[g]), rank01(raw[g]), rank01(m24[g])])
        b = np.linalg.lstsq(Xr, rank01(tgt[g]), rcond=None)[0]
        rows.append((d, b[1], b[2], b[3], stats.spearmanr(sig[g], tgt[g]).statistic, int(g.sum())))
    A = np.array(rows)
    tms = T0 + A[:, 0].astype(np.int64) * R.DAY
    seg = R.segment(tms)
    out = {"id": "H-RELX-8", "cells": [{"cell": "fm_resmom", "sign": 0, "claim": True}], "tables": {}}
    for sg, segn in enumerate(("IS", "HO")):
        m = seg == sg
        rr = S.ols_nw(A[m, 1], np.ones((m.sum(), 1)), 7)
        b, se = float(rr["beta"][0]), float(rr["se"][0])
        out["cells"][0][segn] = {"est": b, "se": se, "lo": b - 1.96 * se, "hi": b + 1.96 * se, "z": b / se, "p": S.p_two(b / se),
                                 "p_pos": S.p_one(b / se, 1), "p_neg": S.p_one(b / se, -1), "n": int(m.sum()),
                                 "ic": float(np.mean(A[m, 4])), "fm_raw30": float(np.mean(A[m, 2])), "fm_mom24": float(np.mean(A[m, 3])),
                                 "mean_names": float(np.mean(A[m, 5]))}
    save("H-RELX-8", out)
    return out


# ------------------------------------------------------------------ H-RELX-21


def h21() -> dict:
    W4 = wide("4h", oi=True, fund=True)
    W1 = wide("1h")
    names = W4["names"]
    bi = int(np.flatnonzero(names == "BTCUSDT")[0])
    mret1 = np.nanmean(np.where(W1["mem"], W1["r"].astype(float), np.nan), 1)
    sig1 = R.ewma_sig(mret1)
    T4 = W4["T"]
    D = W4["dloi"].astype(float)
    M = W4["mem"]
    win = 180 * 6
    score = np.full(T4, np.nan)
    ewd = np.nanmean(np.where(M, D, np.nan), 1)
    for t0 in range(win, T4, 6):                         # loadings refit daily on the prior 180 days
        Dw, Mw = D[t0 - win:t0], M[t0 - win:t0]
        ok = (Mw & np.isfinite(Dw)).mean(0) >= 0.9
        if ok.sum() < 5:
            continue
        X = Dw[:, ok]
        mu, sd = np.nanmean(X, 0), np.nanstd(X, 0)
        sd = np.where(sd > 0, sd, 1)
        Xs = np.where(np.isfinite(X), (X - mu) / sd, 0.0)
        ev, vec = np.linalg.eigh(np.cov(Xs.T))
        v = vec[:, -1]
        if v.mean() < 0:
            v = -v
        for t in range(t0, min(t0 + 6, T4)):
            x = D[t, ok]
            score[t] = np.nansum(np.where(np.isfinite(x), (x - mu) / sd, 0.0) * v)
    rows = []
    for t in range(win, T4 - 6):
        h1 = (t + 1) * 4                                 # 1h index of the first hour after this 4h close
        if h1 + 24 > len(mret1) or h1 < 30 * 24:
            continue
        fut = mret1[h1:h1 + 24]
        if not np.isfinite(fut).all():
            continue
        rv = np.log(np.sum(fut ** 2))
        ret = fut.sum() / (sig1[h1 - 1] * math.sqrt(24))
        past = mret1[h1 - 30 * 24:h1] ** 2
        har1 = np.log(np.nansum(past[-24:]))
        har7 = np.log(np.nansum(past[-168:]) / 7)
        har30 = np.log(np.nansum(past) / 30)
        fu = np.nanmean(np.where(M[t], W4["fund"][t], np.nan))
        rows.append((t, rv, ret, score[t], D[t, bi], fu, har1, har7, har30, ewd[t]))
    A = np.array(rows)
    tms = T0 + (A[:, 0].astype(np.int64) + 1) * 4 * R.HOUR
    seg = R.segment(tms)
    ok = np.isfinite(A).all(1)
    out = {"id": "H-RELX-21", "cells": [{"cell": "vol_slope>0", "sign": 1, "claim": True}, {"cell": "ret_slope", "sign": 0, "claim": True}],
           "tables": {}}
    for sg, segn in enumerate(("IS", "HO")):
        m = (seg == sg) & ok
        Xv = np.column_stack([np.ones(m.sum()), A[m, 3], A[m, 4], A[m, 5], A[m, 6], A[m, 7], A[m, 8]])
        rv = S.ols_nw(A[m, 1], Xv, 6)
        rt = S.ols_nw(A[m, 2], Xv, 6)
        Xr2 = np.column_stack([Xv, A[m, 9]])
        rv2 = S.ols_nw(A[m, 1], Xr2, 6)
        b, se = float(rv["beta"][1]), float(rv["se"][1])
        out["cells"][0][segn] = {"est": b, "se": se, "lo": b - 1.96 * se, "hi": b + 1.96 * se, "z": b / se, "p": S.p_one(b / se, 1),
                                 "p_opp": S.p_one(b / se, -1), "n": rv["n"], "b_btc_dloi": float(rv["beta"][2]),
                                 "robust_ew_dloi_b": float(rv2["beta"][1]), "robust_ew_dloi_t": float(rv2["t"][1])}
        b2, se2 = float(rt["beta"][1]), float(rt["se"][1])
        out["cells"][1][segn] = {"est": b2, "se": se2, "lo": b2 - 1.96 * se2, "hi": b2 + 1.96 * se2, "z": b2 / se2, "p": S.p_two(b2 / se2),
                                 "p_pos": S.p_one(b2 / se2, 1), "p_neg": S.p_one(b2 / se2, -1), "n": rt["n"]}
    # QLIKE DM vs HAR + controls (reported)
    dm = {}
    for segn, fm, em in (("IS", ok & (tms < FIT_END), ok & (tms >= FIT_END) & (seg == 0)), ("HO", ok & (seg == 0), ok & (seg == 1))):
        X1 = np.column_stack([np.ones(len(A)), A[:, 3], A[:, 4], A[:, 5], A[:, 6], A[:, 7], A[:, 8]])
        X0 = X1[:, [0, 2, 3, 4, 5, 6]]
        b1 = np.linalg.lstsq(X1[fm], A[fm, 1], rcond=None)[0]
        b0 = np.linalg.lstsq(X0[fm], A[fm, 1], rcond=None)[0]
        s1 = np.var(A[fm, 1] - X1[fm] @ b1)
        s0 = np.var(A[fm, 1] - X0[fm] @ b0)
        rvt = np.exp(A[em, 1])
        f1 = np.exp(X1[em] @ b1 + s1 / 2)
        f0 = np.exp(X0[em] @ b0 + s0 / 2)
        q1 = rvt / f1 - np.log(rvt / f1) - 1
        q0 = rvt / f0 - np.log(rvt / f0) - 1
        dm[segn] = S.dm_hln(q0 - q1, 6)
    out["tables"]["qlike_dm_vs_har_controls"] = dm
    save("H-RELX-21", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["h6", "h7", "h8", "h21"])
    a = ap.parse_args()
    {"h6": h6, "h7": h7, "h8": h8, "h21": h21}[a.cmd]()


if __name__ == "__main__":
    main()
