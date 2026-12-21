"""RELX-R2a open interest, funding and positioning: H-RELX-12 (quantile stops), H-RELX-13 (flush reversal), H-RELX-14 (OI
breakout -> vol), H-RELX-15 (latent leverage), H-RELX-16 (account L/S crowding). Registered c2fbbe6.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.relx_r2a_oi feat        -> feat_4h / feat_1d parquet
    ... h12 | h13 | h14 | h15 | h16
"""

from __future__ import annotations

import argparse
import math

import numpy as np
import polars as pl
from scipy import stats

from ai_trader.research import relx_r2a_data as R
from ai_trader.research import relx_r2a_stats as S
from ai_trader.research.relx_r2a_acf import save

T0 = R.START_MS
FIT_END = 1751328000000
H4 = 4 * R.HOUR


def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, n: int = 14) -> np.ndarray:
    pc = np.r_[np.nan, close[:-1]]
    tr = np.nanmax(np.column_stack([high - low, np.abs(high - pc), np.abs(low - pc)]), 1)
    out = np.full(len(tr), np.nan)
    if len(tr) <= n:
        return out
    out[n] = np.nanmean(tr[1:n + 1])
    for i in range(n + 1, len(tr)):
        out[i] = (out[i - 1] * (n - 1) + (tr[i] if np.isfinite(tr[i]) else out[i - 1])) / n
    return out


def build_feat() -> None:
    """4h feature panel (all rows of the TRX C 4h bars) and a daily panel from the 1h bars."""
    parts = []
    for s, g in R.iter_syms("4h", ["sym", "ts", "open", "high", "low", "close", "turnover", "member", "tier", "r", "sig"]):
        g = g.sort("ts")
        ts = g["ts"].to_numpy().astype(np.int64)
        cts = ts + H4
        hi, lo, cl = (g[c].to_numpy().astype(float) for c in ("high", "low", "close"))
        of = R.oi_features(s, cts)
        fr, fp = R.funding_pct(s, cts)
        dl = of["dloi"]
        rk_dl = R.trailing_rank(dl, 540, 100)
        lsz = np.full(len(ts), np.nan)
        if s in R.D.MAJORS:
            kn, br = R.ls_series(s)
            if len(kn) > 600:
                mu = np.array([np.nan] * len(br))
                cs = np.r_[0.0, np.cumsum(br)]
                cs2 = np.r_[0.0, np.cumsum(br * br)]
                i = np.arange(len(br))
                lo_i = np.maximum(0, i - 539)
                cnt = i - lo_i + 1
                mu = (cs[i + 1] - cs[lo_i]) / cnt
                var = (cs2[i + 1] - cs2[lo_i]) / cnt - mu ** 2
                zz = np.where(cnt >= 540, (br - mu) / np.sqrt(np.maximum(var, 1e-12)), np.nan)
                lsz = R.asof(kn, zz, cts)
        parts.append(pl.DataFrame({"sym": s, "ts": ts, "high": hi, "low": lo, "close": cl, "turnover": g["turnover"].to_numpy().astype(float),
                                   "member": g["member"], "tier": g["tier"], "r": g["r"].to_numpy().astype(float),
                                   "sig": g["sig"].to_numpy().astype(float), "atr14": atr(hi, lo, cl), "oi": of["oi"], "dloi": dl,
                                   "dloi24": of["dloi24"], "dloi_rank": rk_dl, "fund": fr, "fpct": fp, "ls_z": lsz}))
    pl.concat(parts).write_parquet(R.OUT / "feat_4h.parquet", compression="zstd")
    # daily from 1h bars
    dparts = []
    for s, g in R.iter_syms("1h", ["sym", "ts", "close", "turnover", "r", "member"]):
        g = g.sort("ts").with_columns((pl.col("ts") // R.DAY * R.DAY).alias("day"))
        d = g.group_by("day").agg((pl.col("r") ** 2).sum().alias("rv"), pl.col("r").is_not_nan().sum().alias("nr"),
                                  pl.col("r").sum().alias("ret"), pl.col("turnover").sum().alias("turn"),
                                  pl.col("close").last().alias("close"), pl.col("member").first().alias("member")).sort("day")
        day = d["day"].to_numpy().astype(np.int64)
        full = np.arange(day[0], day[-1] + R.DAY, R.DAY)
        idx = (day - day[0]) // R.DAY

        def gr(a, fill=np.nan, dt=float):
            o = np.full(len(full), fill, dtype=dt)
            o[idx] = a
            return o

        rv = gr(np.where(d["nr"].to_numpy() >= 20, d["rv"].to_numpy(), np.nan))
        ret = gr(np.where(d["nr"].to_numpy() >= 20, d["ret"].to_numpy(), np.nan))
        turn = gr(d["turn"].to_numpy().astype(float))
        close = gr(d["close"].to_numpy().astype(float))
        mem = gr(d["member"].to_numpy(), False, bool)
        cts = full + R.DAY
        of = R.oi_features(s, cts)
        fkn, fv = R.funding_series(s)
        f7 = np.full(len(full), np.nan)
        if len(fkn):
            c = np.r_[0.0, np.cumsum(fv)]
            a = np.searchsorted(fkn, cts - 7 * R.DAY, side="right")
            b = np.searchsorted(fkn, cts, side="right")
            f7 = np.where(b > a, (c[b] - c[a]) / np.maximum(b - a, 1), np.nan)
        dparts.append(pl.DataFrame({"sym": s, "day": full, "rv": rv, "ret": ret, "turn": turn, "close": close, "member": mem,
                                    "oi": of["oi"], "dloi24": of["dloi24"], "f7": f7}))
    pl.concat(dparts).write_parquet(R.OUT / "feat_1d.parquet", compression="zstd")


def feat4() -> pl.DataFrame:
    return pl.read_parquet(R.OUT / "feat_4h.parquet")


def roll_sum(a: np.ndarray, k: int, need: int | None = None) -> np.ndarray:
    """sum of a[t+1 .. t+k] (forward), NaN if any missing (or fewer than need finite)."""
    n = len(a)
    out = np.full(n, np.nan)
    fin = np.isfinite(a)
    c = np.r_[0.0, np.cumsum(np.where(fin, a, 0.0))]
    cn = np.r_[0, np.cumsum(fin)]
    for_t = np.arange(n - k)
    s = c[for_t + k + 1] - c[for_t + 1]
    m = cn[for_t + k + 1] - cn[for_t + 1]
    out[: n - k] = np.where(m >= (need if need else k), s, np.nan)
    return out


def per_sym_targets(F: pl.DataFrame, ks=(1, 6, 18)) -> pl.DataFrame:
    """Adds z_t (r / sig_t-1), forward z targets over k bars, consecutive bars only (4h grid)."""
    parts = []
    for (s,), g in F.sort("sym", "ts").group_by("sym", maintain_order=True):
        ts = g["ts"].to_numpy()
        i = (ts - ts[0]) // H4
        n = int(i[-1]) + 1

        def grid(c):
            o = np.full(n, np.nan)
            o[i] = g[c].to_numpy().astype(float)
            return o

        r, sig = grid("r"), grid("sig")
        z = r / np.r_[np.nan, sig[:-1]]
        cols = {"z": z[i]}
        for k in ks:
            cols[f"y{k}"] = (roll_sum(r, k) / (sig * math.sqrt(k)))[i]
        hi, lo, cl = grid("high"), grid("low"), grid("close")
        for k in (1, 6):
            mn = np.full(n, np.nan)
            mx = np.full(n, np.nan)
            for j in range(1, k + 1):
                l_ = np.r_[lo[j:], np.full(j, np.nan)]
                h_ = np.r_[hi[j:], np.full(j, np.nan)]
                mn = l_ if j == 1 else np.where(np.isfinite(mn) & np.isfinite(l_), np.minimum(mn, l_), np.nan)
                mx = h_ if j == 1 else np.where(np.isfinite(mx) & np.isfinite(h_), np.maximum(mx, h_), np.nan)
            cols[f"mae_l{k}"] = np.log(cl / mn)[i]
            cols[f"mae_s{k}"] = np.log(mx / cl)[i]
        parts.append(g.with_columns([pl.Series(k, v) for k, v in cols.items()]))
    return pl.concat(parts)


def seg_cells(est, se, sign, n, extra=None) -> dict:
    d = {"est": float(est), "se": float(se), "lo": float(est - 1.96 * se), "hi": float(est + 1.96 * se), "z": float(est / se), "n": int(n)}
    if sign == 0:
        d.update({"p": S.p_two(est / se), "p_pos": S.p_one(est / se, 1), "p_neg": S.p_one(est / se, -1)})
    else:
        d.update({"p": S.p_one(est / se, sign), "p_opp": S.p_one(est / se, -sign)})
    if extra:
        d.update(extra)
    return d


# ------------------------------------------------------------------ H-RELX-13


def h13() -> dict:
    F = per_sym_targets(feat4()).filter(pl.col("member"))
    ts = F["ts"].to_numpy()
    seg = R.segment(ts)
    _, sc = np.unique(F["sym"].to_numpy(), return_inverse=True)
    tidx = (ts - T0) // H4
    z = F["z"].to_numpy()
    D = (F["dloi_rank"].to_numpy() <= 0.05).astype(float)
    D[~np.isfinite(F["dloi_rank"].to_numpy())] = np.nan
    out = {"id": "H-RELX-13", "cells": [], "tables": {}}
    for k in (1, 6):
        y = F[f"y{k}"].to_numpy()
        X = np.column_stack([np.ones(len(z)), z, D, z * D])
        cell = {"cell": f"h{k}", "sign": -1, "claim": True}
        for sg, segn in enumerate(("IS", "HO")):
            m = seg == sg
            rr = S.ols_cluster(y[m], X[m], sc[m], tidx[m])
            rising = F["dloi_rank"].to_numpy() > 0.5
            big = np.abs(z) > 1
            rev = -np.sign(z) * y
            mt = {"rev_flush_bigmove": float(np.nanmean(rev[m & big & (D == 1)])), "n_flush_big": int((m & big & (D == 1)).sum()),
                  "rev_rising_bigmove": float(np.nanmean(rev[m & big & rising])), "slope_base": float(rr["beta"][1]),
                  "slope_flush": float(rr["beta"][1] + rr["beta"][3]), "n_flush": int(np.nansum(D[m]))}
            cell[segn] = seg_cells(rr["beta"][3], rr["se"][3], -1, rr["n"], mt)
        out["cells"].append(cell)
    save("H-RELX-13", out)
    return out


# ------------------------------------------------------------------ H-RELX-12


def h12() -> dict:
    F = per_sym_targets(feat4()).filter(pl.col("member"))
    ts = F["ts"].to_numpy()
    seg = R.segment(ts)
    out = {"id": "H-RELX-12", "cells": [], "tables": {}}
    for k in (1, 6):
        sig = F["sig"].to_numpy() * math.sqrt(k)
        atrp = F["atr14"].to_numpy() / F["close"].to_numpy()
        base = np.column_stack([np.ones(len(F)), sig, atrp, F["fpct"].to_numpy(), F["dloi"].to_numpy()])
        X = np.vstack([base, base])
        y = np.r_[F[f"mae_l{k}"].to_numpy(), F[f"mae_s{k}"].to_numpy()]
        tt = np.r_[ts, ts]
        sg2 = np.r_[seg, seg]
        ok = np.isfinite(y) & np.isfinite(X).all(1) & (X[:, 1] > 0) & (X[:, 2] > 0)
        cell = {"cell": f"{4 * k}h", "sign": 1, "claim": True}
        for segn, fm, em in (("IS", ok & (tt < FIT_END), ok & (tt >= FIT_END) & (sg2 == 0)), ("HO", ok & (sg2 == 0), ok & (sg2 == 1))):
            b = S.qr_fit(y[fm], X[fm], 0.9)
            k_atr = float(np.quantile(y[fm] / X[fm, 2], 0.9))
            k_sig = float(np.quantile(y[fm] / X[fm, 1], 0.9))
            q_m = X[em] @ b
            l_m = S.pinball(y[em], q_m, 0.9)
            l_a = S.pinball(y[em], k_atr * X[em, 2], 0.9)
            l_s = S.pinball(y[em], k_sig * X[em, 1], 0.9)
            uq, inv = np.unique(tt[em], return_inverse=True)
            cnt = np.bincount(inv)
            da = np.bincount(inv, l_a - l_m) / cnt
            ds = np.bincount(inv, l_s - l_m) / cnt
            dma, dms = S.dm_hln(da, k), S.dm_hln(ds, k)
            hit = (y[em] > q_m).astype(float)
            pr = hit.mean()
            n = len(hit)
            lr_k = -2 * (n * (0.9 * 0 + 0) + (n - hit.sum()) * math.log(0.9) + hit.sum() * math.log(0.1)
                         - ((n - hit.sum()) * math.log(max(1 - pr, 1e-12)) + hit.sum() * math.log(max(pr, 1e-12))))
            hs = np.bincount(inv, hit) / cnt
            ac1 = float(np.corrcoef(hs[1:], hs[:-1])[0, 1])
            p = max(dma["p"], dms["p"])
            imp = float(np.mean(l_a - l_m) / np.mean(l_a))
            cell[segn] = {"est": imp, "z": min(dma["t"], dms["t"]), "p": p, "p_opp": max(1 - dma["p"], 1 - dms["p"]), "n": int(em.sum()),
                          "dm_vs_atr": dma, "dm_vs_sig": dms, "pinball_model": float(l_m.mean()), "pinball_katr": float(l_a.mean()),
                          "pinball_ksig": float(l_s.mean()), "k_atr": k_atr, "k_sig": k_sig, "hit_rate": float(pr),
                          "hit_katr": float((y[em] > k_atr * X[em, 2]).mean()), "kupiec_lr": float(lr_k),
                          "kupiec_p": float(stats.chi2.sf(lr_k, 1)), "hit_series_ac1": ac1, "coef": b.tolist()}
        out["cells"].append(cell)
    save("H-RELX-12", out)
    return out


# ------------------------------------------------------------------ daily helpers (H-RELX-14 / 15)


def daily() -> pl.DataFrame:
    """feat_1d plus per-symbol HAR terms, vol z, OIB flag, leverage L, targets."""
    D1 = pl.read_parquet(R.OUT / "feat_1d.parquet")
    parts = []
    for (s,), g in D1.sort("sym", "day").group_by("sym", maintain_order=True):
        rv = g["rv"].to_numpy()
        lrv = np.log(np.where(rv > 0, rv, np.nan))
        n = len(rv)

        def back_mean(a, k):
            fin = np.isfinite(a)
            c = np.r_[0.0, np.cumsum(np.where(fin, a, 0))]
            cn = np.r_[0, np.cumsum(fin)]
            i = np.arange(n)
            lo = np.maximum(0, i - k + 1)
            cnt = cn[i + 1] - cn[lo]
            return np.where(cnt >= max(1, int(0.8 * k)), (c[i + 1] - c[lo]) / np.maximum(cnt, 1), np.nan)

        rv5, rv22, rv7, rv30 = back_mean(rv, 5), back_mean(rv, 22), back_mean(rv, 7), back_mean(rv, 30)
        lt = np.log(np.where(g["turn"].to_numpy() > 0, g["turn"].to_numpy(), np.nan))
        mu50, sd50 = back_mean(lt, 50), np.sqrt(np.maximum(back_mean(lt ** 2, 50) - back_mean(lt, 50) ** 2, 1e-12))
        volz = (lt - mu50) / sd50
        d24 = g["dloi24"].to_numpy()
        oib = (R.trailing_rank(d24, 90, 30) > 0.95).astype(float)
        oib[~np.isfinite(d24)] = np.nan
        f1 = np.r_[rv[1:], np.nan]
        f3 = roll_sum(rv, 3)
        f7 = roll_sum(rv, 7)
        ret = g["ret"].to_numpy()
        r7 = roll_sum(ret, 7)
        sig = np.sqrt(back_mean(rv, 30))                 # daily sigma from the trailing 30-day mean RV (known at d)
        L = np.log(g["oi"].to_numpy() * g["close"].to_numpy() / g["turn"].to_numpy())
        size = np.log(back_mean(g["turn"].to_numpy(), 30))
        parts.append(g.with_columns(pl.Series("lrv1", lrv), pl.Series("lrv5", np.log(rv5)), pl.Series("lrv22", np.log(rv22)),
                                    pl.Series("lrv7", np.log(rv7)), pl.Series("lrv30", np.log(rv30)), pl.Series("volz", volz),
                                    pl.Series("oib", oib), pl.Series("y1", np.log(f1)), pl.Series("y3", np.log(f3)), pl.Series("y7", np.log(f7)),
                                    pl.Series("z7", r7 / (sig * math.sqrt(7))), pl.Series("L", L), pl.Series("size", size)))
    return pl.concat(parts)


def h14() -> dict:
    P = daily().filter(pl.col("member"))
    day = P["day"].to_numpy()
    seg = R.segment(day)
    _, sc = np.unique(P["sym"].to_numpy(), return_inverse=True)
    out = {"id": "H-RELX-14", "cells": [], "tables": {}}
    base = ["lrv1", "lrv5", "lrv22", "volz"]
    for hz, ycol in ((1, "y1"), (3, "y3")):
        y = P[ycol].to_numpy()
        X1 = np.column_stack([P[c].to_numpy() for c in base + ["oib"]])
        X0 = X1[:, :4]
        ok = np.isfinite(y) & np.isfinite(X1).all(1)
        cell = {"cell": f"{24 * hz}h", "sign": 1, "claim": True}
        for segn, fm, em in (("IS", ok & (day < FIT_END), ok & (day >= FIT_END) & (seg == 0)), ("HO", ok & (seg == 0), ok & (seg == 1))):
            res = {}
            for nm, X in (("m1", X1), ("m0", X0)):
                Xf, yf, sf = X[fm], y[fm], sc[fm]
                mx = np.zeros((sc.max() + 1, X.shape[1]))
                my = np.zeros(sc.max() + 1)
                cnt = np.bincount(sf, minlength=sc.max() + 1).astype(float)
                np.add.at(mx, sf, Xf)
                np.add.at(my, sf, yf)
                cm = np.maximum(cnt, 1)
                Xd, yd = Xf - (mx / cm[:, None])[sf], yf - (my / cm)[sf]
                b = np.linalg.lstsq(Xd, yd, rcond=None)[0]
                ic = np.where(cnt > 0, (my - mx @ b) / cm, np.nan)
                icm = np.nanmean(ic)
                ic = np.where(np.isfinite(ic), ic, icm)
                s2 = np.var(yf - Xf @ b - ic[sf])
                f = np.exp(X[em] @ b + ic[sc[em]] + s2 / 2)
                rv = np.exp(y[em])
                res[nm] = (rv / f - np.log(rv / f) - 1, b)
            uq, inv = np.unique(day[em], return_inverse=True)
            dd = np.bincount(inv, res["m0"][0] - res["m1"][0]) / np.bincount(inv)
            dm = S.dm_hln(dd, hz)
            cell[segn] = {"est": float(np.mean(res["m0"][0] - res["m1"][0])), "z": dm["t"], "p": dm["p"], "p_opp": 1 - dm["p"],
                          "n": int(em.sum()), "qlike_aug": float(np.mean(res["m1"][0])), "qlike_base": float(np.mean(res["m0"][0])),
                          "oib_coef": float(res["m1"][1][4]), "oib_rate": float(np.nanmean(P["oib"].to_numpy()[em]))}
        out["cells"].append(cell)
    save("H-RELX-14", out)
    return out


def h15() -> dict:
    P = daily().filter(pl.col("member"))
    day = P["day"].to_numpy()
    seg = R.segment(day)
    cols = ["L", "lrv1", "lrv7", "lrv30", "size", "f7"]
    X = np.column_stack([np.ones(len(P))] + [P[c].to_numpy() for c in cols])
    y7, z7 = P["y7"].to_numpy(), P["z7"].to_numpy()
    out = {"id": "H-RELX-15", "cells": [{"cell": "FM_vol", "sign": 1, "claim": True}, {"cell": "QR05_ret", "sign": -1, "claim": True}],
           "tables": {}}
    rng = np.random.default_rng(20261221)
    for label, extra in (("", None), ("_pit2025", day >= R.PIT_MS)):
        for sg, segn in enumerate(("IS", "HO")):
            m = (seg == sg) & np.isfinite(X).all(1)
            if extra is not None:
                m &= extra
            sl = []
            for d in np.unique(day[m & np.isfinite(y7)]):
                mm = m & np.isfinite(y7) & (day == d)
                if mm.sum() < 8:
                    continue
                sl.append((d, np.linalg.lstsq(X[mm], y7[mm], rcond=None)[0][1]))
            A = np.array(sl)
            rr = S.ols_nw(A[:, 1], np.ones((len(A), 1)), 7)
            c0 = seg_cells(rr["beta"][0], rr["se"][0], 1, len(A), {"days": len(A)})
            mq = m & np.isfinite(z7)
            b = S.qr_fit(z7[mq], X[mq], 0.05)
            blk = (day[mq] - day[mq].min()) // (7 * R.DAY)
            bs = []
            for _ in range(199):
                ii = S.block_boot_ids(blk, rng)
                try:
                    bs.append(S.qr_fit(z7[mq][ii], X[mq][ii], 0.05, max_iter=100)[1])
                except Exception:
                    continue
            se = float(np.std(bs))
            c1 = seg_cells(b[1], se, -1, mq.sum(), {"B": len(bs)})
            if label == "":
                out["cells"][0][segn] = c0
                out["cells"][1][segn] = c1
            else:
                out["tables"][f"pit2025_{segn}"] = {"fm_vol": c0, "qr05": c1}
    save("H-RELX-15", out)
    return out


# ------------------------------------------------------------------ H-RELX-16


def h16() -> dict:
    F = per_sym_targets(feat4()).filter(pl.col("member") & pl.col("sym").is_in(R.D.MAJORS))
    ts = F["ts"].to_numpy()
    seg = R.segment(ts)
    _, sc = np.unique(F["sym"].to_numpy(), return_inverse=True)
    tidx = (ts - T0) // H4
    lsz, fp = F["ls_z"].to_numpy(), F["fpct"].to_numpy()
    X = np.column_stack([np.ones(len(F)), lsz, fp])
    out = {"id": "H-RELX-16", "cells": [], "tables": {"coverage": {"rows_with_ls_z": int(np.isfinite(lsz).sum()), "symbols": int(F["sym"].n_unique())}}}
    for k in (6, 18):
        y = F[f"y{k}"].to_numpy()
        ok = np.isfinite(y) & np.isfinite(X).all(1)
        cm = {"cell": f"{4 * k}h_mean", "sign": -1, "claim": True}
        cq = {"cell": f"{4 * k}h_qr05", "sign": -1, "claim": True}
        for sg, segn in enumerate(("IS", "HO")):
            m = ok & (seg == sg)
            rr = S.ols_cluster(y[m], X[m], sc[m], tidx[m])
            fm = []
            for t in np.unique(tidx[m]):
                mm = m & (tidx == t)
                if mm.sum() >= 8:
                    fm.append(np.linalg.lstsq(X[mm], y[mm], rcond=None)[0][1])
            fmr = S.ols_nw(np.array(fm), np.ones((len(fm), 1)), k) if len(fm) > 20 else {"beta": [np.nan], "se": [np.nan]}
            cm[segn] = seg_cells(rr["beta"][1], rr["se"][1], -1, rr["n"], {"fm": float(fmr["beta"][0]), "fm_t": float(fmr["beta"][0] / fmr["se"][0])})
            betas = {tau: S.qr_fit(y[m], X[m], tau) for tau in (0.05, 0.5, 0.95)}
            V = S.qr_cluster_cov(y[m], X[m], {0.05: betas[0.05]}, tidx[m])
            se = float(math.sqrt(V[1, 1]))
            cq[segn] = seg_cells(betas[0.05][1], se, -1, m.sum(), {"b_tau50": float(betas[0.5][1]), "b_tau95": float(betas[0.95][1])})
        out["cells"] += [cm, cq]
    save("H-RELX-16", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["feat", "h12", "h13", "h14", "h15", "h16"])
    a = ap.parse_args()
    {"feat": build_feat, "h12": h12, "h13": h13, "h14": h14, "h15": h15, "h16": h16}[a.cmd]()


if __name__ == "__main__":
    main()
