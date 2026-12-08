"""FPT stage 3 (H-FPT-16..22, registered 2026-12-07 with amendment A1; research/hypotheses.yaml block "FPT stage 3").

    G="python scripts/ops/governor.py run --mb 1500 --slots heavy --threads 2 --name fpt3 --"
    $G uv run python -m ai_trader.research.fpt.s3 build is        # 1m first-passage labels + RV inputs -> cache/s3_is.npz
    $G uv run python -m ai_trader.research.fpt.s3 linear          # stage A: GLM-L+RV, GLM-L/1h, GLM-FP, GLM-FP+RV (per fold)
    $G uv run python -m ai_trader.research.fpt.s3 s2b             # stage A: S2b 5 seeds x 5 folds (resumable per unit)
    $G uv run python -m ai_trader.research.fpt.s3 student         # stage A: distilled student (only if H-FPT-18 passed)
    $G uv run python -m ai_trader.research.fpt.s3 testA           # statistics, Holm (fpt_s3), deflation (A1) -> out/s3_stageA.json
    $G uv run python -m ai_trader.research.fpt.s3 recordA
    $G uv run python -m ai_trader.research.fpt.s3 stageB          # holdout inputs, frozen refits, one read, LORD++ (A1b)
    $G uv run python -m ai_trader.research.fpt.s3 recordB
    $G uv run python -m ai_trader.research.fpt.s3 freeze          # data/models/fpt/glm_l1h_v1.json for fpt.forward

Point in time. Every input of origin t uses bars <= t-1 (1h) and minutes <= t-1 min (1m); labels use (t, t + h]. In-sample
1m bars come from the backfill (fpt.kline1m, event_ts < 2026-07-01); clean_holdout 1m bars come from the IX public 1m files
and are read only by `build ho`, which runs inside stage B after stage A (logged to sealed/holdout_access.jsonl).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy import optimize, special, stats

from ai_trader.research.fpt import analytic as A
from ai_trader.research.fpt import common as C
from ai_trader.research.fpt import s12 as S

PAIRS = S.PAIRS  # 15 (k, h), target order without the side
SUBF = (0.25, 0.5, 1.0)  # first-exit sub-interval right ends, as fractions of the window
NCLS = 7  # neither, up x 3, down x 3
RV_NAMES = tuple(f"{src}_{est}_{w}" for src in ("h1", "m1") for est in ("pk", "gk") for w in (1, 4, 24))
DROP_1H = ("fund_bp", "fund_z90", "oi4", "oi24", "oi_ok", "basis_1", "basis_24m", "ls_z")
FP_L2 = 1e-3
S2B_CFG = {"w": (128, 64), "loss": "nll", "head": "hazard", "aux": False}
STUDENT_CFG = {"w": (64, 32), "loss": "nll", "head": "hazard", "aux": False}
S2B_SEEDS = (0, 1, 2, 3, 4)
MARGIN_18, MARGIN_20, MARGIN_22 = 0.0005, 0.001, 0.0025
HYPS = tuple(f"H-FPT-{i}" for i in range(16, 23))
LN2 = math.log(2.0)


def cache(*parts) -> Path:
    return S.cache(*parts)


# ====================================================================== 1m labels and RV inputs


def _grid_1m(df: pl.DataFrame, t0: int, n: int) -> dict[str, np.ndarray]:
    t = df["event_ts"].cast(pl.Datetime("us", "UTC")).dt.replace_time_zone(None).cast(pl.Int64).to_numpy()
    out = {c: np.full(n, np.nan) for c in ("open", "high", "low", "close")}
    i = (t - t0) // 60_000_000
    ok = (i >= 0) & (i < n) & ((t - t0) % 60_000_000 == 0)
    for c in out:
        out[c][i[ok]] = df[c].cast(pl.Float64).to_numpy()[ok]
    return out


def first_passage_1m(lh: np.ndarray, ll: np.ndarray, i0: np.ndarray, c0: np.ndarray, sig: dict[int, np.ndarray],
                     chunk: int = 1000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For origins at minute index i0 (window = minutes i0 .. i0 + 1439, i.e. (t, t + 24 h]): first minute (1-based) at which
    the high reaches c0 + k sig_h (fu) / the low reaches c0 - k sig_h (fd) within the pair's window, 0 if not within it, per
    pair in PAIRS order; fm = 1-based number of the first missing minute in the 24 h window (9999 if none). The running
    extremes skip missing minutes, so (fu, fd) are only valid before fm (callers apply the missing-minute rule)."""
    n = len(i0)
    fu = np.zeros((n, len(PAIRS)), dtype=np.int16)
    fd = np.zeros((n, len(PAIRS)), dtype=np.int16)
    fm = np.full(n, 9999, dtype=np.int16)
    nmax = len(lh)
    ar = np.arange(1440)
    for a in range(0, n, chunk):
        ii = i0[a:a + chunk]
        idx = ii[:, None] + ar[None, :]
        inb = idx < nmax
        idc = np.minimum(idx, nmax - 1)
        hi = np.where(inb, lh[idc], np.nan)
        lo = np.where(inb, ll[idc], np.nan)
        miss = ~(np.isfinite(hi) & np.isfinite(lo))
        anym = miss.any(1)
        fm[a:a + chunk] = np.where(anym, miss.argmax(1) + 1, 9999)
        cc = c0[a:a + chunk, None]
        U = np.maximum.accumulate(np.where(miss, -np.inf, hi), axis=1) - cc
        D = np.minimum.accumulate(np.where(miss, np.inf, lo), axis=1) - cc
        for p, (k, h) in enumerate(PAIRS):
            W = 60 * h
            b = (k * sig[h][a:a + chunk])[:, None]
            mu = U[:, :W] >= b
            md = D[:, :W] <= -b
            fu[a:a + chunk, p] = np.where(mu.any(1), mu.argmax(1) + 1, 0)
            fd[a:a + chunk, p] = np.where(md.any(1), md.argmax(1) + 1, 0)
    return fu, fd, fm


def fp_classes(fu: np.ndarray, fd: np.ndarray, fm: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """(n, 15) class codes: -1 unknown, 0 neither, 1..3 up first in sub-interval j, 4..6 down first, 7..9 same-minute first
    touches of both sides in sub-interval j (interval-censored: up or down)."""
    n = fu.shape[0]
    out = np.full((n, len(PAIRS)), -1, dtype=np.int8)
    fmm = fm.astype(np.int32)[:, None]
    for p, (_k, h) in enumerate(PAIRS):
        W = 60 * h
        u = fu[:, p].astype(np.int32)
        d = fd[:, p].astype(np.int32)
        uu = np.where(u > 0, u, 10**6)
        dd = np.where(d > 0, d, 10**6)
        e = np.minimum(uu, dd)
        ex = e <= W
        known = (ex & (e < fmm[:, 0])) | (~ex & (fmm[:, 0] > W))
        if valid is not None:
            known &= valid
        j = np.where(e <= W * SUBF[0], 0, np.where(e <= W * SUBF[1], 1, 2))
        c = np.where(~ex, 0, np.where(uu == dd, 7 + j, np.where(uu < dd, 1 + j, 4 + j)))
        out[:, p] = np.where(known, c, -1)
    return out


def _bars_var(o, h, l_, c):
    with np.errstate(all="ignore"):
        hl = np.log(h) - np.log(l_)
        co = np.log(c) - np.log(o)
        pk = hl * hl / (4 * LN2)
        gk = 0.5 * hl * hl - (2 * LN2 - 1) * co * co
    return pk, gk


def _trail(x: np.ndarray, cnt: np.ndarray, w: int, need: float) -> tuple[np.ndarray, np.ndarray]:
    """Sums of x and cnt over the w entries BEFORE each index (x[i-w .. i-1])."""
    cx = np.concatenate([[0.0], np.cumsum(np.nan_to_num(x))])
    cn = np.concatenate([[0.0], np.cumsum(cnt)])
    i = np.arange(len(x) + 1)
    lo = np.maximum(i - w, 0)
    sx, sn = cx[i] - cx[lo], cn[i] - cn[lo]
    return sx, np.where(sn >= need, sn, np.nan)


def rv_features(h1: dict, m1: dict, t0h: int, nh: int, origins_h: np.ndarray, s: np.ndarray) -> np.ndarray:
    """(n, 12) RV inputs in RV_NAMES order. h1 / m1: O/H/L/C on the hourly grid t0h + i h and on the minute grid aligned to it
    (minute 60 i .. 60 i + 59 = hour i); origins_h = hour index of origin t (inputs use hours < origins_h)."""
    pk1, gk1 = _bars_var(h1["open"], h1["high"], h1["low"], h1["close"])
    ok1 = np.isfinite(pk1) & np.isfinite(gk1)
    pkm, gkm = _bars_var(m1["open"], m1["high"], m1["low"], m1["close"])
    okm = np.isfinite(pkm) & np.isfinite(gkm)
    pkm_h = np.where(okm, pkm, 0).reshape(nh, 60).sum(1)
    gkm_h = np.where(okm, gkm, 0).reshape(nh, 60).sum(1)
    cm_h = okm.reshape(nh, 60).sum(1).astype(float)
    s2 = s.astype(np.float64) ** 2
    out = []
    for src in ("h1", "m1"):
        for est in ("pk", "gk"):
            for w in (1, 4, 24):
                if src == "h1":
                    x = np.where(ok1, pk1 if est == "pk" else gk1, 0.0)
                    sx, sn = _trail(x, ok1.astype(float), w, math.ceil(0.9 * w))
                    v = sx / sn  # per-hour variance
                else:
                    x = pkm_h if est == "pk" else gkm_h
                    sx, sn = _trail(x, cm_h, w, 0.9 * 60 * w)
                    v = 60.0 * sx / sn
                vv = v[origins_h]
                with np.errstate(all="ignore"):
                    f = np.log(np.maximum(vv, 1e-30) / s2)
                out.append(np.where(np.isfinite(vv), np.clip(f, -8, 8), np.nan))
    return np.stack(out, 1).astype(np.float32)


def _minute_source(sym: str, seg: str, start, end) -> pl.DataFrame:
    from ai_trader.research.fpt import kline1m as K

    if seg == "is":
        return K.load(sym, start, end).select("event_ts", "open", "high", "low", "close")
    p = C.root().parent / "ix" / "raw" / "k1m" / f"{sym}.parquet"
    lo = pl.lit(start).cast(pl.Datetime("us", "UTC"))
    hi = pl.lit(end).cast(pl.Datetime("us", "UTC"))
    df = (pl.scan_parquet(p).with_columns(pl.col("event_ts").cast(pl.Datetime("us", "UTC")))
          .filter((pl.col("event_ts") >= lo) & (pl.col("event_ts") < hi)).select("event_ts", "open", "high", "low", "close").collect())
    return df.unique("event_ts", keep="last").sort("event_ts")


def build(seg: str = "is") -> Path:
    """1m first-passage labels (fu, fd, fm, c0 ok) and the 12 RV inputs for every row of data_{seg}.npz (row order kept)."""
    from datetime import timedelta

    from ai_trader.research.fpt.labels import lake_bars
    from ai_trader.storage.lake import Lake

    out_p = cache() / f"s3_{seg}.npz"
    if out_p.is_file():
        return out_p
    if seg == "ho":
        C.log_holdout_access("FPT S3 stage B: 1m first-passage labels and RV inputs at clean_holdout origins (IX 1m files, lake 1h)")
    if not (cache() / f"data_{seg}.npz").is_file():
        S.build_data(seg)
    z = np.load(cache() / f"data_{seg}.npz", allow_pickle=False)
    ts, sym = z["ts"], z["sym"]
    del z
    n = len(ts)
    folder = "labels_h" if seg == "is" else "labels_ho"
    syms = [str(x) for x in (C.load_panel_is(("ts", "symbols")) if seg == "is" else C.load_panel_holdout(("symbols",)))["symbols"]]
    RV = np.full((n, len(RV_NAMES)), np.nan, dtype=np.float32)
    FU = np.zeros((n, len(PAIRS)), dtype=np.int16)
    FD = np.zeros((n, len(PAIRS)), dtype=np.int16)
    FM = np.full(n, 9999, dtype=np.int16)
    C0 = np.zeros(n, dtype=bool)
    lake = Lake()
    try:
        lake.con.execute("SET memory_limit = '350MB'")
    except Exception:  # noqa: BLE001
        pass
    end = C.KNOWLEDGE_CUTOFF if seg == "is" else C.HO_END
    log = {}
    for j, s_ in enumerate(syms):
        rows = np.flatnonzero(sym == j)
        if not len(rows) or s_ in C.EXCLUDED:
            continue
        t1 = time.time()
        lab = pl.read_parquet(C.sub(folder) / f"{s_}.parquet", columns=["ts", "s", "lf1", "lf4", "lf24"])
        m = pl.DataFrame({"ts": ts[rows]}).join(lab, on="ts", how="left")
        s = m["s"].to_numpy().astype(np.float64)
        lf = np.stack([m["lf1"].to_numpy(), m["lf4"].to_numpy(), m["lf24"].to_numpy()], -1).astype(np.float64)
        sig = {h: C.sig_h(s, lf, h) for h in C.H_HOURS}
        hb_all = lake_bars(s_, "1h", lake, end=end)
        nmiss = 0
        c0bad = 0
        allrows, s_all, sig_all = rows, s, sig
        tsr = ts[allrows]
        blk = (tsr - tsr.min()) // (90 * C.DAY)
        for bk in np.unique(blk):
            sel = np.flatnonzero(blk == bk)
            rows = allrows[sel]
            s = s_all[sel]
            sig = {h: v[sel] for h, v in sig_all.items()}
            t_first, t_last = int(ts[rows].min()), int(ts[rows].max())
            t0h = t_first - 25 * C.HOUR
            nh = int((t_last + 25 * C.HOUR - t0h) // C.HOUR)
            start = C.dt_utc(t0h)
            stop = min(C.dt_utc(t0h + nh * C.HOUR), end + timedelta(0))
            mdf = _minute_source(s_, seg, start, stop)
            m1 = _grid_1m(mdf, t0h, nh * 60)
            del mdf
            h1 = _hour_grid(hb_all.filter((pl.col("t") >= t0h) & (pl.col("t") < t0h + nh * C.HOUR)), t0h, nh)
            oh = ((ts[rows] - t0h) // C.HOUR).astype(np.int64)
            RV[rows] = rv_features(h1, m1, t0h, nh, oh, s)
            with np.errstate(all="ignore"):
                lh, ll, lc = np.log(m1["high"]), np.log(m1["low"]), np.log(m1["close"])
            del m1
            i0 = oh * 60
            c0 = lc[i0 - 1]
            ok = np.isfinite(c0) & np.isfinite(s)
            fu, fd, fm = first_passage_1m(lh, ll, i0, np.where(ok, c0, 0.0), sig)
            FU[rows], FD[rows], FM[rows], C0[rows] = fu, fd, fm, ok
            nmiss += int((fm < 9999).sum())
            c0bad += int((~ok).sum())
            del h1, lh, ll, lc
        rows = allrows
        log[s_] = {"rows": int(len(rows)), "sec": round(time.time() - t1, 1), "c0_missing": c0bad, "rows_with_missing_minute": nmiss}
        print(seg, s_, log[s_], flush=True)
        del hb_all
    np.savez(out_p, rv=RV, fu=FU, fd=FD, fm=FM, c0ok=C0, rv_names=np.array(RV_NAMES))
    C.write_json(C.sub("out") / f"s3_build_{seg}.json", log)
    return out_p


def _hour_grid(hb: pl.DataFrame, t0h: int, nh: int) -> dict[str, np.ndarray]:
    from ai_trader.research.fpt.labels import on_grid

    return on_grid(hb, t0h, nh, C.HOUR)


def load_s3(seg: str) -> dict:
    z = np.load(cache() / f"s3_{seg}.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


# ====================================================================== data views


def data_with(seg: str, rv: bool = False, drop: tuple[str, ...] = (), keys: tuple[str, ...] | None = None) -> dict:
    """The cached data_{seg}.npz arrays (only `keys` + X / names / ts when given; np.load is lazy per array) with the RV
    inputs appended (float16) and / or input columns dropped."""
    f = cache() / f"data_{seg}.npz"
    if not f.is_file():
        S.build_data(seg)
    z = np.load(f, allow_pickle=False)
    want = z.files if keys is None else sorted({*keys, "X", "names", "ts"})
    d = {k: z[k] for k in want}
    del z
    names = [str(x) for x in d["names"]]
    X = d["X"]
    if drop:
        keep = [i for i, nm in enumerate(names) if nm not in drop]
        X = X[:, keep]
        names = [names[i] for i in keep]
    if rv:
        r = load_s3(seg)["rv"]
        X = np.concatenate([X, r.astype(np.float16)], 1)
        names = names + list(RV_NAMES)
    d["X"], d["names"] = X, np.array(names)
    return d


def arrays(seg: str, keys: tuple[str, ...]) -> dict:
    z = np.load(cache() / f"data_{seg}.npz", allow_pickle=False)
    return {k: z[k] for k in keys}


LIN_KEYS = ("Y", "zt")
NET_KEYS = ("Y", "E", "Dn", "zq", "zt")


# ====================================================================== GLM-FP (multinomial first-passage, censored)


def fp_offsets(tf: dict) -> np.ndarray:
    """(15, 7) log class probabilities of the driftless t-mixture model per pair (exit split 1/2 : 1/2, variance linear in
    time inside the window)."""
    out = np.zeros((len(PAIRS), NCLS))
    for p, (k, h) in enumerate(PAIRS):
        nu, c = tf[h]["nu"], tf[h]["c"]
        S_ = [1.0] + [float(A.p_noexit_t(np.array(k / math.sqrt(f)), nu, c, m=200)) for f in SUBF]
        ex = [max(S_[i] - S_[i + 1], 1e-9) for i in range(3)]
        pr = np.array([max(S_[-1], 1e-9), *[e / 2 for e in ex], *[e / 2 for e in ex]])
        out[p] = np.log(pr / pr.sum())
    return out


def allowed(cls: np.ndarray) -> np.ndarray:
    """(n, 7) 0/1 matrix of the classes consistent with each observation (censored rows allow up_j and down_j)."""
    n = len(cls)
    T = np.zeros((n, NCLS), dtype=np.float32)
    ex = (cls >= 0) & (cls <= 6)
    T[np.flatnonzero(ex), cls[ex]] = 1
    ce = cls >= 7
    j = cls[ce] - 7
    T[np.flatnonzero(ce), 1 + j] = 1
    T[np.flatnonzero(ce), 4 + j] = 1
    return T


def fit_mnl(X: np.ndarray, T: np.ndarray, off: np.ndarray, l2: float = FP_L2, maxiter: int = 200) -> np.ndarray:
    """argmin -mean log(sum_c T_c softmax(off + X W + b)_c) + l2/2 |W|^2. X float32 (n, p). Returns theta ((p + 1) x 7)."""
    n, p = X.shape
    off = off.astype(np.float64)

    def f(th):
        Wt = th.reshape(p + 1, NCLS)
        z = (X @ Wt[:p].astype(np.float32)).astype(np.float64) + Wt[p] + off
        lse = special.logsumexp(z, axis=1)
        zt = np.where(T > 0, z, -np.inf)
        lst = special.logsumexp(zt, axis=1)
        pr = np.exp(z - lse[:, None])
        q = np.where(T > 0, np.exp(z - lst[:, None]), 0.0)
        g = (pr - q).astype(np.float32)
        gW = (X.T @ g).astype(np.float64) / n + l2 * Wt[:p]
        gb = g.mean(0).astype(np.float64)
        val = float((lse - lst).mean()) + 0.5 * l2 * float((Wt[:p] ** 2).sum())
        return val, np.concatenate([gW.ravel(), gb])

    r = optimize.minimize(f, np.zeros((p + 1) * NCLS), jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
    return r.x.reshape(p + 1, NCLS)


def nll_mnl(th: np.ndarray, X: np.ndarray, T: np.ndarray, off: np.ndarray) -> np.ndarray:
    p = X.shape[1]
    z = (X @ th[:p].astype(np.float32)).astype(np.float64) + th[p] + off
    lse = special.logsumexp(z, axis=1)
    lst = special.logsumexp(np.where(T > 0, z, -np.inf), axis=1)
    return lse - lst


def nll_const(logp: np.ndarray, T: np.ndarray) -> np.ndarray:
    return -np.log(np.maximum((T * np.exp(logp)[None, :]).sum(1), 1e-300))


def fit_glm_fp(d: dict, cls: np.ndarray, fit: np.ndarray, val: np.ndarray, tf: dict) -> dict:
    st = S.standardise_stats(d["X"], fit)
    off = fp_offsets(tf)
    rows = np.flatnonzero(fit | val)
    Xa = S.apply_std(d["X"], st, rows)
    th = []
    for p in range(len(PAIRS)):
        ok = cls[rows, p] >= 0
        Xp = Xa if ok.all() else Xa[ok]
        th.append(fit_mnl(Xp, allowed(cls[rows[ok], p]), np.broadcast_to(off[p], (int(ok.sum()), NCLS))))
        del Xp
    return {"st": st, "off": off, "th": np.array(th)}


def pred_fp_nll(m: dict, d: dict, cls: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """(len(idx), 15) per-pair NLL (NaN where the pair is unknown)."""
    out = np.full((len(idx), len(PAIRS)), np.nan, dtype=np.float32)
    for a in range(0, len(idx), 50_000):
        ii = idx[a:a + 50_000]
        Xs = S.apply_std(d["X"], m["st"], ii)
        for p in range(len(PAIRS)):
            ok = cls[ii, p] >= 0
            if ok.any():
                o = np.broadcast_to(m["off"][p], (int(ok.sum()), NCLS))
                out[a + np.flatnonzero(ok), p] = nll_mnl(m["th"][p], Xs[ok], allowed(cls[ii[ok], p]), o)
    return out


def analytic_fp_nll(tf: dict, cls: np.ndarray, idx: np.ndarray) -> np.ndarray:
    off = fp_offsets(tf)
    out = np.full((len(idx), len(PAIRS)), np.nan, dtype=np.float32)
    for p in range(len(PAIRS)):
        ok = cls[idx, p] >= 0
        out[np.flatnonzero(ok), p] = nll_const(off[p], allowed(cls[idx[ok], p]))
    return out


def fps_rows(L: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        return np.nanmean(L.astype(np.float64), axis=1)


# ====================================================================== stage A: linear models


def stageA_linear() -> None:
    ts = np.load(cache() / "data_is.npz", allow_pickle=False)["ts"]
    n = len(ts)
    sub = S.subsample(n)
    fl = S.folds(ts)
    s3 = load_s3("is")
    cls = fp_classes(s3["fu"], s3["fd"], s3["fm"], s3["c0ok"])
    np.save(cache("stageA", "fp_cls") / "cls.npy", cls)
    views = {"glm_lrv": ("rv", ()), "glm_l1h": (None, DROP_1H), "glm_fp": (None, ()), "glm_fprv": ("rv", ())}
    for key, (rv, drop) in views.items():
        d = data_with("is", rv=bool(rv), drop=drop, keys=LIN_KEYS)
        for k, fit, val, test in fl:
            p = cache("stageA", key) / f"fold{k}.npy"
            if p.is_file():
                continue
            fit_s, val_s, ti = fit & sub, val & sub, np.flatnonzero(test)
            t0 = time.time()
            tf = S.fit_at(d, fit_s)
            if key.startswith("glm_fp"):
                m = fit_glm_fp(d, cls, fit_s, val_s, tf)
                P = pred_fp_nll(m, d, cls, ti)
                info = {}
                if key == "glm_fp":
                    np.save(cache("stageA", "fp_at") / f"fold{k}.npy", analytic_fp_nll(tf, cls, ti))
            else:
                m = S.fit_glm_l(d, fit_s, val_s, tf)
                P = S.pred_glm_l(m, d, ti)
                info = {"l2": m["l2"]}
            np.save(p, P.astype(np.float32))
            C.write_json(p.with_suffix(".json"), {"fold": k, "sec": round(time.time() - t0, 1), "n_inputs": int(d["X"].shape[1]), **info})
            print(key, "fold", k, round(time.time() - t0, 1), "s", flush=True)
        del d


def oof_fp(key: str, n: int, fl) -> np.ndarray | None:
    P = np.full((n, len(PAIRS)), np.nan, dtype=np.float32)
    for k, _f, _v, test in fl:
        f = cache("stageA", key) / f"fold{k}.npy"
        if not f.is_file():
            return None
        P[np.flatnonzero(test)] = np.load(f)
    return P


# ====================================================================== S2b, isotonic, student


def isotonic_maps(Pv: np.ndarray, Yv: np.ndarray) -> list:
    from sklearn.isotonic import IsotonicRegression

    maps = []
    for c in range(Pv.shape[1]):
        ok = np.isfinite(Yv[:, c])
        ir = IsotonicRegression(y_min=1e-4, y_max=1 - 1e-4, out_of_bounds="clip")
        ir.fit(Pv[ok, c].astype(np.float64), Yv[ok, c].astype(np.float64))
        maps.append((ir.X_thresholds_.astype(np.float64), ir.y_thresholds_.astype(np.float64)))
    return maps


def apply_maps(P: np.ndarray, maps: list) -> np.ndarray:
    out = np.empty_like(P, dtype=np.float32)
    for c, (x, y) in enumerate(maps):
        out[:, c] = np.clip(np.interp(P[:, c].astype(np.float64), x, y), 1e-4, 1 - 1e-4)
    return out


def s2b_inputs() -> tuple[bool, str]:
    """Reference for H-FPT-18 (decided on stage-A numbers only): GLM-L+RV iff H-FPT-16 passes stage A under the Bonferroni
    bound 7 x p < 0.05 (>= its Holm-adjusted p in fpt_s3) -- see the 2026-12-07 diary decision."""
    js = C.sub("out") / "s3_gate.json"
    if not js.is_file():
        raise RuntimeError("run `testA gate` first (H-FPT-16 stage A decides the S2b reference)")
    g = json.loads(js.read_text(encoding="utf-8"))
    return bool(g["h16_pass"]), ("glm_lrv" if g["h16_pass"] else "glm_l")


def _save_net(net, st, cfg, path: Path) -> None:
    import torch

    torch.save({"state": net.state_dict(), "cfg": cfg, "mu": st[0], "sd": st[1]}, path)


def _load_net(path: Path, n_in: int):
    import torch

    blob = torch.load(path, weights_only=False)
    net = S.net_class()(n_in, blob["cfg"])
    net.load_state_dict(blob["state"])
    net.eval()
    return net, (blob["mu"], blob["sd"])


def stageA_s2b() -> None:
    import torch

    torch.set_num_threads(2)
    rv, _ref = s2b_inputs()
    d = data_with("is", rv=rv, keys=NET_KEYS)
    n = len(d["ts"])
    sub = S.subsample(n)
    for k, fit, val, test in S.folds(d["ts"]):
        fit_s, val_s, ti, vi = fit & sub, val & sub, np.flatnonzero(test), np.flatnonzero(val & sub)
        st = S.standardise_stats(d["X"], fit_s)
        for seed in S2B_SEEDS:
            p = cache("stageA", "s2b") / f"fold{k}_seed{seed}.npy"
            if p.is_file():
                continue
            t0 = time.time()
            r = S.train_imp(d, fit_s, val_s, S2B_CFG, seed, st)
            np.save(p, S.net_predict(r["net"], d, st, ti).astype(np.float32))
            np.save(p.with_name(f"fold{k}_seed{seed}_val.npy"), S.net_predict(r["net"], d, st, vi).astype(np.float32))
            _save_net(r["net"], st, S2B_CFG, p.with_suffix(".pt"))
            C.write_json(p.with_suffix(".json"), {"fold": k, "seed": seed, "sec": round(time.time() - t0, 1), "path": r["path"],
                                                  "within_0.1pct_of_dense": r["within_0.1pct_of_dense"], "rv_inputs": rv})
            print("s2b fold", k, "seed", seed, round(time.time() - t0, 1), "s", flush=True)
    del d
    import gc

    gc.collect()
    finish_s2b_oof()


def finish_s2b_oof() -> None:
    d = arrays("is", ("ts", "Y"))
    n = len(d["ts"])
    sub = S.subsample(n)
    raw = np.full((n, 30), np.nan, dtype=np.float32)
    cal = np.full((n, 30), np.nan, dtype=np.float32)
    for k, _fit, val, test in S.folds(d["ts"]):
        ti, vi = np.flatnonzero(test), np.flatnonzero(val & sub)
        fs = [cache("stageA", "s2b") / f"fold{k}_seed{s}.npy" for s in S2B_SEEDS]
        if not all(f.is_file() for f in fs):
            return
        Pt = sum(np.load(f) for f in fs) / len(fs)
        Pv = sum(np.load(f.with_name(f"fold{k}_seed{s}_val.npy")) for s, f in zip(S2B_SEEDS, fs)) / len(fs)
        maps = isotonic_maps(Pv, d["Y"][vi].astype(np.float32))
        raw[ti], cal[ti] = Pt, apply_maps(Pt, maps)
    np.save(cache("stageA", "s2b") / "oof_raw.npy", raw)
    np.save(cache("stageA", "s2b") / "oof_cal.npy", cal)


def teacher_probs(d: dict, k: int, rows: np.ndarray, vi: np.ndarray, stage: str = "stageA") -> np.ndarray:
    """Calibrated S2b ensemble probabilities of fold k (stage A) / the stage-B ensemble on `rows`."""
    n_in = d["X"].shape[1]
    pre = f"fold{k}_" if stage == "stageA" else ""
    folder = cache(stage, "s2b")
    Ps, Pv = [], []
    for s in S2B_SEEDS:
        net, st = _load_net(folder / f"{pre}seed{s}.pt", n_in)
        Ps.append(S.net_predict(net, d, st, rows))
        Pv.append(S.net_predict(net, d, st, vi))
    maps = isotonic_maps(np.mean(Pv, 0), d["Y"][vi].astype(np.float32))
    return apply_maps(np.mean(Ps, 0), maps)


def train_student(d, fit, val, soft_rows: np.ndarray, soft: np.ndarray, seed: int, st, rounds: int = 5, frac: float = 0.3,
                  rewind_step: int = 200, max_epochs: int = 8, patience: int = 2, batch: int = 1024):
    """s12.train_imp with the distillation loss 0.5 x interval-censored label NLL + 0.5 x Bernoulli CE to the teacher's 30
    calibrated probabilities (soft, rows soft_rows). Same IMP / rewind / early-stopping schedule."""
    import torch

    from ai_trader.research.fpt.hazard import interval_nll_torch

    torch.manual_seed(seed)
    torch.set_num_threads(2)
    pos = np.full(len(d["ts"]), -1, dtype=np.int64)
    pos[soft_rows] = np.arange(len(soft_rows))
    net = S.net_class()(d["X"].shape[1], STUDENT_CFG)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    fi, vi = np.flatnonzero(fit), np.flatnonzero(val)
    rng = np.random.default_rng(seed)
    masks = {k: torch.ones_like(v) for k, v in S._trunk_params(net).items()}
    rewind, step, states, path = None, 0, {}, []
    Yv = d["Y"][vi]

    def loss_fn(out, e, q):
        ok = e >= 0
        nll = interval_nll_torch(out["Lam"], e.long().clamp_min(0), len(S.GRID))
        l1 = (nll * ok).sum() / ok.sum().clamp_min(1)
        p = out["p30"]
        l2 = -(q * torch.log(p) + (1 - q) * torch.log(1 - p)).mean()
        return 0.5 * l1 + 0.5 * l2

    for r in range(rounds + 1):
        if r > 0:
            net.load_state_dict(states[r - 1])
            tp = S._trunk_params(net)
            alive = torch.cat([tp[k].detach().abs()[masks[k] > 0] for k in tp])
            thr = torch.quantile(alive, frac)
            masks = {k: ((tp[k].detach().abs() > thr) & (masks[k] > 0)).float() for k in tp}
            net.load_state_dict(rewind)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
            with torch.no_grad():
                for k, v in S._trunk_params(net).items():
                    v.mul_(masks[k])
        best, best_state, bad, ep_used = np.inf, None, 0, 0
        for ep in range(max_epochs):
            net.train()
            rng.shuffle(fi)
            for a in range(0, len(fi), batch):
                i = fi[a:a + batch]
                out = net(torch.tensor(S.apply_std(d["X"], st, i)), torch.tensor(d["Dn"][i]))
                loss = loss_fn(out, torch.tensor(d["E"][i]), torch.tensor(soft[pos[i]].astype(np.float32)))
                opt.zero_grad()
                loss.backward()
                opt.step()
                if r > 0:
                    with torch.no_grad():
                        for k, v in S._trunk_params(net).items():
                            v.mul_(masks[k])
                step += 1
                if r == 0 and step == rewind_step:
                    rewind = {k: v.clone() for k, v in net.state_dict().items()}
            vl = float(S.tls_rows(S.net_predict(net, d, st, vi), Yv).mean())
            ep_used = ep + 1
            if vl < best - 1e-6:
                best, best_state, bad = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= patience:
                    break
        if rewind is None:
            rewind = {k: v.clone() for k, v in net.state_dict().items()}
        states[r] = best_state
        net.load_state_dict(best_state)
        alive_n = sum(float(m.sum()) for m in masks.values())
        tot = sum(m.numel() for m in masks.values())
        path.append({"round": r, "sparsity": 1 - alive_n / tot, "val_tls": best, "epochs": ep_used})
    net.load_state_dict(states[rounds])
    return net, path


def stageA_student() -> None:
    g = json.loads((C.sub("out") / "s3_gate.json").read_text(encoding="utf-8"))
    if not g.get("h18_pass"):
        print("H-FPT-18 did not pass stage A: H-FPT-20 not run (registered rule)", flush=True)
        return
    rv, _ = s2b_inputs()
    d = data_with("is", rv=rv, keys=NET_KEYS)
    n = len(d["ts"])
    sub = S.subsample(n)
    raw = np.full((n, 30), np.nan, dtype=np.float32)
    cal = np.full((n, 30), np.nan, dtype=np.float32)
    for k, fit, val, test in S.folds(d["ts"]):
        p = cache("stageA", "student") / f"fold{k}.npy"
        fit_s, val_s, ti, vi = fit & sub, val & sub, np.flatnonzero(test), np.flatnonzero(val & sub)
        if not p.is_file():
            t0 = time.time()
            st = S.standardise_stats(d["X"], fit_s)
            fr = np.flatnonzero(fit_s)
            soft = teacher_probs(d, k, fr, vi)
            net, path = train_student(d, fit_s, val_s, fr, soft, 0, st)
            np.save(p, S.net_predict(net, d, st, ti).astype(np.float32))
            np.save(p.with_name(f"fold{k}_val.npy"), S.net_predict(net, d, st, vi).astype(np.float32))
            _save_net(net, st, STUDENT_CFG, p.with_suffix(".pt"))
            C.write_json(p.with_suffix(".json"), {"fold": k, "sec": round(time.time() - t0, 1), "path": path})
            print("student fold", k, round(time.time() - t0, 1), "s", flush=True)
        Pt, Pv = np.load(p), np.load(p.with_name(f"fold{k}_val.npy"))
        raw[ti] = Pt
        cal[ti] = apply_maps(Pt, isotonic_maps(Pv, d["Y"][vi].astype(np.float32)))
    np.save(cache("stageA", "student") / "oof_raw.npy", raw)
    np.save(cache("stageA", "student") / "oof_cal.npy", cal)


# ====================================================================== statistics


def oof_at(n: int, fl) -> np.ndarray | None:
    """Out-of-fold ANALYTIC-T probabilities rebuilt from the S1-S2 fold fits (the fold arrays were compacted away)."""
    P = np.full((n, 30), np.nan, dtype=np.float32)
    for k, _f, _v, test in fl:
        f = cache("stageA", "at") / f"fold{k}.json"
        if not f.is_file():
            return None
        tf = {int(h): v for h, v in json.loads(f.read_text(encoding="utf-8"))["tfit"].items()}
        P[np.flatnonzero(test)] = S.p_at(tf).astype(np.float32)[None, :]
    return P


def ece_by_h(P: np.ndarray, Y: np.ndarray, nb: int = 10) -> dict[str, float]:
    out = {}
    for hi, h in enumerate(C.H_HOURS):
        cs = list(range(hi * 10, hi * 10 + 10))
        p = P[:, cs].astype(np.float64).ravel()
        y = Y[:, cs].astype(np.float64).ravel()
        ok = np.isfinite(p) & np.isfinite(y)
        p, y = p[ok], y[ok]
        o = np.argsort(p, kind="stable")
        e = 0.0
        for b in np.array_split(o, nb):
            e += len(b) / len(p) * abs(p[b].mean() - y[b].mean())
        out[f"{h}h"] = e
    return out


def one(stat: dict, raw_p: float) -> dict:
    from ai_trader.research.nne.validity import deflated_t

    t = -stat["t"]
    return deflated_t(t, [t], n_eff=1) | {"p_raw": raw_p}


def stats_stageA(final: bool = True) -> dict:
    """Stage-A statistics of every hypothesis whose models exist; Holm over fpt_s3 (p = 1 where not run) when final."""
    d = arrays("is", ("ts", "Y"))
    ts, Y, n = d["ts"], d["Y"], len(d["ts"])
    fl = S.folds(ts)
    tls, ece, viol = {}, {}, {}
    P = oof_at(n, fl)
    if P is not None:
        tls["at"] = S.tls_rows(P, Y)
        ece["at"] = ece_by_h(P, Y)
    for key in ("glm_l", "glm_lrv", "glm_l1h"):
        P = S.oof(key, n, fl)
        if P is not None:
            tls[key] = S.tls_rows(P, Y)
            ece[key] = ece_by_h(P, Y)
            viol[key] = S.violations(P)
    for key in ("s2b", "student"):
        for kind in ("raw", "cal"):
            f = cache("stageA", key) / f"oof_{kind}.npy"
            if f.is_file():
                P = np.load(f)
                tls[f"{key}_{kind}"] = S.tls_rows(P, Y)
                ece[f"{key}_{kind}"] = ece_by_h(P, Y)
                viol[f"{key}_{kind}"] = S.violations(P)
    fps = {}
    for key in ("glm_fp", "glm_fprv", "fp_at"):
        L = oof_fp(key, n, fl)
        if L is not None:
            fps[key] = fps_rows(L)
            fps[key + "_by_h"] = {f"{h}h": float(np.nanmean(L[:, [i for i, (_k, hh) in enumerate(PAIRS) if hh == h]])) for h in C.H_HOURS}
    res = {"updated": C.utc_now(), "n_rows": n, "mean_tls": {k: float(v.mean()) for k, v in tls.items()}, "ece": ece,
           "violations": viol, "mean_fps": {k: (float(np.nanmean(v)) if isinstance(v, np.ndarray) else v) for k, v in fps.items()}}
    T = {}
    if {"glm_lrv", "glm_l"} <= set(tls):
        st = S.paired(tls["glm_lrv"] - tls["glm_l"], ts)
        T["H-FPT-16"] = {"stat": st, "p": st["p"], "p_contra": st["p_contra"], "deflated": one(st, st["p"])}
    if {"glm_fp", "glm_fprv"} <= set(fps):
        ok = np.isfinite(fps["glm_fp"]) & np.isfinite(fps["glm_fprv"])
        st = S.paired(np.where(ok, fps["glm_fprv"] - fps["glm_fp"], np.nan), ts)
        T["H-FPT-17"] = {"stat": st, "p": st["p"], "p_contra": st["p_contra"], "deflated": one(st, st["p"]),
                         "rows_with_known_pair": int(ok.sum())}
    gate = json.loads((C.sub("out") / "s3_gate.json").read_text(encoding="utf-8")) if (C.sub("out") / "s3_gate.json").is_file() else None
    if gate and "s2b_cal" in tls:
        ref = gate["ref"]
        a = S.paired(tls["s2b_cal"] - (1 - MARGIN_18) * tls[ref], ts)
        b = S.paired(tls["s2b_cal"] - (1 - MARGIN_18) * tls["glm_l"], ts)
        c = S.paired(tls["s2b_cal"] - tls[ref], ts, "greater")
        T["H-FPT-18"] = {"vs_ref": a, "vs_glm_l": b, "ref": ref, "p": max(a["p"], b["p"]), "p_contra": c["p"],
                         "stat": {"mean": max(a["mean"], b["mean"]), "t": max(a["t"], b["t"])},
                         "deflated": one({"t": max(a["t"], b["t"])}, max(a["p"], b["p"]))}
        st = S.paired(tls["s2b_cal"] - tls["s2b_raw"], ts)
        T["H-FPT-19"] = {"stat": st, "p": st["p"], "p_contra": st["p_contra"], "deflated": one(st, st["p"])}
    if "student_cal" in tls and "s2b_cal" in tls:
        st = S.paired(tls["student_cal"] - (1 + MARGIN_20) * tls["s2b_cal"], ts)
        stc = S.paired(tls["student_cal"] - (1 + MARGIN_20) * tls["s2b_cal"], ts, "greater")
        T["H-FPT-20"] = {"stat": st, "p": st["p"], "p_contra": stc["p"], "deflated": one(st, st["p"]),
                         "gap_pct": float(100 * (tls["student_cal"].mean() / tls["s2b_cal"].mean() - 1))}
    if {"glm_l1h", "at"} <= set(tls):
        st = S.paired(tls["glm_l1h"] - tls["at"], ts)
        T["H-FPT-21"] = {"stat": st, "p": st["p"], "p_contra": st["p_contra"], "deflated": one(st, st["p"])}
    if {"glm_l1h", "glm_l"} <= set(tls):
        st = S.paired(tls["glm_l1h"] - (1 + MARGIN_22) * tls["glm_l"], ts)
        stc = S.paired(tls["glm_l1h"] - (1 + MARGIN_22) * tls["glm_l"], ts, "greater")
        T["H-FPT-22"] = {"stat": st, "p": st["p"], "p_contra": stc["p"], "deflated": one(st, st["p"]),
                         "gap_pct": float(100 * (tls["glm_l1h"].mean() / tls["glm_l"].mean() - 1))}
    res["tests"] = T
    if final:
        ps = [T[h]["p"] if h in T else 1.0 for h in HYPS]
        pc = [T[h]["p_contra"] if h in T else 1.0 for h in HYPS]
        hp, hc = S.holm(ps), S.holm(pc)
        for i, h in enumerate(HYPS):
            if h not in T:
                T[h] = {"run": False, "p": 1.0, "p_contra": 1.0}
            T[h].update({"holm_p": hp[i], "holm_p_contra": hc[i],
                         "pass": bool(T[h].get("run", True) and hp[i] < 0.05 and T[h]["deflated"]["p_deflated"] < 0.05)})
    if gate:
        res["gate"] = gate
    C.write_json(C.sub("out") / "s3_stageA.json", res)
    return res


def write_gate() -> dict:
    """Decide the S2b reference from H-FPT-16's stage-A p (Bonferroni bound over fpt_s3) BEFORE S2b is trained."""
    r = stats_stageA(final=False)
    t16 = r["tests"]["H-FPT-16"]
    g = {"ts": C.utc_now(), "h16_p": t16["p"], "h16_bonferroni_p": min(1.0, 7 * t16["p"]),
         "h16_pass": bool(min(1.0, 7 * t16["p"]) < 0.05 and t16["deflated"]["p_deflated"] < 0.05)}
    g["ref"] = "glm_lrv" if g["h16_pass"] else "glm_l"
    C.write_json(C.sub("out") / "s3_gate.json", g)
    return g


def write_gate18() -> dict:
    """H-FPT-20 runs only if H-FPT-18 passes stage A (Bonferroni bound 7 p < 0.05 and deflated p < 0.05)."""
    r = stats_stageA(final=False)
    g = json.loads((C.sub("out") / "s3_gate.json").read_text(encoding="utf-8"))
    t = r["tests"]["H-FPT-18"]
    g.update({"h18_p": t["p"], "h18_bonferroni_p": min(1.0, 7 * t["p"]),
              "h18_pass": bool(min(1.0, 7 * t["p"]) < 0.05 and t["deflated"]["p_deflated"] < 0.05), "ts18": C.utc_now()})
    C.write_json(C.sub("out") / "s3_gate.json", g)
    return g


# ====================================================================== stage B (one read per stage-A passer)


def stageB_models(keys: set[str]) -> dict:
    """Frozen in-sample refits scored on clean_holdout rows. Re-uses the S1-S2 stage-B predictions of GLM-L and ANALYTIC-T
    (identical frozen models)."""
    import torch

    torch.set_num_threads(2)
    out = {}
    for key in sorted(keys):
        p = cache("stageB") / f"s3_{key}.npy"
        if key in ("glm_l", "at"):
            out[key] = np.load(cache("stageB") / f"{key}.npy")
            continue
        if p.is_file():
            out[key] = np.load(p)
            continue
        rv = key in ("glm_lrv", "glm_fprv") or (key in ("s2b_raw", "s2b_cal", "student_cal") and s2b_inputs()[0])
        drop = DROP_1H if key == "glm_l1h" else ()
        dis, dho = data_with("is", rv=rv, drop=drop, keys=NET_KEYS), data_with("ho", rv=rv, drop=drop, keys=NET_KEYS)
        ts = dis["ts"]
        fit, val = S.stageB_split(ts)
        sub = S.subsample(len(ts))
        fit_s, val_s = fit & sub, val & sub
        allh = np.arange(len(dho["ts"]))
        tf = S.fit_at(dis, fit_s)
        t0 = time.time()
        if key == "glm_l1h":
            P = S.pred_glm_l(frozen_glm_l1h(), dho, allh)
        elif key == "glm_lrv":
            m = S.fit_glm_l(dis, fit_s, val_s, tf)
            P = S.pred_glm_l(m, dho, allh)
        elif key in ("glm_fp", "glm_fprv"):
            cls_is = fp_classes(*[load_s3("is")[k] for k in ("fu", "fd", "fm", "c0ok")])
            s3h = load_s3("ho")
            cls_ho = fp_classes(s3h["fu"], s3h["fd"], s3h["fm"], s3h["c0ok"])
            m = fit_glm_fp(dis, cls_is, fit_s, val_s, tf)
            P = pred_fp_nll(m, dho, cls_ho, allh)
            if key == "glm_fp":
                np.save(cache("stageB") / "s3_fp_at.npy", analytic_fp_nll(tf, cls_ho, allh))
        elif key in ("s2b_raw", "s2b_cal"):
            st = S.standardise_stats(dis["X"], fit_s)
            vi = np.flatnonzero(val_s)
            Ps, Pv = [], []
            for seed in S2B_SEEDS:
                f = cache("stageB", "s2b") / f"seed{seed}.pt"
                if not f.is_file():
                    r = S.train_imp(dis, fit_s, val_s, S2B_CFG, seed, st)
                    _save_net(r["net"], st, S2B_CFG, f)
                    C.write_json(f.with_suffix(".json"), {"path": r["path"]})
                net, st_ = _load_net(f, dis["X"].shape[1])
                Ps.append(S.net_predict(net, dho, st_, allh))
                Pv.append(S.net_predict(net, dis, st_, vi))
                print("stage B s2b seed", seed, flush=True)
            raw = np.mean(Ps, 0).astype(np.float32)
            cal = apply_maps(raw, isotonic_maps(np.mean(Pv, 0), dis["Y"][vi].astype(np.float32)))
            np.save(cache("stageB") / "s3_s2b_raw.npy", raw)
            np.save(cache("stageB") / "s3_s2b_cal.npy", cal)
            P = raw if key == "s2b_raw" else cal
        elif key == "student_cal":
            st = S.standardise_stats(dis["X"], fit_s)
            vi = np.flatnonzero(val_s)
            fr = np.flatnonzero(fit_s)
            soft = teacher_probs(dis, 0, fr, vi, stage="stageB")
            net, path = train_student(dis, fit_s, val_s, fr, soft, 0, st)
            _save_net(net, st, STUDENT_CFG, cache("stageB", "student") / "student.pt")
            P = apply_maps(S.net_predict(net, dho, st, allh), isotonic_maps(S.net_predict(net, dis, st, vi), dis["Y"][vi].astype(np.float32)))
        else:
            raise KeyError(key)
        np.save(p, P.astype(np.float32))
        print("stage B", key, round(time.time() - t0, 1), "s", flush=True)
        out[key] = P
    return out


def fdr_stream():
    from ai_trader.research.fpt.common import ChronoStream

    s = ChronoStream(C.sub("sealed") / "fdr_stream.jsonl")
    known = {r["id"] for r in s._rows() if r["ev"] == "register"}
    if not set(HYPS) <= known:
        s.register([h for h in HYPS if h not in known], generation=2)
    return s


def stageB() -> dict:
    A_ = json.loads((C.sub("out") / "s3_stageA.json").read_text(encoding="utf-8"))
    T = A_["tests"]
    out_p = C.sub("out") / "s3_stageB.json"
    res = json.loads(out_p.read_text(encoding="utf-8")) if out_p.is_file() else {"tests": {}}
    need = {"H-FPT-16": {"glm_lrv", "glm_l"}, "H-FPT-17": {"glm_fp", "glm_fprv"}, "H-FPT-18": {"s2b_cal", A_.get("gate", {}).get("ref", "glm_l"), "glm_l"},
            "H-FPT-19": {"s2b_cal", "s2b_raw"}, "H-FPT-20": {"student_cal", "s2b_cal"}, "H-FPT-21": {"glm_l1h", "at"},
            "H-FPT-22": {"glm_l1h", "glm_l"}}
    keys = set().union(*[need[h] for h in HYPS if T[h].get("pass")])
    P = {}
    if keys:
        if any(k.startswith("glm_fp") or k == "glm_lrv" or (k.startswith(("s2b", "student")) and s2b_inputs()[0]) for k in keys):
            build("ho")
        P = stageB_models(keys)
    dho = arrays("ho", ("ts", "Y")) if keys else None
    conf = {}
    if keys:
        tsh, Yh = dho["ts"], dho["Y"]
        tl = {k: S.tls_rows(v, Yh) for k, v in P.items() if not k.startswith("glm_fp")}
        fp = {k: fps_rows(v) for k, v in P.items() if k.startswith("glm_fp")}
        res.update({"n_rows": int(len(tsh)), "n_days": int(len(np.unique(tsh // C.DAY))),
                    "mean_tls": {k: float(v.mean()) for k, v in tl.items()},
                    "mean_fps": {k: float(np.nanmean(v)) for k, v in fp.items()},
                    "ece": {k: ece_by_h(v, Yh) for k, v in P.items() if not k.startswith("glm_fp")}})
        if (cache("stageB") / "s3_fp_at.npy").is_file():
            res["mean_fps"]["fp_at"] = float(np.nanmean(fps_rows(np.load(cache("stageB") / "s3_fp_at.npy"))))
        if T["H-FPT-16"].get("pass"):
            conf["H-FPT-16"] = (S.paired(tl["glm_lrv"] - tl["glm_l"], tsh), None)
        if T["H-FPT-17"].get("pass"):
            ok = np.isfinite(fp["glm_fp"]) & np.isfinite(fp["glm_fprv"])
            conf["H-FPT-17"] = (S.paired(np.where(ok, fp["glm_fprv"] - fp["glm_fp"], np.nan), tsh), None)
        if T["H-FPT-18"].get("pass"):
            ref = A_["gate"]["ref"]
            a = S.paired(tl["s2b_cal"] - (1 - MARGIN_18) * tl[ref], tsh)
            b = S.paired(tl["s2b_cal"] - (1 - MARGIN_18) * tl["glm_l"], tsh)
            conf["H-FPT-18"] = ({"vs_ref": a, "vs_glm_l": b, "p": max(a["p"], b["p"]), "mean": max(a["mean"], b["mean"])},
                                S.paired(tl["s2b_cal"] - tl[ref], tsh, "greater"))
        if T["H-FPT-19"].get("pass"):
            conf["H-FPT-19"] = (S.paired(tl["s2b_cal"] - tl["s2b_raw"], tsh), None)
        if T["H-FPT-20"].get("pass"):
            x = tl["student_cal"] - (1 + MARGIN_20) * tl["s2b_cal"]
            conf["H-FPT-20"] = (S.paired(x, tsh), S.paired(x, tsh, "greater"))
        if T["H-FPT-21"].get("pass"):
            conf["H-FPT-21"] = (S.paired(tl["glm_l1h"] - tl["at"], tsh), None)
        if T["H-FPT-22"].get("pass"):
            x = tl["glm_l1h"] - (1 + MARGIN_22) * tl["glm_l"]
            conf["H-FPT-22"] = (S.paired(x, tsh), S.paired(x, tsh, "greater"))
    if all(h in res["tests"] for h in HYPS):
        return res
    stream = fdr_stream()
    ps, pcs = [], []
    for h in HYPS:
        if h in conf:
            st_, stc = conf[h]
            ps.append(float(st_["p"]))
            pcs.append(float(stc["p"] if stc is not None else st_["p_contra"]))
        else:
            ps.append(1.0)
            pcs.append(1.0)
    hp, hc = S.holm(ps), S.holm(pcs)
    for i, h in enumerate(HYPS):
        ev = stream.test(h, ps[i])
        ins = T[h]
        ins_side = (ins.get("stat") or {}).get("mean", 1.0) < 0 if ins.get("run", True) else False
        if h in conf:
            verdict = "supports" if (ev["reject"] and hp[i] < 0.05 and ins_side) else ("contradicts" if hc[i] < 0.05 else "inconclusive")
        else:
            verdict = "inconclusive"
        res["tests"][h] = {"read": h in conf, "confirm": conf.get(h, (None,))[0], "p": ps[i], "holm_p": hp[i], "holm_p_contra": hc[i],
                           "lord_pp_alpha_t": ev["alpha_t"], "lord_pp_reject": ev["reject"], "verdict": verdict}
    C.write_json(out_p, res)
    return res


# ====================================================================== result rows


DATA_NOTE = ("FPT hourly origins on NNE's in-sample panel (universe L, 23 perps); touch labels from Bybit 1h bars, first-passage "
             "labels from Bybit 1m bars (backfill in-sample, IX 1m files clean_holdout); src/ai_trader/research/fpt/s3.py")


def record_rows(segment: str) -> None:
    from ai_trader.research import hypotheses as HY

    done = {(r["id"], r["segment"]) for r in HY.results() if r["id"] in HYPS}
    if segment == "llm_in_sample":
        T = json.loads((C.sub("out") / "s3_stageA.json").read_text(encoding="utf-8"))["tests"]
        for h in HYPS:
            t = T[h]
            if (h, segment) in done:
                continue
            if not t.get("run", True):
                HY.record(h, segment, "inconclusive", t, note="FPT S3: not run (registered precondition not met); p = 1 in Holm and LORD++",
                          data=DATA_NOTE)
                continue
            v = "supports" if t["pass"] else ("contradicts" if t["holm_p_contra"] < 0.05 else "inconclusive")
            HY.record(h, segment, v, t, data=DATA_NOTE,
                      note="FPT S3 stage A: purged blocked 5-fold CV on llm_in_sample, identical rows, daily paired score difference, "
                           "NW lag 5, one-sided; Holm in fpt_s3; deflation per hypothesis over its own grid (amendment A1, N = 1)")
    else:
        B = json.loads((C.sub("out") / "s3_stageB.json").read_text(encoding="utf-8"))["tests"]
        for h in HYPS:
            if (h, segment) in done or h not in B:
                continue
            t = B[h]
            note = ("FPT S3 stage B: frozen in-sample refit, one clean_holdout read (origins 2026-07-01 .. 2026-12-04 21:00); LORD++ "
                    "(FPT stream, amendment A1b) and Holm in fpt_s3") if t["read"] else \
                   "FPT S3: stage A did not pass (or not run), so clean_holdout was not read; enters LORD++ with p = 1"
            HY.record(h, segment, t["verdict"], t, note=note, data=DATA_NOTE)


# ====================================================================== frozen GLM-L/1h for the forward scorer


def model_dir() -> Path:
    from ai_trader.core.config import load

    p = load().root / "data" / "models" / "fpt"
    p.mkdir(parents=True, exist_ok=True)
    return p


def freeze() -> Path:
    """Fit and freeze the stage-B GLM-L/1h and t mixture on llm_in_sample rows only (no holdout row is touched)."""
    out = model_dir() / "glm_l1h_v1.json"
    if out.is_file():
        return out
    d = data_with("is", drop=DROP_1H, keys=LIN_KEYS)
    fit, val = S.stageB_split(d["ts"])
    sub = S.subsample(len(d["ts"]))
    tf = S.fit_at(d, fit & sub)
    m = S.fit_glm_l(d, fit & sub, val & sub, tf)
    return freeze_glm_l1h(m, tf, [str(x) for x in d["names"]], out)


def frozen_glm_l1h(path: Path | None = None) -> dict:
    js = json.loads((path or model_dir() / "glm_l1h_v1.json").read_text(encoding="utf-8"))
    return {"st": (np.array(js["mu"]), np.array(js["sd"])), "off": np.array(js["off"]), "th": np.array(js["theta"]), "js": js}


def freeze_glm_l1h(m: dict, tf: dict, names: list[str], out: Path) -> Path:
    """The stage-B GLM-L/1h (all in-sample rows, inner block = the last 15 % of in-sample days) and the stage-B t mixture."""
    js = {"version": "fpt-glm-l1h-v1", "created": C.utc_now(), "hypothesis": "H-FPT-21",
          "fit": "llm_in_sample rows (t + 24 h <= 2026-07-01), 1/3 subsample seed 20261112, inner block = last 15 % of in-sample days",
          "names": names, "mu": [float(x) for x in m["st"][0]], "sd": [float(x) for x in m["st"][1]],
          "theta": m["th"].tolist(), "l2": m["l2"], "off": [float(x) for x in m["off"]],
          "tfit": {str(h): {"nu": float(tf[h]["nu"]), "c": float(tf[h]["c"])} for h in C.H_HOURS},
          "targets": [f"{k:g}_{s_}_{h}" for (k, h) in PAIRS for s_ in C.SIDES], "k": list(C.K), "h": list(C.H_HOURS),
          "sector_levels": sorted({str(x)[4:] for x in names if str(x).startswith("sec_")})}
    out.write_text(json.dumps(js), encoding="utf-8", newline="\n")
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "build":
        build(sys.argv[2] if len(sys.argv) > 2 else "is")
    elif cmd == "linear":
        stageA_linear()
    elif cmd == "gate":
        print(json.dumps(write_gate(), indent=1, default=C._js))
    elif cmd == "s2b":
        stageA_s2b()
    elif cmd == "gate18":
        print(json.dumps(write_gate18(), indent=1, default=C._js))
    elif cmd == "student":
        stageA_student()
    elif cmd == "testA":
        print(json.dumps(stats_stageA(), indent=1, default=C._js)[:8000])
    elif cmd == "recordA":
        record_rows("llm_in_sample")
    elif cmd == "stageB":
        print(json.dumps(stageB(), indent=1, default=C._js)[:8000])
    elif cmd == "recordB":
        record_rows("clean_holdout")
    elif cmd == "freeze":
        print(freeze())
    _ = (stats, pl)
