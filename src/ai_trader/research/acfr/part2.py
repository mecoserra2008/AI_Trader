"""ACFR part 2: roughness H and long memory by regime (H-ACFR-6 / -7), long-lag within-regime ACF and the power-law decay
exponent, calibration moments for the single-H rough simulation null.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.acfr.part2 run      -> res/p2.json, p2_daily.npz
"""

from __future__ import annotations

import gc
import json
import math
import sys

import numpy as np

from ai_trader.research.acfr import data as D
from ai_trader.research.acfr import stats as S

RES = D.OUT / "res"
DS_DAY = np.arange(1, 21)
DS_HOUR = np.arange(2, 49)
DS_MONTH = np.arange(2, 25)
FAM_DAY = ("g2", "g7", "g3", "g4")
FAM_HOUR = ("g2", "g3", "g4", "g5", "g6", "g7")
NVAL = {"g2": 3, "g3": 2, "g4": 2, "g5": 2, "g6": 2, "g7": 2}
NDAY = int((D.CUTOFF_MS + 200 * S.DAY - D.T0_MS) // S.DAY) + 1
IS_DAYS = (D.T0_MS + np.arange(NDAY) * S.DAY) < D.CUTOFF_MS
SEGS = ("llm_in_sample", "clean_holdout")
NBOOT = 300
BLOCK_DAYS = 30
KLONG = {"1h": 168, "1d": 60}
ALPHA_K = (2, 72)


# ------------------------------------------------------------------ structure function by regime, per-day sums


def h_contrib(panel: list[dict], Ds: np.ndarray, fams: tuple[str, ...], step_ms: int, both: bool = False) -> dict:
    """{fam: (S[val, D, day], N[val, D, day])} of |x_{t+D} - x_t|^2 over origins t labelled val (both endpoints if
    both=True), day = origin day; increments must not cross the cutoff (origin and end in the same segment)."""
    out = {f: (np.zeros((NVAL[f], len(Ds), NDAY)), np.zeros((NVAL[f], len(Ds), NDAY))) for f in fams}
    allS, allN = np.zeros((1, len(Ds), NDAY)), np.zeros((1, len(Ds), NDAY))
    for a in panel:
        x, ts = a["x"], a["ts"]
        T = len(x)
        day = ((ts - D.T0_MS) // S.DAY).astype(np.int64)
        isd = ts < D.CUTOFF_MS
        for i, Dd in enumerate(Ds):
            o, e = x[: T - Dd], x[Dd:]
            ok = np.isfinite(o) & np.isfinite(e) & (isd[: T - Dd] == isd[Dd:])
            inc = np.where(ok, (e - o) ** 2, 0.0)
            dd = day[: T - Dd]
            allS[0, i] += np.bincount(dd, inc, minlength=NDAY)[:NDAY]
            allN[0, i] += np.bincount(dd, ok.astype(float), minlength=NDAY)[:NDAY]
            for f in fams:
                lab = a[f]
                Sf, Nf = out[f]
                for v in range(NVAL[f]):
                    m = ok & (lab[: T - Dd] == v)
                    if both:
                        m &= lab[Dd:] == v
                    if not m.any():
                        continue
                    Sf[v, i] += np.bincount(dd[m], inc[m], minlength=NDAY)[:NDAY]
                    Nf[v, i] += np.bincount(dd[m], minlength=NDAY)[:NDAY]
    out["all"] = (allS, allN)
    return out


def H_of(Sv: np.ndarray, Nv: np.ndarray, Ds: np.ndarray, days: np.ndarray) -> float:
    s, n = Sv[:, days].sum(1), Nv[:, days].sum(1)
    if n.min() < 200:
        return float("nan")
    return S.slope_H(s / n, Ds, 2.0)


def mbb_days(days_idx: np.ndarray, block: int, rng: np.random.Generator) -> np.ndarray:
    """Moving-block bootstrap of a set of day indices (blocks of consecutive days within the set)."""
    n = len(days_idx)
    nb = int(math.ceil(n / block))
    st = rng.integers(0, max(1, n - block + 1), nb)
    ix = (st[:, None] + np.arange(block)[None, :]).ravel()[:n]
    return days_idx[ix]


def regime_H(C: dict, Ds: np.ndarray, fams: tuple[str, ...], seed: int = 0, nboot: int = NBOOT) -> dict:
    """H per value and segment, range R, IS-argmax pair, moving-block bootstrap of the pair contrast (IS and HO)."""
    rng = np.random.default_rng(seed)
    res = {}
    for f in fams + ("all",):
        Sf, Nf = C[f]
        nv = Sf.shape[0]
        r = {}
        for seg in SEGS:
            days = np.flatnonzero(IS_DAYS if seg == SEGS[0] else ~IS_DAYS)
            days = days[Nf[:, 0, days].sum(0) > 0] if nv else days
            Hs = [H_of(Sf[v], Nf[v], Ds, days) for v in range(nv)]
            r[seg] = {"H": Hs, "n_min": [float(Nf[v][:, days].sum(1).min()) for v in range(nv)], "days": days}
        if f == "all" or nv < 2:
            res[f] = {seg: {"H": r[seg]["H"], "n_min": r[seg]["n_min"]} for seg in SEGS}
            continue
        Hi = np.array(r[SEGS[0]]["H"])
        fin = np.flatnonzero(np.isfinite(Hi))
        if len(fin) < 2:
            res[f] = {seg: {"H": r[seg]["H"], "n_min": r[seg]["n_min"]} for seg in SEGS}
            continue
        a, b = fin[np.argmax(Hi[fin])], fin[np.argmin(Hi[fin])]
        R = float(Hi[a] - Hi[b])
        boots = {}
        for seg in SEGS:
            days = r[seg]["days"]
            ds = []
            for _ in range(nboot):
                bd = mbb_days(days, BLOCK_DAYS, rng)
                ha = H_of(Sf[a], Nf[a], Ds, bd)
                hb = H_of(Sf[b], Nf[b], Ds, bd)
                ds.append(ha - hb)
            ds = np.array(ds)
            ds = ds[np.isfinite(ds)]
            d0 = r[seg]["H"][a] - r[seg]["H"][b] if np.isfinite(r[seg]["H"][a]) and np.isfinite(r[seg]["H"][b]) else float("nan")
            boots[seg] = {"diff": float(d0), "lo": float(np.percentile(ds, 2.5)) if len(ds) else None,
                          "hi": float(np.percentile(ds, 97.5)) if len(ds) else None,
                          "p_gt0": float(np.mean(ds <= 0)) if len(ds) else None,
                          "p_two": float(min(1.0, 2 * min(np.mean(ds <= 0), np.mean(ds >= 0)))) if len(ds) else None}
        res[f] = {seg: {"H": r[seg]["H"], "n_min": r[seg]["n_min"]} for seg in SEGS}
        res[f].update({"R_IS": R, "pair": [int(a), int(b)], "boot": boots})
    return res


# ------------------------------------------------------------------ panels


def panel_daily(syms=D.A20) -> list[dict]:
    out = []
    for s in syms:
        b = D.load(s, "1d", ("ts", "rv", "g2", "g3", "g4", "g7"))
        with np.errstate(divide="ignore", invalid="ignore"):
            x = 0.5 * np.log(b["rv"].astype(float))
        out.append({"sym": s, "ts": b["ts"], "x": x, **{f: b[f] for f in ("g2", "g3", "g4", "g7")}})
    return out


def panel_hourly(syms=D.A20, series: str = "lrv") -> list[dict]:
    out = []
    for s in syms:
        b = D.load(s, "1h", ("ts", "lrv", "r_ds", "g2", "g3", "g4", "g5", "g6", "g7"))
        x = 0.5 * b["lrv"].astype(float) if series == "lrv" else np.abs(b["r_ds"])
        out.append({"sym": s, "ts": b["ts"], "x": x, **{f: b[f] for f in FAM_HOUR}})
    return out


# ------------------------------------------------------------------ long-lag within-regime ACF and decay exponent


def long_acf(panel: list[dict], fams: tuple[str, ...], K: int) -> dict:
    """Daily sums A, B [fam-value, lag, day] of within-regime pairs (standardised per asset / value / segment)."""
    vals = [("all", 0)] + [(f, v) for f in fams for v in range(NVAL[f])]
    A = np.zeros((len(vals), K, NDAY), np.float64)
    B = np.zeros_like(A)
    for a in panel:
        x, ts = a["x"], a["ts"]
        isd = ts < D.CUTOFF_MS
        day = ((ts - D.T0_MS) // S.DAY).astype(np.int64)
        for iv, (f, v) in enumerate(vals):
            lab = np.where(np.isfinite(x), 0, -1) if f == "all" else a[f]
            ing = (lab == v) & np.isfinite(x)
            e = np.full(len(x), np.nan)
            for sm in (isd, ~isd):
                sel = ing & sm
                if sel.sum() > 30:
                    e[sel] = (x[sel] - x[sel].mean()) / x[sel].std()
            fin = np.isfinite(e)
            for k in range(1, K + 1):
                ok = fin[k:] & fin[:-k] & (isd[k:] == isd[:-k])
                if not ok.any():
                    continue
                p, q = e[k:][ok], e[:-k][ok]
                d = day[k:][ok]
                A[iv, k - 1] += np.bincount(d, p * q, minlength=NDAY)[:NDAY]
                B[iv, k - 1] += np.bincount(d, 0.5 * (p * p + q * q), minlength=NDAY)[:NDAY]
    return {"A": A, "B": B, "vals": [f"{f}:{v}" for f, v in vals]}


def alpha_of(rho: np.ndarray, k0: int, k1: int) -> float:
    k = np.arange(1, len(rho) + 1)
    m = (k >= k0) & (k <= min(k1, len(rho))) & np.isfinite(rho) & (rho > 0)
    if m.sum() < 5:
        return float("nan")
    return float(-np.polyfit(np.log(k[m]), np.log(rho[m]), 1)[0])


def decay_table(L: dict, k0: int, k1: int, seed: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    A, B = L["A"], L["B"]
    out = {}
    for seg in SEGS:
        days = np.flatnonzero(IS_DAYS if seg == SEGS[0] else ~IS_DAYS)
        days = days[B[0, 0, days] > 0]
        rows = {}
        for iv, nm in enumerate(L["vals"]):
            b = B[iv][:, days].sum(1)
            if b[0] <= 0:
                continue
            rho = A[iv][:, days].sum(1) / np.where(b > 0, b, np.nan)
            al = alpha_of(rho, k0, k1)
            bs = []
            for _ in range(200):
                bd = mbb_days(days, BLOCK_DAYS, rng)
                bb = B[iv][:, bd].sum(1)
                bs.append(alpha_of(A[iv][:, bd].sum(1) / np.where(bb > 0, bb, np.nan), k0, k1))
            bs = np.array(bs)
            bs = bs[np.isfinite(bs)]
            rows[nm] = {"alpha": al, "lo": float(np.percentile(bs, 2.5)) if len(bs) else None,
                        "hi": float(np.percentile(bs, 97.5)) if len(bs) else None,
                        "rho": [float(v) for v in rho[[0, 4, 23, 71, len(rho) - 1] if len(rho) > 71 else [0, 4, 9, 19, len(rho) - 1]]]}
        out[seg] = rows
    return out


# ------------------------------------------------------------------ token-month H / d (H-ACFR-7)


def month_of(ts: np.ndarray) -> np.ndarray:
    return ts.astype("datetime64[ms]").astype("datetime64[M]").astype(np.int64)


def monthly_table(syms=D.A20, nboot: int = 50, seed: int = 3) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    for s in syms:
        b = D.load(s, "1h", ("ts", "lrv", "r_ds", "g2", "g7"))
        mo = month_of(b["ts"])
        x_l = 0.5 * b["lrv"].astype(float)
        x_a = np.abs(b["r_ds"])
        for m in np.unique(mo):
            sel = np.flatnonzero(mo == m)
            xl = x_l[sel]
            if np.isfinite(xl).sum() < 600:
                continue
            xa = x_a[sel]
            ss, nn = S.struct_m(xl, DS_MONTH, 2.0)
            Hm = S.slope_H(ss / np.maximum(nn, 1), DS_MONTH)
            # within-month moving-block bootstrap variance of H (72 h blocks; increments kept inside each block)
            n = len(xl)
            Lb = 72
            cs, cn = [], []
            for Dd in DS_MONTH:
                c = np.full(n, 0.0)
                v = np.zeros(n)
                inc = (xl[Dd:] - xl[:-Dd]) ** 2
                ok = np.isfinite(inc)
                c[: n - Dd] = np.where(ok, inc, 0.0)
                v[: n - Dd] = ok
                cs.append(np.r_[0.0, np.cumsum(c)])
                cn.append(np.r_[0.0, np.cumsum(v)])
            hb = []
            nbk = int(math.ceil(n / Lb))
            for _ in range(nboot):
                st = rng.integers(0, n - Lb + 1, nbk)
                sb = np.array([np.sum(cs[i][st + Lb - Dd] - cs[i][st]) for i, Dd in enumerate(DS_MONTH)])
                nb_ = np.array([np.sum(cn[i][st + Lb - Dd] - cn[i][st]) for i, Dd in enumerate(DS_MONTH)])
                hb.append(S.slope_H(sb / np.maximum(nb_, 1), DS_MONTH))
            g2, g7 = b["g2"][sel], b["g7"][sel]
            rows.append({"sym": s, "month": int(m), "seg": "clean_holdout" if b["ts"][sel[0]] >= D.CUTOFF_MS else "llm_in_sample",
                         "H": Hm, "H_boot_var": float(np.nanvar(hb)), "d_lw": S.local_whittle_d(xl, 0.65),
                         "d_gph": S.gph_d(xl, 0.5), "d_lw_abs": S.local_whittle_d(xa, 0.65), "d_gph_abs": S.gph_d(xa, 0.5),
                         "share_high": float(np.mean(g2 == 2)), "share_trend": float(np.mean(g7 == 1)),
                         "share_lab": float(np.mean(g2 >= 0)), "n": int(np.isfinite(xl).sum())})
    return rows


def fe_dk(rows: list[dict], ycol: str, xcols: tuple[str, ...], seg: str) -> dict:
    """Panel OLS y ~ x + token FE (within transform), Driscoll-Kraay SE by month (NW auto lag)."""
    R = [r for r in rows if r["seg"] == seg and np.isfinite(r[ycol]) and r["share_lab"] > 0.9]
    if len(R) < 20:
        return {"n": len(R)}
    syms = sorted({r["sym"] for r in R})
    y = np.array([r[ycol] for r in R])
    X = np.array([[r[c] for c in xcols] for r in R])
    sid = np.array([syms.index(r["sym"]) for r in R])
    mon = np.array([r["month"] for r in R])
    for j in range(len(syms)):
        m = sid == j
        y[m] -= y[m].mean()
        X[m] -= X[m].mean(0)
    XtX = X.T @ X
    b = np.linalg.solve(XtX, X.T @ y)
    e = y - X @ b
    um, inv = np.unique(mon, return_inverse=True)
    sc = np.zeros((len(um), X.shape[1]))
    np.add.at(sc, inv, X * e[:, None])
    Sm = S.nw_cov(sc, S.nw_auto(len(um)))
    Ai = np.linalg.inv(XtX)
    V = Ai @ Sm @ Ai
    se = np.sqrt(np.diag(V))
    from scipy import stats as st

    t = b / se
    return {"n": len(R), "months": len(um), "b": b.tolist(), "se": se.tolist(), "t": t.tolist(),
            "p_two": (2 * st.norm.sf(np.abs(t))).tolist(), "p_gt0": st.norm.sf(t).tolist(), "p_lt0": st.norm.cdf(t).tolist()}


def dispersion(rows: list[dict], seg: str) -> dict:
    R = [r for r in rows if r["seg"] == seg and np.isfinite(r["H"])]
    by = {}
    for r in R:
        by.setdefault(r["sym"], []).append(r)
    between, within = [], []
    for s, rr in by.items():
        if len(rr) < 4:
            continue
        h = np.array([r["H"] for r in rr])
        between.append(np.var(h, ddof=1))
        within.append(np.nanmean([r["H_boot_var"] for r in rr]))
    return {"ratio": float(np.mean(between) / np.mean(within)) if within else None,
            "between": float(np.mean(between)) if between else None, "within": float(np.mean(within)) if within else None,
            "tokens": len(between)}


# ------------------------------------------------------------------ calibration moments for the simulation null


def sim_moments(panel_h: list[dict], panel_d: list[dict], H_daily: float) -> dict:
    sds, r1, r24 = [], [], []
    for a in panel_h:
        x = 2 * a["x"][a["ts"] < D.CUTOFF_MS]                     # back to lrv
        x = x[np.isfinite(x)]
        if len(x) < 5000:
            continue
        x = x - x.mean()
        sds.append(x.std())
        r1.append(np.corrcoef(x[1:], x[:-1])[0, 1])
        r24.append(np.corrcoef(x[24:], x[:-24])[0, 1])
    # cross-asset correlation of lrv and of hourly returns (8 MODX crypto, IS)
    L, Rr = [], []
    for s in D.MODX:
        b = D.load(s, "1h", ("ts", "lrv", "r_ds"))
        m = b["ts"] < D.CUTOFF_MS
        L.append(pd_align(b["ts"][m], b["lrv"][m].astype(float)))
        Rr.append(pd_align(b["ts"][m], b["r_ds"][m]))
    cl = corr_mean(L)
    cr = corr_mean(Rr)
    return {"sd": float(np.median(sds)), "rho1": float(np.median(r1)), "rho24": float(np.median(r24)),
            "corr_lrv": cl, "corr_ret": cr, "H_daily": H_daily}


def pd_align(ts, x):
    g = np.full(int((D.CUTOFF_MS - D.T0_MS) // 3_600_000), np.nan)
    i = ((ts - D.T0_MS) // 3_600_000).astype(np.int64)
    ok = (i >= 0) & (i < len(g))
    g[i[ok]] = x[ok]
    return g


def corr_mean(L):
    cs = []
    for i in range(len(L)):
        for j in range(i + 1, len(L)):
            m = np.isfinite(L[i]) & np.isfinite(L[j])
            if m.sum() > 1000:
                cs.append(np.corrcoef(L[i][m], L[j][m])[0, 1])
    return float(np.median(cs)) if cs else float("nan")


def run() -> dict:
    RES.mkdir(parents=True, exist_ok=True)
    out = {}
    pd_ = panel_daily()
    Cd = h_contrib(pd_, DS_DAY, FAM_DAY, S.DAY)
    out["daily_origin"] = regime_H(Cd, DS_DAY, FAM_DAY, seed=11)
    Cdb = h_contrib(pd_, DS_DAY, FAM_DAY, S.DAY, both=True)
    out["daily_both"] = regime_H(Cdb, DS_DAY, FAM_DAY, seed=12)
    del Cdb
    # daily long ACF (1..60) for lrv-daily and |r| daily
    Ld = long_acf([{**a, "x": 2 * a["x"]} for a in pd_], FAM_DAY, KLONG["1d"])
    out["decay_1d_lrv"] = decay_table(Ld, 2, 30)
    del Ld
    print("daily done", flush=True)
    gc.collect()
    ph = panel_hourly(series="lrv")
    Ch = h_contrib(ph, DS_HOUR, FAM_HOUR, 3_600_000)
    out["hourly_origin"] = regime_H(Ch, DS_HOUR, FAM_HOUR, seed=13)
    del Ch
    gc.collect()
    print("hourly H done", flush=True)
    H_is = out["daily_origin"]["all"]["llm_in_sample"]["H"][0]
    out["moments"] = sim_moments(ph, pd_, H_is)
    Lh = long_acf(ph, FAM_HOUR, KLONG["1h"])
    out["decay_1h_lrv"] = decay_table(Lh, *ALPHA_K)
    del Lh, ph
    gc.collect()
    pa = panel_hourly(series="absr")
    La = long_acf(pa, FAM_HOUR, KLONG["1h"])
    out["decay_1h_absr"] = decay_table(La, *ALPHA_K)
    del La, pa
    gc.collect()
    print("decay done", flush=True)
    rows = monthly_table()
    out["monthly_rows"] = rows
    out["monthly"] = {seg: {y: fe_dk(rows, y, ("share_high", "share_trend"), seg)
                            for y in ("d_lw", "d_gph", "H", "d_lw_abs", "d_gph_abs")} for seg in SEGS}
    out["dispersion"] = {seg: dispersion(rows, seg) for seg in SEGS}
    (RES / "p2.json").write_text(json.dumps(out, default=float), encoding="utf-8")
    print("p2 done", flush=True)
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        run()
