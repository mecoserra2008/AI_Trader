"""ACFR part 3b (H-ACFR-9): regime-conditional AR(p) forecasts of the next bar's z vs unconditional AR(p) and zero,
with calibrated P(up) (Platt / isotonic on an inner time-ordered validation split).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.acfr.p3ret run <freq>   -> res/p3ret_<freq>.json
                                                                                                    p3/ret_<freq>.npz (daily losses)

Rows: target bar j (z_j), features z_{j-1..j-p}, regime = label of bar j (known at its open). A20 pooled, common
coefficients. Half-year buckets (2021H1 = 0 .. 2026H1 = 10, holdout = 11). Test folds: 2022, 2023, 2024, 2025, 2026H1
(llm_in_sample) and the holdout, each fitted on all earlier buckets (expanding). Inner validation for calibration = the
last ceil(20 %) of the training buckets (AR refitted on the rest). Calibrators fitted on binned forecasts (400 bins on
[-1, 1] + 2 tail bins). Losses aggregated per UTC day (mean over rows of the day) for the DM tests (batch-means HAC).
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np

from ai_trader.research.acfr import data as D
from ai_trader.research.acfr import stats as S

OUT = D.OUT / "p3"
RES = D.OUT / "res"
FAMS = {"g2": 3, "g3": 2, "g4": 2, "g5": 2, "g6": 2, "g7": 2}
PS = (1, 5)
NB = 12
TEST_FOLDS = {"2022": (2, 3), "2023": (4, 5), "2024": (6, 7), "2025": (8, 9), "2026H1": (10,), "holdout": (11,)}
EDGES = np.r_[-np.inf, np.linspace(-1, 1, 401), np.inf]
NDAY = int((D.CUTOFF_MS + 200 * S.DAY - D.T0_MS) // S.DAY) + 1


def bucket_of(ts: np.ndarray) -> np.ndarray:
    m = ts.astype("datetime64[ms]").astype("datetime64[M]").astype(np.int64)   # months since 1970-01
    y = m // 12 + 1970
    b = (y - 2021) * 2 + ((m % 12) >= 6)
    b = np.where(ts >= D.CUTOFF_MS, 11, np.minimum(b, 10))
    return b.astype(np.int64)


def fams_for(freq: str) -> list[str]:
    return [f for f in FAMS if not (f == "g6" and freq in ("4h", "1d"))]


def models_for(freq: str) -> list[tuple[str, str, int]]:
    """(name, family or 'all', p)."""
    out = [(f"U1p{p}", "all", p) for p in PS]
    out += [(f"C1_{f}_p{p}", f, p) for f in fams_for(freq) for p in PS]
    return out


def design(b: dict, freq: str):
    z = b["z"].astype(float)
    T = len(z)
    X = np.full((T, 6), np.nan)
    X[:, 0] = z
    for j in range(1, 6):
        X[j:, j] = z[:-j]
    ok = np.isfinite(X).all(1)
    return X, ok


def labels(b: dict, fam: str, n: int) -> np.ndarray:
    return np.zeros(n, np.int8) if fam == "all" else b[fam]


def run(freq: str) -> dict:
    syms = D.A20
    keys = ("ts", "z") + tuple(FAMS)
    M = models_for(freq)
    # ---- pass 1: Grams per (family, value, p, bucket)
    G: dict = {}
    for s in syms:
        b = D.load(s, freq, keys)
        X, ok = design(b, freq)
        bk = bucket_of(b["ts"])
        for fam in ["all"] + fams_for(freq):
            lab = labels(b, fam, len(X))
            nv = 1 if fam == "all" else FAMS[fam]
            for v in range(nv):
                for p in PS:
                    sel = ok & (lab == v)
                    Xs = np.column_stack([np.ones(sel.sum()), X[sel, 1:p + 1]])
                    ys = X[sel, 0]
                    bb = bk[sel]
                    key = (fam, v, p)
                    if key not in G:
                        G[key] = (np.zeros((NB, p + 1, p + 1)), np.zeros((NB, p + 1)), np.zeros(NB))
                    gx, gy, gn = G[key]
                    for q in np.unique(bb):
                        m = bb == q
                        gx[q] += Xs[m].T @ Xs[m]
                        gy[q] += Xs[m].T @ ys[m]
                        gn[q] += m.sum()
        del b, X
    ups = np.zeros(NB)
    nall = np.zeros(NB)
    for s in syms:
        b = D.load(s, freq, ("ts", "z"))
        X, ok = design(b, freq)
        bk = bucket_of(b["ts"])
        ups += np.bincount(bk[ok], (X[ok, 0] > 0).astype(float), minlength=NB)
        nall += np.bincount(bk[ok], minlength=NB)

    def beta(fam, v, p, buckets):
        gx, gy, gn = G[(fam, v, p)]
        A = gx[buckets].sum(0)
        c = gy[buckets].sum(0)
        if gn[buckets].sum() < 50 * (p + 1):
            return None
        return np.linalg.solve(A + 1e-9 * np.eye(p + 1), c)

    folds = {}
    for fn, tb in TEST_FOLDS.items():
        trb = list(range(0, tb[0]))
        nval = max(1, int(math.ceil(0.2 * len(trb))))
        folds[fn] = {"test": tb, "train": trb, "inner": trb[:-nval], "val": trb[-nval:]}
    B_full, B_inner = {}, {}
    for fn, fd in folds.items():
        for nm, fam, p in M:
            nv = 1 if fam == "all" else FAMS[fam]
            B_full[(fn, nm)] = {v: beta(fam, v, p, fd["train"]) for v in range(nv)}
            B_inner[(fn, nm)] = {v: beta(fam, v, p, fd["inner"]) if fd["inner"] else None for v in range(nv)}

    def predict(Bs: dict, fam: str, p: int, X: np.ndarray, lab: np.ndarray, Bu: dict) -> np.ndarray:
        yh = np.full(len(X), np.nan)
        xu = np.column_stack([np.ones(len(X)), X[:, 1:p + 1]])
        bu = Bu[0]
        if bu is not None:
            yh = xu @ bu                                                    # fallback: unconditional AR(p)
        if fam != "all":
            for v, bv in Bs.items():
                if bv is None:
                    continue
                m = lab == v
                yh[m] = xu[m] @ bv
        return yh

    # ---- pass 2: binned validation forecasts for the calibrators
    H = {(fn, nm): (np.zeros(len(EDGES) - 1), np.zeros(len(EDGES) - 1)) for fn in folds for nm, _, _ in M}
    for s in syms:
        b = D.load(s, freq, keys)
        X, ok = design(b, freq)
        bk = bucket_of(b["ts"])
        for fn, fd in folds.items():
            if not fd["inner"]:
                continue
            vm = ok & np.isin(bk, fd["val"])
            if not vm.any():
                continue
            Xv = X[vm]
            up = (Xv[:, 0] > 0).astype(float)
            for nm, fam, p in M:
                lab = labels(b, fam, len(X))[vm]
                yh = predict(B_inner[(fn, nm)], fam, p, Xv, lab, B_inner[(fn, f"U1p{p}")])
                ib = np.clip(np.searchsorted(EDGES, yh) - 1, 0, len(EDGES) - 2)
                n_, u_ = H[(fn, nm)]
                n_ += np.bincount(ib, minlength=len(EDGES) - 1)
                u_ += np.bincount(ib, up, minlength=len(EDGES) - 1)
        del b, X
    centers = np.r_[-1.0025, (EDGES[1:-2] + EDGES[2:-1]) / 2, 1.0025]
    CAL = {}
    for key, (n_, u_) in H.items():
        CAL[key] = calibrators(centers, n_, u_)
    # ---- pass 3: test losses, daily aggregation
    names = [m[0] for m in M] + ["U0"]
    Ld = {k: np.zeros((len(names), NDAY)) for k in ("se", "br_platt", "br_iso", "br_base", "ll_platt")}
    cnt = np.zeros(NDAY)
    rel = {(nm, sg): (np.zeros(10), np.zeros(10), np.zeros(10)) for nm in names for sg in (0, 1)}
    for s in syms:
        b = D.load(s, freq, keys)
        X, ok = design(b, freq)
        bk = bucket_of(b["ts"])
        day = ((b["ts"] - D.T0_MS) // S.DAY).astype(np.int64)
        for fn, fd in folds.items():
            tm = ok & np.isin(bk, fd["test"])
            if not tm.any():
                continue
            Xt = X[tm]
            y = Xt[:, 0]
            up = (y > 0).astype(float)
            dd = day[tm]
            cnt += np.bincount(dd, minlength=NDAY)[:NDAY]
            pbase = ups[fd["train"]].sum() / max(nall[fd["train"]].sum(), 1)
            sg = 1 if fn == "holdout" else 0
            for im, nm in enumerate(names):
                if nm == "U0":
                    yh = np.zeros(len(y))
                    pp = np.full(len(y), pbase)
                    pi = pp
                else:
                    fam, p = next((m[1], m[2]) for m in M if m[0] == nm)
                    lab = labels(b, fam, len(X))[tm]
                    yh = predict(B_full[(fn, nm)], fam, p, Xt, lab, B_full[(fn, f"U1p{p}")])
                    c = CAL.get((fn, nm))
                    if c is None or c["platt"] is None:
                        pp = np.full(len(y), pbase)
                        pi = pp
                    else:
                        a0, a1 = c["platt"]
                        pp = 1 / (1 + np.exp(-(a0 + a1 * yh)))
                        pi = np.interp(yh, c["iso_x"], c["iso_y"])
                Ld["se"][im] += np.bincount(dd, (y - yh) ** 2, minlength=NDAY)[:NDAY]
                Ld["br_platt"][im] += np.bincount(dd, (pp - up) ** 2, minlength=NDAY)[:NDAY]
                Ld["br_iso"][im] += np.bincount(dd, (pi - up) ** 2, minlength=NDAY)[:NDAY]
                Ld["br_base"][im] += np.bincount(dd, (pbase - up) ** 2, minlength=NDAY)[:NDAY]
                ppc = np.clip(pp, 1e-6, 1 - 1e-6)
                Ld["ll_platt"][im] += np.bincount(dd, -(up * np.log(ppc) + (1 - up) * np.log(1 - ppc)), minlength=NDAY)[:NDAY]
                ib = np.clip((pp * 10).astype(int), 0, 9)
                rn, rp, ru = rel[(nm, sg)]
                rn += np.bincount(ib, minlength=10)
                rp += np.bincount(ib, pp, minlength=10)
                ru += np.bincount(ib, up, minlength=10)
        del b, X
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"ret_{freq}.npz", names=np.array(names), cnt=cnt, **Ld)
    res = summarise(freq, names, Ld, cnt, rel, B_full, folds, M)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"p3ret_{freq}.json").write_text(json.dumps(res, default=float), encoding="utf-8")
    return res


def calibrators(c: np.ndarray, n: np.ndarray, u: np.ndarray) -> dict:
    """Platt (weighted logistic on binned forecasts, Newton) and isotonic (weighted PAV on bin centres)."""
    m = n > 0
    if n.sum() < 1000 or m.sum() < 3:
        return {"platt": None}
    x, w, yb = c[m], n[m], u[m] / n[m]
    a = np.array([math.log(max(yb @ w, 1) / max((1 - yb) @ w, 1)), 0.0])
    for _ in range(50):
        p = 1 / (1 + np.exp(-(a[0] + a[1] * x)))
        g = np.array([np.sum(w * (yb - p)), np.sum(w * (yb - p) * x)])
        Hm = np.array([[np.sum(w * p * (1 - p)), np.sum(w * p * (1 - p) * x)],
                       [np.sum(w * p * (1 - p) * x), np.sum(w * p * (1 - p) * x * x)]]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(Hm, g)
        a = a + step
        if np.abs(step).max() < 1e-10:
            break
    from sklearn.isotonic import IsotonicRegression

    ir = IsotonicRegression(out_of_bounds="clip").fit(x, yb, sample_weight=w)
    return {"platt": (float(a[0]), float(a[1])), "iso_x": x, "iso_y": ir.predict(x)}


def dm_days(d: np.ndarray, days: np.ndarray) -> dict:
    from scipy import stats as st

    x = d[days]
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 20:
        return {"n": n}
    lag = max(S.nw_auto(n), 5)
    e = x - x.mean()
    v = S.nw_cov(e[:, None], lag)[0, 0] / n
    t = x.mean() / math.sqrt(max(v / n, 1e-300))
    return {"n": n, "mean": float(x.mean()), "t": float(t), "p_lt0": float(st.norm.cdf(t)), "p_gt0": float(st.norm.sf(t))}


def summarise(freq, names, Ld, cnt, rel, B_full, folds, M) -> dict:
    isd = (D.T0_MS + np.arange(NDAY) * S.DAY) < D.CUTOFF_MS
    has = cnt > 0
    out = {"freq": freq, "segments": {}}
    for sg, dm in (("llm_in_sample", isd & has), ("clean_holdout", ~isd & has)):
        days = np.flatnonzero(dm)
        ndays = cnt[days].sum()
        mean = {k: {nm: float(Ld[k][i, days].sum() / ndays) for i, nm in enumerate(names)} for k in Ld}
        per = {k: Ld[k][:, days] / cnt[days] for k in Ld}                  # daily means
        r = {"rows": float(ndays), "days": int(len(days)), "mean": mean, "dm": {}}
        iU = {p: names.index(f"U1p{p}") for p in PS}
        i0 = names.index("U0")
        for i, nm in enumerate(names):
            if nm in ("U0",):
                continue
            p = 1 if nm.endswith("p1") else 5
            dd = np.full(NDAY, np.nan)
            dd[days] = per["se"][i] - per["se"][iU[p]] if not nm.startswith("U1") else per["se"][i] - per["se"][i0]
            r["dm"][f"se:{nm}-{'U1p' + str(p) if not nm.startswith('U1') else 'U0'}"] = dm_days(dd, days)
            db = np.full(NDAY, np.nan)
            db[days] = per["br_platt"][i] - per["br_base"][i]
            r["dm"][f"brier_platt:{nm}-base"] = dm_days(db, days)
            di = np.full(NDAY, np.nan)
            di[days] = per["br_iso"][i] - per["br_base"][i]
            r["dm"][f"brier_iso:{nm}-base"] = dm_days(di, days)
            r.setdefault("oos_r2", {})[nm] = 1 - mean["se"][nm] / mean["se"]["U0"]
        sgi = 0 if sg == "llm_in_sample" else 1
        r["reliability"] = {}
        for nm in names:
            rn, rp, ru = rel[(nm, sgi)]
            ok = rn > 0
            r["reliability"][nm] = {"n": rn[ok].tolist(), "p": (rp[ok] / rn[ok]).tolist(), "obs": (ru[ok] / rn[ok]).tolist(),
                                    "ece": float(np.sum(rn[ok] * np.abs(rp[ok] - ru[ok])) / max(rn.sum(), 1))}
        out["segments"][sg] = r
    # coefficients (holdout fit = everything before the cutoff)
    out["coef_holdout_fit"] = {nm: {str(v): (bv.tolist() if bv is not None else None) for v, bv in B_full[("holdout", nm)].items()}
                               for nm, _, _ in M}
    out["coef_2022_fit"] = {nm: {str(v): (bv.tolist() if bv is not None else None) for v, bv in B_full[("2022", nm)].items()}
                            for nm, _, _ in M}
    return out


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "run":
        run(sys.argv[2])
