"""CORR-4: the next-21-session correlation matrix of the seven V0 class sleeves; DCC+macro vs DCC and EWMA (Stein loss).
Block CORR (bbbbc9e). Correlation angle only (COTRISK owns the futures bad-week question).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name corr -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.corr.corr4
        -> data/research/corr/corr4.json, data/research/corr/corr4_forecasts.parquet (for COTR-4's information-only control)
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter

from ai_trader.research.corr import common as C
from ai_trader.research.corr import models as M

CLASSES = ("Ags", "Bond", "Crypto", "Equity", "FX", "Metals", "OilGas")
SRC = C.ROOT / "data" / "research" / "trendsr" / "daily_futures.parquet"
FIT0 = pd.Timestamp("2005-01-01")
EVAL0 = pd.Timestamp("2011-06-01")
IS_END = pd.Timestamp("2026-06-30")
BLOCK = 21
MIN_G_BLOCKS = 36


def load_sleeves() -> tuple[pd.DataFrame, dict]:
    df = pd.read_parquet(SRC)
    R = df[[f"V0_cls_{c}" for c in CLASSES]].copy()
    R.columns = list(CLASSES)
    chk = float((R.sum(1) - df["V0"]).abs().max())
    return R, {"sum_vs_V0_maxabs": chk}


def standardise(R: pd.DataFrame, lam: float = 0.94) -> np.ndarray:
    r = np.nan_to_num(R.to_numpy(float), nan=0.0)
    T, n = r.shape
    s2 = np.zeros((T, n))
    for t in range(1, T):
        s2[t] = lam * s2[t - 1] + (1 - lam) * r[t - 1] ** 2
    sig = np.sqrt(s2)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(sig > 1e-12, r / sig, np.nan)
    z[:20] = np.nan
    return np.clip(z, -C.WINSOR, C.WINSOR)


# ---------------------------------------------------------------- full-likelihood DCC (presence-pattern batches)
def _q_all(X, Mk, Qbar, a, b):
    T, n = X.shape
    iu, ju = np.triu_indices(n)
    qb = Qbar[iu, ju]
    P = np.where(Mk[:, iu] & Mk[:, ju], X[:, iu] * X[:, ju], qb)
    y = lfilter([1.0], [1.0, -b], (1 - a - b) * qb + a * P, axis=0, zi=(b * qb)[None, :])[0]
    Qs = np.vstack([qb[None, :], y[:-1]])                     # Q for row t (info to t-1)
    Q = np.zeros((T, n, n))
    Q[:, iu, ju] = Qs
    Q[:, ju, iu] = Qs
    return Q, y


def nll_full(theta, X, Mk, Qbar):
    a, phi = theta
    Q, _ = _q_all(X, Mk, Qbar, a, phi - a)
    d = np.sqrt(np.einsum("tii->ti", Q))
    R = Q / (d[:, :, None] * d[:, None, :])
    ll, cnt = 0.0, 0
    pats = {}
    for t in range(len(X)):
        if Mk[t].sum() >= 2:
            pats.setdefault(tuple(np.flatnonzero(Mk[t])), []).append(t)
    for p, ts in pats.items():
        ts = np.array(ts)
        p = np.array(p)
        Rp = R[ts][:, p][:, :, p]
        u = X[ts][:, p]
        sign, ld = np.linalg.slogdet(Rp)
        q = np.einsum("ti,ti->t", u, np.linalg.solve(Rp, u[..., None])[..., 0])
        ll += float((ld + q - (u * u).sum(1)).sum())
        cnt += len(ts)
    return 0.5 * ll / max(cnt, 1)


def fit_dcc_full(Z, r0, r1):
    Zt = Z[r0:r1]
    Mk = np.isfinite(Zt)
    X = np.where(Mk, Zt, 0.0)
    Qbar = M.qbar_of(Zt)
    best = None
    for st in ((0.02, 0.97), (0.05, 0.93)):
        res = minimize(nll_full, np.array(st), args=(X, Mk, Qbar), method="L-BFGS-B", bounds=[(1e-5, 0.3), (0.5, 0.9995)])
        if best is None or res.fun < best.fun:
            best = res
    a, phi = best.x
    return {"a": float(a), "b": float(phi - a), "phi": float(phi), "Qbar": Qbar, "r0": int(r0), "r1": int(r1), "converged": bool(best.success)}


def dcc_forecast(Z, fit, origin_row, h=BLOCK):
    """Mean over k = 1 .. h of the normalised E[Q_{t+k}], t = origin_row - 1."""
    r0 = fit["r0"]
    Zt = Z[r0:origin_row]
    Mk = np.isfinite(Zt)
    X = np.where(Mk, Zt, 0.0)
    _, y = _q_all(X, Mk, fit["Qbar"], fit["a"], fit["b"])
    n = Z.shape[1]
    iu, ju = np.triu_indices(n)
    Qn = np.zeros((n, n))
    Qn[iu, ju] = y[-1]
    Qn[ju, iu] = y[-1]
    Qb = fit["Qbar"]
    acc = np.zeros((n, n))
    for k in range(1, h + 1):
        E = Qb + fit["phi"] ** (k - 1) * (Qn - Qb)
        dd = np.sqrt(np.diag(E))
        acc += E / np.outer(dd, dd)
    return acc / h


# ---------------------------------------------------------------- losses / helpers
def nearest_corr(R: np.ndarray) -> np.ndarray:
    R = (R + R.T) / 2
    w, V = np.linalg.eigh(R)
    w = np.maximum(w, 1e-6)
    A = V @ np.diag(w) @ V.T
    d = np.sqrt(np.diag(A))
    A = A / np.outer(d, d)
    np.fill_diagonal(A, 1.0)
    return A


def stein(Rhat, S) -> float:
    A = np.linalg.solve(Rhat, S)
    sign, ld = np.linalg.slogdet(A)
    return float(np.trace(A) - ld - len(S))


def frob(Rhat, S) -> float:
    D = Rhat - S
    return float((D ** 2).sum())


def shift(R: np.ndarray, g: float) -> np.ndarray:
    Zf = C.fisher(R)
    out = np.tanh(Zf + g)
    np.fill_diagonal(out, 1.0)
    return nearest_corr(out)


def macro_reader():
    from ai_trader.research.futtail import common as FT
    from ai_trader.storage.lake import Lake

    lk = Lake()
    vix = FT.fred("VIXCLS")

    def at(d: pd.Timestamp) -> dict:
        asof = d.tz_localize("UTC") if d.tzinfo is None else d
        nf = lk.read_asof("alt_series", asof.to_pydatetime(), start=(asof - pd.Timedelta(days=60)).to_pydatetime(), filters={"source": "fred", "series_id": "NFCI"}, columns=["event_ts", "value", "known_ts"])
        cp = lk.read_asof("alt_series", asof.to_pydatetime(), start=(asof - pd.Timedelta(days=500)).to_pydatetime(), filters={"source": "fred", "series_id": "CPILFESL"}, columns=["event_ts", "value", "known_ts"])
        out = {"nfci": float("nan"), "infl": float("nan"), "cpi_yoy": float("nan"), "vix": float(FT.fred_asof(vix, pd.DatetimeIndex([d]))[0])}
        if nf.height:
            nfp = nf.sort("event_ts").to_pandas()
            out["nfci"] = float(nfp["value"].iloc[-1])
            out["nfci_known"] = str(nfp["known_ts"].max())
        if cp.height:
            c = cp.sort("event_ts").to_pandas().set_index("event_ts")["value"]
            last = c.index[-1]
            prev = last - pd.DateOffset(months=12)
            if prev in c.index:
                out["cpi_yoy"] = float(c.iloc[-1] / c.loc[prev] - 1)
                out["infl"] = float(out["cpi_yoy"] > 0.03)
        return out
    return at


def run() -> dict:
    R, chk = load_sleeves()
    dates = R.index
    Z = standardise(R)
    rv = R.to_numpy(float)
    i0 = int(np.searchsorted(dates, FIT0))
    starts = list(range(i0, len(dates) - BLOCK + 1, BLOCK))
    blocks = []
    for s in starts:
        d0, d1 = dates[s], dates[s + BLOCK - 1]
        if s < 252:
            continue
        inc = (np.nanstd(rv[s:s + BLOCK], 0) > 0) & (np.nanstd(rv[s - 252:s], 0) > 0)
        blocks.append({"s": s, "origin": d0, "end": d1, "inc": inc})
    years = sorted({b["origin"].year for b in blocks if b["origin"] >= EVAL0})
    fits = {}
    for Y in years:
        r1 = int(np.searchsorted(dates, pd.Timestamp(f"{Y}-01-01")))
        fits[Y] = fit_dcc_full(Z, i0, r1)
        print("DCC", Y, fits[Y]["a"], fits[Y]["b"], flush=True)
    macro = macro_reader()
    recs = []
    for b in blocks:
        if b["origin"] < EVAL0:
            continue
        s, inc = b["s"], b["inc"]
        S = np.corrcoef(Z[s:s + BLOCK][:, inc].T)
        Rd = dcc_forecast(Z, fits[b["origin"].year], s)[np.ix_(inc, inc)]
        Re = M.ewma_corr_at(Z[:s], np.array([s - 1]))[0][np.ix_(inc, inc)]
        np.fill_diagonal(Re, 1.0)
        Re = nearest_corr(np.where(np.isfinite(Re), Re, 0.0))
        x = macro(b["origin"])
        recs.append({**b, "S": S, "Rd": nearest_corr(Rd), "Re": Re, **x})
        print(b["origin"].date(), x.get("nfci"), x.get("infl"), x.get("vix"), flush=True)
    # macro shift fitted on earlier blocks (end <= origin), pooled over pairs
    out_rows = []
    for k, rc in enumerate(recs):
        past = [q for q in recs[:k] if q["end"] < rc["origin"] and np.isfinite([q["nfci"], q["infl"], q["vix"]]).all()]
        g = {"int": 0.0, "noint": 0.0}
        gcoef = None
        if len(past) >= MIN_G_BLOCKS and np.isfinite([rc["nfci"], rc["infl"], rc["vix"]]).all():
            ys, xs = [], []
            for q in past:
                iu = np.triu_indices(q["S"].shape[0], 1)
                e = C.fisher(q["S"][iu]) - C.fisher(q["Rd"][iu])
                ys.append(e)
                xs.append(np.tile([q["nfci"], q["infl"], q["vix"]], (len(e), 1)))
            yv, Xv = np.concatenate(ys), np.vstack(xs)
            beta, _ = C.ols_fit(Xv, yv)
            xt = np.array([rc["nfci"], rc["infl"], rc["vix"]])
            g["int"] = float(beta[0] + xt @ beta[1:])
            bn, *_ = np.linalg.lstsq(Xv, yv, rcond=None)
            g["noint"] = float(xt @ bn)
            gcoef = beta.tolist()
        Rm = shift(rc["Rd"], g["int"])
        Rm0 = shift(rc["Rd"], g["noint"])
        S = rc["S"]
        seg = "llm_in_sample" if rc["end"] <= IS_END else ("clean_holdout" if rc["origin"] >= C.HO0 else "")
        crypto_in = bool(rc["inc"][CLASSES.index("Crypto")])
        iu = np.triu_indices(S.shape[0], 1)
        row = {"origin": rc["origin"], "end": rc["end"], "seg": seg, "n_sleeves": int(rc["inc"].sum()), "crypto_in": crypto_in,
               "g": g["int"], "g_noint": g["noint"], "g_active": gcoef is not None, "gcoef": json.dumps(gcoef),
               "nfci": rc["nfci"], "infl": rc["infl"], "vix": rc["vix"], "cpi_yoy": rc["cpi_yoy"],
               "L_macro": stein(Rm, S), "L_dcc": stein(rc["Rd"], S), "L_ewma": stein(rc["Re"], S), "L_macro_noint": stein(Rm0, S),
               "F_macro": frob(Rm, S), "F_dcc": frob(rc["Rd"], S), "F_ewma": frob(rc["Re"], S),
               "avg_S": float(S[iu].mean()), "avg_dcc": float(rc["Rd"][iu].mean()), "avg_macro": float(Rm[iu].mean()), "avg_ewma": float(rc["Re"][iu].mean()),
               "inc": ",".join(np.array(CLASSES)[rc["inc"]])}
        # six non-crypto sleeves
        if crypto_in:
            keep = [i for i, c in enumerate(np.array(CLASSES)[rc["inc"]]) if c != "Crypto"]
            sub = np.ix_(keep, keep)
            row.update({"L6_macro": stein(nearest_corr(Rm[sub]), S[sub]), "L6_dcc": stein(rc["Rd"][sub], S[sub]), "L6_ewma": stein(rc["Re"][sub], S[sub])})
        else:
            row.update({"L6_macro": row["L_macro"], "L6_dcc": row["L_dcc"], "L6_ewma": row["L_ewma"]})
        out_rows.append(row)
    F = pd.DataFrame(out_rows).set_index("origin")
    res = {"check": chk, "dcc_fits": {Y: {k: v for k, v in f.items() if k != "Qbar"} for Y, f in fits.items()}, "segments": {}}
    for sname in ("llm_in_sample", "clean_holdout"):
        m = F["seg"] == sname
        def t3(a, b1, b2):
            t = {"dcc": C.dm(F.loc[m, a], F.loc[m, b1], lag=2), "ewma": C.dm(F.loc[m, a], F.loc[m, b2], lag=2)}
            return {"tests": t, **C.seg_verdict(t)}
        res["segments"][sname] = {"n_blocks": int(m.sum()), "stein": t3("L_macro", "L_dcc", "L_ewma"), "frobenius": t3("F_macro", "F_dcc", "F_ewma"),
                                  "six_sleeves": t3("L6_macro", "L6_dcc", "L6_ewma"),
                                  "noint": {"tests": {"dcc": C.dm(F.loc[m, "L_macro_noint"], F.loc[m, "L_dcc"], lag=2), "ewma": C.dm(F.loc[m, "L_macro_noint"], F.loc[m, "L_ewma"], lag=2)}},
                                  "g_active_only": {
                                      "n": int((m & F["g_active"]).sum()),
                                      "dcc": C.dm(F.loc[m & F["g_active"], "L_macro"], F.loc[m & F["g_active"], "L_dcc"], lag=2),
                                      "ewma": C.dm(F.loc[m & F["g_active"], "L_macro"], F.loc[m & F["g_active"], "L_ewma"], lag=2)},
                                  "mean_loss": {k: float(F.loc[m, k].mean()) for k in ("L_macro", "L_dcc", "L_ewma")},
                                  "dcc_vs_ewma": C.dm(F.loc[m, "L_dcc"], F.loc[m, "L_ewma"], lag=2)}
    F.to_parquet(C.guard(C.OUT / "corr4_forecasts.parquet"))
    res["built"] = datetime.now(UTC).isoformat()
    C.guard(C.OUT / "corr4.json").write_text(json.dumps(res, indent=1, default=str))
    return res


def main(argv=None) -> int:
    r = run()
    for s, v in r["segments"].items():
        print(s, v["n_blocks"], v["stein"]["verdict"], v["stein"]["p_iut"], v["mean_loss"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
