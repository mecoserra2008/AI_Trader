"""MODX stage 1: state-space / HMM family benchmark (registered: research/hypotheses.yaml block MODX, H-MODX-1..7).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.modx.data                 # series cache
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.modx.stage1 run <group>    # crypto_4h | crypto_1d | tradfi_1d
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.modx.stage1 analyse [--record]

Target (a): z_{t+1} = r_{t+1} / sigma_{t+1|t}: predictive density (log score) and P(up) (Brier) vs climatology Student-t,
vs a log-HAR (Garman-Klass) Student-t and (sign) vs a logistic on spec A's signal s_zoo. Target (b): the model's filtered
state / drift at a spec A entry close as a gate on spec A trades (universe L trades of the 8 stage-1 symbols).
"""

from __future__ import annotations

import gc
import json
import math
import pickle
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research.modx import data as D
from ai_trader.research.modx import harness as H
from ai_trader.research.modx import models as Mo

OUT = D.OUT / "stage1"
SEED = 20261222
TEST_STARTS = {
    "crypto_4h": [datetime(y, 1, 1, tzinfo=UTC) for y in (2022, 2023, 2024, 2025, 2026)],
    "crypto_1d": [datetime(y, 1, 1, tzinfo=UTC) for y in (2022, 2023, 2024, 2025, 2026)],
    "tradfi_1d": [datetime(y, 1, 1, tzinfo=UTC) for y in (2010, 2014, 2018, 2022)],
}
MIN_TRAIN = {"4h": 3000, "1d": 500}
HAR_W = {"4h": (1, 6, 42), "1d": (1, 5, 22)}
EMBARGO = 1


@dataclass(frozen=True)
class Variant:
    vid: str
    family: str          # 'K' (Kalman) / 'R' (regime / switching)
    inp: str             # z | r | p | cz
    make: object         # () -> model
    X: str | None = None  # None | 'ar1' | 'ar1zoo' | 'volratio' | 'trendint'
    gate: str = "drift"  # 'drift' (side agrees with predictive mean) | 'state' (learned state gate)


def variants() -> list[Variant]:
    V = []
    for inp in ("z", "r"):
        V.append(Variant(f"K-LL-{inp}-mle", "K", inp, lambda: Mo.LocalLevel("mle")))
        V.append(Variant(f"K-LL-{inp}-fix", "K", inp, lambda: Mo.LocalLevel("fixed", q=1e-4)))
    for inp in ("p", "cz"):
        V.append(Variant(f"K-LLT-{inp}-mle", "K", inp, lambda: Mo.LocalLinearTrend("mle")))
        V.append(Variant(f"K-LLT-{inp}-fix", "K", inp, lambda: Mo.LocalLinearTrend("fixed", q=1e-6)))
    for xk, nm in (("ar1", "TVB1"), ("ar1zoo", "TVB2")):
        V.append(Variant(f"K-{nm}-z-mle", "K", "z", lambda: Mo.TVBeta("mle"), X=xk))
        V.append(Variant(f"K-{nm}-z-fix", "K", "z", lambda: Mo.TVBeta("fixed", q=1e-5), X=xk))
    V.append(Variant("R-KIM-z", "R", "z", lambda: Mo.KimSwitchingLL(n_starts=3, maxiter=60, seed=SEED), gate="state"))
    V.append(Variant("R-KIM-r", "R", "r", lambda: Mo.KimSwitchingLL(n_starts=3, maxiter=60, seed=SEED), gate="state"))
    for K, dist in ((2, "g"), (3, "g"), (2, "t"), (3, "t")):
        V.append(Variant(f"R-HMM-{dist.upper()}{K}-z", "R", "z", lambda K=K, dist=dist: Mo.HMM(K, dist, n_starts=5, seed=SEED), gate="state"))
    for dist in ("g", "t"):
        V.append(Variant(f"R-HMM-{dist.upper()}2-r", "R", "r", lambda dist=dist: Mo.HMM(2, dist, n_starts=5, seed=SEED), gate="state"))
    V.append(Variant("R-MSAR1-z", "R", "z", lambda: Mo.MSAR1(search_reps=5, seed=SEED), gate="state"))
    V.append(Variant("R-TVTP-vol-z", "R", "z", lambda: Mo.TVTPMS(search_reps=5, seed=SEED), X="volratio", gate="state"))
    V.append(Variant("R-TVTP-trend-z", "R", "z", lambda: Mo.TVTPMS(search_reps=5, seed=SEED), X="trendint", gate="state"))
    return V


N_VARIANTS = 23


# ====================================================================================================== inputs
def ewma_sigma(ret: np.ndarray, lam: float) -> np.ndarray:
    r = np.nan_to_num(ret)
    s2 = np.empty_like(r)
    v = np.nanvar(ret[:200]) if np.isfinite(ret[:200]).sum() > 10 else 1e-4
    for i in range(len(r)):
        v = lam * v + (1 - lam) * r[i] ** 2
        s2[i] = v                                  # known at the close of i
    return np.sqrt(s2)


def inputs(d: pl.DataFrame) -> dict:
    ret = d["ret"].to_numpy()
    z = d["z"].to_numpy()
    sn = d["sigma_next"].to_numpy()
    lc = np.log(d["close"].to_numpy())
    cz = np.cumsum(np.nan_to_num(z))
    szoo = d["s_zoo"].to_numpy()
    zl = np.r_[np.nan, z[:-1]]
    sl = np.r_[np.nan, szoo[:-1]]
    T = len(z)
    return {
        "o": {"z": z, "r": ret, "p": lc, "cz": cz},
        # z_{t+1} = (o_{t+1} - shift_t) * scale_t
        "affine": {"z": (np.zeros(T), np.ones(T)), "r": (np.zeros(T), 1 / sn), "p": (lc, 1 / sn), "cz": (cz, np.ones(T))},
        "X": {"ar1": np.c_[np.ones(T), zl], "ar1zoo": np.c_[np.ones(T), zl, sl],
              "volratio": np.log(sn / ewma_sigma(ret, 0.99)), "trendint": np.abs(np.nan_to_num(szoo))},
    }


def affine(mix: H.Mixture, shift: np.ndarray, scale: np.ndarray) -> H.Mixture:
    return H.Mixture(mix.w, (mix.m - shift[:, None]) * scale[:, None], mix.s * np.abs(scale)[:, None], mix.nu)


# ====================================================================================================== baselines
def har_mixture(d: pl.DataFrame, fq: str, train: np.ndarray, nu: float) -> H.Mixture:
    """VOLTF-M1-form log-HAR on Garman-Klass bar variance: log gk_{t+1} ~ log mean gk over the last w bars, OLS on the
    training rows; variance of r_{t+1} = c * exp(f + s2/2) with c = mean(r^2) / mean(gk-implied) on training rows;
    predictive of z_{t+1}: Student-t(nu) with that variance divided by sigma_{t+1|t}^2."""
    gk = d["gk"].to_numpy()
    lg = np.log(gk)
    T = len(gk)
    cols = []
    for w in HAR_W[fq]:
        c = np.convolve(gk, np.ones(w) / w)[:T]
        c[: w - 1] = np.nan
        cols.append(np.log(c))
    Xh = np.c_[np.ones(T), np.vstack(cols).T]
    y = np.r_[lg[1:], np.nan]
    tr = train[np.isfinite(Xh[train]).all(1) & np.isfinite(y[train])]
    beta, *_ = np.linalg.lstsq(Xh[tr], y[tr], rcond=None)
    res = y[tr] - Xh[tr] @ beta
    f = Xh @ beta
    v = np.exp(f + res.var() / 2)
    r2 = np.r_[d["ret"].to_numpy()[1:], np.nan] ** 2
    c = np.nanmean(r2[tr]) / np.nanmean(v[tr])
    sn = d["sigma_next"].to_numpy()
    var_z = c * v / sn**2
    scale = np.sqrt(np.maximum(var_z * (nu - 2) / nu, 1e-8))
    return H.Mixture(np.ones((T, 1)), np.zeros((T, 1)), np.nan_to_num(scale, nan=1.0)[:, None], np.full((T, 1), nu))


def zoo_logit_p(d: pl.DataFrame, y_sign: np.ndarray, train: np.ndarray) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression

    s = np.nan_to_num(d["s_zoo"].to_numpy())
    tr = train[np.isfinite(y_sign[train])]
    lr = LogisticRegression(C=1e4).fit(s[tr, None], y_sign[tr].astype(int))
    return lr.predict_proba(s[:, None])[:, 1]


# ====================================================================================================== run
def run_series(group: str, sym: str, fq: str, only: set[str] | None = None, vlist: list | None = None, hook=None) -> dict:
    """vlist: variants to run (default: stage-1 variants()); hook(I, base, tr): adds fold-dependent inputs (stage 2)."""
    d = D.load(sym, fq)
    I = inputs(d)
    cms = d["close_ms"].to_numpy()
    label_ms = np.r_[cms[1:], np.iinfo(np.int64).max]
    yz = H.TARGETS["z_next"].fn({"fwd_ret": d["fwd_ret"].to_numpy(), "sigma_next": d["sigma_next"].to_numpy()})
    ys = H.TARGETS["sign_next"].fn({"fwd_ret": d["fwd_ret"].to_numpy(), "sigma_next": d["sigma_next"].to_numpy()})
    # rows usable: finite target, spec A signal warm, finite inputs
    warm = np.isfinite(d["s_zoo"].to_numpy()) & np.isfinite(yz) & np.isfinite(d["z"].to_numpy())
    first = int(np.argmax(warm))
    folds = H.walk_forward(label_ms, TEST_STARTS[group], horizon=1, embargo=EMBARGO, min_train=MIN_TRAIN[fq])
    rows, full, info = [], {}, {"folds": [], "models": {}}
    for f in folds:
        tr = f.train[f.train >= first]
        te = f.test[warm[f.test]]
        if len(tr) < MIN_TRAIN[fq] or len(te) == 0:
            continue
        info["folds"].append({"name": f.name, "segment": f.segment, "n_train": int(len(tr)), "n_test": int(len(te)),
                              "train_end": datetime.fromtimestamp(int(label_ms[tr[-1]]) / 1000, UTC).isoformat()[:16]})
        fit_hi = tr[-1] + 2                       # observations o_0..o_{last_train+1} (the last training label)
        base = {}
        nu, loc, sc = H.fit_student_t(yz[tr])
        base["CLIM-t"] = H.student(np.full(len(yz), loc), np.full(len(yz), sc), nu)
        base["CLIM-g"] = H.climatology(yz[tr], len(yz), "g")
        base["HAR-t"] = har_mixture(d, fq, tr, nu)
        if hook is not None:
            hook(I, base, tr)
        recs = {}
        for name, mix in base.items():
            recs[name] = (mix.take(te), None, None)
        p_zoo = zoo_logit_p(d, ys, tr)
        for v in (vlist if vlist is not None else variants()):
            if only and v.vid not in only:
                continue
            o = I["o"][v.inp]
            X = I["X"][v.X] if v.X else None
            t0 = time.time()
            try:
                m = v.make()
                o_fit = o[first:fit_hi]
                X_fit = X[first:fit_hi] if X is not None else None
                m.fit(o_fit, X_fit)
                mix, ex = m.predict(o[first:], X[first:] if X is not None else None)
                # re-align to full-length arrays (rows before `first` unused)
                pad = lambda a: np.concatenate([np.full((first,) + a.shape[1:], np.nan), a])
                mix = H.Mixture(pad(mix.w), pad(mix.m), pad(mix.s), pad(mix.nu))
                sh, scl = I["affine"][v.inp]
                mixz = affine(H.Mixture(np.nan_to_num(mix.w, nan=1.0 / mix.w.shape[1]), np.nan_to_num(mix.m), np.nan_to_num(mix.s, nan=1.0),
                                        np.where(np.isnan(mix.nu), np.inf, mix.nu)), np.nan_to_num(sh), np.nan_to_num(scl, nan=1.0))
                drift = mixz.mean()
                state = None
                if "filt" in ex:
                    state = np.full(len(o), -1, np.int8)
                    fl = pad(ex["filt"])
                    okf = np.isfinite(fl).all(1)
                    state[okf] = np.argmax(fl[okf], 1)
                full[(v.vid, f.name)] = {"drift": drift.astype(np.float32), "state": state}
                recs[v.vid] = (mixz.take(te), m.info, time.time() - t0)
            except MemoryError:
                raise                                                # the RAM cap is not a model failure: abort the run
            except Exception as e:                                   # a failed fit is a result (recorded with its error)
                info["models"].setdefault(v.vid, []).append({"fold": f.name, "error": f"{type(e).__name__}: {e}",
                                                             "trace": traceback.format_exc()[-800:]})
                continue
            info["models"].setdefault(v.vid, []).append({"fold": f.name, "secs": round(time.time() - t0, 2), **_jsonable(m.info)})
            del m, mix, ex
            gc.collect()
        for name, (mx, _, _) in recs.items():
            ls = mx.logpdf(yz[te])
            pu = mx.p_up()
            pit = mx.cdf(yz[te])
            rows.append(pl.DataFrame({"group": group, "sym": sym, "fold": f.name, "segment": f.segment, "model": name,
                                      "row": te.astype(np.int64), "label_ms": label_ms[te], "y": yz[te], "ys": ys[te],
                                      "ls": ls, "pup": pu, "pit": pit}))
        rows.append(pl.DataFrame({"group": group, "sym": sym, "fold": f.name, "segment": f.segment, "model": "ZOO-logit",
                                  "row": te.astype(np.int64), "label_ms": label_ms[te], "y": yz[te], "ys": ys[te],
                                  "ls": np.full(len(te), np.nan), "pup": p_zoo[te], "pit": np.full(len(te), np.nan)}))
        rows.append(pl.DataFrame({"group": group, "sym": sym, "fold": f.name, "segment": f.segment, "model": "BASE",
                                  "row": te.astype(np.int64), "label_ms": label_ms[te], "y": yz[te], "ys": ys[te],
                                  "ls": np.full(len(te), np.nan), "pup": np.full(len(te), float(np.nanmean(ys[tr]))),
                                  "pit": np.full(len(te), np.nan)}))
        slow = sorted(((k, v[2]) for k, v in recs.items() if v[2] is not None), key=lambda kv: -kv[1])[:4]
        print(f"  {sym} {fq} {f.name}: {len(te)} test rows, {len(recs)} models; slowest " +
              ", ".join(f"{k} {t:.0f}s" for k, t in slow), flush=True)
    # input assumption cards (training data of the holdout fit = everything < cutoff)
    pre = np.flatnonzero((label_ms < H.CUTOFF_MS) & (np.arange(len(cms)) >= first))
    info["inputs"] = {k: H.series_checks(I["o"][k][pre]) for k in ("z", "r")}
    info["inputs"]["p"] = H.adf_kpss(I["o"]["p"][pre])
    info["inputs"]["p_frac_d"] = H.min_frac_d(I["o"]["p"][pre][-3000:])
    return {"rows": pl.concat(rows) if rows else None, "full": full, "info": info, "close_ms": cms, "first": first}


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def run_group(group: str, only: set[str] | None = None, syms: list[str] | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for g, sym, fq in D.series_keys():
        if g != group or (syms and sym not in syms):
            continue
        p = OUT / f"{sym}_{fq}.pkl"
        if p.exists() and not only:
            print("skip (done)", sym, fq, flush=True)
            continue
        t0 = time.time()
        r = run_series(group, sym, fq, only)
        r["secs"] = time.time() - t0
        rows = r.pop("rows")
        if rows is not None:
            rows.write_parquet(OUT / f"{sym}_{fq}_rows.parquet")
        with open(p, "wb") as fh:
            pickle.dump(r, fh)
        print(f"{sym} {fq} done in {r['secs']:.0f}s", flush=True)


def main(argv: list[str] | None = None) -> int:
    a = argv if argv is not None else sys.argv[1:]
    if a and a[0] == "run":
        only = set(a[3].split(",")) if len(a) > 3 and a[3] != "-" else None
        syms = a[2].split(",") if len(a) > 2 and a[2] != "-" else None
        run_group(a[1], only, syms)
        return 0
    if a and a[0] == "analyse":
        from ai_trader.research.modx import stage1_analyse as A

        A.analyse(record="--record" in a)
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main())
