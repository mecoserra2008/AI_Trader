"""ACFR part 1 (compute pass): within-regime ACF / PACF of returns, vol proxies, log RV and signed flow, per asset and
pooled, with daily-aggregated sufficient statistics for Driscoll-Kraay inference and the bootstrap.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.acfr.part1 run <freq>     # 5m 15m 1h 4h 1d

Output data/research/acfr/p1/{freq}_{series}.npz:
  A, B, T2, N [value, lag, day]  daily sums over pairs (t, t-k) both labelled value (A = sum e_t e_{t-k}, B = 0.5 sum
                                 (e_t^2 + e_{t-k}^2), T2 = sum (e_t e_{t-k})^2, N = count); e standardised per asset /
                                 value / segment; a pair belongs to the day of its later bar and only if both bars are in
                                 the same segment.
  At, Bt, T2t, Nt [asset, value, lag, seg]  per-asset totals.
and data/research/acfr/p1/{freq}_pacf.json (per-asset OLS PACF with White SEs) / {freq}_cards.json (assumption cards).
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

OUT = D.OUT / "p1"
SERIES = ("z", "r_ds", "zd", "absr", "r2", "absz", "lrv", "f_ds")
PACF_SERIES = ("z", "absr", "lrv", "f_ds")
FAMS = {"all": (0,), "g1": tuple(range(9)), "g2": (0, 1, 2), "g3": (0, 1), "g4": (0, 1), "g5": (0, 1), "g6": (0, 1),
        "g7": (0, 1)}
VALUES = [(f, v) for f, vs in FAMS.items() for v in vs]           # 23 (family, value) cells
KMAX = 20
KP = 10
NDAY = int((D.CUTOFF_MS + 200 * S.DAY - D.T0_MS) // S.DAY) + 1      # covers 2021-01-01 .. 2027-01-17
SEGS = ("llm_in_sample", "clean_holdout")
RET_SERIES = ("z", "r_ds", "zd")
IS_DAYS = (D.T0_MS + np.arange(NDAY) * S.DAY) < D.CUTOFF_MS
SKIP_G1 = ("5m", "15m")       # v0 cells (G1, descriptive only, not in any verdict family) skipped at 5m / 15m for compute


def series_of(b: dict, name: str) -> np.ndarray:
    if name == "absr":
        return np.abs(b["r_ds"])
    if name == "r2":
        return b["r_ds"] ** 2
    if name == "absz":
        return np.abs(b["z"].astype(float))
    return b[name].astype(float)


def labels_of(b: dict, fam: str, x: np.ndarray) -> np.ndarray:
    if fam == "all":
        return np.where(np.isfinite(x), 0, -1).astype(np.int8)
    return b[fam]


def lag_pairs(x: np.ndarray, lab: np.ndarray, g: int, k: int):
    """(x_t, x_{t-k}, t) for pairs exactly k bars apart, both finite and both labelled g."""
    ing = (lab == g) & np.isfinite(x)
    ok = ing[k:] & ing[:-k]
    t = np.flatnonzero(ok) + k
    return x[t], x[t - k], t


def standardise(x: np.ndarray, lab: np.ndarray, g: int, is_mask: np.ndarray) -> np.ndarray:
    e = np.full(len(x), np.nan)
    ing = (lab == g) & np.isfinite(x)
    for seg in (is_mask, ~is_mask):
        sel = ing & seg
        if sel.sum() < 30:
            continue
        m, s = x[sel].mean(), x[sel].std()
        if s > 0:
            e[sel] = (x[sel] - m) / s
    return e


def card(x: np.ndarray) -> dict:
    from ai_trader.research.modx import harness as H

    x = x[np.isfinite(x)]
    if len(x) < 500:
        return {"n": int(len(x))}
    out = H.adf_kpss(x[-20000:])
    from scipy import stats as st

    jb = st.jarque_bera(x)
    out.update({"n": int(len(x)), "lb10_p": H.ljung_box(x[-50000:], 10), "lb10_sq_p": H.ljung_box(x[-50000:] ** 2, 10),
                "arch_p": H.arch_lm(x[-50000:], 10), "jb_p": float(jb.pvalue), "skew": float(st.skew(x)),
                "exkurt": float(st.kurtosis(x)), "hill_alpha": H.hill_alpha(x)})
    return out


def run(freq: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    syms = D.A20
    nv = len(VALUES)
    pacf_out: dict = {}
    cards: dict = {}
    for name in SERIES:
        p = OUT / f"{freq}_{name}.npz"
        if p.exists():
            print("skip", freq, name, flush=True)
            continue
        t0 = time.time()
        A = np.zeros((nv, KMAX, NDAY))
        Bs = np.zeros((nv, KMAX, NDAY))
        T2 = np.zeros((nv, KMAX, NDAY))
        N = np.zeros((nv, KMAX, NDAY))
        At = np.zeros((len(syms), nv, KMAX, 2))
        Bt, T2t, Nt = np.zeros_like(At), np.zeros_like(At), np.zeros_like(At)
        for ia, sym in enumerate(syms):
            keys = ("ts", "z", "r_ds", "zd", "lrv", "f_ds") + tuple(FAMS)[1:]
            b = D.load(sym, freq, keys)
            x = series_of(b, name)
            if not np.isfinite(x).any():
                continue
            ts = b["ts"]
            is_m = ts < D.CUTOFF_MS
            day = ((ts - D.T0_MS) // S.DAY).astype(np.int64)
            if name in PACF_SERIES or name in ("r_ds", "zd"):
                cards.setdefault(name, {})[sym] = {seg: card(x[m]) for seg, m in zip(SEGS, (is_m, ~is_m))}
            for iv, (fam, g) in enumerate(VALUES):
                if fam == "g1" and freq in SKIP_G1:
                    continue
                lab = labels_of(b, fam, x)
                if not (lab == g).any():
                    continue
                e = standardise(x, lab, g, is_m)
                fin = np.isfinite(e)
                for k in range(1, KMAX + 1):
                    ok = fin[k:] & fin[:-k] & (is_m[k:] == is_m[:-k])
                    if not ok.any():
                        continue
                    a, c = e[k:][ok], e[:-k][ok]
                    pr = a * c
                    d = day[k:][ok]
                    ad = np.bincount(d, pr, minlength=NDAY)[:NDAY]
                    bd = np.bincount(d, 0.5 * (a * a + c * c), minlength=NDAY)[:NDAY]
                    nd = np.bincount(d, minlength=NDAY)[:NDAY].astype(float)
                    A[iv, k - 1] += ad
                    Bs[iv, k - 1] += bd
                    N[iv, k - 1] += nd
                    At[ia, iv, k - 1] += (ad[IS_DAYS].sum(), ad[~IS_DAYS].sum())
                    Bt[ia, iv, k - 1] += (bd[IS_DAYS].sum(), bd[~IS_DAYS].sum())
                    Nt[ia, iv, k - 1] += (nd[IS_DAYS].sum(), nd[~IS_DAYS].sum())
                    if name in RET_SERIES:
                        td = np.bincount(d, pr * pr, minlength=NDAY)[:NDAY]
                        T2[iv, k - 1] += td
                        T2t[ia, iv, k - 1] += (td[IS_DAYS].sum(), td[~IS_DAYS].sum())
                if name in PACF_SERIES and fam != "g1" and not (freq == "5m" and (sym not in D.MODX or fam in ("g3", "g4", "g6"))):
                    # 5m: OLS PACF only for the 8 MODX crypto and families all / g2 / g5 / g7 (compute; DL PACF from the pooled ACF covers all)
                    ing = (lab == g).astype(np.int64)
                    cs = np.r_[0, np.cumsum(ing)]
                    allg = np.zeros(len(x), bool)
                    allg[KP:] = (cs[KP + 1:] - cs[:-KP - 1]) == KP + 1
                    for seg, m in zip(SEGS, (is_m, ~is_m)):
                        msk = allg & m
                        msk[KP:] &= m[:-KP]                        # whole window inside the segment
                        pac, se, n = S.pacf_ols(x, msk, KP)
                        pacf_out.setdefault(name, {}).setdefault(f"{fam}:{g}", {}).setdefault(seg, {})[sym] = {
                            "pacf": pac.tolist(), "se": se.tolist(), "n": n}
            del b, x
            gc.collect()
        np.savez_compressed(p, A=A.astype(np.float32), B=Bs.astype(np.float32), T2=T2.astype(np.float32),
                            N=N.astype(np.float32), At=At, Bt=Bt, T2t=T2t, Nt=Nt, syms=np.array(syms),
                            values=np.array([f"{f}:{v}" for f, v in VALUES]))
        del A, Bs, T2, N
        gc.collect()
        print(f"{freq} {name} done {time.time() - t0:.0f}s", flush=True)
    if pacf_out:
        old = {}
        pp = OUT / f"{freq}_pacf.json"
        if pp.exists():
            old = json.loads(pp.read_text(encoding="utf-8"))
        old.update(pacf_out)
        pp.write_text(json.dumps(old, default=lambda o: None if (isinstance(o, float) and not math.isfinite(o)) else o),
                      encoding="utf-8")
    if cards:
        pc = OUT / f"{freq}_cards.json"
        old = json.loads(pc.read_text(encoding="utf-8")) if pc.exists() else {}
        old.update(cards)
        pc.write_text(json.dumps(old, default=float), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    a = argv if argv is not None else sys.argv[1:]
    if len(a) >= 2 and a[0] == "run":
        run(a[1])
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main())
