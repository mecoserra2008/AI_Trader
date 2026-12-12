"""WKMMX (2): Fourier / cycle skew adapted from the IMC Prosperity 4 ACO strategy (H-WKMMX-7, H-WKMMX-8).

    uv run python -m ai_trader.research.wkmmx_fourier run   -> data/research/wkmmx/four_rep.parquet, four_fills.parquet,
                                                              four_sel.json, four_pred.json (suff. stats), four_bins.parquet

IMC (paper/imc_prosperity4_paper.tex, ACO market making): "Fit sine wave to 500-tick window every 100 ticks across
candidate periods {200, 250, ..., 600}. Normalize slope to [-1, 1] and scale by w_Fourier = 0.8"; quotes are FV +- 2 - skew.
Adaptation (frozen in WKMMX.yaml): every 15 min (t >= W) the trailing W log closes are fitted with [1, u, cos, sin] for each
P in PERIODS (least squares; the linear term detrends); the P with the largest explained sum of squares is kept; between
refits the fitted sinusoid is extrapolated; s_t = (-a sin(w u) + b cos(w u)) / sqrt(a^2 + b^2) in [-1, 1]. The quote centre
of book D is shifted by + w_skew s_t sigma_W (towards the forecast leg). Uses closes up to the refit minute only.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from ai_trader.research import wkmm_study as ws
from ai_trader.research import wkmmx_common as xc
from ai_trader.research import wkmmx_sim as xs

OUT = xc.OUT
PERIODS = (20, 30, 45, 60, 90, 120)
WINDOWS = (120, 240)
WEIGHTS = (0.5, 1.0, 2.0)
STEP = 15
W_PRED = 240
NBIN = 10


def designs(W: int):
    u = np.arange(W, dtype=float)
    out = []
    for P in PERIODS:
        if P > W:
            continue
        w = 2 * np.pi / P
        X = np.column_stack([np.ones(W), u, np.cos(w * u), np.sin(w * u)])
        out.append((P, w, np.linalg.pinv(X), X.T @ X))
    return out


def fourier_slope(C: np.ndarray, W: int, step: int = STEP) -> tuple[np.ndarray, np.ndarray]:
    """[T, N] normalised slope s_t in [-1, 1] (NaN before the first fit or for flat windows) and [T, N] chosen period."""
    T, N = C.shape
    x = np.log(C)
    s = np.full((T, N), np.nan)
    per = np.full((T, N), np.nan)
    ev = [t for t in range(T) if t % step == 0 and t >= W]
    if not ev:
        return s, per
    Y = np.stack([x[t - W + 1:t + 1].T for t in ev])                        # [E, N, W]
    best_ess = np.full(Y.shape[:2], -np.inf)
    A = np.zeros(Y.shape[:2])
    B = np.zeros(Y.shape[:2])
    Om = np.zeros(Y.shape[:2])
    Pb = np.zeros(Y.shape[:2])
    for P, w, pinv, XtX in designs(W):
        coef = Y @ pinv.T                                                   # [E, N, 4]
        ess = np.einsum("enk,kl,enl->en", coef, XtX, coef)
        better = ess > best_ess
        best_ess = np.where(better, ess, best_ess)
        A = np.where(better, coef[..., 2], A)
        B = np.where(better, coef[..., 3], B)
        Om = np.where(better, w, Om)
        Pb = np.where(better, P, Pb)
    amp = np.sqrt(A**2 + B**2)
    for k, t0 in enumerate(ev):
        t1 = ev[k + 1] if k + 1 < len(ev) else T
        u = (W - 1) + np.arange(t1 - t0)[:, None]                          # [h, 1]
        num = -A[k] * np.sin(Om[k] * u) + B[k] * np.cos(Om[k] * u)
        with np.errstate(divide="ignore", invalid="ignore"):
            s[t0:t1] = np.where(amp[k] > 1e-12, num / amp[k], np.nan)
        per[t0:t1] = Pb[k]
    return s, per


def configs() -> list[tuple[str, int, float]]:
    return [(f"F_W{W}_w{w:g}", W, w) for W in WINDOWS for w in WEIGHTS]


def run(c: dict) -> dict:
    rows, fl = [], []
    pred = {}                                                               # per weekend sufficient statistics (W_PRED)
    bins = {}
    ws.universe().set_index("symbol")
    for fri in c["frs"]:
        bk = xc.book(c, fri)
        if bk is None:
            continue
        seg = ws.segment(fri)
        kb, ka = xc.d_k(c, bk.aclass)
        sl = {W: fourier_slope(bk.C, W)[0] for W in WINDOWS}
        # predictive sufficient statistics: y15 on s (W = 240), every minute
        x = np.log(bk.C)
        T = len(x)
        s = sl[W_PRED][:T - 15]
        y = (x[15:] - x[:-15]) / bk.sig
        ok = np.isfinite(s) & np.isfinite(y)
        sv, yv = s[ok], y[ok]
        cls = np.broadcast_to(np.array([xc.CLASS_OF.get(a, a) for a in bk.aclass]), s.shape)[ok]
        pred[str(fri)] = {"segment": seg, "n": int(ok.sum()), "s": float(sv.sum()), "y": float(yv.sum()), "ss": float(sv @ sv),
                          "sy": float(sv @ yv), "yy": float(yv @ yv),
                          "by_class": {k: {"n": int((cls == k).sum()), "s": float(sv[cls == k].sum()), "y": float(yv[cls == k].sum()),
                                           "ss": float(sv[cls == k] @ sv[cls == k]), "sy": float(sv[cls == k] @ yv[cls == k])}
                                       for k in np.unique(cls)}}
        b = np.clip(((sv + 1) / 2 * NBIN).astype(int), 0, NBIN - 1)
        for bb in range(NBIN):
            m = b == bb
            key = (seg, bb)
            acc = bins.setdefault(key, [0, 0.0, 0.0])
            acc[0] += int(m.sum())
            acc[1] += float(yv[m].sum())
            acc[2] += float((yv[m] ** 2).sum())
        r = xs.simulate_center(bk, kb, ka)
        rows += xs.rows(bk, r, fri, "D")
        fl.append(xs.fills(bk, r, fri, "D"))
        for name, W, w in configs():
            sh = w * np.nan_to_num(sl[W]) * bk.sig
            r = xs.simulate_center(bk, kb, ka, sh)
            rows += xs.rows(bk, r, fri, name)
            ff = xs.fills(bk, r, fri, name)
            if len(ff):
                ff["s_at"] = np.nan_to_num(sl[W])[ff.m.values - 1, ff.j.values]
                fl.append(ff)
        print(fri, flush=True)
    rep = pd.DataFrame(rows)
    rep.to_parquet(OUT / "four_rep.parquet", index=False)
    fills = pd.concat([f for f in fl if len(f)], ignore_index=True)
    fills = fills[["fri", "segment", "strat", "symbol", "aclass", "side", "m", "mk1", "mk5", "mk15", "mk60", "s_at"]]
    fills.to_parquet(OUT / "four_fills.parquet", index=False)
    ins = rep[rep.segment == "llm_in_sample"]
    sc = ins.groupby("strat").net.mean()
    names = [n for n, _, _ in configs()]
    chosen = max(names, key=lambda n: sc.get(n, -np.inf))
    sel = {"scores": {k: float(v) for k, v in sc.items()}, "chosen": chosen, "trials": len(names)}
    (OUT / "four_sel.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    (OUT / "four_pred.json").write_text(json.dumps(pred, indent=1), encoding="utf-8")
    pd.DataFrame([{"segment": k[0], "bin": k[1], "n": v[0], "mean_y15": v[1] / max(v[0], 1),
                   "se": np.sqrt(max(v[2] / max(v[0], 1) - (v[1] / max(v[0], 1)) ** 2, 0) / max(v[0], 1))}
                  for k, v in bins.items()]).to_parquet(OUT / "four_bins.parquet", index=False)
    return sel


def suff_ols(stats: list[dict]) -> dict:
    """y = a + b s from per-cluster sums (n, s, y, ss, sy); cluster-robust SE (statsmodels small-sample factor)."""
    n = sum(d["n"] for d in stats)
    G = sum(1 for d in stats if d["n"] > 0)
    if n < 30 or G < 3:
        return {"slope": np.nan, "se": np.nan, "t": np.nan, "n": n, "g": G}
    XtX = np.array([[n, sum(d["s"] for d in stats)], [sum(d["s"] for d in stats), sum(d["ss"] for d in stats)]])
    Xty = np.array([sum(d["y"] for d in stats), sum(d["sy"] for d in stats)])
    a, b = np.linalg.solve(XtX, Xty)
    S = np.array([[d["y"] - a * d["n"] - b * d["s"], d["sy"] - a * d["s"] - b * d["ss"]] for d in stats if d["n"] > 0])
    inv = np.linalg.inv(XtX)
    V = inv @ (S.T @ S) @ inv * (G / (G - 1)) * ((n - 1) / (n - 2))
    se = float(np.sqrt(V[1, 1]))
    return {"slope": float(b), "se": se, "t": float(b / se), "n": int(n), "g": int(G), "const": float(a)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.parse_args(argv)
    print(json.dumps(run(xc.ctx()), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())