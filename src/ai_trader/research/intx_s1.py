"""INTX stage 2, H-INTX-S1: trade the supported regime-dependent structures (here: the H-INTX-1 TVAR).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.intx_s1 run --tf 1h    -> data/research/intx/s1/<tf>_<SYM>.npz
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.intx_s1 eval           -> data/research/intx/s1_eval.json

Same walk-forward as intx_var (semiannual origins, HoW-scaled Y, p by BIC, holdout from the fit on rows < cutoff). At
each bar close t the fitted TVAR (regime fixed at its value at t, exogenous regressors held) is iterated h steps to a
predicted cumulative z; predicted return = sigma_{t+1|t} x sum of predicted z. Horizon h in {1, 4, 24} bars: "best
horizon from the IS fit" = the h with the highest pooled IS correlation between predicted and realised cumulative
return (walk-forward forecasts, cost-free). Trade sign(prediction) when |prediction| > c x round-trip cost (c 1, 2),
non-overlapping per symbol, hold h bars, taker in and out: cost per side = 5.5 bp + DCX half-spread(24 h turnover) +
2 bp slip; results also at 1.5x costs. 15m and 1d were not run: the H-INTX-1 structure was only fit at 1h / 4h (the
registered 4000-row minimum cannot be met at 1d).
"""

from __future__ import annotations

import argparse
from itertools import combinations

import numpy as np
import polars as pl
from scipy import stats

from ai_trader.research import intx_common as C
from ai_trader.research import intx_var as V
from ai_trader.research.intx_data import CUT_MS, L_UNIV, OUT, T1, load_panel

SDIR = OUT / "s1"
HS = (1, 4, 24)
CS = (1.0, 2.0)
TAKER, SLIP = 5.5e-4, 2.0e-4


def half_spread(turn24: np.ndarray) -> np.ndarray:
    return 0.5 * np.exp(6.21 - 0.309 * np.log(np.maximum(turn24, 1.0))) * 1e-4


def how_ms(y: np.ndarray, hb: np.ndarray, train: np.ndarray, nb: int, kappa: float = 20.0):
    ok = train & np.isfinite(y)
    mu, sd = y[ok].mean(), y[ok].std()
    n = np.bincount(hb[ok], minlength=nb).astype(float)
    s1 = np.bincount(hb[ok], weights=y[ok], minlength=nb)
    s2 = np.bincount(hb[ok], weights=y[ok] ** 2, minlength=nb)
    m = (s1 + kappa * mu) / (n + kappa)
    s = np.sqrt(np.maximum((s2 + kappa * (sd ** 2 + mu ** 2)) / (n + kappa) - m ** 2, 1e-12))
    return m, s


def forecast_paths(m: dict, Xnext: np.ndarray, q: np.ndarray, n: int, p: int, hmax: int) -> np.ndarray:
    """Iterate the TVAR mean hmax steps from design rows Xnext (= X of target t+1), regime fixed by q.
    Returns (rows, hmax) predicted scaled z (component 0)."""
    r1 = q <= m["c"]
    X = Xnext.copy()
    out = np.zeros((len(X), hmax))
    nlag = n * p
    for k in range(hmax):
        Y = np.where(r1[:, None], X @ m["B1"], X @ m["B2"])
        out[:, k] = Y[:, 0]
        lags = X[:, 1:1 + nlag]
        X[:, 1:1 + nlag] = np.hstack([Y, lags[:, :nlag - n]]) if p > 1 else Y
    return out


def run_symbol(df: pl.DataFrame, tf: str, sym: str) -> dict | None:
    cfg = V.TF_CFG[tf]
    a = V.symbol_arrays(df, cfg, sym)
    g = df.filter(pl.col("symbol") == sym).sort("ts")
    num = lambda c: g[c].cast(pl.Float64).fill_null(np.nan).fill_nan(np.nan).to_numpy()   # noqa: E731
    r, sig, turn = num("r"), num("sig"), num("turn")
    ts, Y, EX = a["ts"], a["Y"], a["EX"]
    T = len(ts)
    valid = np.isfinite(Y).all(1)
    origins = [o for o in V.ORIGIN_MS if (valid & (ts < o)).sum() >= V.MIN_TRAIN]
    if not origins:
        return None
    tr0 = ts < origins[0]
    p = V.choose_p(V.how_scale(Y, a["hb"], tr0, cfg["nb"]),
                   (EX - np.nanmean(EX[tr0], 0)) / np.nanstd(EX[tr0], 0), tr0, cfg["pmax"])
    hmax = max(HS)
    PRED = {k: np.full((T, len(HS)), np.nan) for k in V.QVARS}       # predicted cumulative return at origin t
    bounds = origins + [ts[-1] + 1]
    n = Y.shape[1]
    for o, o2 in zip(bounds[:-1], bounds[1:]):
        tr = ts < o
        Ys = V.how_scale(Y, a["hb"], tr, cfg["nb"])
        mz, sz = how_ms(Y[:, 0], a["hb"], tr, cfg["nb"])
        mu, sd = np.nanmean(EX[tr], 0), np.nanstd(EX[tr], 0)
        EXs = (EX - mu) / np.where(sd > 0, sd, 1.0)
        rows, X, Yt = V.design(Ys, EXs, p)
        qlag = {k: v[rows - 1] for k, v in a["Q"].items()}
        okq = np.all([np.isfinite(v) for v in qlag.values()], axis=0)
        trr = (ts[rows] < o) & okq
        # forecast origin t = target row - 1; keep origins inside [o, o2)
        org = rows - 1
        te = (ts[org] >= o) & (ts[org] < o2) & okq
        if te.sum() == 0:
            continue
        for k in V.QVARS:
            mt = V.fit_tvar(X[trr], Yt[trr], qlag[k][trr])
            if mt is None:
                continue
            path = forecast_paths(mt, X[te], qlag[k][te], n, p, hmax)          # scaled z, steps t+1..t+hmax
            o_idx = org[te]
            steps = np.arange(1, hmax + 1)
            hb_f = V.how_bucket(ts[o_idx][:, None] + steps[None, :] * cfg["bar_h"] * V.H, cfg["bar_h"])
            zf = mz[hb_f] + sz[hb_f] * path
            cz = np.cumsum(zf, 1)
            s_next = sig[np.minimum(o_idx + 1, T - 1)]
            for j, h in enumerate(HS):
                PRED[k][o_idx, j] = s_next * cz[:, h - 1]
    # realised forward cumulative returns and costs
    R = np.full((T, len(HS)), np.nan)
    cs = np.r_[0.0, np.cumsum(np.where(np.isfinite(r), r, 0.0))]
    cn = np.r_[0, np.cumsum(np.isfinite(r))]
    for j, h in enumerate(HS):
        t = np.arange(T - h)
        ok = (cn[t + h + 1] - cn[t + 1]) == h
        R[t[ok], j] = (cs[t + h + 1] - cs[t + 1])[ok]
    bars_day = 24 // cfg["bar_h"]
    t24 = pl.Series(turn).fill_nan(None).rolling_sum(bars_day, min_samples=bars_day // 2).fill_null(np.nan).to_numpy()
    rt = 2 * (TAKER + half_spread(t24) + SLIP)
    SDIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SDIR / f"{tf}_{sym}.npz", ts=ts, member=a["member"], R=R, rt=rt,
                        **{f"pred_{k}": v for k, v in PRED.items()})
    return {"p": p}


def run(tf: str) -> None:
    df = load_panel(tf)
    for s in L_UNIV:
        if (SDIR / f"{tf}_{s}.npz").exists():
            continue
        print(tf, s, run_symbol(df, tf, s), flush=True)


# ------------------------------------------------------------------ evaluation


def trades(pred: np.ndarray, R: np.ndarray, rt: np.ndarray, member: np.ndarray, h: int, c: float, cost_mult: float = 1.0):
    """Non-overlapping trades: returns (entry index, sign, gross, net)."""
    idx, sg, gr, nt = [], [], [], []
    t, T = 0, len(pred)
    while t < T:
        if member[t] and np.isfinite(pred[t]) and np.isfinite(R[t]) and np.isfinite(rt[t]) and abs(pred[t]) > c * rt[t]:
            s = np.sign(pred[t])
            idx.append(t)
            sg.append(s)
            gr.append(s * R[t])
            nt.append(s * R[t] - cost_mult * rt[t])
            t += h
        else:
            t += 1
    return np.array(idx, int), np.array(sg), np.array(gr), np.array(nt)


def day_t(ts: np.ndarray, x: np.ndarray) -> dict:
    """Mean per trade with day-clustered (per-day sums, NW over days) t."""
    if len(x) < 10:
        return {"n": int(len(x)), "mean": float(np.mean(x)) if len(x) else float("nan"), "t": float("nan")}
    day = ts // 86_400_000
    u, inv = np.unique(day, return_inverse=True)
    s = np.bincount(inv, weights=x)
    c = np.bincount(inv)
    m = x.mean()
    e = s - m * c
    L = C.nw_lag(len(u))
    v = e @ e
    for k in range(1, L + 1):
        v += 2 * (1 - k / (L + 1)) * (e[k:] @ e[:-k])
    se = np.sqrt(v) / len(x)
    t = m / se
    return {"n": int(len(x)), "mean": float(m), "t": float(t), "p_gt": float(stats.norm.sf(t)), "days": int(len(u))}


def dsr(sr: float, n: int, sr_trials: np.ndarray, skew: float, kurt: float) -> float:
    """Deflated Sharpe ratio (Bailey & Lopez de Prado 2014) of a per-trade Sharpe sr over n trades."""
    k = len(sr_trials)
    if k < 2 or n < 10:
        return float("nan")
    v = np.var(sr_trials, ddof=1)
    em = 0.5772156649
    sr0 = np.sqrt(v) * ((1 - em) * stats.norm.ppf(1 - 1 / k) + em * stats.norm.ppf(1 - 1 / (k * np.e)))
    den = np.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr ** 2, 1e-12))
    return float(stats.norm.cdf((sr - sr0) * np.sqrt(n - 1) / den))


def pbo(M: np.ndarray, S: int = 8) -> float:
    """CSCV probability of backtest overfitting; M = (blocks-able time rows, variants) of P&L (NaN = 0)."""
    M = np.nan_to_num(M)
    T, N = M.shape
    if N < 2 or T < S:
        return float("nan")
    blocks = np.array_split(np.arange(T), S)
    lam = []
    for comb in combinations(range(S), S // 2):
        tr = np.concatenate([blocks[i] for i in comb])
        te = np.concatenate([blocks[i] for i in range(S) if i not in comb])
        def sh(x):
            sd = x.std(0)
            return np.where(sd > 0, x.mean(0) / np.where(sd > 0, sd, 1), 0)
        best = int(np.argmax(sh(M[tr])))
        oos = sh(M[te])
        rank = (oos < oos[best]).sum() / (N - 1) if N > 1 else 0.5
        w = min(max(rank, 1e-6), 1 - 1e-6)
        lam.append(np.log(w / (1 - w)))
    return float(np.mean(np.array(lam) <= 0))


def evaluate(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    variants = []
    data = {}
    for tf in ("1h", "4h"):
        for s in L_UNIV:
            pth = SDIR / f"{tf}_{s}.npz"
            if pth.exists():
                z = np.load(pth)
                data[(tf, s)] = {k: z[k] for k in z.files}
    out: dict = {"cells": [], "best_h": {}}
    daily: dict = {}
    for tf in ("1h", "4h"):
        for k in V.QVARS:
            # best horizon on IS: pooled correlation of predicted vs realised cumulative return
            cor = []
            for j, h in enumerate(HS):
                P, Rr = [], []
                for (tf_, s), d in data.items():
                    if tf_ != tf:
                        continue
                    m = (d["ts"] < CUT_MS) & d["member"] & np.isfinite(d[f"pred_{k}"][:, j]) & np.isfinite(d["R"][:, j])
                    P.append(d[f"pred_{k}"][m, j])
                    Rr.append(d["R"][m, j])
                P, Rr = np.concatenate(P), np.concatenate(Rr)
                cor.append(float(np.corrcoef(P, Rr)[0, 1]))
            jb = int(np.argmax(cor))
            h = HS[jb]
            out["best_h"][f"{tf}_{k}"] = {"h": h, "is_corr": dict(zip(map(str, HS), cor))}
            for c in CS:
                for jj, hh in enumerate(HS):                      # all horizons tracked for DSR / PBO
                    recs = {"ts": [], "net": [], "gross": [], "net15": [], "rand": [], "unc": []}
                    for (tf_, s), d in data.items():
                        if tf_ != tf:
                            continue
                        pr = d[f"pred_{k}"][:, jj]
                        Rv = d["R"][:, jj]
                        i, sg, gr, nt = trades(pr, Rv, d["rt"], d["member"], hh, c)
                        _, _, _, nt15 = trades(pr, Rv, d["rt"], d["member"], hh, c, 1.5)
                        if len(i) == 0:
                            continue
                        recs["ts"].append(d["ts"][i])
                        recs["net"].append(nt)
                        recs["gross"].append(gr)
                        recs["net15"].append(nt15 if len(nt15) == len(nt) else np.resize(nt15, len(nt)))
                        # random entry: same count, random eligible times, random side
                        elig = np.flatnonzero(d["member"] & np.isfinite(Rv) & np.isfinite(d["rt"]) & np.isfinite(pr))
                        ri = rng.choice(elig, size=len(i), replace=len(elig) < len(i))
                        recs["rand"].append(rng.choice([-1.0, 1.0], len(i)) * Rv[ri] - d["rt"][ri])
                        ism = (d["ts"] < CUT_MS) & np.isfinite(Rv)
                        usign = np.sign(np.nanmean(Rv[ism])) or 1.0
                        recs["unc"].append(usign * Rv[i] - d["rt"][i])
                    if not recs["ts"]:
                        continue
                    ts_ = np.concatenate(recs["ts"])
                    R_ = {kk: np.concatenate(v) for kk, v in recs.items() if kk != "ts"}
                    key = f"{tf}_{k}_c{c:g}_h{hh}"
                    daily[key] = (ts_, R_["net"])
                    if hh != h:
                        continue
                    cell = {"tf": tf, "structure": f"TVAR_{k}", "c": c, "h": hh}
                    for seg, m in C.seg_mask(ts_).items():
                        sk = "is" if seg == "llm_in_sample" else "ho"
                        if m.sum() == 0:
                            continue
                        cell[sk] = day_t(ts_[m], R_["net"][m])
                        cell[f"{sk}_gross"] = day_t(ts_[m], R_["gross"][m])
                        cell[f"{sk}_net15"] = day_t(ts_[m], R_["net15"][m])
                        cell[f"{sk}_vs_random"] = day_t(ts_[m], R_["net"][m] - R_["rand"][m])
                        cell[f"{sk}_vs_uncond"] = day_t(ts_[m], R_["net"][m] - R_["unc"][m])
                    out["cells"].append(cell)
    # DSR over all variants (per-trade Sharpe, IS), PBO by CSCV on daily IS P&L
    srs = {}
    for key, (ts_, x) in daily.items():
        m = ts_ < CUT_MS
        if m.sum() >= 10 and x[m].std() > 0:
            srs[key] = (x[m].mean() / x[m].std(), int(m.sum()), float(stats.skew(x[m])), float(stats.kurtosis(x[m], fisher=False)))
    trials = np.array([v[0] for v in srs.values()])
    alld = np.unique(np.concatenate([ts_[ts_ < CUT_MS] // 86_400_000 for ts_, _ in daily.values()]))
    pos = {d: i for i, d in enumerate(alld)}
    Mx = np.zeros((len(alld), len(daily)))
    for j, (ts_, x) in enumerate(daily.values()):
        m = ts_ < CUT_MS
        for d, v in zip(ts_[m] // 86_400_000, x[m]):
            Mx[pos[d], j] += v
    out["pbo"] = pbo(Mx)
    out["n_trials"] = len(trials)
    p_is = C.holm([c["is"].get("p_gt", np.nan) if c.get("is") else np.nan for c in out["cells"]])
    for c, ph in zip(out["cells"], p_is):
        key = f"{c['tf']}_{c['structure'].split('_', 1)[1]}_c{c['c']:g}_h{c['h']}"
        sr, n, sk, ku = srs.get(key, (np.nan, 0, 0, 3))
        c["holm_is"] = ph
        c["dsr"] = dsr(sr, n, trials, sk, ku) if sr == sr else float("nan")
        ok = (c.get("is", {}).get("mean", -1) > 0 and ph < 0.05 and c.get("ho", {}).get("mean", -1) > 0
              and c.get("ho", {}).get("t", 0) >= 1 and c["dsr"] >= 0.95 and out["pbo"] < 0.5
              and c.get("is_vs_random", {}).get("mean", -1) > 0 and c.get("is_vs_uncond", {}).get("mean", -1) > 0)
        c["std_pass"] = bool(ok)
    n_pass = sum(c["std_pass"] for c in out["cells"])
    p_lt = [float(stats.norm.cdf(c["is"]["t"])) if c.get("is") and np.isfinite(c["is"].get("t", np.nan)) else np.nan
            for c in out["cells"]]
    rev = [c for c, ph in zip(out["cells"], C.holm(p_lt)) if ph == ph and ph < 0.05]
    v_is = "supports" if n_pass > 0 else ("contradicts" if len(rev) >= len(out["cells"]) / 2 else "inconclusive")
    v_ho = "supports" if n_pass > 0 else ("contradicts" if v_is == "contradicts" and
                                          sum(1 for c in out["cells"] if c.get("ho", {}).get("mean", 0) < 0) >= len(out["cells"]) / 2
                                          else "inconclusive")
    out["n_std_pass"] = n_pass
    out["n_is_negative_holm"] = len(rev)
    out["verdict"] = {"llm_in_sample": v_is, "clean_holdout": v_ho}
    C.save_json("s1_eval.json", out)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "eval"])
    ap.add_argument("--tf", default="1h")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.tf)
    else:
        print(evaluate()["verdict"])


if __name__ == "__main__":
    main()
