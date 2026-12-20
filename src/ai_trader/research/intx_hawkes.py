"""INTX H-INTX-5: discretised multivariate Hawkes on system M (1-minute bins), exponential vs power-law kernels.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.intx_hawkes run    -> data/research/intx/hawkes.json

Streams per symbol (minute k active if >= 1 event): long liquidations, short liquidations (side of the liquidated
position), |r_1m| > 3 sigma up / down (sigma^2 = EWMA hl 60 min of r^2 over minutes <= k-1), large print (max single
print notional > its trailing 24 h 99th percentile, minutes <= k-1). P(active) = 1 - exp(-lambda),
lambda_ik = mu_i s_i(hour) + sum_j n_ij (phi * e_j)(k-1), phi of unit mass on lags 1..360 minutes, so n_ij is the
branching coefficient j -> i. Kernel shape profiled on FIT (first half of the minutes), linear parameters >= 0 by MLE.
Minutes without a flow candle (collector down) are unknown: no likelihood, no events. All of it is clean_holdout.
"""

from __future__ import annotations

import argparse
import math
from datetime import UTC, datetime

import numpy as np
import polars as pl
from scipy import optimize, stats
from scipy.signal import fftconvolve
from scipy.special import gammaln

from ai_trader.research import intx_common as C
from ai_trader.research.intx_data import refuse_spy

SYMS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ENAUSDT", "HYPEUSDT", "NEARUSDT", "ZECUSDT", "1000PEPEUSDT")
refuse_spy(SYMS)
START = datetime(2026, 11, 9, 0, 0, tzinfo=UTC)          # liquidations start 11-08 ~01:00-03:30 UTC; 1 day of warm-up
END = datetime(2026, 12, 20, 0, 0, tzinfo=UTC)
AS_OF = datetime(2026, 12, 20, 14, 0, tzinfo=UTC)
M = 60_000
L = 360
STREAMS = ("liq_long", "liq_short", "burst_up", "burst_dn", "print")
EXP_HL = (1.0, 2.0, 5.0, 10.0, 30.0, 60.0)
PL_ALPHA = (0.1, 0.25, 0.5, 0.75, 1.0, 1.5)
PL_C = (1.0, 5.0)


# ------------------------------------------------------------------ kernels / model (pure, tested)


def kernel(kind: str, a: float, c: float = 1.0) -> np.ndarray:
    lag = np.arange(1, L + 1, dtype=float)
    if kind == "exp":
        k = 0.5 ** (lag / a)
    else:
        k = (lag + c) ** (-(1.0 + a))
    return k / k.sum()


def excitation(E: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """U[k, j] = sum_{l=1..L} phi[l-1] E[k-l, j] (strictly past)."""
    T = E.shape[0]
    U = np.empty_like(E, dtype=float)
    for j in range(E.shape[1]):
        full = fftconvolve(E[:, j].astype(float), phi)[:T]
        U[:, j] = np.r_[0.0, full[:-1]]
    return np.maximum(U, 0.0)


def nll_grad(theta: np.ndarray, Z: np.ndarray, e: np.ndarray) -> tuple[float, np.ndarray]:
    """Cloglog Bernoulli with linear intensity lambda = Z theta (theta >= 0)."""
    lam = np.maximum(Z @ theta, 1e-12)
    q = np.exp(-lam)
    ll = np.where(e > 0, np.log1p(-q), -lam)
    g = np.where(e > 0, q / np.maximum(1 - q, 1e-300), -1.0)
    return float(-ll.sum()), -(Z.T @ g)


def fit_stream(Z: np.ndarray, e: np.ndarray, fixed_zero: tuple[int, ...] = ()) -> tuple[np.ndarray, float]:
    k = Z.shape[1]
    x0 = np.r_[max(e.mean(), 1e-4), np.full(k - 1, 0.05)]
    bounds = [(1e-8, None)] + [(0.0, None)] * (k - 1)
    for j in fixed_zero:
        x0[j] = 0.0
        bounds[j] = (0.0, 0.0)
    r = optimize.minimize(nll_grad, x0, args=(Z, e), jac=True, method="L-BFGS-B", bounds=bounds,
                          options={"maxiter": 500})
    return r.x, -float(r.fun)


def ll_rows(theta: np.ndarray, Z: np.ndarray, e: np.ndarray) -> np.ndarray:
    lam = np.maximum(Z @ theta, 1e-12)
    return np.where(e > 0, np.log1p(-np.exp(-lam)), -lam)


def chibar_p(lr: float, k: int) -> float:
    """Boundary LR p-value: chi-bar-squared mixture sum_{j=1..k} C(k,j)/2^k P(chi2_j > lr) (independent constraints)."""
    if lr <= 0:
        return 1.0
    return float(min(1.0, sum(math.comb(k, j) / 2 ** k * stats.chi2.sf(lr, j) for j in range(1, k + 1))))


def hour_factor(e: np.ndarray, hour: np.ndarray, fit: np.ndarray, kappa: float = 200.0) -> np.ndarray:
    """Hour-of-day multiplicative factor (mean 1 over FIT minutes), shrunk toward 1."""
    m = fit
    tot = e[m].mean() if m.any() else 0.0
    n = np.bincount(hour[m], minlength=24).astype(float)
    s = np.bincount(hour[m], weights=e[m], minlength=24)
    f = (s + kappa * tot) / (n + kappa) / max(tot, 1e-9)
    return f[hour]


def design_Z(sfac: np.ndarray, U: np.ndarray) -> np.ndarray:
    return np.column_stack([sfac, U])


def expected_counts_all(TH: np.ndarray, S: np.ndarray, E: np.ndarray, phi: np.ndarray, starts: np.ndarray,
                        H: int = 60) -> np.ndarray:
    """Mean-field expected number of active minutes per stream in [s, s+H) for each start s, given events < s.
    TH (d, 1+d) per-stream [mu, n_i1..n_id]; S (T, d) hour factors; E (T, d) events. Returns (len(starts), d)."""
    d = E.shape[1]
    out = np.zeros((len(starts), d))
    mu = TH[:, 0]
    N = TH[:, 1:]                                          # N[i, j] = n_ij
    # Phi[m, w] weight of window position w (time s-L+w) for offset m: lag = m + L - w in 1..L
    m_idx = np.arange(H)[:, None]
    w_idx = np.arange(L)[None, :]
    lag = m_idx + L - w_idx
    Phi = np.where((lag >= 1) & (lag <= L), phi[np.clip(lag - 1, 0, L - 1)], 0.0)
    for b, s in enumerate(starts):
        win = E[s - L:s].astype(float)                     # (L, d)
        Up = Phi @ win                                     # (H, d) excitation from realised past
        ex = np.zeros((H, d))                              # expected activations inside the hour
        tot = np.zeros(d)
        for m in range(H):
            Ui = Up[m] + (phi[:m][::-1] @ ex[:m] if m else 0.0)
            lam = mu * S[s + m] + N @ Ui
            pa = 1 - np.exp(-np.maximum(lam, 0))
            ex[m] = pa
            tot += pa
        out[b] = tot
    return out


def poisson_lpmf(k: np.ndarray, mu: np.ndarray) -> np.ndarray:
    mu = np.maximum(mu, 1e-9)
    return k * np.log(mu) - mu - gammaln(k + 1)


# ------------------------------------------------------------------ data


def minute_frame(sym: str, lake) -> dict:
    t0, t1 = int(START.timestamp() * 1000) - 2 * 86_400_000, int(END.timestamp() * 1000)
    f = lake.read_asof("flow_1m", AS_OF, symbols=[sym], start=datetime.fromtimestamp(t0 / 1000, UTC), end=END,
                       filters={"category": "linear"}, columns=["symbol", "event_ts", "close", "vwap", "max_trade"])
    f = f.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ms")).unique("ms").sort("ms")
    grid = np.arange(t0, t1, M, dtype=np.int64)
    T = len(grid)
    pos = (f["ms"].to_numpy() - t0) // M
    ok = (pos >= 0) & (pos < T)
    known = np.zeros(T, bool)
    known[pos[ok]] = True
    close = np.full(T, np.nan)
    close[pos[ok]] = f["close"].cast(pl.Float64).to_numpy()[ok]
    pn = np.full(T, np.nan)
    pn[pos[ok]] = (f["max_trade"].cast(pl.Float64) * f["vwap"].cast(pl.Float64)).to_numpy()[ok]
    lq = lake.read_asof("liquidations", AS_OF, symbols=[sym], start=datetime.fromtimestamp(t0 / 1000, UTC), end=END,
                        columns=["symbol", "event_ts", "side", "price", "size"])
    lq = lq.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ms"))
    E = np.zeros((T, 5), np.int8)
    for j, side in enumerate(("long", "short")):
        p = (lq.filter(pl.col("side") == side)["ms"].to_numpy() - t0) // M
        p = p[(p >= 0) & (p < T)]
        E[p, j] = 1
    r = np.r_[np.nan, np.diff(np.log(close))]
    r2 = np.where(np.isfinite(r), r * r, np.nan)
    from ai_trader.research.intx_data import ewma_lag
    sig = np.sqrt(ewma_lag(r2, 60.0))
    E[:, 2] = (r > 3 * sig).astype(np.int8)
    E[:, 3] = (r < -3 * sig).astype(np.int8)
    q99 = pl.Series(pn).fill_nan(None).rolling_quantile(0.99, window_size=1440, min_samples=720).shift(1).fill_null(np.nan).to_numpy()
    E[:, 4] = (pn > q99).astype(np.int8)
    E[~known] = 0
    keep = grid >= int(START.timestamp() * 1000)
    hour = ((grid // 3_600_000) % 24).astype(int)
    return {"ts": grid[keep], "E": E[keep], "known": known[keep] & np.isfinite(sig[keep]), "hour": hour[keep],
            "E_full": E, "off": int(keep.argmax())}


# ------------------------------------------------------------------ per symbol


def fit_all(E: np.ndarray, S: np.ndarray, phi: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    U = excitation(E, phi)
    TH = np.zeros((5, 6))
    ll = 0.0
    for i in range(5):
        Z = design_Z(S[:, i], U)
        th, li = fit_stream(Z[mask], E[mask, i].astype(float))
        TH[i] = th
        ll += li
    return TH, ll, U


def test_ll(TH: np.ndarray, E: np.ndarray, S: np.ndarray, U: np.ndarray, mask: np.ndarray) -> np.ndarray:
    tot = np.zeros(mask.sum())
    for i in range(5):
        tot += ll_rows(TH[i], design_Z(S[:, i], U)[mask], E[mask, i].astype(float))
    return tot


def run_symbol(sym: str, lake) -> dict:
    mf = minute_frame(sym, lake)
    E_full, off = mf["E_full"], mf["off"]
    T = len(mf["ts"])
    known = mf["known"]
    half = T // 2
    fitm = known & (np.arange(T) < half)
    testm = known & (np.arange(T) >= half)
    S = np.column_stack([hour_factor(mf["E"][:, i].astype(float), mf["hour"], fitm) for i in range(5)])
    # pad the factor matrix to the full array (warm-up rows only feed the excitation)
    Sf = np.vstack([np.ones((off, 5)), S])
    fitf = np.r_[np.zeros(off, bool), fitm]
    testf = np.r_[np.zeros(off, bool), testm]
    shapes = [("exp", a, 1.0) for a in EXP_HL] + [("pl", a, c) for a in PL_ALPHA for c in PL_C]
    prof = []
    for kind, a, c in shapes:
        TH, ll, _ = fit_all(E_full, Sf, kernel(kind, a, c), fitf)
        prof.append({"kind": kind, "a": a, "c": c, "ll_fit": ll})
    best = {k: max((p for p in prof if p["kind"] == k), key=lambda p: p["ll_fit"]) for k in ("exp", "pl")}
    res: dict = {"sym": sym, "n_fit": int(fitm.sum()), "n_test": int(testm.sum()),
                 "events_fit": E_full[fitf].sum(0).tolist(), "events_test": E_full[testf].sum(0).tolist(),
                 "profile": prof, "best": best}
    fitted = {}
    for k in ("exp", "pl"):
        phi = kernel(k, best[k]["a"], best[k]["c"])
        TH, ll, U = fit_all(E_full, Sf, phi, fitf)
        fitted[k] = (TH, U, phi)
        res[f"theta_{k}"] = TH.tolist()
    # (b) OOS log-likelihood, power law minus exponential, per test minute
    d = test_ll(fitted["pl"][0], E_full, Sf, fitted["pl"][1], testf) - test_ll(fitted["exp"][0], E_full, Sf, fitted["exp"][1], testf)
    res["b_dm"] = C.dm(d)
    # (a) LR tests at the better FIT kernel
    kb = "pl" if best["pl"]["ll_fit"] >= best["exp"]["ll_fit"] else "exp"
    TH, U, phi = fitted[kb]
    res["kernel_for_a"] = kb
    Zs = [design_Z(Sf[:, i], U) for i in range(5)]
    e = [E_full[:, i].astype(float) for i in range(5)]
    _, l_full_s = fit_stream(Zs[1][fitf], e[1][fitf])
    _, l_res_s = fit_stream(Zs[1][fitf], e[1][fitf], fixed_zero=(1 + 0,))          # n(short <- long) = 0
    lr1 = 2 * (l_full_s - l_res_s)
    lr2 = 0.0
    for i in (0, 1):                                                                 # burst up / down -> long, short liqs
        _, lf = fit_stream(Zs[i][fitf], e[i][fitf])
        _, lr_ = fit_stream(Zs[i][fitf], e[i][fitf], fixed_zero=(1 + 2, 1 + 3))
        lr2 += 2 * (lf - lr_)
    res["a_long_to_short"] = {"n": float(TH[1, 1 + 0]), "lr": lr1, "p": chibar_p(lr1, 1)}
    res["a_burst_to_liq"] = {"n": [float(TH[0, 3]), float(TH[0, 4]), float(TH[1, 3]), float(TH[1, 4])], "lr": lr2,
                             "p": chibar_p(lr2, 4)}
    res["branching"] = {k: (np.asarray(res[f"theta_{k}"])[:, 1:]).tolist() for k in ("exp", "pl")}
    res["spectral_radius"] = {k: float(np.max(np.abs(np.linalg.eigvals(np.asarray(res[f"theta_{k}"])[:, 1:]))))
                              for k in ("exp", "pl")}
    # (c) next-1h counts: Hawkes mean-field vs Poisson HAR
    ts_full = np.r_[mf["ts"][0] - np.arange(off, 0, -1) * M, mf["ts"]]
    hours = np.flatnonzero((ts_full % 3_600_000 == 0))
    hours = hours[hours >= L + 1]
    hours = hours[hours + 60 <= len(ts_full)]
    kn_full = np.r_[np.zeros(off, bool), known]
    good = np.array([kn_full[h:h + 60].sum() >= 55 for h in hours])
    hours = hours[good]
    counts = np.array([E_full[h:h + 60].sum(0) for h in hours]).astype(float)       # (nh, 5)
    is_fit_h = fitf[hours]
    is_test_h = testf[hours]
    TH, U, phi = fitted[kb]
    mu_hk = expected_counts_all(TH, Sf, E_full, phi, hours[is_test_h])
    # HAR on log1p of lagged hourly counts (calendar hours, incl. unknown -> NaN)
    all_h = np.flatnonzero(ts_full % 3_600_000 == 0)
    all_h = all_h[all_h + 60 <= len(ts_full)]
    cnt_all = np.array([E_full[h:h + 60].sum(0) if kn_full[h:h + 60].sum() >= 55 else np.full(5, np.nan) for h in all_h])
    pos = {h: i for i, h in enumerate(all_h)}

    def har_x(h):
        i = pos[h]
        def mean_back(n):
            w = cnt_all[max(0, i - n):i]
            return np.nanmean(w, 0) if len(w) and np.isfinite(w).any() else np.full(5, np.nan)
        return np.vstack([mean_back(1), mean_back(24), mean_back(168)])            # (3, 5)

    import statsmodels.api as sm
    Xh = np.array([har_x(h) for h in hours])                                         # (nh, 3, 5)
    mu_har = np.zeros((is_test_h.sum(), 5))
    har_coef = []
    for i in range(5):
        Xi = np.column_stack([np.ones(len(hours)), np.log1p(Xh[:, :, i])])
        okf = is_fit_h & np.isfinite(Xi).all(1)
        try:
            gm = sm.GLM(counts[okf, i], Xi[okf], family=sm.families.Poisson()).fit()
            b = gm.params
        except Exception:                                                            # noqa: BLE001 - degenerate stream
            b = np.r_[np.log(max(counts[okf, i].mean(), 1e-3)), 0, 0, 0]
        har_coef.append(np.asarray(b).tolist())
        Xt = Xi[is_test_h]
        mu_har[:, i] = np.exp(np.where(np.isfinite(Xt).all(1), Xt @ b, np.log(max(counts[okf, i].mean(), 1e-3))))
    ct = counts[is_test_h]
    lh = poisson_lpmf(ct, mu_hk).sum(1)
    lb = poisson_lpmf(ct, mu_har).sum(1)
    res["c_ts"] = ts_full[hours[is_test_h]].tolist()
    res["c_diff"] = (lh - lb).tolist()
    res["c_dm"] = C.dm(lh - lb)
    res["c_mse"] = {"hawkes": float(((ct - mu_hk) ** 2).mean()), "har": float(((ct - mu_har) ** 2).mean())}
    res["har_coef"] = har_coef
    print(f"{sym}: fit {res['n_fit']} test {res['n_test']} ev {res['events_fit']} best exp {best['exp']['a']} pl "
          f"{best['pl']['a']}/{best['pl']['c']} b t {res['b_dm']['t']:.2f} c t {res['c_dm']['t']:.2f}", flush=True)
    return res


def run(symbols: list[str]) -> dict:
    from ai_trader.storage.lake import Lake
    lake = Lake()
    out = {"symbols": {}}
    for s in symbols:
        out["symbols"][s] = run_symbol(s, lake)
    out.update(verdict(out["symbols"]))
    C.save_json("hawkes.json", out)
    return out


def verdict(per: dict) -> dict:
    syms = list(per)
    pa1 = C.holm([per[s]["a_long_to_short"]["p"] for s in syms])
    pa2 = C.holm([per[s]["a_burst_to_liq"]["p"] for s in syms])
    pb = C.holm([per[s]["b_dm"]["p_gt"] for s in syms])
    a_ok = [(x < 0.05 and per[s]["a_long_to_short"]["n"] > 0) and (y < 0.05 and sum(per[s]["a_burst_to_liq"]["n"]) > 0)
            for s, x, y in zip(syms, pa1, pa2)]
    b_ok = [x < 0.05 for x in pb]
    ts = np.concatenate([np.asarray(per[s]["c_ts"]) for s in syms])
    dd = np.concatenate([np.asarray(per[s]["c_diff"]) for s in syms])
    u, d = C.pool_ts(ts, dd)
    c = C.dm(d)
    half = len(syms) / 2
    if sum(a_ok) >= half and sum(b_ok) >= half and c["p_gt"] < 0.05:
        v = "supports"
    elif (len(syms) - sum(a_ok)) >= half:
        v = "contradicts"
    else:
        v = "inconclusive"
    return {"holm_a_long_to_short": dict(zip(syms, pa1)), "holm_a_burst_to_liq": dict(zip(syms, pa2)),
            "holm_b": dict(zip(syms, pb)), "a_ok": dict(zip(syms, a_ok)), "b_ok": dict(zip(syms, b_ok)),
            "c_pooled": c, "n_a_ok": int(sum(a_ok)), "n_b_ok": int(sum(b_ok)),
            "verdict": {"clean_holdout": v, "llm_in_sample": "inconclusive (not run: data)"}}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--symbols", nargs="*", default=list(SYMS))
    a = ap.parse_args(argv)
    print(run(a.symbols)["verdict"])


if __name__ == "__main__":
    main()
