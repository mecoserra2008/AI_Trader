"""TAILX models: pooled Student-t (walk-forward), NB2 count forecasts (H-TAILX-1 and sensitivities), the binomial up-share
forecast (H-TAILX-4) and the joint-hour arm with a t-copula correlation baseline (H-TAILX-3). Block TAILX (246a2f1).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 \
        --name tailx_model -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.tailx.model
"""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import polars as pl
from scipy import optimize, special, stats

from ai_trader.research.tailx import common as C
from ai_trader.research.tailx import data as D


# ------------------------------------------------------------------------------------------------------------ pooled t
def fit_t(z: np.ndarray) -> tuple[float, float]:
    """MLE of a location-0 Student-t (nu, scale) on z."""
    z = np.asarray(z, float)
    z = z[np.isfinite(z)]

    def nll(p):
        nu, s = 2.05 + math.exp(p[0]), math.exp(p[1])
        return -float(np.sum(stats.t.logpdf(z / s, nu) - math.log(s)))

    r = optimize.minimize(nll, x0=[math.log(2.0), math.log(float(np.std(z)) * 0.7 + 1e-9)], method="Nelder-Mead",
                          options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 2000})
    return 2.05 + math.exp(r.x[0]), math.exp(r.x[1])


def p_exceed(k: float, nu: float, s: float) -> float:
    return float(2.0 * stats.t.sf(k / s, nu))


# ------------------------------------------------------------------------------------------------------------ NB2
def nb_logpmf(y: np.ndarray, mu: np.ndarray, alpha: float) -> np.ndarray:
    r = 1.0 / alpha
    return (special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1) + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))


def fit_nb(y: np.ndarray, off: np.ndarray, X: np.ndarray | None) -> dict:
    """NB2 MLE: ln mu = off + a [+ X b]; returns params (a, b..., ln alpha)."""
    k = 0 if X is None else X.shape[1]

    def nll(p):
        eta = off + p[0] + (X @ p[1:1 + k] if k else 0.0)
        mu = np.exp(np.clip(eta, -30, 30))
        return -float(np.sum(nb_logpmf(y, mu, math.exp(np.clip(p[-1], -12, 6)))))

    x0 = np.zeros(k + 2)
    x0[0] = math.log(max(y.sum(), 1.0) / max(np.exp(off).sum(), 1e-9))
    x0[-1] = -1.0
    r = optimize.minimize(nll, x0, method="L-BFGS-B", bounds=[(None, None)] * (k + 1) + [(-12, 6)])
    return {"a": float(r.x[0]), "b": [float(v) for v in r.x[1:1 + k]], "ln_alpha": float(r.x[-1]), "nll": float(r.fun), "ok": bool(r.success)}


def nb_score(fit: dict, y: np.ndarray, off: np.ndarray, X: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    eta = off + fit["a"] + (X @ np.array(fit["b"]) if X is not None and len(fit["b"]) else 0.0)
    mu = np.exp(np.clip(eta, -30, 30))
    return nb_logpmf(y, mu, math.exp(fit["ln_alpha"])), mu


# ------------------------------------------------------------------------------------------------------------ helpers
def refit_dates(last: int) -> np.ndarray:
    return np.arange(C.IS0, last + 1, C.REFIT_W * 7 * C.DAY, dtype=np.int64)


def by_origin(t: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    df = pl.DataFrame({"t": t, "d": d}).group_by("t").agg(pl.col("d").mean()).sort("t")
    return df["t"].to_numpy(), df["d"].to_numpy()


def seg_stats(t: np.ndarray, d: np.ndarray, end_ms: int, lag: int = C.NB_LAG) -> dict:
    seg = C.segment(t, end_ms)
    out = {}
    for nm, lab in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        m = seg == lab
        r = C.dm(d[m], lag)
        r["n_origins"] = int(m.sum())
        r["sr_per_obs"] = float(np.mean(d[m]) / np.std(d[m], ddof=1)) if m.sum() > 2 and np.std(d[m]) > 0 else None
        out[nm] = r
    return out


def cw_t(y: np.ndarray, f0: np.ndarray, f1: np.ndarray, t: np.ndarray, end_ms: int) -> dict:
    """Clark-West adjusted MSE difference of the count forecasts (nested: base f0, full f1), origin-averaged, DM on it."""
    f = (y - f0) ** 2 - ((y - f1) ** 2 - (f0 - f1) ** 2)
    tt, dd = by_origin(t, f)
    return {k: {"t_hln": v["t_hln"], "p_gt": v["p_gt"]} for k, v in seg_stats(tt, dd, end_ms).items()}


# ------------------------------------------------------------------------------------------------------------ TAILX-1
def walk_nb(tab: pl.DataFrame, zev: np.ndarray, zz: np.ndarray, end_ms: int, own: str = "O", nown: str = "n_own",
            tgt: str = "N", k: float = C.K, detail: bool = False) -> dict:
    """Walk-forward BASE vs FULL NB2 for one panel / variant. Each refit R: pooled t on z with event_ts < R; p0(R) applied
    to every training row (origin + 30 d <= R) and to the scored origins in [R, R + 13 w)."""
    tab = tab.sort("t", "sym")
    t = tab["t"].to_numpy()
    sym = tab["sym"].to_numpy()
    O, n_own = tab[own].to_numpy().astype(float), tab[nown].to_numpy().astype(float)
    y, n_tgt = tab[tgt].to_numpy().astype(float), tab["n_tgt"].to_numpy().astype(float)
    seg = C.segment(t, end_ms)
    last = int(t[seg != ""].max())
    R = refit_dates(last)
    ls_b, ls_f = np.full(len(t), np.nan), np.full(len(t), np.nan)
    mu_b, mu_f, xs = np.full(len(t), np.nan), np.full(len(t), np.nan), np.full(len(t), np.nan)
    refits = []
    for i, r0 in enumerate(R):
        r1 = R[i + 1] if i + 1 < len(R) else last + 1
        zm = zev < r0
        nu, s = fit_t(zz[zm])
        p0 = p_exceed(k, nu, s)
        x = np.log((O + 1.0) / (n_own * p0 + 1.0))
        off = np.log(n_tgt * p0)
        tr = (t + C.TGT_D * C.DAY <= r0)
        te = (t >= r0) & (t < r1) & (seg != "")
        if tr.sum() < 30 or te.sum() == 0:
            continue
        fb = fit_nb(y[tr], off[tr], None)
        ff = fit_nb(y[tr], off[tr], x[tr, None])
        ls_b[te], mu_b[te] = nb_score(fb, y[te], off[te], None)
        ls_f[te], mu_f[te] = nb_score(ff, y[te], off[te], x[te, None])
        xs[te] = x[te]
        refits.append({"R": str(datetime.fromtimestamp(r0 / 1000, UTC).date()), "nu": nu, "s": s, "p0": p0, "n_z": int(zm.sum()),
                       "n_train": int(tr.sum()), "n_test": int(te.sum()), "base": fb, "full": ff})
    ok = np.isfinite(ls_b) & np.isfinite(ls_f)
    tt, dd = by_origin(t[ok], (ls_f - ls_b)[ok])
    res = {"refits": refits, "seg": seg_stats(tt, dd, end_ms), "cw": cw_t(y[ok], mu_b[ok], mu_f[ok], t[ok], end_ms),
           "d_series": {"t": tt.tolist(), "d": dd.tolist()}}
    for nm, lab in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        m = ok & (seg == lab)
        res["seg"][nm].update({"coin_origins": int(m.sum()), "coins": int(len(np.unique(sym[m]))), "obs": float(y[m].sum()),
                               "exp_base": float(mu_b[m].sum()), "exp_full": float(mu_f[m].sum()),
                               "mean_logS_base": float(ls_b[m].mean()) if m.any() else None,
                               "mean_logS_full": float(ls_f[m].mean()) if m.any() else None})
        if detail and m.any():
            # calibration by decile of the FULL forecast rate per bar
            rate = mu_f[m] / n_tgt[m]
            q = np.quantile(rate, np.linspace(0, 1, 11))
            idx = np.clip(np.searchsorted(q[1:-1], rate, side="right"), 0, 9)
            res["seg"][nm]["calibration_full"] = [{"dec": b, "n": int((idx == b).sum()), "obs": float(y[m][idx == b].sum()),
                                                   "exp_full": float(mu_f[m][idx == b].sum()), "exp_base": float(mu_b[m][idx == b].sum())}
                                                  for b in range(10) if (idx == b).any()]
            # per-coin multipliers and cap equivalents at the segment's last origin
            tl = t[m].max()
            mm = m & (t == tl)
            rf = refits[-1] if lab == "HO" else next(r for r in reversed(refits) if datetime.fromisoformat(r["R"]).replace(tzinfo=UTC).timestamp() * 1000 <= tl)
            nu, s, p0 = rf["nu"], rf["s"], rf["p0"]
            a0, a1, b1 = rf["base"]["a"], rf["full"]["a"], rf["full"]["b"][0]
            pool = p0 * math.exp(a0)
            s_pool = 4.0 / stats.t.isf(pool / 2, nu)
            coins = []
            for j in np.where(mm)[0]:
                pi = min(p0 * math.exp(a1 + b1 * xs[j]), 0.49)
                s_i = 4.0 / stats.t.isf(pi / 2, nu)
                coins.append({"sym": str(sym[j]), "x": float(xs[j]), "mult_vs_pooled": float(pi / pool),
                              "cap_equiv_sigma": float(4.0 * s_i / s_pool), "own_O": int(O[j]), "own_E": float(n_own[j] * p0)})
            res["seg"][nm]["coins_last_origin"] = {"t": str(datetime.fromtimestamp(tl / 1000, UTC).date()), "nu": nu, "s": s,
                                                    "pooled_p4": pool, "b": b1, "coins": sorted(coins, key=lambda c: -c["mult_vs_pooled"])}
    return res


# ------------------------------------------------------------------------------------------------------------ TAILX-4
def walk_up(tab: pl.DataFrame, end_ms: int, kk: float = 20.0) -> dict:
    tab = tab.sort("t", "sym")
    t = tab["t"].to_numpy()
    U, N = tab["Nup"].to_numpy().astype(float), tab["N"].to_numpy().astype(float)
    Uo, No = tab["Oup"].to_numpy().astype(float), tab["O"].to_numpy().astype(float)
    seg = C.segment(t, end_ms)
    last = int(t[seg != ""].max())
    R = refit_dates(last)
    lb, lf = np.full(len(t), np.nan), np.full(len(t), np.nan)
    pis = []
    for i, r0 in enumerate(R):
        r1 = R[i + 1] if i + 1 < len(R) else last + 1
        tr = t + C.TGT_D * C.DAY <= r0
        te = (t >= r0) & (t < r1) & (seg != "") & (N >= 1)
        if te.sum() == 0:
            continue
        pi = U[tr].sum() / N[tr].sum() if N[tr].sum() > 0 else 0.5
        pf = (Uo[te] + kk * pi) / (No[te] + kk)
        lb[te] = stats.binom.logpmf(U[te], N[te], pi)
        lf[te] = stats.binom.logpmf(U[te], N[te], np.clip(pf, 1e-6, 1 - 1e-6))
        pis.append({"R": str(datetime.fromtimestamp(r0 / 1000, UTC).date()), "pi": float(pi)})
    ok = np.isfinite(lb)
    tt, dd = by_origin(t[ok], (lf - lb)[ok])
    res = {"pi": pis, "seg": seg_stats(tt, dd, end_ms)}
    for nm, lab in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        m = ok & (seg == lab)
        res["seg"][nm].update({"coin_origins": int(m.sum()), "exceed": float(N[m].sum()), "up_share": float(U[m].sum() / max(N[m].sum(), 1))})
    return res


def share_spearman(shares1: dict, shares2: dict, seed: int = C.SEED, B: int = 2000) -> dict:
    k = sorted(set(shares1) & set(shares2))
    if len(k) < 4:
        return {"n": len(k), "rho": None}
    a = np.array([shares1[x] for x in k])
    b = np.array([shares2[x] for x in k])
    rho = float(stats.spearmanr(a, b).statistic)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(B):
        i = rng.integers(0, len(k), len(k))
        if len(np.unique(i)) > 3:
            r = stats.spearmanr(a[i], b[i]).statistic
            if np.isfinite(r):
                bs.append(r)
    lo, hi = np.quantile(bs, [0.05, 0.95]) if bs else (None, None)
    return {"n": len(k), "rho": rho, "ci90": [float(lo), float(hi)] if bs else None, "p_rho_gt0": float(stats.spearmanr(a, b, alternative="greater").pvalue),
            "coins": k, "a": a.tolist(), "b": b.tolist()}


def up_shares(zd: dict[str, tuple[np.ndarray, np.ndarray]], lo: int, hi: int, min_n: int) -> dict:
    out = {}
    for sym, (ev, z) in zd.items():
        m = (ev >= lo) & (ev < hi) & np.isfinite(z) & (np.abs(np.nan_to_num(z)) > C.K)
        if m.sum() >= min_n:
            out[sym] = float((z[m] > 0).mean())
    return out


def co_shares(zd: dict[str, tuple[np.ndarray, np.ndarray]], lo: int, hi: int, min_n: int) -> dict:
    bev, bz = zd["BTCUSDT"]
    bmap = dict(zip(bev.tolist(), np.abs(np.nan_to_num(bz, nan=-1.0)).tolist()))
    out = {}
    for sym, (ev, z) in zd.items():
        if sym == "BTCUSDT":
            continue
        m = (ev >= lo) & (ev < hi) & np.isfinite(z) & (np.abs(np.nan_to_num(z)) > C.K)
        if m.sum() >= min_n:
            hits = [bmap.get(e, -1.0) >= 2.0 for e in ev[m].tolist()]
            out[sym] = float(np.mean(hits))
    return out


# ------------------------------------------------------------------------------------------------------------ TAILX-3 joint arm
def mvt_p2(R: np.ndarray, nu: float, s: float, k: float, n: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(R + 1e-10 * np.eye(len(R)))
    out, done = 0, 0
    while done < n:
        m = min(50_000, n - done)
        Z = rng.standard_normal((m, len(R))) @ L.T
        W = rng.chisquare(nu, m) / nu
        X = Z / np.sqrt(W)[:, None]
        out += int(((np.abs(s * X) > k).sum(1) >= 2).sum())
        done += m
    return out / n


def joint_arm(tab: pl.DataFrame, zd: dict, refits: list[dict], end_ms: int) -> dict:
    """H-TAILX-3 Part B on the C6 coins (each included at t iff in the P1 universe at t)."""
    alive = {tt: set(g["sym"].to_list()) for (tt,), g in tab.filter(pl.col("sym").is_in(C.C6)).group_by("t")}
    grid0 = min(int(zd[s][0][0]) for s in C.C6)
    grid1 = max(int(zd[s][0][-1]) for s in C.C6)
    G = np.arange(grid0, grid1 + C.H1, C.H1, dtype=np.int64)
    Z = np.full((len(G), len(C.C6)), np.nan)
    for j, s in enumerate(C.C6):
        ev, z = zd[s]
        Z[np.searchsorted(G, ev), j] = z
    rf_t = np.array([datetime.fromisoformat(r["R"]).replace(tzinfo=UTC).timestamp() * 1000 for r in refits], dtype=np.int64)
    rows = []
    for i, t in enumerate(sorted(alive)):
        inc = [j for j, s in enumerate(C.C6) if s in alive[t]]
        if len(inc) < 2:
            continue
        k_rf = max(int(np.searchsorted(rf_t, t, side="right")) - 1, 0)
        nu, s = refits[k_rf]["nu"], refits[k_rf]["s"]
        a, b, c = (np.searchsorted(G, x) for x in (t - C.OWN_D * C.DAY, t, t + C.TGT_D * C.DAY))
        Zo, Zt = Z[a:b][:, inc], Z[b:c][:, inc]
        vo, vt = np.isfinite(Zo).all(1), np.isfinite(Zt).all(1)
        Rm = np.corrcoef(np.clip(Zo[vo], -6, 6), rowvar=False)
        p2 = mvt_p2(Rm, nu, s, C.K, 200_000, C.SEED + i)
        rows.append({"t": t, "n_inc": len(inc), "J_own": int(((np.abs(Zo[vo]) > C.K).sum(1) >= 2).sum()),
                     "J_tgt": int(((np.abs(Zt[vt]) > C.K).sum(1) >= 2).sum()), "h_own": int(vo.sum()), "h_tgt": int(vt.sum()),
                     "p2": p2, "mean_corr": float(Rm[np.triu_indices(len(inc), 1)].mean())})
    J = pl.DataFrame(rows).sort("t")
    t = J["t"].to_numpy()
    E_t, E_o = J["p2"].to_numpy() * J["h_tgt"].to_numpy(), J["p2"].to_numpy() * J["h_own"].to_numpy()
    Jt, Jo = J["J_tgt"].to_numpy().astype(float), J["J_own"].to_numpy().astype(float)
    seg = C.segment(t, end_ms)
    last = int(t[seg != ""].max())
    lb, lf = np.full(len(t), np.nan), np.full(len(t), np.nan)
    cs = []
    for i, r0 in enumerate(refit_dates(last)):
        r1 = r0 + C.REFIT_W * 7 * C.DAY
        tr = t + C.TGT_D * C.DAY <= r0
        te = (t >= r0) & (t < r1) & (seg != "")
        c = Jt[tr].sum() / E_t[tr].sum() if tr.sum() >= 13 and E_t[tr].sum() > 0 else 1.0
        l0 = np.maximum(c * E_t[te], 1e-9)
        l1 = np.maximum(E_t[te] * (Jo[te] + c) / (E_o[te] + 1.0), 1e-9)
        lb[te] = stats.poisson.logpmf(Jt[te], l0)
        lf[te] = stats.poisson.logpmf(Jt[te], l1)
        cs.append({"R": str(datetime.fromtimestamp(r0 / 1000, UTC).date()), "c": float(c)})
    ok = np.isfinite(lb)
    res = {"c": cs, "seg": seg_stats(t[ok], (lf - lb)[ok], end_ms)}
    for nm, lab in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        m = ok & (seg == lab)
        res["seg"][nm].update({"J_obs": float(Jt[m].sum()), "E_copula_raw": float(E_t[m].sum()), "mean_corr": float(J["mean_corr"].to_numpy()[m].mean()) if m.any() else None,
                               "J_own_over_E_own_mean": float(np.mean((Jo[m] + 1) / (E_o[m] + 1))) if m.any() else None})
    return res


# ------------------------------------------------------------------------------------------------------------ run
def load_panel(panel: str) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    tab = pl.read_parquet(C.out(f"tab_{panel}.parquet"))
    z = np.load(C.out(f"zs_{panel}.npz"))
    return tab, z["ev"], z["z"]


def load_zd() -> dict:
    f = np.load(C.out("z_P1.npz"))
    return {s: (f[f"{s}_ev"], f[f"{s}_z"]) for s in C.P1}


def run(panels=("P1", "P1_4h", "BY1H", "TX")) -> dict:
    res: dict = {"ts": datetime.now(UTC).isoformat(timespec="seconds")}
    tab, zev, zz = load_panel("P1")
    res["primary"] = walk_nb(tab, zev, zz, C.LAKE_END, detail=True)
    res["S4_lag30"] = walk_nb(tab, zev, zz, C.LAKE_END, own="O4", nown="n_own4")
    res["S5_3sigma"] = walk_nb(tab, zev, zz, C.LAKE_END, own="O3", tgt="N3", k=3.0)
    res["S5_5sigma"] = walk_nb(tab, zev, zz, C.LAKE_END, own="O5", tgt="N5", k=5.0)
    res["tailx4"] = walk_up(tab, C.LAKE_END)
    zd = load_zd()
    res["tailx4"]["spearman_IS_halves"] = share_spearman(up_shares(zd, *C.HALF1, 10), up_shares(zd, *C.HALF2, 10))
    res["tailx4"]["spearman_IS_vs_HO"] = share_spearman(up_shares(zd, C.HALF1[0], C.CUT, 10), up_shares(zd, C.CUT, C.LAKE_END, 5))
    res["tailx3"] = {"partA_IS_halves": share_spearman(co_shares(zd, *C.HALF1, 10), co_shares(zd, *C.HALF2, 10)),
                     "partA_IS_vs_HO": share_spearman(co_shares(zd, C.HALF1[0], C.CUT, 10), co_shares(zd, C.CUT, C.LAKE_END, 5)),
                     "partB": joint_arm(tab, zd, res["primary"]["refits"], C.LAKE_END)}
    C.save("model_partial.json", res)
    for pn, key in (("P1_4h", "S1_4h"), ("BY1H", "S2_by1h"), ("TX", "S3_trendx_daily")):
        if pn not in panels or not C.out(f"tab_{pn}.parquet").exists():
            continue
        tb, ze, zv = load_panel(pn)
        res[key] = walk_nb(tb, ze, zv, D.PANELS[pn][3])
        del tb, ze, zv
    C.save("model.json", res)
    return res


if __name__ == "__main__":
    import json
    import sys

    r = run(tuple(sys.argv[1:]) or ("P1", "P1_4h", "BY1H", "TX"))
    short = {k: {s: {kk: v["seg"][s].get(kk) for kk in ("mean_d", "t_hln", "p_gt", "n_origins")} for s in ("llm_in_sample", "clean_holdout")}
             for k, v in r.items() if isinstance(v, dict) and "seg" in v}
    print(json.dumps(C.jsonable(short), indent=1))
