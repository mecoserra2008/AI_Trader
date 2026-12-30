"""D-V11-PARAM (block IDEATION13-D, registered c2bb962): the official V11 sleeve against its declared 96-configuration
neighbourhood lb_mult {0.5, 0.75, 1, 1.25, 1.5, 2} x use_gvol x use_gdd x use_buffer x exec_mode {open, close}.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name ideation13chk --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.ideation13.v11param [official|grid]

One v11u.fastv11.precompute per lb_mult; `simulate` below is a line-by-line copy of fastv11.simulate that honours the three
switches fastv11 hard-codes (use_gvol -> gvol 1; use_buffer -> no 10 % buffer; exec_mode 'close' -> gapP = C_t - C_t-1 and
dayP = 0, as trendsr.engine.simulate). Reconciled to trendsr daily_futures V11_trendonly and to the trendsr engine on four
further configurations before any statistic. Outputs data/research/ideation13/{v11grid.parquet, v11_official.npz,
D-V11-PARAM.json}.
"""

from __future__ import annotations

import gc
import itertools
import math
import sys
import time

import numpy as np
import pandas as pd

from . import common as C

LBS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
BOOL = (True, False)
EXECS = ("open", "close")
OFFICIAL = (1.0, True, True, True, "open")
IS0, IS1, CUT = pd.Timestamp("2005-01-04"), pd.Timestamp("2026-06-30"), pd.Timestamp("2026-07-01")
WF0 = 2010


def key(c) -> str:
    lb, gv, gd, bf, ex = c
    return f"lb{lb:g}|gvol{int(gv)}|gdd{int(gd)}|buf{int(bf)}|{ex}"


def grid() -> list[tuple]:
    return list(itertools.product(LBS, BOOL, BOOL, BOOL, EXECS))


def setup():
    from ai_trader.research.trendsr import data as D
    from ai_trader.research.trendsr import run as R

    fr, meta0 = R.futures_frames("cal", "FS")
    assert len(fr) == 46, len(fr)
    meta = R.set_costs(meta0, "base")
    return fr, meta, R.fx_dict(), D.irx()


def cfg_of(c):
    from ai_trader.research.trendsr import engine as E

    lb, gv, gd, bf, ex = c
    return E.Cfg(sleeves=("trend",), lb_mult=lb, use_gvol=gv, use_gdd=gd, use_buffer=bf, exec_mode=ex)


def precompute(fr, meta, fx, rf, lb: float):
    from ai_trader.research.trendsr import engine as E
    from ai_trader.research.v11u import fastv11 as F

    return F.precompute(fr, meta, fx, rf, E.Cfg(sleeves=("trend",), lb_mult=lb))


def simulate(pre, cfg, keep_inst: bool = False) -> dict:
    """fastv11.simulate (official universe, multiplicity 1 everywhere) with use_gvol / use_buffer / exec_mode honoured."""
    from ai_trader.research.trendsr import engine as E
    from ai_trader.research.v11u import fastv11 as F

    T, K = pre.M.shape
    Cmask = np.ones((T, K), np.int32)
    SIGNAL = F.signals(pre, Cmask)
    U = Cmask > 0
    sizeable = np.isfinite(SIGNAL) & np.isfinite(pre.sigma) & (pre.sigma > 0) & np.isfinite(pre.fx)
    began = np.cumsum(sizeable, axis=0) >= 1
    uni = pre.tradable & began & pre.alive & U & pre.ok
    act = uni & sizeable
    cf = np.where(uni, Cmask, 0).astype(np.float64)
    n_act = cf.sum(axis=1)
    wcopy = np.where(uni, (1.0 / np.maximum(n_act, 1))[:, None], 0.0)
    W = wcopy * cf
    wcw = (W * W).sum(axis=1) + 2.0 * (W[:, pre.iu] * W[:, pre.ju] * pre.corr).sum(axis=1)
    wcw = np.where(n_act > 0, wcw, np.nan)
    idm = np.ones(T)
    g = np.isfinite(wcw) & (wcw > E.IDM_VAR_FLOOR)
    idm[g] = np.minimum(E.IDM_CAP, 1.0 / np.sqrt(wcw[g]))
    gvol = np.where(np.isfinite(pre.gvol), pre.gvol, 1.0) if cfg.use_gvol else np.ones((T, K))
    with np.errstate(invalid="ignore", divide="ignore"):
        k = (np.where(act, SIGNAL, 0.0) / E.SIGNAL_PHI) * (cfg.tau * wcopy * idm[:, None]) / np.where(pre.sigma > 0, pre.sigma, np.nan)
        k = k * gvol
    k = np.where(np.isfinite(k) & act, k, 0.0)

    C_, O_ = E._ffill(pre.contc), E._ffill(pre.conto)
    hb = pre.has_bar
    gapP = np.zeros_like(C_)
    gapP[1:] = O_[1:] - C_[:-1]
    dayP = C_ - O_
    if cfg.exec_mode == "close":
        gapP[1:] = C_[1:] - C_[:-1]
        dayP = np.zeros_like(C_)
    gapP = np.where(hb, np.nan_to_num(gapP), 0.0)
    dayP = np.where(hb, np.nan_to_num(dayP), 0.0)
    fx = E._ffill(pre.fx)
    ps = pre.mult
    rf = pre.rf_next
    Cm = Cmask.astype(np.float64)

    nav = np.full(T, np.nan)
    pnl = np.zeros(T)
    cost = np.zeros(T)
    Npos = np.zeros((T, K))
    cumc = np.zeros((T + 1, K))
    gapN = np.zeros((T, K))
    inst = np.zeros((T, K)) if keep_inst else None
    own_last = np.zeros(K)
    own_prev = np.zeros(K)
    cost_pending = np.zeros(K)
    qprev = np.zeros(K)
    Nprev = np.zeros(K)
    E_ = cfg.nav0
    for t in range(T):
        nav[t] = E_
        if cfg.use_gdd and t >= 2:
            lo = max(0, t - 1 - E.GDD_LOOKBACK)
            span = (cumc[t - 1] - cumc[lo]) if (t - 1 - lo) == E.GDD_LOOKBACK else np.zeros(K)
            den = E_ * wcopy[t] * idm[t]
            dd = np.divide(span, den, out=np.zeros(K), where=np.isfinite(den) & (den > 0))
            gdd = 1.0 - (1.0 - E.GDD_FLOOR) / (1.0 + np.exp(-E.GDD_STEEPNESS * (E.GDD_THRESHOLD - dd)))
        else:
            gdd = np.ones(K)
        if E_ > 0:
            want = np.trunc(E_ * k[t] * gdd)
            if cfg.use_buffer:
                want = np.where(np.abs(want - qprev) > E.BUFFER * np.abs(qprev), want, qprev)
            q = np.where(act[t], want, np.where(U[t], qprev, 0.0))
            N = Cm[t] * q
            traded = np.where(pre.rolled[t] & hb[t], np.abs(Nprev) + np.abs(N), np.abs(N - Nprev))
            c_t = traded * pre.cost_side[t]
            c_t = np.where(np.isfinite(c_t), c_t, 0.0)
            Npos[t] = N
            qprev = q
            Nprev = N
        else:
            c_t = np.zeros(K)
        b = hb[t]
        own_prev = np.where(b, own_last, own_prev)
        own_last = np.where(b, Npos[t], own_last)
        if t + 1 < T:
            gapN[t + 1] = own_prev
        cost_pending = cost_pending + c_t
        if t + 1 < T:
            fill = np.where(hb[t + 1], cost_pending, 0.0)
            cost[t + 1] = float(fill.sum())
            cost_pending = cost_pending - fill
            gi = (gapN[t + 1] * gapP[t + 1] + Npos[t] * dayP[t + 1]) * ps * fx[t + 1]
            gi = np.where(np.isfinite(gi), gi, 0.0)
            cumc[t + 1] = cumc[t] + gi / np.maximum(Cm[t], 1.0)
            if keep_inst:
                inst[t + 1] = gi - fill
            pnl[t + 1] = float(gi.sum())
            E_ = E_ + pnl[t + 1] - cost[t + 1] + E_ * rf[t]
    base = np.where(np.isfinite(nav[:-1]) & (nav[:-1] > 0), nav[:-1], np.nan)
    net = np.zeros(T)
    net[1:] = (pnl[1:] - cost[1:]) / base
    npos = (Npos != 0).sum(axis=1)
    held = np.flatnonzero(npos > 0)
    t0 = int(held[0]) + 1 if len(held) else T
    out = {"net": pd.Series(net, index=pre.dates).iloc[t0:], "t0": t0, "nav": nav, "N": Npos}
    if keep_inst:
        out["inst"] = pd.DataFrame(inst, index=pre.dates, columns=pre.names).div(pd.Series(nav, index=pre.dates).shift(1), axis=0).iloc[t0:]
        out["inst_usd"] = inst
    return out


def sharpe(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    s = x.std(ddof=1) if len(x) > 2 else 0.0
    return float(x.mean() / s * math.sqrt(252)) if s > 0 else float("nan")


def seg(r: pd.Series, which: str) -> pd.Series:
    r = r.dropna()
    return r.loc[IS0:IS1] if which == "IS" else r.loc[CUT:]


# ------------------------------------------------------------------------------------------------ official run (cached)
def official_run(save: bool = True) -> dict:
    """Official configuration with keep_inst; reconciled to daily_futures V11_trendonly; cached to v11_official.npz."""
    t0 = time.time()
    fr, meta, fx, rf = setup()
    pre = precompute(fr, meta, fx, rf, 1.0)
    s = simulate(pre, cfg_of(OFFICIAL), keep_inst=True)
    ref = pd.read_parquet(C.ROOT / "data" / "research" / "trendsr" / "daily_futures.parquet")["V11_trendonly"].dropna()
    j = pd.concat([s["net"], ref], axis=1, join="inner")
    recon = {"n": len(j), "n_ref": len(ref), "max_abs_diff": float((j.iloc[:, 0] - j.iloc[:, 1]).abs().max())}
    assert recon["max_abs_diff"] < 1e-9 and len(j) == len(ref), recon
    if save:
        np.savez_compressed(C.guard(C.OUT / "v11_official.npz"), dates=pre.dates.values.astype("datetime64[D]").astype("int64"),
                            names=np.array(pre.names), N=s["N"], nav=s["nav"], inst_usd=s["inst_usd"], net=s["net"].reindex(pre.dates).to_numpy(),
                            t0=s["t0"], rolled=pre.rolled, has_bar=pre.has_bar, mult=pre.mult, fx=pre.fx, raw=pre.raw)
    C.log("official", recon, round(time.time() - t0))
    return {"recon": recon, "pre": pre, "sim": s, "frames": fr, "meta": meta}


def load_official() -> dict:
    f = np.load(C.OUT / "v11_official.npz", allow_pickle=False)
    d = {k: f[k] for k in f.files}
    d["dates"] = pd.DatetimeIndex(d["dates"].astype("datetime64[D]"))
    d["names"] = [str(x) for x in d["names"]]
    return d


# ------------------------------------------------------------------------------------------------ statistics
def onc(Mis: np.ndarray, kmax: int = 20) -> dict:
    """ONC-style effective N: Ward clustering of the configuration return series on sqrt(0.5 (1 - rho)); k = 2 .. kmax
    maximising mean / sd of the silhouette."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    from sklearn.metrics import silhouette_samples

    rho = np.corrcoef(Mis.T)
    rho = np.clip(np.nan_to_num(rho, nan=0.0), -1, 1)
    D = np.sqrt(np.clip(0.5 * (1 - rho), 0, None))
    np.fill_diagonal(D, 0.0)
    Z = linkage(squareform(D, checks=False), method="ward")
    best, tab = None, []
    for k in range(2, min(kmax, Mis.shape[1] - 1) + 1):
        lab = fcluster(Z, k, criterion="maxclust")
        if len(np.unique(lab)) < 2:
            continue
        s = silhouette_samples(D, lab, metric="precomputed")
        qv = float(s.mean() / s.std()) if s.std() > 0 else float("nan")
        tab.append({"k": int(len(np.unique(lab))), "q": qv, "sil_mean": float(s.mean())})
        if best is None or (np.isfinite(qv) and qv > best["q"]):
            best = {"k": int(len(np.unique(lab))), "q": qv, "labels": lab.tolist()}
    return {"n_eff": best["k"] if best else 1, "best": best, "table": tab, "mean_offdiag_rho": float(rho[np.triu_indices_from(rho, 1)].mean())}


def dsr(sr_ann: float, n_obs: int, var_sr: float, N: int) -> dict:
    from scipy.stats import norm

    from ai_trader.research.v1ch import futures as FU

    s0 = FU.sr0(var_sr, max(int(N), 2))
    return {"N": int(N), "SR0": s0, "DSR": float(norm.cdf((sr_ann - s0) / math.sqrt(252) * math.sqrt(n_obs - 1)))}


def hac_slope(y: pd.Series, lag: int = 756) -> dict:
    import statsmodels.api as sm

    y = y.dropna()
    if len(y) < 100:
        return {"n": len(y)}
    tt = (y.index - y.index[0]).days.to_numpy() / 365.25
    X = sm.add_constant(tt)
    r = sm.OLS(y.to_numpy(), X).fit(cov_type="HAC", cov_kwds={"maxlags": lag})
    return {"n": len(y), "slope_per_decade": float(r.params[1] * 10), "nw_t": float(r.tvalues[1]), "first": str(y.index[0].date()),
            "last": str(y.index[-1].date()), "start_value": float(y.iloc[0]), "end_value": float(y.iloc[-1])}


def reconcile_engine(fr, meta, fx, rf, pres: dict) -> dict:
    """Four configurations against trendsr.engine.build_panel + simulate (the exact engine)."""
    from ai_trader.research.trendsr import run as R

    out = {}
    for c in ((0.5, True, True, True, "open"), (1.0, True, True, True, "close"), (1.0, True, True, False, "open"),
              (1.0, False, False, True, "open")):
        cfg = cfg_of(c)
        _P, s = R.run_book(fr, meta, cfg, fx, rf, tag=key(c))
        ref = R.series(s)
        mine = simulate(pres[c[0]], cfg)["net"]
        j = pd.concat([mine, ref], axis=1, join="inner")
        out[key(c)] = {"n": len(j), "n_ref": len(ref), "max_abs_diff": float((j.iloc[:, 0] - j.iloc[:, 1]).abs().max())}
        C.log("engine recon", key(c), out[key(c)])
        del _P, s
        gc.collect()
        assert out[key(c)]["max_abs_diff"] < 1e-9 and len(j) == len(ref), out[key(c)]
    return out


def run_grid() -> dict:
    from ai_trader.research.trend_spec import pbo_cscv
    from ai_trader.research.trendsr import run as R

    t0 = time.time()
    off = official_run()
    fr, meta, fx, rf = setup()
    res = {"ts": pd.Timestamp.now("UTC").isoformat(timespec="seconds"), "recon_official": off["recon"],
           "segments": {"IS": [str(IS0.date()), str(IS1.date())], "HO": [str(CUT.date()), str(off["pre"].dates[-1].date())]}}
    dates = off["pre"].dates
    del off
    gc.collect()
    pres = {}
    streams = {}
    for lb in LBS:
        pres_lb = precompute(fr, meta, fx, rf, lb)
        for c in grid():
            if c[0] != lb:
                continue
            streams[key(c)] = simulate(pres_lb, cfg_of(c))["net"].reindex(dates)
        C.log("lb", lb, "done", round(time.time() - t0), "s")
        if lb in (0.5, 1.0):
            pres[lb] = pres_lb
        else:
            del pres_lb
        gc.collect()
    res["recon_engine"] = reconcile_engine(fr, meta, fx, rf, pres)
    del pres
    gc.collect()
    S = pd.DataFrame(streams)
    S.to_parquet(C.guard(C.OUT / "v11grid.parquet"))
    ok = key(OFFICIAL)
    ref = pd.read_parquet(C.ROOT / "data" / "research" / "trendsr" / "daily_futures.parquet")["V11_trendonly"].dropna()
    res["recon_official_grid"] = float((S[ok].reindex(ref.index) - ref).abs().max())
    # ---------------------------------------------------------------- IS / HO Sharpes
    sh = {k: {"IS": sharpe(seg(S[k], "IS")), "HO": sharpe(seg(S[k], "HO"))} for k in S.columns}
    isv = pd.Series({k: v["IS"] for k, v in sh.items()})
    hov = pd.Series({k: v["HO"] for k, v in sh.items()})
    nb = isv.drop(ok)
    so = float(isv[ok])

    def pct(v: pd.Series, x: float) -> float:
        return float(((v < x).sum() + 0.5 * ((v == x).sum() - 1)) / (len(v) - 1))

    ens = S.mean(axis=1, skipna=True)
    res["sharpe"] = sh
    res["official"] = {"IS": so, "HO": float(hov[ok])}
    res["percentile_IS"] = pct(isv, so)
    res["percentile_HO"] = pct(hov, float(hov[ok]))
    res["rank_IS"] = int((isv > so).sum()) + 1
    res["grid_median_95_IS"] = float(nb.median())
    res["grid_median_96_IS"] = float(isv.median())
    res["grid_median_95_HO"] = float(hov.drop(ok).median())
    res["grid_q"] = {f"p{p}": float(np.quantile(isv, p / 100)) for p in (5, 10, 25, 50, 75, 90, 95)}
    res["below_official"] = int((nb < so).sum())
    res["ensemble"] = {"IS": sharpe(seg(ens, "IS")), "HO": sharpe(seg(ens, "HO"))}
    # by dimension (IS medians)
    dims = {}
    for i, nm in enumerate(("lb_mult", "use_gvol", "use_gdd", "use_buffer", "exec_mode")):
        vals = sorted({c[i] for c in grid()}, key=str)
        dims[nm] = {str(v): float(np.median([isv[key(c)] for c in grid() if c[i] == v])) for v in vals}
    res["by_dimension_median_IS"] = dims
    res["one_switch_from_official_IS"] = {}
    for i, nm in enumerate(("lb_mult", "use_gvol", "use_gdd", "use_buffer", "exec_mode")):
        for c in grid():
            if sum(a != b for a, b in zip(c, OFFICIAL, strict=True)) == 1 and c[i] != OFFICIAL[i]:
                res["one_switch_from_official_IS"][key(c)] = float(isv[key(c)])
    # ---------------------------------------------------------------- PBO, DSR, ONC
    Mis = S.loc[IS0:IS1].fillna(0.0)
    res["pbo"] = pbo_cscv(Mis.to_numpy(), 16)
    n_is = int(seg(S[ok], "IS").shape[0])
    var_sr = float(np.var(isv.to_numpy(), ddof=1))
    on = onc(Mis.to_numpy())
    res["onc"] = {k: v for k, v in on.items() if k != "best"} | {"best_k": on["best"]["k"] if on["best"] else None,
                                                                 "clusters": ({key_: int(l) for key_, l in zip(S.columns, on["best"]["labels"], strict=True)}
                                                                              if on["best"] else None)}
    N_T, N_P = C.n_trials("TREND"), C.n_trials("PROGRAM")
    res["dsr"] = {"var_sr_grid": var_sr, "n_obs": n_is, "sharpe_IS": so,
                  "N_TREND": dsr(so, n_is, var_sr, N_T), "N_eff_ONC": dsr(so, n_is, var_sr, on["n_eff"]),
                  "N_96": dsr(so, n_is, var_sr, 96), "N_PROGRAM": dsr(so, n_is, var_sr, N_P),
                  "ensemble_N_eff_ONC": dsr(res["ensemble"]["IS"], n_is, var_sr, on["n_eff"])}
    # ---------------------------------------------------------------- walk-forward re-selection
    choice = {}
    parts = []
    for y in range(WF0, 2027):
        past = S.loc[IS0:pd.Timestamp(f"{y - 1}-12-31")]
        srs = {k: sharpe(past[k]) for k in S.columns}
        best = max(srs, key=lambda k: (np.nan_to_num(srs[k], nan=-9e9), k == ok))
        choice[y] = best
        parts.append(S.loc[S.index.year == y, best])
    wf = pd.concat(parts).sort_index()
    w_is = wf.loc[pd.Timestamp(f"{WF0}-01-01"):IS1]
    o_is = S[ok].loc[pd.Timestamp(f"{WF0}-01-01"):IS1]
    res["walk_forward"] = {"choice": {str(y): k for y, k in choice.items()}, "n_official_chosen": int(sum(k == ok for k in choice.values())),
                           "IS_2010_2026H1": {"wf": sharpe(w_is), "official": sharpe(o_is),
                                              "ensemble": sharpe(ens.loc[pd.Timestamp(f"{WF0}-01-01"):IS1]),
                                              "grid_median_95": float(np.median([sharpe(S[k].loc[pd.Timestamp(f"{WF0}-01-01"):IS1]) for k in nb.index]))},
                           "diff_boot": R.sharpe_diff_boot(w_is.dropna(), o_is.dropna()),
                           "HO": {"wf": sharpe(seg(wf, "HO")), "official": float(hov[ok])}}
    # ---------------------------------------------------------------- rolling 3-year Sharpe and decay
    roll = S.rolling(756, min_periods=756)
    RS = roll.mean() / roll.std() * math.sqrt(252)
    med = RS.median(axis=1, skipna=True)
    res["rolling3y"] = {"official": hac_slope(RS[ok].loc[:IS1]), "grid_median": hac_slope(med.loc[:IS1]),
                        "official_full": hac_slope(RS[ok]), "grid_median_full": hac_slope(med),
                        "by_year_end": {str(y): {"official": float(RS[ok].loc[:f"{y}-12-31"].dropna().iloc[-1]) if RS[ok].loc[:f"{y}-12-31"].notna().any() else None,
                                                 "grid_median": float(med.loc[:f"{y}-12-31"].dropna().iloc[-1]) if med.loc[:f"{y}-12-31"].notna().any() else None}
                                        for y in range(2008, 2027)}}
    # ---------------------------------------------------------------- haircuts
    res["h_F"] = {"primary_official_minus_grid_median_95": so - res["grid_median_95_IS"], "official_minus_ensemble": so - res["ensemble"]["IS"],
                  "official_minus_walk_forward_2010": res["walk_forward"]["IS_2010_2026H1"]["official"] - res["walk_forward"]["IS_2010_2026H1"]["wf"],
                  "official_minus_grid_median_96": so - res["grid_median_96_IS"]}
    wfd = res["walk_forward"]["IS_2010_2026H1"]["wf"] - res["walk_forward"]["IS_2010_2026H1"]["official"]
    res.update({"result": "descriptive", "bug": False, "premise": None, "rate": res["below_official"] / 95,
                "rate_text": f"{res['below_official']} / 95 neighbours below the official IS Sharpe",
                "overlay_worth_later_round": bool(wfd >= 0.15), "fix_class": None,
                "impact": f"h_F = {res['h_F']['primary_official_minus_grid_median_95']:.3f} Sharpe (official {so:.3f} vs neighbour median "
                          f"{res['grid_median_95_IS']:.3f}); PBO {res['pbo'].get('pbo')}; WF - official {wfd:+.3f} (2010-2026H1)",
                "elapsed_s": round(time.time() - t0)})
    C.save("D-V11-PARAM.json", res)
    return res


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "grid"
    if what == "official":
        official_run()
    else:
        r = run_grid()
        print({k: r[k] for k in ("official", "percentile_IS", "grid_median_95_IS", "ensemble", "pbo", "h_F", "impact")})
