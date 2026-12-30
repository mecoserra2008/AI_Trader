"""IDEATION-14 book checks (block IDEATION14-D, registered e2b6aae before any check ran): D-V1CP-STRESS, D-V1CP-DD,
D-BOOKX-FAM, D-DDP95.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name ideation14chk --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.ideation14.book [stress dd fam ddp95]

Each check writes data/research/ideation14/<D-id>.json with result / premise / rate / rate_text / fix_class / impact.
bookv1, bookx, v1ch, v11u and ideation13 are imported read-only; nothing live is written, no process is touched.
"""

from __future__ import annotations

import gc
import math
import sys
import time

import numpy as np
import pandas as pd

from . import common as C

IS_B = (pd.Timestamp("2021-01-01"), pd.Timestamp("2026-06-30"))      # book IS (v1c / v1cP)
HO_B = (pd.Timestamp("2026-07-01"), pd.Timestamp("2026-12-22"))
FCP_THR = 2.0 * 0.0905693566                                         # H-BOOKV1-FcP clause / K2 (frozen)
FB_THR = 0.150
P95_FCP = 0.0905693566
FCP_DAYS = 181
N_PATHS = 20_000


def q(a, ps=(0.05, 0.10, 0.50, 0.90, 0.95)) -> dict:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return {f"p{round(p * 100):02d}": float(np.quantile(a, p)) for p in ps} if len(a) else {}


# ================================================================================================ shared: books
def analog_parts(hF: float = 0.0, contributions: bool = False):
    """D-V1C-DEBIAS3's v1c' analog book(h_C = 0, h_F): LIQ6-H coin slots + V11U PIT-LIQ50 FUT (dsr-shifted by h_F over V11U's IS).
    With contributions=True the bookv1.spec.compose frame (as v1ch.common.compose_analog calls it) is returned too."""
    from ai_trader.research.bookv1 import spec as SP
    from ai_trader.research.v11u import book as UB
    from ai_trader.research.v11u import common as UC
    from ai_trader.research.v1ch import book as VB
    from ai_trader.research.v1ch import common as V
    from ai_trader.research.v1ch import futures as FU
    from ai_trader.research.v1ch import select as SE

    S, med, _meta = VB.load()
    liq = SE.mask(S.index, S.columns, SE.liq_sets(med))
    st = pd.read_parquet(UC.OUT / "streams.parquet")
    fut0 = st["PIT-LIQ50"]
    f = fut0 if hF == 0 else FU.dsr_shift(fut0, hF, lo=UC.IS0, hi=UC.IS1)
    vf = V.vol_scale_daily(UB.fut_stream(f).to_frame("F"))["F"]
    Vc = V.vol_scale_daily(S)
    book = V.compose_analog(Vc, liq, vf)
    if not contributions:
        return book, None
    # compose_analog's body, returning the compose frame (copied, not edited)
    idx = Vc.index
    coins = list(Vc.columns)
    Vv = Vc.copy()
    Vv[V.FUT] = vf.reindex(idx)
    Vv[V.CARRY0] = 0.0
    act = liq.reindex(index=idx, columns=coins).fillna(False).astype(bool)
    act[V.FUT] = True
    act[V.CARRY0] = True
    cl = {SP.CRYPTO: {c: 1.0 / V.N_SLOTS for c in coins}, "FUT": {V.FUT: 1.0}, "CARRY": {V.CARRY0: 1.0}}
    raw = pd.DataFrame(0.0, index=idx, columns=[V.CARRY0])
    bk = SP.compose(Vv, cl, crypto_cap=SP.CRYPTO_CAP, active=act, notional=("CARRY",), raw=raw)
    recon = float(((bk["book"] - bk["contrib_CARRY"]) - book).abs().max())
    return book, (bk, recon)


# ================================================================================================ D-V1CP-STRESS
def _btc_dd() -> pd.DataFrame:
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '400MB'")
    lk.con.execute("SET threads = 1")
    L = lk.read_asof("bars", C.AS_OF_DT, symbols=["BTCUSDT"], filters={"venue": "bybit", "price_type": "last", "freq": "1d"},
                     columns=["symbol", "event_ts", "close"]).sort("event_ts").unique("event_ts", keep="last").sort("event_ts")
    s = pd.Series(L["close"].cast(float).to_numpy(), index=pd.DatetimeIndex(L["event_ts"].dt.replace_time_zone(None).to_numpy()).normalize())
    s = s[s.index + pd.Timedelta(days=1) <= pd.Timestamp(C.AS_OF_DT.replace(tzinfo=None))]
    return pd.DataFrame({"close": s, "dd_run": s / s.cummax() - 1.0, "dd_365": s / s.rolling(365, min_periods=1).max() - 1.0})


def _vix() -> pd.Series:
    v = pd.read_parquet(C.ROOT / "data" / "raw" / "ext" / "IDX_VIX_1d.parquet")
    s = pd.Series(v["close"].to_numpy(float), index=pd.DatetimeIndex(v["ts"].dt.tz_convert(None).dt.normalize()))
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s.reindex(pd.date_range("2019-01-01", "2026-12-31", freq="D")).ffill()


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _fisher(r: float, n: int) -> list:
    if not np.isfinite(r) or n < 5:
        return [None, None]
    z, se = math.atanh(max(min(r, 0.999999), -0.999999)), 1 / math.sqrt(n - 3)
    return [math.tanh(z - 1.959964 * se), math.tanh(z + 1.959964 * se)]


def _set_mask(kind: str, c: np.ndarray, f: np.ndarray, ext: dict) -> np.ndarray:
    if kind == "all":
        return np.ones(len(c), bool)
    if kind == "worst10":
        b = c + f
        return b <= np.quantile(b, 0.10)
    return ext[kind]


def _stats(c: np.ndarray, f: np.ndarray, m: np.ndarray) -> dict:
    from scipy.stats import spearmanr

    x, y = c[m], f[m]
    n = int(m.sum())
    r = _corr(x, y)
    return {"n": n, "r": r, "fisher95": _fisher(r, n), "spearman": float(spearmanr(x, y).statistic) if n >= 5 else None,
            "mean_crypto": float(x.mean()) if n else None, "mean_fut": float(y.mean()) if n else None,
            "sum_crypto": float(x.sum()), "sum_fut": float(y.sum()), "both_lose_share": float(((x < 0) & (y < 0)).mean()) if n else None,
            "fut_share_of_set_book_sum": float(y.sum() / (x.sum() + y.sum())) if n and (x.sum() + y.sum()) != 0 else None}


def _cell(c: np.ndarray, f: np.ndarray, kind: str, ext: dict, block: float, B: int = 2000, nnull: int = 500) -> dict:
    from ai_trader.research.v1ch import odds as OD

    m = _set_mask(kind, c, f, ext)
    out = _stats(c, f, m)
    if out["n"] < 5:
        return out
    idx = OD.path_idx(len(c), len(c), B, block=block, seed=C.SEED)
    rs = []
    for row in idx:
        cc, ff = c[row], f[row]
        ee = {k: v[row] for k, v in ext.items()}
        mm = _set_mask(kind, cc, ff, ee)
        rs.append(_corr(cc[mm], ff[mm]) if mm.sum() >= 5 else np.nan)
    rs = np.asarray(rs, float)
    rs = rs[np.isfinite(rs)]
    bt = [float(np.quantile(rs, 0.025)), float(np.quantile(rs, 0.975))] if len(rs) > 50 else [None, None]
    out["boot95"] = bt
    fi = out["fisher95"]
    lo = [v for v in (bt[0], fi[0]) if v is not None]
    hi = [v for v in (bt[1], fi[1]) if v is not None]
    out["decisive_lb95"] = min(lo) if lo else None
    out["decisive_ub95"] = max(hi) if hi else None
    if kind == "worst10":
        rng = np.random.default_rng(C.SEED)
        n = len(c)
        nul = []
        for _ in range(nnull):
            k = int(rng.integers(max(1, n // 20), n - max(1, n // 20)))
            ff = np.roll(f, k)
            mm = _set_mask(kind, c, ff, ext)
            nul.append(_corr(c[mm], ff[mm]))
        nul = np.asarray(nul, float)
        out["null_median_r"] = float(np.nanmedian(nul))
        out["null_q"] = q(nul, (0.05, 0.5, 0.95))
        out["r_excess"] = out["r"] - out["null_median_r"]
    return out


def _stress_one(cr: pd.Series, fu: pd.Series, btc: pd.DataFrame, vix: pd.Series, vix_thr: float = 30.0, dd_col: str = "dd_run") -> dict:
    res = {}
    for seg, (a, b) in (("IS", IS_B), ("HO", HO_B)):
        d = pd.DataFrame({"c": cr, "f": fu}).loc[a:b].fillna(0.0)
        dd = btc[dd_col].reindex(d.index)
        vx = vix.reindex(d.index)
        ext = {"btc_dd20": (dd <= -0.20).fillna(False).to_numpy(), "vix": (vx > vix_thr).fillna(False).to_numpy()}
        c, f = d["c"].to_numpy(float), d["f"].to_numpy(float)
        daily = {k: _cell(c, f, k, ext, 10.0) for k in ("all", "worst10", "btc_dd20", "vix")}
        # weekly: Monday-Sunday sums, full weeks only
        wk = d.resample("W-SUN").agg(["sum", "count"])
        full = wk[("c", "count")] == 7
        W = pd.DataFrame({"c": wk[("c", "sum")], "f": wk[("f", "sum")]})[full]
        wdd = btc[dd_col].reindex(W.index)
        wvx = vx.resample("W-SUN").max().reindex(W.index)
        wext = {"btc_dd20": (wdd <= -0.20).fillna(False).to_numpy(), "vix": (wvx > vix_thr).fillna(False).to_numpy()}
        weekly = {k: _cell(W["c"].to_numpy(float), W["f"].to_numpy(float), k, wext, 4.0) for k in ("all", "worst10", "btc_dd20", "vix")}
        res[seg] = {"days": len(d), "weeks": len(W), "daily": daily, "weekly": weekly}
    return res


def d_v1cp_stress() -> dict:
    from ai_trader.research.bookv1 import v1c as VC

    btc = _btc_dd()
    vix = _vix()
    bkP = VC.books("v1bP")
    out = {"inputs": {"btc_first": str(btc.index[0].date()), "btc_last": str(btc.index[-1].date()),
                      "vix_last_close_date": str(pd.read_parquet(C.ROOT / "data" / "raw" / "ext" / "IDX_VIX_1d.parquet")["ts"].max().date())}}
    chk = float((bkP["v1c"] - (bkP["contrib_CRYPTO"] + bkP["contrib_FUT"])).abs().loc[IS_B[0]:HO_B[1]].max())
    out["v1cP_equals_sum_of_contribs_maxabs"] = chk
    out["primary_v1cP"] = _stress_one(bkP["contrib_CRYPTO"], bkP["contrib_FUT"], btc, vix)
    C.log("stress: primary done")
    bk = VC.books("v1b")
    out["arm_v1c"] = _stress_one(bk["contrib_CRYPTO"], bk["contrib_FUT"], btc, vix)
    del bk
    gc.collect()
    _book, (abk, recon) = analog_parts(0.0, contributions=True)
    out["analog_recon_maxabs"] = recon
    out["arm_analog_LIQ6H_PITLIQ50"] = _stress_one(abk["contrib_CRYPTO"], abk["contrib_FUT"], btc, vix)
    out["arm_btc_dd365"] = _stress_one(bkP["contrib_CRYPTO"], bkP["contrib_FUT"], btc, vix, dd_col="dd_365")
    out["arm_vix25"] = _stress_one(bkP["contrib_CRYPTO"], bkP["contrib_FUT"], btc, vix, vix_thr=25.0)
    P = out["primary_v1cP"]["IS"]["daily"]
    flag_sets = [k for k in ("worst10", "btc_dd20", "vix") if P[k]["n"] >= 30 and (P[k].get("decisive_lb95") or -1) > 0.30]
    w = P["worst10"]
    out.update({"result": "descriptive", "premise": None, "fix_class": "user-decision" if flag_sets else None, "stress_comovement_flag": bool(flag_sets),
                "flag_sets": flag_sets, "rate": w.get("r_excess"),
                "rate_text": f"IS daily worst-10% r {w['r']:.3f} minus independence-null median {w.get('null_median_r', float('nan')):.3f}",
                "impact": "; ".join(f"IS daily {k}: n {P[k]['n']}, r {P[k]['r']:.2f} [{(P[k].get('decisive_lb95') or float('nan')):.2f}, {(P[k].get('decisive_ub95') or float('nan')):.2f}]"
                                    for k in ("all", "worst10", "btc_dd20", "vix"))})
    C.save("D-V1CP-STRESS.json", out)
    return out


# ================================================================================================ D-V1CP-DD
def _path_stats(X: np.ndarray) -> dict:
    eq = np.cumprod(1.0 + X, axis=1)
    peak = np.maximum.accumulate(eq, axis=1)
    ddp = eq / peak - 1.0
    mdd = np.maximum(0.0, -ddp.min(axis=1))
    under = eq < peak
    run = np.zeros(X.shape[0], np.int64)
    mx = np.zeros(X.shape[0], np.int64)
    for t in range(X.shape[1]):
        run = (run + 1) * under[:, t]
        mx = np.maximum(mx, run)
    return {"maxdd": mdd, "tuw_longest": mx.astype(float), "tuw_share": under.mean(axis=1), "dd_final": -ddp[:, -1]}


def _summ(X: np.ndarray) -> dict:
    from ai_trader.research.v1ch import odds as OD

    st = _path_stats(X)
    r = OD.rules(X, FCP_THR)
    r.pop("_sr")
    return {"maxdd": q(st["maxdd"]), "tuw_longest_days": q(st["tuw_longest"]), "tuw_share": q(st["tuw_share"]), "dd_final": q(st["dd_final"]),
            "P_dd_gt_18.11": float((st["maxdd"] > FCP_THR).mean()), "P_dd_gt_15.0": float((st["maxdd"] > FB_THR).mean()),
            "P_dd_gt_p95_9.06": float((st["maxdd"] > P95_FCP).mean()), "mean_maxdd": float(st["maxdd"].mean()),
            "FcP_rules": {k: r[k] for k in ("P_success", "P_inconclusive", "P_contradicts", "P_K2")}, "realised_sharpe": r["realised_sharpe"]}


def d_v1cp_dd() -> dict:
    from ai_trader.research.bookv1 import v1c as VC
    from ai_trader.research.v11u import book as UB
    from ai_trader.research.v11u import common as UC
    from ai_trader.research.v1ch import common as V
    from ai_trader.research.v1ch import odds as OD

    deb = C.load_json(C.R / "ideation13" / "D-V1C-DEBIAS3.json")
    S_d3, (p10, p90), S_d2 = deb["S_d3"], deb["S_d3_interval80"], deb["S_d2_published"]
    hF = deb["h_F"]
    out = {"S_d3": S_d3, "band80": [p10, p90], "h_F": hF}
    # RB: D-V1C-DEBIAS3's FcP odds on the official v1cP shape, 182 days
    o = VC.books("v1bP")["v1c"].loc[V.OFF0:V.CUT - pd.Timedelta(days=1)].fillna(0.0).to_numpy(float)
    sd_d = float(o.std(ddof=1))
    z = (o - o.mean()) / sd_d
    pidx = OD.path_idx(len(z), V.H_DAYS, OD.N_PATHS)
    rb = {}
    for nm, Sv in (("S_d3", S_d3), ("S_d3_p10", p10), ("S_d3_p90", p90)):
        r = OD.rules(OD.simulate(z, sd_d, pidx, Sv), UB.THR_FCP)
        ref = deb["odds"][nm]["FcP"]
        rb[nm] = {"P_K2": r["P_K2"], "ref_P_K2": ref["P_K2"], "P_success": r["P_success"], "ref_P_success": ref["P_success"],
                  "equal": bool(r["P_K2"] == ref["P_K2"] and r["P_success"] == ref["P_success"])}
    out["rb_debias3_FcP"] = rb
    del pidx
    gc.collect()
    # the de-biased analog
    a_full, _ = analog_parts(hF)
    a = V.seg(a_full, V.IS0, V.CUT - pd.Timedelta(days=1))
    out["analog_IS_sharpe"] = V.sharpe(a)
    out["analog_IS_sharpe_ref"] = deb["analogs"]["both"]["IS"]
    out["analog_recon_absdiff"] = abs(out["analog_IS_sharpe"] - out["analog_IS_sharpe_ref"])
    assert out["analog_recon_absdiff"] < 1e-9 and all(v["equal"] for v in rb.values()), (out["analog_recon_absdiff"], rb)
    sd_a = float(a.std(ddof=1))
    za = (a - a.mean()) / sd_a
    out["analog_IS_vol_ann"] = sd_a * math.sqrt(365)
    boot = np.load(UC.OUT / "S_d2_boot_primary.npy")
    boot = boot[np.isfinite(boot)]
    rng = np.random.default_rng(V.SEED + 1)
    S_pred = rng.choice(boot, size=N_PATHS, replace=True) - (S_d2 - S_d3)
    scen = {"S_d3": S_d3, "S_d3_p10": p10, "S_d3_p90": p90, "PREDICTIVE_S_d3": S_pred, "zero": 0.0}
    idx_a = OD.path_idx(len(za), FCP_DAYS, N_PATHS)
    out["primary_analog_181d"] = {nm: _summ(OD.simulate(za, sd_a, idx_a, Sv)) for nm, Sv in scen.items()}
    C.log("dd: primary done")
    arms = {}
    arms["vol10_analog"] = {nm: _summ(OD.simulate(za, 0.10 / math.sqrt(365), idx_a, Sv)) for nm, Sv in (("S_d3", S_d3), ("S_d3_p10", p10), ("S_d3_p90", p90))}
    del idx_a
    idx_o = OD.path_idx(len(z), FCP_DAYS, N_PATHS)
    arms["official_v1cP_shape_181d"] = {nm: _summ(OD.simulate(z, sd_d, idx_o, Sv)) for nm, Sv in (("S_d3", S_d3), ("S_d3_p10", p10), ("S_d3_p90", p90))}
    del idx_o
    for blk in (10.0, 40.0):
        ib = OD.path_idx(len(za), FCP_DAYS, N_PATHS, block=blk)
        arms[f"block{int(blk)}_analog"] = {"S_d3": _summ(OD.simulate(za, sd_a, ib, S_d3))}
        del ib
    ah = V.seg(a_full, V.IS0, V.END)
    sd_h = float(ah.std(ddof=1))
    zh = (ah - ah.mean()) / sd_h
    ih = OD.path_idx(len(zh), FCP_DAYS, N_PATHS)
    arms["analog_2022_to_2026-12-17_info"] = {"S_d3": _summ(OD.simulate(zh, sd_h, ih, S_d3)), "vol_ann": sd_h * math.sqrt(365)}
    del ih
    out["arms"] = arms
    P = out["primary_analog_181d"]["S_d3"]
    rate = P["P_dd_gt_18.11"]
    out.update({"result": "descriptive", "premise": None, "fix_class": None, "clause_near_vacuous": bool(rate < 0.01), "rate": rate,
                "rate_text": f"P(max DD > 18.11 %) over 181 days at S_d3 {S_d3:.3f}, analog shape (vol {out['analog_IS_vol_ann']:.3f})",
                "impact": (f"max DD p50 / p90 / p95 {P['maxdd']['p50']:.3f} / {P['maxdd']['p90']:.3f} / {P['maxdd']['p95']:.3f}; longest under water "
                           f"p50 / p90 / p95 {P['tuw_longest_days']['p50']:.0f} / {P['tuw_longest_days']['p90']:.0f} / {P['tuw_longest_days']['p95']:.0f} days; "
                           f"P(DD > 15 %) {P['P_dd_gt_15.0']:.4f}; band p10 / p90 P(DD > 18.11 %) "
                           f"{out['primary_analog_181d']['S_d3_p10']['P_dd_gt_18.11']:.4f} / {out['primary_analog_181d']['S_d3_p90']['P_dd_gt_18.11']:.4f}")})
    C.save("D-V1CP-DD.json", out)
    return out


# ================================================================================================ D-BOOKX-FAM
def _weekly(W: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    first = pd.to_datetime(meta["first"]).reindex(W.columns)
    last = pd.to_datetime(meta["last"]).reindex(W.columns)
    idx = W.index.to_numpy()
    span = (idx[:, None] >= first.to_numpy()[None, :]) & (idx[:, None] <= last.to_numpy()[None, :])
    Z = W.fillna(0.0).where(span)
    Z = Z.loc[pd.Timestamp("2005-01-03"):pd.Timestamp("2026-12-20")]       # registered window (Monday 2005-01-03 .. Sunday 2026-12-20)
    return Z.resample("W-SUN").sum(min_count=1)


def _pair_rho(Wk: pd.DataFrame, min_weeks: int = 104) -> tuple[np.ndarray, int]:
    rho = Wk.corr(min_periods=min_weeks).to_numpy()
    n_zero = int(np.isnan(rho[np.triu_indices_from(rho, 1)]).sum())
    rho = np.clip(np.nan_to_num(rho, nan=0.0), -1, 1)
    np.fill_diagonal(rho, 1.0)
    return rho, n_zero


def _onc_matrix(rho: np.ndarray, kmax: int = 60, method: str = "ward") -> dict:
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    from sklearn.metrics import silhouette_samples

    D = np.sqrt(np.clip(0.5 * (1 - rho), 0, None))
    np.fill_diagonal(D, 0.0)
    D = 0.5 * (D + D.T)
    Z = linkage(squareform(D, checks=False), method=method)
    best, tab = None, []
    for k in range(2, min(kmax, rho.shape[0] - 1) + 1):
        lab = fcluster(Z, k, criterion="maxclust")
        if len(np.unique(lab)) < 2:
            continue
        s = silhouette_samples(D, lab, metric="precomputed")
        qv = float(s.mean() / s.std()) if s.std() > 0 else float("nan")
        tab.append({"k": int(len(np.unique(lab))), "q": qv, "sil_mean": float(s.mean())})
        if best is None or (np.isfinite(qv) and qv > best["q"]):
            best = {"k": int(len(np.unique(lab))), "q": qv, "labels": lab.tolist()}
    return {"n_eff": best["k"] if best else 1, "best": best, "table": tab}


def _eig_neff(rho: np.ndarray) -> dict:
    w, v = np.linalg.eigh(rho)
    w = np.clip(w, 1e-6, None)
    R = (v * w) @ v.T
    d = np.sqrt(np.diag(R))
    R = R / np.outer(d, d)
    lam = np.clip(np.linalg.eigvalsh(R), 0, None)
    p = lam / lam.sum()
    n = rho.shape[0]
    mo = float(rho[np.triu_indices_from(rho, 1)].mean())
    return {"participation_ratio": float(lam.sum() ** 2 / (lam ** 2).sum()), "entropy_neff": float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum())),
            "avg_corr_neff": float(n / (1 + (n - 1) * mo)), "mean_offdiag_rho": mo, "negative_eigs_clipped": int((w <= 1e-6).sum())}


def _fam_summary(cols, labels, meta) -> list:
    df = pd.DataFrame({"sid": list(cols), "lab": labels, "fam": meta.loc[list(cols), "family"].to_numpy()})
    rows = []
    for lab, g in df.groupby("lab"):
        vc = g["fam"].value_counts()
        rows.append({"cluster": int(lab), "size": len(g), "dominant_family": str(vc.index[0]), "dominant_share": float(vc.iloc[0] / len(g)),
                     "families": {str(k): int(v) for k, v in vc.items()}})
    return sorted(rows, key=lambda r: -r["size"])


def d_bookx_fam() -> dict:
    from ai_trader.research.bookx import book as B
    from ai_trader.research.bookx import streams as ST

    W, meta = ST.load()
    W = W.loc[:B.END]
    Wk = _weekly(W, meta)
    rho, nz = _pair_rho(Wk)
    prim = _onc_matrix(rho, 60)
    labels = prim["best"]["labels"]
    out = {"n_streams": int(W.shape[1]), "weeks": int(Wk.shape[0]), "pairs_set_to_zero": nz, "pairs_total": int(W.shape[1] * (W.shape[1] - 1) // 2),
           "primary": {"n_eff": prim["n_eff"], "q": prim["best"]["q"], "table": prim["table"], "clusters": _fam_summary(W.columns, labels, meta)},
           "labels": dict(zip(W.columns, map(int, labels))), "eig": _eig_neff(rho)}
    arms = {"k2_20": _onc_matrix(rho, 20), "average_linkage": _onc_matrix(rho, 60, "average")}
    arms = {k: {"n_eff": v["n_eff"], "q": v["best"]["q"]} for k, v in arms.items()}
    span_y = (pd.to_datetime(meta["last"]) - pd.to_datetime(meta["first"])).dt.days / 365.25
    keep = [c for c in W.columns if span_y[c] >= 4.0]
    ii = [list(W.columns).index(c) for c in keep]
    r4 = rho[np.ix_(ii, ii)]
    o4 = _onc_matrix(r4, 60)
    arms["ge_4y"] = {"n_streams": len(keep), "n_eff": o4["n_eff"], "q": o4["best"]["q"], "eig": _eig_neff(r4)}
    V = B.vol_scale(W, B.kind_of(meta))
    rv, nzv = _pair_rho(_weekly(V, meta))
    ov = _onc_matrix(rv, 60)
    arms["vol_scaled"] = {"n_eff": ov["n_eff"], "q": ov["best"]["q"], "pairs_set_to_zero": nzv, "eig": _eig_neff(rv)}
    out["arms"] = arms
    out.update({"result": "descriptive", "premise": None, "fix_class": None, "rate": prim["n_eff"] / W.shape[1],
                "rate_text": f"ONC n_eff {prim['n_eff']} / {W.shape[1]} streams",
                "impact": (f"n_eff {prim['n_eff']} (Ward, silhouette q {prim['best']['q']:.2f}); participation ratio {out['eig']['participation_ratio']:.1f}, "
                           f"entropy N {out['eig']['entropy_neff']:.1f}, mean rho {out['eig']['mean_offdiag_rho']:.3f}; arms k<=20 {arms['k2_20']['n_eff']}, "
                           f"average {arms['average_linkage']['n_eff']}, >=4y {arms['ge_4y']['n_eff']}, vol-scaled {arms['vol_scaled']['n_eff']}")})
    C.save("D-BOOKX-FAM.json", out)
    return out


# ================================================================================================ D-DDP95
def _wdd(X: np.ndarray) -> np.ndarray:
    eq = np.cumprod(1.0 + X, axis=-1)
    return np.maximum(0.0, -(eq / np.maximum.accumulate(eq, axis=-1) - 1.0).min(axis=-1))


def _origins() -> list[pd.Timestamp]:
    out = []
    for y in range(2008, 2027):
        out.append(pd.Timestamp(f"{y}-01-01"))
        if y < 2026:
            out.append(pd.Timestamp(f"{y}-07-01"))
    return out


def _pairs(S: pd.DataFrame, meta: pd.DataFrame, trail: int, idxB: np.ndarray, fam: dict) -> pd.DataFrame:
    from numpy.lib.stride_tricks import sliding_window_view

    first = pd.to_datetime(meta["first"])
    last = pd.to_datetime(meta["last"])
    span_y = (last - first).dt.days / 365.25
    rows = []
    pos = {d: i for i, d in enumerate(S.index)}
    for sid in S.columns:
        if span_y[sid] < 4.0:
            continue
        x_all = S[sid].to_numpy(float)
        for o in _origins():
            lo, hi = o - pd.Timedelta(days=trail), o + pd.Timedelta(days=181)
            if first[sid] > lo or last[sid] < hi or lo not in pos or hi not in pos:
                continue
            i0, io, ih = pos[lo], pos[o], pos[hi]
            tr = np.nan_to_num(x_all[i0:io])
            fw = np.nan_to_num(x_all[io:ih + 1])
            if len(tr) != trail or len(fw) != 182:
                continue
            nz = int((tr != 0).sum())
            if nz < 60 or (tr <= -1).any() or (fw <= -1).any():
                rows.append({"sid": sid, "origin": o, "excluded": "nonzero<60" if nz < 60 else "ret<=-1"})
                continue
            pA = float(np.quantile(_wdd(sliding_window_view(tr, 182)), 0.95))
            pB = float(np.quantile(_wdd(tr[idxB]), 0.95))
            if pA <= 0:
                rows.append({"sid": sid, "origin": o, "excluded": "p95=0"})
                continue
            real = float(_wdd(fw))
            rows.append({"sid": sid, "origin": o, "excluded": None, "fam": fam.get(sid), "bx_family": meta.loc[sid, "family"], "calendar": meta.loc[sid, "calendar"],
                         "p95_A": pA, "p95_B": pB, "real": real})
    return pd.DataFrame(rows)


def _shares(P: pd.DataFrame, col: str, B: int = 2000) -> dict:
    """Pooled, per-origin-mean and family-weighted shares of P[col] (bool), with origin-cluster bootstrap intervals."""
    P = P.copy()
    P["e"] = P[col].astype(float)
    origins = sorted(P["origin"].unique())
    fams = sorted(P["fam"].unique())
    oi = {o: i for i, o in enumerate(origins)}
    fi = {f: i for i, f in enumerate(fams)}
    Nn = np.zeros((len(origins), len(fams)))
    Ee = np.zeros((len(origins), len(fams)))
    for (o, f), g in P.groupby(["origin", "fam"]):
        Nn[oi[o], fi[f]] = len(g)
        Ee[oi[o], fi[f]] = g["e"].sum()
    per_o = Ee.sum(1) / Nn.sum(1)

    def famw(n, e):
        with np.errstate(invalid="ignore", divide="ignore"):
            s = e / n
        return np.nanmean(s, axis=-1)

    rng = np.random.default_rng(C.SEED)
    dr = rng.integers(0, len(origins), size=(B, len(origins)))
    M = np.stack([np.bincount(r, minlength=len(origins)) for r in dr]).astype(float)
    fw_b = famw(M @ Nn, M @ Ee)
    po_b = (M @ per_o) / M.sum(1)
    pool_b = (M @ Ee.sum(1)) / (M @ Nn.sum(1))
    ci = lambda a: [float(np.nanquantile(a, 0.025)), float(np.nanquantile(a, 0.975))]  # noqa: E731
    return {"pairs": int(len(P)), "origins": len(origins), "families": len(fams), "pooled": float(P["e"].mean()), "pooled_ci95": ci(pool_b),
            "origin_mean": float(per_o.mean()), "origin_mean_ci95": ci(po_b), "family_weighted": float(famw(Nn.sum(0), Ee.sum(0))),
            "family_weighted_ci95": ci(fw_b), "by_origin": {str(o.date()): float(s) for o, s in zip(origins, per_o)},
            "by_onc_family": {int(f): {"n": int(Nn[:, fi[f]].sum()), "share": float(Ee[:, fi[f]].sum() / Nn[:, fi[f]].sum())} for f in fams},
            "by_bx_family": {k: {"n": len(g), "share": float(g["e"].mean())} for k, g in P.groupby("bx_family")},
            "by_calendar": {k: {"n": len(g), "share": float(g["e"].mean())} for k, g in P.groupby("calendar")}}


def _ddp95_run(S: pd.DataFrame, meta: pd.DataFrame, trail: int, fam: dict, origins_from: pd.Timestamp | None = None) -> dict:
    from ai_trader.research.v1ch import odds as OD

    idxB = OD.path_idx(trail, 182, 1000, block=20.0, seed=C.SEED)
    P = _pairs(S, meta, trail, idxB, fam)
    ex = P[P["excluded"].notna()]["excluded"].value_counts().to_dict() if "excluded" in P else {}
    P = P[P["excluded"].isna()].copy()
    if origins_from is not None:
        P = P[P["origin"] >= origins_from]
    for m in ("A", "B"):
        P[f"ex1_{m}"] = P["real"] > P[f"p95_{m}"]
        P[f"ex2_{m}"] = P["real"] > 2 * P[f"p95_{m}"]
    res = {"excluded": {str(k): int(v) for k, v in ex.items()}, "streams": int(P["sid"].nunique()),
           "ratio_real_over_p95A": q((P["real"] / P["p95_A"]).to_numpy(), (0.5, 0.9, 0.95, 0.99))}
    for c in ("ex1_A", "ex2_A", "ex1_B", "ex2_B"):
        res[c] = _shares(P, c)
    return res, P


def d_ddp95() -> dict:
    from ai_trader.research.bookv1 import spec as SP
    from ai_trader.research.bookx import book as B
    from ai_trader.research.bookx import streams as ST

    fam = C.load_json(C.OUT / "D-BOOKX-FAM.json")["labels"]
    W, meta = ST.load()
    W = W.loc[:B.END]
    V = B.vol_scale(W, B.kind_of(meta))
    first = pd.to_datetime(meta["first"]).reindex(W.columns)
    last = pd.to_datetime(meta["last"]).reindex(W.columns)
    idx = W.index.to_numpy()
    span = (idx[:, None] >= first.to_numpy()[None, :]) & (idx[:, None] <= last.to_numpy()[None, :])
    Vs = V.fillna(0.0).where(span)
    Ws = W.fillna(0.0).where(span)
    del V, span
    gc.collect()
    prim, P = _ddp95_run(Vs, meta, 1096, fam)
    # RB of method A against bookv1.spec.dd_p95 on three pairs
    rb = []
    for _, r in P.head(3).iterrows():
        o = r["origin"]
        x = Vs[r["sid"]].loc[o - pd.Timedelta(days=1096):o - pd.Timedelta(days=1)].fillna(0.0)
        rb.append({"sid": r["sid"], "origin": str(o.date()), "mine": r["p95_A"], "spec": SP.dd_p95(x, 182),
                   "real_mine": r["real"], "real_spec": -SP.max_dd(Vs[r["sid"]].loc[o:o + pd.Timedelta(days=181)].fillna(0.0))})
    out = {"rb_method_A_vs_spec": rb, "rb_ok": bool(all(abs(z["mine"] - z["spec"]) < 1e-12 and abs(z["real_mine"] - z["real_spec"]) < 1e-12 for z in rb)),
           "primary_vol_scaled_3y": prim}
    P.drop(columns=["excluded"]).to_parquet(C.guard(C.OUT / "ddp95_pairs_primary.parquet"))
    C.log("ddp95: primary done", len(P))
    arms = {}
    arms["vol_scaled_5y"], _ = _ddp95_run(Vs, meta, 1826, fam)
    arms["raw_3y"], _ = _ddp95_run(Ws, meta, 1096, fam)
    arms["vol_scaled_3y_origins_2018plus"], _ = _ddp95_run(Vs, meta, 1096, fam, pd.Timestamp("2018-01-01"))
    out["arms"] = arms
    s1, s2 = prim["ex1_A"], prim["ex2_A"]
    lb, ub = s1["family_weighted_ci95"]
    cover = "under-covers" if lb > 0.05 else ("over-covers" if ub < 0.05 else "within noise")
    out.update({"result": "descriptive", "premise": None, "coverage": cover, "two_x_p95_rare": bool(s2["family_weighted_ci95"][1] < 0.05),
                "fix_class": "user-decision" if cover == "under-covers" else None, "rate": s1["family_weighted"],
                "rate_text": f"family-weighted share of next-26-week max DD above the trailing-3y p95 (coded method, vol-scaled): {s1['family_weighted']:.3f} "
                             f"[{lb:.3f}, {ub:.3f}] over {s1['pairs']} pairs, {s1['families']} families, {s1['origins']} origins",
                "impact": (f"exceed p95: pooled {s1['pooled']:.3f}, origin-mean {s1['origin_mean']:.3f}, family-weighted {s1['family_weighted']:.3f} ({cover}); "
                           f"exceed 2 x p95: family-weighted {s2['family_weighted']:.3f} [{s2['family_weighted_ci95'][0]:.3f}, {s2['family_weighted_ci95'][1]:.3f}]; "
                           f"bootstrap method: {prim['ex1_B']['family_weighted']:.3f} / {prim['ex2_B']['family_weighted']:.3f}")})
    C.save("D-DDP95.json", out)
    return out


RUNS = {"stress": d_v1cp_stress, "dd": d_v1cp_dd, "fam": d_bookx_fam, "ddp95": d_ddp95}


if __name__ == "__main__":
    for k in sys.argv[1:]:
        t0 = time.time()
        try:
            r = RUNS[k]()
            C.log(k, "->", r.get("result"), r.get("premise"), "|", r.get("rate_text"), "|", r.get("impact"), f"({time.time() - t0:.0f}s)")
        except Exception as ex:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            C.log(k, "FAILED", repr(ex))
        gc.collect()
