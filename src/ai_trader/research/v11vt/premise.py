"""D-V11VT-P and D-ASYNC-MAP (V11VT premise; descriptive; committed alone before registration and before any outcome of the three
ids: no VR of the real book in any IS / HO cell, no QLIKE of the weekly forecast, no stream sized on weekly correlations).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name v11vt --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.v11vt.premise build
    ... premise lag | aaft | idm | wkvt | feed | assemble

build: RB-1 (V11U's OFFICIAL IS Sharpe 0.566; the official stream's sha256[:16] as V11HRP registered; V11 net Sharpe 0.379 and
  realised vol 12.6 % on 2010-26H1; this module's engine copy equals fastv11.simulate; per-market P&L sums to the book), week and
  session counts per cell, D-ASYNC-MAP (every pair of the 46: week-sum minus daily correlation over 2010-26H1 by close zone, futures
  vs cash-index proxies, clusters of the gap matrix), IDM_daily / IDM_week and h_week / h_daily distributions (no returns), the
  weekly matrices' point-in-time check, and the 2005-09 (pre-IS) US -> non-US next-session lead-lag coefficient of the book's
  sleeves (the power world's planted size; outside every registered cell).
lag: family (ii), lag-destroyed worlds: the five non-North-American markets each circularly shifted (own calendar, >= 252 rows)
  before the book is rebuilt by the frozen engine; VR per cell (q 5 / 10 / 20 sessions) and each world's own bootstrap line.
aaft: family (iii), per-market AAFT surrogates of the book's daily P&L (independent phases); the planted worlds: (a) the two
  sleeves (non-NA, NA) drawn with the real contemporaneous covariance, t(5), the real vol path and no lead-lag (VR 1 by
  construction), (b) AAFT worlds plus a planted US -> non-US next-session term (power).
idm: OSA-V11-IDMWK's families: no-signal worlds (the weekly matrices taken from a circularly shifted year, >= 52 weeks) against
  h_daily, and equal-accuracy pairs (two no-signal worlds; two noise worlds h_daily x exp(shifted demeaned log(h_week / h_daily))).
wkvt: OVL-V11-WKVT's families: no-signal IDM worlds (shifted weekly matrices) and noise IDM worlds (IDM_daily x exp(shifted
  demeaned log(IDM_week / IDM_daily)), >= 252 sessions), each with tau re-fitted on P1 to V11's weekly-sampled vol; D per cell.
"""

from __future__ import annotations

import hashlib
import sys
import time

import numpy as np
import pandas as pd

from ai_trader.research.v11u import fastv11 as F

from . import common as C

N_LAG = 200
N_AAFT = 1000
N_PLANT = 500
B_OWN = 200
N_IDM = 300
N_WK = 100
VR_SHIFTS = (0.05, 0.10, 0.15, 0.20)
QWS = (1, 2, 4)


def sha16(s: pd.Series) -> str:
    return hashlib.sha256(np.ascontiguousarray(s.to_numpy(float)).tobytes()).hexdigest()[:16]


def official(pre, M, SIG):
    return F.simulate(pre, M, SIGNAL=SIG, keep_inst=True)


def sleeves(inst: pd.DataFrame, names) -> tuple[pd.Series, pd.Series]:
    nn = [c for c in inst.columns if c in C.NONNA]
    na = [c for c in inst.columns if c not in C.NONNA]
    return inst[nn].sum(axis=1), inst[na].sum(axis=1)


def ann_vol(x: pd.Series) -> float:
    return float(x.std(ddof=1) * np.sqrt(252))


def wk_vol(x: pd.Series) -> float:
    S, n = C.weekly(x)
    return float(S.std(ddof=1) * np.sqrt(52))


# ============================================================================ build
def build() -> dict:
    t0 = time.time()
    pre, M, SIG = C.base()
    res = {"version": C.VERSION, "checks": {}}
    ck = res["checks"]
    o = official(pre, M, SIG)
    off, inst = o["net"], o["inst"]
    from ai_trader.research.v11u import common as VC

    st = VC.stats(off)
    x10 = off.loc[C.IS0:C.IS1]
    res["rb1"] = {"official_IS_sharpe_2005": st["IS"]["sharpe"], "stored": C.RB1_IS_SHARPE, "official_sha16": sha16(off),
                  "v11_IS2010_sharpe": float(x10.mean() / x10.std(ddof=1) * C.SQ), "v11_IS2010_vol": ann_vol(x10),
                  "panel_end": str(pre.dates[-1].date())}
    ck["rb1_v11u_is_0.566"] = abs(st["IS"]["sharpe"] - C.RB1_IS_SHARPE) < 0.0005
    ck["rb1_sha16_as_v11hrp"] = res["rb1"]["official_sha16"] == C.RB1_SHA16
    ck["rb1_v11_2010_0.379"] = abs(res["rb1"]["v11_IS2010_sharpe"] - C.RB1_V11_2010) < 0.0005
    ck["rb1_v11_vol_12.6"] = abs(res["rb1"]["v11_IS2010_vol"] - C.RB1_V11_VOL) < 0.0005
    hp = C.ROOT / "data" / "research" / "v11hrp" / "streams.parquet"
    if hp.is_file():
        ref = pd.read_parquet(hp)["v11"]
        j = pd.concat([off, ref], axis=1, join="inner")
        res["rb1"]["v11hrp_stream_max_abs_diff"] = float((j.iloc[:, 0] - j.iloc[:, 1]).abs().max())
        ck["rb1_v11hrp_stream_equal"] = res["rb1"]["v11hrp_stream_max_abs_diff"] < 1e-12 and len(j) == len(ref)
    sx = C.simulate_x(pre, M, SIG, keep_inst=True)
    res["rb1"]["copy_max_abs_diff"] = float((sx["net"] - off).abs().max())
    ck["engine_copy_equal"] = res["rb1"]["copy_max_abs_diff"] < 1e-12 and len(sx["net"]) == len(off)
    res["rb1"]["inst_sum_max_abs_diff"] = float((inst.sum(axis=1) - off).abs().max())
    ck["inst_sums_to_book"] = res["rb1"]["inst_sum_max_abs_diff"] < 1e-12
    idm0, _, uni = C.engine_idm(pre, M, SIG)
    ck["engine_idm_equal"] = bool(np.allclose(idm0, F.simulate(pre, M, SIGNAL=SIG)["idm"]))
    # ---------------------------------------------------------------- counts
    cnt = {}
    for c in (*C.CELLS, "PRE"):
        x = off[C.cell_mask(off.index, c)]
        S, n = C.weekly(x)
        cnt[c] = {"sessions": int(len(x)), "weeks": int(len(S)), "sessions_per_week": {str(k): int(v) for k, v in n.value_counts().sort_index().items()},
                  "mean_sessions_per_week": float(n.mean()), "blocks_10": int(len(S) // 2), "blocks_20": int(len(S) // 4)}
    res["counts"] = cnt
    live = pd.DataFrame(uni, index=pre.dates, columns=pre.names)
    res["live_nonna_IS"] = {nm: float(live.loc[C.IS0:C.IS1, nm].mean()) for nm in C.NONNA}
    res["live_markets_IS"] = {"min": int(live.loc[C.IS0:C.IS1].sum(axis=1).min()), "median": float(live.loc[C.IS0:C.IS1].sum(axis=1).median())}
    # ---------------------------------------------------------------- D-ASYNC-MAP (inputs: market returns; not an outcome)
    res["async_map"] = async_map(pre)
    # ---------------------------------------------------------------- IDMs and ex-ante variances (no returns)
    rows = C.week_end_rows(pre.dates)
    mats = C.weekly_mats(pre, uni, rows)
    wp = C.pairs_of(mats, pre.iu, pre.ju)
    hp_ = C.held_pairs(len(pre.dates), rows, wp, pre.corr)
    idm_w, _, _ = C.engine_idm(pre, M, SIG, corr_pairs=hp_)
    isr = C.cell_mask(pre.dates, "IS")
    ratio = idm_w[isr] / idm0[isr]
    res["idm"] = {"daily": {"q10": C.q(idm0[isr], 0.1), "q50": C.q(idm0[isr], 0.5), "q90": C.q(idm0[isr], 0.9)},
                  "weekly": {"q10": C.q(idm_w[isr], 0.1), "q50": C.q(idm_w[isr], 0.5), "q90": C.q(idm_w[isr], 0.9)},
                  "ratio_w_over_d": {"q10": C.q(ratio, 0.1), "q50": C.q(ratio, 0.5), "q90": C.q(ratio, 0.9)},
                  "cap_hits_daily": int((idm0[isr] >= F.E.IDM_CAP - 1e-12).sum()), "cap_hits_weekly": int((idm_w[isr] >= F.E.IDM_CAP - 1e-12).sum()),
                  "per_period_ratio_median": {p: C.q(idm_w[C.cell_mask(pre.dates, p)] / idm0[C.cell_mask(pre.dates, p)], 0.5) for p in C.PERIODS}}
    hd, hw = [], []
    K = len(pre.names)
    for i, t in enumerate(rows):
        if not (C.IS0 <= pre.dates[t] <= C.IS1):
            continue
        Rd = C.mat_from_pairs(K, pre.iu, pre.ju, pre.corr[t])
        Rw = np.where(np.isfinite(mats[i]), mats[i], Rd)
        hd.append(C.exante_var(pre, sx["N"], sx["nav"], int(t), Rd))
        hw.append(C.exante_var(pre, sx["N"], sx["nav"], int(t), C.psd(Rw)))
    hd, hw = np.array(hd), np.array(hw)
    rr = hw / hd
    res["h"] = {"n_IS_week_ends": int(len(hd)), "h_daily_ann_vol_q50": float(np.sqrt(np.nanmedian(hd) * 252)),
                "h_week_ann_vol_q50": float(np.sqrt(np.nanmedian(hw) * 252)),
                "ratio_w_over_d": {"q10": C.q(rr, 0.1), "q50": C.q(rr, 0.5), "q90": C.q(rr, 0.9)}}
    # weekly matrices: PSD clipping and condition numbers
    conds, clip = [], []
    for i, t in enumerate(rows[:: 20]):
        m = mats[i * 20]
        a = np.flatnonzero(np.isfinite(np.diag(m)))
        if len(a) < 2:
            continue
        ev = np.linalg.eigvalsh(m[np.ix_(a, a)])
        conds.append(float(ev.max() / max(ev.min(), 1e-12)))
        clip.append(float(ev.min()))
    res["weekly_mats"] = {"n": int(len(rows)), "cond_q50": C.q(conds, 0.5), "cond_max": float(max(conds)), "min_eig_q10": C.q(clip, 0.1)}
    # point in time: the weekly matrix at a mid row ignores returns after it
    from ai_trader.research.v11hrp import common as H

    tm = int(rows[len(rows) // 2])
    cols = np.flatnonzero(uni[tm])
    R1 = H.trailing_corr(pre, tm, cols, "weekly")
    keep = pre.ret[tm + 1:].copy()
    pre.ret[tm + 1:] = np.nan
    R2 = H.trailing_corr(pre, tm, cols, "weekly")
    pre.ret[tm + 1:] = keep
    ck["weekly_mats_point_in_time"] = bool(np.allclose(R1, R2, equal_nan=True))
    ck["held_pairs_lag_ok"] = bool(np.all(np.searchsorted(rows, np.arange(len(pre.dates)), side="right") - 1 <= np.arange(len(pre.dates))))
    # ---------------------------------------------------------------- 2005-09 lead-lag (pre-IS; power size)
    q_, u_ = sleeves(inst, pre.names)
    pm = C.cell_mask(q_.index, "PRE")
    qq, uu = q_[pm].to_numpy(), u_[pm].to_numpy()
    b = float(np.polyfit(uu[:-1], qq[1:], 1)[0])
    b_rev = float(np.polyfit(qq[:-1], uu[1:], 1)[0])
    res["pre_leadlag"] = {"b_nonna_on_lag_na": b, "b_na_on_lag_nonna": b_rev, "n": int(pm.sum()),
                          "var_q": float(qq.var()), "var_u": float(uu.var()), "corr0": float(np.corrcoef(qq, uu)[0, 1])}
    res["pre_vr"] = {f"q{5 * qw}": C.vr_series(off[C.cell_mask(off.index, 'PRE')], qw) for qw in QWS}
    res["elapsed_s"] = round(time.time() - t0)
    C.save("premise_build.json", res)
    np.savez_compressed(C.guard(C.OUT / "premise_idm.npz"), idm_d=idm0, idm_w=idm_w)
    C.log("build", res["checks"], res["elapsed_s"])
    C.log("rb1", res["rb1"])
    C.log("idm", res["idm"], res["h"])
    C.log("pre", res["pre_leadlag"], res["pre_vr"])
    return res


def zone(nm: str) -> str:
    return "Asia" if nm in C.ASIA else ("Europe" if nm in C.EUROPE else "NA")


def async_map(pre) -> dict:
    """Every pair of the official 46: correlation of W-FRI week sums minus correlation of daily returns, 2010-01 .. 2026-06
    (pairwise complete; the engine's roll-gap-cleaned daily returns)."""
    from ai_trader.research.v11u import common as VC

    names = VC.official_names(pre.names)
    col = [pre.names.index(n) for n in names]
    m = C.cell_mask(pre.dates, "IS")
    R = pd.DataFrame(pre.ret[m][:, col], index=pre.dates[m], columns=names)
    W = R.groupby(R.index.to_period("W-FRI")).sum(min_count=1)
    cd = R.corr(min_periods=250)
    cw = W.corr(min_periods=52)
    gap = cw - cd
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            rows.append({"a": a, "b": b, "za": zone(a), "zb": zone(b), "ca": pre.cls[pre.names.index(a)], "cb": pre.cls[pre.names.index(b)],
                         "daily": cd.loc[a, b], "weekly": cw.loc[a, b], "gap": gap.loc[a, b],
                         "proxy": (a in VC.PROXIES) or (b in VC.PROXIES)})
    df = pd.DataFrame(rows).dropna(subset=["gap"])
    df["zp"] = [" / ".join(sorted((x, y))) for x, y in zip(df.za, df.zb)]
    by_zone = df.groupby("zp").gap.agg(["median", "mean", "count"]).to_dict("index")
    eqs = df[(df.ca == "Equity") & (df.cb == "Equity")]
    eq_zone = eqs.groupby("zp").gap.agg(["median", "count"]).to_dict("index")
    cross = df[df.za != df.zb]
    by_cls = cross.assign(cp=[" / ".join(sorted((x, y))) for x, y in zip(cross.ca, cross.cb)]).groupby("cp").gap.agg(["median", "count"])
    by_cls = by_cls[by_cls["count"] >= 3].sort_values("median", ascending=False).head(12).to_dict("index")
    na_na = df[(df.za == "NA") & (df.zb == "NA")]
    prox = {"cross_zone_with_proxy": float(cross[cross.proxy].gap.median()), "cross_zone_futures_only": float(cross[~cross.proxy].gap.median()),
            "n_proxy": int(cross.proxy.sum()), "n_fut": int((~cross.proxy).sum())}
    per_mkt = {}
    for nm in C.NONNA:
        sub = df[((df.a == nm) & (df.zb == "NA")) | ((df.b == nm) & (df.za == "NA"))]
        per_mkt[nm] = {"median_gap_vs_NA": float(sub.gap.median()), "gap_vs_ES": float(gap.loc[nm, "ES"]) if "ES" in gap.columns else None}
    top = df.reindex(df.gap.abs().sort_values(ascending=False).index).head(20)[["a", "b", "daily", "weekly", "gap"]].to_dict("records")
    # clusters of the gap matrix (average linkage on Euclidean distance between markets' gap profiles)
    from scipy.cluster.hierarchy import fcluster, linkage

    G = gap.fillna(0.0).to_numpy().copy()
    np.fill_diagonal(G, 0.0)
    lab = fcluster(linkage(G, "average"), 4, criterion="maxclust")
    clusters = {int(k): [names[i] for i in np.flatnonzero(lab == k)] for k in np.unique(lab)}
    return {"n_pairs": int(len(df)), "by_zone": by_zone, "equity_by_zone": eq_zone, "cross_zone_by_class_top": by_cls,
            "na_na_median": float(na_na.gap.median()), "na_na_q05_q95": [C.q(na_na.gap, 0.05), C.q(na_na.gap, 0.95)],
            "proxies": prox, "per_nonna_market": per_mkt, "top20": top, "gap_clusters_k4": clusters}


# ============================================================================ family (ii): lag-destroyed worlds
def vr_all(x: pd.Series) -> dict:
    return {f"q{5 * qw}": C.vr_cells(x, qw) for qw in QWS}


def lag() -> dict:
    t0 = time.time()
    pre, M, SIG = C.base()
    ks = [pre.names.index(n) for n in C.NONNA]
    rng = np.random.default_rng(C.SEED + 11)
    out = {f"q{5 * qw}": [] for qw in QWS}
    own = []
    for w in range(N_LAG):
        p = C.rotate_pre(pre, C.draw_lags(pre, ks, rng))
        s = F.simulate(p, M, SIGNAL=F.signals(p, M))["net"]
        v = vr_all(s)
        for k in out:
            out[k].append([v[k][c] for c in C.CELLS])
        x = s[C.cell_mask(s.index, "IS")]
        own.append(C.q(C.boot_vr_centred(x, B_OWN, rng), 0.95))
        if w % 20 == 0:
            C.log("lag", w, round(time.time() - t0), [round(a, 3) for a in out["q5"][-1]])
    np.savez_compressed(C.guard(C.OUT / "premise_lag.npz"), **{k: np.array(v) for k, v in out.items()}, own_q95_IS=np.array(own))
    C.log("lag done", round(time.time() - t0))
    return {}


# ============================================================================ family (iii) and planted worlds
def aaft() -> dict:
    t0 = time.time()
    pre, M, SIG = C.base()
    o = official(pre, M, SIG)
    inst = o["inst"]
    idx = inst.index
    rng = np.random.default_rng(C.SEED + 23)
    nn = [c for c in inst.columns if c in C.NONNA]
    na = [c for c in inst.columns if c not in C.NONNA]
    masks = {c: C.cell_mask(idx, c) for c in C.CELLS}
    starts = {c: C.week_starts(idx[masks[c]]) for c in C.CELLS}

    def vr_rows(X, qw=1):
        return np.stack([C.vr_mat(X[:, masks[c]], starts[c], qw) for c in C.CELLS], axis=1)

    res = {f"q{5 * qw}": [] for qw in QWS}
    plant = {str(d): [] for d in ("b23",) + VR_SHIFTS}
    own, own_x = [], []
    b = C.load("premise_build.json")["pre_leadlag"]
    isx = masks["IS"]
    for lo in range(0, N_AAFT, 100):
        Bq = C.aaft_book(inst[nn], 100, rng)
        Bu = C.aaft_book(inst[na], 100, rng)
        X = Bq + Bu
        for qw in QWS:
            res[f"q{5 * qw}"].append(vr_rows(X, qw))
        if lo < N_PLANT:
            # (b) power: planted next-session term c * u_{t-1} on the AAFT worlds
            ul = np.zeros_like(Bu)
            ul[:, 1:] = Bu[:, :-1]
            vu = Bu[:, isx].var(axis=1).mean()
            vb = X[:, isx].var(axis=1).mean()
            for key in plant:
                c = (2.0 / 3.0) * b["b_nonna_on_lag_na"] if key == "b23" else float(key) * vb / (1.6 * vu)
                plant[key].append(vr_rows(X + c * ul))
            for r in range(20):
                own.append(C.q(C.boot_vr_centred(pd.Series(X[r, isx], index=idx[isx]), B_OWN, rng), 0.95))
                own_x.append(vr_rows(X[r:r + 1])[0])
        C.log("aaft", lo, round(time.time() - t0))
    # (a) planted no-lead-lag worlds: the two sleeves with the real contemporaneous covariance (IS), t(5), the book's EWM vol path
    q_, u_ = sleeves(inst, pre.names)
    Z = np.column_stack([q_.to_numpy(), u_.to_numpy()])
    S0 = np.cov(Z[isx].T)
    book = q_ + u_
    vol = book.ewm(span=64, min_periods=20).std().shift(1).bfill().to_numpy()
    sc = vol / np.nanmean(vol[isx])
    L = np.linalg.cholesky(S0)
    pa, pa_own = [], []
    for i in range(N_PLANT):
        e = rng.standard_t(5, size=(len(idx), 2)) / np.sqrt(5 / 3)
        Y = (e @ L.T) * sc[:, None]
        y = Y.sum(axis=1)
        pa.append(vr_rows(y[None, :])[0])
        if i < 200:
            pa_own.append(C.q(C.boot_vr_centred(pd.Series(y[isx], index=idx[isx]), B_OWN, rng), 0.95))
    np.savez_compressed(C.guard(C.OUT / "premise_aaft.npz"), **{k: np.concatenate(v) for k, v in res.items()},
                        **{f"plant_{k}": np.concatenate(v) for k, v in plant.items()}, own_q95_IS=np.array(own), own_x=np.array(own_x),
                        plant_a=np.array(pa), plant_a_own=np.array(pa_own))
    C.log("aaft done", round(time.time() - t0))
    return {}


# ============================================================================ OSA-V11-IDMWK families
def idm_inputs(pre, M, SIG):
    """Week-end rows, weekly matrices, h_daily, h_week and the 13-week realised-variance target per week end (targets use the
    official book's weekly returns; only the baseline h_daily and no-signal forecasts are scored in the premise)."""
    sx = C.simulate_x(pre, M, SIG)
    _, _, uni = C.engine_idm(pre, M, SIG)
    rows = C.week_end_rows(pre.dates)
    mats = C.weekly_mats(pre, uni, rows)
    off = sx["net"]
    # weekly returns on the union grid's W-FRI weeks (week i ends at rows[i])
    wk = pd.Series(0.0, index=pre.dates)
    wk.loc[off.index] = off.to_numpy()
    S = np.add.reduceat(wk.to_numpy(), np.r_[0, rows[:-1] + 1])
    n = np.diff(np.r_[-1, rows]).astype(float)
    nw = len(rows)
    rv = np.full(nw, np.nan)
    for i in range(nw - C.H_WEEKS):
        a, b = i + 1, i + 1 + C.H_WEEKS
        rv[i] = float((S[a:b] ** 2).sum() / n[a:b].sum())
    tgt_end = np.r_[pre.dates[rows[np.minimum(np.arange(nw) + C.H_WEEKS, nw - 1)]]]
    return sx, uni, rows, mats, rv, pd.DatetimeIndex(tgt_end)


def h_of(pre, sx, rows, mats_src, K, src_map=None, sel=None):
    """h at week ends from the weekly matrices (src_map: a shifted source week per row, PSD-clipped after the fill)."""
    out = np.full(len(rows), np.nan)
    n = len(rows)
    for i in (sel if sel is not None else range(n)):
        t = int(rows[i])
        Rd = C.mat_from_pairs(K, pre.iu, pre.ju, pre.corr[t])
        m = mats_src[src_map[i] if src_map is not None else i]
        Rw = np.where(np.isfinite(m), m, Rd)
        out[i] = C.exante_var(pre, sx["N"], sx["nav"], t, C.psd(Rw) if src_map is not None else Rw)
    return out


def pool_of(dates: pd.DatetimeIndex) -> np.ndarray:
    """Week ends from 2005 (the engine's trading span) used as the no-signal worlds' source pool."""
    return np.flatnonzero(dates >= C.PRE0)


def idm_cells(dates: pd.DatetimeIndex, tgt_end: pd.DatetimeIndex, panel_end: pd.Timestamp) -> dict:
    """Week-end forecast rows per cell: forecast date in the cell and its 13-week target inside the same segment (IS targets end
    by 2026-06-30; HO targets by the panel end)."""
    out = {}
    for c in C.CELLS:
        m = C.cell_mask(dates, c)
        lim = C.IS1 if c != "HO" else panel_end
        out[c] = m & (tgt_end <= lim)
    return out


def tcells(d: np.ndarray, cells: dict) -> dict:
    return {c: (C.nw_t(d[m]), float(np.nanmean(d[m]))) for c, m in cells.items()}


def idm() -> dict:
    t0 = time.time()
    pre, M, SIG = C.base()
    K = len(pre.names)
    sx, uni, rows, mats, rv, tgt_end = idm_inputs(pre, M, SIG)
    dates = pre.dates[rows]
    cells = idm_cells(dates, tgt_end, pre.dates[-1])
    use = np.flatnonzero((dates >= C.IS0) & np.isfinite(rv))
    hd = np.full(len(rows), np.nan)
    for i in use:
        t = int(rows[i])
        hd[i] = C.exante_var(pre, sx["N"], sx["nav"], t, C.mat_from_pairs(K, pre.iu, pre.ju, pre.corr[t]))
    hw = h_of(pre, sx, rows, mats, K, None, use)
    ld = np.log(hw / hd)
    eps_u = ld[use] - np.nanmean(ld[use])
    rng = np.random.default_rng(C.SEED + 31)
    nwk = len(rows)
    pool = pool_of(dates)
    Lq_d = C.qlike(hd, rv)
    fam = {"nosig_vs_daily": [], "eq_nosig": [], "eq_noise": []}
    prev = None
    for w in range(N_IDM):
        s = int(rng.integers(52, len(pool) - 52))
        hn = h_of(pre, sx, rows, mats, K, C.shift_map(nwk, pool, s), use)
        Ln = C.qlike(hn, rv)
        fam["nosig_vs_daily"].append(tcells(Lq_d - Ln, cells))
        if w % 2 == 1:
            fam["eq_nosig"].append(tcells(prev - Ln, cells))
        prev = Ln
        if w % 50 == 0:
            C.log("idm", w, round(time.time() - t0))
    for w in range(N_IDM // 2):
        s1, s2 = (int(x) for x in rng.integers(52, len(use) - 52, 2))
        h1, h2 = hd.copy(), hd.copy()
        h1[use] = hd[use] * np.exp(np.roll(eps_u, s1))
        h2[use] = hd[use] * np.exp(np.roll(eps_u, s2))
        fam["eq_noise"].append(tcells(C.qlike(h1, rv) - C.qlike(h2, rv), cells))
    arr = {}
    for k, v in fam.items():
        arr[f"{k}_t"] = np.array([[x[c][0] for c in C.CELLS] for x in v])
        arr[f"{k}_m"] = np.array([[x[c][1] for c in C.CELLS] for x in v])
    # scale of the loss difference for power: the HAC se of d in the equal-accuracy worlds
    arr["base_qlike_mean"] = np.array([float(np.nanmean(Lq_d[cells[c]])) for c in C.CELLS])
    arr["n_rows"] = np.array([int(cells[c].sum()) for c in C.CELLS])
    arr["eps_sd"] = np.array([float(np.nanstd(eps_u))])
    np.savez_compressed(C.guard(C.OUT / "premise_idmw.npz"), **arr)
    C.log("idm done", round(time.time() - t0), arr["n_rows"])
    return {}


# ============================================================================ OVL-V11-WKVT families
def refit(pre, M, SIG, idm_s, target, p1, iters=3):
    m = 1.0
    for _ in range(iters):
        s = C.simulate_x(pre, M, SIG, idm=idm_s, tau_mult=m)["net"]
        v = wk_vol(s[p1(s.index)])
        m *= target / v
    s = C.simulate_x(pre, M, SIG, idm=idm_s, tau_mult=m)["net"]
    return s, m


def d_cells_cvar(s: pd.Series, off: pd.Series) -> dict:
    j = pd.concat([s.rename("a"), off.rename("b")], axis=1).dropna()
    out = {}
    for c in C.CELLS:
        x = j[C.cell_mask(j.index, c)]
        Sa, _ = C.weekly(x.a)
        Sb, _ = C.weekly(x.b)
        out[c] = C.cvar5_loss(Sb.to_numpy()) - C.cvar5_loss(Sa.to_numpy())
    return out


def wkvt() -> dict:
    t0 = time.time()
    pre, M, SIG = C.base()
    off = F.simulate(pre, M, SIGNAL=SIG)["net"]

    def p1(ix):
        return C.cell_mask(ix, "P1")

    target = wk_vol(off[p1(off.index)])
    f = np.load(C.OUT / "premise_idm.npz")
    idm_d, idm_w = f["idm_d"], f["idm_w"]
    _, _, uni = C.engine_idm(pre, M, SIG)
    rows = C.week_end_rows(pre.dates)
    mats = C.weekly_mats(pre, uni, rows)
    wp = C.pairs_of(mats, pre.iu, pre.ju)
    T = len(pre.dates)
    rng = np.random.default_rng(C.SEED + 41)
    ld = np.log(idm_w / idm_d)
    okr = np.flatnonzero(np.isfinite(ld) & (pre.dates >= C.PRE0))
    eps_u = ld[okr] - np.mean(ld[okr])
    pool = pool_of(pre.dates[rows])
    fam = {"nosig": [], "noise": []}
    taus = {"nosig": [], "noise": []}
    keep = []
    for w in range(N_WK):
        s = int(rng.integers(52, len(pool) - 52))
        hp_ = C.held_pairs(T, rows, wp, pre.corr, src_map=C.shift_map(len(rows), pool, s))
        idm_s, _, _ = C.engine_idm(pre, M, SIG, corr_pairs=hp_)
        st, m = refit(pre, M, SIG, idm_s, target, p1)
        dc = d_cells_cvar(st, off)
        fam["nosig"].append([dc[c] for c in C.CELLS])
        taus["nosig"].append(m)
        if w < 10:
            keep.append(st)
        sh = int(rng.integers(252, len(okr) - 252))
        idm_n = idm_d.copy()
        idm_n[okr] = np.minimum(F.E.IDM_CAP, idm_d[okr] * np.exp(np.roll(eps_u, sh)))
        st, m = refit(pre, M, SIG, idm_n, target, p1)
        dc = d_cells_cvar(st, off)
        fam["noise"].append([dc[c] for c in C.CELLS])
        taus["noise"].append(m)
        if w % 10 == 0:
            C.log("wkvt", w, round(time.time() - t0), [round(x, 4) for x in fam["nosig"][-1]])
    # the bootstrap family's expected size on placebo pairs
    from . import run as RN

    bq = {c: {"q05": [], "q95": []} for c in C.CELLS}
    for i, st in enumerate(keep):
        bf = RN.boot_family(st, off, seed=C.SEED + 500 + i, B=500)
        for c in C.CELLS:
            v = np.r_[bf[c], -bf[c]]
            bq[c]["q05"].append(C.q(v, 0.05))
            bq[c]["q95"].append(C.q(v, 0.95))
    np.savez_compressed(C.guard(C.OUT / "premise_wkvt.npz"), nosig=np.array(fam["nosig"]), noise=np.array(fam["noise"]),
                        tau_nosig=np.array(taus["nosig"]), tau_noise=np.array(taus["noise"]),
                        **{f"boot_q05_{c}": np.array(bq[c]["q05"]) for c in C.CELLS}, **{f"boot_q95_{c}": np.array(bq[c]["q95"]) for c in C.CELLS},
                        target_p1_wkvol=np.array([target]))
    C.log("wkvt done", round(time.time() - t0))
    return {}


def feed() -> dict:
    """The later read's feed: the trendsr.forward producer's merged cache builds in the engine (46 markets) and its last session."""
    from ai_trader.research.v11hrp import later as LT

    pre, M = LT.setup_forward()
    out = {"n_markets": len(pre.names), "panel_end": str(pre.dates[-1].date()),
           "nonna_present": all(n in pre.names for n in C.NONNA),
           "ok": len(pre.names) == 46 and pre.dates[-1] >= pd.Timestamp("2026-12-28") and all(n in pre.names for n in C.NONNA)}
    C.save("premise_feed.json", out)
    C.log("feed", out)
    return out


# ============================================================================ assemble: lines, PS-1(d), power, IP-1
def lines_of(fams: dict, ci: int) -> dict:
    lo = min(C.q(v[:, ci], 0.05) for v in fams.values())
    hi = max(C.q(v[:, ci], 0.95) for v in fams.values())
    return {"lo": lo, "hi": hi, "per_family": {k: {"q05": C.q(v[:, ci], 0.05), "q50": C.q(v[:, ci], 0.5), "q95": C.q(v[:, ci], 0.95)} for k, v in fams.items()}}


def assemble() -> dict:
    b = C.load("premise_build.json")
    ix = {c: i for i, c in enumerate(C.CELLS)}
    # ------------------------------------------------ AUD-V11-VOLCAL
    lg = np.load(C.OUT / "premise_lag.npz")
    af = np.load(C.OUT / "premise_aaft.npz")
    vr = {}
    for qk in ("q5", "q10", "q20"):
        fams = {"lag": lg[qk], "aaft": af[qk]}
        if qk == "q5":
            fams["planted_a"] = af["plant_a"]          # fix before registration: family (iv), see the held-out checks
        vr[qk] = {c: lines_of(fams, ix[c]) for c in C.CELLS}
    L5 = vr["q5"]
    own_lag, own_aaft = lg["own_q95_IS"], af["own_q95_IS"]
    boot_exp = float(np.median(np.r_[own_lag, own_aaft]))

    def fires(X, hi_is, own=None):
        hi = np.maximum(hi_is, own) if own is not None else hi_is
        return (X[:, 0] > 1) & (X[:, 0] > hi) & np.all(X[:, 1:4] > 1, axis=1)

    hi_fixed = L5["IS"]["hi"]
    lag_q95, aaft_q95 = L5["IS"]["per_family"]["lag"]["q95"], L5["IS"]["per_family"]["aaft"]["q95"]
    X_lag, X_aaft, X_pa, X_ao = lg["q5"], af["q5"], af["plant_a"], af["own_x"]
    ps = {"registered_on_lag_worlds(aaft+own boot lines)": float(fires(X_lag, aaft_q95, own_lag).mean()),
          "registered_on_aaft_worlds(lag+own boot lines)": float(fires(X_ao, lag_q95, own_aaft).mean()),
          "registered_on_planted_a(all lines)": float(fires(X_pa[: len(af['plant_a_own'])], hi_fixed, af["plant_a_own"]).mean()),
          "bootstrap_alone_on_lag_worlds": float(((X_lag[:, 0] > own_lag) & (X_lag[:, 0] > 1)).mean()),
          "bootstrap_alone_on_aaft_worlds": float(((X_ao[:, 0] > own_aaft) & (X_ao[:, 0] > 1)).mean()),
          "bootstrap_alone_on_planted_a": float(((X_pa[: len(af['plant_a_own']), 0] > af["plant_a_own"]) & (X_pa[: len(af['plant_a_own']), 0] > 1)).mean()),
          "bare_vr_gt_1_on_lag_worlds": float((X_lag[:, 0] > 1).mean()),
          "bare_vr_gt_1_on_aaft_worlds": float((X_aaft[:, 0] > 1).mean()),
          "aaft_line_alone_on_lag_worlds": float((X_lag[:, 0] > aaft_q95).mean()),
          "lag_line_alone_on_aaft_worlds": float((X_aaft[:, 0] > lag_q95).mean()),
          "planted_a_vr_IS_median": float(np.median(X_pa[:, 0]))}
    # held-out checks of the registered rule (widest of lag, AAFT, planted-a and the world's own bootstrap): the checked family's
    # own q95 comes from worlds disjoint from the evaluated ones
    na_own = len(af["plant_a_own"])
    aaft_own_rows = np.r_[[lo + r for lo in range(0, N_PLANT, 100) for r in range(20)]]
    aaft_rest = np.setdiff1d(np.arange(len(X_aaft)), aaft_own_rows)
    q95 = lambda a: C.q(a, 0.95)  # noqa: E731
    pa_q, lag_q, aa_q = q95(X_pa[:, 0]), q95(X_lag[:, 0]), q95(X_aaft[:, 0])
    ho = {"lag_worlds": float(fires(X_lag[100:], max(aa_q, pa_q, q95(X_lag[:100, 0])), own_lag[100:]).mean()),
          "aaft_worlds": float(fires(X_ao, max(lag_q, pa_q, q95(X_aaft[aaft_rest, 0])), own_aaft).mean()),
          "planted_a_worlds": float(fires(X_pa[:na_own], max(lag_q, aa_q, q95(X_pa[na_own:, 0])), af["plant_a_own"]).mean())}
    ps.update({f"registered_heldout_{k}": v for k, v in ho.items()})
    ps.pop("registered_on_planted_a(all lines)")
    ps["rule_without_planted_a_on_planted_a"] = float(fires(X_pa[:na_own], max(lag_q, aa_q), af["plant_a_own"]).mean())
    ps["lag_and_aaft_lines_only"] = {"lag_worlds": ps.pop("registered_on_lag_worlds(aaft+own boot lines)"),
                                     "aaft_worlds": ps.pop("registered_on_aaft_worlds(lag+own boot lines)")}
    pw = {}
    for key in ("b23",) + tuple(str(d) for d in VR_SHIFTS):
        P = af[f"plant_{key}"]
        own = np.full(len(P), boot_exp)
        f_ = fires(P, hi_fixed, own)
        pw[key] = {"IS": float(f_.mean()), "IS_haircut": C.HAIRCUT * float(f_.mean()), "vr_IS_median": float(np.median(P[:, 0])),
                   "HO": float((P[:, 4] > L5["HO"]["hi"]).mean())}
    vr_res = {"lines": vr, "boot_expected_q95_IS": boot_exp, "ps1d": ps, "power": pw,
              "centres": {"lag": {c: float(np.median(lg["q5"][:, ix[c]])) for c in C.CELLS}, "aaft": {c: float(np.median(af["q5"][:, ix[c]])) for c in C.CELLS}},
              "ip1": {"HO_power_b23": pw["b23"]["HO"], "HO_power_0.10": pw["0.1"]["HO"], "later_read": max(pw["b23"]["HO"], pw["0.1"]["HO"]) < 0.5}}
    # ------------------------------------------------ OSA-V11-IDMWK
    iw = np.load(C.OUT / "premise_idmw.npz")
    tf = {k: iw[f"{k}_t"] for k in ("nosig_vs_daily", "eq_nosig", "eq_noise")}
    idm_lines = {c: lines_of(tf, ix[c]) for c in C.CELLS}
    mf = {k: iw[f"{k}_m"] for k in tf}

    def fires_t(T_, M_, hi, ):
        return (T_[:, 0] > hi) & np.all(M_[:, 1:4] > 0, axis=1)

    ps_i = {}
    for k in tf:
        others = {j: v for j, v in tf.items() if j != k}
        hi_o = max(C.q(v[:, 0], 0.95) for v in others.values())
        h = len(tf[k]) // 2
        hi_ho = max(hi_o, C.q(tf[k][:h, 0], 0.95))
        ps_i[k] = {"registered_heldout": float(fires_t(tf[k][h:], mf[k][h:], hi_ho).mean()),
                   "leave_family_out": float(fires_t(tf[k], mf[k], hi_o).mean()),
                   "bare_dm_t_gt_1.645": float((tf[k][:, 0] > 1.645).mean()), "bare_dm_two_sided_1.96": float((np.abs(tf[k][:, 0]) > 1.96).mean())}
    # power: a planted mean QLIKE gain delta (fraction of the baseline's mean loss) added to equal-accuracy pair worlds
    eqT = np.vstack([tf["eq_nosig"], tf["eq_noise"]])
    eqM = np.vstack([mf["eq_nosig"], mf["eq_noise"]])
    with np.errstate(invalid="ignore", divide="ignore"):
        se = np.abs(eqM / eqT)
    base = iw["base_qlike_mean"]
    pw_i = {}
    for frac in (0.01, 0.02, 0.05, 0.10):
        dl = frac * base
        Tp = eqT + dl[None, :] / se
        Mp = eqM + dl[None, :]
        f_ = (Tp[:, 0] > idm_lines["IS"]["hi"]) & np.all(Mp[:, 1:4] > 0, axis=1)
        pw_i[str(frac)] = {"IS": float(np.nanmean(f_)), "IS_haircut": C.HAIRCUT * float(np.nanmean(f_)),
                           "HO": float(np.nanmean(Tp[:, 4] > idm_lines["HO"]["hi"]))}
    idm_res = {"lines": idm_lines, "ps1d": ps_i, "power": pw_i, "n_rows": dict(zip(C.CELLS, iw["n_rows"].tolist())),
               "base_qlike_mean": dict(zip(C.CELLS, base.tolist())), "eps_sd": float(iw["eps_sd"][0]),
               "nosig_vs_daily_t_median": {c: float(np.median(tf["nosig_vs_daily"][:, ix[c]])) for c in C.CELLS}}
    # ------------------------------------------------ OVL-V11-WKVT
    wv = np.load(C.OUT / "premise_wkvt.npz")
    A = {"nosig": wv["nosig"], "noise": wv["noise"]}
    med = {k: np.median(v, axis=0) for k, v in A.items()}
    fams = {}
    for k, v in A.items():
        fams[f"{k}_raw"] = v
        fams[f"{k}_c"] = v - med[k]
    wk_lines = {c: lines_of(fams, ix[c]) for c in C.CELLS}
    bsz = {c: {"q05_median": float(np.median(wv[f"boot_q05_{c}"])), "q95_median": float(np.median(wv[f"boot_q95_{c}"]))} for c in C.CELLS}
    exp_l = {c: {"lo": min(wk_lines[c]["lo"], bsz[c]["q05_median"]), "hi": max(wk_lines[c]["hi"], bsz[c]["q95_median"])} for c in C.CELLS}
    ps_w = {}
    for k in A:
        o = "noise" if k == "nosig" else "nosig"
        X = A[k] - med[k]
        own = {f"{o}_raw": A[o], f"{o}_c": A[o] - med[o]}
        hi_o = max(max(C.q(v[:, 0], 0.95) for v in own.values()), bsz["IS"]["q95_median"])
        ps_w[k] = {"registered_other_family_plus_boot": float(((X[:, 0] > 0) & (X[:, 0] > hi_o)).mean()),
                   "boot_alone": float((X[:, 0] > bsz["IS"]["q95_median"]).mean()),
                   "raw_positive": float((A[k][:, 0] > 0).mean())}
    Xall = np.vstack([A["nosig"] - med["nosig"], A["noise"] - med["noise"]])
    pw_w = {}
    for dlt in (0.001, 0.002, 0.004, 0.006):
        se_is = max(bsz["IS"]["q95_median"], -bsz["IS"]["q05_median"]) / 1.645
        z = np.random.default_rng(C.SEED + 7).standard_normal(20000)
        p_pl = float(np.mean(dlt + Xall[:, 0] > exp_l["IS"]["hi"]))
        p_bt = float(np.mean(dlt + z * se_is > exp_l["IS"]["hi"]))
        se_ho = max(bsz["HO"]["q95_median"], -bsz["HO"]["q05_median"]) / 1.645
        pw_w[str(dlt)] = {"IS_placebo": p_pl, "IS_boot_normal": p_bt, "IS": min(p_pl, p_bt), "IS_haircut": C.HAIRCUT * min(p_pl, p_bt),
                          "HO": min(float(np.mean(dlt + Xall[:, 4] > exp_l["HO"]["hi"])), float(np.mean(dlt + z * se_ho > exp_l["HO"]["hi"])))}
    wk_res = {"placebo_lines": {c: {"lo": wk_lines[c]["lo"], "hi": wk_lines[c]["hi"], "per_family": wk_lines[c]["per_family"]} for c in C.CELLS},
              "boot_size": bsz, "expected_lines": exp_l, "ps1d": ps_w, "power": pw_w,
              "raw_median": {k: dict(zip(C.CELLS, v.tolist())) for k, v in med.items()},
              "tau_mult": {k: {"q05": C.q(wv[f"tau_{k}"], 0.05), "q50": C.q(wv[f"tau_{k}"], 0.5), "q95": C.q(wv[f"tau_{k}"], 0.95)} for k in A},
              "target_p1_wkvol": float(wv["target_p1_wkvol"][0])}
    # ------------------------------------------------ checks and registered numbers
    checks = dict(b["checks"])
    checks["vr_null_families_sized"] = bool(len(lg["q5"]) >= N_LAG and len(af["q5"]) >= N_AAFT and np.isfinite(lg["q5"]).all() and np.isfinite(af["q5"]).all())
    checks["vr_registered_rule_false_rate_le_5pct"] = all(v <= 0.05 for k, v in ps.items() if k.startswith("registered"))
    checks["idm_families_sized"] = bool(all(np.isfinite(v[:, 0]).mean() > 0.95 for v in tf.values()))
    checks["idm_registered_rule_false_rate_le_5pct"] = all(v["registered_heldout"] <= 0.05 for v in ps_i.values())
    checks["wkvt_families_sized"] = bool(all(np.isfinite(v).all() and len(v) >= N_WK for v in A.values()))
    checks["wkvt_registered_rule_false_rate_le_5pct"] = all(v["registered_other_family_plus_boot"] <= 0.05 for v in ps_w.values())
    fc = C.load("premise_feed.json") if (C.OUT / "premise_feed.json").is_file() else {"ok": False}
    checks["later_feed_builds"] = bool(fc["ok"])
    out = {"version": C.VERSION, "checks": checks, "n_checks": len(checks), "n_pass": int(sum(bool(v) for v in checks.values())),
           "all_pass": all(bool(v) for v in checks.values()), "build": b, "volcal": vr_res, "idmwk": idm_res, "wkvt": wk_res, "feed": fc,
           "registered": {"official_sha16": b["rb1"]["official_sha16"],
                          "vr_lines_q5": {c: {"lo": L5[c]["lo"], "hi": L5[c]["hi"]} for c in C.CELLS},
                          "idm_lines": {c: {"lo": idm_lines[c]["lo"], "hi": idm_lines[c]["hi"]} for c in C.CELLS},
                          "wkvt_placebo_lines": {c: {"lo": wk_lines[c]["lo"], "hi": wk_lines[c]["hi"]} for c in C.CELLS},
                          "wkvt_target_p1_wkvol": wk_res["target_p1_wkvol"]}}
    C.save("premise.json", out)
    C.log("vr lines", {c: (round(L5[c]["lo"], 3), round(L5[c]["hi"], 3)) for c in C.CELLS})
    C.log("vr ps1d", ps)
    C.log("vr power", pw)
    C.log("idm lines", {c: (round(idm_lines[c]["lo"], 2), round(idm_lines[c]["hi"], 2)) for c in C.CELLS}, ps_i, pw_i)
    C.log("wkvt lines", {c: (round(exp_l[c]["lo"], 4), round(exp_l[c]["hi"], 4)) for c in C.CELLS}, ps_w, pw_w)
    C.log("checks", checks, out["all_pass"])
    return out


STEPS = {"build": build, "lag": lag, "aaft": aaft, "idm": idm, "wkvt": wkvt, "feed": feed, "assemble": assemble}

if __name__ == "__main__":
    for step in sys.argv[1:]:
        C.log("step", step)
        STEPS[step]()
