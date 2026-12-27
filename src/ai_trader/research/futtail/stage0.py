"""FUTTAIL Stage 0 (block FUTTAIL, registered 11dea6d): reproductions (D-FUTTAIL-0), the anatomy of the V11 sleeve's and
Book v1c's worst weeks (D-1 .. D-4), the univariate ex-ante AUCs (D-5), the Stage 1 gate (D-G) and the walk-forward
models (H-FUTTAIL-P1 / P2).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1400 --slots light --threads 1 --name futtail_s0 -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.futtail.stage0      # -> data/research/futtail/stage0.json (+ parquet)
"""

from __future__ import annotations

import json
import math
import time
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ai_trader.research.futtail import common as C
from ai_trader.research.futtail import engine as EN

TRIGGERS = {"S1": "ccr", "S2": "xcc", "S3": "kcr"}
AGE_BUCKETS = (("lt20", 0, 20), ("20_59", 20, 60), ("ge60", 60, 10**9))


def _f(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else x


# ====================================================================== build
def build():
    t0 = time.time()
    pre, meta, cls = C.setup()
    off = EN.simulate(pre)
    print("official run", round(time.time() - t0), flush=True)
    G = C.Groups(pre, cls)
    ds = C.daily_structure(pre, off, G)
    age, inprof = C.age_profit(off, pre.dates)
    print("structure", round(time.time() - t0), flush=True)
    return pre, meta, cls, off, G, ds, age, inprof


def weekly_features(pre, off, ds: pd.DataFrame, age, inprof, mondays: pd.DatetimeIndex) -> pd.DataFrame:
    ts = C.week_state_index(pre.dates, mondays)
    u = C.risk_units(pre, off)
    a = np.abs(u)
    sa = a.sum(axis=1)
    sig = np.where(np.isfinite(off["SIGNAL"]), np.abs(off["SIGNAL"]), 0.0)
    net = off["net"].reindex(pre.dates).fillna(0.0)
    r20 = net.rolling(20, min_periods=20).sum().to_numpy()
    eq = (1 + net).cumprod()
    dd = (eq / eq.cummax() - 1).to_numpy()
    out = pd.DataFrame(index=mondays)
    for c in ("gross", "exvol", "pcr", "ccr", "kcr", "xcc", "hhi", "topcls"):
        out[c] = ds[c].to_numpy()[ts]
    with np.errstate(invalid="ignore", divide="ignore"):
        out["mature"] = ((a * (age >= 60)).sum(axis=1) / sa)[ts]
        out["sigext"] = ((a * sig).sum(axis=1) / sa)[ts]
        out["inprofit"] = ((a * inprof).sum(axis=1) / sa)[ts]
    out["r4w"] = r20[ts]
    out["dd"] = dd[ts]
    vix, d2 = C.fred("VIXCLS"), C.fred("DGS2")
    out["vix"] = C.fred_asof(vix, mondays)
    out["dvix"] = out["vix"] - C.fred_asof(vix, mondays - pd.Timedelta(days=7))
    out["d2y"] = np.abs(C.fred_asof(d2, mondays) - C.fred_asof(d2, mondays - pd.Timedelta(days=28)))
    out.loc[ts < 0, :] = np.nan
    out["t_state"] = ts
    return out


def event_counts(mondays: pd.DatetimeIndex) -> pd.DataFrame:
    e = pd.read_parquet(C.ROOT / "data" / "research" / "news" / "events" / "events.parquet")
    e = e[e["kind"].isin(["fomc", "cpi", "nfp"])].copy()
    e["s"] = e["scheduled_ts"].dt.tz_convert("UTC").dt.tz_localize(None)
    e["k"] = e["schedule_known_ts"].dt.tz_convert("UTC").dt.tz_localize(None)
    out = pd.DataFrame(index=mondays, columns=["n_event", "n_fomc"], dtype=float)
    for m in mondays:
        w = e[(e["s"] >= m) & (e["s"] < m + pd.Timedelta(days=7)) & (e["k"] <= m)]
        out.loc[m, "n_event"] = len(w)
        out.loc[m, "n_fomc"] = int((w["kind"] == "fomc").sum())
    return out


def weekly_market(inst: pd.DataFrame, mondays: pd.DatetimeIndex) -> pd.DataFrame:
    ws = C.week_start(inst.index)
    X = inst.groupby(ws).sum()
    return X.reindex(mondays).fillna(0.0)


# ====================================================================== anatomy helpers
def class_table(X: pd.DataFrame, cls: np.ndarray, bad: pd.Series, risk_share: pd.DataFrame, allw: pd.DataFrame) -> dict:
    cu = sorted(set(cls))
    Xc = pd.DataFrame({c: X.loc[:, cls == c].sum(axis=1) for c in cu})
    Xb = Xc[bad]
    tot = float(Xb.sum().sum())
    alltot = float(allw.sum().sum())
    allc = pd.DataFrame({c: allw.loc[:, cls == c].sum(axis=1) for c in cu})
    rows = {}
    for c in cu:
        rows[c] = {"bad_loss": float(Xb[c].sum()), "share_of_bad_loss": float(Xb[c].sum() / tot) if tot else None,
                   "risk_share_at_start_bad": float(risk_share.loc[bad[bad].index, c].mean()),
                   "risk_share_at_start_all": float(risk_share.loc[allw.index, c].mean()),
                   "share_of_all_pnl": float(allc[c].sum() / alltot) if alltot else None,
                   "weeks_losing_share": float((Xb[c] < 0).mean())}
    mk = X[bad].sum().sort_values()
    ncls = (Xb < 0).sum(axis=1)
    hh = []
    for _, r in X[bad].iterrows():
        l = -r[r < 0]
        if l.sum() > 0:
            hh.append(float(((l / l.sum()) ** 2).sum()))
    return {"n_bad": int(bad.sum()), "total_bad_loss": tot, "by_class": rows,
            "top10_markets": {k: float(v) for k, v in mk.head(10).items()},
            "n_classes_losing_mean": float(ncls.mean()) if len(ncls) else None, "loss_hhi_mean": float(np.mean(hh)) if hh else None}


def typology(X: pd.DataFrame, weeks: pd.DatetimeIndex, ts: np.ndarray, N: np.ndarray, age: np.ndarray, inprof: np.ndarray, cls: np.ndarray) -> pd.DataFrame:
    rows = []
    cu = sorted(set(cls))
    for m, t in zip(weeks, ts):
        x = X.loc[m].to_numpy()
        lose = x < 0
        L = float(-x[lose].sum())
        if L <= 0 or t < 0:
            rows.append({"week": m, "L": L})
            continue
        sgn = np.sign(N[t])
        ag = np.where(sgn != 0, age[t], 0.0)
        ip = inprof[t] & (sgn != 0)
        lw = np.where(lose, -x, 0.0)
        r = {"week": m, "L": L, "long": float(lw[sgn > 0].sum() / L), "short": float(lw[sgn < 0].sum() / L), "flat_start": float(lw[sgn == 0].sum() / L),
             "inprofit": float(lw[ip].sum() / L)}
        for nm, lo, hi in AGE_BUCKETS:
            r[f"age_{nm}"] = float(lw[(ag >= lo) & (ag < hi)].sum() / L)
        r["rev_share"] = float(lw[(ag >= 60) & ip].sum() / L)
        r["whip_share"] = float(lw[ag < 20].sum() / L)
        ccl = {c: float(lw[cls == c].sum() / L) for c in cu}
        r["n_classes_ge15"] = int(sum(v >= 0.15 for v in ccl.values()))
        for c in cu:
            for dname, dm in (("L", sgn > 0), ("S", sgn < 0)):
                r[f"{c}_{dname}"] = float(lw[(cls == c) & dm].sum() / L)
        nz = x[x != 0]
        r["A"] = float(-nz.sum() / math.sqrt((nz ** 2).sum())) if len(nz) else np.nan
        r["type"] = "REVERSAL" if r["rev_share"] >= 0.5 else ("WHIPSAW" if r["whip_share"] >= 0.5 else "MIXED")
        r["BROAD"] = bool(r["n_classes_ge15"] >= 3)
        rows.append(r)
    return pd.DataFrame(rows).set_index("week")


def typ_summary(T: pd.DataFrame) -> dict:
    T = T.dropna(subset=["rev_share"]) if "rev_share" in T else T
    if T.empty:
        return {"n": 0}
    w = T["L"] / T["L"].sum()
    cols = ["long", "short", "flat_start", "inprofit", "age_lt20", "age_20_59", "age_ge60", "rev_share", "whip_share"]
    cd = [c for c in T.columns if c.endswith("_L") or c.endswith("_S")]
    return {"n": int(len(T)), "loss_weighted": {c: float((T[c] * w).sum()) for c in cols},
            "class_direction_loss_weighted": {c: float((T[c] * w).sum()) for c in cd if float((T[c] * w).sum()) >= 0.02},
            "type_counts": {k: int(v) for k, v in T["type"].value_counts().items()}, "broad_share": float(T["BROAD"].mean()),
            "A_median": float(T["A"].median()), "n_classes_ge15_mean": float(T["n_classes_ge15"].mean())}


def mw(a, b) -> float | None:
    from scipy.stats import mannwhitneyu

    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return None
    return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)


def fisher(flag: np.ndarray, bad: np.ndarray) -> dict:
    from scipy.stats import fisher_exact

    flag, bad = np.asarray(flag, bool), np.asarray(bad, bool)
    tab = [[int((flag & bad).sum()), int((flag & ~bad).sum())], [int((~flag & bad).sum()), int((~flag & ~bad).sum())]]
    orr, p = fisher_exact(tab)
    return {"table": tab, "p_bad_given_flag": tab[0][0] / max(1, tab[0][0] + tab[0][1]), "p_bad_given_noflag": tab[1][0] / max(1, tab[1][0] + tab[1][1]),
            "odds_ratio": float(orr), "p_two_sided": float(p)}


# ====================================================================== walk-forward model
def wf_model(F: pd.DataFrame, v: pd.Series, seg: pd.Series, years=range(2010, 2027)) -> tuple[pd.Series, dict, object]:
    """Walk-forward L2 logistic on FEATURES (annual refits, one-week embargo, training label = own bottom 10 %). Returns OOS
    scores for IS weeks of the test years, per-year fitted coefs, and the all-IS model (with its imputation / scaling)."""
    from sklearn.linear_model import LogisticRegression

    feats = list(C.FEATURES)
    X = F[feats]
    is_ = seg == "IS"
    scores = pd.Series(np.nan, index=F.index)
    coefs = {}

    def fit(tr_idx):
        Xt = X.loc[tr_idx]
        med = Xt.median()
        Xt = Xt.fillna(med)
        mu, sd = Xt.mean(), Xt.std(ddof=0).replace(0, 1.0)
        y = (v.loc[tr_idx] <= v.loc[tr_idx].quantile(0.10)).astype(int)
        mdl = LogisticRegression(C=0.1, max_iter=2000).fit(((Xt - mu) / sd).to_numpy(), y.to_numpy())
        return mdl, med, mu, sd

    def score(mdl, med, mu, sd, idx):
        return mdl.decision_function(((X.loc[idx].fillna(med) - mu) / sd).to_numpy())

    for y in years:
        jan = pd.Timestamp(f"{y}-01-01")
        tr = F.index[is_ & (F.index + pd.Timedelta(days=6) < jan - pd.Timedelta(days=7))]
        te = F.index[is_ & (F.index.year == y)]
        if len(tr) < 100 or len(te) == 0:
            continue
        mdl, med, mu, sd = fit(tr)
        scores.loc[te] = score(mdl, med, mu, sd, te)
        coefs[str(y)] = dict(zip(feats, map(float, mdl.coef_[0])))
    allm = fit(F.index[is_])
    return scores, coefs, (allm, score, fit)


# ====================================================================== run
def run() -> dict:
    t0 = time.time()
    C.OUT.mkdir(parents=True, exist_ok=True)
    pre, meta, cls, off, G, ds, age, inprof = build()
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "block": "FUTTAIL 11dea6d", "names": pre.names, "classes": dict(zip(pre.names, cls.tolist()))}
    # ------------------------------------------------------------------ D-FUTTAIL-0
    from ai_trader.research.sqzh import common as SQ
    from ai_trader.research.v11u import fastv11 as F
    from ai_trader.research.volmon import sizing as Z

    ref = C.official_ref()
    j = pd.concat([off["net"], ref], axis=1, join="inner")
    fv = F.run(pre, np.ones((len(pre.dates), len(pre.names)), np.int32))
    jf = pd.concat([off["net"], fv["net"]], axis=1, join="inner")
    inst_sum = float((off["inst"].sum(axis=1) - off["net"]).abs().max())
    W, V, meta_b, comp, rc = C.load_book()
    bk_off = C.book_with_fut(W, V, off["net"])
    rb = float((bk_off["v1c"] - comp["v1c"]).abs().loc[C.B_IS0:C.B_HO1].max())
    sq_is, sq_ho = comp["v1c"].loc[SQ.IS0:SQ.CUT - pd.Timedelta(days=1)].to_numpy(), comp["v1c"].loc[SQ.CUT:SQ.END].to_numpy()
    wsq, thr_sq = SQ.bad_weeks(comp["v1c"])
    wk_c = SQ.weekly(comp[["contrib_CRYPTO", "contrib_FUT"]].loc[SQ.IS0:SQ.END])
    wsq = wsq.join(wk_c)
    sq = {}
    for s in ("IS", "HO"):
        b = wsq[(wsq["seg"] == s) & wsq["bad"]]
        sq[s] = {"bad_weeks": int(len(b)), "fut_share": float(b["contrib_FUT"].sum() / b["v1c"].sum()), "fut_led": int((b["contrib_FUT"] < b["contrib_CRYPTO"]).sum())}
    # book-market contributions
    rawF = C.to_calendar(off["net"], W.index)
    f_d = (comp["contrib_FUT"] / rawF.where(rawF != 0)).fillna(0.0)
    inst_cal = off["inst"].reindex(W.index).fillna(0.0)
    bmk = inst_cal.mul(f_d, axis=0)
    rbm = float((bmk.sum(axis=1) - comp["contrib_FUT"]).abs().loc[C.B_IS0:C.B_HO1].max())
    res["D-FUTTAIL-0"] = {"a_v11_vs_trendsr": {"n": len(j), "n_ref": len(ref), "max_abs_diff": float((j.iloc[:, 0] - j.iloc[:, 1]).abs().max())},
                          "a_v11_IS_sharpe": C.sharpe(off["net"].loc[C.S_IS0:C.S_IS1]), "a_v11_HO_sharpe": C.sharpe(off["net"].loc[C.S_HO0:C.S_HO1]),
                          "e_engine_vs_fastv11_max_abs": float((jf.iloc[:, 0] - jf.iloc[:, 1]).abs().max()),
                          "b_v1c_compose_vs_parquet": rc, "b_v1c_with_my_fut_stream": rb,
                          "b_sqzh_stats": {"IS": {"sharpe": Z.sharpe(sq_is), "es5_bp": Z.es(sq_is) * 1e4, "mdd": Z.max_dd_comp(sq_is)},
                                           "HO": {"sharpe": Z.sharpe(sq_ho), "es5_bp": Z.es(sq_ho) * 1e4, "mdd": Z.max_dd_comp(sq_ho)}},
                          "c_sqzh_bad_weeks": sq, "c_thr": thr_sq, "d_inst_sum_vs_net": inst_sum, "d_book_market_sum_vs_contrib_fut": rbm}
    d0 = res["D-FUTTAIL-0"]
    ok = (d0["a_v11_vs_trendsr"]["max_abs_diff"] < 1e-9 and abs(d0["a_v11_IS_sharpe"] - 0.566) <= 0.001 and d0["e_engine_vs_fastv11_max_abs"] == 0.0
          and rc < 1e-10 and rb < 1e-10 and sq["IS"]["bad_weeks"] == 29 and sq["HO"]["bad_weeks"] == 3 and round(sq["IS"]["fut_share"], 2) == 0.70
          and round(sq["HO"]["fut_share"], 2) == 0.82 and sq["IS"]["fut_led"] == 22 and inst_sum < 1e-12 and rbm < 1e-12)
    d0["all_pass"] = bool(ok)
    print("D0", json.dumps(d0, default=float), flush=True)
    if not ok:
        (C.guard(C.OUT / "stage0.json")).write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        raise SystemExit("D-FUTTAIL-0 failed; stopping")
    # ------------------------------------------------------------------ weeks, labels, features
    sw = C.sleeve_weeks(off["net"])
    lab, thr = C.label_bottom(sw["v"], sw["seg"])
    sw["bad"] = lab
    mondays = sw.index.union(wsq.index)
    Fw = weekly_features(pre, off, ds, age, inprof, mondays)
    ev = event_counts(mondays)
    Fw = Fw.join(ev)
    sw = sw.join(Fw)
    sw["z"] = sw["v"] / sw["exvol"]
    labz, thrz = C.label_bottom(sw["z"], sw["seg"])
    sw["badz"] = labz
    vw = wsq.join(Fw)
    u = C.risk_units(pre, off)
    a = np.abs(u)
    risk_cls = pd.DataFrame({c: a[:, cls == c].sum(axis=1) / np.maximum(a.sum(axis=1), 1e-300) for c in sorted(set(cls))}, index=pre.dates)
    rs_w = risk_cls.iloc[np.clip(Fw["t_state"].to_numpy().astype(int), 0, None)].set_index(mondays)
    Xs = weekly_market(off["inst"], mondays)
    Xb = weekly_market(bmk.loc[SQ.IS0:SQ.END], mondays)
    res["labels"] = {"L-SLV_thr": thr, "L-SLVZ_thr": thrz, "L-V1C_thr": thr_sq,
                     "counts": {"L-SLV": {s: [int((sw.seg == s).sum()), int(sw.loc[sw.seg == s, "bad"].sum())] for s in ("IS", "HO")},
                                "L-SLVZ": {s: int(sw.loc[sw.seg == s, "badz"].sum()) for s in ("IS", "HO")},
                                "L-V1C": {s: [int((vw.seg == s).sum()), int(vw.loc[vw.seg == s, "bad"].sum())] for s in ("IS", "HO")}}}
    print("labels", res["labels"], flush=True)
    # ------------------------------------------------------------------ D-1 class anatomy
    d1 = {}
    for s in ("IS", "HO"):
        m = sw.index[sw.seg == s]
        d1[f"L-SLV_{s}"] = class_table(Xs.loc[m], cls, sw.loc[m, "bad"], rs_w, Xs.loc[m])
        mv = vw.index[vw.seg == s]
        d1[f"L-V1C_{s}"] = class_table(Xb.loc[mv], cls, vw.loc[mv, "bad"], rs_w, Xb.loc[mv])
        bb = vw.loc[mv][vw.loc[mv, "bad"]]
        d1[f"L-V1C_{s}"]["crypto_vs_fut_bad_loss"] = {"crypto": float(bb["contrib_CRYPTO"].sum()), "fut": float(bb["contrib_FUT"].sum())}
    for nm, lo, hi in C.SUBPERIODS:
        m = sw.index[(sw.seg == "IS") & (sw.index.year >= lo) & (sw.index.year <= hi)]
        d1[f"L-SLV_IS_{nm}"] = class_table(Xs.loc[m], cls, sw.loc[m, "bad"], rs_w, Xs.loc[m])
    res["D-FUTTAIL-1"] = d1
    # ------------------------------------------------------------------ D-2 typology
    d2 = {}
    tsI = Fw["t_state"].to_numpy().astype(int)
    tmap = dict(zip(mondays, tsI))
    for nm, frame, X in (("L-SLV", sw, Xs), ("L-V1C", vw, Xb)):
        for s in ("IS", "HO"):
            m = frame.index[(frame.seg == s) & frame["bad"]]
            T = typology(X, m, np.array([tmap[x] for x in m]), off["N"], age, inprof, cls)
            d2[f"{nm}_{s}_bad"] = typ_summary(T)
            if nm == "L-SLV" and s == "IS":
                Tbad_is = T
        if nm == "L-SLV":
            lw = frame.index[(frame.seg == "IS") & (frame["v"] < 0)]
            Tall = typology(X, lw, np.array([tmap[x] for x in lw]), off["N"], age, inprof, cls)
            d2["L-SLV_IS_all_losing_weeks"] = typ_summary(Tall)
            allw = frame.index[frame.seg == "IS"]
            TA = typology(X, allw, np.array([tmap[x] for x in allw]), off["N"], age, inprof, cls)
            Aall = TA["A"].dropna()
            d2["A_all_IS_weeks_quantiles"] = {q: float(Aall.quantile(q)) for q in (0.5, 0.75, 0.9)}
            d2["A_bad_share_above_p90"] = float((Tbad_is["A"] > Aall.quantile(0.9)).mean())
    res["D-FUTTAIL-2"] = d2
    # ------------------------------------------------------------------ D-3 macro context
    d3 = {}
    vix, d2y, d10 = C.fred("VIXCLS"), C.fred("DGS2"), C.fred("DGS10")
    nxt = mondays + pd.Timedelta(days=7)
    chg = pd.DataFrame({"dvix_wk": C.fred_asof(vix, nxt) - C.fred_asof(vix, mondays), "d2y_wk": C.fred_asof(d2y, nxt) - C.fred_asof(d2y, mondays),
                        "d10y_wk": C.fred_asof(d10, nxt) - C.fred_asof(d10, mondays)}, index=mondays)
    for nm, frame in (("L-SLV", sw), ("L-V1C", vw)):
        e = frame[(frame.seg == "IS") & (frame.index >= pd.Timestamp("2020-01-13"))]
        d3[f"{nm}_events_2020"] = fisher(e["n_event"].to_numpy() > 0, e["bad"].to_numpy())
        e2 = frame[(frame.seg == "IS") & (frame.index >= pd.Timestamp("2017-01-30"))]
        d3[f"{nm}_fomc_2017"] = fisher(e2["n_fomc"].to_numpy() > 0, e2["bad"].to_numpy())
        fi = frame[frame.seg == "IS"].join(chg)
        d3[f"{nm}_expost_changes"] = {c: {"median_bad": float(fi.loc[fi.bad, c].median()), "median_other": float(fi.loc[~fi.bad, c].median()),
                                          "median_abs_bad": float(fi.loc[fi.bad, c].abs().median()), "median_abs_other": float(fi.loc[~fi.bad, c].abs().median()),
                                          "mw_p_abs": mw(fi.loc[fi.bad, c].abs(), fi.loc[~fi.bad, c].abs())} for c in chg.columns}
    worst = sw[sw.seg == "IS"].nsmallest(15, "v")
    hob = sw[(sw.seg == "HO") & sw["bad"]]
    lst = []
    Tw = typology(Xs, worst.index.append(hob.index), np.array([tmap[x] for x in worst.index.append(hob.index)]), off["N"], age, inprof, cls)
    for m in worst.index.append(hob.index):
        x = Xs.loc[m].sort_values()
        t = tmap[m]
        top = [{"mkt": k, "pnl": float(v), "side_start": int(np.sign(off["N"][t, pre.names.index(k)])), "age_start": int(age[t, pre.names.index(k)])} for k, v in x.head(3).items()]
        lst.append({"week": str(m.date()), "seg": sw.loc[m, "seg"], "v": float(sw.loc[m, "v"]), "type": Tw.loc[m, "type"], "broad": bool(Tw.loc[m, "BROAD"]),
                    "rev_share": float(Tw.loc[m, "rev_share"]), "top3": top, "events": float(sw.loc[m, "n_event"]) if np.isfinite(sw.loc[m, "n_event"]) else None,
                    "dvix_wk": _f(float(chg.loc[m, "dvix_wk"])), "d2y_wk": _f(float(chg.loc[m, "d2y_wk"]))})
    d3["worst_weeks"] = lst
    svb = pd.Timestamp("2023-03-13")
    if svb in Xs.index:
        t = tmap[svb]
        xs_ = Xs.loc[svb]
        xb_ = Xb.loc[svb] if svb in Xb.index else None
        d3["svb_2023_03_13"] = {"sleeve_week": float(sw.loc[svb, "v"]), "sleeve_bad": bool(sw.loc[svb, "bad"]),
                                "by_class_sleeve": {c: float(xs_[cls == c].sum()) for c in sorted(set(cls))},
                                "by_class_book": ({c: float(xb_[cls == c].sum()) for c in sorted(set(cls))} if xb_ is not None else None),
                                "top5": {k: [float(v), int(np.sign(off["N"][t, pre.names.index(k)])), int(age[t, pre.names.index(k)])] for k, v in xs_.sort_values().head(5).items()},
                                "d2y_wk": _f(float(chg.loc[svb, "d2y_wk"])), "dvix_wk": _f(float(chg.loc[svb, "dvix_wk"]))}
    res["D-FUTTAIL-3"] = d3
    # ------------------------------------------------------------------ D-4 going-in state
    d4 = {}
    for nm, frame, col in (("L-SLV", sw, "bad"), ("L-SLVZ", sw, "badz"), ("L-V1C", vw, "bad")):
        for s in ("IS", "HO"):
            fr = frame[frame.seg == s]
            b, o = fr[fr[col]], fr[~fr[col]]
            d4[f"{nm}_{s}"] = {f: {"mean_bad": _f(float(b[f].mean())), "mean_other": _f(float(o[f].mean())), "median_bad": _f(float(b[f].median())),
                                   "median_other": _f(float(o[f].median())), "mw_p": mw(b[f], o[f])} for f in C.FEATURES}
    res["D-FUTTAIL-4"] = d4
    print("anatomy done", round(time.time() - t0), flush=True)
    # ------------------------------------------------------------------ D-5 univariate AUCs
    d5 = {"features": {}}
    si = sw[sw.seg == "IS"]
    sh = sw[sw.seg == "HO"]
    vi = vw[vw.seg == "IS"]
    vh = vw[vw.seg == "HO"]
    for f in C.FEATURES:
        sgn = C.DIRECTION[f]
        e = {"direction": sgn, "L-SLV_IS": C.auc_boot(sgn * si[f].to_numpy(), si["bad"].to_numpy()),
             "L-SLVZ_IS": C.auc(sgn * si[f].to_numpy(), si["badz"].to_numpy()),
             "sub": {nm: C.auc(sgn * si.loc[(si.index.year >= lo) & (si.index.year <= hi), f].to_numpy(),
                               si.loc[(si.index.year >= lo) & (si.index.year <= hi), "bad"].to_numpy()) for nm, lo, hi in C.SUBPERIODS},
             "L-SLV_HO": C.mw_auc_p(sgn * sh[f].to_numpy(), sh["bad"].to_numpy()),
             "L-V1C_IS": C.mw_auc_p(sgn * vi[f].to_numpy(), vi["bad"].to_numpy()),
             "L-V1C_HO": C.mw_auc_p(sgn * vh[f].to_numpy(), vh["bad"].to_numpy())}
        d5["features"][f] = e
    q = C.bh({f: d5["features"][f]["L-SLV_IS"].get("p_le05") for f in C.FEATURES})
    for f in C.FEATURES:
        d5["features"][f]["bh_q"] = q.get(f)
    e20 = si[si.index >= pd.Timestamp("2020-01-13")]
    d5["event_week_2020"] = {"auc": C.auc(e20["n_event"].to_numpy(), e20["bad"].to_numpy()), **fisher(e20["n_event"].to_numpy() > 0, e20["bad"].to_numpy())}
    res["D-FUTTAIL-5"] = d5
    # ------------------------------------------------------------------ gate
    gate = {}
    for sname, f in TRIGGERS.items():
        e = d5["features"][f]
        a_ = e["L-SLV_IS"]["auc"]
        nsub = sum(1 for v in e["sub"].values() if v is not None and np.isfinite(v) and v > 0.5)
        cond = {"i_auc_ge_055": bool(a_ >= 0.55), "ii_bh_q_lt_010": bool(e["bh_q"] is not None and e["bh_q"] < 0.10), "iii_subperiods_gt05": nsub,
                "iii_ok": bool(nsub >= 3), "iv_slvz_gt05": bool(e["L-SLVZ_IS"] > 0.5)}
        gate[sname] = {"trigger": f, **cond, "tested": bool(cond["i_auc_ge_055"] and cond["ii_bh_q_lt_010"] and cond["iii_ok"] and cond["iv_slvz_gt05"])}
    res["D-FUTTAIL-G"] = gate
    print("gate", json.dumps(gate), flush=True)
    # ------------------------------------------------------------------ P1 / P2
    full = sw.copy()
    scores, coefs, (allm, score_fn, fit_fn) = wf_model(full, full["v"], full["seg"])
    sc_is = scores[(full.seg == "IS")].dropna()
    p1_is = C.auc_boot(sc_is.to_numpy(), full.loc[sc_is.index, "bad"].to_numpy())
    per_year = {str(y): C.auc(sc_is[sc_is.index.year == y].to_numpy(), full.loc[sc_is.index[sc_is.index.year == y], "bad"].to_numpy()) for y in sorted(set(sc_is.index.year))}
    mdl, med, mu, sd = allm
    ho_sc = pd.Series(score_fn(mdl, med, mu, sd, sh.index), index=sh.index)
    p1_ho = C.mw_auc_p(ho_sc.to_numpy(), sh["bad"].to_numpy())

    def verdict(is_, ho):
        seg_is = "supports" if (is_["auc"] > 0.5 and is_.get("p_le05", 1) < 0.05) else ("contradicts" if (is_["auc"] < 0.5 and is_.get("p_ge05", 1) < 0.05) else "inconclusive")
        pg = ho.get("p_greater")
        seg_ho = "supports" if (pg is not None and ho["auc"] > 0.5 and pg < 0.05) else ("contradicts" if (np.isfinite(ho.get("auc", np.nan)) and ho["auc"] < 0.5 and pg is not None and (1 - pg) < 0.05) else "inconclusive")
        v = "supports" if (seg_is == seg_ho == "supports") else ("contradicts" if (seg_is == "contradicts" and np.isfinite(ho.get("auc", np.nan)) and ho["auc"] < 0.5) else "inconclusive")
        return {"verdict": v, "llm_in_sample": seg_is, "clean_holdout": seg_ho, "classification": "DISTINGUISHES" if is_.get("ci90", [0])[0] > 0.5 else "DOES-NOT"}

    res["H-FUTTAIL-P1"] = {"IS": p1_is, "per_year": per_year, "HO": p1_ho, "coefs_by_year": coefs,
                           "coef_all_IS": dict(zip(C.FEATURES, map(float, mdl.coef_[0]))), **verdict(p1_is, p1_ho)}
    # P2: sleeve-trained scores on v1c weeks (year model for IS weeks; all-IS model for HO)
    v_is_sc = scores.reindex(vi.index)
    miss = v_is_sc.isna()
    if miss.any():                  # v1c Mondays without a sleeve week row (should be none): score with that year's model
        res["P2_missing_scores"] = int(miss.sum())
    p2_is = C.auc_boot(v_is_sc.dropna().to_numpy(), vi.loc[v_is_sc.dropna().index, "bad"].to_numpy())
    v_ho_sc = pd.Series(score_fn(mdl, med, mu, sd, vh.index), index=vh.index) if len(vh) else pd.Series(dtype=float)
    p2_ho = C.mw_auc_p(v_ho_sc.to_numpy(), vh["bad"].to_numpy())
    p2_py = {str(y): C.auc(v_is_sc[v_is_sc.index.year == y].to_numpy(), vi.loc[v_is_sc.index[v_is_sc.index.year == y], "bad"].to_numpy()) for y in sorted(set(vi.index.year))}
    res["H-FUTTAIL-P2"] = {"IS": p2_is, "per_year": p2_py, "HO": p2_ho, **verdict(p2_is, p2_ho)}
    print("P1", res["H-FUTTAIL-P1"]["IS"], res["H-FUTTAIL-P1"]["HO"], "P2", p2_is, p2_ho, flush=True)
    # ------------------------------------------------------------------ save
    sw.to_parquet(C.guard(C.OUT / "weeks_sleeve.parquet"))
    vw.to_parquet(C.guard(C.OUT / "weeks_v1c.parquet"))
    ds.to_parquet(C.guard(C.OUT / "daily_structure.parquet"))
    off["net"].to_frame("V11").to_parquet(C.guard(C.OUT / "v11_official.parquet"))
    Xs.to_parquet(C.guard(C.OUT / "weekly_market_sleeve.parquet"))
    scores.to_frame("wf_score").to_parquet(C.guard(C.OUT / "wf_scores.parquet"))
    res["compute_s"] = round(time.time() - t0)
    (C.guard(C.OUT / "stage0.json")).write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print("done", res["compute_s"], flush=True)
    return res


if __name__ == "__main__":
    run()
