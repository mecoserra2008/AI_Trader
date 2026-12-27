"""SQZH Stage 0 (block SQZH): D-SQZH-0 reproductions (a, b, d; c is options.repro), D-SQZH-1 anatomy of v1c's bad weeks
and drawdown episodes, D-SQZH-2 univariate week-start conditions, D-SQZH-3 walk-forward logistic (= the C6 model, whose
weekly flags are saved for monetise).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name sqzh_s0 -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.sqzh.stage0
      -> data/research/sqzh/stage0.json, weeks.parquet, daily_state.parquet, c6_flags.parquet
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ai_trader.research.sqzh import common as C


# ====================================================================== D-SQZH-0 (a, b, d)
def repro_o9() -> dict:
    """(b) O9 P1 IS delta(mean / |ES5|) from the stored optw3fix tranche tables."""
    import polars as pl

    from ai_trader.research.optw3 import common as CM
    from ai_trader.research.optw3 import sim as SM
    from ai_trader.research.volmon import sizing as Z

    base = C.ROOT / "data" / "research" / "optw3fix"
    t, d = pl.read_parquet(base / "o9_BTC_tr.parquet"), pl.read_parquet(base / "o9_BTC_dl.parquet")
    bmap = CM.v1c_series()
    h0 = CM.FIRST_FRI["BTC"]
    days = [x.date() for x in pd.date_range(h0, CM.LAST_EXPIRY, freq="D") if x.date() in bmap]
    b = np.array([bmap[x] for x in days])
    g = t.filter((pl.col("struct") == "PS25_10") & (pl.col("T") == 35))
    norm = {r[0]: 2e-4 / (r[1] + r[2]) for r in g.select("sid", "debit_mid", "cost_hier").iter_rows() if (r[1] + r[2]) > 0}
    dm = SM.series(t, d, list(norm), "hier", norm)
    h = np.array([dm.get(x, 0.0) for x in days])
    m = np.array([x < CM.CUT for x in days])

    def ratio(x):
        e = Z.es(x)
        return float(np.mean(x) / abs(e))

    got = ratio((b + h)[m]) - ratio(b[m])
    pub = -0.00044157830816205293
    return {"published": pub, "reproduced": got, "abs_diff": abs(got - pub), "ok": bool(abs(got - pub) < 1e-6)}


def repro_sides(W: pd.DataFrame, closes: pd.DataFrame, trades: pd.DataFrame) -> dict:
    """(d) A0 sides vs bookv1.spec.infer_side on the official WS16 streams, days with a constant non-zero A0 side."""
    from ai_trader.research.bookv1 import spec as SP

    out, tot_n, tot_a = {}, 0, 0
    days = W.loc[C.IS0:C.END].index
    t0 = np.array([C.ms(d) for d in days], np.int64)
    s0 = C.sides_at(t0, trades)
    s1 = C.sides_at(t0 + C.DAY_MS - 1, trades)
    lc = np.log(closes)
    for c in C.COINS6:
        r = (lc[c].shift(-1) - lc[c]).reindex(days)              # return over book day d: close(d+1 00:00) / close(d 00:00)
        v = W[f"WS16|spec_a|{c}"].reindex(days)
        n = a = 0
        for i, d in enumerate(days):
            if s0[c].iloc[i] == 0 or s0[c].iloc[i] != s1[c].iloc[i]:
                continue
            inf = SP.infer_side(float(v.iloc[i]) if pd.notna(v.iloc[i]) else float("nan"), float(r.iloc[i]) if pd.notna(r.iloc[i]) else float("nan"))
            if inf is None:
                continue
            n += 1
            a += int(inf == s0[c].iloc[i])
        out[c] = {"n": n, "agree": a / n if n else None}
        tot_n += n
        tot_a += a
    out["all"] = {"n": tot_n, "agree": tot_a / tot_n if tot_n else None, "ok": bool(tot_n and tot_a / tot_n >= 0.90)}
    return out


# ====================================================================== weekly tables
def daily_state(comp: pd.DataFrame, closes: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    """Daily 00:00 state used by C4 and the within-week descriptors: net_side, n_short, btc_f24, med6_f24, btc_dloi24."""
    days = comp.loc[C.IS0:C.END].index
    tm = np.array([C.ms(d) for d in days], np.int64)
    sd = C.sides_at(tm, trades)
    st = pd.DataFrame(index=days)
    st["net_side"] = sd.sum(axis=1).to_numpy()
    st["n_short"] = (sd < 0).sum(axis=1).to_numpy()
    for c in C.COINS6:
        st[f"side_{c}"] = sd[c].to_numpy()
    st["btc_f24"] = C.feat_at("BTCUSDT", "f24", tm)
    st["med6_f24"] = np.nanmedian(np.vstack([C.feat_at(c, "f24", tm) for c in C.COINS6]), axis=0)
    st["btc_dloi24"] = C.feat_at("BTCUSDT", "dloi24", tm)
    lc = np.log(closes)
    dr = lc.diff()
    st["xs_disp"] = dr.std(axis=1, skipna=True).where(dr.notna().sum(axis=1) >= 5).shift(-1).reindex(days).to_numpy()   # over day d
    st["btc_ret"] = (lc["BTCUSDT"].shift(-1) - lc["BTCUSDT"]).reindex(days).to_numpy()
    st["eth_ret"] = (lc["ETHUSDT"].shift(-1) - lc["ETHUSDT"]).reindex(days).to_numpy()
    alts = [s for s in lc.columns if s not in ("BTCUSDT", "ETHUSDT")]
    st["alt_ret"] = (lc[alts].shift(-1) - lc[alts]).reindex(days).mean(axis=1, skipna=True).to_numpy()
    return st


def weeks_table(comp: pd.DataFrame, st: pd.DataFrame, feats: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    w, thr = C.bad_weeks(comp["v1c"])
    wk = C.weekly(comp[["contrib_CRYPTO", "contrib_FUT"]].loc[C.IS0:C.END]).reindex(w.index)
    w["crypto"], w["fut"] = wk["contrib_CRYPTO"], wk["contrib_FUT"]
    s = C.weekly(st[["btc_ret", "eth_ret", "alt_ret"]]).reindex(w.index)
    w["btc_w"], w["eth_w"], w["alt_w"] = s["btc_ret"], s["eth_ret"], s["alt_ret"]
    g = st.groupby(C.week_start(st.index))
    w["net_side_daymean"] = g["net_side"].mean().reindex(w.index)
    w["n_short_daymean"] = g["n_short"].mean().reindex(w.index)
    w["disp_w"] = g["xs_disp"].mean().reindex(w.index)
    nxt = w.index + pd.Timedelta(days=7)
    f_next = feats.reindex(nxt)
    for col in ("btc_f24", "basis30", "dvol", "rr25"):
        w[f"{col}_start"] = feats[col].reindex(w.index).to_numpy()
        w[f"{col}_chg"] = f_next[col].to_numpy() - feats[col].reindex(w.index).to_numpy()
    # OI change over the week: dloi24 at the 7 daily closes in (Mon, next Mon] telescopes to ln OI(next Mon) - ln OI(Mon)
    dl = st["btc_dloi24"].copy()
    dl.index = dl.index - pd.Timedelta(days=1)                  # the close at d+1 00:00 belongs to book day d
    w["btc_doi_w"] = C.weekly(dl.loc[C.IS0:C.END]).reindex(w.index)
    for f in C.FEATURES:
        w[f"x_{f}"] = feats[f].reindex(w.index).to_numpy()
    w["S"] = (w["x_net_side"] <= -2) & (w["x_btc_f24"] < 0)

    def cls(r):
        if not r["bad"]:
            return ""
        if r["fut"] < r["crypto"]:
            return "FUT"
        if r["crypto"] < 0:
            return "SQUEEZE" if r["btc_w"] > 0 else "CRASH"
        return "MIXED"

    w["class"] = w.apply(cls, axis=1)
    return w, thr


DESC_COLS = ("v1c", "crypto", "fut", "btc_w", "eth_w", "alt_w", "x_net_side", "x_n_short", "net_side_daymean", "btc_f24_start", "btc_f24_chg",
             "btc_doi_w", "basis30_start", "basis30_chg", "dvol_start", "dvol_chg", "rr25_start", "rr25_chg", "disp_w")


def d1(w: pd.DataFrame, comp: pd.DataFrame, st: pd.DataFrame) -> dict:
    from scipy.stats import mannwhitneyu

    out = {}
    for seg in ("IS", "HO"):
        x = w[w["seg"] == seg]
        b, o = x[x["bad"]], x[~x["bad"]]
        tab = {}
        for c in DESC_COLS:
            bb, oo = b[c].dropna(), o[c].dropna()
            p = float(mannwhitneyu(bb, oo).pvalue) if len(bb) >= 3 and len(oo) >= 3 else None
            tab[c] = {"bad_mean": float(bb.mean()) if len(bb) else None, "bad_median": float(bb.median()) if len(bb) else None,
                      "other_mean": float(oo.mean()) if len(oo) else None, "other_median": float(oo.median()) if len(oo) else None, "mw_p": p}
        loss = b["v1c"].sum()
        out[seg] = {"weeks": int(len(x)), "bad": int(len(b)), "table": tab, "class_counts": b["class"].value_counts().to_dict(),
                    "loss_share_crypto": float(b["crypto"].sum() / loss) if loss else None, "loss_share_fut": float(b["fut"].sum() / loss) if loss else None,
                    "bad_weeks": [{"week": str(i.date()), "v1c": float(r["v1c"]), "crypto": float(r["crypto"]), "fut": float(r["fut"]), "btc_w": float(r["btc_w"]),
                                   "net_side": int(r["x_net_side"]), "btc_f24": None if pd.isna(r["x_btc_f24"]) else float(r["x_btc_f24"]), "class": r["class"]}
                                  for i, r in b.sort_values("v1c").iterrows()],
                    "share_bad_net_short_start": float((b["x_net_side"] < 0).mean()) if len(b) else None,
                    "share_other_net_short_start": float((o["x_net_side"] < 0).mean()) if len(o) else None}
    # squeeze weeks among all weeks: BTC top-decile rally with the sleeve net short at the start
    x = w[w["seg"] == "IS"]
    thr_r = float(x["btc_w"].quantile(0.90))
    out["rally"] = {"thr_btc_w_IS_q90": thr_r}
    for seg in ("IS", "HO"):
        y = w[w["seg"] == seg]
        ry = y[y["btc_w"] >= thr_r]
        out["rally"][seg] = {"n": int(len(ry)), "v1c_mean": float(ry["v1c"].mean()) if len(ry) else None, "crypto_mean": float(ry["crypto"].mean()) if len(ry) else None,
                             "share_bad": float(ry["bad"].mean()) if len(ry) else None,
                             "net_short_start": {"n": int((ry["x_net_side"] < 0).sum()), "v1c_mean": float(ry.loc[ry["x_net_side"] < 0, "v1c"].mean()) if (ry["x_net_side"] < 0).any() else None,
                                                 "share_bad": float(ry.loc[ry["x_net_side"] < 0, "bad"].mean()) if (ry["x_net_side"] < 0).any() else None}}
    # drawdown episodes
    v = comp["v1c"].loc[C.IS0:C.END]
    ep = C.dd_episodes(v)
    rows = []
    for seg, sel in (("IS", ep[ep["trough"] < C.CUT].nsmallest(10, "depth")), ("HO", ep[(ep["trough"] >= C.CUT) & (ep["depth"] < -0.02)])):
        for _, e in sel.iterrows():
            a, z = e["peak"] + pd.Timedelta(days=1), e["trough"]
            rows.append({"seg": seg, "peak": str(e["peak"].date()), "trough": str(z.date()), "recovered": None if e["recovered"] is None or pd.isna(e["recovered"]) else str(pd.Timestamp(e["recovered"]).date()),
                         "depth": float(e["depth"]), "days_to_trough": int(e["days_to_trough"]),
                         "crypto_sum": float(comp["contrib_CRYPTO"].loc[a:z].sum()), "fut_sum": float(comp["contrib_FUT"].loc[a:z].sum()),
                         "btc_logret": float(st["btc_ret"].loc[a:z].sum()), "net_side_mean": float(st["net_side"].loc[a:z].mean()),
                         "btc_f24_mean": float(st["btc_f24"].loc[a:z].mean())})
    out["dd_episodes"] = rows
    return out


# ====================================================================== D-SQZH-2
def auc(score: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import rankdata

    s, y = np.asarray(score, float), np.asarray(y, bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def d2(w: pd.DataFrame) -> dict:
    import statsmodels.api as sm
    from scipy.stats import fisher_exact

    from ai_trader.research.metals import common as MC

    out, pis = {}, {}
    xi, xh = w[w["seg"] == "IS"], w[w["seg"] == "HO"]
    for f in C.FEATURES:
        c = f"x_{f}"
        a = xi[[c, "bad"]].dropna()
        r = {"n_IS": int(len(a)), "bad_mean": float(a.loc[a["bad"], c].mean()), "other_mean": float(a.loc[~a["bad"], c].mean())}
        z = (a[c] - a[c].mean()) / a[c].std()
        try:
            m = sm.Logit(a["bad"].astype(float), sm.add_constant(z.to_numpy())).fit(disp=0, cov_type="HAC", cov_kwds={"maxlags": 4})
            r["slope_sd"], r["p"] = float(np.asarray(m.params)[1]), float(np.asarray(m.pvalues)[1])
        except Exception as ex:  # noqa: BLE001
            r["slope_sd"], r["p"], r["err"] = None, None, str(ex)
        au = auc(a[c].to_numpy(), a["bad"].to_numpy())
        sign = 1.0 if au >= 0.5 else -1.0
        r["auc_IS"] = max(au, 1 - au)
        r["direction"] = "high -> bad" if sign > 0 else "low -> bad"
        h = xh[[c, "bad"]].dropna()
        r["auc_HO_is_sign"] = auc(sign * h[c].to_numpy(), h["bad"].to_numpy()) if len(h) else None
        r["n_HO"], r["n_HO_bad"] = int(len(h)), int(h["bad"].sum())
        out[f] = r
        if r["p"] is not None:
            pis[f] = r["p"]
    bh = MC.bh(pis, 0.10)
    for f in out:
        out[f]["bh"] = bh.get(f)
    sres = {}
    for seg, x in (("IS", xi), ("HO", xh)):
        s, b = x["S"].astype(bool), x["bad"].astype(bool)
        tab = [[int((s & b).sum()), int((s & ~b).sum())], [int((~s & b).sum()), int((~s & ~b).sum())]]
        sres[seg] = {"n_S": int(s.sum()), "p_bad_given_S": float(b[s].mean()) if s.any() else None, "p_bad_given_notS": float(b[~s].mean()) if (~s).any() else None,
                     "fisher_p_greater": float(fisher_exact(tab, alternative="greater").pvalue), "table": tab}
    best = min(pis, key=pis.get) if pis else None
    return {"features": out, "S": sres, "best_IS_feature": best}


# ====================================================================== D-SQZH-3 / C6
def _fit_predict(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.linear_model import LogisticRegression

    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xtr = np.where(np.isfinite(Xtr), Xtr, med)
    Xte = np.where(np.isfinite(Xte), Xte, med)
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    m = LogisticRegression(C=0.1, solver="lbfgs", max_iter=2000)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xtr)[:, 1], m.predict_proba(Xte)[:, 1]


def walk(w: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Expanding annual refits (test years 2023..2026H1 on IS weeks; HO fitted on all IS weeks). Training labels use the
    training window's own 10 % threshold; one-week embargo."""
    rows = []
    wi = w[w["seg"].isin(["IS", "HO"])]
    for y in (2023, 2024, 2025, 2026, "HO"):
        if y == "HO":
            tr = wi[wi["seg"] == "IS"]
            te = wi[wi["seg"] == "HO"]
        else:
            start = pd.Timestamp(f"{y}-01-01")
            tr = wi[(wi.index + pd.Timedelta(days=6) < start - pd.Timedelta(days=7)) & (wi["seg"] == "IS")]
            te = wi[(wi.index >= start) & (wi.index < pd.Timestamp(f"{y + 1}-01-01")) & (wi["seg"] == "IS")]
        if len(te) == 0 or len(tr) < 52:
            continue
        thr = tr["v1c"].quantile(0.10)
        ytr = (tr["v1c"] <= thr).to_numpy(int)
        ptr, pte = _fit_predict(tr[cols].to_numpy(float), ytr, te[cols].to_numpy(float))
        q80 = float(np.quantile(ptr, 0.80))
        for i, (ix, r) in enumerate(te.iterrows()):
            rows.append({"week": ix, "fold": str(y), "p": float(pte[i]), "flag": bool(pte[i] >= q80), "bad": bool(r["bad"]), "seg": r["seg"], "n_train": int(len(tr))})
    return pd.DataFrame(rows).set_index("week")


def block_auc_ci(p: np.ndarray, y: np.ndarray, block: int = 4, reps: int = 4000, seed: int = C.SEED) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(p)
    nb = int(math.ceil(n / block))
    vals = []
    for _ in range(reps):
        st = rng.integers(0, n - block + 1, size=nb)
        ix = np.concatenate([np.arange(s, s + block) for s in st])[:n]
        a = auc(p[ix], y[ix])
        if np.isfinite(a):
            vals.append(a)
    return [float(np.quantile(vals, 0.05)), float(np.quantile(vals, 0.95))]


def d3(w: pd.DataFrame, best: str | None) -> tuple[dict, pd.DataFrame]:
    cols = [f"x_{f}" for f in C.FEATURES]
    pr = walk(w, cols)
    oos = pr[pr["fold"] != "HO"]
    ho = pr[pr["fold"] == "HO"]
    res = {"model": {"pooled_auc": auc(oos["p"].to_numpy(), oos["bad"].to_numpy()), "n": int(len(oos)), "n_bad": int(oos["bad"].sum()),
                     "ci90": block_auc_ci(oos["p"].to_numpy(), oos["bad"].to_numpy()),
                     "per_year": {f: {"auc": auc(g["p"].to_numpy(), g["bad"].to_numpy()), "n": int(len(g)), "n_bad": int(g["bad"].sum()), "flags": int(g["flag"].sum()),
                                      "bad_flagged": int((g["flag"] & g["bad"]).sum())} for f, g in oos.groupby("fold")},
                     "HO": {"auc": auc(ho["p"].to_numpy(), ho["bad"].to_numpy()) if len(ho) else None, "n": int(len(ho)), "n_bad": int(ho["bad"].sum()),
                            "flags": int(ho["flag"].sum()), "bad_flagged": int((ho["flag"] & ho["bad"]).sum())},
                     "flag_rate_oos": float(oos["flag"].mean()), "p_bad_flagged": float(oos.loc[oos["flag"], "bad"].mean()) if oos["flag"].any() else None,
                     "p_bad_unflagged": float(oos.loc[~oos["flag"], "bad"].mean())}}
    lo = res["model"]["ci90"][0]
    res["classification"] = "DISTINGUISHES" if lo > 0.5 else "DOES-NOT"
    if best:
        pb = walk(w, [f"x_{best}"])
        ob, hb = pb[pb["fold"] != "HO"], pb[pb["fold"] == "HO"]
        res["baseline_best_feature"] = {"feature": best, "pooled_auc": auc(ob["p"].to_numpy(), ob["bad"].to_numpy()), "ci90": block_auc_ci(ob["p"].to_numpy(), ob["bad"].to_numpy()),
                                        "HO_auc": auc(hb["p"].to_numpy(), hb["bad"].to_numpy()) if len(hb) else None,
                                        "note": "feature chosen on the full IS (look-ahead baseline, information only)"}
    so = w.reindex(oos.index)
    res["baseline_S"] = {"pooled_auc": auc(so["S"].astype(float).to_numpy(), oos["bad"].to_numpy()),
                         "HO_auc": auc(w.reindex(ho.index)["S"].astype(float).to_numpy(), ho["bad"].to_numpy()) if len(ho) else None}
    return res, pr


def run() -> dict:
    W, V, meta, comp = C.load_base()
    closes = C.daily_closes(C.l20())
    trades = C.a0_trades()
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "D-SQZH-0": {"a_reconcile_v1c": comp.attrs["reconcile"], "b_o9": repro_o9(),
                                                                                "d_sides": repro_sides(W, closes, trades)}}
    st = daily_state(comp, closes, trades)
    wk_idx = C.week_start(comp.loc[C.IS0:C.END].index).unique()
    feats = C.features(pd.DatetimeIndex(sorted(set(wk_idx) | set(wk_idx + pd.Timedelta(days=7)))), comp, closes, trades)
    w, thr = weeks_table(comp, st, feats)
    res["thr_bad"] = thr
    res["D-SQZH-1"] = d1(w, comp, st)
    res["D-SQZH-2"] = d2(w)
    res["D-SQZH-3"], pr = d3(w, res["D-SQZH-2"]["best_IS_feature"])
    res["feature_coverage"] = {f: {"first_nonnull_week": str(w.index[w[f"x_{f}"].notna().to_numpy()][0].date()) if w[f"x_{f}"].notna().any() else None,
                                   "null_IS": int(w.loc[w["seg"] == "IS", f"x_{f}"].isna().sum())} for f in C.FEATURES}
    C.OUT.mkdir(parents=True, exist_ok=True)
    w.to_parquet(C.guard(C.OUT / "weeks.parquet"))
    st.to_parquet(C.guard(C.OUT / "daily_state.parquet"))
    pr.to_parquet(C.guard(C.OUT / "c6_flags.parquet"))
    C.guard(C.OUT / "stage0.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps({"D0": r["D-SQZH-0"], "thr": r["thr_bad"], "D3": r["D-SQZH-3"]["classification"]}, indent=1, default=str))
