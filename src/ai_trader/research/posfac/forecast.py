"""POSFAC forecast tests (block POS): STEP 0 reproduces the published FUNDR-F1 / F2 numbers (META2 rule 5), then the nested
comparisons H-POS-1 (factor, 72h, BTC/ETH), -1b (24h), -1P (PCA factor), -1L (market factor on the 18 other L20 coins) and
-3 (Binance taker imbalance, L20), plus the D-POS-0 descriptives of the factor.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name posfac -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.posfac.forecast [reproduce]   # -> scratchpad/posfac/out/forecast.json

Design (block header): the FUNDR-F1 design (fundr.persist: pooled L2 logistic, 9 columns, refits 1 Jan 2023..2026 and
2026-07-01 on purged expanding rows from 2022-01-01) at horizon h, baseline vs baseline + one column, both fitted on the same
rows; loss = Brier(bottom) + Brier(top); DM on the per-origin mean loss difference across coins (NW lag h / 8h); Clark-West
reported.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.fundr import data as FD
from ai_trader.research.fundr import persist as FP
from ai_trader.research.posfac import common as C

H4 = 4 * C.H
BOUNDS = [int(datetime(y, 1, 1, tzinfo=UTC).timestamp() * 1000) for y in (2023, 2024, 2025, 2026)] + [C.T_CUT, FP.T_END + 1]
SEGS = (("llm_in_sample", C.T_OOS0, C.T_CUT), ("clean_holdout", C.T_CUT, FP.T_END + 1))
ZC = ["z1", "z2", "z3", "z4", "z5"]


# ====================================================================== STEP 0
def reproduce(P: pl.DataFrame | None = None) -> dict:
    """Re-run fundr.persist.forecast on the committed inputs and compare with data/research/fundr/persist.json."""
    P = FP.panel() if P is None else P
    r = FP.forecast(P)
    pub = json.loads((FD.OUT / "persist.json").read_text(encoding="utf-8"))["forecast"]
    keys = ("n", "n_times", "brier_model", "brier_markov", "dm_t", "auc_model", "auc_markov", "logloss_model")
    diff, tab = 0.0, {}
    for side in ("bottom", "top"):
        for seg in ("llm_in_sample", "clean_holdout"):
            a, b = r[side][seg], pub[side][seg]
            diff = max(diff, max(abs(float(a[k]) - float(b[k])) for k in keys))
            tab[f"{side}_{seg}"] = {k: a[k] for k in ("n", "brier_model", "brier_markov", "dm_t", "auc_model")}
    return {"max_abs_diff_vs_published": diff, "match": bool(diff < 1e-9), "reproduced": tab}


# ====================================================================== panel
def panel_h(P: pl.DataFrame, hz: int) -> pl.DataFrame:
    """Add fut (pct_f24_90 hz 4h bars ahead within the coin; NaN where the row gap is not exactly hz x 4h). hz = 6 uses
    FUNDR's own pct_fut24 (identical construction)."""
    if hz == 6:
        return P.with_columns(pl.col("pct_fut24").alias("fut"))
    P = P.with_columns(pl.col("pct").shift(-hz).over("sym").alias("_f"), pl.col("t").shift(-hz).over("sym").alias("_t"))
    return P.with_columns(pl.when((pl.col("_t") - pl.col("t")) == hz * H4).then(pl.col("_f")).otherwise(float("nan")).fill_null(float("nan"))
                          .alias("fut")).drop("_f", "_t")


def rows(P: pl.DataFrame, syms, extra: pl.DataFrame | None, cols: list[str]) -> pl.DataFrame:
    """8h origins from 2022-01-01 with finite pct and target, restricted to syms and (if given) joined with extra on (sym, t)
    keeping rows where all `cols` are finite. Sorted by (t, sym) like fundr.persist.forecast."""
    Y = P.filter((pl.col("t") >= C.T_IS0) & (pl.col("t") % (8 * C.H) == 0) & pl.col("pct").is_not_nan() & pl.col("fut").is_not_nan()
                 & pl.col("sym").is_in(list(syms)))
    if extra is not None:
        Y = Y.join(extra, on=["sym", "t"], how="inner")
        for c in cols:
            Y = Y.filter(pl.col(c).is_not_nan() & pl.col(c).is_not_null())
    return Y.sort("t", "sym")


# ====================================================================== nested fit
def _fit_predict(Xtr, ytr, Xte):
    from sklearn.linear_model import LogisticRegression

    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1
    lr = LogisticRegression(C=1.0, max_iter=2000).fit((Xtr - mu) / sd, ytr)
    return lr.predict_proba((Xte - mu) / sd)[:, 1], lr.coef_[0]


def nested(Y: pl.DataFrame, hz: int, xcol: str | None = None, pca: bool = False) -> dict:
    """Per-row out-of-sample probabilities of the F1x baseline and the augmented model (both sides), and the Markov baseline."""
    t = Y["t"].to_numpy()
    n = len(t)
    out = {"t": t, "sym": Y["sym"].to_numpy()}
    loadings = []
    xs_all = Y[xcol].to_numpy().astype(float) if (xcol and not pca) else None
    Z = Y.select(ZC).to_numpy().astype(float) if pca else None
    for side in ("bottom", "top"):
        X0 = FP._design(Y, side)
        f = Y["fut"].to_numpy()
        y = (f <= 0.10) if side == "bottom" else (f >= 0.90)
        cur = X0[:, 1] > 0.5
        p0, p1, pm = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
        coefs = []
        for a, b in zip(BOUNDS[:-1], BOUNDS[1:], strict=True):
            tr = (t + hz * H4 < a) & (t >= C.T_IS0)
            te = (t >= a) & (t < b)
            if not te.any() or tr.sum() < 200:
                continue
            if pca:
                w = C.pc1(Z[tr])
                xs = np.nan_to_num(Z) @ w
                if side == "bottom":
                    loadings.append({"from": str(datetime.fromtimestamp(a / 1000, UTC).date()), "w": [float(v) for v in w]})
            else:
                xs = xs_all
            p0[te], c0 = _fit_predict(X0[tr], y[tr], X0[te])
            if xs is not None:
                X1 = np.column_stack([X0, xs])
                p1[te], c1 = _fit_predict(X1[tr], y[tr], X1[te])
                coefs.append({"from": str(datetime.fromtimestamp(a / 1000, UTC).date()), "factor_coef_std": float(c1[-1])})
            pm[te] = np.where(cur[te], y[tr & cur].mean(), y[tr & ~cur].mean())
        out[f"y_{side}"], out[f"p0_{side}"], out[f"p1_{side}"], out[f"pm_{side}"] = y.astype(float), p0, p1, pm
        out[f"coefs_{side}"] = coefs
    out["loadings"] = loadings
    return out


def _ll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def evaluate(o: dict, lag: int, name: str) -> dict:
    """Segment statistics: Brier per side and summed, DM (and Clark-West) on per-origin mean differences, per coin."""
    from sklearn.metrics import roc_auc_score

    t, sym = o["t"], o["sym"]
    L0 = (o["p0_bottom"] - o["y_bottom"]) ** 2 + (o["p0_top"] - o["y_top"]) ** 2
    L1 = (o["p1_bottom"] - o["y_bottom"]) ** 2 + (o["p1_top"] - o["y_top"]) ** 2
    Lm = (o["pm_bottom"] - o["y_bottom"]) ** 2 + (o["pm_top"] - o["y_top"]) ** 2
    adj = (o["p0_bottom"] - o["p1_bottom"]) ** 2 + (o["p0_top"] - o["p1_top"]) ** 2
    res = {}
    series = []
    for seg, lo, hi in SEGS:
        m = (t >= lo) & (t < hi) & np.isfinite(L0) & np.isfinite(L1)
        if m.sum() < 30:
            res[seg] = {"n": int(m.sum())}
            continue
        df = pl.DataFrame({"t": t[m], "sym": sym[m], "d": L0[m] - L1[m], "dcw": L0[m] - L1[m] + adj[m]})
        g = df.group_by("t").agg(pl.col("d").mean(), pl.col("dcw").mean()).sort("t")
        d, dcw = g["d"].to_numpy(), g["dcw"].to_numpy()
        series.append(pl.DataFrame({"t": g["t"], "d": d, "seg": seg}))
        r = {"n_rows": int(m.sum()), "n_origins": int(len(d)), "brier_base": float(L0[m].mean()), "brier_aug": float(L1[m].mean()),
             "brier_markov": float(Lm[m].mean()), "skill_vs_base": float(1 - L1[m].mean() / L0[m].mean()),
             "dm": C.dm(d, lag), "cw": C.dm(dcw, lag), "sr_ann_d": float(d.mean() / d.std(ddof=1) * math.sqrt(1095))}
        for side in ("bottom", "top"):
            yy = o[f"y_{side}"][m]
            r[side] = {"base_rate": float(yy.mean()), "brier_base": float(((o[f"p0_{side}"][m] - yy) ** 2).mean()),
                       "brier_aug": float(((o[f"p1_{side}"][m] - yy) ** 2).mean()),
                       "auc_base": float(roc_auc_score(yy, o[f"p0_{side}"][m])) if 0 < yy.sum() < len(yy) else None,
                       "auc_aug": float(roc_auc_score(yy, o[f"p1_{side}"][m])) if 0 < yy.sum() < len(yy) else None,
                       "logloss_base": _ll(o[f"p0_{side}"][m], yy), "logloss_aug": _ll(o[f"p1_{side}"][m], yy)}
        pc = {}
        for s in np.unique(sym[m]):
            mm = m & (sym == s)
            if mm.sum() < 30:
                continue
            dd = pl.DataFrame({"t": t[mm], "d": L0[mm] - L1[mm]}).sort("t")["d"].to_numpy()
            pc[str(s)] = {"n": int(mm.sum()), "skill_vs_base": float(1 - L1[mm].mean() / L0[mm].mean()), "dm": C.dm(dd, lag)}
        r["per_coin"] = pc if len(pc) <= 3 else {"n_coins": len(pc), "n_pos_t": int(sum(1 for v in pc.values() if (v["dm"]["t"] or 0) > 0)),
                                                  "coins": {k: {"t": v["dm"]["t"], "skill": v["skill_vs_base"]} for k, v in pc.items()}}
        res[seg] = r
    if series:
        pl.concat(series).write_parquet(C.out(f"d_{name}.parquet"))
    res["coefs"] = {"bottom": o["coefs_bottom"], "top": o["coefs_top"]}
    if o.get("loadings"):
        res["pca_loadings"] = o["loadings"]
    return res


# ====================================================================== the tests
def factors() -> pl.DataFrame:
    return pl.concat([pl.read_parquet(C.out(f"factor_{s}.parquet")) for s in C.MAJORS])


def market_factor(Fm: pl.DataFrame) -> pl.DataFrame:
    w = Fm.select("t", "sym", "F").pivot(on="sym", index="t", values="F")
    a, b = w["BTCUSDT"].to_numpy(), w["ETHUSDT"].to_numpy()
    with np.errstate(invalid="ignore"):
        M = np.nanmean(np.vstack([a, b]), axis=0)
    return pl.DataFrame({"t": w["t"], "M": M})


def descriptives(Fm: pl.DataFrame, P72: pl.DataFrame) -> dict:
    from statsmodels.tsa.stattools import adfuller, kpss

    out = {}
    IS = Fm.filter((pl.col("t") >= C.T_IS0) & (pl.col("t") < C.T_CUT))
    for s in C.MAJORS:
        X = IS.filter(pl.col("sym") == s)
        o = {"corr_z": np.round(np.ma.corrcoef(np.ma.masked_invalid(X.select(ZC).to_numpy().T)).filled(np.nan), 3).tolist(),
             "share_F_finite": float(X["F"].is_not_nan().mean()), "share_z_finite": {c: float(X[c].is_not_nan().mean()) for c in ZC}}
        st = {}
        for c in (*ZC, "F"):
            x = X[c].to_numpy()
            x = x[np.isfinite(x)]
            if len(x) < 200:
                continue
            a = adfuller(x, autolag="AIC")
            k = kpss(x, regression="c", nlags="auto")
            st[c] = {"adf_p": float(a[1]), "kpss_p": float(k[1]), "passes": bool(a[1] < 0.05 and k[1] >= 0.05)}
            if c == "F":
                st[c]["ar1_8h"] = float(np.corrcoef(x[1:], x[:-1])[0, 1])
        o["stationarity_is"] = st
        out[s] = o
    # factor vs the F1 state (contemporaneous, IS): how much of F is Bybit funding itself
    J = P72.filter(pl.col("sym").is_in(list(C.MAJORS))).join(Fm, on=["sym", "t"], how="inner").filter(
        (pl.col("t") >= C.T_IS0) & (pl.col("t") < C.T_CUT) & pl.col("F").is_not_nan() & pl.col("pct").is_not_nan())
    out["corr_F_pct_is"] = float(np.corrcoef(J["F"].to_numpy(), J["pct"].to_numpy())[0, 1])
    out["pit_check_f24"] = pit_check_f24()
    return out


def pit_check_f24() -> dict:
    """Recompute the imported FUNDR f24 at the 8h origins from the archived settlements with known_ts <= t (META2 rule 5:
    the point-in-time property of the imported input) and report the max |diff| and the median known_ts - event_ts."""
    o = {}
    for s in C.MAJORS:
        f = pl.read_parquet(FD.FEAT / f"{s}_funding.parquet").sort("ev")
        ev, kn, rate = f["ev"].to_numpy(), f["kn"].to_numpy(), f["rate"].to_numpy()
        ft = pl.read_parquet(FD.FEAT / f"{s}.parquet").filter(pl.col("close_ms") % (8 * C.H) == 0)
        t = ft["close_ms"].to_numpy().astype(np.int64)
        re_ = FD.window_mean(ev, kn, FD.r8_series(ev, rate), t, 24)
        a = ft["f24"].to_numpy()
        ok = np.isfinite(a) & np.isfinite(re_)
        o[s] = {"n": int(ok.sum()), "max_abs_diff": float(np.max(np.abs(a[ok] - re_[ok]))), "median_known_lag_s": float(np.median(kn - ev) / 1000),
                "min_known_lag_s": float(np.min(kn - ev) / 1000)}
    return o


def run(stage: str = "all") -> dict:
    P = FP.panel()
    rep = reproduce(P)
    print("STEP 0 reproduction:", json.dumps(rep, default=float)[:600], flush=True)
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "reproduce": rep}
    if not rep["match"]:
        C.save("forecast.json", res)
        raise SystemExit("F1 reproduction failed: stop before any POS statistic")
    if stage == "reproduce":
        C.save("reproduce.json", res)
        return res
    Fm = factors()
    P72, P24 = panel_h(P, 18), panel_h(P, 6)
    # D-POS-0
    res["descriptives"] = descriptives(Fm, P72)
    # published-design F1 at 72h pooled over L20 (context): base model on all L20 rows
    fac = Fm.select("sym", "t", "F", *ZC)
    tests = {}
    Y1 = rows(P72, C.MAJORS, fac, ["F"])
    o1 = nested(Y1, 18, "F")
    tests["H-POS-1"] = evaluate(o1, 9, "pos1")
    Yall = rows(P72, FD.L20, None, [])
    oall = nested(Yall, 18, None)
    key = set(zip(Y1["t"].to_list(), Y1["sym"].to_list(), strict=True))
    m = np.array([(a, b) in key for a, b in zip(oall["t"].tolist(), oall["sym"].tolist(), strict=True)])
    ctx = {}
    for seg, lo, hi in SEGS:
        mm = m & (oall["t"] >= lo) & (oall["t"] < hi) & np.isfinite(oall["p0_bottom"])
        L = (oall["p0_bottom"][mm] - oall["y_bottom"][mm]) ** 2 + (oall["p0_top"][mm] - oall["y_top"][mm]) ** 2
        ctx[seg] = {"n": int(mm.sum()), "brier_pooled_L20_F1_72h": float(L.mean()) if mm.any() else None}
    tests["H-POS-1"]["context_pooled_L20_F1_72h"] = ctx
    print("H-POS-1", json.dumps({s: tests["H-POS-1"][s].get("dm") for s in ("llm_in_sample", "clean_holdout")}, default=float), flush=True)
    Y1b = rows(P24, C.MAJORS, fac, ["F"])
    tests["H-POS-1b"] = evaluate(nested(Y1b, 6, "F"), 6, "pos1b")
    Y1p = rows(P72, C.MAJORS, fac, ["F"])                   # same rows as H-POS-1
    tests["H-POS-1P"] = evaluate(nested(Y1p, 18, None, pca=True), 9, "pos1p")
    M = market_factor(Fm)
    alts = [s for s in FD.L20 if s not in C.MAJORS]
    MX = pl.DataFrame({"sym": [s for s in alts for _ in range(M.height)], "t": np.tile(M["t"].to_numpy(), len(alts)),
                       "M": np.tile(M["M"].to_numpy(), len(alts))})
    Y1l = rows(P72, alts, MX, ["M"])
    tests["H-POS-1L"] = evaluate(nested(Y1l, 18, "M"), 9, "pos1l")
    ti = pl.read_parquet(C.out("ti.parquet"))
    Y3 = rows(P72, FD.L20, ti, ["ti"])
    tests["H-POS-3"] = evaluate(nested(Y3, 18, "ti"), 9, "pos3")
    res["tests"] = tests
    C.save("forecast.json", res)
    return res


if __name__ == "__main__":
    r = run(sys.argv[1] if len(sys.argv) > 1 else "all")
    for k, v in r.get("tests", {}).items():
        print(k, {s: (v[s].get("dm", {}).get("t"), v[s].get("cw", {}).get("t"), v[s].get("skill_vs_base")) for s in ("llm_in_sample", "clean_holdout") if s in v})
