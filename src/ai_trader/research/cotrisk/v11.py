"""COTRISK V11 layer (block COTR, registered f54827f): the V11 Monday-state panel (position sign, age, stretch, aligned COT
crowding, next-20-bar signed returns), H-COTR-2 (maturity -> signed skew) and H-COTR-3 (aligned crowding -> adverse-move
hazard), plus the session-level usable-z matrix used by COTR-4 / COTR-5.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1400 --slots light --threads 1 --name cotrisk -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.cotrisk.v11        # -> data/research/cotrisk/v11.json
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from scipy import stats

from ai_trader.research.cotrisk import common as C

MON0, MON1 = pd.Timestamp("2005-01-10"), pd.Timestamp("2026-12-14")


def cot_z_table() -> dict[str, pd.DataFrame]:
    """Per COTX ticker: report, release, spliced z (L156, legacy G_L156 where missing), sorted by release."""
    p = pd.read_parquet(C.COTX / "panel.parquet", columns=["ticker", "report", "release", "L156", "G_L156"])
    out = {}
    for tk, g in p.groupby("ticker"):
        g = g.sort_values("report")
        z = np.where(np.isfinite(g["L156"]), g["L156"], g["G_L156"])
        out[tk] = pd.DataFrame({"report": pd.to_datetime(g["report"]).values, "release": pd.to_datetime(g["release"]).values, "z": z}).dropna(subset=["z"])
    return out


def usable_z(ztab: dict[str, pd.DataFrame], names: list[str], when: pd.DatetimeIndex, strict_before: bool = True) -> np.ndarray:
    """(len(when), K) z of the latest report with release date < when (strict) for V11 markets with a COT code; NaN if
    none or the report is older than STALE_DAYS."""
    Z = np.full((len(when), len(names)), np.nan)
    w = pd.DatetimeIndex(when).normalize().to_numpy()
    for k, n in enumerate(names):
        tk = C.V11_COT.get(n)
        if tk is None or tk not in ztab:
            continue
        g = ztab[tk].sort_values("release")
        rel = g["release"].to_numpy(dtype="datetime64[ns]")
        j = np.searchsorted(rel, w, side="left" if strict_before else "right") - 1
        ok = j >= 0
        jj = np.clip(j, 0, None)
        rep = g["report"].to_numpy(dtype="datetime64[ns]")[jj]
        fresh = (w - rep) <= np.timedelta64(C.STALE_DAYS, "D")
        Z[:, k] = np.where(ok & fresh, g["z"].to_numpy()[jj], np.nan)
    return Z


def ewma_sigma(x: np.ndarray, lam: float = 0.97, init: int = 20) -> np.ndarray:
    out = np.full(len(x), np.nan)
    v = np.nan
    seen = 0
    for i, xi in enumerate(x):
        if not np.isfinite(xi):
            out[i] = np.sqrt(v) if np.isfinite(v) else np.nan
            continue
        seen += 1
        v = xi * xi if not np.isfinite(v) else lam * v + (1 - lam) * xi * xi
        if seen >= init:
            out[i] = np.sqrt(v)
    return out


def state_panel():
    """(panel DataFrame, ctx dict) of Monday states x V11 markets."""
    from ai_trader.research.futtail import common as FC
    from ai_trader.research.futtail import engine as EN

    pre, meta, cls = FC.setup()
    off = EN.simulate(pre)
    ref = FC.official_ref()
    j = pd.concat([off["net"], ref], axis=1, join="inner")
    rec = {"v11_vs_trendsr_max_abs": float((j.iloc[:, 0] - j.iloc[:, 1]).abs().max()), "v11_IS_sharpe": FC.sharpe(off["net"].loc[FC.S_IS0:FC.S_IS1])}
    age, _inprof = FC.age_profit(off, pre.dates)
    N = off["N"]
    T, K = N.shape
    mondays = pd.date_range(MON0, MON1, freq="W-MON")
    ts = FC.week_state_index(pre.dates, mondays)
    ztab = cot_z_table()
    Zm = usable_z(ztab, pre.names, mondays)
    rows = []
    dates = pre.dates
    for k, n in enumerate(pre.names):
        bars = np.flatnonzero(pre.has_bar[:, k])
        if len(bars) < 300:
            continue
        cc = pd.Series(np.asarray(pre.contc[bars, k], float))
        ma = cc.rolling(200, min_periods=200).mean().to_numpy()
        sd = cc.diff().rolling(100, min_periods=100).std().to_numpy()
        rk = np.asarray(pre.ret[bars, k], float)
        sg = ewma_sigma(rk)
        pos_in_bars = np.searchsorted(bars, ts, side="right") - 1          # last bar <= t
        for w, (mon, t) in enumerate(zip(mondays, ts)):
            if t < 0:
                continue
            s = np.sign(N[t, k])
            if s == 0:
                continue
            b = pos_in_bars[w]
            if b < 0 or b + 20 >= len(bars):
                continue
            nxt = rk[b + 1: b + 21] * s
            fin = np.isfinite(nxt)
            rows.append({"mon": mon, "mkt": n, "cls": cls[k], "sgn": s, "age": age[t, k],
                         "stretch": s * (cc.iloc[b] - ma[b]) / sd[b] if np.isfinite(ma[b]) and sd[b] > 0 else np.nan,
                         "skew": float(stats.skew(nxt[fin], bias=False)) if fin.sum() >= 15 else np.nan,
                         "sret": float(np.nansum(nxt)) if fin.sum() >= 15 else np.nan, "sigma": sg[b],
                         "end": dates[bars[b + 20]], "z": Zm[w, k], "a": Zm[w, k] * s})
    P = pd.DataFrame(rows)
    P["seg"] = np.where(P["mon"] >= C.CUT, np.where(P["end"] <= C.DATA_END, "HO", ""), np.where(P["end"] < C.CUT, "IS", ""))
    P["lage"] = np.log1p(P["age"])
    P["event"] = (P["sret"] < -1.5 * P["sigma"] * np.sqrt(20)).astype(float)
    P.loc[~np.isfinite(P["sret"]) | ~np.isfinite(P["sigma"]), "event"] = np.nan
    P["year"] = pd.DatetimeIndex(P["mon"]).year
    return P, {"pre": pre, "off": off, "meta": meta, "cls": cls, "rec": rec, "mondays": mondays, "ts": ts, "Zm": Zm, "ztab": ztab}


def cotr2(P: pd.DataFrame) -> dict:
    d = P[(P.seg != "") & np.isfinite(P["skew"]) & np.isfinite(P["stretch"])].copy()
    d["cell"] = d["mkt"]
    di, dh = d[d.seg == "IS"], d[d.seg == "HO"]
    xs = ["lage", "stretch"]
    r = C.ols_within(di, "skew", xs, "cell", "mon", unit="mkt")
    pl = C.holm({k: r["p_lt0"][k] for k in xs})
    fe = di.groupby("cell")["skew"].mean()
    h = dh.copy()
    h["res"] = h["skew"] - h["cell"].map(fe).fillna(float(fe.mean()))
    ho = {k: C.per_date_slope(h, "res", k, "mon") for k in xs}
    return {"IS": {"beta": r["beta"], "t_dk": r["t_dk"], "t_2c": r["t_2c"], "p_lt0": r["p_lt0"], "p_gt0": r["p_gt0"], "p_lt0_holm2": pl,
                   "n": r["n"], "T": r["T"], "markets": int(di.mkt.nunique())}, "HO": ho,
            "best": min(xs, key=lambda k: pl[k])}


def _logit(d: pd.DataFrame, xs: list[str], groups=None):
    import statsmodels.api as sm

    X = pd.concat([d[xs].reset_index(drop=True), pd.get_dummies(d["mkt"].reset_index(drop=True), drop_first=False, dtype=float)], axis=1)
    m = sm.Logit(d["event"].to_numpy(), X.to_numpy(float))
    if groups is not None:
        return m.fit(disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": groups}), list(X.columns)
    return m.fit(disp=0, maxiter=200), list(X.columns)


def _predict(fit, cols: list[str], d: pd.DataFrame, xs: list[str]) -> np.ndarray:
    X = pd.concat([d[xs].reset_index(drop=True), pd.get_dummies(d["mkt"].reset_index(drop=True), dtype=float)], axis=1)
    X = X.reindex(columns=cols, fill_value=0.0)
    return fit.predict(X.to_numpy(float))


def cotr3(P: pd.DataFrame) -> dict:
    d = P[(P.seg != "") & np.isfinite(P["a"]) & np.isfinite(P["event"]) & np.isfinite(P["stretch"])].copy()
    di, dh = d[d.seg == "IS"].reset_index(drop=True), d[d.seg == "HO"].reset_index(drop=True)
    grp = ((di["mon"] - pd.Timestamp("2000-01-03")).dt.days // 56).to_numpy()
    full, cols = _logit(di, ["a", "lage", "stretch"], grp)
    base, cols0 = _logit(di, ["lage", "stretch"])
    full_nc, _ = _logit(di, ["a", "lage", "stretch"])
    z = float(full.params[0] / full.bse[0])
    res = {"IS": {"coef_a": float(full.params[0]), "se_cluster8w": float(full.bse[0]), "z": z, "p_gt0": float(stats.norm.sf(z)), "p_lt0": float(stats.norm.cdf(z)),
                  "n": int(len(di)), "events": int(di["event"].sum()), "markets": int(di.mkt.nunique()),
                  "coef_lage": float(full.params[1]), "coef_stretch": float(full.params[2]), "event_rate": float(di["event"].mean())}}
    # walk-forward AUC increment (information)
    sc1, sc0, yy = [], [], []
    for yr in range(2012, 2027):
        tr = di[di["end"] < pd.Timestamp(f"{yr}-01-01")]
        te = di[di["year"] == yr]
        if len(tr) < 2000 or te.empty:
            continue
        f1, c1 = _logit(tr, ["a", "lage", "stretch"])
        f0, c0 = _logit(tr, ["lage", "stretch"])
        sc1.append(_predict(f1, c1, te, ["a", "lage", "stretch"]))
        sc0.append(_predict(f0, c0, te, ["lage", "stretch"]))
        yy.append(te["event"].to_numpy())
    if yy:
        s1, s0, y = np.concatenate(sc1), np.concatenate(sc0), np.concatenate(yy).astype(bool)
        res["IS"]["wf_auc"] = C.delong(y, s1, s0)
    # HO: per-date mean log-score difference (with - without), NW lag 4, t(T-1)
    p1 = np.clip(_predict(full_nc, cols, dh, ["a", "lage", "stretch"]), 1e-9, 1 - 1e-9)
    p0 = np.clip(_predict(base, cols0, dh, ["lage", "stretch"]), 1e-9, 1 - 1e-9)
    y = dh["event"].to_numpy()
    ls1 = y * np.log(p1) + (1 - y) * np.log(1 - p1)
    ls0 = y * np.log(p0) + (1 - y) * np.log(1 - p0)
    dm = C.dm_test(-ls0, -ls1, dh["mon"].to_numpy(), t_ref=True)       # positive mean = the crowding model scores better
    res["HO"] = {**{k: v for k, v in dm.items() if not k.startswith("_")}, "n": int(len(dh)), "events": int(y.sum()),
                 "auc_with": C.auc(p1, y.astype(bool)), "auc_without": C.auc(p0, y.astype(bool))}
    return res


def run() -> dict:
    t0 = time.time()
    P, ctx = state_panel()
    P.to_parquet(C.out("v11_states.parquet"))
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "D-COTR-0_c": ctx["rec"],
           "sample": {"rows": int(len(P)), "IS": int((P.seg == "IS").sum()), "HO": int((P.seg == "HO").sum()),
                      "with_cot_IS": int(((P.seg == "IS") & np.isfinite(P["a"])).sum())}}
    if not ctx["rec"]["v11_vs_trendsr_max_abs"] < 1e-9:
        raise SystemExit(f"V11 reconciliation failed: {ctx['rec']}")
    res["H-COTR-2"] = cotr2(P)
    print("COTR-2", json.dumps(C.jsonable(res["H-COTR-2"]))[:800], flush=True)
    res["H-COTR-3"] = cotr3(P)
    print("COTR-3", json.dumps(C.jsonable(res["H-COTR-3"]))[:800], flush=True)
    res["compute_s"] = round(time.time() - t0)
    C.out("v11.json").write_text(json.dumps(C.jsonable(res), indent=1), encoding="utf-8")
    print("done", res["compute_s"], flush=True)
    return res


if __name__ == "__main__":
    run()
