"""MACROSP national block (H-MACROSP-1..6): real-time CPI / PCE (headline, core) forecasts at h = 1..12.

    PYTHONIOENCODING=utf-8 POLARS_MAX_THREADS=2 uv run python -m ai_trader.research.macrosp_national run
    ... evaluate [--record]
    ... current

Design (registered before any fit, research/hypotheses_pending/MACROSP.yaml):
* Origin: FRED-MD vintage v, known at T_v = day 7 of month v+1 (macrosp_data.md_known). For each target the last month
  known at T_v is L; horizon h means target month L+h. Forecast object c_h = 100 ln(P_{L+h}/P_L) (log x100); YoY, MoM and
  3m / 6m annualised changes are derived from c_h and the history known at T_v.
* Models: AO, AR (direct, BIC), AR12 (M1, iterated), BVAR (Minnesota VAR(6), lambda 0.2), DI (AR + FRED-MD factors,
  Bai-Ng IC_p2), REG (AR + regional dispersion + state-UR breadth), DIREG. COMB (equal-weight mean of all, exploratory).
* Actual: the ALFRED vintage known at (first release of L+h) + 90 days, or the latest vintage if younger.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from ai_trader.research import macro_models as mm
from ai_trader.research import macrosp_data as dt

H = 12
EST_START = dt.mi(date(1985, 1, 1))
ORIGIN_START = dt.mi(date(2000, 1, 1))
VAL_END = dt.mi(date(2014, 12, 1))
HOLDOUT = dt.mi(date(2026, 7, 1))
COVID = mm.COVID
P_MAX = 12
MODELS = ["AO", "AR", "AR12", "BVAR", "DI", "REG", "DIREG"]
TARGET_IDS = dt.TARGETS  # name -> FRED id
ACTUAL_LAG = timedelta(days=90)


# ====================================================================== small pure helpers (tested)


def bic_ols(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, float]:
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    n, k = X.shape
    return b, n * math.log(max(float(e @ e) / n, 1e-300)) + k * math.log(n)


def direct_design(pi: np.ndarray, h: int, p: int, extra: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows t = p-1 .. n-1-h of: y_t = sum(pi[t+1..t+h]); X_t = [1, pi_t..pi_{t-p+1}, extra_t]. Also the origin row (t = n-1)."""
    n = len(pi)
    cs = np.concatenate([[0.0], np.cumsum(pi)])
    ts = np.arange(p - 1, n - h)
    y = cs[ts + h + 1] - cs[ts + 1]
    parts = [np.ones((len(ts), 1)), np.column_stack([pi[ts - j] for j in range(p)])]
    x0 = [np.ones(1), pi[n - 1 - np.arange(p)]]
    if extra is not None:
        parts.append(np.asarray(extra)[ts].reshape(len(ts), -1))
        x0.append(np.asarray(extra)[n - 1].ravel())
    return y, np.hstack(parts), np.concatenate(x0)


def direct_forecast(pi: np.ndarray, extra: np.ndarray | None = None, hmax: int = H, pmax: int = P_MAX) -> np.ndarray:
    """c_h forecasts (h = 1..hmax) from direct regressions with p chosen by BIC per h. extra rows must be finite."""
    out = np.zeros(hmax)
    for h in range(1, hmax + 1):
        best = (math.inf, 0.0)
        for p in range(1, pmax + 1):
            y, X, x0 = direct_design(pi, h, p, extra)
            if len(y) < 3 * X.shape[1] + 10:
                continue
            b, bic = bic_ols(y, X)
            if bic < best[0]:
                best = (bic, float(x0 @ b))
        out[h - 1] = best[1]
    return out


def ao_forecast(pi: np.ndarray, hmax: int = H) -> np.ndarray:
    return np.arange(1, hmax + 1) * float(np.mean(pi[-12:]))


def ar12_forecast(pi: np.ndarray, hmax: int = H) -> np.ndarray:
    b, _ = mm.ar_fit(pi, 12)
    return np.cumsum(mm.ar_forecast(pi, b, hmax))


def derived(ell: dict[int, float], L: int, c: np.ndarray) -> dict[str, np.ndarray]:
    """From known log levels ell (x100, months <= L) and forecast c_h (h = 1..len(c)): YoY, MoM, 3m-ann, 6m-ann in simple %."""
    n = len(c)
    full = dict(ell)
    for h in range(1, n + 1):
        full[L + h] = ell[L] + c[h - 1]
    pct = lambda d: 100.0 * (math.exp(d / 100.0) - 1.0)  # noqa: E731
    yoy = np.array([pct(full[L + h] - full[L + h - 12]) for h in range(1, n + 1)])
    mom = np.array([pct(full[L + h] - full[L + h - 1]) for h in range(1, n + 1)])
    a3 = np.array([pct(4.0 * (full[L + h] - full[L + h - 3])) for h in range(1, n + 1)])
    a6 = np.array([pct(2.0 * (full[L + h] - full[L + h - 6])) for h in range(1, n + 1)])
    return {"yoy": yoy, "mom": mom, "ann3": a3, "ann6": a6, "c": np.asarray(c, float)}


def holm(p: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values (NaN kept as NaN)."""
    items = sorted([(v, k) for k, v in p.items() if np.isfinite(v)])
    m = len(items)
    out = {k: float("nan") for k in p}
    run = 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    return out


# ====================================================================== data at an origin


class Data:
    def __init__(self) -> None:
        self.V = dt.lake_vintages()
        self.SV = dt.state_vintages()
        f = pd.read_parquet(dt.D / "md_factors.parquet")
        self.fac = {v: g.set_index("month").sort_index() for v, g in f.groupby("vintage")}
        self.oil = dt.oil_monthly()
        reg = dt.regional_cpi()
        cols = [f"CUUR{r}SA0" for r in dt.REGIONS]
        reg = reg.reindex(range(int(reg.index.min()), int(reg.index.max()) + 1))
        lv = np.log(reg[cols])
        yoy = 100 * (lv - lv.shift(12))
        self.disp = yoy.std(axis=1).dropna().to_dict()          # month -> cross-region sd of YoY
        self.rel = {s: mm.targets(self.V, sid)[2] for s, sid in TARGET_IDS.items()}
        self._lv_cache: dict[tuple[str, int], dict[int, float]] = {}

    def levels(self, sid: str, t: datetime) -> dict[int, float]:
        lv = mm.series_asof(self.V, sid, t)
        return {k: 100.0 * math.log(v) for k, v in lv.items() if v > 0}

    def unrate(self, t: datetime) -> dict[int, float]:
        return mm.series_asof(self.V, "UNRATE", t, log=False)

    def state_share(self, t: datetime) -> dict[int, float]:
        """month -> share of states whose UR rose over 3 months, from the state vintages known at t."""
        rows = {}
        for st in dt.ABBR:
            sid = f"{st}UR"
            if not self.SV.has(sid):
                continue
            o, v, _ = self.SV.asof(sid, t)
            if len(o):
                rows[st] = mm.monthly(o, v)
        df = pd.DataFrame(rows).sort_index()
        df = df.reindex(range(int(df.index.min()), int(df.index.max()) + 1))
        up = (df - df.shift(3)) > 0
        ok = df.notna() & df.shift(3).notna()
        sh = up.where(ok).mean(axis=1)
        return sh[ok.sum(1) >= 40].to_dict()

    def actual_levels(self, name: str, k: int, now: datetime) -> dict[int, float] | None:
        """Log levels (x100) of months k-12..k in the vintage known at (first release of k) + 90 days; cached compactly."""
        key = (name, k)
        if key in self._lv_cache:
            return self._lv_cache[key]
        rel = self.rel[name].get(k)
        if rel is None:
            return None
        t = min(rel + timedelta(days=1) + ACTUAL_LAG, now)
        lv = self.levels(TARGET_IDS[name], t)
        out = {j: lv[j] for j in range(k - 12, k + 1) if j in lv}
        self._lv_cache[key] = out
        return out


def series_window(ell: dict[int, float], start: int) -> tuple[np.ndarray, int]:
    """m/m (log x100) from `start` to the last month; returns (pi, L)."""
    L = max(ell)
    ks = range(start, L + 1)
    pi = np.array([ell[k] - ell[k - 1] for k in ks])
    return pi, L


def forecasts_at(D: Data, T: datetime, v: int | None) -> dict[str, dict[str, Any]]:
    """All model forecasts at origin T (FRED-MD vintage v for the factors; None = latest available before T)."""
    ell = {n: D.levels(sid, T) for n, sid in TARGET_IDS.items()}
    ur = D.unrate(T)
    share = D.state_share(T)
    disp = {k: x for k, x in D.disp.items() if dt.cpi_known(dt.im(k)) <= T}
    if v is None:
        v = max(k for k in D.fac if dt.md_known(k) <= T)
    fac = D.fac[v]
    r = int(fac["r_icp2"].iloc[0])
    out: dict[str, dict[str, Any]] = {}
    # ---- BVAR on the common window
    Lc = min(max(e) for e in ell.values())
    Lc = min(Lc, max(ur), max(k for k in D.oil if mm.utc(dt.im(k + 1)) <= T))
    b0 = max(EST_START, min(D.oil) + 1)
    cols = []
    for n in TARGET_IDS:
        cols.append([ell[n][k] - ell[n][k - 1] for k in range(b0, Lc + 1)])
    cols.append([ur[k] - ur[k - 1] for k in range(b0, Lc + 1)])
    cols.append([100 * math.log(D.oil[k] / D.oil[k - 1]) for k in range(b0, Lc + 1)])
    Y = np.array(cols).T
    B = mm.var_minnesota_fit(Y, 6, 0.2)
    Hb = max(max(e) for e in ell.values()) + H - Lc
    vf = mm.var_forecast(Y, B, 6, Hb)
    for j, n in enumerate(TARGET_IDS):
        pi, L = series_window(ell[n], EST_START)
        fc: dict[str, np.ndarray] = {}
        fc["AO"] = ao_forecast(pi)
        fc["AR"] = direct_forecast(pi)
        fc["AR12"] = ar12_forecast(pi)
        off = L - Lc
        fc["BVAR"] = np.cumsum(vf[off:off + H, j])
        # factor regressors aligned with months EST_START..L (carry the last factor row forward if needed)
        months = np.arange(EST_START, L + 1)
        F = fac.reindex(months)[[f"F{i + 1}" for i in range(r)]].ffill().to_numpy()
        z_disp = pd.Series(disp).reindex(months).ffill().to_numpy()
        z_share = pd.Series(share).reindex(months).ffill().to_numpy()
        Z = np.column_stack([z_disp, z_share])
        # drop leading rows with missing regressors (direct_design needs finite extras): trim the window
        okF = np.isfinite(F).all(1)
        okZ = np.isfinite(Z).all(1)
        fc["DI"] = _trim_direct(pi, F, okF)
        fc["REG"] = _trim_direct(pi, Z, okZ)
        FZ = np.column_stack([F, Z])
        fc["DIREG"] = _trim_direct(pi, FZ, okF & okZ)
        fc["COMB"] = np.mean([fc[m] for m in MODELS], axis=0)
        out[n] = {"L": L, "ell": ell[n], "fc": fc, "r": r, "vintage": v}
    return out


def _trim_direct(pi: np.ndarray, Z: np.ndarray, ok: np.ndarray) -> np.ndarray:
    bad = np.where(~ok)[0]
    if len(bad) and bad[-1] == len(ok) - 1:
        raise ValueError("regressor missing at the origin")
    s = bad[-1] + 1 if len(bad) else 0
    return direct_forecast(pi[s:], Z[s:])


# ====================================================================== pseudo out-of-sample run

COLS = ["vintage", "origin", "target", "model", "h", "L", "month", "r", "f_yoy", "f_mom", "f_ann3", "f_ann6", "f_c",
        "a_yoy", "a_mom", "a_ann3", "a_ann6", "a_c"]


def run(log=print) -> pd.DataFrame:
    D = Data()
    now = datetime.now(UTC)
    vint = [v for v in sorted(D.fac) if v >= ORIGIN_START - 1]
    parts = []
    pct = lambda d: 100.0 * (math.exp(d / 100.0) - 1.0)  # noqa: E731
    nan5 = (float("nan"),) * 5
    for i, v in enumerate(vint):
        T = dt.md_known(v)
        if T > now:
            continue
        try:
            res = forecasts_at(D, T, v)
        except ValueError as e:
            log(f"  skip {dt.im(v)}: {e}")
            continue
        rows = []
        for n, r in res.items():
            L = r["L"]
            for m, c in r["fc"].items():
                f = derived(r["ell"], L, c)
                for h in range(1, H + 1):
                    k = L + h
                    act = D.actual_levels(n, k, now)
                    a = nan5
                    if act is not None and all(j in act for j in (k, k - 1, k - 3, k - 6, k - 12, L)):
                        a = (pct(act[k] - act[k - 12]), pct(act[k] - act[k - 1]), pct(4 * (act[k] - act[k - 3])),
                             pct(2 * (act[k] - act[k - 6])), act[k] - act[L])
                    rows.append((v, T, n, m, h, L, k, r["r"], *(float(f[q][h - 1]) for q in ("yoy", "mom", "ann3", "ann6", "c")), *a))
        parts.append(pd.DataFrame(rows, columns=COLS))
        if i % 24 == 0:
            log(f"  origin {dt.im(v)} r={res['CPI']['r']} ({i + 1}/{len(vint)})")
    del D
    import gc
    gc.collect()
    df = pd.concat(parts, ignore_index=True)
    del parts
    df.to_parquet(dt.D / "national_oos.parquet")
    return df


# ====================================================================== evaluation


def seg_of(k: int) -> str:
    return "clean_holdout" if k >= HOLDOUT else "llm_in_sample"


def is_covid(k: int) -> bool:
    return COVID[0] <= k <= COVID[1]


def compare(df: pd.DataFrame, target: str, model: str, bench: str, h: int, q: str = "yoy", seg: str = "llm_in_sample",
            ex_covid: bool = True) -> dict[str, Any]:
    a = df[(df.target == target) & (df.h == h)]
    a = a[a[f"a_{q}"].notna()]
    a = a[[seg_of(k) == seg for k in a.month]]
    if ex_covid:
        a = a[[not is_covid(k) for k in a.month]]
    pm = a[a.model == model].set_index("vintage")
    pb = a[a.model == bench].set_index("vintage")
    idx = pm.index.intersection(pb.index)
    em = (pm.loc[idx, f"f_{q}"] - pm.loc[idx, f"a_{q}"]).to_numpy()
    eb = (pb.loc[idx, f"f_{q}"] - pb.loc[idx, f"a_{q}"]).to_numpy()
    out = {"n": len(idx), "rmse_model": mm.rmse(em), "rmse_bench": mm.rmse(eb),
           "mae_model": float(np.mean(np.abs(em))) if len(em) else float("nan"),
           "mae_bench": float(np.mean(np.abs(eb))) if len(eb) else float("nan")}
    out["ratio"] = out["rmse_model"] / out["rmse_bench"] if out["rmse_bench"] else float("nan")
    if len(idx) >= 10:
        d = mm.dm_test(em, eb, h)
        out.update(dm=d["dm"], p_better=d["p_one_sided"], p_worse=1.0 - d["p_one_sided"])
    else:
        d = em**2 - eb**2
        out.update(dm=float("nan"), p_better=float("nan"), p_worse=float("nan"), mean_loss_diff=float(d.mean()) if len(d) else float("nan"))
    return out


REGISTERED = {
    "H-MACROSP-1": ("CORE_PCE", "DI", "AR", 12),
    "H-MACROSP-2": ("CPI", "DI", "AR", 3),
    "H-MACROSP-3": ("CORE_PCE", "BVAR", "AR", 6),
    "H-MACROSP-4": ("CORE_PCE", "AR", "AO", 12),
    "H-MACROSP-5": ("CORE_CPI", "REG", "AR", 6),
}


def verdicts(df: pd.DataFrame) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for seg in ("llm_in_sample", "clean_holdout"):
        cmp = {hid: compare(df, t, m, b, h, seg=seg) for hid, (t, m, b, h) in REGISTERED.items()}
        hb = holm({k: v["p_better"] for k, v in cmp.items()})
        hw = holm({k: v["p_worse"] for k, v in cmp.items()})
        for hid, c in cmp.items():
            c["p_better_holm"], c["p_worse_holm"] = hb[hid], hw[hid]
            if seg == "llm_in_sample":
                if c["ratio"] < 1 and c["p_better_holm"] < 0.05:
                    v = "supports"
                elif c["ratio"] > 1 and c["p_worse_holm"] < 0.05:
                    v = "contradicts"
                else:
                    v = "inconclusive"
            else:
                v = "supports" if (c["ratio"] < 1 and np.isfinite(c["p_better_holm"]) and c["p_better_holm"] < 0.05) else "inconclusive"
            c["verdict"] = v
        res[seg] = cmp
    return res


def grid(df: pd.DataFrame, seg: str = "llm_in_sample", ex_covid: bool = True) -> pd.DataFrame:
    rows = []
    for t in TARGET_IDS:
        for q in ("yoy", "mom", "ann3"):
            for h in (1, 3, 6, 12):
                for m in MODELS + ["COMB"]:
                    if m == "AR":
                        continue
                    c = compare(df, t, m, "AR", h, q, seg, ex_covid)
                    rows.append({"target": t, "measure": q, "h": h, "model": m, **c})
    g = pd.DataFrame(rows)
    hb = holm(dict(zip(g.index.astype(str), g.p_better)))
    g["p_better_holm_grid"] = [hb[str(i)] for i in g.index]
    return g


def rmse_table(df: pd.DataFrame, q: str = "yoy", seg: str = "llm_in_sample", ex_covid: bool = True, start: int | None = None,
               end: int | None = None) -> pd.DataFrame:
    a = df[df[f"a_{q}"].notna()].copy()
    a = a[[seg_of(k) == seg for k in a.month]]
    if ex_covid:
        a = a[[not is_covid(k) for k in a.month]]
    if start is not None:
        a = a[a.month >= start]
    if end is not None:
        a = a[a.month <= end]
    a["e2"] = (a[f"f_{q}"] - a[f"a_{q}"]) ** 2
    t = a.groupby(["target", "h", "model"]).e2.mean().pow(0.5).unstack("model")
    return t


def calibration(df: pd.DataFrame, target: str = "CORE_PCE") -> dict[str, Any]:
    """H-MACROSP-6: per-h model with the lowest 2000-2014 YoY RMSE; t scale on 2000-2014 errors; 2015+ coverage."""
    a = df[(df.target == target) & df.a_yoy.notna() & (df.model.isin(MODELS))].copy()
    a = a[[not is_covid(k) for k in a.month]]
    a["e"] = a.f_yoy - a.a_yoy
    hits80, hits90, per_h = [], [], {}
    for h in range(1, H + 1):
        b = a[a.h == h]
        val = b[b.month <= VAL_END]
        sel = val.groupby("model").e.apply(lambda e: mm.rmse(e.to_numpy())).idxmin()
        dfit, sc = mm.t_fit(val[val.model == sel].e.to_numpy())
        test = b[(b.month > VAL_END) & (b.model == sel) & (b.month < HOLDOUT)]
        lo80, hi80 = mm.t_interval(0, dfit, sc, 0.8)
        lo90, hi90 = mm.t_interval(0, dfit, sc, 0.9)
        h80 = ((test.e >= lo80) & (test.e <= hi80)).to_numpy()
        h90 = ((test.e >= lo90) & (test.e <= hi90)).to_numpy()
        hits80 += list(h80)
        hits90 += list(h90)
        per_h[h] = {"model": sel, "df": dfit, "scale": sc, "cov80": float(h80.mean()), "cov90": float(h90.mean()), "n": len(test)}
    cov = float(np.mean(hits80))
    v = "supports" if 0.70 <= cov <= 0.90 else ("contradicts" if cov < 0.65 or cov > 0.95 else "inconclusive")
    return {"cov80": cov, "cov90": float(np.mean(hits90)), "n": len(hits80), "per_h": per_h, "verdict": v}


def evaluate(df: pd.DataFrame | None = None, record: bool = False) -> dict[str, Any]:
    if df is None:
        df = pd.read_parquet(dt.D / "national_oos.parquet")
    out: dict[str, Any] = {"verdicts": verdicts(df), "calibration": {t: calibration(df, t) for t in TARGET_IDS}}
    g_in = grid(df, "llm_in_sample")
    g_ho = grid(df, "clean_holdout")
    g_in.to_parquet(dt.D / "tables" / "national_grid_in.parquet")
    g_ho.to_parquet(dt.D / "tables" / "national_grid_holdout.parquet")
    for q in ("yoy", "mom", "ann3"):
        rmse_table(df, q).to_parquet(dt.D / "tables" / f"national_rmse_{q}_in.parquet")
        rmse_table(df, q, ex_covid=False).to_parquet(dt.D / "tables" / f"national_rmse_{q}_in_withcovid.parquet")
        rmse_table(df, q, "clean_holdout").to_parquet(dt.D / "tables" / f"national_rmse_{q}_holdout.parquet")
    (dt.D / "national_eval.json").write_text(json.dumps(out, indent=1, default=float))
    if record:
        from ai_trader.research.hypotheses import record as rec
        for seg in ("llm_in_sample", "clean_holdout"):
            for hid, c in out["verdicts"][seg].items():
                rec(hid, seg, c["verdict"], {k: v for k, v in c.items() if k != "verdict"}, data="data/research/macrosp/national_eval.json",
                    note="MACROSP national: DM on squared YoY errors, Holm within MACROSP_N, COVID targets excluded")
        c = out["calibration"]["CORE_PCE"]
        rec("H-MACROSP-6", "llm_in_sample", c["verdict"], {k: v for k, v in c.items() if k != "verdict"},
            data="data/research/macrosp/national_eval.json", note="frozen 2000-2014 t scale, 2015..2026-06 coverage, pooled h 1..12")
        rec("H-MACROSP-6", "clean_holdout", "inconclusive", {"note": "<= 5 target months per h; coverage not assessed"},
            data="data/research/macrosp/national_eval.json")
    return out


# ====================================================================== current forecast


def current(df: pd.DataFrame | None = None, now: datetime | None = None) -> dict[str, Any]:
    """Latest-vintage forecasts with fan-chart quantiles. Model per target = lowest mean 2000-2014 YoY RMSE over h;
    intervals: Student-t fitted (location 0) on all scored errors of that model / target / h / measure ex COVID."""
    if df is None:
        df = pd.read_parquet(dt.D / "national_oos.parquet")
    now = now or datetime.now(UTC)
    D = Data()
    res = forecasts_at(D, now, None)
    out: dict[str, Any] = {"as_of": now.isoformat(timespec="seconds"), "targets": {}}
    sc = df[df.a_yoy.notna().to_numpy() & np.array([not is_covid(k) for k in df.month])]
    for n, r in res.items():
        val = sc[(sc.target == n) & (sc.month <= VAL_END) & sc.model.isin(MODELS)]
        sel = val.assign(e2=(val.f_yoy - val.a_yoy) ** 2).groupby("model").e2.mean().idxmin()
        f = derived(r["ell"], r["L"], r["fc"][sel])
        allm = {m: derived(r["ell"], r["L"], c)["yoy"].tolist() for m, c in r["fc"].items()}
        bands: dict[str, Any] = {}
        for q in ("yoy", "mom", "ann3", "ann6"):
            e = sc[(sc.target == n) & (sc.model == sel)]
            rows = []
            for h in range(1, H + 1):
                eh = (e[e.h == h][f"f_{q}"] - e[e.h == h][f"a_{q}"]).dropna().to_numpy()
                dfit, s = mm.t_fit(eh)
                qs = {f"q{int(p * 100):02d}": float(f[q][h - 1] + s * mm.stats.t.ppf(p, dfit)) for p in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)}
                rows.append({"h": h, "month": dt.im(r["L"] + h).isoformat(), "point": float(f[q][h - 1]), **qs, "df": dfit, "scale": s})
            bands[q] = rows
        hist = {dt.im(k).isoformat(): v for k, v in r["ell"].items() if k >= r["L"] - 120}
        out["targets"][n] = {"fred_id": TARGET_IDS[n], "last_month": dt.im(r["L"]).isoformat(), "model": sel, "fredmd_vintage": dt.im(r["vintage"]).isoformat(),
                             "r_factors": r["r"], "bands": bands, "all_models_yoy": allm, "log_levels_x100": hist}
    (dt.D / "national_current.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "evaluate", "current"])
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run()
    elif a.cmd == "evaluate":
        ev = evaluate(record=a.record)
        for seg, d in ev["verdicts"].items():
            for hid, c in d.items():
                print(seg, hid, f"ratio {c['ratio']:.3f} n {c['n']} p {c.get('p_better_holm')} -> {c['verdict']}")
        for t, c in ev["calibration"].items():
            print("calib", t, round(c["cov80"], 3), round(c["cov90"], 3), c["verdict"])
    else:
        cur = current()
        for n, r in cur["targets"].items():
            print(n, r["last_month"], r["model"], [round(x["point"], 2) for x in r["bands"]["yoy"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
