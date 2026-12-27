"""FUNDR part B: the payer measured directly. Persistence of funding / OI / crowding (ACF, AR(1) half-life by regime), the
funding-trend-side association, and the regime forecast (H-FUNDR-F1 / F2: logistic vs Markov persistence, walk-forward).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 500 --slots light --threads 1 --name fundr_p -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.fundr.persist          # -> data/research/fundr/persist.json
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.fundr import data as D

OUT = D.OUT
DAY = D.DAY
H = D.H
T_IS0 = int(datetime(2022, 1, 1, tzinfo=UTC).timestamp() * 1000)
T_CUT = int(datetime(2026, 7, 1, tzinfo=UTC).timestamp() * 1000)
T_END = int(datetime(2026, 12, 21, 20, tzinfo=UTC).timestamp() * 1000)     # last frame close
PCT = "pct_f24_90"
HZ = 6                                                                      # 24h ahead in 4h bars


def panel() -> pl.DataFrame:
    rows = []
    for s in D.L20:
        fr = pl.read_parquet(D.MODX / f"{s}_frame.parquet")
        ft = pl.read_parquet(D.FEAT / f"{s}.parquet")
        cl = fr["close"].to_numpy().astype(float)
        lr = np.r_[np.nan, np.diff(np.log(cl))]
        vol = pl.Series(lr).rolling_std(180, min_samples=90).to_numpy()
        r24 = np.r_[np.full(6, np.nan), np.log(cl[6:] / cl[:-6])]
        p = ft[PCT].to_numpy()
        fut = np.r_[p[HZ:], np.full(HZ, np.nan)]
        fut2 = np.r_[p[2:], np.full(2, np.nan)]
        prev = np.r_[np.full(6, np.nan), p[:-6]]
        rows.append(pl.DataFrame({"sym": s, "t": fr["close_ms"].to_numpy().astype(np.int64), "s": fr["s"].to_numpy().astype(float), "vol": vol,
                                  "r24z": r24 / (vol * math.sqrt(6)), "pct": p, "pct_prev24": prev, "pct_fut24": fut, "pct_fut8": fut2,
                                  "f24": ft["f24"].to_numpy(), "dloi24": ft["dloi24"].to_numpy(), "ls_z": ft["ls_z"].to_numpy(),
                                  "neg": ft["neg"].to_numpy()}))
    return pl.concat(rows)


def ar1(x: np.ndarray, g: np.ndarray) -> dict:
    """Pooled AR(1) phi of within-group demeaned x (consecutive pairs in the same group); half-life in steps."""
    ok = np.isfinite(x[1:]) & np.isfinite(x[:-1]) & (g[1:] == g[:-1])
    a, b = x[:-1][ok], x[1:][ok]
    if len(a) < 50:
        return {"n": int(len(a))}
    a, b = a - a.mean(), b - b.mean()
    phi = float(a @ b / (a @ a))
    return {"n": int(len(a)), "phi": phi, "half_life_steps": float(math.log(0.5) / math.log(phi)) if 0 < phi < 1 else None}


def persistence(P: pl.DataFrame) -> dict:
    out: dict = {}
    X = P.filter((pl.col("t") >= T_IS0) & (pl.col("t") % (8 * H) == 0)).sort("sym", "t")      # 8h step (settlement times)
    g = X["sym"].to_numpy()
    out["f24_8h"] = ar1(X["f24"].to_numpy(), g)
    out["pct_8h"] = ar1(X["pct"].to_numpy(), g)
    out["dloi24_8h"] = ar1(X["dloi24"].to_numpy(), g)
    out["ls_z_8h"] = ar1(X["ls_z"].to_numpy(), g)
    # ACF of f24 (per-coin demeaned, pooled) at 8h lags up to 7 days
    acf = {}
    f = X["f24"].to_numpy()
    for lag in (1, 3, 6, 9, 21, 42, 90):
        ok = np.isfinite(f[lag:]) & np.isfinite(f[:-lag]) & (g[lag:] == g[:-lag])
        a, b = f[:-lag][ok], f[lag:][ok]
        acf[str(lag * 8) + "h"] = float(np.corrcoef(a, b)[0, 1]) if len(a) > 50 else None
    out["acf_f24"] = acf
    # by regime: trend side (s sign) x vol tercile (full-sample cut points; descriptive)
    v = X["vol"].to_numpy()
    q1, q2 = np.nanquantile(v, [1 / 3, 2 / 3])
    vt = np.where(v <= q1, "lowvol", np.where(v <= q2, "midvol", "highvol"))
    sd = np.where(X["s"].to_numpy() >= 0, "up", "down")
    reg = np.char.add(np.char.add(sd.astype(str), "_"), vt.astype(str))
    byreg = {}
    for r in np.unique(reg):
        m = reg == r
        xx = np.where(m, f, np.nan)
        byreg[str(r)] = {**ar1(xx, g), "share": float(m.mean()), "mean_f24_bp": float(np.nanmean(f[m]) * 1e4)}
    out["f24_ar1_by_regime"] = byreg
    # decile-state persistence at 24h
    Y = P.filter((pl.col("t") >= T_IS0) & pl.col("pct").is_not_nan() & pl.col("pct_fut24").is_not_nan())
    for seg, YY in (("llm_in_sample", Y.filter(pl.col("t") < T_CUT)), ("clean_holdout", Y.filter(pl.col("t") >= T_CUT))):
        p, pf = YY["pct"].to_numpy(), YY["pct_fut24"].to_numpy()
        o = {}
        for nm, cur, nxt in (("bottom", p <= 0.10, pf <= 0.10), ("top", p >= 0.90, pf >= 0.90)):
            o[nm] = {"base_rate": float(nxt.mean()), "stay_24h": float(nxt[cur].mean()) if cur.any() else None, "enter_24h": float(nxt[~cur].mean()),
                     "share_now": float(cur.mean())}
        # funding vs trend side: where trend entries live
        s = YY["s"].to_numpy()
        o["pct_mean_when_s_long"] = float(np.mean(p[s >= 0.3]))
        o["pct_mean_when_s_short"] = float(np.mean(p[s <= -0.3]))
        o["share_top_decile_when_s_long"] = float(np.mean(p[s >= 0.3] >= 0.9))
        o["share_bottom_decile_when_s_short"] = float(np.mean(p[s <= -0.3] <= 0.1))
        o["share_neg_when_s_short"] = float(np.mean(YY["neg"].to_numpy()[s <= -0.3]))
        out[f"decile_{seg}"] = o
    return out


def _design(Y: pl.DataFrame, side: str) -> np.ndarray:
    p = Y["pct"].to_numpy()
    ind = (p <= 0.10) if side == "bottom" else (p >= 0.90)
    d24 = np.nan_to_num(p - Y["pct_prev24"].to_numpy())
    oi = Y["dloi24"].to_numpy()
    ls = Y["ls_z"].to_numpy()
    r = Y["r24z"].to_numpy()
    cols = [p, ind.astype(float), d24, np.nan_to_num(oi), np.isnan(oi).astype(float), np.nan_to_num(ls), np.isnan(ls).astype(float),
            np.clip(np.nan_to_num(r), -5, 5), Y["s"].to_numpy()]
    return np.column_stack(cols)


def nw_t(x: np.ndarray, lag: int) -> float:
    n = len(x)
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / math.sqrt(v / n)) if v > 0 else float("nan")


def forecast(P: pl.DataFrame) -> dict:
    from scipy.stats import norm
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    Y = P.filter((pl.col("t") >= T_IS0) & (pl.col("t") % (8 * H) == 0) & pl.col("pct").is_not_nan() & pl.col("pct_fut24").is_not_nan()).sort("t", "sym")
    t = Y["t"].to_numpy()
    bounds = [int(datetime(y, 1, 1, tzinfo=UTC).timestamp() * 1000) for y in (2023, 2024, 2025, 2026)] + [T_CUT, T_END + 1]
    res = {}
    for side in ("bottom", "top"):
        X = _design(Y, side)
        pf = Y["pct_fut24"].to_numpy()
        y = (pf <= 0.10) if side == "bottom" else (pf >= 0.90)
        cur = X[:, 1] > 0.5
        pm, pb = np.full(len(y), np.nan), np.full(len(y), np.nan)
        coefs = []
        for a, b in zip(bounds[:-1], bounds[1:], strict=True):
            tr = t + HZ * 4 * H < a                                   # purge: target window ends before the period
            te = (t >= a) & (t < b)
            mu, sd = X[tr].mean(0), X[tr].std(0)
            sd[sd == 0] = 1
            lr = LogisticRegression(C=1.0, max_iter=2000).fit((X[tr] - mu) / sd, y[tr])
            pm[te] = lr.predict_proba((X[te] - mu) / sd)[:, 1]
            p1, p0 = y[tr & cur].mean(), y[tr & ~cur].mean()
            pb[te] = np.where(cur[te], p1, p0)
            coefs.append({"from": str(datetime.fromtimestamp(a / 1000, UTC).date()), "coef": [float(c) for c in lr.coef_[0]], "markov": [float(p0), float(p1)]})
        o = {"coefs": coefs, "features": ["pct", "in_decile", "dpct24", "dloi24", "dloi24_na", "ls_z", "ls_z_na", "r24z", "s"]}
        for seg, (lo, hi) in (("llm_in_sample", (bounds[0], T_CUT)), ("clean_holdout", (T_CUT, T_END + 1))):
            m = (t >= lo) & (t < hi) & np.isfinite(pm)
            lm, lb = (pm[m] - y[m]) ** 2, (pb[m] - y[m]) ** 2
            dd = pl.DataFrame({"t": t[m], "d": lb - lm}).group_by("t").agg(pl.col("d").mean()).sort("t")["d"].to_numpy()
            tt = nw_t(dd, 6)
            ll = lambda p_, yy: float(-np.mean(yy * np.log(np.clip(p_, 1e-6, 1)) + (1 - yy) * np.log(np.clip(1 - p_, 1e-6, 1))))  # noqa: E731
            o[seg] = {"n": int(m.sum()), "n_times": int(len(dd)), "base_rate": float(y[m].mean()), "brier_model": float(lm.mean()), "brier_markov": float(lb.mean()),
                      "brier_skill_vs_markov": float(1 - lm.mean() / lb.mean()), "dm_t": tt, "p_one": float(1 - norm.cdf(tt)),
                      "auc_model": float(roc_auc_score(y[m], pm[m])), "auc_markov": float(roc_auc_score(y[m], pb[m])),
                      "logloss_model": ll(pm[m], y[m]), "logloss_markov": ll(pb[m], y[m])}
        res[side] = o
    return res


def verdict(o: dict) -> dict:
    I, Hh = o["llm_in_sample"], o["clean_holdout"]
    vi = "supports" if (I["brier_model"] < I["brier_markov"] and I["p_one"] < 0.05) else (
        "contradicts" if (I["brier_model"] > I["brier_markov"] and (1 - I["p_one"]) < 0.05) else "inconclusive")
    vh = "supports" if (Hh["brier_model"] < Hh["brier_markov"] and Hh["p_one"] < 0.05) else (
        "contradicts" if (Hh["brier_model"] > Hh["brier_markov"] and (1 - Hh["p_one"]) < 0.05) else "inconclusive")
    ov = "supports" if (vi == "supports" and vh == "supports") else ("contradicts" if vi == "contradicts" else "inconclusive")
    return {"verdict": ov, "llm_in_sample": vi, "clean_holdout": vh}


def run() -> dict:
    P = panel()
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "persistence": persistence(P), "forecast": forecast(P)}
    res["verdicts"] = {"H-FUNDR-F1": verdict(res["forecast"]["bottom"]), "H-FUNDR-F2": verdict(res["forecast"]["top"])}
    (OUT / "persist.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps({"verdicts": r["verdicts"], "pers": {k: r["persistence"][k] for k in ("f24_8h", "pct_8h", "dloi24_8h", "ls_z_8h", "acf_f24")},
                      "fc": {s: {g: {k: r["forecast"][s][g][k] for k in ("brier_model", "brier_markov", "dm_t", "auc_model", "auc_markov")}
                                 for g in ("llm_in_sample", "clean_holdout")} for s in ("bottom", "top")}}, indent=1, default=float))
