"""METALS payer tests (registered 2c6351b): H-METALS-8 (hedging pressure: trend P&L when the trend takes the other side of
the producer/merchant COT flow of the prior 4 reports) and H-METALS-9 (time-series momentum predictive slope).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name metals_y -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.metals.payer      # after sleeve core -> data/research/metals/payer.json

Returns: r_t = (adj_t - adj_{t-1}) / close_{t-1} (Panama-adjusted change over the raw front-contract close), log1p;
sigma = EWMA (lambda 0.94) of squared log returns, lagged one session (known at decision time).
H-METALS-8 window: from the close of the first session after the COT release to the close 5 sessions later (COMEX settles
before the 15:30 ET release, so the release-day close is not tradable on the report).
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from scipy.stats import norm

from ai_trader.research.metals import common as C


def log_returns() -> pd.DataFrame:
    from ai_trader.research.trendsr import data as D

    out = {}
    for m in C.METALS:
        f = D.roll_frame(m, mode="cal")
        r = (f["adj"].diff() / f["close"].shift(1)).clip(lower=-0.95)
        out[m] = np.log1p(r)
    return pd.DataFrame(out).sort_index()


def ewma_sigma(r: pd.Series, lam: float = 0.94) -> pd.Series:
    v = (r.fillna(0.0) ** 2).ewm(alpha=1 - lam, adjust=False).mean()
    return np.sqrt(v).shift(1).where(r.notna().cumsum() > 20)


def clustered_ols(y: np.ndarray, x: np.ndarray, groups: np.ndarray) -> dict:
    import statsmodels.api as sm

    X = sm.add_constant(np.asarray(x, float))
    m = sm.OLS(np.asarray(y, float), X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(groups)[0]})
    b, t = float(m.params[1]), float(m.tvalues[1])
    return {"n": int(len(y)), "clusters": int(len(np.unique(groups))), "b": b, "t": t, "p_pos": float(1 - norm.cdf(t)), "p_neg": float(norm.cdf(t)),
            "a": float(m.params[0])}


def verdict(is_: dict, ho: dict, alpha: float = 0.15) -> dict:
    sup = is_["b"] > 0 and is_["p_pos"] < alpha and ho.get("b", -1) > 0
    con = is_["b"] < 0 and is_["p_neg"] < alpha and ho.get("b", 1) < 0
    seg = lambda d: ("supports" if (d.get("b", 0) > 0 and d.get("p_pos", 1) < alpha) else
                     ("contradicts" if (d.get("b", 0) < 0 and d.get("p_neg", 1) < alpha) else "inconclusive"))
    return {"verdict": "supports" if sup else ("contradicts" if con else "inconclusive"), "llm_in_sample": seg(is_), "clean_holdout": seg(ho)}


def hedger_panel(R: pd.DataFrame, SIG: pd.DataFrame) -> pd.DataFrame:
    cot = pd.read_parquet(C.ROOT / "data" / "research" / "cotx" / "panel.parquet", columns=["ticker", "report", "release", "H_noi"])
    rows = []
    for m, tk in C.COT_METALS.items():
        c = cot[cot.ticker == tk].dropna(subset=["H_noi"]).sort_values("report").reset_index(drop=True)
        c["dH4"] = c["H_noi"].diff(4)
        r = R[m].dropna()
        sig = SIG[m].reindex(r.index).ffill()
        sd = ewma_sigma(r)
        dates = r.index.to_numpy()
        cum = np.r_[0.0, np.cumsum(r.to_numpy())]
        for _, q in c.dropna(subset=["dH4"]).iterrows():
            rel = np.datetime64(pd.Timestamp(q.release))
            k_last = np.searchsorted(dates, rel, side="right") - 1      # last session <= release date
            e = k_last + 1                                               # first session after the release
            if k_last < 0 or e + 5 >= len(dates):
                continue
            s = np.sign(sig.iloc[k_last])
            if not np.isfinite(s) or s == 0 or not np.isfinite(sd.iloc[e]) or sd.iloc[e] <= 0:
                continue
            ret5 = cum[e + 6] - cum[e + 1]                               # sessions e+1 .. e+5 (close e -> close e+5)
            rows.append({"metal": m, "release": pd.Timestamp(q.release), "s": s, "dH4": q.dH4, "aligned": float(s * -q.dH4 > 0),
                         "y": float(s * ret5 / (sd.iloc[e] * math.sqrt(5))), "week": pd.Timestamp(q.release).to_period("W-SAT").start_time})
    return pd.DataFrame(rows)


def tsmom_panel(R: pd.DataFrame) -> pd.DataFrame:
    grid = R.index
    rows = []
    starts = np.arange(252, len(grid) - 21, 21)
    for m in C.METALS:
        r = R[m]
        sd = ewma_sigma(r.dropna()).reindex(grid)
        cum = np.r_[0.0, np.cumsum(r.fillna(0.0).to_numpy())]
        have = r.notna().to_numpy()
        for t0 in starts:
            if have[t0 - 252:t0].sum() < 230 or have[t0:t0 + 21].sum() < 18 or not np.isfinite(sd.iloc[t0]) or sd.iloc[t0] <= 0:
                continue
            past = cum[t0] - cum[t0 - 252]
            fut = cum[t0 + 21] - cum[t0]
            if past == 0:
                continue
            rows.append({"metal": m, "t0": grid[t0], "end": grid[t0 + 20], "x": float(np.sign(past)), "y": float(fut / (sd.iloc[t0] * math.sqrt(21))),
                         "period": int(t0)})
    return pd.DataFrame(rows)


def run() -> dict:
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds")}
    R = log_returns()
    SIG = pd.read_parquet(C.OUT / "signal.parquet")
    hp = hedger_panel(R, SIG)
    hp.to_parquet(C.OUT / "payer_hedger.parquet")
    h8 = {}
    for sname, sel in (("llm_in_sample", hp.release < C.CUT), ("clean_holdout", hp.release >= C.CUT)):
        d = hp[sel]
        h8[sname] = clustered_ols(d.y, d.aligned, d.week.astype(str)) if len(d) > 10 and d.aligned.nunique() == 2 else {"n": int(len(d))}
        h8[sname]["mean_y_aligned"] = float(d.y[d.aligned == 1].mean()) if len(d) else None
        h8[sname]["mean_y_not"] = float(d.y[d.aligned == 0].mean()) if len(d) else None
        h8[sname]["share_aligned"] = float(d.aligned.mean()) if len(d) else None
        h8[sname]["per_metal"] = {m: (clustered_ols(g.y, g.aligned, g.week.astype(str)) if len(g) > 10 and g.aligned.nunique() == 2 else {"n": int(len(g))})
                                  for m, g in d.groupby("metal")}
    # sign agreement of trend with hedger flow (descriptive): does the trend usually sit opposite hedgers' added positions?
    h8["corr_s_minus_dH4_IS"] = float(np.corrcoef(hp[hp.release < C.CUT].s, -hp[hp.release < C.CUT].dH4)[0, 1])
    h8["verdict"] = verdict(h8["llm_in_sample"], h8["clean_holdout"])
    res["H-METALS-8"] = h8
    tp = tsmom_panel(R)
    tp.to_parquet(C.OUT / "payer_tsmom.parquet")
    h9 = {}
    for sname, sel in (("llm_in_sample", tp.end < C.CUT), ("clean_holdout", tp.t0 >= C.CUT)):
        d = tp[sel]
        h9[sname] = clustered_ols(d.y, d.x, d.period) if len(d) > 10 and d.x.nunique() == 2 else {"n": int(len(d))}
        if len(d):
            h9[sname]["mean_y_x_pos"] = float(d.y[d.x > 0].mean()) if (d.x > 0).any() else None
            h9[sname]["mean_y_x_neg"] = float(d.y[d.x < 0].mean()) if (d.x < 0).any() else None
            h9[sname]["mean_signed"] = float((d.x * d.y).mean())
        h9[sname]["per_metal"] = {m: (clustered_ols(g.y, g.x, g.period) if len(g) > 10 and g.x.nunique() == 2 else {"n": int(len(g))}) for m, g in d.groupby("metal")}
    h9["verdict"] = verdict(h9["llm_in_sample"], h9["clean_holdout"])
    res["H-METALS-9"] = h9
    (C.OUT / "payer.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = run()
    for k in ("H-METALS-8", "H-METALS-9"):
        v = r[k]
        print(k, v["verdict"], {s: {a: v[s].get(a) for a in ("n", "clusters", "b", "t", "p_pos", "mean_y_aligned", "mean_y_not", "share_aligned", "mean_signed")} for s in ("llm_in_sample", "clean_holdout")})
        print("  per metal IS", {m: (round(x.get("b", float("nan")), 3), round(x.get("t", float("nan")), 2)) for m, x in v["llm_in_sample"]["per_metal"].items()})
    print(r["H-METALS-8"]["corr_s_minus_dH4_IS"])
