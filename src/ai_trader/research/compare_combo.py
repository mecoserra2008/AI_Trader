"""Equal-capital combo of spec A, VOLTF 4h grid and WKMMR F0 (1/3 each, each vol-matched to 10%); writes data/research/compare/combo_raw.json.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.compare_combo
"""
import json, numpy as np, pandas as pd
from ai_trader.research import compare_build as C
CUT = pd.Timestamp("2026-07-01")
sp = C.load_specs()["spec_a"]["r"]; vo = C.load_voltf()["r"]; wk = C.load_wkmmr()["r"]
raw = pd.DataFrame({"spec_a": sp, "voltf_ew4h": vo, "wkmmr_f0": wk})
vm = pd.DataFrame({k: C.vol_match(raw[k].dropna())[0] for k in raw}).reindex(raw.index)
def stats(r):
    r = r.dropna()
    if len(r) < 30 or r.std() == 0: return None
    eq = (1 + r).cumprod(); dd = eq / eq.cummax() - 1
    yrs = len(r) / 365
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    sh = r.mean() / r.std() * np.sqrt(365)
    # Newey-West t of mean (lag 7)
    x = r - r.mean(); n = len(x); L = 7
    g = [np.dot(x[k:], x[:n-k]) / n for k in range(L + 1)]
    lr = g[0] + 2 * sum((1 - k / (L + 1)) * g[k] for k in range(1, L + 1))
    t = r.mean() / np.sqrt(lr / n)
    return dict(start=str(r.index[0].date()), end=str(r.index[-1].date()), days=n, cagr=cagr, vol=r.std()*np.sqrt(365), sharpe=sh, nw_t=t,
                max_dd=dd.min(), calmar=(cagr / -dd.min()) if dd.min() < 0 else None, hit=(r > 0).mean())
out = {}
def book(name, df, start):
    d = df.loc[start:].copy()
    port = d.fillna(0.0).mean(axis=1)           # 1/3 of capital each; an absent sleeve's third sits in cash
    port = port[port.index >= start]
    res = {"portfolio": stats(port)}
    for k in d: res[k] = stats(d[k].dropna())
    res["corr"] = d.dropna().corr().round(3).to_dict()
    # same portfolio levered to 10% ex-ante vol
    pl10 = C.vol_match(port)[0]
    res["portfolio_10vol"] = stats(pl10)
    for seg, (a, b) in {"llm_in_sample": (None, CUT - pd.Timedelta(days=1)), "clean_holdout": (CUT, None)}.items():
        res[f"portfolio_{seg}"] = stats(port.loc[a:b])
    out[name] = res
    return port
first_all = vm.dropna(how="all").index[0]
p_full = book("full_period", vm, first_all)
first_wk = vm["wkmmr_f0"].dropna().index[0]
p_common = book("common_period", vm, first_wk)
print(json.dumps(out, indent=1, default=lambda v: round(float(v), 4)))
eq = pd.DataFrame({"portfolio": (1 + p_full).cumprod(), **{k: (1 + vm[k].loc[first_all:].fillna(0)).cumprod() for k in vm}})
eq["dd"] = eq["portfolio"] / eq["portfolio"].cummax() - 1
w = eq.resample("W-SUN").last()
rows = [{"date": str(i.date()), "series": c, "eq": round(float(w.loc[i, c]), 6)} for i in w.index for c in ["portfolio", "spec_a", "voltf_ew4h", "wkmmr_f0"]]
rows += [{"date": str(i.date()), "series": "portfolio_dd", "eq": round(float(w.loc[i, "dd"]), 6)} for i in w.index]
json.dump({"rows": rows, "stats": out}, open("data/research/compare/combo_raw.json", "w"), default=lambda v: round(float(v), 6))
