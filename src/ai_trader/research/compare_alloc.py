"""Capital-sharing schemes for spec A, the VOLTF 4h grid and the WKMMR weekend MM (each sleeve vol-matched to 10% ex-ante on the
capital it is given). The MM only trades Fri 20:00 ET .. Sun 17:00 ET; its weekly P&L is booked on the Sunday.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.compare_alloc
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ai_trader.research import compare_build as C

CUT = pd.Timestamp("2026-07-01")


def sleeves() -> pd.DataFrame:
    raw = pd.DataFrame({"A": C.load_specs()["spec_a"]["r"], "V": C.load_voltf()["r"], "M": C.load_wkmmr()["r"]})
    return pd.DataFrame({k: C.vol_match(raw[k].dropna())[0] for k in raw}).reindex(raw.index)


def weekend(idx: pd.DatetimeIndex) -> np.ndarray:
    return np.isin(idx.day_of_week, [5, 6])   # Sat, Sun (UTC days the MM window covers)


def schemes(vm: pd.DataFrame) -> dict[str, pd.DataFrame]:
    idx = vm.index
    we = weekend(idx)
    w = {}
    one = np.ones(len(idx))
    w["S1 static 1/3 each"] = pd.DataFrame({"A": one / 3, "V": one / 3, "M": one / 3}, index=idx)
    w["S2 user: weekdays A/V 50/50, weekend MM 50% + A/V 25/25"] = pd.DataFrame(
        {"A": np.where(we, 0.25, 0.5), "V": np.where(we, 0.25, 0.5), "M": np.where(we, 0.5, 0.0)}, index=idx)
    w["S3 A/V 50/50 always, MM 50% overlay on weekends (margin)"] = pd.DataFrame(
        {"A": 0.5 * one, "V": 0.5 * one, "M": np.where(we, 0.5, 0.0)}, index=idx)
    w["S4 A/V 50/50, no MM"] = pd.DataFrame({"A": 0.5 * one, "V": 0.5 * one, "M": 0 * one}, index=idx)
    w["S5 spec A 100%"] = pd.DataFrame({"A": one, "V": 0 * one, "M": 0 * one}, index=idx)
    w["S6 weekdays A 100%, weekend A 50% + MM 50%"] = pd.DataFrame(
        {"A": np.where(we, 0.5, 1.0), "V": 0 * one, "M": np.where(we, 0.5, 0.0)}, index=idx)
    w["S7 spec A 100% always, MM 50% overlay on weekends (margin)"] = pd.DataFrame(
        {"A": one, "V": 0 * one, "M": np.where(we, 0.5, 0.0)}, index=idx)
    return w


def stats(r: pd.Series) -> dict | None:
    r = r.dropna()
    if len(r) < 30 or r.std() == 0:
        return None
    eq = (1 + r).cumprod()
    dd = eq / eq.cummax() - 1
    yrs = len(r) / 365
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(365)
    x = r - r.mean()
    n, lag = len(x), 7
    g = [np.dot(x[k:], x[: n - k]) / n for k in range(lag + 1)]
    lrv = g[0] + 2 * sum((1 - k / (lag + 1)) * g[k] for k in range(1, lag + 1))
    # max drawdown when the stream is rescaled ex post to 10% vol (for comparing schemes at equal risk only)
    r10 = r * (0.10 / vol)
    eq10 = (1 + r10).cumprod()
    return {"start": str(r.index[0].date()), "end": str(r.index[-1].date()), "days": n, "cagr": cagr, "vol": vol,
            "sharpe": r.mean() / r.std() * np.sqrt(365), "nw_t": r.mean() / np.sqrt(lrv / n), "max_dd": dd.min(),
            "calmar": cagr / -dd.min() if dd.min() < 0 else None, "max_dd_at_10vol": (eq10 / eq10.cummax() - 1).min(),
            "worst_week": r.resample("W-SUN").sum().min()}


def main() -> None:
    vm = sleeves()
    start_all = vm["A"].dropna().index[0]
    start_m = vm["M"].dropna().index[0]
    out, curves = {}, {}
    for name, w in schemes(vm).items():
        port = (vm.fillna(0.0) * w).sum(axis=1)
        for per, a in {"full": start_all, "common": start_m}.items():
            p = port.loc[a:]
            out[(name, per)] = stats(p)
            for seg, (s0, s1) in {"is": (None, CUT - pd.Timedelta(days=1)), "ho": (CUT, None)}.items():
                out[(name, f"{per}_{seg}")] = stats(p.loc[s0:s1])
            if per == "full":
                curves[name] = (1 + p).cumprod()
    rows = [{"scheme": k[0], "window": k[1], **v} for k, v in out.items() if v]
    pd.set_option("display.width", 250)
    df = pd.DataFrame(rows)
    for win in ("full", "common", "full_ho"):
        print(f"\n== {win}")
        print(df[df.window == win][["scheme", "cagr", "vol", "sharpe", "nw_t", "max_dd", "max_dd_at_10vol", "calmar", "worst_week"]]
              .round(3).to_string(index=False))
    eq = pd.DataFrame(curves).resample("W-SUN").last()
    crow = [{"date": str(i.date()), "scheme": c, "eq": round(float(eq.loc[i, c]), 6)} for i in eq.index for c in eq.columns if pd.notna(eq.loc[i, c])]
    src = open(__file__, encoding="utf-8").read()
    meta = [{"label": "compare_alloc.py", "value": src, "type": "code", "lang": "python"},
            {"label": "Inputs", "value": "compare_build loaders: spec A daily MTM, VOLTF 4h grid (exit-booked), WKMMR R* F0 weekly (booked Sunday); each vol-matched ex-ante to 10%"}]
    json.dump({"rows": crow, "meta": meta}, open(C.OUT / "alloc_curve.json", "w"))
    json.dump({"rows": [{k: (round(float(v), 6) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()} for r in rows], "meta": meta},
              open(C.OUT / "alloc_stats.json", "w"))


if __name__ == "__main__":
    main()
