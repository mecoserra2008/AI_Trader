"""IX study 1: token quality ("shittiness") score S and H-IX-1..9.

    uv run python -m ai_trader.research.ix.quality build     # daily panel + factors + S -> data/research/ix/panel_daily.parquet
    uv run python -m ai_trader.research.ix.quality hourly    # 1h / 15m wide matrices from 1m (June+)
    uv run python -m ai_trader.research.ix.quality test      # H-IX-1..9 (prints, writes out/, returns rows for recording)

Factor definitions, eligibility and tests exactly as registered (research/hypotheses_pending/IX.yaml header + entries).
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from ai_trader.research.ix import common as C

FACT = ["PERS", "MOM30", "AGE", "TURN", "ILLIQ", "RV", "VOV", "DD"]
D0 = pd.Timestamp("2024-01-01", tz="UTC")


def _wide(field: str, frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.DataFrame({s: f[field] for s, f in frames.items()}).sort_index()


def build() -> pd.DataFrame:
    syms = C.syms()
    frames = {s: C.k1d(s) for s in syms}
    Cl, Hi, Lo, Tu = (_wide(k, frames) for k in ("close", "high", "low", "turnover"))
    Cl = Cl.astype(float)
    R = np.log(Cl / Cl.shift(1))
    # factors on bars (index = bar open day D, known at D + 1 day)
    pct1 = R.rank(axis=1, pct=True)
    nbars = Cl.notna().cumsum()
    F = {}
    F["PERS"] = -pct1.rolling(30, min_periods=20).mean()
    F["MOM30"] = -np.log(Cl / Cl.shift(30))
    F["TURN"] = -np.log(Tu.where(Tu > 0).rolling(30, min_periods=20).median())
    F["ILLIQ"] = np.log((R.abs() / Tu.where(Tu > 0)).rolling(30, min_periods=20).median().where(lambda x: x > 0))
    F["RV"] = np.log(R.rolling(30, min_periods=20).std())
    rng = np.log(np.log(Hi / Lo).where(Hi > Lo))
    F["VOV"] = rng.rolling(30, min_periods=20).std()
    F["DD"] = -np.log(Cl / Cl.rolling(180, min_periods=30).max())
    medturn = Tu.rolling(30, min_periods=20).median()
    # shift to decision day d (uses bars through d - 1)
    sh = lambda x: x.shift(1, freq="D")  # noqa: E731
    F = {k: sh(v) for k, v in F.items()}
    elig = sh((nbars >= 45) & (medturn >= 2e5))
    inst = C.instruments()
    days = elig.index
    age = pd.DataFrame(index=days, columns=syms, dtype=float)
    first = Cl.apply(lambda s: s.first_valid_index())
    for s in syms:
        lt = inst.get(s, {}).get("launchTime", 0)
        t0 = pd.to_datetime(lt, unit="ms", utc=True) if lt else first[s]
        if first[s] is not None and t0 > first[s]:
            t0 = first[s]
        dd = (days - t0).days.astype(float)
        age[s] = -np.log(np.clip(dd, 1, None))
    F["AGE"] = age
    # forward returns from decision d: bar d (1d), bars d .. d+6 (7d)
    fwd1 = R
    lc = np.log(Cl)
    fwd7 = lc.shift(-6) - lc.shift(1)
    back7 = lc.shift(1) - lc.shift(8)
    runup = np.log(Hi / Cl.shift(1))
    rows = []
    for d in days[(days >= D0)]:
        e = elig.loc[d].fillna(False).astype(bool) if d in elig.index else None
        if e is None or e.sum() < 20:
            continue
        ss = e.index[e.values]
        blk = {"date": d}
        df = pd.DataFrame({k: F[k].reindex([d]).iloc[0].reindex(ss) for k in FACT})
        df["fwd1"] = fwd1.reindex([d]).iloc[0].reindex(ss) if d in fwd1.index else np.nan
        df["fwd7"] = fwd7.reindex([d]).iloc[0].reindex(ss) if d in fwd7.index else np.nan
        df["back7"] = back7.reindex([d]).iloc[0].reindex(ss) if d in back7.index else np.nan
        df["runup24"] = runup.reindex([d]).iloc[0].reindex(ss) if d in runup.index else np.nan
        df["medturn"] = sh(medturn).reindex([d]).iloc[0].reindex(ss)
        df["sym"] = ss
        df["date"] = blk["date"]
        rows.append(df.reset_index(drop=True))
    P = pd.concat(rows, ignore_index=True)
    for k in FACT:
        P[k + "_p"] = P.groupby("date")[k].rank(pct=True)
    P["S"] = P[[k + "_p" for k in FACT]].mean(axis=1, skipna=False)
    P["dec"] = P.groupby("date")["S"].transform(lambda x: np.ceil(x.rank(pct=True) * 10).clip(1, 10))
    for h in ("fwd1", "fwd7"):
        P[h + "_rel"] = P[h] - P.groupby("date")[h].transform("mean")
    # funding 7d mean known at d
    fr = []
    for s in syms:
        f = C.funding(s)
        if f.empty:
            continue
        f = f.set_index("ts")["rate"]
        dd = f.resample("1D").sum()
        n = f.resample("1D").count()
        m7 = (dd.rolling(7, min_periods=7).sum() / n.rolling(7, min_periods=7).sum()).shift(1, freq="D")
        fsum = dd   # funding settled during day d (for P&L)
        fr.append(pd.DataFrame({"date": m7.index, "sym": s, "fund7": m7.values}).merge(
            pd.DataFrame({"date": fsum.index, "sym": s, "fund_day": fsum.values}), on=["date", "sym"], how="outer"))
    FR = pd.concat(fr, ignore_index=True)
    P = P.merge(FR, on=["date", "sym"], how="left")
    P["blk"] = C.block(P["date"])
    P.to_parquet(C.OUT / "panel_daily.parquet", compression="zstd", index=False)
    print(P.shape, P.date.min(), P.date.max(), P.groupby("blk").date.nunique().to_dict())
    return P


def hourly() -> None:
    """Wide 1h and 15m matrices (close at bar end, high, low, turnover) from 1m klines, June+."""
    cl, hi, lo, tu, c15, h15, o15 = {}, {}, {}, {}, {}, {}, {}
    for s in C.syms():
        d = C.k1m(s)
        if d.empty:
            continue
        h = d.resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last", "turnover": "sum"})
        q = d.resample("15min").agg({"open": "first", "high": "max", "close": "last"})
        cl[s], hi[s], lo[s], tu[s] = h.close.astype("float64"), h.high, h.low, h.turnover
        c15[s], h15[s], o15[s] = q.close, q.high, q.open
    out = C.OUT / "wide"
    out.mkdir(parents=True, exist_ok=True)
    for name, dct in (("h1_close", cl), ("h1_high", hi), ("h1_low", lo), ("h1_turn", tu), ("m15_close", c15),
                      ("m15_high", h15), ("m15_open", o15)):
        pd.DataFrame(dct).astype("float64").to_parquet(out / f"{name}.parquet", compression="zstd")
    print("wide done", len(cl))


# ------------------------------------------------------------------------------------------------------------- tests
def _ic_series(P: pd.DataFrame, x: str, y: str, min_n: int = 20) -> pd.Series:
    def f(g):
        g = g[[x, y]].dropna()
        return g[x].rank().corr(g[y].rank()) if len(g) >= min_n else np.nan
    return P.groupby("date").apply(f).dropna()


def _seg(s: pd.Series, lag: int) -> dict:
    b = C.block(s.index)
    out = {k: C.nw(s.values[b == k], lag) for k in ("ins", "disc", "val")}
    out["clean"] = C.nw(s.values[b != "ins"], lag)
    return out


def _intraday_ic(P: pd.DataFrame, step: str) -> pd.Series:
    W = C.OUT / "wide"
    cl = pd.read_parquet(W / "h1_close.parquet")
    if step == "4h":
        cl = cl[cl.index.hour % 4 == 3]          # 1h bars opening 03,07,.. close at 04,08,.. UTC
    # price at decision time t = close of the bar ending at t; bar index is open time -> t = idx + 1h
    px = cl.copy()
    px.index = px.index + pd.Timedelta(hours=1)
    fwd = np.log(px.shift(-1) / px)
    Sd = P.pivot_table(index="date", columns="sym", values="S")
    ics = {}
    for t in fwd.index:
        d = t.floor("D")
        if d not in Sd.index:
            continue
        s = Sd.loc[d].dropna()
        r = fwd.loc[t].reindex(s.index)
        ok = r.notna()
        if ok.sum() < 20:
            continue
        rr = r[ok] - r[ok].mean()
        ics[t] = s[ok].rank().corr(rr.rank())
    return pd.Series(ics).sort_index()


def _portfolio(P: pd.DataFrame) -> pd.DataFrame:
    hs = C.half_spread()
    rows = []
    prev_s: set = set()
    prev_l: set = set()
    for d, g in P.groupby("date"):
        g = g.dropna(subset=["S", "fwd1"])
        if len(g) < 20:
            continue
        short = g[g.dec == 10]
        r_s = np.expm1(short.fwd1).mean()
        r_l = np.expm1(g.fwd1).mean()
        cs = set(short.sym)
        cl = set(g.sym)
        # turnover: names entering / leaving, weight 1/n each side; cost per side = taker + half spread + floor
        cost = 0.0
        for nm in cs ^ prev_s:
            cost += (C.TAKER + hs.get(nm, 5) + C.SLIP_FLOOR) * 1e-4 / max(len(cs), 1)
        for nm in cl ^ prev_l:
            cost += (C.TAKER + hs.get(nm, 5) + C.SLIP_FLOOR) * 1e-4 / max(len(cl), 1)
        fs = short.fund_day.fillna(0).mean()   # short receives positive funding
        fl = g.fund_day.fillna(0).mean()       # long pays
        net = -r_s + r_l - cost + fs - fl
        rows.append({"date": d, "short_ret": -r_s, "long_ret": r_l, "cost": cost, "fund": fs - fl, "net": net,
                     "net_log": np.log1p(net), "n_short": len(cs), "n_univ": len(cl)})
        prev_s, prev_l = cs, cl
    return pd.DataFrame(rows).set_index("date")


def _ridge(P: pd.DataFrame, fit_end: pd.Timestamp, ev0: pd.Timestamp, ev1: pd.Timestamp) -> tuple[pd.Series, dict]:
    from sklearn.linear_model import Ridge
    cols = [k + "_p" for k in FACT]
    fit = P[(P.date >= D0) & (P.date < fit_end)].dropna(subset=cols + ["fwd1_rel"])
    X = fit[cols].values - 0.5
    y = fit["fwd1_rel"].values
    # purged 5-fold CV by month blocks (7-day purge on both sides of the test block)
    months = fit.date.dt.to_period("M").astype(str).values
    um = sorted(set(months))
    folds = np.array_split(np.arange(len(um)), 5)
    best, best_a = np.inf, 1.0
    for a in (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0):
        err = 0.0
        for fo in folds:
            tm = {um[i] for i in fo}
            te = np.isin(months, list(tm))
            t0, t1 = fit.date[te].min(), fit.date[te].max()
            tr = ~te & ((fit.date < t0 - pd.Timedelta(days=7)) | (fit.date > t1 + pd.Timedelta(days=7))).values
            m = Ridge(alpha=a).fit(X[tr], y[tr])
            err += ((m.predict(X[te]) - y[te]) ** 2).sum()
        if err < best:
            best, best_a = err, a
    m = Ridge(alpha=best_a).fit(X, y)
    ev = P[(P.date >= ev0) & (P.date < ev1)].dropna(subset=cols).copy()
    ev["score_r"] = -m.predict(ev[cols].values - 0.5)
    ic = _ic_series(ev, "score_r", "fwd1_rel")
    return ic, {"alpha": best_a, "coef": dict(zip(FACT, m.coef_.round(5).tolist()))}


def test() -> dict:
    P = pd.read_parquet(C.OUT / "panel_daily.parquet")
    P = P[P.date >= D0]
    res: dict = {}
    # H-IX-1 / 2
    ic1 = _ic_series(P, "S", "fwd1_rel")
    ic7 = _ic_series(P, "S", "fwd7_rel")
    res["H-IX-1"] = {"dir": "lt", "lag": 5, **_seg(ic1, 5)}
    res["H-IX-2"] = {"dir": "lt", "lag": 10, **_seg(ic7, 10)}
    # H-IX-3 / 4 intraday
    ic4 = _intraday_ic(P, "4h")
    ic1h = _intraday_ic(P, "1h")
    res["H-IX-3"] = {"dir": "lt", "lag": 6, **_seg(ic4, 6)}
    res["H-IX-4"] = {"dir": "lt", "lag": 24, **_seg(ic1h, 24)}
    # H-IX-5 portfolio
    pf = _portfolio(P)
    res["H-IX-5"] = {"dir": "gt", "lag": 5, **_seg(pf.net_log, 5)}
    for k in ("ins", "disc", "val", "clean"):
        b = C.block(pf.index)
        sel = (b != "ins") if k == "clean" else (b == k)
        x = pf.net_log[sel]
        res["H-IX-5"][k]["sharpe_ann"] = float(x.mean() / x.std() * np.sqrt(365)) if len(x) > 5 else np.nan
        res["H-IX-5"][k]["maxdd"] = float((x.cumsum() - x.cumsum().cummax()).min()) if len(x) else np.nan
        res["H-IX-5"][k]["short_leg_mean"] = float(pf.short_ret[sel].mean())
        res["H-IX-5"][k]["cost_mean"] = float(pf.cost[sel].mean())
        res["H-IX-5"][k]["fund_mean"] = float(pf.fund[sel].mean())
    # H-IX-6 persistence
    ic6 = _ic_series(P, "back7", "fwd7")
    res["H-IX-6"] = {"dir": "gt", "lag": 10, **_seg(ic6, 10)}
    # H-IX-7 squeeze tail
    P["ev"] = (P.runup24 >= np.log(1.15)).astype(float)
    g = P.dropna(subset=["runup24", "dec"]).groupby("date")
    diff = g.apply(lambda x: x.ev[x.dec == 10].mean() - x.ev[x.dec < 10].mean()).dropna()
    res["H-IX-7"] = {"dir": "gt", "lag": 5, **_seg(diff, 5)}
    for k in ("ins", "disc", "val"):
        q = P[P.blk == k].dropna(subset=["runup24"])
        res["H-IX-7"][k]["rate_d10"] = float(q.ev[q.dec == 10].mean())
        res["H-IX-7"][k]["rate_rest"] = float(q.ev[q.dec < 10].mean())
        res["H-IX-7"][k]["q99_d10"] = float(np.expm1(q.runup24[q.dec == 10].quantile(0.99)))
        res["H-IX-7"][k]["q99_rest"] = float(np.expm1(q.runup24[q.dec < 10].quantile(0.99)))
    # H-IX-8 ridge
    ic8v, fitv = _ridge(P, C.VAL, C.VAL, pd.Timestamp("2026-12-06", tz="UTC"))
    ic8i, fiti = _ridge(P, pd.Timestamp("2026-01-01", tz="UTC"), pd.Timestamp("2026-01-01", tz="UTC"), C.CUT)
    res["H-IX-8"] = {"dir": "lt_ridge", "lag": 5, "ins": C.nw(ic8i.values, 5), "val": C.nw(ic8v.values, 5),
                     "fit_val": fitv, "fit_ins": fiti}
    # H-IX-9 funding
    ic9 = _ic_series(P.dropna(subset=["fund7"]), "fund7", "fwd1_rel")
    res["H-IX-9"] = {"dir": "lt", "lag": 5, **_seg(ic9, 5)}
    # per-factor ICs (descriptive)
    fac = {}
    for k in FACT:
        s = _ic_series(P, k, "fwd1_rel")
        fac[k] = {b: C.nw(s.values[C.block(s.index) == b], 5)["mean"] for b in ("ins", "disc", "val")}
    res["factor_ic_1d"] = fac
    # outputs
    dec = P.dropna(subset=["fwd1_rel"]).groupby(["blk", "dec"]).agg(fwd1_rel_bp=("fwd1_rel", lambda x: 1e4 * x.mean()),
                                                                      fwd7_rel_bp=("fwd7_rel", lambda x: 1e4 * x.mean()),
                                                                      squeeze_rate=("ev", "mean"),
                                                                      runup24_q99=("runup24", lambda x: np.expm1(x.quantile(0.99))),
                                                                      n=("sym", "size")).reset_index()
    C.save_out("quality_deciles", dec)
    C.save_out("quality_ic_daily", pd.DataFrame({"date": ic1.index, "ic_1d": ic1.values}).merge(
        pd.DataFrame({"date": ic7.index, "ic_7d": ic7.values}), on="date", how="outer"))
    C.save_out("quality_portfolio", pf.reset_index())
    C.save_out("quality_tests", res)
    _runups(P)
    return res


def _runups(P: pd.DataFrame) -> None:
    """99th percentiles of max 15m / 1h / 4h / 24h run-ups per S decile on 1m-derived bars (June+); descriptive."""
    W = C.OUT / "wide"
    h15, o15 = pd.read_parquet(W / "m15_high.parquet"), pd.read_parquet(W / "m15_open.parquet")
    hh, cl = pd.read_parquet(W / "h1_high.parquet"), pd.read_parquet(W / "h1_close.parquet")
    r15 = np.log(h15 / o15).resample("1D").max()
    o1 = cl.shift(1)
    r1 = np.log(hh / o1).resample("1D").max()
    h4 = hh.rolling(4).max()
    r4 = np.log(h4 / cl.shift(4)).resample("1D").max()
    rows = []
    for name, M in (("15m", r15), ("1h", r1), ("4h", r4)):
        L = M.stack().rename("ru").reset_index()
        L.columns = ["date", "sym", "ru"]
        m = P[["date", "sym", "dec", "blk"]].merge(L, on=["date", "sym"])
        for (b, dd), g in m.groupby(["blk", "dec"]):
            rows.append({"window": name, "blk": b, "dec": dd, "q99": float(np.expm1(g.ru.quantile(0.99))),
                         "q999": float(np.expm1(g.ru.quantile(0.999))), "max": float(np.expm1(g.ru.max())), "n": len(g)})
    C.save_out("quality_runups", pd.DataFrame(rows))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build()
    elif cmd == "hourly":
        hourly()
    elif cmd == "test":
        r = test()
        print(json.dumps({k: {b: (v[b]["mean"], v[b]["t"]) for b in ("ins", "disc", "val", "clean") if isinstance(v, dict) and b in v and isinstance(v[b], dict) and "mean" in v[b]} for k, v in r.items() if k.startswith("H-")}, indent=1, default=float))
