"""XVB runner: every tier x registered variant -> daily R; default trade tables; benchmarks (buy-and-hold intraday, ZAB),
random-entry null (Q1, N1), cost sensitivities, daily-bar bounds (tier D). Output: data/research/xvb/.

    python -m ai_trader.research.xvb.run [group ...]     groups: us tf crypto bounds (default: all)
"""

from __future__ import annotations

import gc
import json
import sys
import time

import numpy as np
import polars as pl

from ai_trader.research.xvb import data as X
from ai_trader.research.xvb import engine as E

OUT = X.OUT


def _rows(tier: dict, name: str, R: np.ndarray, n: np.ndarray | None = None) -> pl.DataFrame:
    return pl.DataFrame({"tier": [tier["name"]] * len(R), "variant": [name] * len(R), "date": tier["dates"],
                         "R": R.astype(float), "n": (n if n is not None else np.zeros(len(R), int)).astype(np.int32)})


def run_tier(t: dict, *, core_only: bool = False, default_only: bool = False, null: bool = False, extra_sens: list | None = None):
    out = []
    vs = [E.DEFAULT] if default_only else ([v for v in E.variants(t) if v.name.startswith("core_")] + [E.DEFAULT] if core_only else
                                           [E.DEFAULT] + E.variants(t))
    trades = None
    for v in vs:
        r = E.simulate(t, v, need_trades=(v.name == "default"))
        out.append(_rows(t, v.name, r["R"], r["n"]))
        if v.name == "default":
            tr = r["trades"]
            dd = np.array(t["dates"], dtype=object)
            trades = pl.DataFrame({"tier": [t["name"]] * len(tr), "date": list(dd[tr[:, 0].astype(int)]) if len(tr) else [],
                                   "side": tr[:, 1].astype(int), "R": tr[:, 2], "gross_R": tr[:, 3], "stopped": tr[:, 4] > 0,
                                   "entry_bar": tr[:, 5].astype(int), "net": tr[:, 6]})
            n_def = r["n"]
    if not default_only:
        out.append(_rows(t, "bh", E.buy_hold(t)))
        out.append(_rows(t, "zab", E.zab(t)))
    out.append(_rows(t, "sens_cost2x", E.simulate(t, E.with_cost(E.DEFAULT, cost_mult=2.0))["R"]))
    for s in extra_sens or []:
        out.append(_rows(t, f"sens_{s}", E.simulate(t, E.with_cost(E.DEFAULT, **{s: True}))["R"]))
    nul = None
    if null:
        nul = E.random_null(t, E.DEFAULT, n_def, draws=500)
    meta = {"name": t["name"], "days": len(t["dates"]), "first": str(t["dates"][0]), "last": str(t["dates"][-1]),
            "IS_days": int((t["seg"] == "IS").sum()), "HO_days": int((t["seg"] == "HO").sum()), "bar_len": t["bar_len"],
            "B": int(t["O"].shape[1]), "cut": t["cut"], "kind": t["kind"], "n_variants": len(vs),
            "atr14_mean": float(np.nanmean(t["atr"][14])), "cost": {k: (v if not isinstance(v, list) else "how-of-week")
                                                                     for k, v in t["cost"].items()}}
    if "median_turnover" in t:
        meta["median_turnover"] = t["median_turnover"]
    # vol regime labels for the report
    lab = pl.DataFrame({"tier": [t["name"]] * len(t["dates"]), "date": t["dates"], "vix_open": t["vix_open"],
                        "atr14": t["atr"][14], "atr_hi": t["atr_hi"]})
    return pl.concat(out), trades, nul, meta, lab


def save(name: str, daily, trades, nul, meta, lab):
    (OUT / "daily").mkdir(parents=True, exist_ok=True)
    daily.write_parquet(OUT / "daily" / f"{name}.parquet")
    if trades is not None:
        (OUT / "trades").mkdir(exist_ok=True)
        trades.write_parquet(OUT / "trades" / f"{name}.parquet")
    (OUT / "labels").mkdir(exist_ok=True)
    lab.write_parquet(OUT / "labels" / f"{name}.parquet")
    if nul is not None:
        (OUT / "null").mkdir(exist_ok=True)
        np.save(OUT / "null" / f"{name}.npy", nul)
    mf = OUT / "meta.json"
    m = json.loads(mf.read_text()) if mf.exists() else {}
    m[name] = meta
    mf.write_text(json.dumps(m, indent=1, default=str))
    print(name, meta["days"], meta["IS_days"], meta["HO_days"], f"{time.time() - T0:.0f}s", flush=True)


def group_us():
    vix = X.vix_open()
    specs = [("Q1", lambda: X.tier_yf("Q1", "QQQ", "1h", "QQQ", X.cost_cash(), vix), {"null": True}),
             ("I1", lambda: X.tier_yf("I1", "IVV", "1h", "IVV", X.cost_cash(), vix), {}),
             ("Q5", lambda: X.tier_yf("Q5", "QQQ", "5m", "QQQ", X.cost_cash(), vix), {"core_only": True}),
             ("NQ5", lambda: X.tier_yf("NQ5", "NQ=F", "5m", "^NDX", X.cost_fut(0.25, 2.0), vix), {"core_only": True}),
             ("E5", lambda: X.tier_yf("E5", "ES=F", "5m", "^SPX", X.cost_fut(0.25, 5.0), vix), {"core_only": True}),
             ("N1", lambda: _n1(vix), {"null": True, "extra_sens": ["cfd"]}),
             ("S1", lambda: X.tier_blackbull("S1", "SPX500", "^SPX", X.cost_fut(0.25, 5.0), vix), {})]
    for name, mk, kw in specs:
        t = mk()
        save(name, *run_tier(t, **kw))
        del t
        gc.collect()


def _n1(vix):
    t = X.tier_blackbull("N1", "NAS100", "^NDX", X.cost_fut(0.25, 2.0), vix)
    t["cost_cfd"] = X.cost_bps(0.5e-4, 0.0, 0.0, X.spread_how("NAS100"))
    return t


def group_tf():
    vix = X.vix_open()
    for sym, k in (("QQQUSDT", "k5"), ("TQQQUSDT", "k5"), ("NVDAUSDT", "k1")):
        t = X.tier_bybit_tf(f"TF_{sym}", sym, k, X.cost_bps(2.75e-4, 0.0, 2e-4), vix)
        save(t["name"], *run_tier(t))
        del t
        gc.collect()


def group_crypto():
    us = X.us_trading_days()
    for sym in X.CRYPTO:
        for od in ("C00", "CUS", "CUS1430"):
            t = X.tier_crypto(sym, od, None if od == "C00" else us)
            save(t["name"], *run_tier(t, default_only=(od == "CUS1430"), extra_sens=["maker"]))
            del t
            gc.collect()


def group_bounds():
    """Tier D: daily-bar best / worst-case bounds of the default rule (QQQ 1999-, ^NDX 1985-)."""
    res = []
    for sym, cost in (("QQQ", X.cost_cash()), ("^NDX", X.cost_fut(0.25, 2.0))):
        d = X.yf_daily(sym)
        day = d["day"].to_list()
        o, h, l, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
        a = X.wilder_atr(h, l, c, 14) / c
        a = np.r_[np.nan, a[:-1]]
        x, s = 0.5, 0.2
        out = {}
        for case in ("worst", "best"):
            R = np.zeros(len(c))
            for sg in (1, -1):
                lvl = o * (1 + sg * x * a)
                trig = (h >= lvl) if sg > 0 else (l <= lvl)
                gapt = (o >= lvl) if sg > 0 else (o <= lvl)
                fill = np.where(gapt, o, lvl)
                stop = lvl - sg * s * a * o
                if case == "worst":
                    hit = (l <= stop) if sg > 0 else (h >= stop)
                else:
                    hit = np.where(gapt, (l <= stop) if sg > 0 else (h >= stop), (c <= stop) if sg > 0 else (c >= stop))
                x_px = np.where(hit, stop, c)
                net = sg * np.log(x_px / fill) - X.side_cost(cost, fill, True) - X.side_cost(cost, x_px, hit)
                r = np.where(trig & np.isfinite(a) & (o > 0), net / (s * a), 0.0)
                R += np.where(np.isfinite(r), r, 0.0)
            out[case] = R
        res.append(pl.DataFrame({"tier": [f"D_{sym}"] * len(day), "date": day, "worst": out["worst"], "best": out["best"]}))
    (OUT / "daily").mkdir(parents=True, exist_ok=True)
    pl.concat(res).write_parquet(OUT / "daily" / "D_bounds.parquet")
    print("bounds done", flush=True)


def group_diag():
    """D-XVB-1 (post-hoc diagnostic): OHLC-path ordering at 1 minute on N1 / S1."""
    vix = X.vix_open()
    out = []
    for t in (_n1(vix), X.tier_blackbull("S1", "SPX500", "^SPX", X.cost_fut(0.25, 5.0), vix)):
        out.append(_rows(t, "diag_ohlc", E.simulate(t, E.V("diag_ohlc", order="ohlc"))["R"]))
        del t
        gc.collect()
    pl.concat(out).write_parquet(OUT / "daily" / "diag.parquet")
    print("diag done", flush=True)


T0 = time.time()

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    groups = sys.argv[1:] or ["us", "tf", "crypto", "bounds"]
    for g in groups:
        {"us": group_us, "tf": group_tf, "crypto": group_crypto, "bounds": group_bounds, "diag": group_diag}[g]()
