"""INTAKE1 / X4: Podhajsky intraday volatility breakout, full rules (research/programs/external_strategies.md X4).

Rule (registered in research/hypotheses_pending/INTAKE1.yaml): ATR(5) daily (known at t-1, % of prior close) scaled to the
session open; buy-stop at open + 0.4 ATR, sell-stop at open - 0.4 ATR; stop-loss 0.4 ATR = back at the open, all day;
one long and one short attempt per day; exit at stop or session close. Worst-case intrabar ordering. R = stop distance.
Engine: the registered XVB engine (src/ai_trader/research/xvb/engine.py) with x = s = 0.4, n = 5.

    python -m ai_trader.research.intake1.x4 [group ...]    groups: m1 m5 h1 crypto
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.xvb import data as X
from ai_trader.research.xvb import engine as E

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "intake1" / "x4"
EXT1 = ROOT / "data" / "raw" / "ext" / "intake1"
NS = (3, 5, 7, 10, 14, 20, 50)
GRID = [(n, x) for n in (3, 5, 7, 10) for x in (0.3, 0.4, 0.5)]
PRIMARY = (5, 0.4)


def daily_tab(path: Path) -> tuple[dict, pd.DataFrame]:
    d = X.daily_frame(pl.read_parquet(path))
    day = d["day"].to_list()
    o, h, l, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
    tab = X.atr_table(day, o, h, l, c, ns=NS)
    df = pd.DataFrame({"o": o, "h": h, "l": l, "c": c}, index=day)
    return tab, df


def filters(tab: dict, df: pd.DataFrame) -> dict:
    """Pre-declared X4 filters, known at the open of day t (values from days <= t-1).
    F1 (primary, 'skip low vol'): ATR5% (t-1) >= the 1/3 quantile of the previous 252 values (>= 126 needed).
    F2 (alternative, compression / NR7): the prior day's range (H - L) is the smallest of the last 7 days."""
    s = pd.Series(tab[5]).sort_index()
    q = s.rolling(252, min_periods=126).quantile(1 / 3).shift(1)
    f1 = {k: bool(np.isfinite(q[k]) and s[k] >= q[k]) for k in s.index}
    rng = (df["h"] - df["l"])
    nr7 = (rng <= rng.rolling(7).min()).shift(1)      # yesterday's range is the 7-day minimum, used today
    f2 = {k: bool(v) if v == v else False for k, v in nr7.items()}
    return {"F1": f1, "F2": f2}


def attach(t: dict, tab: dict, flt: dict) -> dict:
    for n in NS:
        t["atr"][n] = X._lookup(t["dates"], tab[n])
    t["flt"] = {k: np.array([m.get(d, False) for d in t["dates"]]) for k, m in flt.items()}
    return t


def tier_bb(name: str, sym: str, daily_path: Path, cost: dict) -> dict:
    """BlackBull 1m RTH (09:30-16:00 ET) session matrices; ATR from the proxy ETF / index daily RTH bars."""
    tab, df = daily_tab(daily_path)
    d = pl.read_parquet(X.BB / sym / "m1.parquet")
    ms = d["time_utc"].cast(pl.Datetime("ms")).dt.epoch("ms").to_numpy()
    dates, M = X._to_matrix(ms, {"O": d["open"].to_numpy(), "H": d["high"].to_numpy(), "L": d["low"].to_numpy(),
                                 "C": d["close"].to_numpy(), "V": d["tick_volume"].to_numpy().astype(float)}, 1, 570, 390)
    t = X._finish(name, dates, M, 1, 390, tab, "", cost, "us", 252, None, min_cov=0.95)
    return attach(t, tab, filters(tab, df))


def tier_etf(name: str, sym: str, iv: str) -> dict:
    tab, df = daily_tab(EXT1 / f"{sym}_1d.parquet")
    d = pl.read_parquet(EXT1 / f"{sym}_{iv}.parquet").drop_nulls(["open", "high", "low", "close"])
    d = d.with_columns(pl.col("ts").dt.epoch("ms").alias("ms")).sort("ms").unique("ms", keep="last").sort("ms")
    bl = {"1h": 60, "5m": 5}[iv]
    L = 420 if bl == 60 else 390
    dates, M = X._to_matrix(d["ms"].to_numpy(), {"O": d["open"].to_numpy(), "H": d["high"].to_numpy(), "L": d["low"].to_numpy(),
                                                 "C": d["close"].to_numpy(), "V": d["volume"].to_numpy().astype(float)}, bl, 570, L)
    t = X._finish(name, dates, M, bl, L if bl == 60 else 390, tab, "", X.cost_cash(), "us", 252, None, min_cov=0.85, cut_min=360)
    return attach(t, tab, filters(tab, df))


def tier_cus(sym: str, us: set) -> dict:
    t = X.tier_crypto(sym, "CUS", us)
    # recompute the extra ATR lengths on the same 24 h windows (tier_crypto computed 5 / 14 / 20 only)
    ms, A = X.binance_1m(sym)
    starts = X._ny_open_ms(t["dates"], 570)
    i0 = ((starts - ms[0]) // 60_000).astype(np.int64)
    ok = (i0 >= 0) & (i0 < len(ms) - 1440)
    o = np.array([A["O"][i] if k else np.nan for i, k in zip(i0, ok, strict=True)])
    h = np.array([np.nanmax(A["H"][i:i + 1440]) if k else np.nan for i, k in zip(i0, ok, strict=True)])
    l = np.array([np.nanmin(A["L"][i:i + 1440]) if k else np.nan for i, k in zip(i0, ok, strict=True)])
    c = np.array([X._lastv(A["C"][i:i + 1440]) if k else np.nan for i, k in zip(i0, ok, strict=True)])
    del A, ms
    # NOTE: windows are rebuilt only for the tier's kept days; ATR over kept-day windows (US trading days), as XVB CUS
    tab = X._atr_table_windows(t["dates"], starts, o, h, l, c, ns=NS)
    df = pd.DataFrame({"o": o, "h": h, "l": l, "c": c}, index=t["dates"])
    # the window ending at open_t is the previous US-day window: shift so day t sees window t-1
    dfp = df.shift(0)
    return attach(t, tab, filters(tab, dfp))


def run_variant(t: dict, n: int, x: float, filt: str | None = None, order: str = "worst", cost_mult: float = 1.0,
                need_trades: bool = False) -> dict:
    a_keep = t["atr"][n]
    if filt is not None:
        t["atr"][n] = np.where(t["flt"][filt], a_keep, np.nan)
    try:
        r = E.simulate(t, E.V(f"n{n}_x{x}", x=x, s=x, n=n, order=order, cost_mult=cost_mult), need_trades=need_trades)
    finally:
        t["atr"][n] = a_keep
    return r


def run_tier(t: dict, *, null: bool = False, ohlc: bool = False) -> tuple[pl.DataFrame, pl.DataFrame | None, np.ndarray | None, dict]:
    rows = []

    def add(name, R, n):
        rows.append(pl.DataFrame({"tier": [t["name"]] * len(R), "variant": [name] * len(R), "date": t["dates"],
                                  "seg": list(t["seg"]), "R": R.astype(float), "n": n.astype(np.int32)}))

    trades = None
    for n, x in GRID:
        r = run_variant(t, n, x, need_trades=(n, x) == PRIMARY)
        add(f"n{n}_x{x}", r["R"], r["n"])
        if (n, x) == PRIMARY:
            tr = r["trades"]
            dd = np.array(t["dates"], dtype=object)
            trades = pl.DataFrame({"tier": [t["name"]] * len(tr), "date": list(dd[tr[:, 0].astype(int)]) if len(tr) else [],
                                   "side": tr[:, 1].astype(int), "R": tr[:, 2], "gross_R": tr[:, 3], "stopped": tr[:, 4] > 0,
                                   "entry_bar": tr[:, 5].astype(int)})
            n_def = r["n"]
            gross = np.zeros(len(t["dates"]))
            if len(tr):
                np.add.at(gross, tr[:, 0].astype(int), tr[:, 3])
            add("gross", gross, r["n"])
    for f in ("F1", "F2"):
        r = run_variant(t, *PRIMARY, filt=f)
        add(f"filt_{f}", r["R"], r["n"])
    r = run_variant(t, *PRIMARY, cost_mult=2.0)
    add("cost2x", r["R"], r["n"])
    if ohlc:
        r = run_variant(t, *PRIMARY, order="ohlc")
        add("ohlc", r["R"], r["n"])
    nul = None
    if null:
        nul = E.random_null(t, E.V("p", x=PRIMARY[1], s=PRIMARY[1], n=PRIMARY[0]), n_def, draws=500, seed=20261224)
    meta = {"name": t["name"], "days": len(t["dates"]), "first": str(t["dates"][0]), "last": str(t["dates"][-1]),
            "IS_days": int((t["seg"] == "IS").sum()), "HO_days": int((t["seg"] == "HO").sum()), "bar_len": t["bar_len"],
            "atr5_mean": float(np.nanmean(t["atr"][5])),
            "F1_share": float(np.mean(t["flt"]["F1"])), "F2_share": float(np.mean(t["flt"]["F2"]))}
    return pl.concat(rows), trades, nul, meta


T0 = time.time()


def save(name, daily, trades, nul, meta):
    (OUT / "daily").mkdir(parents=True, exist_ok=True)
    daily.write_parquet(OUT / "daily" / f"{name}.parquet")
    if trades is not None:
        (OUT / "trades").mkdir(exist_ok=True)
        trades.write_parquet(OUT / "trades" / f"{name}.parquet")
    if nul is not None:
        (OUT / "null").mkdir(exist_ok=True)
        np.save(OUT / "null" / f"{name}.npy", nul)
    mf = OUT / "meta.json"
    m = json.loads(mf.read_text()) if mf.exists() else {}
    m[name] = meta
    mf.write_text(json.dumps(m, indent=1, default=str))
    print(name, meta["days"], meta["IS_days"], meta["HO_days"], f"{time.time() - T0:.0f}s", flush=True)


M1 = [("N1", "NAS100", X.EXT / "IDX_NDX_1d.parquet", X.cost_fut(0.25, 2.0)),
      ("S1", "SPX500", X.EXT / "IDX_SPX_1d.parquet", X.cost_fut(0.25, 5.0)),
      ("G1", "XAUUSD", EXT1 / "GLD_1d.parquet", X.cost_fut(0.10, 10.0)),
      ("O1", "USOIL.F", EXT1 / "USO_1d.parquet", X.cost_fut(0.01, 100.0))]
ETFS = ["QQQ", "IWM", "GLD", "USO", "DIA", "IVV"]


def group_m1():
    for name, sym, dp, cost in M1:
        t = tier_bb(name, sym, dp, cost)
        save(name, *run_tier(t, null=True))
        del t
        gc.collect()


def group_m5():
    for s in ETFS:
        t = tier_etf(f"E5_{s}", s, "5m")
        save(t["name"], *run_tier(t))
        del t
        gc.collect()


def group_h1():
    for s in ETFS:
        t = tier_etf(f"E1h_{s}", s, "1h")
        save(t["name"], *run_tier(t, ohlc=True))
        del t
        gc.collect()


def group_crypto():
    us = X.us_trading_days()
    for sym in X.CRYPTO:
        t = tier_cus(sym, us)
        save(f"CUS_{sym}", *run_tier(t, null=sym in ("BTCUSDT", "ETHUSDT")))
        del t
        gc.collect()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for g in sys.argv[1:] or ["m1", "m5", "h1", "crypto"]:
        {"m1": group_m1, "m5": group_m5, "h1": group_h1, "crypto": group_crypto}[g]()
