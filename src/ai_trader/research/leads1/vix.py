"""H-LEADS1-VI1 (VIX9D > VIX3M indicator -> next-7d ETH RV beyond own log-HAR, Binance 2017-09 .. 2021-02, dates XMACRO
never used) and the later read H-LEADS1-VI1L (BTC + ETH, HAR + DVOL, 2027 origins; refuses before 2028-01-18).
Block LEADS1, registered 390f270.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 \
        --name leads1_vi1 -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.leads1.vix
"""

from __future__ import annotations

import json
import random
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

from ai_trader.research.leads1 import common as L
from ai_trader.research.xmacro import common as XC
from ai_trader.research.xmacro import data as XD

HAR3 = ["lrv1", "lrv7", "lrv30"]
VI1_END = pd.Timestamp("2021-03-01", tz="UTC")           # last target end
VI1L_DATES = (pd.Timestamp("2027-01-04"), pd.Timestamp("2027-12-31"))
MIN_INVERTED = 10


def grid_from_bars(df: pd.DataFrame, sym: str) -> XD.Grid:
    """xmacro.data.grid_1h's construction on an already-read bars frame (any venue)."""
    df = df.sort_values("close_ts").reset_index(drop=True)
    ct = XC.to_ms(df["close_ts"])
    kt = XC.to_ms(df["known_ts"]).astype(float)
    hh = ct // XC.HOUR_MS
    assert np.all(ct % XC.HOUR_MS == 0), "1h close_ts not hour-aligned"
    h0, h1 = int(hh.min()), int(hh.max())
    n = h1 - h0 + 1
    close = np.full(n, np.nan)
    known = np.full(n, np.nan)
    close[hh - h0] = df["close"].to_numpy(dtype=float)
    known[hh - h0] = kt
    r = np.full(n, np.nan)
    r[1:] = np.log(close[1:] / close[:-1])
    ok = np.isfinite(r)
    return XD.Grid(sym, h0, close, known, np.cumsum(np.where(ok, r * r, 0.0)), np.cumsum(ok.astype(np.int64)))


def binance_eth(lk, as_of: datetime = L.AS_OF) -> tuple[pd.DataFrame, XD.Grid]:
    df = lk.read_asof("bars", as_of, symbols=["ETHUSDT"], filters={"venue": "binance", "price_type": "last", "freq": "1h"},
                      columns=["symbol", "event_ts", "close_ts", "close", "known_ts"]).to_pandas()
    return df, grid_from_bars(df, "ETHUSDT")


def stamps(vix: pd.DataFrame, vix9: pd.DataFrame, vix3m: pd.DataFrame, d0: pd.Timestamp, d1: pd.Timestamp) -> pd.DataFrame:
    """US-close origins S = D 22:00 UTC for dates D in [d0, d1] with VIX, VIX9D and VIX3M closes (all known by S)."""
    rows = []
    for dte in vix.index:
        if dte < d0 or dte > d1 or dte not in vix9.index or dte not in vix3m.index:
            continue
        S = (dte + pd.Timedelta(hours=22)).tz_localize("UTC")
        k = max(vix.loc[dte, "known_ts"], vix9.loc[dte, "known_ts"], vix3m.loc[dte, "known_ts"])
        assert k <= S, "VIX close known after the stamp"
        v9, v3 = float(vix9.loc[dte, "close"]), float(vix3m.loc[dte, "close"])
        rows.append({"S": S, "date": dte, "ts": float(np.log(v9 / v3)), "inv": float(v9 > v3), "vix_known": k})
    return pd.DataFrame(rows)


def har_rows(st: pd.DataFrame, g: XD.Grid, asset: str, horizon_h: int = 168) -> pd.DataFrame:
    """Own log-HAR inputs (no DVOL) known by S and the next-h target, as xmacro.xmac3.crypto_features."""
    rows = []
    for rec in st.to_dict("records"):
        sm = int(XC.to_ms([rec["S"]])[0])
        e = sm - XC.HOUR_MS
        r1, r7, r30 = g.rv(e - 24 * XC.HOUR_MS, e), g.rv(e - 168 * XC.HOUR_MS, e), g.rv(e - 720 * XC.HOUR_MS, e)
        if not all(np.isfinite([r1, r7, r30])) or min(r1, r7, r30) <= 0:
            continue
        kn = g.known_at(e)
        assert np.isfinite(kn) and kn <= sm, "input known after the stamp"
        y = g.rv(sm, sm + horizon_h * XC.HOUR_MS)
        if not (np.isfinite(y) and y > 0):
            continue
        rows.append({**rec, "asset": asset, "lrv1": np.log(r1), "lrv7": np.log(r7 / 7.0), "lrv30": np.log(r30 / 30.0),
                     "rv": y * 24.0 / horizon_h, "y": np.log(y * 24.0 / horizon_h), "known_in_ms": kn})
    t = pd.DataFrame(rows)
    if len(t):
        t["seg"] = "llm_in_sample"
        t["t"] = t["S"]
    return t


def pit_check(df: pd.DataFrame, lk, n: int = 12, seed: int = 20261229) -> dict:
    """D-LEADS1-0 (vi): Binance ETH 1h closes equal Lake.read_asof at a stamp 1 h after the bar close; known_ts <= stamp."""
    rng = random.Random(seed)
    sub = df[(df["close_ts"] < pd.Timestamp("2021-03-01", tz="UTC"))]
    idx = rng.sample(range(len(sub)), n)
    rows = []
    for i in idx:
        r = sub.iloc[i]
        ev = r["event_ts"].to_pydatetime()
        stamp = r["close_ts"].to_pydatetime() + timedelta(hours=1)
        x = lk.read_asof("bars", stamp, symbols=["ETHUSDT"], start=ev, end=ev + timedelta(seconds=1),
                         filters={"venue": "binance", "price_type": "last", "freq": "1h"})
        ok = x.height == 1
        rows.append({"event_ts": str(ev), "close": float(r["close"]), "read_asof": float(x["close"][0]) if ok else None,
                     "known_minus_close_s": (r["known_ts"] - r["close_ts"]).total_seconds(), "equal": bool(ok and float(x["close"][0]) == float(r["close"]))})
    return {"rows": rows, "pass": all(r["equal"] and r["known_minus_close_s"] <= 3600 for r in rows)}


def run() -> dict:
    from ai_trader.research.xmacro import xmac3
    from ai_trader.storage.lake import Lake

    lk = Lake()
    t0 = datetime.now(timezone.utc)
    vix, vix9, vix3m = XD.load_vix("VIX"), XD.load_vix("VIX9D"), XD.load_vix("VIX3M")
    df, g = binance_eth(lk)
    res = {"ts": t0.isoformat(timespec="seconds"), "binance_eth_first": str(df["close_ts"].min()), "pit": pit_check(df, lk)}
    if not res["pit"]["pass"]:
        res["stopped"] = "D-LEADS1-0 (vi) Binance ETH failed: VI1 not tested"
        L.write_json("vi1.json", res)
        return res
    st = stamps(vix, vix9, vix3m, pd.Timestamp("2017-08-01"), pd.Timestamp("2021-02-28"))
    t = har_rows(st, g, "ETH")
    t = t[t["S"] + pd.Timedelta(hours=168) <= VI1_END].reset_index(drop=True)
    assert (t["known_in_ms"].to_numpy() <= XC.to_ms(t["S"])).all()
    t.to_parquet(L.guard(L.OUT / "vi1_rows.parquet"))
    res["sample"] = {"origins": int(len(t)), "first": str(t["S"].min()), "last": str(t["S"].max()),
                     "inverted_share": float(t["inv"].mean()), "inverted_dates": int(t["inv"].sum()),
                     "inverted_years": {int(y): int(v) for y, v in t.groupby(t["S"].dt.year)["inv"].sum().items()}}
    r = XC.dk_slope(t, "y", HAR3, "inv", "asset", "S", 7)
    v = L.seg_verdict(r["slope"], r["p_gt"], r["p_lt"], sign=1)
    res["H-LEADS1-VI1"] = {"llm_in_sample": r, "verdict": {"llm_in_sample": v}}
    print("VI1", json.dumps(L.jsonable(res["H-LEADS1-VI1"])), flush=True)
    # information (no verdict)
    res["info"] = {"continuous_ts": XC.dk_slope(t, "y", HAR3, "ts", "asset", "S", 7),
                   "lag10": XC.dk_slope(t, "y", HAR3, "inv", "asset", "S", 10)}
    P = xmac3.forecasts(t, {"B": HAR3, "A": HAR3 + ["inv"]}, 168, 250)
    res["info"]["dm_inv_vs_har"] = xmac3.dm_block(P, "A", "B", 7, assets=("ETH",))["llm_in_sample"]
    res["elapsed_s"] = (datetime.now(timezone.utc) - t0).total_seconds()
    L.write_json("vi1.json", res)
    return res


# ------------------------------------------------------------------------------------------------- later read VI1L
def build_later(as_of: datetime) -> pd.DataFrame:
    from ai_trader.research.xmacro import xmac3

    lk = XD.lake()
    grids = {s: XD.grid_1h(s, lk, as_of) for s in ("BTCUSDT", "ETHUSDT")}
    dvols = {a: XD.load_dvol(a, lk, as_of) for a in ("BTC", "ETH")}
    vix, vix9, vix3m = XD.load_vix("VIX"), XD.load_vix("VIX9D"), XD.load_vix("VIX3M")
    st = stamps(vix, vix9, vix3m, *VI1L_DATES)
    t = xmac3.origin_table(st, grids, dvols, 168)
    return t[(t["S"] >= L.CUT)]


def read_later(as_of: datetime | None = None, today: date | None = None) -> dict:
    """H-LEADS1-VI1L: one read on or after 2028-01-18 (re-downloaded VIX family with the user's approval)."""
    from ai_trader.research.xmacro import xmac3

    L.refuse_before("H-LEADS1-VI1L", today)
    t = build_later(as_of or datetime.now(timezone.utc))
    n_inv = int(t.drop_duplicates("S")["inv"].sum())
    if n_inv < MIN_INVERTED:
        return {"id": "H-LEADS1-VI1L", "segment": "clean_holdout", "verdict": "inconclusive", "reason": f"only {n_inv} inverted dates"}
    r = XC.dk_slope(t, "y", xmac3.HAR, "inv", "asset", "S", 7)
    return {"id": "H-LEADS1-VI1L", "segment": "clean_holdout", "verdict": L.seg_verdict(r["slope"], r["p_gt"], r["p_lt"], sign=1),
            "slope": r, "inverted_dates": n_inv}


if __name__ == "__main__":
    out = run()
    print(json.dumps(L.jsonable({k: out.get(k) for k in ("sample", "H-LEADS1-VI1", "info", "stopped", "elapsed_s")}), indent=1, default=str))
