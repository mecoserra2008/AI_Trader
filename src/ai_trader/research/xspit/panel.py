"""XSPIT Stage B panels (block XSPIT, commit 392e71f): decision-day long panels with the target, the five characteristics,
the IX factors / S_IX, LOWVOL, MOM7 and eligibility, for panel A (TRENDX Bybit PIT daily panel) and panel B (Binance bn1h).

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1500 --slots light --threads 1 --name xspit -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.xspit.panel     -> data/research/xspit/panel_{A,B}.parquet

Conventions: rows of the wide frames are bar days (int days since epoch, bar = [day, day + 1) UTC). A characteristic "at
decision day d" uses bars with day <= d - 1 only: every bar-row feature is shifted by one row (X_dec = X_bar.shift(1)).
OI known by d 00:00 is read directly at decision times. Target: ln c(end) - ln c(d - 1), end = last close among rows d .. d+6.
"""

from __future__ import annotations

import gc
import json
import sys

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.xspit import common as C

TRENDX = C.ROOT / "data" / "research" / "trendx"
CASC = C.ROOT / "data" / "research" / "casclong"
ALTWK = C.ROOT / "data" / "research" / "altwk" / "raw"
WMS = C.ROOT / "data" / "research" / "wms"
H4 = 4 * C.H
FLOOR = 5e6
FLOOR_HI = 20e6
IXF = ["PERS", "MOM30", "AGE", "TURN", "ILLIQm", "RV", "VOV", "DD"]
CHARS = ["LEV", "ILLIQ", "TAKER", "MAX", "SKEW"]
SIGN = {"LEV": -1, "ILLIQ": 1, "TAKER": -1, "MAX": -1, "SKEW": -1}
HID = {"LEV": "H-XSP-1", "ILLIQ": "H-XSP-2", "TAKER": "H-XSP-3", "MAX": "H-XSP-4", "SKEW": "H-XSP-5"}


# ============================================================================================== generic features
def bar_features(Cw: pd.DataFrame, Hw: pd.DataFrame, Lw: pd.DataFrame, Tw: pd.DataFrame, t0: dict[str, int]) -> dict[str, pd.DataFrame]:
    """Features at bar rows (using bars <= row). t0: launch day per symbol (AGE)."""
    lc = np.log(Cw.where(Cw > 0))
    R = lc.diff()
    T = Tw.where(Tw > 0)
    f: dict[str, pd.DataFrame] = {}
    f["nb"] = Cw.notna().cumsum()
    f["medT"] = T.rolling(30, min_periods=20).median()
    f["sig"] = np.sqrt((R ** 2).ewm(alpha=0.06, min_periods=20, ignore_na=True).mean()).where(Cw.notna())
    am = R.abs() / T
    f["ILLIQ"] = np.log(am.rolling(30, min_periods=20).mean().where(lambda x: x > 0))
    f["MAX"] = R.rolling(30, min_periods=20).max()
    f["MOM7"] = lc - lc.shift(7)
    t7 = T.rolling(7, min_periods=7).sum()
    f["dturn"] = np.log(t7) - np.log(t7.shift(7))
    # IX factors exactly as ix/quality.py (bar rows; shifted with the rest)
    pct1 = R.rank(axis=1, pct=True)
    f["PERS"] = -pct1.rolling(30, min_periods=20).mean()
    f["MOM30"] = -(lc - lc.shift(30))
    f["TURN"] = -np.log(f["medT"])
    f["ILLIQm"] = np.log(am.rolling(30, min_periods=20).median().where(lambda x: x > 0))
    f["RV"] = np.log(R.rolling(30, min_periods=20).std())
    rng = np.log(np.log(Hw / Lw).where(Hw > Lw))
    f["VOV"] = rng.rolling(30, min_periods=20).std()
    f["DD"] = -(lc - np.log(Cw.rolling(180, min_periods=30).max()))
    idx = Cw.index.to_numpy()
    age = {}
    for s in Cw.columns:
        first = Cw[s].first_valid_index()
        a0 = min(t0.get(s, first), first) if first is not None else None
        age[s] = -np.log(np.clip(idx + 1 - a0, 1, None).astype(float)) if a0 is not None else np.full(len(idx), np.nan)
    f["AGE"] = pd.DataFrame(age, index=Cw.index)
    # target pieces
    end = Cw.shift(-6)
    for k in range(5, -1, -1):
        end = end.fillna(Cw.shift(-k))
    f["fwd_end"] = np.log(end)          # at decision row d (NOT shifted): last close among rows d .. d+6
    f["lc"] = lc
    return f


def to_decision(f: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    g = {k: (v if k == "fwd_end" else v.shift(1)) for k, v in f.items()}
    g["y7"] = f["fwd_end"] - f["lc"].shift(1)
    return g


def skew_from_4h(closes: dict[str, tuple[np.ndarray, np.ndarray]], days: np.ndarray) -> pd.DataFrame:
    """closes[sym] = (4h grid index k = close_ms // 4h, close); skew of the last 180 4h log returns ending at grid 6 d."""
    out = {}
    for s, (k, c) in closes.items():
        if len(k) < 160:
            continue
        k0, k1 = int(k.min()), int(k.max())
        arr = np.full(k1 - k0 + 1, np.nan)
        arr[k - k0] = np.log(c)
        r = pd.Series(np.diff(arr, prepend=np.nan))
        sk = r.rolling(180, min_periods=150).skew().to_numpy()
        g = days * 6 - k0
        ok = (g >= 0) & (g <= k1 - k0)
        v = np.full(len(days), np.nan)
        v[ok] = sk[g[ok]]
        out[s] = v
    return pd.DataFrame(out, index=days)


def hourly_to_4h(h: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """1h bars (ts = open) -> complete 4h bars: (grid index of the close, close)."""
    g = (h.filter(pl.col("close").is_not_null() & (pl.col("close") > 0))
         .with_columns((pl.col("ts") // H4).alias("b")).group_by("b")
         .agg(pl.col("close").sort_by("ts").last(), pl.len().alias("n")).filter(pl.col("n") == 4).sort("b"))
    return (g["b"].to_numpy() + 1).astype(np.int64), g["close"].to_numpy().astype(float)


def oi_latest(snap_ts: np.ndarray, known_ts: np.ndarray, val: np.ndarray, dec_ms: np.ndarray, max_age_ms: float) -> np.ndarray:
    """Value of the latest snapshot known by each decision time (NaN if none or older than max_age)."""
    o = np.argsort(known_ts, kind="stable")
    kt, st_, v = known_ts[o], snap_ts[o], val[o]
    i = np.searchsorted(kt, dec_ms, side="right") - 1
    out = np.full(len(dec_ms), np.nan)
    ok = i >= 0
    ii = i[ok]
    age = dec_ms[ok] - st_[ii]
    vv = np.where((age <= max_age_ms) & (v[ii] > 0), v[ii], np.nan)
    out[ok] = vv
    return out


def dln7(m: pd.DataFrame) -> pd.DataFrame:
    lm = np.log(m)
    return lm - lm.shift(7)


# ============================================================================================== panel A
def launch_days() -> dict[str, int]:
    p = C.ROOT / "data" / "research" / "ws02" / "instruments_live_2026-11-26.json"
    out = {}
    try:
        for r in json.loads(p.read_text(encoding="utf-8"))["rows"]:
            lt = int(r.get("launchTime") or 0)
            if lt > 0:
                out[r["symbol"]] = lt // C.DAY
    except Exception:  # noqa: BLE001
        pass
    return out


def wide(df: pd.DataFrame, col: str, idx: np.ndarray) -> pd.DataFrame:
    return df.pivot(index="day", columns="sym", values=col).reindex(idx)


def bybit_oi(syms: list[str], days: np.ndarray) -> pd.DataFrame:
    """Decision-day dln OI_7 from one source per (symbol, day): lake 4h > ALTWK 4h > WMS 1d (block XSPIT)."""
    from datetime import UTC, datetime

    from ai_trader.storage.lake import Lake

    dec = days.astype(np.int64) * C.DAY
    lake = Lake()
    lake.con.execute("SET memory_limit = '500MB'")
    lk = lake.read_asof("open_interest", datetime(2026, 12, 29, 12, tzinfo=UTC), filters={"venue": "bybit", "interval": "4h"},
                        columns=["symbol", "event_ts", "open_interest", "known_ts"])
    lk = lk.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ts"), pl.col("known_ts").dt.epoch("ms").alias("kt"))
    srcs = []
    m = {}
    for (s,), g in lk.group_by(["symbol"]):
        if s in syms:
            m[s] = oi_latest(g["ts"].to_numpy(), g["kt"].to_numpy(), g["open_interest"].to_numpy().astype(float), dec, 8 * C.H)
    srcs.append(dln7(pd.DataFrame(m, index=days)))
    m = {}
    for s in syms:
        p = ALTWK / "oi" / f"{s}.parquet"
        if p.exists():
            g = pl.read_parquet(p)
            ts = g["ts"].to_numpy().astype(np.int64)
            m[s] = oi_latest(ts, ts + H4, g["oi"].to_numpy().astype(float), dec, 8 * C.H)
    srcs.append(dln7(pd.DataFrame(m, index=days)))
    w = pl.read_parquet(WMS / "oi.parquet")
    m = {}
    for (s,), g in w.group_by(["symbol"]):
        if s in syms:
            ts = g["ts"].to_numpy().astype(np.int64)
            m[s] = oi_latest(ts, ts + C.DAY, g["oi"].to_numpy().astype(float), dec, 1.5 * C.DAY)
    srcs.append(dln7(pd.DataFrame(m, index=days)))
    out = pd.DataFrame(np.nan, index=days, columns=syms)
    for s_ in srcs:
        out = out.fillna(s_.reindex(index=days, columns=syms))
    return out


def binance_daily() -> dict:
    """bn1h -> daily wide frames (close, high, low, qv, bq, OI at 23:00) and 4h closes, Binance list (Bybit symbol keys)."""
    rows, c4 = [], {}
    for p in sorted((CASC / "bn1h").glob("*.parquet")):
        s = p.stem
        h = pl.read_parquet(p, columns=["ts", "high", "low", "close", "qv", "bq", "oi"]).sort("ts")
        c4[s] = hourly_to_4h(h)
        d = (h.with_columns((pl.col("ts") // C.DAY).alias("day"))
             .group_by("day").agg(pl.col("close").sort_by("ts").last().alias("c"), pl.col("high").max().alias("h"),
                                  pl.col("low").min().alias("l"), pl.col("qv").sum().alias("t"), pl.col("bq").sum().alias("bq"),
                                  pl.col("oi").filter(pl.col("ts") % C.DAY == 23 * C.H).first().alias("oi23"), pl.len().alias("n"))
             .filter(pl.col("n") >= 20).with_columns(pl.lit(s).alias("sym")))
        rows.append(d)
    D = pl.concat(rows).to_pandas()
    return {"D": D, "c4": c4}


def finalize(g: dict[str, pd.DataFrame], extra: dict[str, pd.DataFrame], elig: pd.DataFrame, lo: int, hi: int) -> pd.DataFrame:
    """Stack decision-day frames to a long panel of eligible rows in [lo, hi]; S_IX among the eligible."""
    cols = {**{k: g[k] for k in ["y7", "sig", "ILLIQ", "MAX", "MOM7", "medT", *IXF]}, **extra}
    e = elig.loc[lo:hi]
    st = e.stack()
    st = st[st]
    out = pd.DataFrame(index=st.index)
    for k, v in cols.items():
        out[k] = v.loc[lo:hi].reindex(columns=e.columns).stack(future_stack=True).reindex(st.index).to_numpy()
    out = out.reset_index()
    out.columns = ["d", "sym", *cols.keys()]
    for k in IXF:
        out[k + "_p"] = out.groupby("d")[k].rank(pct=True)
    out["S"] = out[[k + "_p" for k in IXF]].mean(axis=1, skipna=False)
    out["LOWVOL"] = -np.log(out["sig"])
    out["y"] = out["y7"] / (out["sig"] * np.sqrt(7))
    out["y"] = out["y"] - out.groupby("d")["y"].transform("mean")
    return out.drop(columns=[k + "_p" for k in IXF])


def build_a(bn: dict) -> pd.DataFrame:
    p = pl.read_parquet(TRENDX / "daily_panel.parquet", columns=["sym", "bday", "h", "l", "c", "turnover", "fund"])
    p = p.with_columns(pl.col("bday").cast(pl.Int64).alias("day")).unique(["sym", "day"], keep="last").to_pandas()
    days = np.arange(int(p.day.min()), int(p.day.max()) + 1)
    Cw, Hw, Lw, Tw, Fw = (wide(p, k, days) for k in ("c", "h", "l", "turnover", "fund"))
    syms = list(Cw.columns)
    f = bar_features(Cw, Hw, Lw, Tw, launch_days())
    g = to_decision(f)
    del f
    gc.collect()
    elig = (g["nb"] >= 45) & (g["medT"] >= FLOOR) & g["lc"].notna()
    lev = bybit_oi(syms, days) + g["MOM7"] - g["dturn"]
    # TAKER: the same coin's Binance flow (cross-venue)
    D = bn["D"]
    bdays = days
    BQ = D.pivot(index="day", columns="sym", values="bq").reindex(bdays)
    QV = D.pivot(index="day", columns="sym", values="t").reindex(bdays)
    tk = (BQ.rolling(7, min_periods=7).sum() / QV.rolling(7, min_periods=7).sum() - 0.5).shift(1)
    tk = tk.reindex(columns=syms)
    # SKEW from 4h closes: c4h panel first, ALTWK-built 1h -> 4h for the remaining bars
    c4 = pl.read_parquet(TRENDX / "c4h_panel.parquet", columns=["sym", "cts", "c"])
    closes = {}
    for (s,), gg in c4.group_by(["sym"]):
        closes[s] = dict(zip((gg["cts"].to_numpy() // H4).tolist(), gg["c"].to_numpy().tolist(), strict=True))
    for s in syms:
        q = CASC / "by1h" / f"{s}.parquet"
        if q.exists():
            k, c = hourly_to_4h(pl.read_parquet(q, columns=["ts", "close"]))
            dct = closes.setdefault(s, {})
            for kk, cc in zip(k.tolist(), c.tolist(), strict=True):
                dct.setdefault(kk, cc)
    cl = {s: (np.array(sorted(v)), np.array([v[k] for k in sorted(v)], float)) for s, v in closes.items() if s in syms}
    sk = skew_from_4h(cl, days).reindex(columns=syms)
    fund7 = Fw.rolling(7, min_periods=7).sum().shift(1)
    elig_hi = elig & (g["medT"] >= FLOOR_HI)
    out = finalize(g, {"LEV": lev, "TAKER": tk, "SKEW": sk, "fund7": fund7, "elig_hi": elig_hi.astype(float)}, elig, C.IS0_A - 60, C.HO_END_A)
    out["inbn"] = out["sym"].isin(set(D["sym"].unique())).astype(float)
    return out


def build_b(bn: dict) -> pd.DataFrame:
    D = bn["D"]
    days = np.arange(int(D.day.min()), int(D.day.max()) + 1)
    Cw, Hw, Lw, Tw = (wide(D, k, days) for k in ("c", "h", "l", "t"))
    BQ, OI = wide(D, "bq", days), wide(D, "oi23", days)
    f = bar_features(Cw, Hw, Lw, Tw, {})
    g = to_decision(f)
    del f
    elig = (g["nb"] >= 45) & (g["medT"] >= FLOOR) & g["lc"].notna()
    lev = dln7(OI.shift(1)) + g["MOM7"] - g["dturn"]
    tk = (BQ.rolling(7, min_periods=7).sum() / Tw.rolling(7, min_periods=7).sum() - 0.5).shift(1)
    sk = skew_from_4h(bn["c4"], days)
    return finalize(g, {"LEV": lev, "TAKER": tk, "SKEW": sk}, elig, C.IS0_B - 60, C.HO_END_B)


def main() -> None:
    bn = binance_daily()
    a = build_a(bn)
    a.to_parquet(C.out("panel_A.parquet"), index=False)
    print("A", a.shape, a.groupby("d").size().describe().to_dict(), {k: float(a[k].notna().mean()) for k in CHARS}, flush=True)
    del a
    gc.collect()
    b = build_b(bn)
    b.to_parquet(C.out("panel_B.parquet"), index=False)
    print("B", b.shape, b.groupby("d").size().describe().to_dict(), {k: float(b[k].notna().mean()) for k in CHARS}, flush=True)


if __name__ == "__main__":
    main() if len(sys.argv) < 2 else None
