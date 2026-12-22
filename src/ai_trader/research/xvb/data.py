"""XVB data tiers: per-day session bar matrices (D x B), daily ATR (% of prior close, known at t-1), prior close, VIX at
the open and the per-tier cost model. Registered design: research/hypotheses_pending/XVB.yaml (commit 1124aba).

Every tier is a dict:
    name, dates (D,) datetime.date, O H L C V (D, B) float64 (NaN = missing bar), bar_min (B,) minutes from the session
    open of each bar start, bar_len (minutes), cut (first bar index NOT allowed for entries), first2h (first bar index
    after 2 h), atr {n: (D,)} ATR / prior close, prev_close (D,), prev_open (D,) (prior window open, crypto gap rule),
    vix_open (D,) (NaN for crypto), cost (dict), ann (252 / 365), kind ('us' / 'crypto' / 'tf'), seg (D,) 'IS'/'HO'.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[4]
EXT = ROOT / "data" / "raw" / "ext"
BB = ROOT / "data" / "raw" / "blackbull_cache"
DCXT = ROOT / "data" / "research" / "dcxt"
BIN = ROOT / "data" / "research" / "relx" / "binance_klines_1m"
OUT = ROOT / "data" / "research" / "xvb"
CUT = date(2026, 7, 1)
LAST_DAY = date(2026, 12, 21)          # 2026-12-22 is a partial day at download time
NY = "America/New_York"
CRYPTO = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT", "ADAUSDT", "LINKUSDT"]


def seg_of(dates) -> np.ndarray:
    return np.array(["IS" if d < CUT else "HO" for d in dates])


# ====================================================================== daily bars and ATR
def wilder_atr(h: np.ndarray, l: np.ndarray, c: np.ndarray, n: int) -> np.ndarray:
    """ATR_t over bars 0..t (Wilder, seeded with the SMA of the first n true ranges). NaN until n bars exist."""
    pc = np.r_[np.nan, c[:-1]]
    tr = np.nanmax(np.vstack([h - l, np.abs(h - pc), np.abs(l - pc)]), axis=0)
    out = np.full(len(c), np.nan)
    if len(c) <= n:
        return out
    a = np.nanmean(tr[1:n + 1])
    out[n] = a
    for i in range(n + 1, len(c)):
        a = a + (tr[i] - a) / n
        out[i] = a
    return out


def daily_frame(df: pl.DataFrame) -> pl.DataFrame:
    """yfinance daily parquet -> day, open, high, low, close (unadjusted)."""
    return (df.with_columns(pl.col("ts").dt.date().alias("day"))
            .select("day", "open", "high", "low", "close").drop_nulls().sort("day").unique("day", keep="last").sort("day"))


def atr_table(day: np.ndarray, o, h, l, c, ns=(5, 14, 20)) -> dict:
    """Map day -> (ATR_n(t-1) / close(t-1) for each n, close(t-1)) for the NEXT day: returns dict keyed by the day the value
    is used on (the row after). Values for day[i] use bars up to day[i-1]."""
    out = {"prev_close": {}, "prev_open": {}}
    for n in ns:
        a = wilder_atr(h, l, c, n) / c
        out[n] = {day[i]: a[i - 1] for i in range(1, len(day))}
    out["prev_close"] = {day[i]: c[i - 1] for i in range(1, len(day))}
    out["prev_open"] = {day[i]: o[i - 1] for i in range(1, len(day))}
    out["days"] = list(day)
    return out


def yf_daily(sym: str) -> pl.DataFrame:
    f = EXT / f"{sym.replace('^', 'IDX_').replace('=', '_')}_1d.parquet"
    return daily_frame(pl.read_parquet(f))


def vix_open() -> dict:
    d = yf_daily("^VIX")
    return dict(zip(d["day"].to_list(), d["open"].to_numpy(), strict=True))


# ====================================================================== session matrices
def _to_matrix(ts_ms: np.ndarray, cols: dict[str, np.ndarray], bar_len: int, sess_start_min: int, sess_len: int,
               tz: str = NY, day_filter=None) -> tuple[list[date], dict[str, np.ndarray]]:
    """Place bars (bar-start epoch ms) into (D, B) matrices of a daily session [start, start + len) in local time tz."""
    s = pl.Series("ts", ts_ms).cast(pl.Datetime("ms")).dt.replace_time_zone("UTC").dt.convert_time_zone(tz)
    mins = (s.dt.hour().cast(pl.Int32) * 60 + s.dt.minute().cast(pl.Int32)).to_numpy()
    days = s.dt.date().to_numpy()
    rel = mins - sess_start_min
    ok = (rel >= 0) & (rel < sess_len) & (rel % bar_len == 0)
    B = sess_len // bar_len
    ud = np.unique(days[ok])
    if day_filter is not None:
        ud = np.array([d for d in ud if day_filter(d.astype('datetime64[D]').item())], dtype=ud.dtype)
    di = {d: i for i, d in enumerate(ud)}
    D = len(ud)
    out = {k: np.full((D, B), np.nan) for k in cols}
    idx = np.flatnonzero(ok)
    r = np.array([di.get(d, -1) for d in days[idx]])
    keep = r >= 0
    idx, r = idx[keep], r[keep]
    b = rel[idx] // bar_len
    for k, v in cols.items():
        out[k][r, b] = v[idx]
    return [d.astype(object) if not isinstance(d, date) else d for d in ud], out


def _finish(name: str, dates, M: dict, bar_len: int, sess_len: int, tab: dict, prev_close_src: str, cost: dict, kind: str,
            ann: int, vix: dict | None, min_cov: float = 0.9, cut_min: int | None = None) -> dict:
    dates = [d if isinstance(d, date) else d.item() for d in dates]
    B = sess_len // bar_len
    # require the first bar and >= min_cov of bars
    cov = np.isfinite(M["C"]).mean(axis=1)
    good = np.isfinite(M["O"][:, 0]) & (cov >= min_cov) & np.array([d <= LAST_DAY for d in dates])
    atr = {n: _lookup(dates, tab[n]) for n in (5, 14, 20)}
    pc = _lookup(dates, tab["prev_close"])
    po = _lookup(dates, tab["prev_open"])
    good &= np.isfinite(atr[14]) & np.isfinite(pc) & np.isfinite(atr[5]) & np.isfinite(atr[20])
    sel = np.flatnonzero(good)
    T = {k: v[sel] for k, v in M.items()}
    dd = [dates[i] for i in sel]
    cut_min = sess_len - 30 if cut_min is None else cut_min
    bar_min = np.arange(B) * bar_len
    tier = {"name": name, "dates": dd, "O": T["O"], "H": T["H"], "L": T["L"], "C": T["C"],
            "V": T.get("V", np.full_like(T["C"], np.nan)), "bar_min": bar_min, "bar_len": bar_len,
            "cut": int(np.searchsorted(bar_min, cut_min, side="left")), "first2h": int(np.searchsorted(bar_min, 120, side="left")),
            "atr": {n: a[sel] for n, a in atr.items()}, "prev_close": pc[sel], "prev_open": po[sel],
            "vix_open": (np.array([vix.get(d, np.nan) for d in dd]) if vix else np.full(len(dd), np.nan)),
            "cost": cost, "ann": ann, "kind": kind, "seg": seg_of(dd)}
    tier["atr_hi"] = _lookup(dd, _hi_map(tab[14])) > 0.5
    vm = _vix_med_map()
    tier["vix_med"] = np.array([vm.get(d, np.nan) for d in dd]) if vix else np.full(len(dd), np.nan)
    return tier


def _hi_map(mp: dict) -> dict:
    """day -> 1.0 if that day's ATR% (known at t-1) is >= the 2/3 quantile of the previous 252 values (>= 126 needed)."""
    import pandas as pd
    s = pd.Series(mp).sort_index()
    q = s.rolling(252, min_periods=126).quantile(2 / 3).shift(1)
    return {k: (1.0 if (np.isfinite(q[k]) and s[k] >= q[k]) else 0.0) for k in s.index}


_VM: dict | None = None


def _vix_med_map() -> dict:
    """day -> median of the previous 252 VIX daily opens (known at the open)."""
    global _VM
    if _VM is None:
        import pandas as pd
        d = yf_daily("^VIX")
        s = pd.Series(d["open"].to_numpy(), index=d["day"].to_list())
        m = s.rolling(252, min_periods=126).median().shift(1)
        _VM = {k: float(v) for k, v in m.items()}
    return _VM


def _lookup(dates, mp: dict) -> np.ndarray:
    return np.array([mp.get(d, np.nan) for d in dates], dtype=float)


# ====================================================================== cost models (fractions of price per side)
def cost_cash(price_ref: float = 1.0) -> dict:
    """QQQ / IVV / TQQQ / NVDA cash: USD 0.005 / share commission + USD 0.005 half-spread; 1 bp slip on stop fills."""
    return {"type": "cash", "comm_usd": 0.005, "half_usd": 0.005, "slip": 1e-4}


def cost_fut(tick: float, mult: float, comm: float = 0.62) -> dict:
    return {"type": "fut", "tick": tick, "mult": mult, "comm_usd": comm}


def cost_bps(fee: float, half: float, slip: float, how_half: list | None = None) -> dict:
    return {"type": "bps", "fee": fee, "half": half, "slip": slip, "how_half": how_half}


def side_cost(cost: dict, price: np.ndarray, stop_fill: np.ndarray | bool, how: np.ndarray | None = None) -> np.ndarray:
    """Cost as a fraction of price for one fill. stop_fill: True for stop / stop-entry (market-on-trigger) fills."""
    price = np.asarray(price, float)
    sf = np.asarray(stop_fill, bool) * np.ones_like(price, dtype=bool)
    t = cost["type"]
    if t == "cash":
        c = (cost["comm_usd"] + cost["half_usd"]) / price + np.where(sf, cost["slip"], 0.0)
    elif t == "fut":
        c = cost["tick"] / price + cost["comm_usd"] / (cost["mult"] * price) + np.where(sf, cost["tick"] / price, 0.0)
    else:
        half = cost["half"]
        if cost.get("how_half") is not None and how is not None:
            half = np.asarray(cost["how_half"])[np.clip(how, 0, 167)]
        c = cost["fee"] + half + np.where(sf, cost["slip"], 0.0)
    return c


def scale_cost(cost: dict, k: float) -> dict:
    c = dict(cost)
    for key in ("comm_usd", "half_usd", "slip", "tick", "fee", "half"):
        if key in c and c[key] is not None:
            c[key] = c[key] * k
    if c.get("how_half") is not None:
        c["how_half"] = [h * k for h in c["how_half"]]
    if c["type"] == "fut":
        c["comm_usd"] = cost["comm_usd"] * k
    return c


# ====================================================================== tier builders
def _yf_intraday(sym: str, iv: str) -> pl.DataFrame:
    f = EXT / f"{sym.replace('^', 'IDX_').replace('=', '_')}_{iv}.parquet"
    d = pl.read_parquet(f).drop_nulls(["open", "high", "low", "close"])
    return d.with_columns(pl.col("ts").dt.epoch("ms").alias("ms")).sort("ms").unique("ms", keep="last").sort("ms")


def _rth_daily_from_bars(dates, M) -> tuple:
    """Daily RTH OHLC from session matrices (for instruments without a downloaded daily series)."""
    o = M["O"][:, 0]
    h = np.nanmax(M["H"], axis=1)
    l = np.nanmin(M["L"], axis=1)
    c = np.array([row[np.isfinite(row)][-1] if np.isfinite(row).any() else np.nan for row in M["C"]])
    return o, h, l, c


def tier_yf(name: str, sym: str, iv: str, atr_sym: str | None, cost: dict, vix: dict) -> dict:
    d = _yf_intraday(sym, iv)
    bl = {"1h": 60, "5m": 5}[iv]
    sess = 390
    # yfinance 1h equity bars start 09:30, 10:30, ..., 15:30 (last bar 30 min): 7 bars over a 420-min grid
    L = 420 if bl == 60 else sess
    dates, M = _to_matrix(d["ms"].to_numpy(), {"O": d["open"].to_numpy(), "H": d["high"].to_numpy(), "L": d["low"].to_numpy(),
                                               "C": d["close"].to_numpy(), "V": d["volume"].to_numpy().astype(float)},
                          bl, 570, L)
    if atr_sym is not None:
        dd = yf_daily(atr_sym)
        tab = atr_table(dd["day"].to_list(), dd["open"].to_numpy(), dd["high"].to_numpy(), dd["low"].to_numpy(), dd["close"].to_numpy())
    else:
        o, h, l, c = _rth_daily_from_bars(dates, M)
        dl = [x if isinstance(x, date) else x.item() for x in dates]
        tab = atr_table(dl, o, h, l, c)
    # for futures (24h series) the 09:30 bar exists on the 5m grid; daily ATR from the cash index
    return _finish(name, dates, M, bl, L if bl == 60 else sess, tab, "", cost, "us", 252, vix,
                   min_cov=0.85, cut_min=360)


def tier_blackbull(name: str, sym: str, atr_sym: str, cost: dict, vix: dict) -> dict:
    d = pl.read_parquet(BB / sym / "m1.parquet")
    ms = d["time_utc"].cast(pl.Datetime("ms")).dt.epoch("ms").to_numpy() if d["time_utc"].dtype != pl.Int64 else d["time_utc"].to_numpy()
    dates, M = _to_matrix(ms, {"O": d["open"].to_numpy(), "H": d["high"].to_numpy(), "L": d["low"].to_numpy(),
                               "C": d["close"].to_numpy(), "V": d["tick_volume"].to_numpy().astype(float)}, 1, 570, 390)
    dd = yf_daily(atr_sym)
    tab = atr_table(dd["day"].to_list(), dd["open"].to_numpy(), dd["high"].to_numpy(), dd["low"].to_numpy(), dd["close"].to_numpy())
    t = _finish(name, dates, M, 1, 390, tab, "", cost, "us", 252, vix, min_cov=0.95)
    # how (NY hour-of-week) of each bar, for the CFD spread model
    t["how"] = _how_matrix(t["dates"], 570, 1, 390)
    return t


def _how_matrix(dates, start_min: int, bar_len: int, sess_len: int) -> np.ndarray:
    B = sess_len // bar_len
    wd = np.array([d.weekday() for d in dates])
    hrs = (start_min + np.arange(B) * bar_len) // 60
    return wd[:, None] * 24 + hrs[None, :]


def tier_bybit_tf(name: str, sym: str, k: str, cost: dict, vix: dict) -> dict:
    d = pl.read_parquet(DCXT / "raw" / k / f"{sym}.parquet").sort("ts").unique("ts", keep="last").sort("ts")
    bl = {"k1": 1, "k5": 5}[k]
    dates, M = _to_matrix(d["ts"].to_numpy(), {"O": d["open"].to_numpy(), "H": d["high"].to_numpy(), "L": d["low"].to_numpy(),
                                               "C": d["close"].to_numpy(), "V": d["turnover"].to_numpy().astype(float)}, bl, 570, 390)
    under = {"QQQUSDT": "QQQ", "TQQQUSDT": "TQQQ", "NVDAUSDT": "NVDA"}[sym]
    if under == "QQQ":
        dd = yf_daily("QQQ")
        tab = atr_table(dd["day"].to_list(), dd["open"].to_numpy(), dd["high"].to_numpy(), dd["low"].to_numpy(), dd["close"].to_numpy())
    else:                                            # RTH daily bars aggregated from the yfinance 1h series of the underlying
        u = _yf_intraday(under, "1h")
        ud, UM = _to_matrix(u["ms"].to_numpy(), {"O": u["open"].to_numpy(), "H": u["high"].to_numpy(), "L": u["low"].to_numpy(),
                                                 "C": u["close"].to_numpy()}, 60, 570, 420)
        o, h, l, c = _rth_daily_from_bars(ud, UM)
        tab = atr_table([x if isinstance(x, date) else x.item() for x in ud], o, h, l, c)
    # half-spread from the DCXT turnover model on the median daily (24h) turnover
    full = d.with_columns(pl.from_epoch("ts", time_unit="ms").dt.date().alias("day")).group_by("day").agg(pl.col("turnover").sum())
    med = float(full["turnover"].median())
    hs = float(np.exp(7.283155002824874 - 0.38596917872365527 * np.log(max(med, 1.0)))) / 1e4
    cost = dict(cost)
    cost["half"] = hs
    t = _finish(name, dates, M, bl, 390, tab, "", cost, "tf", 252, vix, min_cov=0.8)
    t["median_turnover"] = med
    return t


# ---------------------------------------------------------------------- crypto (Binance 1m, Bybit costs)
def binance_1m(sym: str) -> tuple[np.ndarray, dict]:
    """Full 1m grid 2021-01-01 .. last: (ms, {O,H,L,C,V}) float32 with NaN for missing minutes (memory-lean, per-file)."""
    fs = sorted((BIN / sym).glob("*.parquet"))
    lo = min(pl.scan_parquet(f).select(pl.col("ts").min()).collect().item() for f in fs)
    hi = max(pl.scan_parquet(f).select(pl.col("ts").max()).collect().item() for f in fs)
    t0 = int(lo // 86_400_000 * 86_400_000)
    n = int((hi - t0) // 60_000) + 1
    out = {k: np.full(n, np.nan, dtype=np.float32) for k in ("O", "H", "L", "C", "V")}
    for f in fs:
        d = pl.read_parquet(f, columns=["ts", "px_exp", "open", "high", "low", "close", "quote_vol"])
        i = ((d["ts"].to_numpy() - t0) // 60_000).astype(np.int64)
        sc = (10.0 ** (-d["px_exp"].cast(pl.Float64).to_numpy())).astype(np.float64)
        for k, col in (("O", "open"), ("H", "high"), ("L", "low"), ("C", "close")):
            out[k][i] = (d[col].to_numpy() * sc).astype(np.float32)
        out["V"][i] = d["quote_vol"].to_numpy().astype(np.float32)
        del d, i, sc
    return t0 + np.arange(n, dtype=np.int64) * 60_000, out


def tier_crypto(sym: str, open_def: str, us_days: set | None = None) -> dict:
    """open_def: 'C00' (00:00 UTC, 24 h session), 'CUS' (09:30-16:00 New York, US trading days), 'CUS1430' (14:30-21:00
    UTC fixed, US trading days). ATR on 24 h windows starting at the open."""
    ms, A = binance_1m(sym)
    half = 0.5e-4 if sym in ("BTCUSDT", "ETHUSDT") else 1.5e-4
    cost = cost_bps(5.5e-4, half, 2e-4)
    if open_def == "C00":
        n0 = len(ms) // 1440
        M = {k: v[: n0 * 1440].reshape(n0, 1440) for k, v in A.items()}
        d0 = datetime.utcfromtimestamp(ms[0] / 1000).date()
        dates = [d0 + timedelta(days=i) for i in range(n0)]
        o, h, l, c = M["O"][:, 0], np.nanmax(M["H"], axis=1), np.nanmin(M["L"], axis=1), _last(M["C"])
        tab = atr_table(dates, o, h, l, c)
        return _finish(f"C00_{sym}", dates, M, 1, 1440, tab, "", cost, "crypto", 365, None, min_cov=0.95)
    if open_def == "CUS":
        dates, M = _to_matrix(ms, A, 1, 570, 390, tz=NY, day_filter=(lambda d: d in us_days) if us_days else None)
        starts = _ny_open_ms(dates, 570)
    else:
        dates, M = _to_matrix(ms, A, 1, 870, 390, tz="UTC", day_filter=(lambda d: d in us_days) if us_days else None)
        starts = np.array([_utc_ms(d, 14, 30) for d in dates])
    dl = [x if isinstance(x, date) else x.item() for x in dates]
    # 24 h windows from each open
    i0 = ((starts - ms[0]) // 60_000).astype(np.int64)
    o = np.array([A["O"][i] if 0 <= i < len(ms) else np.nan for i in i0])
    h = np.array([np.nanmax(A["H"][i:i + 1440]) if 0 <= i < len(ms) - 1440 else np.nan for i in i0])
    l = np.array([np.nanmin(A["L"][i:i + 1440]) if 0 <= i < len(ms) - 1440 else np.nan for i in i0])
    c = np.array([_lastv(A["C"][i:i + 1440]) if 0 <= i < len(ms) - 1440 else np.nan for i in i0])
    # ATR known at the open of day t uses windows that ENDED by then: window k ends at open_k + 24 h <= open_t
    tab = _atr_table_windows(dl, starts, o, h, l, c)
    return _finish(f"{open_def}_{sym}", dl, M, 1, 390, tab, "", cost, "crypto", 252, None, min_cov=0.95)


def _atr_table_windows(dates, starts, o, h, l, c, ns=(5, 14, 20)) -> dict:
    """ATR for session t from the 24 h windows k whose end (start_k + 24 h) <= start_t, i.e. k < t for consecutive US days
    except that a window starting Friday ends Saturday (fine). Windows are ordered; ATR series computed over windows."""
    out = {"days": list(dates)}
    for n in ns:
        a = wilder_atr(h, l, c, n) / c
        out[n] = {}
        for t in range(1, len(dates)):
            # last window ending <= start_t
            k = int(np.searchsorted(starts + 86_400_000, starts[t], side="right")) - 1
            out[n][dates[t]] = a[k] if k >= 0 else np.nan
    pc, po = {}, {}
    for t in range(1, len(dates)):
        k = int(np.searchsorted(starts + 86_400_000, starts[t], side="right")) - 1
        pc[dates[t]] = c[k] if k >= 0 else np.nan
        po[dates[t]] = o[k] if k >= 0 else np.nan
    out["prev_close"], out["prev_open"] = pc, po
    return out


def _utc_ms(d: date, hh: int, mm: int) -> int:
    from datetime import UTC
    return int(datetime(d.year, d.month, d.day, hh, mm, tzinfo=UTC).timestamp() * 1000)


def _ny_open_ms(dates, start_min: int) -> np.ndarray:
    from zoneinfo import ZoneInfo
    z = ZoneInfo(NY)
    out = []
    for d in dates:
        d = d if isinstance(d, date) else d.item()
        out.append(int(datetime(d.year, d.month, d.day, start_min // 60, start_min % 60, tzinfo=z).timestamp() * 1000))
    return np.array(out, dtype=np.int64)


def _last(C: np.ndarray) -> np.ndarray:
    return np.array([_lastv(r) for r in C])


def _lastv(r: np.ndarray) -> float:
    f = np.flatnonzero(np.isfinite(r))
    return float(r[f[-1]]) if len(f) else np.nan


def us_trading_days() -> set:
    d = yf_daily("QQQ")
    return set(d["day"].to_list())


def spread_how(sym: str) -> list:
    return json.loads((DCXT / "cache" / "spread" / f"{sym}.json").read_text())["cells"]["hs_fill"]
