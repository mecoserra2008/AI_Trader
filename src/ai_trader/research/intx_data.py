"""INTX data: point-in-time state panels for block INTX (research/hypotheses.yaml, registered aac5d52).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.intx_data index     -> data/research/intx/raw/index1h/<SYM>.parquet
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.intx_data panel     -> data/research/intx/panel_{1h,4h,1d}.parquet

System L (long history, 2022-01-01 .. 2026-12-13 21:00 UTC): T1 = BTC, ETH; T23 = 13 VOLTF-L perps whose modal DCX tier
is 2 or 3 (static before 2024-12-01, DCX PIT tier filter after). Per symbol and bar (ts = bar close, ms):
  r       log return close-to-close (5m closes at the bar boundaries)
  rv      sum of squared 5m log returns inside the bar (>= 80 % of the 5m bars present, else NaN)
  sig     sigma_{t|t-1}: sqrt of the EWMA (hl 24 bars) of rv over rows <= t-1   ->  z = r / sig
  turn    quote turnover in the bar; basis = 1e4 ln(last close / index close) at the bar close
  fund    last settled funding rate with known_ts <= ts, fund_ann (x settlements per year), fund_pct (rank among the
          settlements of the trailing 90 days, current included)
  oi      last known 4h OI (known_ts <= ts), dloi = log change of the last two known values, dloi24 = vs 6 values back,
          new_oi = a new OI value became known in (ts - bar, ts]; oiusd = oi x close
  dvol    BTC / ETH DVOL last known (T1 only)
Every value uses data with known_ts <= ts. Bars of the 1h panel are aggregated to 4h (UTC buckets) and 1d (UTC days).
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.core.config import load

ROOT = load().root
OUT = ROOT / "data" / "research" / "intx"
RAW = OUT / "raw"
VOLTF = ROOT / "data" / "research" / "voltf"
DCX = ROOT / "data" / "research" / "dcx"
H = 3_600_000
START = datetime(2022, 1, 1, tzinfo=UTC)
END = datetime(2026, 12, 13, 21, 0, tzinfo=UTC)          # last 1h bar closes here (5m RV source ends 20:55)
CUTOFF = datetime(2026, 7, 1, tzinfo=UTC)
START_MS, END_MS, CUT_MS = (int(x.timestamp() * 1000) for x in (START, END, CUTOFF))
TIER0 = datetime(2024, 12, 1, tzinfo=UTC)
TIER0_MS = int(TIER0.timestamp() * 1000)
T1 = ("BTCUSDT", "ETHUSDT")
T23 = ("SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT", "LTCUSDT", "AVAXUSDT", "BNBUSDT", "NEARUSDT", "AAVEUSDT",
       "SUIUSDT", "ENAUSDT", "HYPEUSDT")
T2_ALTS = ("SOLUSDT", "XRPUSDT", "DOGEUSDT", "SUIUSDT", "HYPEUSDT")
L_UNIV = T1 + T23
EWMA_HL = 24


def refuse_spy(symbols) -> None:
    if any("SPY" in s.upper() for s in symbols):
        raise ValueError("SPY / SPYUSDT is excluded from all research")


refuse_spy(L_UNIV)


# ------------------------------------------------------------------ pure helpers (tested)


def ewma_lag(x: np.ndarray, hl: float) -> np.ndarray:
    """v[t] = EWMA of x over rows <= t-1 (NaN-skipping; NaN until the first finite value has been seen)."""
    a = 1 - 0.5 ** (1 / hl)
    v = np.full(len(x), np.nan)
    s = np.nan
    for t in range(len(x)):
        v[t] = s
        xt = x[t]
        if np.isfinite(xt):
            s = xt if not np.isfinite(s) else (1 - a) * s + a * xt
    return v


def asof_idx(known: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """Index of the last row with known <= ts (known sorted ascending), -1 if none."""
    return np.searchsorted(known, ts, side="right") - 1


def trailing_rank(ev_ms: np.ndarray, x: np.ndarray, window_ms: int) -> np.ndarray:
    """For each row i: share of rows j with ev_ms[i] - window < ev_ms[j] <= ev_ms[i] and x[j] <= x[i]."""
    out = np.full(len(x), np.nan)
    lo = 0
    for i in range(len(x)):
        while ev_ms[lo] <= ev_ms[i] - window_ms:
            lo += 1
        w = x[lo:i + 1]
        w = w[np.isfinite(w)]
        if len(w) >= 10 and np.isfinite(x[i]):
            out[i] = float((w <= x[i]).mean())
    return out


# ------------------------------------------------------------------ index klines (only new download)


def download_index() -> dict:
    from ai_trader.research.xg import Rest
    rest = Rest(min_gap=0.15)
    d = RAW / "index1h"
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    for s in T23:
        p = d / f"{s}.parquet"
        if p.exists():
            out[s] = -1
            continue
        rows, st = [], START_MS - 30 * 24 * H
        while st < END_MS:
            en = min(st + 1000 * H, END_MS) - 1
            r = rest.get("/v5/market/index-price-kline", category="linear", symbol=s, interval="60", start=st, end=en,
                         limit=1000).get("list", [])
            rows += [(int(x[0]), float(x[4])) for x in r]
            st = en + 1
        df = pl.DataFrame(rows, schema={"ts": pl.Int64, "close": pl.Float64}, orient="row").unique("ts").sort("ts")
        df.write_parquet(p)
        out[s] = df.height
        print(s, df.height, flush=True)
    return out


def index_close(sym: str) -> pl.DataFrame:
    """(close_ms, index close) for 1h bars."""
    if sym in T1:
        import duckdb
        con = duckdb.connect()
        q = (f"select epoch_ms(event_ts) o, close, epoch_ms(known_ts) k from read_parquet('"
             f"{(ROOT / 'data/lake/bars/venue=bybit/price_type=index/freq=1h').as_posix()}/**/*.parquet', "
             f"hive_partitioning=true) where symbol = '{sym}'")
        df = pl.from_pandas(con.execute(q).df())
        df = df.sort("k").unique("o", keep="last")
        return df.select((pl.col("o").cast(pl.Int64) + H).alias("ts"), pl.col("close").alias("idx")).sort("ts")
    df = pl.read_parquet(RAW / "index1h" / f"{sym}.parquet")
    return df.select((pl.col("ts") + H).alias("ts"), pl.col("close").alias("idx"))


# ------------------------------------------------------------------ panel


def _tiers() -> tuple[np.ndarray, list[str], int]:
    z = np.load(DCX / "tiers.npz")
    return z["codes"], [str(s) for s in z["symbols"]], int(z["day0_ms"])


def symbol_1h(sym: str, aux: dict, tiers) -> pl.DataFrame:
    grid = np.arange(START_MS + H, END_MS + 1, H, dtype=np.int64)              # bar close times
    n = len(grid)
    k5 = pl.read_parquet(VOLTF / "bars" / f"{sym}_5m.parquet").select(
        pl.col("event_ts").dt.epoch("ms").alias("o"), "close").sort("o")
    o = k5["o"].to_numpy()
    c = k5["close"].to_numpy()
    full = np.arange(START_MS, END_MS, 300_000, dtype=np.int64)
    cl = np.full(len(full), np.nan)
    pos = (o - START_MS) // 300_000
    ok = (pos >= 0) & (pos < len(full))
    cl[pos[ok]] = c[ok]
    lr5 = np.r_[np.nan, np.diff(np.log(cl))]
    lr5 = lr5.reshape(n, 12)
    good = np.isfinite(lr5).sum(1)
    rv = np.where(good >= 10, np.nansum(lr5 ** 2, 1) * 12 / np.maximum(good, 1), np.nan)
    close = cl.reshape(n, 12)[:, -1]
    r = np.r_[np.nan, np.diff(np.log(close))]
    h1 = pl.read_parquet(VOLTF / "bars" / f"{sym}_1h.parquet").select(
        pl.col("close_ts").dt.epoch("ms").alias("ts"), "turnover")
    turn = np.full(n, np.nan)
    hp = (h1["ts"].to_numpy() - grid[0]) // H
    m = (hp >= 0) & (hp < n)
    turn[hp[m]] = h1["turnover"].to_numpy()[m]
    ix = index_close(sym)
    idx = np.full(n, np.nan)
    ip = (ix["ts"].to_numpy() - grid[0]) // H
    m = (ip >= 0) & (ip < n) & ((ix["ts"].to_numpy() - grid[0]) % H == 0)
    idx[ip[m]] = ix["idx"].to_numpy()[m]
    basis = 1e4 * np.log(close / idx)
    # funding
    fu = aux["funding"].filter(pl.col("symbol") == sym).sort("known_ts").unique("event_ts", keep="last").sort("event_ts")
    fev = fu["event_ts"].dt.epoch("ms").to_numpy()
    fkn = fu["known_ts"].dt.epoch("ms").to_numpy()
    frate = fu["rate"].to_numpy()
    gap_h = np.r_[np.nan, np.diff(fev) / H]
    gap_h[0] = gap_h[1] if len(gap_h) > 1 else 8.0
    fann = frate * 8760.0 / np.clip(gap_h, 1, 8)
    fpct = trailing_rank(fev, frate, 90 * 24 * H)
    order = np.argsort(fkn, kind="stable")
    j = asof_idx(fkn[order], grid)
    fund = np.where(j >= 0, frate[order][np.maximum(j, 0)], np.nan)
    fund_ann = np.where(j >= 0, fann[order][np.maximum(j, 0)], np.nan)
    fund_pct = np.where(j >= 0, fpct[order][np.maximum(j, 0)], np.nan)
    # open interest (4h)
    oi = aux["oi"].filter(pl.col("symbol") == sym).sort("known_ts").unique("event_ts", keep="last").sort("event_ts")
    okn = oi["known_ts"].dt.epoch("ms").to_numpy()
    ov = oi["open_interest"].to_numpy().astype(float)
    ov = np.where(ov > 0, ov, np.nan)
    lo_ = np.log(ov)
    d1 = np.r_[np.nan, np.diff(lo_)]
    d6 = np.r_[np.full(6, np.nan), lo_[6:] - lo_[:-6]] if len(lo_) > 6 else np.full(len(lo_), np.nan)
    j = asof_idx(okn, grid)
    jj = np.maximum(j, 0)
    oi_now = np.where(j >= 0, ov[jj], np.nan)
    dloi = np.where(j >= 0, d1[jj], np.nan)
    dloi24 = np.where(j >= 0, d6[jj], np.nan)
    jprev = asof_idx(okn, grid - H)
    new_oi = (j > jprev) & (j >= 0)
    # DVOL
    dvol = np.full(n, np.nan)
    if sym in T1:
        dv = aux["dvol"].filter(pl.col("entity") == sym[:3]).sort("known_ts")
        k = asof_idx(dv["known_ts"].dt.epoch("ms").to_numpy(), grid)
        dvol = np.where(k >= 0, dv["value"].to_numpy()[np.maximum(k, 0)], np.nan)
    # tiers (PIT, by UTC day of the bar open)
    codes, names, d0 = tiers
    tier = np.zeros(n, dtype=np.int8)
    if sym in names:
        cc = codes[names.index(sym)]
        day = (grid - H - d0) // (24 * H)
        okd = (day >= 0) & (day < cc.shape[0])
        tier[okd] = cc[day[okd]]
    pre = grid - H < TIER0_MS
    in_t23 = np.where(pre, sym in T23, np.isin(tier, (2, 3))) & (sym in T23)
    in_t2 = np.where(pre, sym in T2_ALTS, tier == 2) & (sym in T2_ALTS)
    return pl.DataFrame({
        "symbol": [sym] * n, "ts": grid, "r": r, "rv": rv, "close": close, "turn": turn, "basis": basis, "fund": fund,
        "fund_ann": fund_ann, "fund_pct": fund_pct, "oi": oi_now, "dloi": dloi, "dloi24": dloi24, "new_oi": new_oi,
        "dvol": dvol, "tier": tier, "in_t23": in_t23, "in_t2": in_t2})


def finish(df: pl.DataFrame, bar_h: int) -> pl.DataFrame:
    """Add sig / z / log columns per symbol (EWMA hl 24 bars of rv over rows <= t-1)."""
    parts = []
    for (sym,), g in df.sort("symbol", "ts").group_by("symbol", maintain_order=True):
        rv = g["rv"].to_numpy()
        lrv = np.log(np.maximum(rv, 1e-12))
        lrv = np.where(np.isfinite(rv) & (rv > 0), lrv, np.nan)
        v = ewma_lag(rv, EWMA_HL)
        sig = np.sqrt(v)
        z = g["r"].to_numpy() / sig
        cls = "T1" if sym in T1 else "T23"
        parts.append(g.with_columns(pl.Series("sig", sig), pl.Series("z", z), pl.Series("logrv", lrv),
                                    pl.Series("logturn", np.log(np.maximum(g["turn"].to_numpy(), 1.0))),
                                    pl.lit(cls).alias("cls"), (pl.col("oi") * pl.col("close")).alias("oiusd"),
                                    pl.lit(bar_h).alias("bar_h")))
    return pl.concat(parts)


def aggregate(df1: pl.DataFrame, bar_h: int) -> pl.DataFrame:
    """1h rows -> bar_h-hour UTC buckets (bar close ts). Sums: r, rv, turn; last: levels; any: new_oi; >= 80 % hours."""
    b = bar_h * H
    g = df1.with_columns(((pl.col("ts") - H) // b * b + b).alias("tsb"))
    out = g.group_by("symbol", "tsb").agg(
        pl.col("r").sum().alias("r"), pl.col("r").is_not_null().sum().alias("nh"),
        pl.col("rv").sum().alias("rv"), pl.col("turn").sum().alias("turn"),
        *[pl.col(c).last() for c in ("close", "basis", "fund", "fund_ann", "fund_pct", "oi", "dloi24", "dvol", "tier",
                                     "in_t23", "in_t2")],
        pl.col("new_oi").any().alias("new_oi"),
        # d log OI over the bucket: change of the last known log OI vs the bucket before (computed below)
    ).rename({"tsb": "ts"}).sort("symbol", "ts")
    out = out.with_columns(pl.when(pl.col("nh") >= int(0.8 * bar_h)).then(pl.col("r")).otherwise(None).alias("r"),
                           pl.when(pl.col("nh") >= int(0.8 * bar_h)).then(pl.col("rv")).otherwise(None).alias("rv"))
    out = out.with_columns((pl.col("oi").log() - pl.col("oi").log().shift(1).over("symbol")).alias("dloi"))
    return out.drop("nh")


def build_panel() -> dict:
    aux = {k: pl.read_parquet(VOLTF / "aux" / f"{k}.parquet") for k in ("funding", "oi", "dvol")}
    tiers = _tiers()
    parts = []
    for s in L_UNIV:
        parts.append(symbol_1h(s, aux, tiers))
        print("built", s, flush=True)
    p1 = pl.concat(parts)
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {}
    for bh, df in ((1, p1), (4, aggregate(p1, 4)), (24, aggregate(p1, 24))):
        f = finish(df, bh)
        name = {1: "1h", 4: "4h", 24: "1d"}[bh]
        f.write_parquet(OUT / f"panel_{name}.parquet")
        cov = f.group_by("symbol").agg(
            pl.col("ts").filter(pl.col("z").is_not_nan() & pl.col("z").is_not_null()).min().alias("z_first"),
            pl.col("basis").is_not_null().mean().alias("basis_cov"), pl.col("fund_pct").is_not_null().mean().alias("fpct_cov"),
            pl.col("dloi").is_not_null().mean().alias("oi_cov"))
        meta[name] = {"rows": f.height, "coverage": cov.sort("symbol").to_dicts()}
    (OUT / "panel_meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    return meta


def load_panel(tf: str) -> pl.DataFrame:
    return pl.read_parquet(OUT / f"panel_{tf}.parquet")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["index", "panel"])
    a = ap.parse_args(argv)
    if a.cmd == "index":
        print(download_index())
    else:
        m = build_panel()
        print({k: v["rows"] for k, v in m.items()})


if __name__ == "__main__":
    main()
