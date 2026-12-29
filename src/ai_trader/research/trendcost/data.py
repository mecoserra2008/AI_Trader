"""TRENDCOST data access (read-only, point in time at common.AS_OF): the frozen trade sample, prices at fixed offsets from
each 4h close (Binance USDT-M 1m klines as the named sub-hour proxy, Bybit last 1h bars for the paper fill, Bybit flow_1m
for the proxy check), the recorded posting times, and the per-trade funding forecast inputs.

Price conventions:
  Binance price at time T = the close of the 1m kline whose open time is T - 1 min (the last minute completed at T); the
    reference at the 4h close c is that price at T = c. Missing klines give NaN (never a neighbour).
  Bybit paper fill at c + 60 min = the open of the 1h bar opening at c + 1 h (exec_intents.rs effective_ts rounds the
    intent time up to the 1h grid); the stream's entry is the 4h close (= the close of the 1h bar ending at c).
  Bybit flow_1m price at T = the close of the 1m candle opening at T - 1 min (last trade, carried forward).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ai_trader.research.trendcost import common as C

_LAKE = None


def lake():
    """One Lake per process with DuckDB capped (the governor slot is 1,000 MB)."""
    global _LAKE
    if _LAKE is None:
        from ai_trader.storage.lake import Lake

        _LAKE = Lake()
        try:
            _LAKE.con.execute("SET memory_limit = '450MB'")
            _LAKE.con.execute("SET threads = 1")
        except Exception:  # noqa: BLE001, S110 - a lake without a DuckDB connection attribute keeps its defaults
            pass
    return _LAKE


# ============================================================================ the frozen trade sample
def trades() -> pl.DataFrame:
    """PKTAUD's 4,941 frozen WS16 stream trades with sigma_4h (from the stop), entry day / week and the LATCOST segment
    (llm_in_sample 2021-07-01 <= entry < 2026-07-01; clean_holdout >= 2026-07-01; earlier entries 'pre')."""
    d = pl.read_parquet(C.PKT / "er_trades.parquet")
    sig = C.sigma_from_stop(d["entry"].to_numpy(), d["stop"].to_numpy())
    seg = np.where(d["entry_ms"].to_numpy() >= C.ms(C.CUT), "HO", np.where(d["entry_ms"].to_numpy() >= C.ms(C.IS_START), "IS", "pre"))
    return d.with_columns(pl.Series("sigma4", sig), pl.Series("lat_seg", seg), (pl.col("entry_ms") // C.DAY).alias("eday"),
                          (pl.col("exit_ms") - pl.col("entry_ms")).truediv(C.H1).alias("hold_h"))


# ============================================================================ Binance 1m proxy
def binance_symbols() -> set[str]:
    return {p.name for p in C.KL.iterdir() if p.is_dir()} if C.KL.is_dir() else set()


class BinanceMinutes:
    """One coin's stored Binance 1m closes (open time ms -> close, float). Years loaded on demand, one at a time."""

    def __init__(self, sym: str):
        self.sym = sym
        self.ts = np.zeros(0, np.int64)
        self.close = np.zeros(0)
        self.loaded: set[int] = set()

    def _load(self, years) -> None:
        need = sorted({int(y) for y in years} - self.loaded)
        parts_t, parts_c = [self.ts], [self.close]
        for y in need:
            f = C.KL / self.sym / f"{y}.parquet"
            self.loaded.add(y)
            if not f.is_file():
                continue
            d = pl.read_parquet(f, columns=["ts", "px_exp", "close"])
            sc = np.power(10.0, -d["px_exp"].to_numpy().astype(float))
            parts_t.append(d["ts"].to_numpy().astype(np.int64))
            parts_c.append(d["close"].to_numpy().astype(float) * sc)
        if len(parts_t) > 1:
            t = np.concatenate(parts_t)
            c = np.concatenate(parts_c)
            o = np.argsort(t, kind="stable")
            t, c = t[o], c[o]
            keep = np.r_[True, np.diff(t) != 0]
            self.ts, self.close = t[keep], c[keep]

    def price_at(self, t_ms) -> np.ndarray:
        """Close of the 1m kline opening at T - 1 min, NaN where it is missing."""
        t = np.asarray(t_ms, np.int64)
        if len(t) == 0:
            return np.zeros(0)
        yrs = {int(y) for y in (t - C.MIN).astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970}
        self._load(yrs)
        k = t - C.MIN
        j = np.searchsorted(self.ts, k)
        j2 = np.minimum(j, max(len(self.ts) - 1, 0))
        out = np.full(len(t), np.nan)
        if len(self.ts):
            hit = self.ts[j2] == k
            out[hit] = self.close[j2[hit]]
        return out

    def last_ts(self) -> int | None:
        fs = sorted((C.KL / self.sym).glob("*.parquet"))
        if not fs:
            return None
        d = pl.read_parquet(fs[-1], columns=["ts"])
        return int(d["ts"].max()) if d.height else None


# ============================================================================ Bybit last 1h bars
def bybit_1h(sym: str, start=None) -> dict[str, np.ndarray]:
    b = lake().read_asof("bars", C.AS_OF, symbols=[sym], start=start, filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                         columns=["symbol", "event_ts", "open", "close"])
    b = b.sort("event_ts")
    return {"t": b["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64), "o": b["open"].to_numpy().astype(float), "c": b["close"].to_numpy().astype(float)}


def _exact(ts: np.ndarray, vals: np.ndarray, t) -> np.ndarray:
    t = np.asarray(t, np.int64)
    out = np.full(len(t), np.nan)
    if len(ts) == 0 or len(t) == 0:
        return out
    j = np.minimum(np.searchsorted(ts, t), len(ts) - 1)
    hit = ts[j] == t
    out[hit] = vals[j[hit]]
    return out


def bybit_open_at(b: dict, t) -> np.ndarray:
    """Open of the 1h bar opening at t."""
    return _exact(b["t"], b["o"], t)


def bybit_close_at(b: dict, t) -> np.ndarray:
    """Close of the 1h bar ending at t (opening at t - 1 h)."""
    return _exact(b["t"], b["c"], np.asarray(t, np.int64) - C.H1)


# ============================================================================ Bybit flow_1m (proxy check only)
def flow_1m_closes(syms, t0_ms: int, t1_ms: int) -> pl.DataFrame:
    from datetime import UTC, datetime

    s = datetime.fromtimestamp(t0_ms / 1000, UTC)
    f = lake().read_asof("flow_1m", C.AS_OF, symbols=list(syms), start=s, filters={"venue": "bybit", "category": "linear"},
                         columns=["symbol", "event_ts", "close"])
    f = f.with_columns(pl.col("event_ts").dt.epoch("ms").alias("t")).filter(pl.col("t") < t1_ms)
    return f.select("symbol", "t", "close").sort(["symbol", "t"])


# ============================================================================ recorded posting times (timestamps only)
def posting_all() -> list[dict]:
    """Every recorded AI session (session.json book_run 'ai', not a pipeline test or dry run, slot on the 4h grid, decided_at
    present), one per slot (the earliest as_of): COSTSESS's pegt.posting_times without COSTAUD's window."""
    from ai_trader.research.costsess import pegt as PG

    keep: dict[int, dict] = {}
    for r in PG.sessions_raw():
        if not r.get("has_session") or r.get("book_run") != "ai" or r.get("pipeline_test") or r.get("dry_run"):
            continue
        sl, dec, a = r.get("slot"), r.get("decided_at"), r.get("as_of")
        if sl is None or dec is None or a is None or sl.hour % 4 or sl.minute or sl.second:
            continue
        k = C.ms(sl)
        if k not in keep or C.ms(a) < keep[k]["asof_ms"]:
            keep[k] = {"id": r["id"], "close_ms": k, "asof_ms": C.ms(a), "post_ms": C.ms(dec)}
    return [keep[k] for k in sorted(keep)]


# ============================================================================ the lag table
def lag_table(T: pl.DataFrame, offsets_bin: tuple[int, ...], paper: bool = True, exits: bool = True, real_posts: list[dict] | None = None) -> pl.DataFrame:
    """Per trade: Binance prices at the entry close + each offset (minutes; 0 = the reference) as columns b{offset}
    (negative offsets as bm{|offset|}); Bybit's paper fill (open at close + 1 h) and the 1h bar ending at the close; for
    signal exits the same at the exit close (x-prefixed); for entries at a recorded AI slot, the Binance price at the
    session's decided_at floored to the minute (b_post) and its lag."""
    posts = {p["close_ms"]: p for p in (real_posts or [])}
    have = binance_symbols()
    out = []
    for (sym,), g in T.group_by("symbol", maintain_order=True):
        e = g["entry_ms"].to_numpy().astype(np.int64)
        x = g["exit_ms"].to_numpy().astype(np.int64)
        sig_exit = (g["why"].to_numpy() == "signal")
        cols = {}
        if sym in have:
            bm = BinanceMinutes(sym)
            for o in sorted(set(offsets_bin) | {0}):
                name = f"b{o}" if o >= 0 else f"bm{-o}"
                cols[name] = bm.price_at(e + o * C.MIN)
                if exits and o >= 0:
                    cols["x" + name] = np.where(sig_exit, bm.price_at(x + o * C.MIN), np.nan)
            pm = np.array([((posts[t]["post_ms"] // C.MIN) * C.MIN) if t in posts else -1 for t in e], np.int64)
            cols["b_post"] = np.where(pm > 0, bm.price_at(np.where(pm > 0, pm, 0)), np.nan)
            cols["post_lag_min"] = np.where(pm > 0, (pm - e) / C.MIN, np.nan)
            del bm
        else:
            for o in sorted(set(offsets_bin) | {0}):
                name = f"b{o}" if o >= 0 else f"bm{-o}"
                cols[name] = np.full(len(e), np.nan)
                if exits and o >= 0:
                    cols["x" + name] = np.full(len(e), np.nan)
            cols["b_post"] = np.full(len(e), np.nan)
            cols["post_lag_min"] = np.full(len(e), np.nan)
        if paper:
            b = bybit_1h(sym)
            cols["y_open60"] = bybit_open_at(b, e + C.H1)
            cols["y_close0"] = bybit_close_at(b, e)
            cols["y_open_m60"] = bybit_open_at(b, e - C.H1)          # the 1h bar ending at the close (placebo window)
            if exits:
                cols["xy_open60"] = np.where(sig_exit, bybit_open_at(b, x + C.H1), np.nan)
                cols["xy_close0"] = np.where(sig_exit, bybit_close_at(b, x), np.nan)
            del b
        out.append(g.with_columns(*[pl.Series(k, v, dtype=pl.Float64) for k, v in cols.items()]))
        C.log("lag_table", sym, g.height, "binance" if sym in have else "no binance")
    return pl.concat(out, how="diagonal_relaxed")


def closes_proxy(sym: str, lo_ms: int, hi_ms: int) -> pl.DataFrame:
    """All 4h closes of one coin in [lo, hi) (UTC grid): unsigned 60-minute moves on Binance (close + 60 min vs close) and
    on Bybit (the open at close + 1 h vs the 1h close at the close), for the proxy check; also the 13-minute Binance move
    (for the flow_1m check)."""
    c = np.arange((lo_ms // C.H4) * C.H4 + (C.H4 if lo_ms % C.H4 else 0), hi_ms, C.H4, dtype=np.int64)
    bm = BinanceMinutes(sym)
    b0, b60, b13 = bm.price_at(c), bm.price_at(c + C.H1), bm.price_at(c + 13 * C.MIN)
    b = bybit_1h(sym, start=None)
    y0, y60 = bybit_close_at(b, c), bybit_open_at(b, c + C.H1)
    return pl.DataFrame({"symbol": sym, "t": c, "x_bin60": np.log(b60 / b0) * 1e4, "x_byb60": np.log(y60 / y0) * 1e4, "x_bin13": np.log(b13 / b0) * 1e4})


# ============================================================================ funding forecast inputs (OSA-ERFUND-FC)
def funding_symbols(symbols) -> dict:
    """v1ccost.fund.load_symbols at common.AS_OF (settlement times, rates, intervals; one symbol at a time)."""
    from ai_trader.research.v1ccost import fund as FU

    return FU.load_symbols(symbols, C.AS_OF)


def fc_inputs(T: pl.DataFrame, by: dict, t_col: str = "entry_ms") -> pl.DataFrame:
    """Per trade, at time t (the entry, or a placebo origin): the coin's trailing 7-day mean rate and settlement count, the
    interval in force, the spec's median hold of trades closed in (t - 365 d, t] and the side's mean F_R of trades closed in
    (t - 365 d, t] (both specs pooled); counts; forecasts (fc: trailing rate; fc_base: the fixed 0.01 % / 8 h leg)."""
    ex = T["exit_ms"].to_numpy().astype(np.int64)
    hold = T["hold_h"].to_numpy().astype(float)
    spec = T["spec"].to_numpy()
    side = T["side"].to_numpy().astype(int)
    fr = T["F_R"].to_numpy().astype(float)
    rows = []
    for r, t in zip(T.iter_rows(named=True), T[t_col].to_numpy().astype(np.int64), strict=True):
        sf = by[r["symbol"]]
        rbar, n7 = C.trailing_mean_rate(sf.t, sf.rate, int(t))
        iv = C.interval_at(sf.t, int(t))
        hm, nh = C.trailing_stat(ex[spec == r["spec"]], hold[spec == r["spec"]], int(t), how="median")
        fl, nf = C.trailing_stat(ex[side == r["side"]], fr[side == r["side"]], int(t), how="mean")
        fc = C.forecast_r(r["side"], rbar, hm, iv, r["entry"], r["stop"])
        fb = C.forecast_r(r["side"], C.BASE_RATE_8H * iv / 8.0 if np.isfinite(iv) else float("nan"), hm, iv, r["entry"], r["stop"])
        rows.append({"rbar7": rbar, "n7": n7, "interval_h": iv, "hold_med": hm, "n_hold": nh, "flat": fl, "n_flat": nf, "fc": fc, "fc_base": fb})
    return T.with_columns(*[pl.Series(k, [x[k] for x in rows], dtype=pl.Float64) for k in rows[0]]) if rows else T


def placebo_target(T: pl.DataFrame, by: dict) -> pl.DataFrame:
    """Pilot only (never the target): t0 = entry - realised hold; PF_R = funding the same side and size would have paid on
    settlements in (t0, entry] at a constant price (side x sum of rates x entry / den)."""
    t0, pf = [], []
    for r in T.iter_rows(named=True):
        sf = by[r["symbol"]]
        a = int(np.searchsorted(sf.t, int(r["entry_ms"] - (r["exit_ms"] - r["entry_ms"])), "right"))
        b = int(np.searchsorted(sf.t, int(r["entry_ms"]), "right"))
        den = abs(r["entry"] - r["stop"]) + r["entry"] * C.C_RT
        t0.append(int(r["entry_ms"] - (r["exit_ms"] - r["entry_ms"])))
        pf.append(float(r["side"] * np.sum(sf.rate[a:b]) * r["entry"] / den) if b > a else 0.0)
    return T.with_columns(pl.Series("t0_placebo", t0, dtype=pl.Int64), pl.Series("PF_R", pf, dtype=pl.Float64))
