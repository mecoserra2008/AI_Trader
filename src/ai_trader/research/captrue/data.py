"""CAPTRUE streams.

Bybit-only coins (MEC-STOPTRUTH-BYNEW), one symbol at a time (coin_walk):
  universe  sighar.data.by_new_coins() (frozen at 02d4a09): STRESSCORR / SIGAUD's crypto by1h universe (by1h minus TradFi minus
            SPYUSDT) minus vovrep's pegged tokens, minus every coin with a casclong/bn1h file ('new'); 'overlap' = by1h coins
            with a bn1h file in DESKXR's primary Binance set (the control arm).
  1h bars   stresscorr.data.read_by1h (casclong/by1h, duplicate ts keep last), stresscorr.data.valid_bars (filler runs >= 3 h
            and non-positive closes removed), bars opening before BY_END; v = qv / close, turnover = qv.
  4h frame  cryeq.cap._Stand (complete 4h bars on 00/04/.. UTC from those 1h bars) -> research.frame.market_frame(sym, '4h',
            AS_OF, funding=False, oi=False) with the stop sigma forced to robust_bc (STOPBN's frame_4h), the listing burn-in
            applied ONLY when the coin's first by1h bar is after the file start 2024-12-01 (SIGHAR's rule: a first bar at
            the file start is not a listing).
  signals   agent.trend_sleeves.signals_from_frame (zoo_ew = WS16 spec A, stop sigma = sigma_risk_next), masked on the first
            lookback_bars() (414) closes.
  stream    gateaud.cap.Stepper with the pinned cap's stop multiple trend_sleeves.stop_k(4.0) = 3.96 (the live trend sleeve
            under the pinned 4.0 cap) from 2024-07-01; every closed entry is walked again by gateaud.cap.truth_walk with a
            6-sigma stop (the truth estimand) and a 5-sigma stop (arm), same signal exit. Unresolved walks (no exit before the
            data end) are dropped by truth_walk.
The premise calls coin_walk(.., with_mae=False): every MAE column is dropped before anything is returned.
"""

from __future__ import annotations

import gc

import numpy as np
import polars as pl

from . import common as C


def universe() -> tuple[list[str], list[str], dict]:
    from ai_trader.research.sighar.data import by_new_coins

    return by_new_coins()


def bars_1h(sym: str) -> tuple[pl.DataFrame, dict]:
    from ai_trader.research.stresscorr.data import read_by1h, valid_bars

    raw = read_by1h(sym)
    n0 = raw.height
    if n0 == 0:
        return pl.DataFrame(), {"rows": 0}
    raw = raw.filter(pl.Series(valid_bars(raw))).filter(pl.col("ts") < C.BY_END)
    b1 = raw.select(pl.col("ts").cast(pl.Int64), pl.col("open").cast(pl.Float64).alias("o"), pl.col("high").cast(pl.Float64).alias("h"),
                    pl.col("low").cast(pl.Float64).alias("l"), pl.col("close").cast(pl.Float64).alias("c"),
                    (pl.col("qv").cast(pl.Float64).fill_null(0.0) / pl.col("close").cast(pl.Float64)).alias("v"),
                    pl.col("qv").cast(pl.Float64).fill_null(0.0).alias("turnover")).sort("ts").unique("ts", keep="last").sort("ts")
    first = int(b1["ts"].min()) if b1.height else None
    return b1, {"rows": n0, "removed": n0 - raw.height, "first_ms": first, "last_ms": int(b1["ts"].max()) if b1.height else None,
                "burn_in": bool(first is not None and first > C.BY_FILE_START)}


def frame_4h(sym: str, b1: pl.DataFrame, burn_in: bool) -> pl.DataFrame:
    from ai_trader.research.cryeq.cap import _Stand
    from ai_trader.research.frame import market_frame
    from ai_trader.risk import sigma as SG

    st = _Stand(b1)
    tok = SG._FORCE_RBC.set(True)
    try:
        return market_frame(sym, "4h", C.AS_OF, funding=False, oi=False, lake=st, burn_in=burn_in)
    finally:
        SG._FORCE_RBC.reset(tok)


def coin_stream(sym: str) -> tuple[dict | None, dict, pl.DataFrame | None]:
    """GATEAUD's stream layout for one by1h coin: ({"symbols": [sym], "data": {sym: ...}}, info, 4h closes)."""
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.stopbn.data import path_1h

    b1, info = bars_1h(sym)
    if b1.height < 24 * 80:
        return None, {**info, "short": True}, None
    f4 = frame_4h(sym, b1, info["burn_in"])
    if f4.height == 0:
        return None, {**info, "short": True}, None
    sg = TS.signals_from_frame(sym, f4, C.AS_OF)
    lb = TS.lookback_bars()
    if not sg.warm or len(sg.close_ms) <= lb:
        return None, {**info, "warm": False}, None
    sv = np.asarray(sg.s["zoo_ew"], float).copy()
    sv[:lb] = np.nan
    d = {"close_ms": sg.close_ms, "close": sg.close, "sigma": sg.sigma4, "s": sv, "path": path_1h(b1), "first_warm_ms": int(sg.close_ms[lb])}
    closes = f4.select(pl.col("close_ts").dt.epoch("ms").alias("close_ms"), pl.col("close").alias("mine"))
    del b1, f4
    return {"symbols": [sym], "data": {sym: d}}, {**info, "warm": True, "first_warm_ms": d["first_warm_ms"]}, closes


def close_check(sym: str, closes: pl.DataFrame) -> dict:
    p = C.ROOT / "data" / "research" / "casclong" / "by4h" / f"{sym}.parquet"
    if not p.exists():
        return {"by4h": False}
    b4 = pl.read_parquet(p, columns=["close_ms", "c"]).filter(pl.col("c").is_not_null() & pl.col("c").is_not_nan())
    j = closes.join(b4, on="close_ms", how="inner")
    eq = int((((j["mine"] - j["c"]).abs()) <= 1e-12 * j["c"].abs()).sum()) if j.height else 0
    return {"by4h": True, "matched": j.height, "equal": eq}


def walk_stream(st: dict, start_ms: int, end_ms: int, *, with_mae: bool) -> pl.DataFrame:
    """Closed entries of the pinned-cap stream (stop_k(4.0)) with their 6- and 5-sigma truth walks."""
    from ai_trader.agent.trend_sleeves import stop_k
    from ai_trader.research.gateaud import cap as GC

    k = stop_k(C.PRIOR_CAP)
    rows = []
    for s in st["symbols"]:
        sp = GC.Stepper(s, st["data"][s], start_ms)
        sp.advance(end_ms, lambda _t: k)
        rows += sp.trades
    if not rows:
        return pl.DataFrame()
    tr = pl.DataFrame(rows)
    t6 = GC.truth_walk(st, tr, C.TRUTH_K)
    t5 = GC.truth_walk(st, tr, C.ARM_TRUTH_K)
    out = tr.select("symbol", "side", "entry_ms", "exit_ms", "why", "net_r", "sigma", "mae_sigma")
    if t6.height:
        out = out.join(t6.rename({"exit6_ms": "exit6_ms", "why6": "why6", "mae6_sigma": "mae6", "net_r6": "net_r6"}), on=["symbol", "entry_ms"], how="left")
    if t5.height:
        out = out.join(t5.rename({"exit6_ms": "exit5_ms", "why6": "why5", "mae6_sigma": "mae5", "net_r6": "net_r5"}), on=["symbol", "entry_ms"], how="left")
    if not with_mae:
        out = out.drop([c for c in ("mae_sigma", "mae6", "mae5") if c in out.columns])
    return out


def coin_walk(sym: str, *, with_mae: bool, check_close: bool = False) -> tuple[pl.DataFrame, dict]:
    st, info, closes = coin_stream(sym)
    if st is None:
        return pl.DataFrame(), info
    if check_close:
        info["close_check"] = close_check(sym, closes)
    d = st["data"][sym]
    info["signal_closes"] = {seg: int(np.sum((np.abs(np.nan_to_num(np.asarray(d["s"], float))) >= 0.30) & (d["close_ms"] >= lo) & (d["close_ms"] < hi)))
                             for seg, (lo, hi) in C.BY_SEGS.items()}
    info["last_close_ms"] = int(d["close_ms"][-1])
    tr = walk_stream(st, C.BY_SEGS["IS"][0], C.BY_END + 10 * C.DAY, with_mae=with_mae)
    del st, closes
    gc.collect()
    return tr, info


def listing(symbols: list[str], first_ms: dict[str, int | None]) -> dict:
    """sighar.data.listing_ms (frozen): the earlier of the file's first bar (if after the file start) and the Bybit launch time."""
    from ai_trader.research.sighar.data import listing_ms

    return listing_ms(symbols, first_ms, C.BY_FILE_START)


def coins_panel(symbols: list[str], *, with_mae: bool, check_close: bool = False, tag: str = "") -> tuple[pl.DataFrame, dict]:
    parts, info = [], {}
    for i, s in enumerate(symbols):
        try:
            tr, inf = coin_walk(s, with_mae=with_mae, check_close=check_close)
        except Exception as e:  # noqa: BLE001 - a coin whose frame fails is counted, never silently dropped
            tr, inf = pl.DataFrame(), {"error": f"{type(e).__name__}: {e}"}
        info[s] = inf
        if tr.height:
            parts.append(tr)
        if i % 50 == 0:
            C.log(f"[{tag}] {i}/{len(symbols)} {s}: {tr.height} trades")
    df = pl.concat(parts, how="diagonal_relaxed") if parts else pl.DataFrame()
    return df, info
