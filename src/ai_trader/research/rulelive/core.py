"""RULELIVE estimators (registered in research/hypotheses_pending/RULELIVE.yaml; the pilot in premise.py runs the same code
on Binance 2021, which no test uses).

Per symbol, from frames.py:
  r9_units      RL-RB1-1H / RL-RB2-1H units: the first 1h close of each 1h-R9 episode (cell R9 at t, a non-null non-R9 cell
                at t-1; the labeller's hysteresis is the debounce). Long at that close; extreme = min 1h low over the 48 bars
                t-47..t; stop sigma = sigma_risk_next of the last closed 4h bar; post_cascade_study.place / walk / r_mult
                unchanged (0.5 sigma buffer, 4 sigma cap, 0.5 sigma floor, 2R target, 120 h time stop, 7.5 bp per side).
                Path: 168 1h bars from the entry close (post_cascade's path code): mdd = ln(min low / entry close),
                hours_to_low = argmin + 1. Arm R-RB-5: post_cascade_study.rb2 anchored at the last closed 4h bar.
  controls      one random 1h close per symbol-day with a non-null cell != R9 (seeded per symbol), same long geometry.
  flush_units   REP-RB1-BN: post_cascade_study.flush_events + rb1 + baseline on the 4h frame (r48, r48_thr, oi_dd, ema20 as
                load_symbol builds them; OI = the cached Binance 4h OI known at the close).
  px2_units     RL-PX2-TREND: trend_sleeves.compute_signals (zoo_ew spec A; tsmom_30d reported) on the 4h frame. Unit = a
                BLOCKED CANDIDATE: a 4h close t with |s_t| >= THETA (the live harness proposes a candidate at every active
                close of a symbol the book does not hold) where the 1h deviation dev = ln(c / EMA48) / rstd240
                (execution.gate.SymbolState.build) of the 1h row closing at t has |dev| >= 2 and side = -sign(dev)
                (gate.py R-PX-2). Immediate leg: enter at close t, stop STOP_K x sigma_risk_next_t, exit at the stop (1h bars,
                gap -> open) or at the signal-flat close E (first close after t with s x side <= 0). Gated leg (what the
                live gate produces): the first close k in (t, E) with s_k x side >= THETA and no block, same leg rules;
                none -> 0 R. D = R_imm - R_del (trend_sleeves.net_r, live peg costs). R-PX-9 is applied to neither. The
                subset that are trend_sleeves.walk entries (the unconstrained stream) is reported.
"""

from __future__ import annotations

import math
import zlib

import numpy as np
import polars as pl

from ai_trader.research.rulelive import common as C
from ai_trader.research.rulelive import frames as F

EXTREME_BARS = 48
PATH_H = 168


def _rng(sym: str, salt: int = 0) -> np.random.Generator:
    return np.random.default_rng([C.SEED, zlib.crc32(sym.encode()), salt])


def _ms(col: pl.Series) -> np.ndarray:
    return col.dt.epoch("ms").to_numpy().astype(np.int64)


def _long_trade(path: dict, close_ms: int, entry: float, extreme: float, sigma: float) -> dict:
    from ai_trader.research import post_cascade_study as PC

    p = PC.place(+1, entry, extreme, sigma)
    if p is None:
        return {"status": "blocked"}
    stop, target, ks, capped = p
    w = PC.walk(path, close_ms, +1, entry, stop, target)
    if w is None:
        return {"status": "unresolved"}
    return {"status": "traded", "R": PC.r_mult(+1, entry, stop, w["exit"], PC.D["cost_side"], PC.D["cost_side"]), "why": w["why"],
            "stop_sigma": ks, "capped": capped}


def _path_stats(path: dict, close_ms: int, entry: float) -> dict | None:
    ts = path["ts"]
    i0, i1 = np.searchsorted(ts, close_ms), np.searchsorted(ts, close_ms + PATH_H * C.H1)
    if not (len(ts) and ts[-1] >= close_ms + (PATH_H - 1) * C.H1 and i1 > i0):
        return None
    lo = path["l"][i0:i1]
    j = int(np.argmin(lo))
    return {"mdd": math.log(lo[j] / entry), "hours_to_low": j + 1}


def prep_4h(f4: pl.DataFrame) -> pl.DataFrame:
    """Columns post_cascade_study.load_symbol adds (r48, r48_thr, oi_dd, ema20); open_interest must exist (may be null)."""
    from ai_trader.research import post_cascade_study as PC

    D = PC.D
    k = D["r48_bars"]
    if "open_interest" not in f4.columns:
        f4 = f4.with_columns(pl.lit(None, dtype=pl.Float64).alias("open_interest"))
    f4 = f4.with_columns((pl.col("close").log() - pl.col("close").log().shift(k)).alias("r48"))
    return f4.with_columns(
        pl.col("r48").rolling_quantile(D["r48_pct"], window_size=D["r48_window_bars"], min_samples=D["r48_min_bars"]).shift(1).alias("r48_thr"),
        (pl.col("open_interest") / pl.col("open_interest").rolling_max(D["oi_window_bars"], min_samples=D["oi_window_bars"]) - 1).alias("oi_dd"),
        pl.col("close").ewm_mean(span=D["ema_span"], adjust=False).alias("ema20"),
    )


# ============================================================================ RL-RB1-1H / RL-RB2-1H
def r9_units(sym: str, f1: pl.DataFrame, f4: pl.DataFrame, with_controls: bool = True) -> dict:
    from ai_trader.research import post_cascade_study as PC

    path = F.path_1h(f1)
    cell = f1["cell"].to_list()
    cms = _ms(f1["close_ts"])
    close = f1["close"].to_numpy()
    low = f1["low"].to_numpy()
    sig = F.sigma4_at(f4, cms)
    f4p = prep_4h(f4)
    s4 = {"sym": sym, "f": f4p, "h1": path}
    c4 = _ms(f4p["close_ts"])
    units, ctrl = [], []
    for t in range(1, len(cell)):
        if cell[t] != "R9" or cell[t - 1] in (None, "R9") or t < EXTREME_BARS:
            continue
        ext = float(low[t - EXTREME_BARS + 1:t + 1].min())
        tr = _long_trade(path, int(cms[t]), float(close[t]), ext, float(sig[t]))
        u = {"symbol": sym, "entry_ms": int(cms[t]), **tr, "path": _path_stats(path, int(cms[t]), float(close[t]))}
        k4 = int(np.searchsorted(c4, cms[t], side="right")) - 1
        if k4 >= 13:
            r = PC.rb2(s4, k4)
            u["rb5"] = {"R": r.get("R"), "status": "traded" if r and "R" in r else ("no_setup" if r and r.get("no_setup") else "other")} if r else None
        units.append(u)
    if with_controls:
        rng = _rng(sym)
        day = cms // C.DAY
        ok = np.array([c is not None and c != "R9" for c in cell]) & np.isfinite(sig)
        ok[:EXTREME_BARS] = False
        idx = np.flatnonzero(ok)
        if len(idx):
            d = day[idx]
            starts = np.r_[0, np.flatnonzero(np.diff(d)) + 1]
            ends = np.r_[starts[1:], len(idx)]
            for a, b in zip(starts, ends, strict=True):
                t = int(idx[a + rng.integers(0, b - a)])
                ext = float(low[t - EXTREME_BARS + 1:t + 1].min())
                tr = _long_trade(path, int(cms[t]), float(close[t]), ext, float(sig[t]))
                if tr["status"] == "traded":
                    ctrl.append({"symbol": sym, "entry_ms": int(cms[t]), "R": tr["R"]})
    return {"units": units, "controls": ctrl}


# ============================================================================ REP-RB1-BN
def flush_units(sym: str, f1: pl.DataFrame, f4: pl.DataFrame) -> dict:
    from ai_trader.research import post_cascade_study as PC

    f = prep_4h(f4)
    if f.height < PC.D["r48_min_bars"] + 100:
        return {"events": [], "baseline": []}
    s = {"sym": sym, "f": f, "h1": F.path_1h(f1)}
    evs = PC.flush_events(f)
    out = []
    for t in evs:
        row = f.row(t, named=True)
        st = int(row["close_ts"].timestamp() * 1000)
        r1 = PC.rb1(s, t)
        out.append({"symbol": sym, "t": t, "flush_ms": st, "entry_ms": int(f["close_ts"][t + 1].timestamp() * 1000) if t + 1 < f.height else None,
                    "R": r1.get("R") if r1 else None, "status": ("traded" if r1 and "R" in r1 else "blocked" if (r1 is None or r1.get("blocked")) else "unresolved"),
                    "path": _path_stats(s["h1"], st, float(row["close"]))})
    base = [{"symbol": sym, "entry_ms": int(b["entry_ts"].timestamp() * 1000), "R": b["R"], "side": b["side"], "cell": b["cell"]}
            for b in PC.baseline(s, evs, _rng(sym, 1))]
    return {"events": out, "baseline": base}


# ============================================================================ RL-PX2-TREND
def dev_1h(f1: pl.DataFrame) -> np.ndarray:
    from ai_trader.execution.gate import DEV_SPAN, DEV_STD
    from ai_trader.strategies.trend import ema, rstd, safe_div

    c = f1["close"].to_numpy().astype(float)
    raw = np.log(c) - np.log(ema(c, DEV_SPAN))
    sd = rstd(raw, DEV_STD, DEV_STD // 2)
    return safe_div(raw, np.where(sd > 0, sd, np.nan))


def px2_units(sym: str, f1: pl.DataFrame, f4: pl.DataFrame, signal: str = "zoo_ew") -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.execution.gate import FADE_SIGMA

    if f4.height < TS.lookback_bars() + 10:
        return {"rows": [], "n_trades": 0}
    sg = TS.compute_signals(f4)
    s = np.nan_to_num(np.asarray(sg[signal], float))
    cms = _ms(f4["close_ts"])
    close = f4["close"].to_numpy().astype(float)
    sig = f4["sigma_risk_next"].cast(pl.Float64).fill_null(np.nan).to_numpy().astype(float)
    s[: TS.lookback_bars()] = 0.0                    # the zoo is not warm before its lookback (SymbolSignals.warm)
    path = F.path_1h(f1)
    w = TS.walk(cms, close, s, sig, path)
    dv = dev_1h(f1)
    c1 = _ms(f1["close_ts"])
    j = np.searchsorted(c1, cms, side="right") - 1
    dev4 = np.where((j >= 0) & (c1[np.clip(j, 0, None)] == cms), dv[np.clip(j, 0, None)], np.nan)
    ts, o, h, lo = path["ts"], path["o"], path["h"], path["l"]
    a = np.r_[np.searchsorted(ts, cms, side="left"), len(ts)]
    costs = TS._costs()

    def blocked(k: int, side: int) -> bool:
        d = dev4[k]
        return bool(np.isfinite(d) and abs(d) >= FADE_SIGMA and side == -int(np.sign(d)))

    def leg(k: int, E: int, side: int) -> float:
        px = float(close[k])
        stop = px * math.exp(-side * TS.STOP_K * float(sig[k]))
        ex = float(close[E])
        for i in range(int(a[k]), int(a[E])):
            if (side > 0 and lo[i] <= stop) or (side < 0 and h[i] >= stop):
                gap = (side > 0 and o[i] < stop) or (side < 0 and o[i] > stop)
                ex = float(o[i]) if gap else float(stop)
                break
        return TS.net_r(side, px, stop, ex, "peg", costs)

    walk_entries = {int(x["entry_ms"]) for x in w["trades"]}
    rows = []
    for t in range(len(s)):
        if abs(s[t]) < TS.THETA or not (np.isfinite(sig[t]) and sig[t] > 0):
            continue
        side = 1 if s[t] > 0 else -1
        if not blocked(t, side):
            continue
        Es = np.flatnonzero((np.arange(len(s)) > t) & (s * side <= TS.EXIT_THR))
        if not len(Es):
            continue
        E = int(Es[0])
        r_imm = leg(t, E, side)
        r_del, kd = 0.0, None
        for k in range(t + 1, E):
            if s[k] * side >= TS.THETA and np.isfinite(sig[k]) and sig[k] > 0 and not blocked(k, side):
                kd = k
                break
        if kd is not None:
            r_del = leg(kd, E, side)
        rows.append({"symbol": sym, "entry_ms": int(cms[t]), "side": side, "dev": float(dev4[t]), "R_imm": r_imm, "R_del": r_del,
                     "D": r_imm - r_del, "delayed": kd is not None, "delay_bars": (kd - t) if kd is not None else None, "E_bars": E - t,
                     "walk_entry": int(cms[t]) in walk_entries})
    return {"rows": rows, "n_trades": len(w["trades"]), "entries_ms": [int(x["entry_ms"]) for x in w["trades"]]}


# ============================================================================ universes
def bn_symbols() -> list[str]:
    from ai_trader.research.rulelive.bncache import symbols

    return [s for s in symbols() if (C.BN / f"{s}.parquet").exists()]


def bybit_symbols() -> list[str]:
    from ai_trader.agent.trend_sleeves import UNIVERSE_L

    return list(UNIVERSE_L)


def frames_for(venue: str, sym: str, oi: bool = False) -> tuple[pl.DataFrame, pl.DataFrame]:
    if venue == "bn":
        return F.bn_frame_1h(sym), F.bn_frame_4h(sym, oi=oi)
    return F.bybit_frame(sym, "1h"), F.bybit_frame(sym, "4h", oi=oi)
