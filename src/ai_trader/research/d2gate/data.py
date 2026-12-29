"""D2GATE data: Binance 1m klines -> the live gate's 5m grid -> Lee-Mykland 5m jump flags, cut into release / baseline
windows; optionally the coin's own replayed D3 state (the live gate's 90-day-window replay, liquidation term 0).

Definitions (frozen at the premise commit):
- minute table: repl2.common's filler rule on every stored year of the symbol (rows dropped), a minute is valid when its
  row survives and n_trades > 0. lean_klines() reproduces repl2.common.read_klines with numpy (the premise checks equality)
  because the polars path peaks near the 800 MB governor cap on 6-year symbols.
- 5m grid: repl2.d3bn.grid5 = gates.five_minute (a 5m return needs five valid minutes); bin open = the first minute.
- jump flag y: ws05_tails.lm_detect on the coin's full 5m series with the live gate's name convention (gates.self_series
  builds Series(f"{name}_flow5m", ..., 288), so lm_detect uses min_share 0.3): |r / f| / sigma_bv > 4.3046, f the trailing
  90-day hour-of-day factor (past days only), sigma_bv bipower over the previous day. y = jump & finite z.
- ok bin: finite z and a valid bin-open minute (GATEAUD / REPL-2's rule).
- D3 own state (arm and AUD-D2-TAIL-UNC): repl2.d3bn.build on the minutes of [D - 91 d, D + 1 d) for day D (its own
  90-day window logic, release multiplier from the calendar, liquidation term 0); elevated = ratio >= gates.THRESHOLD;
  state_ok = d3bn's ok.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from . import common as C

COLS = ["ts", "px_exp", "open", "high", "low", "close", "volume", "quote_vol", "n_trades"]


def kline_files(sym: str):
    return sorted((C.BNK / sym).glob("*.parquet"))


def lean_klines(sym: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """(minute, close, valid) as numpy after the filler rule; equal to repl2.common.read_klines(sym)."""
    from ai_trader.research.repl2.common import FILLER_N, filler_mask

    fs = kline_files(sym)
    if not fs:
        return np.zeros(0, np.int64), np.zeros(0), np.zeros(0, bool), {"rows": 0}
    parts = {k: [] for k in COLS}
    for f in fs:
        d = pl.read_parquet(f, columns=COLS)
        sc = 10.0 ** (-d["px_exp"].cast(pl.Float64).to_numpy())
        parts["ts"].append(d["ts"].to_numpy().astype(np.int64))
        for k in ("open", "high", "low", "close"):
            parts[k].append(d[k].cast(pl.Float64).to_numpy() * sc)
        parts["volume"].append(d["volume"].to_numpy())
        parts["quote_vol"].append(d["quote_vol"].to_numpy())
        parts["n_trades"].append(d["n_trades"].to_numpy())
        del d, sc
    a = {k: np.concatenate(v) for k, v in parts.items() if k != "px_exp"}
    del parts
    # sort by ts, keep the LAST row of duplicated ts (read_raw: sort, unique(keep='last', maintain_order))
    o = np.argsort(a["ts"], kind="stable")
    for k in a:
        a[k] = a[k][o]
    del o
    ts = a["ts"]
    last = np.concatenate([ts[1:] != ts[:-1], [True]]) if len(ts) else np.zeros(0, bool)
    if not last.all():
        for k in a:
            a[k] = a[k][last]
        ts = a["ts"]
    mask, cnt = filler_mask(ts, a["open"], a["high"], a["low"], a["close"], a["volume"], a["n_trades"], a["quote_vol"], FILLER_N)
    keep = ~mask
    minute = ts[keep] // C.MIN
    close = a["close"][keep]
    valid = a["n_trades"][keep] > 0
    cnt["zero_trade_rows_kept"] = int((~valid).sum())
    return minute.astype(np.int64), close.astype(float), valid.astype(bool), cnt


def m1_frame(minute: np.ndarray, close: np.ndarray, valid: np.ndarray) -> pl.DataFrame:
    return pl.DataFrame({"minute": minute, "close": close, "valid": valid})


def jump_series(minute: np.ndarray, close: np.ndarray, valid: np.ndarray, sym: str) -> dict:
    """Full-series 5m grid and LM flags: bin_ms, y (float 0/1), ok (bool), z."""
    from ai_trader.research.repl2 import d3bn
    from ai_trader.research.ws05_tails import Series, lm_detect

    bt, r5, vm, _ = d3bn.grid5(m1_frame(minute, close, valid))
    s = lm_detect(Series(f"{sym}_flow5m", bt, r5, 288))
    z_ok = np.isfinite(s.z)
    y = (s.jump & z_ok).astype(float)
    return {"bin_ms": bt.astype(np.int64), "y": y, "ok": z_ok & vm, "z": s.z}


def windows_for(t_ms: int, ks: list[int], lo: int = C.BIN_RANGE[0], hi: int = C.BIN_RANGE[1]) -> list[tuple[int, int, int]]:
    """(k, day-anchor time, bin open) for the release day (k = 0) and each baseline offset k (weeks back)."""
    out = []
    for k in [0, *ks]:
        a = t_ms - k * C.WEEK
        for off in range(lo, hi, 5):
            out.append((k, a, a + off * C.MIN))
    return out


def cut(js: dict, t_ms: int, ks: list[int], lo: int = C.BIN_RANGE[0], hi: int = C.BIN_RANGE[1], with_y: bool = True) -> dict:
    """Bins of the release day and its baseline days at offsets [lo, hi) minutes: k, off_min, bin_ms, ok (and y)."""
    w = windows_for(t_ms, ks, lo, hi)
    k = np.array([x[0] for x in w], np.int64)
    a = np.array([x[1] for x in w], np.int64)
    b = np.array([x[2] for x in w], np.int64)
    i = np.searchsorted(js["bin_ms"], b)
    i2 = np.clip(i, 0, max(len(js["bin_ms"]) - 1, 0))
    hit = (i < len(js["bin_ms"])) & (js["bin_ms"][i2] == b) if len(js["bin_ms"]) else np.zeros(len(b), bool)
    ok = np.where(hit, js["ok"][i2], False) if len(js["bin_ms"]) else np.zeros(len(b), bool)
    out = {"k": k, "off_min": ((b - a) // C.MIN).astype(np.int64), "bin_ms": b, "ok": ok.astype(bool)}
    if with_y:
        out["y"] = np.where(ok, js["y"][i2], 0.0) if len(js["bin_ms"]) else np.zeros(len(b))
    return out


def eligible_pairs(first_day: int, t_ms: int, ks: list[int]) -> bool:
    """A (coin, release) pair is eligible when N_BASE baseline days exist and the earliest is >= first day + 30 d."""
    return len(ks) == C.N_BASE and (t_ms - max(ks) * C.WEEK) // C.DAY * C.DAY >= first_day + C.WARMUP_DAYS * C.DAY


def d3_states(minute: np.ndarray, close: np.ndarray, valid: np.ndarray, days: list[int], releases: np.ndarray, sym: str) -> pl.DataFrame:
    """The coin's own replayed D3 state on the given UTC days (repl2.d3bn.build per day on [D - 91 d, D + 1 d))."""
    from ai_trader.research.repl2 import d3bn

    parts = []
    for D in sorted(set(days)):
        i0 = int(np.searchsorted(minute, (D - 91 * C.DAY) // C.MIN))
        i1 = int(np.searchsorted(minute, (D + C.DAY) // C.MIN))
        if i1 - i0 < 288 * 5:
            continue
        p = d3bn.build(m1_frame(minute[i0:i1], close[i0:i1], valid[i0:i1]), releases, D, D + C.DAY, sym)
        if p.height:
            parts.append(p.select("bin_ms", "ratio", "ok", "elevated", "y"))
    if not parts:
        return pl.DataFrame(schema={"bin_ms": pl.Int64, "ratio": pl.Float64, "ok": pl.Boolean, "elevated": pl.Boolean, "y": pl.Float64})
    return pl.concat(parts)


def coin_arrays(sym: str) -> dict | None:
    """One read per coin: the minute table and the full-series jump flags."""
    minute, close, valid, cnt = lean_klines(sym)
    if len(minute) == 0:
        return None
    return {"symbol": sym, "minute": minute, "close": close, "valid": valid, "filler": cnt,
            "first_day": int(minute[0]) * C.MIN // C.DAY * C.DAY, "js": jump_series(minute, close, valid, sym)}


def coin_table(ca: dict | None, rel: pl.DataFrame, evd: set[int], *, with_y: bool, with_state: bool,
               releases_all: np.ndarray | None = None, placebo: bool = False) -> tuple[pl.DataFrame, dict]:
    """Per (release, k, offset) bin rows for one coin. placebo=True moves each release clock to placebo_time (pilot)."""
    if ca is None:
        return pl.DataFrame(), {}
    sym, minute, close, valid, js = ca["symbol"], ca["minute"], ca["close"], ca["valid"], ca["js"]
    first_day = ca["first_day"]
    info = {"symbol": sym, "filler": ca["filler"], "first_day": C.iso(first_day)}
    rows = []
    need_days: list[int] = []
    for r in rel.iter_rows(named=True):
        t = int(r["release_ms"])
        if placebo:
            t = C.placebo_time(t, evd)
            if t is None:
                continue
        ks = C.baseline_days(t, evd)
        if not eligible_pairs(first_day, t, ks):
            continue
        if t + C.BIN_RANGE[1] * C.MIN > int(minute[-1]) * C.MIN + C.MIN:
            continue
        c = cut(js, t, ks, with_y=with_y)
        n = len(c["k"])
        d = {"release_ms": np.full(n, int(r["release_ms"]), np.int64), "kind": [r["kind"]] * n, **c}
        rows.append(pl.DataFrame(d))
        if with_state:
            need_days += [(t - k * C.WEEK) // C.DAY * C.DAY for k in [0, *ks]]
    if not rows:
        return pl.DataFrame(), info
    tab = pl.concat(rows).with_columns(pl.lit(sym).alias("symbol"))
    if with_state:
        st = d3_states(minute, close, valid, need_days, releases_all, sym)
        st = st.rename({"ratio": "d3_ratio", "ok": "d3_ok", "elevated": "d3_el", "y": "d3_y"})
        tab = tab.join(st, on="bin_ms", how="left")
    return tab, info
