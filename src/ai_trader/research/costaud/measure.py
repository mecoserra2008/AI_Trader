"""COSTAUD pass 2 (from the c3 cache only): daily turnover and rank, then per symbol the taker decisions, the stop-market
simulations and the pegged entries, written to data/research/costaud/meas/<kind>/<symbol>.parquet.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1600 --slots heavy --threads 1 --name costaud_meas --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.costaud.measure turnover
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.costaud.measure run [--counts]

`run` spawns one fresh process per group of 12 symbols (allocator retention). `--counts` is the premise-step mode: it writes
tier membership, decision counts and stop-trigger counts only (no fill, no slip, no peg outcome).
"""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import time
from datetime import datetime

import numpy as np
import polars as pl

from ai_trader.research.costaud import common as C

TURN = C.DATA / "turnover.parquet"
INSTR = C.ROOT / "data" / "research" / "micro" / "instruments.parquet"     # MICRO's PIT instruments history (spot-checked)
GROUP = 12


# ====================================================================== loaders
def symbols() -> list[str]:
    fs = sorted(C.C3.glob("2026-*.parquet"))
    return sorted(pl.concat([pl.scan_parquet(f).select("symbol").unique().collect() for f in fs])["symbol"].unique().to_list())


def load_sym(sym: str, start=C.DAY0, end=C.END, files=None) -> pl.DataFrame:
    """One symbol's candles on the full 3 s grid over [start, end) (missing candles = nulls; duplicate ms keep last)."""
    fs = files or sorted(C.C3.glob("2026-*.parquet"))
    parts = [pl.scan_parquet(f).filter(pl.col("symbol") == sym).drop("symbol").collect() for f in fs]
    parts = [p for p in parts if p.height]
    g = pl.DataFrame({"ms": np.arange(C.ms(start), C.ms(end), C.S3, dtype=np.int64)})
    if not parts:
        return pl.DataFrame()
    d = pl.concat(parts, how="vertical_relaxed").sort("ms").unique("ms", keep="last", maintain_order=True)
    return g.join(d, on="ms", how="left").sort("ms")


def instruments() -> pl.DataFrame:
    d = pl.read_parquet(INSTR).filter(pl.col("category") == "linear")
    if d["known_ts"].max() > C.AS_OF:
        raise RuntimeError("instruments: known_ts > AS_OF")
    return d.with_columns(pl.col("known_ts").dt.epoch("ms").alias("k_ms")).sort("k_ms")


def sym_meta(inst: pl.DataFrame, sym: str, t_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(symbol_type, tick) known at each t (latest snapshot with known_ts <= t; before the first snapshot, the first one:
    a static-attribute fallback for 2026-11-07 00:00-15:59, disclosed)."""
    s = inst.filter(pl.col("symbol") == sym)
    if s.height == 0:
        return np.full(len(t_ms), None, object), np.full(len(t_ms), np.nan)
    k = s["k_ms"].to_numpy()
    j = np.clip(np.searchsorted(k, t_ms, "right") - 1, 0, len(k) - 1)
    return s["symbol_type"].to_numpy()[j], s["tick_size"].to_numpy()[j]


# ====================================================================== turnover / rank (tier inputs, PIT: day d uses d - 1)
def turnover() -> pl.DataFrame:
    rows = []
    for f in sorted(C.C3.glob("2026-*.parquet")):
        d = (pl.scan_parquet(f).group_by("symbol").agg(
            pl.len().alias("n"), (pl.col("bn") + pl.col("sn")).cast(pl.Float64).sum().alias("notional"),
            (pl.col("book_cov") >= 0.5).sum().alias("n_book")).collect())
        rows.append(d.with_columns(pl.lit(f.stem).alias("day")))
    t = pl.concat(rows)
    t = t.with_columns((pl.col("notional") * 28_800 / pl.col("n")).alias("turnover"),
                       (pl.col("n") >= 14_400).alias("cov_ok"))
    t = t.with_columns(pl.when(pl.col("cov_ok")).then(pl.col("turnover")).otherwise(None).alias("turnover_ok"))
    t = t.with_columns(pl.col("turnover_ok").rank("ordinal", descending=True).over("day").alias("rank"))
    t.write_parquet(C.guard(TURN))
    return t


def tier_inputs(sym: str, t_ms: np.ndarray, turn: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(rank, turnover) of the previous UTC day for each decision time (NaN when the previous day is missing or < 50 %
    covered: no tier)."""
    s = turn.filter(pl.col("symbol") == sym).select("day", "rank", "turnover_ok")
    day = (np.asarray(t_ms, np.int64) // C.MS_D) - 1
    m = {int(datetime.fromisoformat(dd).replace(tzinfo=C.UTC).timestamp() * 1000) // C.MS_D: (r, tv)
         for dd, r, tv in s.iter_rows()}
    rk = np.array([m.get(int(x), (None, None))[0] for x in day], float)
    tv = np.array([m.get(int(x), (None, None))[1] for x in day], float)
    return rk, tv


# ====================================================================== per-symbol measurement
def arrays(d: pl.DataFrame) -> dict:
    f = lambda c: d[c].cast(pl.Float64).fill_null(np.nan).to_numpy()  # noqa: E731
    a = {c: f(c) for c in ("mid", "low", "high", "spread_bps", "db25", "da25", "span", "book_cov")}
    a["ms"] = d["ms"].to_numpy()
    a["present"] = d["mid"].is_not_null().to_numpy()
    a["usable"] = np.isfinite(a["mid"]) & (a["mid"] > 0) & (np.nan_to_num(a["book_cov"]) >= 0.5) & np.isfinite(a["spread_bps"]) & (a["spread_bps"] >= 0)
    return a


def sigma_1h(mid: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """Trailing 1 h sigma (bp) from 3 s log mid returns over the previous 1,200 candles (contiguous usable pairs), WS10's
    sqrt(mean r^2 x 1200); NaN with fewer than 600 valid returns. Uses candles strictly before t (returns ending at <= t)."""
    lm = np.where(usable, np.log(np.where(mid > 0, mid, 1.0)), np.nan)
    r = np.r_[np.nan, np.diff(lm)] * 1e4
    ok = np.isfinite(r)
    r2 = np.where(ok, r * r, 0.0)
    c = np.r_[0.0, np.cumsum(r2)]
    cn = np.r_[0, np.cumsum(ok)]
    n = len(r)
    i = np.arange(n)
    a = np.maximum(i - 1199, 0)
    k = cn[i + 1] - cn[a]
    s = c[i + 1] - c[a]
    with np.errstate(all="ignore"):
        sg = np.sqrt(s / k * 1200)
    return np.where(k >= 600, sg, np.nan)


def grid_idx(ms: np.ndarray, period_c: int) -> np.ndarray:
    """Indices of decision candles: candles whose close (ms + 3 s) is a multiple of the period."""
    return np.flatnonzero(((ms + C.S3) % (period_c * C.S3)) == 0)


def fill_state(a: dict, j: np.ndarray, max_ahead: int = 3) -> np.ndarray:
    """First usable index in j, j+1, .. j+max_ahead-1 (-1 if none)."""
    n = len(a["mid"])
    out = np.full(len(j), -1, np.int64)
    for k in range(max_ahead):
        jj = j + k
        ok = (out < 0) & (jj >= 0) & (jj < n)
        u = np.zeros(len(j), bool)
        u[ok] = a["usable"][jj[ok]]
        out = np.where((out < 0) & u, jj, out)
    return out


def taker_rows(a: dict, dec: np.ndarray, q: np.ndarray, counts: bool) -> dict:
    """Taker at each decision: fill state = the next candle (i + 1), both sides; slip per side and the two-sided mean."""
    n = len(a["mid"])
    i1 = dec + 1
    ok = (i1 < n)
    ok[ok] &= a["usable"][i1[ok]]
    out = {"ok_fill": ok}
    if counts:
        return out
    i1c = np.minimum(i1, n - 1)
    sb = C.taker_slip(a["mid"][dec], a["mid"][i1c], a["spread_bps"][i1c], C.walk_bp(1.0, a["da25"][i1c]) * q, +1)
    ss = C.taker_slip(a["mid"][dec], a["mid"][i1c], a["spread_bps"][i1c], C.walk_bp(1.0, a["db25"][i1c]) * q, -1)
    out.update({"slip_buy": np.where(ok, sb, np.nan), "slip_sell": np.where(ok, ss, np.nan),
                "hs_fill": np.where(ok, a["spread_bps"][i1c] / 2, np.nan),
                "walk_buy": np.where(ok, C.walk_bp(1.0, a["da25"][i1c]) * q, np.nan),
                "span_fill": np.where(ok, a["span"][i1c], np.nan)})
    out["slip"] = 0.5 * (out["slip_buy"] + out["slip_sell"])
    return out


def stop_rows(a: dict, dec: np.ndarray, sig: np.ndarray, q: np.ndarray, counts: bool, trigger: str = "trade") -> pl.DataFrame:
    """Stop-market simulations from each decision: both sides, k in STOP_K trailing-1h sigma. Trigger = first candle after
    the entry whose trade low (long) / high (short) is at or through the level ('trade'; or the candle-close mid: 'mid');
    the search stops at the first gap of > GAP_C missing candles or after STOP_H candles (censored). Fill = the exit-side
    touch at the next usable candle within 3 (j + 1 .. j + 3) plus the walk at the tier notional."""
    n = len(a["mid"])
    if trigger == "trade":
        lo = np.where(np.isfinite(a["low"]), a["low"], np.inf).astype(np.float32)
        hi = np.where(np.isfinite(a["high"]), a["high"], -np.inf).astype(np.float32)
    else:
        lo = np.where(a["usable"], a["mid"], np.inf).astype(np.float32)
        hi = np.where(a["usable"], a["mid"], -np.inf).astype(np.float32)
    gap = C.next_gap_start(a["present"])
    rows = []
    for side in (1, -1):
        tbl = [t.astype(np.float32, copy=False) for t in C.sparse_table(lo if side > 0 else hi, C.STOP_LEVELS, "min" if side > 0 else "max")]
        gc.collect()
        for k in C.STOP_K:
            ok = np.isfinite(sig)
            d = dec[ok]
            lv = a["mid"][d] * np.exp(-side * k * sig[ok] / 1e4)
            start = d + 1
            horizon = np.minimum(C.STOP_H, np.maximum(gap[np.minimum(start, n - 1)] - start, 0))
            hz = int(C.STOP_H)
            j = C.first_hit(tbl, start, lv.astype(np.float32), below=side > 0, horizon=hz)
            j = np.where((j >= 0) & (j - start < horizon), j, -1)
            r = {"i": d, "side": np.full(len(d), side, np.int8), "k": np.full(len(d), k, np.float32), "level": lv, "j": j,
                 "q": q[ok]}
            if not counts:
                f = fill_state(a, np.where(j >= 0, j + 1, -10))
                fc = np.maximum(f, 0)
                dep = a["db25"][fc] if side > 0 else a["da25"][fc]
                px = a["mid"][fc] * np.exp(-side * (a["spread_bps"][fc] / 2 + C.walk_bp(1.0, dep) * q[ok]) / 1e4)
                with np.errstate(divide="ignore", invalid="ignore"):
                    slip = np.where(side > 0, 1e4 * np.log(lv / px), 1e4 * np.log(px / lv))
                r["f"] = f
                r["slip"] = np.where((j >= 0) & (f >= 0), slip, np.nan)
                r["gap_c"] = np.where((j >= 0) & (f >= 0), f - j, -1)
            rows.append(pl.DataFrame(r))
        del tbl
        gc.collect()
    return pl.concat(rows) if rows else pl.DataFrame()


def peg_rows(a: dict, dec: np.ndarray, tick: np.ndarray, q: np.ndarray, counts: bool, fee_gap: float) -> pl.DataFrame:
    """Pegged PostOnly entries (execv1c f3_repeg semantics): window candle w = 0 uses the touch at the decision close;
    w >= 1 the touch at the close of candle w - 1 (a candle whose previous close is unusable is skipped); fill on a print
    strictly through the limit (queue-safe). Window 300 candles (15 min), coverage >= 80 % present. Unfilled: taker chase
    at the window end (fill state = next usable of candles i + 301 .. i + 303), cost = taker slip + (taker - maker fee)."""
    n = len(a["mid"])
    W = C.PEG_WINDOW_C
    ok = dec + W + 3 < n
    dec = dec[ok]
    tick, q = tick[ok], q[ok]
    I = dec[:, None] + 1 + np.arange(W)[None, :]
    cov = a["present"][I].mean(axis=1)
    keep = (cov >= 0.8) & np.isfinite(tick) & (tick > 0)
    dec, I, tick, q, cov = dec[keep], I[keep], tick[keep], q[keep], cov[keep]
    out = []
    for side in (1, -1):
        prev = I - 1
        b, s_ = C.touch_arrays(a["mid"][prev], a["spread_bps"][prev], tick[:, None])
        lim = b if side > 0 else s_
        pu = a["usable"][prev]
        x = a["low"][I] if side > 0 else a["high"][I]
        eps = tick[:, None] * 1e-6
        with np.errstate(invalid="ignore"):
            hit = pu & np.isfinite(x) & ((x < lim - eps) if side > 0 else (x > lim + eps))
        filled = hit.any(axis=1)
        w = np.where(filled, hit.argmax(axis=1), -1)
        r = {"i": dec, "side": np.full(len(dec), side, np.int8), "filled": filled, "w": w.astype(np.int32), "cov": cov.astype(np.float32)}
        if not counts:
            m0 = a["mid"][dec]
            lim_f = np.where(filled, lim[np.arange(len(dec)), np.maximum(w, 0)], np.nan)
            with np.errstate(divide="ignore", invalid="ignore"):
                slip_f = side * 1e4 * np.log(lim_f / m0)
            f = fill_state(a, dec + W + 1)
            fc = np.maximum(f, 0)
            dep = a["da25"][fc] if side > 0 else a["db25"][fc]
            chase = C.taker_slip(m0, a["mid"][fc], a["spread_bps"][fc], C.walk_bp(1.0, dep) * q, side)
            chase = np.where(f >= 0, chase, np.nan)
            r["slip_fill"] = slip_f
            r["chase"] = chase
            r["cost"] = np.where(filled, slip_f, chase + fee_gap)
            jf = np.where(filled, dec + 1 + np.maximum(w, 0) + 100, 0)
            mk_ok = filled & (jf < n)
            jfc = np.minimum(jf, n - 1)
            with np.errstate(divide="ignore", invalid="ignore"):
                r["mark5"] = np.where(mk_ok & a["usable"][jfc], side * 1e4 * np.log(a["mid"][jfc] / lim_f), np.nan)
        out.append(pl.DataFrame(r))
    return pl.concat(out)


def run_symbol(sym: str, inst: pl.DataFrame, turn: pl.DataFrame, counts: bool) -> dict:
    d = load_sym(sym)
    if d.height == 0:
        return {"symbol": sym, "rows": 0}
    a = arrays(d)
    del d
    gc.collect()
    ms_ = a["ms"]
    stype, tick = sym_meta(inst, sym, ms_)
    st = stype[-1] if len(stype) else None
    cls = "crypto" if st in ("", "innovation") else ("tradfi" if st is not None else None)
    sig = sigma_1h(a["mid"], a["usable"])
    res = {"symbol": sym, "symbol_type": st, "cls": cls}

    # ---- 15-min decisions (taker, stop, peg arm) and 4 h closes (TRT-PEG)
    dec = grid_idx(ms_, C.GRID_C)
    dec = dec[a["usable"][dec]]
    t_dec = ms_[dec] + C.S3                                  # decision time = the candle close
    rk, tv = tier_inputs(sym, t_dec, turn)
    tier = C.tier_for(rk, tv, a["spread_bps"][dec])
    is_tf = cls == "tradfi"
    if st != "" and not is_tf:                               # innovation / unknown: live never trades them (no tier)
        tier = np.full(len(dec), -1, np.int8)
    caps = np.array([t["cap"] for t in C.TIERS] + [np.nan])
    q = np.where(tier >= 0, caps[tier], np.nan) if not is_tf else np.full(len(dec), C.TF_NOTIONAL)
    q_cap = np.where(np.isfinite(q), q, 50.0)
    tk = taker_rows(a, dec, q_cap, counts)
    D = pl.DataFrame({"symbol": sym, "t": t_dec, "i": dec, "tier": tier, "rank": rk, "turnover": tv,
                      "spread_dec": a["spread_bps"][dec], "sig1h": sig[dec], "cls": cls, "stype": st, **tk})
    od = C.MEAS / ("counts" if counts else "full")
    D.write_parquet(C.guard(od / "taker" / f"{sym}.parquet"))
    res["n_dec"] = int(len(dec))
    res["by_tier"] = {str(k): int(v) for k, v in zip(*np.unique(tier, return_counts=True), strict=True)}

    # stops (crypto tiers or TradFi)
    sel = (tier >= 0) | is_tf
    if sel.any():
        S = stop_rows(a, dec[sel], sig[dec][sel], q_cap[sel], counts, "trade")
        S = S.with_columns(pl.lit(sym).alias("symbol"))
        S.write_parquet(C.guard(od / "stop" / f"{sym}.parquet"))
        if not counts:
            Sm = stop_rows(a, dec[sel], sig[dec][sel], q_cap[sel], counts, "mid").with_columns(pl.lit(sym).alias("symbol"))
            Sm.write_parquet(C.guard(od / "stop_mid" / f"{sym}.parquet"))
            del Sm
        res["stop_triggers"] = int((S["j"] >= 0).sum())
        del S
        gc.collect()
        fee_gap = C.TAKER_BPS[cls or "crypto"] - C.MAKER_BPS[cls or "crypto"]
        P = peg_rows(a, dec[sel], tick[dec][sel], q_cap[sel], counts, fee_gap)
        P = P.with_columns(pl.lit(sym).alias("symbol"))
        P.write_parquet(C.guard(od / "peg" / f"{sym}.parquet"))
        del P
    # TRT-PEG: 4 h closes, crypto ('' type), every collected perp
    if st == "":
        d4 = grid_idx(ms_, C.H4_C)
        d4 = d4[a["usable"][d4]]
        if len(d4):
            P4 = peg_rows(a, d4, tick[d4], np.full(len(d4), 100.0), counts, C.TAKER_BPS["crypto"] - C.MAKER_BPS["crypto"])
            P4 = P4.with_columns(pl.lit(sym).alias("symbol"), pl.Series("t", ms_[P4["i"].to_numpy()] + C.S3))
            P4.write_parquet(C.guard(od / "peg4h" / f"{sym}.parquet"))
            res["peg4h"] = int(P4.height)
    return res


def run_group(syms: list[str], counts: bool) -> None:
    inst = instruments()
    turn = pl.read_parquet(TURN)
    for s in syms:
        t = time.time()
        r = run_symbol(s, inst, turn, counts)
        r["secs"] = round(time.time() - t, 1)
        print(json.dumps(C.jsonable(r)), flush=True)
        with C.guard(C.OUT / ("meas_counts_log.jsonl" if counts else "meas_log.jsonl")).open("a", encoding="utf-8") as f:
            f.write(json.dumps(C.jsonable(r)) + "\n")
        gc.collect()


def run(counts: bool, only: list[str] | None = None) -> None:
    syms = only or symbols()
    od = C.MEAS / ("counts" if counts else "full") / "taker"
    todo = [s for s in syms if not (od / f"{s}.parquet").is_file()]
    for g in range(0, len(todo), GROUP):
        grp = todo[g:g + GROUP]
        cmd = [sys.executable, "-W", "ignore", "-m", "ai_trader.research.costaud.measure", "group", ",".join(grp)] + (["--counts"] if counts else [])
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            print(json.dumps({"group_failed": grp, "rc": rc}), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    counts = "--counts" in sys.argv
    if cmd == "turnover":
        t = turnover()
        print(t.height)
    elif cmd == "group":
        run_group(sys.argv[2].split(","), counts)
    elif cmd == "run":
        only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
        run(counts, only)
