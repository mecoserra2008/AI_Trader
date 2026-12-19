"""DCXT runs: the DCX engine grid (crates/at-dcx, atx-dcx) on Bybit TradFi perps (Part A) and BlackBull CFD bars (Part B).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.dcxt_study perps --var S24 SESS --tf 1m 5m 15m 1h 4h
        -> data/research/dcxt/runs/A_<var>_<tf>.*      (tiers TT1..TT4 = codes 1..4)
    ... perp1 --sym QQQUSDT --tf 5m 15m 1h 4h         -> runs/P_<SYM>_<tf>.*   (one perp, tier code 1 every day; venue comparison)
    ... cfd --sym NAS100 --tf 1m 5m 15m 1h 4h         -> runs/B_<SYM>_<C0|C6>_<tf>.*

The engine, grids and books are DCX's (dcx_study.grid); only the cost block of the manifest changes (registered in DCXT.yaml).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research import dcx_study as S
from ai_trader.research import dcxt_data as D
from ai_trader.research import dcxt_ticks as K

OUT = D.OUT
RUNS = OUT / "runs"
BIN = S.BIN
DAY = D.DAY
TFS = ("1m", "5m", "15m", "1h", "4h")
TAKER_TRADFI, MAKER_TRADFI, SLIP = 2.75e-4, 0.0, 2.0e-4      # config/fees.yaml class tradfi (+ 2 bp slippage)
CFD_SLIP = 0.5e-4


def perp_cost() -> dict:
    sm = json.loads((OUT / "spread_model.json").read_text(encoding="utf-8"))
    return {"taker": TAKER_TRADFI, "maker": MAKER_TRADFI, "slip": SLIP, "hs_a": sm["a"], "hs_b": sm["b"], "min_turn": 300_000.0}


def cfd_cost() -> dict:
    return {"taker": 0.0, "maker": 0.0, "slip": CFD_SLIP, "min_turn": 0.0, "q_usd": 0.0, "swap_abs": True}


def perp_src(var: str, tf: str, sym: str) -> tuple[str, Path] | None:
    suf = "s" if var == "SESS" else ""
    p1 = D.RAW / f"k1{suf}" / f"{sym}.parquet"
    if tf == "1m" and p1.exists() and p1.stat().st_size > 0:     # 5m+ from the native 5m klines for every perp (one source per run)
        return ("1m", p1)
    if tf == "1m":
        return None
    p = D.RAW / f"k5{suf}" / f"{sym}.parquet"
    return ("5m", p) if p.exists() and p.stat().st_size > 0 else None


def _run(stem: Path, man: dict) -> Path:
    RUNS.mkdir(parents=True, exist_ok=True)
    engines, books = S.grid()
    man = {**man, "engines": engines, "out": str(stem)}
    mp = stem.with_suffix(".manifest.json")
    mp.write_text(json.dumps(man), encoding="utf-8")
    (RUNS / "books.json").write_text(json.dumps({"books": books, "leg_engines": S.leg_engines(engines)}, indent=0), encoding="utf-8")
    t0 = time.time()
    subprocess.run([str(BIN), "run", "--manifest", str(mp)], check=True)
    print(f"{stem.name}: {len(man['symbols'])} symbols in {time.time() - t0:.0f}s", flush=True)
    return stem


def run_perps(var: str, tf: str, threads: int = 3) -> Path | None:
    z = np.load(OUT / "tiers.npz")
    codes, names = z["codes"], list(z["symbols"])
    u = D.universe()["symbols"]
    rows, trows, src = [], [], None
    for s in names:
        sp = perp_src(var, tf, s)
        if sp is None or (src is not None and sp[0] != src):
            continue
        src = sp[0]
        rows.append({"sym": s, "path": str(sp[1]), "funding": str(D.RAW / "funding" / f"{s}.parquet"), "tick": float(u[s]["tick"])})
        trows.append(codes[names.index(s)])
    if not rows:
        print(f"no data for {var} {tf}")
        return None
    D.refuse_spy([r["sym"] for r in rows])
    stem = RUNS / f"A_{var}_{tf}"
    RUNS.mkdir(parents=True, exist_ok=True)
    np.ascontiguousarray(np.vstack(trows).astype(np.uint8)).tofile(stem.with_suffix(".tiers"))
    n_days = int(D.N_DAYS)
    man = {"tf": tf, "src": src, "start_ms": D.START_MS, "cutoff_ms": D.CUTOFF_MS, "day0_ms": D.DAY0_MS, "n_days": n_days,
           "n_weeks": n_days // 7 + 1, "threads": threads, "tiers": str(stem.with_suffix(".tiers")), "symbols": rows, "cost": perp_cost()}
    return _run(stem, man)


def run_perp1(sym: str, tf: str, threads: int = 1) -> Path | None:
    """One perp alone (tier code 1 on every day it trades) on its S24 series, for the venue comparison."""
    D.refuse_spy([sym])
    u = D.universe()["symbols"]
    sp = perp_src("S24", tf, sym)
    if sp is None:
        return None
    stem = RUNS / f"P_{sym}_{tf}"
    RUNS.mkdir(parents=True, exist_ok=True)
    n_days = int(D.N_DAYS)
    np.ones((1, n_days), dtype=np.uint8).tofile(stem.with_suffix(".tiers"))
    man = {"tf": tf, "src": sp[0], "start_ms": D.START_MS, "cutoff_ms": D.CUTOFF_MS, "day0_ms": D.DAY0_MS, "n_days": n_days,
           "n_weeks": n_days // 7 + 1, "threads": threads, "tiers": str(stem.with_suffix(".tiers")),
           "symbols": [{"sym": sym, "path": str(sp[1]), "funding": str(D.RAW / "funding" / f"{sym}.parquet"), "tick": float(u[sym]["tick"])}],
           "cost": {**perp_cost(), "min_turn": 0.0}}
    return _run(stem, man)


# ------------------------------------------------------------------ Part B


def cfd_split(meta: dict) -> dict:
    """Registered: knowledge cutoff if >= 60 in-sample tick days; else the latest 25 % of tick days is the holdout (flagged)."""
    d0 = datetime.strptime(meta["first_day"], "%Y%m%d").replace(tzinfo=UTC)
    d1 = datetime.strptime(meta["last_day"], "%Y%m%d").replace(tzinfo=UTC)
    day0 = int(d0.timestamp() * 1000)
    start = day0 + 7 * DAY                                     # one week of warm-up before the first signal
    end = int(d1.timestamp() * 1000) + DAY - 1
    n_days = (end - day0) // DAY + 1
    is_days = (min(D.CUTOFF_MS, end) - start) // DAY if D.CUTOFF_MS > start else 0
    if is_days >= 60 and D.CUTOFF_MS < end:
        return {"day0_ms": day0, "start_ms": start, "cutoff_ms": D.CUTOFF_MS, "end_ms": end, "n_days": int(n_days), "split": "cutoff",
                "is_days": int(is_days)}
    n_sig = (end - start) // DAY + 1
    cut = start + int(round(0.75 * n_sig)) * DAY
    return {"day0_ms": day0, "start_ms": start, "cutoff_ms": int(cut), "end_ms": end, "n_days": int(n_days), "split": "late25",
            "is_days": int((cut - start) // DAY), "cutoff_is_post_llm": bool(start >= D.CUTOFF_MS)}


def tick_size(sym: str) -> float:
    """Smallest positive bid increment in the first readable tick file (the quote grid)."""
    fs = K.readable(sym)
    d = K.read_day(fs[0]) if fs else None
    if d is None or d.height < 10:
        return 1e-8
    v = np.unique(np.round(d["bid"].to_numpy(), 8))
    dv = np.diff(v)
    dv = dv[dv > 1e-9]
    return float(np.min(dv)) if len(dv) else 1e-8


HOLE_MS = 5 * DAY          # a data hole longer than this splits a CFD history into independent engine segments
SEG_WARM_DAYS = 2          # per segment: no signals in its first 2 calendar days (engine / overshoot warm-up)


def segments(ts: np.ndarray) -> list[tuple[int, int]]:
    """(first_ms, last_ms) of each contiguous stretch of bars; holes > 5 days (export gaps, not weekends / holidays) split."""
    g = np.flatnonzero(np.diff(ts) > HOLE_MS)
    return list(zip(np.r_[ts[0], ts[g + 1]].tolist(), np.r_[ts[g], ts[-1]].tolist()))


def run_cfd(sym: str, tf: str, comm: str, threads: int = 1) -> Path | None:
    """Each data segment runs as its own engine series (pseudo-symbol SYM#k, same tier): the engine never carries state
    or a position across an export hole; day-level evaluation keeps only the segments' calendar days."""
    base = K.BARS / sym
    meta = json.loads((base / "meta.json").read_text(encoding="utf-8"))
    sp = cfd_split(meta)
    b = pl.read_parquet(base / f"{tf}.parquet")
    if b.height < 300:
        print(f"{sym} {tf}: only {b.height} bars, skipped")
        return None
    b = b.with_columns((pl.col("comm6") if comm == "C6" else pl.lit(0.0)).alias("comm")).select(
        "ts", "open", "high", "low", "close", "volume", "turnover", "hs_fill", "hs_med", "hs_p90", "comm")
    segs = segments(pl.read_parquet(base / "1m.parquet", columns=["ts"])["ts"].to_numpy())
    stem = RUNS / f"B_{sym}_{comm}_{tf}"
    RUNS.mkdir(parents=True, exist_ok=True)
    tick = meta.get("tick") or tick_size(sym)
    rows, tiers = [], []
    for k, (lo, hi) in enumerate(segs):
        part = b.filter((pl.col("ts") >= lo) & (pl.col("ts") <= hi))
        if part.height < 200:
            continue
        vp = base / f"{tf}_{comm}_s{k}.parquet"
        part.write_parquet(vp)
        rows.append({"sym": f"{sym}#{k}", "path": str(vp), "funding": str(base / "swap.parquet"), "tick": tick})
        t = np.zeros(sp["n_days"], dtype=np.uint8)
        d0 = (lo - sp["day0_ms"]) // DAY + SEG_WARM_DAYS
        d1 = (hi - sp["day0_ms"]) // DAY
        t[max(d0, 0):d1 + 1] = 1
        tiers.append(t)
    if not rows:
        return None
    np.ascontiguousarray(np.vstack(tiers)).tofile(stem.with_suffix(".tiers"))
    man = {"tf": tf, "src": tf, "start_ms": sp["day0_ms"], "cutoff_ms": sp["cutoff_ms"], "day0_ms": sp["day0_ms"], "n_days": sp["n_days"],
           "n_weeks": sp["n_days"] // 7 + 1, "threads": threads, "tiers": str(stem.with_suffix(".tiers")), "symbols": rows,
           "cost": cfd_cost(), "split": {**sp, "segments": segs, "seg_warm_days": SEG_WARM_DAYS}}
    return _run(stem, man)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["perps", "perp1", "cfd"])
    ap.add_argument("--var", nargs="+", default=["S24", "SESS"])
    ap.add_argument("--sym", nargs="+", default=[])
    ap.add_argument("--comm", nargs="+", default=["C6", "C0"])
    ap.add_argument("--tf", nargs="+", default=list(TFS))
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    if a.cmd == "perps":
        for v in a.var:
            for tf in a.tf:
                run_perps(v, tf, a.threads)
    elif a.cmd == "perp1":
        for s in a.sym:
            for tf in a.tf:
                run_perp1(s, tf)
    else:
        for s in a.sym:
            for c in a.comm:
                for tf in a.tf:
                    run_cfd(s, tf, c)


if __name__ == "__main__":
    main()
