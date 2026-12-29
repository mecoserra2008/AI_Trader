"""COSTTRT pass 2 (H-TRT-PEGWIN only): re-simulate COSTAUD's REPEG entry on COSTAUD's 3 s cache (data/research/costaud/c3,
never the lake) at the a priori windows 5 / 15 / 30 / 60 min, for the tiered crypto decisions of COSTAUD's taker files.

The simulator is costaud.measure.peg_rows with the window as a parameter (decisions processed in chunks to bound RAM):
window candle w = 0 uses the touch at the decision close; w >= 1 the touch at the close of candle w - 1 (skipped when that
close is unusable); fill on a print strictly through the limit; at the window end an unfilled peg is chased by a taker
(next usable of candles i + W + 1 .. i + W + 3) plus the taker - maker fee gap (3.5 bp crypto). At W = 300 it must equal
COSTAUD's peg files row for row (D-COSTTRT-0 item pegwin_w300).

COMMON SAMPLE: a decision enters H-TRT-PEGWIN only if every window is valid for it: i + 1200 + 3 < n and, for each W, at
least 80 % of candles i + 1 .. i + W present (so all four costs are measured on the same decisions).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name costtrt_pegwin --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.costtrt.pegwin run
    (spawns one fresh process per GROUP symbols; output data/research/costtrt/pegwin/<symbol>.parquet)
"""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import time

import numpy as np
import polars as pl

from ai_trader.research.costaud import common as CA
from ai_trader.research.costaud import measure as M
from ai_trader.research.costtrt import common as C

OUTD = C.DATA / "pegwin"
GROUP = 6
CHUNK = 400
WMAX = max(C.PEGWIN_W)


def peg_window(a: dict, dec: np.ndarray, tick: np.ndarray, q: np.ndarray, fee_gap: float, W: int) -> dict:
    """costaud.measure.peg_rows at window W for the given decisions (no coverage filter here; the caller filters).
    Returns per side arrays: filled, w, cost, cov (share of candles i+1..i+W present)."""
    n = len(a["mid"])
    out = {}
    for side in (1, -1):
        filled_l, w_l, cost_l, cov_l = [], [], [], []
        for c0 in range(0, len(dec), CHUNK):
            d = dec[c0:c0 + CHUNK]
            tk, qq = tick[c0:c0 + CHUNK], q[c0:c0 + CHUNK]
            I = d[:, None] + 1 + np.arange(W)[None, :]
            I = np.minimum(I, n - 1)
            cov = a["present"][I].mean(axis=1)
            prev = I - 1
            b, s_ = CA.touch_arrays(a["mid"][prev], a["spread_bps"][prev], tk[:, None])
            lim = b if side > 0 else s_
            pu = a["usable"][prev]
            x = a["low"][I] if side > 0 else a["high"][I]
            eps = tk[:, None] * 1e-6
            with np.errstate(invalid="ignore"):
                hit = pu & np.isfinite(x) & ((x < lim - eps) if side > 0 else (x > lim + eps))
            filled = hit.any(axis=1)
            w = np.where(filled, hit.argmax(axis=1), -1)
            m0 = a["mid"][d]
            lim_f = np.where(filled, lim[np.arange(len(d)), np.maximum(w, 0)], np.nan)
            with np.errstate(divide="ignore", invalid="ignore"):
                slip_f = side * 1e4 * np.log(lim_f / m0)
            f = M.fill_state(a, d + W + 1)
            fc = np.maximum(f, 0)
            dep = a["da25"][fc] if side > 0 else a["db25"][fc]
            chase = CA.taker_slip(m0, a["mid"][fc], a["spread_bps"][fc], CA.walk_bp(1.0, dep) * qq, side)
            chase = np.where(f >= 0, chase, np.nan)
            filled_l.append(filled)
            w_l.append(w.astype(np.int32))
            cost_l.append(np.where(filled, slip_f, chase + fee_gap))
            cov_l.append(cov.astype(np.float32))
            del I, prev, b, s_, lim, pu, x, hit
        out[side] = {"filled": np.concatenate(filled_l) if filled_l else np.zeros(0, bool),
                     "w": np.concatenate(w_l) if w_l else np.zeros(0, np.int32),
                     "cost": np.concatenate(cost_l) if cost_l else np.zeros(0),
                     "cov": np.concatenate(cov_l) if cov_l else np.zeros(0, np.float32)}
    return out


def decisions(sym: str) -> pl.DataFrame:
    """Tiered crypto decisions of COSTAUD's taker file for the symbol (decision index i, time t, tier, notional cap)."""
    f = C.MEAS / "taker" / f"{sym}.parquet"
    if not f.is_file():
        return pl.DataFrame()
    d = pl.read_parquet(f, columns=["symbol", "t", "i", "tier", "cls", "stype"]).filter((pl.col("cls") == "crypto") & (pl.col("tier") >= 0))
    caps = {k: t["cap"] for k, t in enumerate(CA.TIERS)}
    return d.with_columns(pl.col("tier").replace_strict(caps, return_dtype=pl.Float64).alias("q"))


def run_symbol(sym: str, inst: pl.DataFrame) -> dict:
    D = decisions(sym)
    if D.height == 0:
        return {"symbol": sym, "rows": 0}
    d = M.load_sym(sym)
    a = M.arrays(d)
    del d
    gc.collect()
    n = len(a["mid"])
    dec_all = D["i"].to_numpy().astype(np.int64)
    _, tick_all = M.sym_meta(inst, sym, a["ms"])
    tick = tick_all[dec_all]
    q = D["q"].to_numpy()
    okw = (dec_all + WMAX + 3 < n) & np.isfinite(tick) & (tick > 0)
    dec, tick, q, tt, tier = dec_all[okw], tick[okw], q[okw], D["t"].to_numpy()[okw], D["tier"].to_numpy()[okw]
    fee_gap = CA.TAKER_BPS["crypto"] - CA.MAKER_BPS["crypto"]
    rows = []
    common = np.ones(len(dec), bool)
    res = {}
    for W in C.PEGWIN_W:
        r = peg_window(a, dec, tick, q, fee_gap, W)
        res[W] = r
        common &= r[1]["cov"] >= 0.8
    for W in C.PEGWIN_W:
        for side in (1, -1):
            r = res[W][side]
            rows.append(pl.DataFrame({"symbol": sym, "i": dec, "t": tt, "tier": tier, "side": np.full(len(dec), side, np.int8),
                                      "W": np.full(len(dec), W, np.int32), "filled": r["filled"], "w": r["w"], "cost": r["cost"],
                                      "cov": r["cov"], "cov_ok": r["cov"] >= 0.8, "common": common}))
    out = pl.concat(rows)
    out.write_parquet(C.guard(OUTD / f"{sym}.parquet"))
    return {"symbol": sym, "decisions": len(dec), "common": int(common.sum()), "rows": out.height}


def run_group(syms: list[str]) -> None:
    inst = M.instruments()
    for s in syms:
        t0 = time.time()
        r = run_symbol(s, inst)
        r["secs"] = round(time.time() - t0, 1)
        print(json.dumps(C.jsonable(r)), flush=True)
        with C.guard(C.OUT / "pegwin_log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(C.jsonable(r)) + "\n")
        gc.collect()


def symbols() -> list[str]:
    out = []
    for f in sorted((C.MEAS / "taker").glob("*.parquet")):
        d = pl.read_parquet(f, columns=["cls", "tier"])
        if ((d["cls"] == "crypto") & (d["tier"] >= 0)).any():
            out.append(f.stem)
    return out


def run(only: list[str] | None = None) -> None:
    todo = [s for s in (only or symbols()) if not (OUTD / f"{s}.parquet").is_file()]
    for g in range(0, len(todo), GROUP):
        grp = todo[g:g + GROUP]
        rc = subprocess.run([sys.executable, "-W", "ignore", "-m", "ai_trader.research.costtrt.pegwin", "group", ",".join(grp)], check=False).returncode
        if rc != 0:
            print(json.dumps({"group_failed": grp, "rc": rc}), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "group":
        run_group(sys.argv[2].split(","))
    elif cmd == "run":
        run(sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None)
