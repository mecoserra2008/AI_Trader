"""COSTREP pass 2b (H-REP-COST-SPOT, H-REP-COST-SPOT-P): COSTAUD's frozen taker and peg measurement on the spot 3 s cache
(data/research/costrep/s3), one pair at a time, written to data/research/costrep/spot/{taker,peg}/<symbol>.parquet. Light
(about 20 MB of candles per pair-day).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name costrep_spot --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.costrep.spot
"""

from __future__ import annotations

import gc
import json
import time

import numpy as np
import polars as pl

from ai_trader.research.costrep import common as C


def files() -> list:
    return sorted(C.S3C.glob("2026-*.parquet"))


def symbols() -> list[str]:
    return sorted(pl.read_parquet(files()[0], columns=["symbol"])["symbol"].unique().to_list())


def tick_of(sym: str) -> float:
    d = pl.read_parquet(files()[0], columns=["symbol", "low", "high"]).filter(pl.col("symbol") == sym)
    return C.tick_from_prices(np.r_[d["low"].drop_nulls().to_numpy(), d["high"].drop_nulls().to_numpy()])


def run_symbol(sym: str) -> dict:
    from ai_trader.research.costaud import measure as M

    tick = tick_of(sym)
    d = M.load_sym(sym, files=files())
    a = M.arrays(d)
    del d
    gc.collect()
    ms_ = a["ms"]
    dec = M.grid_idx(ms_, 300)
    dec = dec[a["usable"][dec]]
    t = ms_[dec] + C.S3
    q = np.full(len(dec), C.SPOT_NOTIONAL)
    tk = M.taker_rows(a, dec, q, False)
    pl.DataFrame({"symbol": sym, "t": t, "i": dec, **{k: v for k, v in tk.items()}}).write_parquet(C.guard(C.SPOT / "taker" / f"{sym}.parquet"))
    P = M.peg_rows(a, dec, np.full(len(dec), tick), q, False, C.SPOT_FEE_GAP)
    tmap = dict(zip(dec.tolist(), t.tolist(), strict=True))
    P = P.with_columns(pl.lit(sym).alias("symbol"), pl.col("i").replace_strict(tmap, return_dtype=pl.Int64).alias("t"))
    P.write_parquet(C.guard(C.SPOT / "peg" / f"{sym}.parquet"))
    return {"symbol": sym, "tick": tick, "decisions": int(len(dec)), "taker_finite": int(np.isfinite(tk["slip"]).sum()), "peg_rows": P.height}


def main() -> None:
    if not C.load("repro_all.json").get("pass_spot"):
        raise RuntimeError("RB-1: D-COSTREP-0 (spot item) has not passed")
    for s in symbols():
        t0 = time.time()
        r = run_symbol(s)
        r["secs"] = round(time.time() - t0, 1)
        with C.guard(C.OUT / "spot_log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(C.jsonable(r)) + "\n")
        print(json.dumps(C.jsonable(r)), flush=True)
        gc.collect()


if __name__ == "__main__":
    main()
