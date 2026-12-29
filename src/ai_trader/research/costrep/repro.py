"""COSTREP step 0 (D-COSTREP-0): reproductions, point-in-time spot checks of the three caches against whole-glob
Lake.read_asof, COSTAUD's TradFi peg rows re-derived from the c3 cache, and the minute convention. Heavy (whole-glob
flow_3s reads): run alone in the heavy slot.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1600 --slots heavy --threads 1 --name costrep_repro --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.costrep.repro
"""

from __future__ import annotations

import json
from datetime import timedelta

import numpy as np
import polars as pl

from ai_trader.research.costaud import common as CA
from ai_trader.research.costrep import common as C

N_CHECK = 12
TF_SYMS = ("AAPLUSDT", "SPYUSDT", "XAUUSDT")


def _sample(files: list, n: int, seed: int) -> pl.DataFrame:
    import pyarrow.parquet as pq

    rng = np.random.default_rng(seed)
    out = []
    for f in rng.choice(files, size=n, replace=True):
        pf = pq.ParquetFile(str(f))                           # one random row group, not the whole file (c3 days are ~3.7 M rows)
        d = pl.from_arrow(pf.read_row_group(int(rng.integers(pf.num_row_groups))))
        out.append(d[int(rng.integers(d.height))])
        del d, pf
    return pl.concat(out, how="vertical_relaxed")


def _eq(a, b) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    a, b = float(a), float(b)
    if np.isnan(a) and np.isnan(b):
        return True
    return abs(a - b) <= 1e-6 * max(1.0, abs(a), abs(b))


def _pit(lake, cache_files, table: str, category: str, as_of, colmap: dict, seed: int) -> dict:
    """colmap: cache column -> lake column."""
    S = _sample(cache_files, N_CHECK, seed)
    rows, ok = [], True
    from datetime import UTC, datetime

    for r in S.iter_rows(named=True):
        ts = datetime.fromtimestamp(r["ms"] / 1000, UTC)
        L = lake.read_asof(table, as_of, symbols=[r["symbol"]], start=ts, end=ts + timedelta(milliseconds=1),
                           filters={"venue": "bybit", "category": category}, columns=["symbol", "event_ts", "known_ts", *colmap.values()])
        if L.height != 1:
            rows.append({"symbol": r["symbol"], "ms": r["ms"], "lake_rows": L.height, "ok": False})
            ok = False
            continue
        lr = L.row(0, named=True)
        good = all(_eq(r[c], lr[lc]) for c, lc in colmap.items()) and lr["known_ts"] <= as_of
        ok &= good
        rows.append({"symbol": r["symbol"], "ms": r["ms"], "ok": good})
    return {"n": len(rows), "pass": bool(ok and len(rows) >= N_CHECK), "rows": rows}


def tfpeg_rows() -> dict:
    from ai_trader.research.costaud import measure as M

    inst = M.instruments()
    res = {}
    for sym in TF_SYMS:
        T = pl.read_parquet(C.MEAS / "taker" / f"{sym}.parquet")
        frozen = pl.read_parquet(C.MEAS / "peg" / f"{sym}.parquet")
        d = M.load_sym(sym)
        a = M.arrays(d)
        del d
        _, tick = M.sym_meta(inst, sym, a["ms"])
        dec = T["i"].to_numpy()
        P = M.peg_rows(a, dec, tick[dec], np.full(len(dec), CA.TF_NOTIONAL), False, 2.75)
        j = frozen.join(P, on=["i", "side"], how="full", suffix="_new", coalesce=True)
        both = j.filter(pl.col("filled").is_not_null() & pl.col("filled_new").is_not_null())
        c0, c1 = both["cost"].to_numpy(), both["cost_new"].to_numpy()
        same_nan = np.isnan(c0) == np.isnan(c1)
        fin = ~np.isnan(c0) & ~np.isnan(c1)
        res[sym] = {"frozen": frozen.height, "new": P.height, "matched": both.height,
                    "filled_eq": bool((both["filled"] == both["filled_new"]).all()), "w_eq": bool((both["w"] == both["w_new"]).all()),
                    "cost_max_diff": float(np.max(np.abs(c0[fin] - c1[fin]))) if fin.any() else 0.0, "nan_eq": bool(same_nan.all())}
        res[sym]["pass"] = (both.height == frozen.height == P.height and res[sym]["filled_eq"] and res[sym]["w_eq"]
                            and res[sym]["nan_eq"] and res[sym]["cost_max_diff"] < 1e-9)
    return {"symbols": res, "pass": all(v["pass"] for v in res.values())}


def convention() -> dict:
    bad = 0
    for f in sorted(C.M1.glob("2026-*.parquet")):
        m = pl.read_parquet(f, columns=["ms"])["ms"].to_numpy()
        bad += int((m % C.MS_M != 0).sum())
    tt = pl.concat([pl.read_parquet(f, columns=["t"]) for f in sorted((C.MEAS / "taker").glob("*.parquet"))])["t"].to_numpy()
    return {"m1_not_minute_start": bad, "decisions_not_on_minute": int((tt % C.MS_M != 0).sum()), "pass": bad == 0 and int((tt % C.MS_M != 0).sum()) == 0}


def main() -> dict:
    from ai_trader.research.costrep import premise as PR
    from ai_trader.storage.lake import Lake

    out = {"repro": PR.repro()}
    out["repro"] = {k: out["repro"][k] for k in ("checks", "pass", "taker", "peg", "costtrt_rho", "costtrt_units")}
    out["convention"] = convention()
    lake = Lake()
    lake.con.execute("SET memory_limit = '700MB'")
    lake.con.execute("SET threads = 1")
    m1cols = {"mid": "mid", "low": "low", "high": "high", "spread_bps": "spread_bps", "db25": "depth_bid_25", "da25": "depth_ask_25", "book_cov": "book_cov"}
    c3cols = {**m1cols, "bn": "buy_notional", "sn": "sell_notional"}
    out["pit_m1"] = _pit(lake, sorted(C.M1.glob("2026-*.parquet")), "flow_1m", "linear", C.AS_OF, m1cols, C.SEED)
    print(json.dumps({"pit_m1": out["pit_m1"]["pass"]}), flush=True)
    out["pit_s3"] = _pit(lake, sorted(C.S3C.glob("2026-*.parquet")), "flow_3s", "spot", C.AS_OF, c3cols, C.SEED + 1)
    print(json.dumps({"pit_s3": out["pit_s3"]["pass"]}), flush=True)
    out["pit_c3"] = _pit(lake, sorted(CA.C3.glob("2026-*.parquet")), "flow_3s", "linear", C.AS_OF_C3, c3cols, C.SEED + 2)
    print(json.dumps({"pit_c3": out["pit_c3"]["pass"]}), flush=True)
    out["kmax"] = {"m1": int(max(pl.read_parquet(f, columns=["k_ms"])["k_ms"].max() for f in sorted(C.M1.glob("2026-*.parquet")))),
                   "as_of_ms": C.ms(C.AS_OF)}
    out["kmax"]["ok"] = out["kmax"]["m1"] <= out["kmax"]["as_of_ms"]
    out["tfpeg_rows"] = tfpeg_rows()
    out["pass_c1m"] = bool(out["repro"]["pass"] and out["pit_m1"]["pass"] and out["convention"]["pass"] and out["kmax"]["ok"])
    out["pass_tfpeg"] = bool(out["repro"]["pass"] and out["pit_c3"]["pass"] and out["tfpeg_rows"]["pass"])
    out["pass_spot"] = bool(out["pit_s3"]["pass"])
    out["pass"] = out["pass_c1m"] and out["pass_tfpeg"] and out["pass_spot"]
    C.save("repro_all.json", out)
    return out


if __name__ == "__main__":
    r = main()
    print(json.dumps({k: r[k] for k in ("pass", "pass_c1m", "pass_tfpeg", "pass_spot")}))
