"""H-REP-TAILX-BN: H-TAILX-1 on Binance perps outside universe L (TAILX's P1 23) with a first 1h bar before 2024-12-01.

Frozen TAILX code, as run: tailx.data.house_frame / standardise / origin_rows (house robust_bc sigma, listing burn-in, own
180 d window, 30 d target, own >= 3600 and target >= 600 valid bars) and tailx.model.walk_nb (pooled Student-t refit every
13 weeks from 2022-01-03 on z with event_ts < refit, NB2 BASE vs FULL, HLN-DM lag 4 on origin-mean log-score gains).
Data: data/research/casclong/bn1h (Binance USDT-M 1h bars to 2026-12-19 23:00). Segments for this id: llm_in_sample =
origins 2022-01-03 .. 2024-11-01 (targets end <= 2024-12-01: coin-time TAILX never used); clean_holdout = origins from
2026-07-06 with t + 30 d <= 2026-12-20. Origins between (2024-11-04 .. 2026-06-29) stay in training, are not scored, and
are reported as a descriptive 'IS-late' read (venue copy of TAILX S2's coin-time).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 \
        --name repl_tailx -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.repl.tailxbn
"""

from __future__ import annotations

import gc

import numpy as np
import polars as pl

from ai_trader.research.repl import common as C

IS1_BN = C.ms(2024, 11, 1)
BN_END = C.ms(2026, 12, 20)
Z_CAP = 15_000                       # z sample per perp, as P1 (the primary panel)


def universe() -> list[str]:
    from ai_trader.research.life.data import tradfi_symbols
    from ai_trader.research.tailx.common import P1

    tf = tradfi_symbols()
    out = []
    for p in sorted(C.BN1H.glob("*.parquet")):
        if p.stem in P1 or p.stem in tf:
            continue
        if int(pl.read_parquet(p, columns=["ts"])["ts"].min()) < C.ms(2024, 12, 1):
            out.append(p.stem)
    return out


def series(sym: str) -> dict:
    from ai_trader.research.tailx import data as TD

    h = pl.read_parquet(C.BN1H / f"{sym}.parquet", columns=["ts", "open", "high", "low", "close"]).sort("ts").unique("ts", keep="last").sort("ts")
    bars = h.select(pl.from_epoch("ts", time_unit="ms").dt.replace_time_zone("UTC").alias("event_ts"),
                    pl.from_epoch(pl.col("ts") + C.H1, time_unit="ms").dt.replace_time_zone("UTC").alias("close_ts"), "open", "high", "low", "close")
    return TD.standardise(TD.house_frame(bars))


def build(syms: list[str]) -> tuple[pl.DataFrame, np.ndarray, np.ndarray, dict]:
    from ai_trader.research.tailx import data as TD

    TD.PANELS["BN1H"] = (C.H1, 3600, 600, BN_END, Z_CAP)
    rows, zev, zz, nb, nv = [], [], [], 0, 0
    for s in syms:
        sr = series(s)
        nb += len(sr["ev"])
        nv += int(sr["valid"].sum())
        r = TD.origin_rows(s, sr, "BN1H")
        if r.height:
            rows.append(r)
        e, z = TD.z_sample(sr, Z_CAP)
        zev.append(e)
        zz.append(z)
        del sr
        gc.collect()
    tab = pl.concat(rows)
    return tab, np.concatenate(zev), np.concatenate(zz), {"bars": nb, "valid": nv, "perps_with_origins": int(tab["sym"].n_unique())}


def walk(tab: pl.DataFrame, zev: np.ndarray, zz: np.ndarray, is1: int) -> dict:
    """tailx.model.walk_nb with the segment's IS end set to is1 (tailx.common.segment reads IS1 at call time)."""
    from ai_trader.research.tailx import common as TC
    from ai_trader.research.tailx import model as TM

    keep = TC.IS1
    TC.IS1 = is1
    try:
        return TM.walk_nb(tab, zev, zz, BN_END, detail=True)
    finally:
        TC.IS1 = keep


def run() -> dict:
    from ai_trader.research.repl.repro import gate

    gate(("tailx", "pit"))
    syms = universe()
    tab, zev, zz, info = build(syms)
    tab.write_parquet(C.out("tailx_tab_BN1H.parquet"))
    np.savez_compressed(C.out("tailx_zs_BN1H.npz"), ev=zev, z=zz)
    r = walk(tab, zev, zz, IS1_BN)
    res = {"universe": syms, "build": info, "primary": {k: v for k, v in r.items() if k != "d_series"}, "d_series": r["d_series"]}
    # descriptive: IS-late (origins 2024-11-04 .. 2026-06-01, scored with the default IS end) and the 3 / 5 sigma variants
    r2 = walk(tab, zev, zz, C.ms(2026, 6, 1))
    t, d = np.array(r2["d_series"]["t"]), np.array(r2["d_series"]["d"])
    m = (t > IS1_BN) & (t <= C.ms(2026, 6, 1))
    res["is_late"] = {**C.dm(d[m], 4), "n_origins": int(m.sum())}
    from ai_trader.research.tailx import common as TC
    from ai_trader.research.tailx import model as TM

    keep = TC.IS1
    TC.IS1 = IS1_BN
    try:
        res["S5_3sigma"] = TM.walk_nb(tab, zev, zz, BN_END, own="O3", tgt="N3", k=3.0)["seg"]
        res["S4_lag30"] = TM.walk_nb(tab, zev, zz, BN_END, own="O4", nown="n_own4")["seg"]
    finally:
        TC.IS1 = keep
    C.save("tailx.json", res)
    return res


if __name__ == "__main__":
    import json

    r = run()
    print(json.dumps(C.jsonable({s: {k: r["primary"]["seg"][s].get(k) for k in ("mean_d", "t_hln", "p_gt", "n_origins", "coin_origins", "coins")}
                                 for s in ("llm_in_sample", "clean_holdout")} | {"is_late": r["is_late"]}), indent=1))
