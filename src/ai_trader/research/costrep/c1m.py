"""COSTREP pass 2a (H-MEC-C1M): per symbol, the minute proxies (taker at minute k0 and k0 - 1, minute REPEG peg, minute
stop) at COSTAUD's decisions, from the m1 cache only (no flow_3s), written beside the matched 3 s truth to
data/research/costrep/c1m/{taker,peg,stop}/<symbol>.parquet. Light.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name costrep_c1m --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.costrep.c1m
"""

from __future__ import annotations

import gc
import json
import sys
import time

import numpy as np
import polars as pl

from ai_trader.research.costaud import common as CA
from ai_trader.research.costrep import common as C

CAPS = np.array([t["cap"] for t in CA.TIERS])


def load_m1(sym: str, files: list | None = None) -> dict:
    fs = files or sorted(C.M1.glob("2026-*.parquet"))
    parts = [pl.scan_parquet(f).filter(pl.col("symbol") == sym).collect() for f in fs]
    parts = [p for p in parts if p.height]
    n = C.N_MIN
    a = {c: np.full(n, np.nan) for c in ("mid", "low", "high", "spread", "db25", "da25", "book_cov")}
    if parts:
        d = pl.concat(parts).sort("ms").unique("ms", keep="last", maintain_order=True)
        k = C.minute_index(d["ms"].to_numpy())
        ok = (k >= 0) & (k < n)
        for c, src in (("mid", "mid"), ("low", "low"), ("high", "high"), ("spread", "spread_bps"), ("db25", "db25"), ("da25", "da25"), ("book_cov", "book_cov")):
            a[c][k[ok]] = d[src].cast(pl.Float64).fill_null(np.nan).to_numpy()[ok]
    a["present"] = np.isfinite(a["mid"])
    a["usable"] = C.minute_usable(a["mid"], a["spread"], a["book_cov"])
    return a


def run_symbol(sym: str, inst: pl.DataFrame) -> dict:
    from ai_trader.research.costaud import measure as M

    T = pl.read_parquet(C.MEAS / "taker" / f"{sym}.parquet", columns=["symbol", "t", "i", "tier", "cls", "slip"])
    T = T.filter(((pl.col("cls") == "crypto") & (pl.col("tier") >= 0)) | (pl.col("cls") == "tradfi"))
    if T.height == 0:
        return {"symbol": sym, "decisions": 0}
    cls = T["cls"][0]
    a = load_m1(sym)
    t = T["t"].to_numpy()
    k0 = C.minute_index(t)
    tier = T["tier"].to_numpy()
    q = np.where(cls == "tradfi", CA.TF_NOTIONAL, CAPS[np.clip(tier, 0, 2)])
    unit = np.where(cls == "tradfi", f"{sym}|tf", np.char.add(f"{sym}|", tier.astype(str)))
    n = C.N_MIN
    u0 = a["usable"][np.clip(k0, 0, n - 1)] & (k0 >= 0) & (k0 < n)
    u1 = a["usable"][np.clip(k0 - 1, 0, n - 1)] & (k0 >= 1)
    p0 = np.where(u0, C.taker_proxy(a["spread"], a["da25"], a["db25"], k0, q), np.nan)
    p1 = np.where(u1, C.taker_proxy(a["spread"], a["da25"], a["db25"], k0 - 1, q), np.nan)
    base = pl.DataFrame({"symbol": sym, "unit": unit, "cls": cls, "tier": tier, "i": T["i"].to_numpy(), "t": t})
    base.with_columns(pl.Series("truth", T["slip"].to_numpy()), pl.Series("proxy", p0), pl.Series("proxy_prev", p1)).write_parquet(
        C.guard(C.C1M / "taker" / f"{sym}.parquet"))

    # peg: truth decision cost from COSTAUD's peg file (both sides finite), proxy from the minute REPEG
    _, tick = M.sym_meta(inst, sym, t)
    fee_gap = CA.TAKER_BPS[cls] - CA.MAKER_BPS[cls]
    pp = C.peg_proxy(a, k0, np.asarray(tick, float), q, fee_gap)
    Pf = pl.read_parquet(C.MEAS / "peg" / f"{sym}.parquet", columns=["i", "side", "filled", "cost"])
    Pt = Pf.group_by("i").agg(pl.col("cost").filter(pl.col("cost").is_not_nan()).mean().alias("truth"),
                              pl.col("cost").is_not_nan().sum().alias("k"), pl.col("filled").cast(pl.Float64).mean().alias("fill_truth"))
    Pt = Pt.filter(pl.col("k") == 2).drop("k")
    cb, cs = pp["cost_buy"], pp["cost_sell"]
    prox = np.where(np.isfinite(cb) & np.isfinite(cs), 0.5 * (cb + cs), np.nan)
    fillp = np.where(np.isfinite(prox), 0.5 * (pp["filled_buy"].astype(float) + pp["filled_sell"].astype(float)), np.nan)
    base.with_columns(pl.Series("proxy", prox), pl.Series("fill_proxy", fillp)).join(Pt, on="i", how="left").write_parquet(
        C.guard(C.C1M / "peg" / f"{sym}.parquet"))

    # stop: minute sigma and minute triggers from every decision
    sig = C.sigma_1h_minutes(a["mid"], a["usable"])
    sk = sig[np.clip(k0, 0, n - 1)]
    st = C.stop_proxy(a, k0, sk, q)
    pos = st["i_dec"].astype(np.int64)
    S = pl.DataFrame({"symbol": sym, "unit": unit[pos], "cls": cls, "tier": tier[pos], "i": T["i"].to_numpy()[pos],
                      "side": st["side"].astype(np.int8), "k": st["k"].astype(np.float32), "j": st["j"].astype(np.int64),
                      "slip": st["slip"].astype(np.float64)})
    S = S.with_columns(pl.when(pl.col("j") >= 0).then(C.ms(C.DAY0) + pl.col("j") * C.MS_M).otherwise(None).alias("t_trig"))
    S.write_parquet(C.guard(C.C1M / "stop" / f"{sym}.parquet"))
    return {"symbol": sym, "cls": cls, "decisions": T.height, "taker_proxy_finite": int(np.isfinite(p0).sum()),
            "peg_proxy_finite": int(np.isfinite(prox).sum()), "stop_sims": S.height, "stop_trig": int((S["j"] >= 0).sum()),
            "sigma_finite": int(np.isfinite(sk).sum())}


def symbols() -> list[str]:
    return sorted(f.stem for f in (C.MEAS / "taker").glob("*.parquet"))


def main(only: list[str] | None = None) -> None:
    from ai_trader.research.costaud import measure as M

    if not C.load("repro_all.json").get("pass_c1m"):
        raise RuntimeError("RB-1: D-COSTREP-0 (C1M items) has not passed")
    inst = M.instruments()
    for s in only or symbols():
        if (C.C1M / "stop" / f"{s}.parquet").is_file():
            continue
        t0 = time.time()
        r = run_symbol(s, inst)
        r["secs"] = round(time.time() - t0, 1)
        with C.guard(C.OUT / "c1m_log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(C.jsonable(r)) + "\n")
        print(json.dumps(C.jsonable(r)), flush=True)
        gc.collect()


if __name__ == "__main__":
    main(sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[1] == "--only" else None)
