"""MICRO pass 2 (from the 3 s cache only; no lake 3 s reads): per book, the EXTREME-OFI EVENT table (H-AS1 definition), the
Part A book traits for H-L2-MKH, per symbol-hour completeness (D-MIC-0a) and per-candle liquidation ratios (D-MIC-0b).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots heavy --threads 1 --name micro_events --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.micro.events liq|run
"""

from __future__ import annotations

import gc
import json
import sys
import time

import numpy as np
import polars as pl

from ai_trader.research.micro import common as C

LIQ = C.DATA / "liq.parquet"


# ====================================================================== loaders
def books(cat: str) -> list[str]:
    fs = sorted((C.F3 / cat).glob("*.parquet"))
    return sorted(pl.concat([pl.scan_parquet(f).select("symbol").unique().collect() for f in fs])["symbol"].unique().to_list())


def load_book(cat: str, sym: str, start=C.DAY0, end=C.END) -> pl.DataFrame:
    """One book's candles on the full 3 s grid over [start, end) (missing candles = nulls; duplicate ms keep last)."""
    fs = sorted((C.F3 / cat).glob("*.parquet"))
    parts = [pl.scan_parquet(f).filter(pl.col("symbol") == sym).drop("symbol").collect() for f in fs]
    parts = [p for p in parts if p.height]
    s0, s1 = C.ms(start), C.ms(end)
    g = pl.DataFrame({"ms": np.arange(s0, s1, C.S3, dtype=np.int64)})
    if not parts:
        return pl.DataFrame()
    d = pl.concat(parts, how="vertical_relaxed").sort("ms").unique("ms", keep="last", maintain_order=True)
    return g.join(d, on="ms", how="left").sort("ms")


def usable_mid(d: pl.DataFrame) -> np.ndarray:
    m = d["mid"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    c = d["book_cov"].cast(pl.Float64).fill_null(0.0).to_numpy()
    return np.where(np.isfinite(m) & (m > 0) & (c >= 0.5), m, np.nan)


def ofi_z(d: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ofi_v, z, sd): ofi where book_cov >= 0.5, z against the previous 1,200 candles (>= 600 valid)."""
    cov = d["book_cov"].cast(pl.Float64).fill_null(0.0).to_numpy()
    ofi = d["ofi"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    ofi_v = np.where(cov >= 0.5, ofi, np.nan)
    mu, sd = C.roll_stats(ofi_v, 1200, 600)
    with np.errstate(all="ignore"):
        z = (ofi_v - mu) / sd
    return ofi_v, z, sd


def event_index(ofi_v: np.ndarray, z: np.ndarray, sd: np.ndarray, mid: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.isfinite(z) & (np.abs(z) >= 2) & (sd > 0) & np.isfinite(mid) & (ofi_v != 0))


def markouts(lm: np.ndarray, ev: np.ndarray, sign: np.ndarray, k: int) -> np.ndarray:
    j = ev + k
    ok = j < len(lm)
    m = np.full(len(ev), np.nan)
    m[ok] = sign[ok] * 1e4 * (lm[j[ok]] - lm[ev[ok]])
    return m


# ====================================================================== liquidations
def build_liq() -> dict:
    """Lake liquidations (read_asof at AS_OF) -> data/research/micro/liq.parquet: per (symbol, 3 s candle) forced-buy and
    forced-sell notional and print counts."""
    from ai_trader.storage.lake import Lake

    lake = Lake()
    lake.con.execute("SET memory_limit = '600MB'")
    lake.con.execute("SET threads = 1")
    raw = lake.read_asof("liquidations", C.AS_OF, start=C.DAY0, end=C.END, filters={"venue": "bybit"})
    kmax = raw["known_ts"].max()
    if kmax is not None and kmax > C.AS_OF:
        raise RuntimeError("look-ahead")
    raw.select("symbol", "event_ts", "side", "price", "size", "known_ts").write_parquet(C.guard(C.DATA / "liq_raw.parquet"))
    a = (raw.with_columns(((pl.col("event_ts").dt.epoch("ms") // C.S3) * C.S3).alias("ms"),
                          (pl.col("price") * pl.col("size")).alias("notional"))
         .group_by("symbol", "ms")
         .agg(pl.col("notional").filter(pl.col("side") == "short").sum().alias("liq_buy"),
              pl.col("notional").filter(pl.col("side") == "long").sum().alias("liq_sell"),
              pl.len().alias("n_liq"))
         .sort("symbol", "ms"))
    a.write_parquet(C.guard(LIQ))
    return {"prints": raw.height, "symbols": raw["symbol"].n_unique(), "candles": a.height, "kmax": str(kmax)}


# ====================================================================== one book
def process(cat: str, sym: str, liq: pl.DataFrame | None) -> dict | None:
    d = load_book(cat, sym)
    if d.height == 0:
        return None
    t = d["ms"].to_numpy()
    mid = usable_mid(d)
    lm = np.log(mid)
    ofi_v, z, sd = ofi_z(d)
    ev = event_index(ofi_v, z, sd, mid)
    sign = np.sign(ofi_v[ev])
    rec = {"ms": t[ev], "sign": sign.astype(np.int8), "absz": np.abs(z[ev]).astype(np.float32),
           "late": d["late"].fill_null(False).to_numpy()[ev]}
    for h, k in C.HORIZONS.items():
        rec[f"m{h}"] = markouts(lm, ev, sign, k).astype(np.float32)
    bn = d["bn"].cast(pl.Float64).fill_null(0.0).to_numpy()
    sn = d["sn"].cast(pl.Float64).fill_null(0.0).to_numpy()
    rec["taker_same"] = np.where(sign > 0, bn[ev], sn[ev]).astype(np.float32)
    out = {"book": f"{cat}:{sym}", "n_events": int(len(ev))}
    if cat == "linear":
        lb = np.zeros(len(t))
        ls = np.zeros(len(t))
        if liq is not None:
            q = liq.filter(pl.col("symbol") == sym)
            if q.height:
                idx = ((q["ms"].to_numpy() - t[0]) // C.S3).astype(np.int64)
                ok = (idx >= 0) & (idx < len(t))
                np.add.at(lb, idx[ok], q["liq_buy"].fill_null(0.0).to_numpy()[ok])
                np.add.at(ls, idx[ok], q["liq_sell"].fill_null(0.0).to_numpy()[ok])
        tot = lb + ls
        anyl = tot > 0
        any3 = anyl.copy()
        any3[1:] |= anyl[:-1]
        any3[:-1] |= anyl[1:]
        rec["liq_same"] = np.where(sign > 0, lb[ev], ls[ev]).astype(np.float32)
        rec["liq_any3"] = any3[ev]
        # D-MIC-0b: per liquidation-bearing candle, liquidation notional vs same-side taker notional
        li = np.flatnonzero(anyl)
        if len(li):
            r_buy = np.where(bn[li] > 0, lb[li] / np.where(bn[li] > 0, bn[li], 1), np.where(lb[li] > 0, np.inf, np.nan))
            r_sell = np.where(sn[li] > 0, ls[li] / np.where(sn[li] > 0, sn[li], 1), np.where(ls[li] > 0, np.inf, np.nan))
            present = np.isfinite(d["book_cov"].cast(pl.Float64).fill_null(np.nan).to_numpy()[li])
            pl.DataFrame({"ms": t[li], "liq_buy": lb[li], "liq_sell": ls[li], "bn": bn[li], "sn": sn[li],
                          "r_buy": r_buy, "r_sell": r_sell, "present": present}).write_parquet(
                C.guard(C.DATA / "liqratio" / f"{sym}.parquet"))
        out["liq_candles"] = int(anyl.sum())
    pl.DataFrame(rec).write_parquet(C.guard(C.EV / cat / f"{sym}.parquet"))

    # Part A traits (H-L2-MKH) and per-hour completeness (D-MIC-0a)
    cov = d["book_cov"].cast(pl.Float64).fill_null(0.0).to_numpy()
    present = d["book_cov"].is_not_null().to_numpy()
    nt = d["n_trades"].cast(pl.Float64).fill_null(0.0).to_numpy()
    bu = d["bu"].cast(pl.Float64).fill_null(0.0).to_numpy()
    inA = t < C.ms(C.SPLIT)
    okc = (cov >= 0.5) & inA
    trades_c = nt > 0
    tradeA = trades_c & inA & present
    avg_trade = np.where(trades_c, (bn + sn) / np.where(trades_c, nt, 1), np.nan)
    out["traits_A"] = {"bu_sum": float(bu[okc].sum()), "nt_sum": float(nt[okc].sum()),
                       "med_trade": float(np.nanmedian(avg_trade[tradeA])) if tradeA.any() else None,
                       "candles_A": int(okc.sum())}
    hour = t // C.MS_H
    good = present & (cov >= 0.5)
    hd = pl.DataFrame({"hour": hour, "good": good, "present": present, "nt": nt, "lm": lm})
    hh = (hd.group_by("hour").agg(pl.col("good").sum().alias("n_good"), pl.col("present").sum().alias("n_present"),
                                  pl.col("nt").filter(pl.col("present")).sum().alias("trades"),
                                  pl.col("lm").drop_nans().first().alias("lm0"), pl.col("lm").drop_nans().last().alias("lm1"))
          .with_columns(pl.lit(sym).alias("symbol"), pl.lit(cat).alias("cat")).sort("hour"))
    hh.write_parquet(C.guard(C.DATA / "hours" / cat / f"{sym}.parquet"))
    return out


def run(cats=("linear", "spot"), max_books: int | None = None) -> list[dict]:
    liq = pl.read_parquet(LIQ) if LIQ.is_file() else None
    log = []
    t0 = time.time()
    for cat in cats:
        for sym in books(cat):
            if (C.EV / cat / f"{sym}.parquet").is_file() and (C.DATA / "hours" / cat / f"{sym}.parquet").is_file():
                continue
            if max_books is not None and len(log) >= max_books:
                return log                                  # fresh process per batch (allocator retention)
            r = process(cat, sym, liq)
            gc.collect()
            if r is None:
                continue
            log.append(r)
            with C.guard(C.OUT / "events_log.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(C.jsonable(r)) + "\n")
            print(r["book"], r["n_events"], f"{time.time() - t0:.0f}s", flush=True)
    return log


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "liq":
        print(build_liq())
    elif cmd == "run":
        mb = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else None
        run(max_books=mb)
