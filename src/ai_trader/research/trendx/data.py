"""TRENDX data: the survivorship-safe daily panel (Q1 primary) and the 4h TRX C panel (H-TRENDX-2, Q2), signals included.
Registered: research/hypotheses_pending/TRENDX.yaml (4f75458). Existing caches only; no downloads; never SPY.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.trendx.data daily    -> data/research/trendx/daily_panel.parquet
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.trendx.data c4h      -> data/research/trendx/c4h_panel.parquet

Daily: WMS daily klines (Trading + Closed perps, symbolType '') for days <= 2026-11-25; complete UTC days (96 x 15m) from the
ALTWK klines for 2026-11-26 .. 2026-12-17; BTC / ETH from TRX C_1d (lake). Funding: settlement at time s is booked on the
bar whose close is the first >= s (bar day = (s - 1) // DAY). Exit cost per bar uses the previous bar's 24h turnover.
"""

from __future__ import annotations

import gc
import json
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.trendx import common as C

WMS = C.ROOT / "data" / "research" / "wms"
ALTWK = C.ROOT / "data" / "research" / "altwk" / "raw"
TRX = C.ROOT / "data" / "research" / "trx" / "bars"
SPLICE_DAY = int(datetime(2026, 11, 26, tzinfo=UTC).timestamp() * 1000) // C.DAY      # first ALTWK-built day
OVL0 = int(datetime(2026, 11, 1, tzinfo=UTC).timestamp() * 1000) // C.DAY
M15 = 900_000
PANEL_COLS = ["sym", "ts", "cts", "bday", "o", "h", "l", "c", "turnover", "fund", "s_a", "s_b", "sigma"]


def _excl() -> set[str]:
    from ai_trader.research import altwk_data as A

    return set(A.EXCL_SYMS)


def altwk_daily(sym: str, lo_day: int, hi_day: int) -> pl.DataFrame:
    """Complete UTC days (96 15m bars) from the ALTWK klines for days lo..hi (inclusive)."""
    p = ALTWK / "k15" / f"{sym}.parquet"
    if not p.exists():
        return pl.DataFrame()
    k = pl.read_parquet(p).filter((pl.col("ts") >= lo_day * C.DAY) & (pl.col("ts") < (hi_day + 1) * C.DAY)).sort("ts")
    if k.height == 0:
        return pl.DataFrame()
    d = (k.with_columns((pl.col("ts") // C.DAY).alias("day"))
         .group_by("day").agg(pl.len().alias("n"), pl.col("open").first(), pl.col("high").max(), pl.col("low").min(), pl.col("close").last(),
                               pl.col("turnover").sum()).filter(pl.col("n") == 96).sort("day"))
    return d.drop("n")


def funding_per_day(rates: pl.DataFrame, days: np.ndarray) -> np.ndarray:
    """Sum of funding rates settled in each daily bar (bar day = (s - 1) // DAY)."""
    out = np.zeros(len(days))
    if rates.height == 0:
        return out
    bd = ((rates["ts"].to_numpy() - 1) // C.DAY).astype(np.int64)
    r = rates["rate"].to_numpy().astype(float)
    pos = np.searchsorted(days, bd)
    ok = (pos < len(days)) & (days[np.minimum(pos, len(days) - 1)] == bd)
    np.add.at(out, pos[ok], r[ok])
    return out


def _sym_rows(sym: str, day: np.ndarray, o, h, lo, c, turn, fund, bpd: int = 1, ts=None, cts=None) -> pl.DataFrame:
    ts = day * C.DAY if ts is None else ts
    cts = (day + 1) * C.DAY if cts is None else cts
    f = C.frame(ts, cts, o, h, lo, c, turn)
    sg = C.signals(f, bpd)
    bday = day if bpd == 1 else ((cts - 1) // C.DAY)
    return pl.DataFrame({"sym": [sym] * len(day), "ts": np.asarray(ts, np.int64), "cts": np.asarray(cts, np.int64), "bday": np.asarray(bday, np.int32),
                         "o": f["open"].to_numpy(), "h": f["high"].to_numpy(), "l": f["low"].to_numpy(), "c": f["close"].to_numpy(),
                         "turnover": np.asarray(turn, float), "fund": np.asarray(fund, float), "s_a": sg["zoo_ew"], "s_b": sg["tsmom_30d"], "sigma": sg["sigma"]})


def build_daily() -> dict:
    C.OUT.mkdir(parents=True, exist_ok=True)
    excl = _excl()
    w = pl.read_parquet(WMS / "daily.parquet", columns=["symbol", "ts", "open", "high", "low", "close", "turnover", "status", "day"])
    w = w.filter(~pl.col("symbol").is_in(list(excl)) & ~pl.col("symbol").str.contains("SPY"))
    w = w.with_columns((pl.col("ts") // C.DAY).alias("dn")).filter(pl.col("dn") < SPLICE_DAY)
    fr = pl.read_parquet(WMS / "funding.parquet")
    syms = sorted(w["symbol"].unique().to_list())
    C.refuse_spy(syms)
    meta = {"n_wms": len(syms), "overlap": {}, "forced": [], "rows": 0}
    parts, ovl = [], []
    for i, sym in enumerate(syms):
        g = w.filter(pl.col("symbol") == sym).sort("dn").unique("dn", keep="last").sort("dn")
        day = g["dn"].to_numpy().astype(np.int64)
        o, h, lo, c, tu = (g[k].to_numpy().astype(float) for k in ("open", "high", "low", "close", "turnover"))
        frs = fr.filter(pl.col("symbol") == sym).select("ts", "rate")
        fu = funding_per_day(frs, day)
        # splice: ALTWK complete days after the WMS edge (only for perps still trading near it)
        if day[-1] >= SPLICE_DAY - 3:
            a = altwk_daily(sym, OVL0, C.END)
            if a.height:
                ov = a.filter(pl.col("day") < SPLICE_DAY).join(g.select(pl.col("dn").alias("day"), pl.col("close").alias("cw")), on="day")
                if ov.height:
                    ovl.append(float(np.median(np.abs(np.log(ov["close"].to_numpy() / ov["cw"].to_numpy())))))
                ext = a.filter(pl.col("day") >= SPLICE_DAY)
                if ext.height:
                    ed = ext["day"].to_numpy().astype(np.int64)
                    fa = pl.read_parquet(ALTWK / "funding" / f"{sym}.parquet") if (ALTWK / "funding" / f"{sym}.parquet").exists() else pl.DataFrame({"ts": [], "rate": []})
                    efu = funding_per_day(fa.select("ts", "rate"), ed)
                    day = np.r_[day, ed]
                    o, h, lo, c, tu = (np.r_[x, ext[k].to_numpy().astype(float)] for x, k in ((o, "open"), (h, "high"), (lo, "low"), (c, "close"), (tu, "turnover")))
                    fu = np.r_[fu, efu]
        if len(day) < 40:
            continue
        parts.append(_sym_rows(sym, day, o, h, lo, c, tu, fu))
        if day[-1] < C.END - 1:
            meta["forced"].append(sym)
        if i % 50 == 0:
            print(i, sym, flush=True)
            gc.collect()
    for sym in ("BTCUSDT", "ETHUSDT"):
        g = pl.scan_parquet(TRX / "C_1d.parquet").filter(pl.col("sym") == sym).collect().sort("ts")
        g = g.filter(pl.col("ts") // C.DAY <= C.END)
        day = (g["ts"].to_numpy() // C.DAY).astype(np.int64)
        parts.append(_sym_rows(sym, day, *(g[k].to_numpy().astype(float) for k in ("open", "high", "low", "close", "turnover", "fund"))))
    P = pl.concat(parts)
    P.write_parquet(C.OUT / "daily_panel.parquet")
    meta["rows"] = P.height
    meta["n_syms"] = P["sym"].n_unique()
    meta["overlap"] = {"n": len(ovl), "median_abs_log_diff": float(np.median(ovl)) if ovl else None, "p95": float(np.quantile(ovl, 0.95)) if ovl else None}
    meta["holdout_end"] = "2026-12-17" if (ovl and np.median(ovl) <= 1e-4) else "2026-11-25"
    (C.OUT / "daily_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta



def _c4h_sym(sym: str):
    cols = ["sym", "ts", "cts", "open", "high", "low", "close", "turnover", "member", "fund", "gap"]
    g = pl.scan_parquet(TRX / "C_4h.parquet").filter(pl.col("sym") == sym).select(cols).collect().sort("ts")
    if g.height < 60:
        return sym, None, None
    ts, cts = g["ts"].to_numpy().astype(np.int64), g["cts"].to_numpy().astype(np.int64)
    r = _sym_rows(sym, (cts - 1) // C.DAY, *(g[k].to_numpy().astype(float) for k in ("open", "high", "low", "close", "turnover", "fund")), bpd=6, ts=ts, cts=cts)
    r = r.with_columns(pl.Series("member", g["member"].to_numpy()))
    rc = None
    mp = C.ROOT / "data" / "research" / "modx" / "stage3b" / "use" / f"{sym}_frame.parquet"
    if mp.exists():
        m = pl.read_parquet(mp).select(pl.col("close_ms").alias("cts"), pl.col("s").alias("s_dep"))
        j = r.select("cts", "s_a").join(m, on="cts").filter((pl.col("cts") % C.DAY == 0) & (pl.col("s_dep") != 0) & (pl.col("s_a") != 0))
        if j.height > 50:
            rc = {"n": j.height, "corr": float(np.corrcoef(j["s_a"].to_numpy(), j["s_dep"].to_numpy())[0, 1]),
                  "sign_agree": float(np.mean(np.sign(j["s_a"].to_numpy()) == np.sign(j["s_dep"].to_numpy())))}
    return sym, r, rc

def c4h_syms() -> list[str]:
    syms = sorted(pl.scan_parquet(TRX / "C_4h.parquet").select("sym").unique().collect()["sym"].to_list())
    return C.refuse_spy(syms)


def build_c4h_part(i0: int, i1: int) -> None:
    """Symbols [i0, i1) of c4h_syms() -> c4h_part_<i0>.parquet + .json (separate processes: the frame / vol-model stack
    grows a few MB per symbol, measured, so one process for all 191 symbols exceeds the governor cap)."""
    C.OUT.mkdir(parents=True, exist_ok=True)
    parts, rec = [], {}
    for sym in c4h_syms()[i0:i1]:
        _, r, rc = _c4h_sym(sym)
        if r is None:
            continue
        parts.append(r)
        if rc:
            rec[sym] = rc
        gc.collect()
    if parts:
        pl.concat(parts).write_parquet(C.OUT / f"c4h_part_{i0:03d}.parquet")
    (C.OUT / f"c4h_part_{i0:03d}.json").write_text(json.dumps(rec), encoding="utf-8")


def build_c4h(step: int = 30) -> dict:
    """TRX C_4h -> 4h frames + signals (bpd 6) for every symbol, member flag kept (batches in subprocesses, then merged).
    Reconciliation of zoo_ew to the deployed MODX stage-3b signal on the L20 majors (daily-close correlation)."""
    import subprocess

    import pyarrow.parquet as pq

    n = len(c4h_syms())
    for i0 in range(0, n, step):
        subprocess.run([sys.executable, "-W", "ignore", "-m", "ai_trader.research.trendx.data", "c4h_part", str(i0), str(min(i0 + step, n))], check=True)
        print("part", i0, flush=True)
    rec, writer, rows = {}, None, 0
    for i0 in range(0, n, step):
        pp = C.OUT / f"c4h_part_{i0:03d}.parquet"
        if pp.exists():
            t = pq.read_table(pp)
            if writer is None:
                writer = pq.ParquetWriter(C.OUT / "c4h_panel.parquet", t.schema)
            writer.write_table(t)
            rows += t.num_rows
            del t
            pp.unlink()
        pj = C.OUT / f"c4h_part_{i0:03d}.json"
        rec.update(json.loads(pj.read_text()))
        pj.unlink()
    writer.close()
    k = pl.scan_parquet(C.OUT / "c4h_panel.parquet").select(pl.col("sym").n_unique()).collect().item()
    meta = {"rows": rows, "n_syms": int(k), "reconcile_zoo_vs_modx": rec, "reconcile_min_corr": min((v["corr"] for v in rec.values()), default=None)}
    (C.OUT / "c4h_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def load_insts(panel: str, syms=None) -> dict:
    """Per-symbol dict of arrays from a built panel (daily or c4h)."""
    P = pl.read_parquet(C.OUT / f"{panel}_panel.parquet")
    if syms is not None:
        P = P.filter(pl.col("sym").is_in(list(syms)))
    out = {}
    for (sym,), g in P.group_by("sym", maintain_order=True):
        g = g.sort("ts")
        d = {k: g[k].to_numpy() for k in g.columns if k != "sym"}
        bpd = 1 if panel == "daily" else 6
        t24 = d["turnover"] if bpd == 1 else np.convolve(d["turnover"], np.ones(6), "full")[: len(d["turnover"])]
        t24_prev = np.r_[np.nan, t24[:-1]]
        d["t24"] = t24
        d["cout"] = C.exit_cost(t24_prev)
        d["cout_stress"] = C.exit_cost(t24_prev, stress=True)
        out[sym] = d
    return out


def inst(sym: str, d: dict) -> C.Inst:
    return C.Inst(sym, d["bday"].astype(np.int64), d["o"], d["c"], np.nan_to_num(d["fund"]), d["cout"], d["cout_stress"])


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "daily"
    if what == "c4h_part":
        build_c4h_part(int(sys.argv[2]), int(sys.argv[3]))
        sys.exit(0)
    r = build_daily() if what == "daily" else build_c4h()
    print(json.dumps({k: v for k, v in r.items() if k != "forced"}, indent=1, default=float)[:3000])
