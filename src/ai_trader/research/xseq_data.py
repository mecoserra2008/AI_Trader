"""XSEQ data layer: daily opens (read-only from the STOCK SCANNER), the in-house VW index / sector indexes, Bybit perp
cost inputs (median turnover, funding) for U_BY and QQQ.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.xseq_data opens    # scanner -> data/research/xseq/raw/opens.parquet
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.xseq_data mats     # -> lopen.npy, index.npz
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.xseq_data perp     # -> perp_costs.json

Registered in research/hypotheses.yaml (block XSEQ + operational clarifications, commit 24ed23b) before any statistic.
The scanner folder is never written (DuckDB read_parquet on its files only; no serving DB, no API, no .env). Opens are
stored as log(open / close) of the same row, so the adjusted open is ln adj close (FUNDX mats) + that gap, consistent
with the FUNDX adjustment whatever the scanner's adj_factor later becomes. Never SPY.
"""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from ai_trader.research import fundx_data as FD
from ai_trader.research.fundx_panel import ffill, load_mats

OUT = FD.ROOT / "data" / "research" / "xseq"
RAW = OUT / "raw"
DCXT = FD.ROOT / "data" / "research" / "dcxt"
BAD_OPEN = np.log(2.0)        # open more than 2x away from BOTH the previous and the same-day close -> bad print (masked)
QQQ_ID = "ETF:QQQ"
MAX_MCAP_DV = 2e4             # PIT mcap / median 21 d dollar volume above this = broken share count (daily turnover < 0.005 %)
MAX_MCAP = 6e12


def clean_panel() -> None:
    """FUNDX panel minus rows with an implausible PIT mcap (share-count unit errors: e.g. ON 3.6e15, AA 4.3e15, BRK-B 1.3e14
    USD), and the in-house factors rebuilt on the cleaned panel with the FUNDX construction (found 2026-12-20 during XSEQ,
    before any XSEQ statistic)."""
    from ai_trader.research.fundx_signals import build_factors, load_panel
    p = load_panel()
    bad = (pl.col("mcap") / pl.col("dv21") > MAX_MCAP_DV) | (pl.col("mcap") > MAX_MCAP)
    nb = p.filter(bad)
    print(f"clean: dropping {nb.height} of {p.height} rows ({nb['security_id'].n_unique()} securities) with mcap / dv21 > {MAX_MCAP_DV:g} or mcap > {MAX_MCAP:g}", flush=True)
    p = p.filter(~bad)
    fac = build_factors(p)
    fac.write_parquet(OUT / "factors_clean.parquet")
    p.select("D", "d_i", "m", "c", "security_id", "ticker", "mcap", "close", "dv21", "sector_id", "subsector_id", "r21", "mom", "vol6m").write_parquet(OUT / "panel_clean.parquet")
    old = pl.read_parquet(FD.OUT / "factors_inhouse.parquet")
    j = fac.join(old, on="D", suffix="_fundx")
    for f in ("MKT", "SMB", "HML", "UMD"):
        print(f"  {f}: clean mean {j[f].mean() * 100:.3f} %/m vs FUNDX {j[f + '_fundx'].mean() * 100:.3f}; corr {np.corrcoef(j[f].fill_nan(0), j[f + '_fundx'].fill_nan(0))[0, 1]:.3f}", flush=True)


def _assert_out(path: Path) -> None:
    if str(path.resolve()).lower().startswith(str(FD.SCANNER.parent.resolve()).lower()):
        raise PermissionError("XSEQ never writes into the STOCK SCANNER folder")


def extract_opens() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    out = RAW / "opens.parquet"
    _assert_out(out)
    c = FD.con("600MB")
    c.execute("SET threads=1")
    secs = f"read_parquet('{(FD.RAW / 'secs.parquet').as_posix()}')"
    c.execute(f"""COPY (
        SELECT p.security_id, p.date, CAST(ln(CAST(p.open AS DOUBLE) / CAST(p.close AS DOUBLE)) AS FLOAT) AS lo_c
        FROM {FD.src('normalized/prices_daily/region=US')} p
        WHERE p.date >= DATE '{FD.START}' AND p.security_id IN (SELECT security_id FROM {secs}) AND p.close > 0 AND p.open > 0
    ) TO '{out.as_posix()}' (FORMAT parquet, COMPRESSION zstd)""")
    n = c.execute(f"SELECT count(*) FROM read_parquet('{out.as_posix()}')").fetchone()[0]
    c.close()
    print(f"opens: {n} rows", flush=True)
    return n


def build_lopen() -> None:
    """lopen = ln adj open aligned to the FUNDX mats (days x ids); NaN where no print or a bad open."""
    M = load_mats()
    days, ids = M["days"], M["ids"]
    la = M["ladj"]
    del M["close"], M["sf"], M["dv"]
    gc.collect()
    nd, ns = la.shape
    lo = np.full((nd, ns), np.nan, dtype=np.float32)
    dmap = pl.DataFrame({"date": pl.Series(days.astype("datetime64[D]")), "r": np.arange(nd, dtype=np.int32)})
    smap = pl.DataFrame({"security_id": ids.tolist(), "c": np.arange(ns, dtype=np.int32)})
    pf = pq.ParquetFile(RAW / "opens.parquet")
    for b in range(pf.num_row_groups):
        df = pl.from_arrow(pf.read_row_group(b)).with_columns(pl.col("date").cast(pl.Date)).join(dmap, on="date").join(smap, on="security_id")
        lo[df["r"].to_numpy(), df["c"].to_numpy()] = df["lo_c"].to_numpy()
    lo += la                                               # NaN where the close was masked / missing
    prev = np.vstack([np.full((1, ns), np.nan, np.float32), ffill(la)[:-1]])
    with np.errstate(invalid="ignore"):
        bad = (np.abs(lo - la) > BAD_OPEN) & (np.abs(lo - prev) > BAD_OPEN)
    nb = int(bad.sum())
    lo[bad] = np.nan
    del prev, bad
    np.save(OUT / "lopen.npy", lo)
    cov = float(np.isfinite(lo).sum() / max(np.isfinite(la).sum(), 1))
    print(f"lopen: {nd} x {ns}; open/close coverage {cov:.5f}; masked {nb} bad opens", flush=True)


def build_index() -> None:
    """Daily VW U_US index and sector VW indexes (log levels), buy-and-hold within each month from month-end PIT mcap."""
    M = load_mats()
    days, ids = M["days"], M["ids"]
    la = ffill(M["ladj"])
    del M
    gc.collect()
    nd, ns = la.shape
    panel = pl.read_parquet(OUT / "panel_clean.parquet", columns=["D", "d_i", "c", "mcap", "sector_id"])
    secs = pl.read_parquet(FD.RAW / "secs.parquet")
    sectors = sorted(secs.filter(pl.col("security_type") != "etf")["sector_id"].fill_null("_none").unique().to_list())
    me = sorted(panel["d_i"].unique().to_list())
    idx = np.full(nd, np.nan)
    sidx = np.full((nd, len(sectors)), np.nan)
    lvl, slvl = 0.0, np.zeros(len(sectors))
    for j, d_i in enumerate(me):
        g = panel.filter(pl.col("d_i") == d_i)
        cc = g["c"].to_numpy()
        w0 = g["mcap"].to_numpy()
        sec = g["sector_id"].fill_null("_none").to_numpy()
        end = me[j + 1] if j + 1 < len(me) else nd - 1
        rel = np.exp(la[d_i:end + 1, cc] - la[d_i, cc][None, :])          # (T, n) price relatives since D
        rel = np.where(np.isfinite(rel), rel, 1.0)
        if j == 0:
            idx[d_i] = 0.0
            sidx[d_i] = 0.0
        v = rel @ w0 / w0.sum()
        idx[d_i:end + 1] = lvl + np.log(v)
        lvl = idx[end]
        for k, s in enumerate(sectors):
            m = sec == s
            if m.sum() == 0:
                sidx[d_i:end + 1, k] = slvl[k]
                continue
            vs = rel[:, m] @ w0[m] / w0[m].sum()
            sidx[d_i:end + 1, k] = slvl[k] + np.log(vs)
        slvl = sidx[end].copy()
    np.savez(OUT / "index.npz", days=days, idx=idx, sidx=sidx, sectors=np.array(sectors))
    ok = np.isfinite(idx)
    print(f"index: {ok.sum()} days from {days[ok][0]} .. {days[ok][-1]}; {len(sectors)} sector indexes", flush=True)


def perp_costs() -> dict:
    """Per Bybit US stock perp (+ QQQUSDT): median daily turnover over the DCXT 5 m history, DCXT half-spread, funding path."""
    u = json.loads((DCXT / "universe.json").read_text(encoding="utf-8"))["symbols"]
    sm = json.loads((DCXT / "spread_model.json").read_text(encoding="utf-8"))
    syms = [s for s, r in u.items() if r["type"] == "stock" and r["region"] == "US"] + ["QQQUSDT"]
    assert not any(s.startswith("SPY") for s in syms)
    out = {"spread_model": {"a": sm["a"], "b": sm["b"], "snapshot": sm["snapshot"]}, "symbols": {}}
    fund_rows = []
    for s in syms:
        k = DCXT / "raw" / "k5" / f"{s}.parquet"
        T = float("nan")
        if k.exists():
            d = pl.read_parquet(k, columns=["ts", "turnover"]).with_columns((pl.col("ts") // 86_400_000).alias("day"))
            dd = d.group_by("day").agg(pl.col("turnover").sum()).filter(pl.col("turnover") > 0)
            if dd.height:
                T = float(dd["turnover"].median())
        hs = 0.5 * float(np.exp(sm["a"] + sm["b"] * np.log(T))) if np.isfinite(T) and T > 0 else float("nan")
        f = DCXT / "raw" / "funding" / f"{s}.parquet"
        if f.exists():
            fd = pl.read_parquet(f).with_columns(pl.lit(s).alias("sym"))
            fund_rows.append(fd)
        out["symbols"][s] = {"underlying": u[s]["underlying"], "median_turnover_usd": T, "half_spread_bp": hs,
                             "launch_ms": u[s]["launch_ms"]}
    if fund_rows:
        pl.concat(fund_rows).write_parquet(OUT / "funding.parquet")
    (OUT / "perp_costs.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    hs = np.array([v["half_spread_bp"] for v in out["symbols"].values()], float)
    print(f"perp costs: {len(syms)} symbols; half-spread bp median {np.nanmedian(hs):.2f} (p10 {np.nanpercentile(hs, 10):.2f}, "
          f"p90 {np.nanpercentile(hs, 90):.2f}); QQQUSDT {out['symbols']['QQQUSDT']['half_spread_bp']:.2f}", flush=True)
    return out


def main(argv: list[str] | None = None) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    a = (argv or sys.argv[1:]) or ["all"]
    if a[0] in ("opens", "all"):
        extract_opens()
    if a[0] in ("clean", "all"):
        clean_panel()
    if a[0] in ("mats", "all"):
        build_lopen()
        gc.collect()
        build_index()
    if a[0] in ("perp", "all"):
        perp_costs()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
