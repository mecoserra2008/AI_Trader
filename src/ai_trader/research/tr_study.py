"""TR: trend following in the light of the regimes (stage 1: design and inventory only).

Registered before any outcome was computed: research/hypotheses_pending/TR.yaml (H-TR-1..), design note
research/reports/tr_design_2026-12-04.md, diary "TR design frozen". Research only: no orders, no venue calls.

Stage 1 (this file, `inventory`): descriptive data inventory that touches NO outcome (no returns after a decision point,
no trade P&L, no R). It counts what exists: lake coverage of every input the TR hypotheses need, bars per v0 cell / vol
state / episode on the 1h frames of universe L, and spec A (zoo_ew) entries per year / side / cell from the WS16 stream.

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 2 --name tr -- \
        .venv/Scripts/python.exe -m ai_trader.research.tr_study inventory

Output: data/research/tr/inventory.json (small).
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "tr"
AS_OF = datetime(2026, 12, 4, 0, 0, tzinfo=UTC)
CUTOFF = datetime(2026, 7, 1, tzinfo=UTC)
UNIVERSE_L = (
    "BTCUSDT ETHUSDT SOLUSDT XRPUSDT DOGEUSDT ADAUSDT LINKUSDT LTCUSDT BCHUSDT AVAXUSDT DOTUSDT BNBUSDT "
    "TRXUSDT NEARUSDT ATOMUSDT ETCUSDT FILUSDT UNIUSDT AAVEUSDT XLMUSDT SUIUSDT ENAUSDT HYPEUSDT"
).split()


def _seg(ts: pl.Expr) -> pl.Expr:
    return pl.when(ts < pl.lit(CUTOFF)).then(pl.lit("llm_in_sample")).otherwise(pl.lit("clean_holdout"))


def coverage(lake) -> dict:
    """First / last / rows per symbol of every auxiliary input (plain aggregates on the parquet files, known_ts <= AS_OF;
    no values are summarised, only timestamps and counts)."""
    syms = list(UNIVERSE_L)
    out: dict = {}
    q = {
        "bars_1h": ("bars", "venue = 'bybit' AND price_type = 'last' AND freq = '1h'"),
        "funding": ("funding", "venue = 'bybit'"),
        "oi_1h": ("open_interest", "venue = 'bybit' AND interval = '1h'"),
        "oi_4h": ("open_interest", "venue = 'bybit' AND interval = '4h'"),
        "ls_ratio": ("ls_ratio", "venue = 'bybit'"),
        "liquidations": ("liquidations", "venue = 'bybit'"),
    }
    for key, (table, where) in q.items():
        if not lake.has_data(table):
            out[key] = "no data"
            continue
        sql = f"""SELECT symbol, count(*) AS rows, min(event_ts)::VARCHAR AS first, max(event_ts)::VARCHAR AS last,
                         count(DISTINCT CAST(event_ts AS DATE)) AS days
                  FROM read_parquet('{lake._glob(table)}', hive_partitioning = true, union_by_name = true)
                  WHERE {where} AND known_ts <= ? AND symbol IN (SELECT unnest(?)) GROUP BY symbol ORDER BY symbol"""
        try:
            out[key] = pl.from_arrow(lake.con.sql(sql, params=[AS_OF, syms]).to_arrow_table()).to_dicts()
        except Exception as e:  # noqa: BLE001 - descriptive only
            out[key] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    sql = f"""SELECT series_id, entity, count(*) AS rows, min(event_ts)::VARCHAR AS first, max(event_ts)::VARCHAR AS last
              FROM read_parquet('{lake._glob("alt_series")}', hive_partitioning = true, union_by_name = true)
              WHERE source IN ('deribit', 'alternative_me') AND known_ts <= ? GROUP BY series_id, entity ORDER BY series_id, entity"""
    out["alt_series_deribit_fng"] = pl.from_arrow(lake.con.sql(sql, params=[AS_OF]).to_arrow_table()).to_dicts()
    return out


def v0_counts(lake) -> dict:
    """Bars, episodes and median episode length per v0 cell / vol state / dir state on the 1h frames (labels only)."""
    from ai_trader.research.frame import market_frame
    from ai_trader.research.regimes import label

    rows = []
    for s in UNIVERSE_L:
        f = market_frame(s, "1h", AS_OF, lake=lake, funding=False, oi=False)
        if f.height < 500:
            continue
        lab = label(f.select("event_ts", "close_ts", "close", "sigma_next")).select("event_ts", "cell", "dir_state", "vol_state")
        rows.append(lab.with_columns(pl.lit(s).alias("symbol")))
    p = pl.concat(rows).drop_nulls("cell").with_columns(_seg(pl.col("event_ts")).alias("seg"))
    out: dict = {}
    for col in ("cell", "vol_state", "dir_state"):
        ep = p.with_columns((pl.col(col) != pl.col(col).shift(1).over("symbol")).fill_null(True).cum_sum().over("symbol").alias("_ep"))
        g = ep.group_by("seg", col).agg(pl.len().alias("bars"), pl.col("_ep").n_unique().alias("episodes"))
        lens = ep.group_by("seg", col, "symbol", "_ep").agg(pl.len().alias("n")).group_by("seg", col).agg(pl.col("n").median().alias("median_episode_bars"))
        out[col] = g.join(lens, on=["seg", col]).sort("seg", col).to_dicts()
    out["symbols"] = p["symbol"].n_unique()
    return out


def spec_a_entries() -> dict:
    """WS16 zoo_ew (spec A, base execution) entries per year / segment / side / 1h v0 cell at entry. No exits, no R."""
    files = sorted((ROOT / "data" / "research" / "ws16" / "trades").glob("*.parquet"))
    t = pl.concat([pl.read_parquet(f, columns=["variant", "symbol", "side", "entry_ts", "cell", "seg", "exec", "s_entry", "entry_hour", "weekend"])
                   for f in files])
    t = t.filter((pl.col("variant") == "zoo_ew") & (pl.col("exec") == "base"))
    t = t.with_columns(pl.col("entry_ts").dt.year().alias("year"), pl.col("s_entry").abs().alias("abs_s"))
    q = t["abs_s"].quantile(0.333), t["abs_s"].quantile(0.667)
    return {
        "source": "data/research/ws16/trades (zoo_ew, exec base; as_of 2026-11-26T23:00Z)",
        "n": t.height,
        "first_entry": str(t["entry_ts"].min()), "last_entry": str(t["entry_ts"].max()),
        "by_year_seg": t.group_by("year", "seg").agg(pl.len().alias("n")).sort("year", "seg").to_dicts(),
        "by_seg_side": t.group_by("seg", "side").agg(pl.len().alias("n")).sort("seg", "side").to_dicts(),
        "by_seg_cell": t.group_by("seg", "cell").agg(pl.len().alias("n")).sort("seg", "cell").to_dicts(),
        "by_seg_symbol_count": t.group_by("seg").agg(pl.col("symbol").n_unique().alias("symbols")).to_dicts(),
        "abs_s_entry_terciles_pooled": [float(q[0]), float(q[1])],
        "by_seg_weekend": t.group_by("seg", "weekend").agg(pl.len().alias("n")).sort("seg", "weekend").to_dicts(),
        "by_seg_entry_hour": t.group_by("seg", "entry_hour").agg(pl.len().alias("n")).sort("seg", "entry_hour").to_dicts(),
    }


def ws07_fits() -> dict:
    out = {}
    for f in sorted((ROOT / "data" / "research" / "ws07" / "fits").glob("*.parquet")):
        d = pl.read_parquet(f, columns=["symbol", "date", "oos"])
        o = d.filter(pl.col("oos"))
        out[f.stem] = {"rows": d.height, "oos_rows": o.height, "symbols": d["symbol"].n_unique(),
                       "oos_first": str(o["date"].min()) if o.height else None, "oos_last": str(o["date"].max()) if o.height else None,
                       "oos_holdout_days": int(o.filter(pl.col("date") >= date(2026, 7, 1))["date"].n_unique()) if o.height else 0}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["inventory"])
    ap.add_argument("--parts", default="coverage,spec_a_entries,ws07_fits,v0_counts")
    a = ap.parse_args()
    from ai_trader.storage.lake import Lake

    lake = Lake()
    lake.con.execute("SET memory_limit = '650MB'; SET threads = 2; SET preserve_insertion_order = false")
    OUT.mkdir(parents=True, exist_ok=True)
    fns = {"coverage": lambda: coverage(lake), "spec_a_entries": spec_a_entries, "ws07_fits": ws07_fits, "v0_counts": lambda: v0_counts(lake)}
    path = OUT / "inventory.json"
    res = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    res |= {"as_of": str(AS_OF), "cutoff": str(CUTOFF)}
    for part in a.parts.split(","):
        res[part] = fns[part]()
        path.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        print("wrote", part, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
