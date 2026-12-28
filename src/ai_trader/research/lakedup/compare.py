"""LAKE-DUP: characterise the copies of ambiguous keys, and a reference implementation of the proposed tie-break.

Proposed read order per primary key (PROPOSAL, not wired into Lake.read_asof or crates/atx/src/lake_read.rs):
  1. known_ts DESC                          (unchanged: latest revision known at as_of)
  2. table-specific completeness DESC        (TIEBREAK below: the copy that saw more, e.g. more trades)
  3. every stored value column DESC, NULLS LAST, in schema order (a total order on the row content: the pick does not
     depend on file names, row order, compaction or thread count)
File names are deliberately not part of the order: compaction rewrites them, and the 2026-12-09..18 flow_3s ties were
cross-file (filename DESC, deterministic) before the daily compaction merged them into one file (arbitrary).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import polars as pl

# completeness keys, all DESC NULLS LAST; expressions over the stored columns (same in SQL and Polars)
TIEBREAK: dict[str, list[tuple[str, str]]] = {
    "flow_3s": [("n_trades", "n_buy + n_sell"), ("volume", "buy_vol + sell_vol"), ("book_updates", "book_updates"), ("book_cov", "book_cov")],
    "flow_1m": [("n_trades", "n_buy + n_sell"), ("volume", "buy_vol + sell_vol"), ("book_updates", "book_updates"), ("book_cov", "book_cov")],
    "flow_bars": [("n_trades", "n_trades"), ("volume", "buy_volume + sell_volume")],
    "bars": [("volume", "volume"), ("turnover", "turnover")],
    "alt_series": [("vintage", "vintage")],          # latest ALFRED vintage among peers (ISO dates sort as strings)
}

_POLARS: dict[str, pl.Expr] = {
    "n_buy + n_sell": pl.col("n_buy").cast(pl.Int64) + pl.col("n_sell").cast(pl.Int64),
    "buy_vol + sell_vol": pl.col("buy_vol").cast(pl.Float64) + pl.col("sell_vol").cast(pl.Float64),
    "buy_volume + sell_volume": pl.col("buy_volume").cast(pl.Float64) + pl.col("sell_volume").cast(pl.Float64),
}

TRADE_COLS = ["open", "high", "low", "close", "vwap", "buy_vol", "sell_vol", "buy_notional", "sell_notional", "n_buy", "n_sell", "max_trade"]
BOOK_COLS = ["mid", "spread_bps", "micro_bps", "obi_l1", "obi_5", "obi_10", "obi_25", "obi_50", "obi_100", "depth_bid_25",
             "depth_ask_25", "depth_bid_100", "depth_ask_100", "ofi", "book_span_bps", "book_cov", "book_updates"]


def value_columns(spec: dict[str, Any]) -> list[str]:
    parts = set(spec["partition_by"])
    return [c["name"] for c in spec["columns"] if c["name"] not in parts]


def _expr(sql: str) -> pl.Expr:
    return _POLARS.get(sql, pl.col(sql))


def order_sql(table: str, spec: dict[str, Any]) -> str:
    """The ORDER BY of the proposed row_number() OVER (PARTITION BY pk ...) in Lake.read_asof."""
    keys = ["known_ts DESC"] + [f"({e}) DESC NULLS LAST" for _, e in TIEBREAK.get(table, [])]
    keys += [f'"{c}" DESC NULLS LAST' for c in value_columns(spec) if c != "known_ts"]
    return ", ".join(keys)


def resolve(df: pl.DataFrame, table: str, spec: dict[str, Any], as_of: Any | None = None) -> pl.DataFrame:
    """Reference tie-break in Polars: rows known at as_of, one row per primary key by the proposed order."""
    if as_of is not None:
        df = df.filter(pl.col("known_ts") <= as_of)
    pk = list(spec["primary_key"])
    tb = TIEBREAK.get(table, [])
    tmp = [f"__tb{i}" for i in range(len(tb))]
    vals = [c for c in value_columns(spec) if c != "known_ts" and c in df.columns]
    d = df.with_columns([_expr(e).alias(n) for n, (_, e) in zip(tmp, tb, strict=True)])
    by = ["known_ts", *tmp, *vals]
    d = d.sort(by, descending=True, nulls_last=True).with_row_index("__r")
    return d.filter(pl.col("__r") == pl.col("__r").min().over(pk)).drop("__r", *tmp).sort(pk)


def pairs(rows: pl.DataFrame, pk: Sequence[str]) -> pl.DataFrame:
    """Keys with exactly two rows at the max known_ts, as one row per key: columns <c>_a / <c>_b, a = the row the
    proposed order picks (more trades, then more volume, then more book updates, then book_cov, then content)."""
    pk = list(pk)
    r = rows.with_columns(pl.len().over(pk).alias("__n")).filter(pl.col("__n") == 2).drop("__n")
    if r.height == 0:
        return pl.DataFrame()
    tb = [c for c in ("n_buy", "n_sell", "buy_vol", "sell_vol", "book_updates", "book_cov") if c in r.columns]
    if {"n_buy", "n_sell", "buy_vol", "sell_vol"} <= set(tb):
        r = r.with_columns((pl.col("n_buy").cast(pl.Int64) + pl.col("n_sell").cast(pl.Int64)).alias("n_trades"),
                           (pl.col("buy_vol").cast(pl.Float64) + pl.col("sell_vol").cast(pl.Float64)).alias("volume"))
        order = ["n_trades", "volume"] + [c for c in ("book_updates", "book_cov") if c in r.columns]
    else:
        order = []
    vals = [c for c in r.columns if c not in pk and c not in ("filename", "file_row_number", "n_top", "n_val", "n_file", "known_ts", *order)]
    r = r.sort([*pk, *order, *vals], descending=[False] * len(pk) + [True] * (len(order) + len(vals)), nulls_last=True)
    r = r.with_columns(pl.int_range(pl.len()).over(pk).alias("__i"))
    a = r.filter(pl.col("__i") == 0).drop("__i")
    b = r.filter(pl.col("__i") == 1).drop("__i")
    other = [c for c in a.columns if c not in pk]
    return a.rename({c: f"{c}_a" for c in other}).join(b.rename({c: f"{c}_b" for c in other}), on=pk, how="inner")


def _differs(c: str) -> pl.Expr:
    a, b = pl.col(f"{c}_a"), pl.col(f"{c}_b")
    return (a.is_null() != b.is_null()) | (a.is_not_null() & b.is_not_null() & (a != b))


def characterise_flow(p: pl.DataFrame) -> dict[str, Any]:
    """Summary of flow_3s pairs (from `pairs`): which columns differ, how much, and whether one copy is systematically
    more complete (a = the proposed pick)."""
    if p.height == 0:
        return {"pairs": 0}
    cols = [c for c in TRADE_COLS + BOOK_COLS if f"{c}_a" in p.columns]
    diff = p.select([_differs(c).fill_null(False).mean().alias(c) for c in cols]).row(0, named=True)
    trade_d = pl.any_horizontal([_differs(c).fill_null(False) for c in TRADE_COLS if f"{c}_a" in p.columns])
    book_d = pl.any_horizontal([_differs(c).fill_null(False) for c in BOOK_COLS if f"{c}_a" in p.columns])
    q = p.with_columns(trade_d.alias("trade_diff"), book_d.alias("book_diff"),
                       (pl.col("n_trades_a") - pl.col("n_trades_b")).alias("dn"),
                       (pl.col("volume_a") - pl.col("volume_b")).alias("dv"),
                       (pl.col("buy_notional_a") + pl.col("sell_notional_a") - pl.col("buy_notional_b") - pl.col("sell_notional_b")).cast(pl.Float64).alias("dnot"),
                       ((pl.col("volume_a") - pl.col("volume_b")) / pl.max_horizontal(pl.col("volume_a"), pl.lit(1e-12))).alias("rv"),
                       (pl.col("book_updates_a").cast(pl.Int64) - pl.col("book_updates_b").cast(pl.Int64)).alias("dbu"),
                       ((pl.col("buy_vol_a") - pl.col("sell_vol_a")) - (pl.col("buy_vol_b") - pl.col("sell_vol_b"))).cast(pl.Float64).alias("ddelta"),
                       ((pl.col("close_a").log() - pl.col("close_b").log()).abs() * 1e4).alias("dclose_bps"),
                       ((pl.col("mid_a").log() - pl.col("mid_b").log()).abs() * 1e4).alias("dmid_bps"))
    tr = q.filter(pl.col("trade_diff"))

    def qs(s: pl.Series) -> list[float]:
        s = s.drop_nulls().drop_nans() if s.dtype.is_float() else s.drop_nulls()
        return [float(s.quantile(x)) for x in (0.5, 0.9, 0.99)] + [float(s.max())] if s.len() else []

    return {
        "pairs": p.height,
        "share_trade_diff": float(q["trade_diff"].mean()),
        "share_book_only_diff": float((q["book_diff"] & ~q["trade_diff"]).mean()),
        "share_col_diff": {k: round(v, 4) for k, v in diff.items()},
        "trade_pairs": tr.height,
        "trade_pairs_dn_gt0": float((tr["dn"] > 0).mean()) if tr.height else float("nan"),
        "trade_pairs_dn_eq0": float((tr["dn"] == 0).mean()) if tr.height else float("nan"),
        "dn_q50_q90_q99_max": qs(tr["dn"]),
        "dv_rel_q50_q90_q99_max": qs(tr["rv"]),
        "volume_concordant_with_n": float(((tr["dn"] > 0) & (tr["dv"] >= 0) | (tr["dn"] == 0)).mean()) if tr.height else float("nan"),
        "abs_ddelta_over_vol_q50_q90_q99_max": qs((tr["ddelta"].abs() / tr["volume_a"].cast(pl.Float64).clip(1e-12, None))),
        "dclose_bps_q50_q90_q99_max": qs(q["dclose_bps"]),
        "dmid_bps_q50_q90_q99_max": qs(q["dmid_bps"]),
        "book_updates_a_ge_b": float((q["dbu"] >= 0).mean()),
        "book_cov_a_ge_b": float((q["book_cov_a"] >= q["book_cov_b"]).mean()),
        "same_file": float((q["filename_a"] == q["filename_b"]).mean()) if "filename_a" in q.columns else float("nan"),
    }
