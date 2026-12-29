"""D-CELL-1: the desk's v0 cell (desk.xs.regime_cells on a 200-day lake window, xs.py:256-260) against research.regimes.label
on full point-in-time history at the same bar, for every recorded snapshot token with a printed cell; plus how stale the
gate's START-OF-DAY cell (execution/gate.py:10-13, :242, :408) is at 4h decision closes.

Three numbers per token-snapshot: P = printed cell, W = the 200-day computation redone now (live regime_cells, the same
window rule), F = full-history label (enrich_min + regimes.label, read-only import of the pinned labeller). P != F is the
desk-facing mismatch; W != F isolates the window; P != W isolates data timing or revisions.
"""

from __future__ import annotations

import sys
from collections import Counter
from datetime import timedelta

import numpy as np
import polars as pl

from ai_trader.research.readaud import common as C


def _valid(b: pl.DataFrame) -> pl.DataFrame:
    # the same bar filter regime_cells applies (xs.py:279-280)
    return b.filter((pl.col("open") > 0) & (pl.col("low") > 0) & (pl.col("high") >= pl.max_horizontal("open", "close"))
                    & (pl.col("low") <= pl.min_horizontal("open", "close")))


def full_labels(bars: pl.DataFrame) -> dict:
    from ai_trader.desk.xs import enrich_min
    from ai_trader.research import regimes as RG

    out = {}
    for (s,), g in bars.group_by(["symbol"]):
        g = _valid(g.drop("symbol").sort("event_ts"))
        if g.height < 2200:
            continue
        f = RG.label(enrich_min(g), 1.0)
        out[s] = dict(zip(f["close_ts"].to_list(), f["cell"].to_list(), strict=True))
    return out


def study() -> dict:
    from ai_trader.desk import xs as X

    snaps = []
    syms = set()
    for s, d in C.iter_xs():
        toks = {t["symbol"]: t["regime"] for t in d["tokens"] if t["regime"].get("cell")}
        if toks:
            snaps.append((str(s.relative_to(C.DESK)), C.datetime.fromisoformat(d["as_of"]), toks))
            syms |= set(toks)
    bars = C.lake_bars("last", sorted(syms), None)
    F = full_labels(bars)
    by = {s: g.drop("symbol").sort("event_ts") for (s,), g in bars.group_by(["symbol"])}
    rows = []
    for name, as_of, toks in snaps:
        bc = max(C.datetime.fromisoformat(v["bar_close"]) for v in toks.values())
        t_l = bc + timedelta(minutes=1)
        win = {s: by[s].filter((pl.col("event_ts") >= t_l - timedelta(days=200)) & (pl.col("close_ts") <= t_l)) for s in toks if s in by}
        W = X.regime_cells(win, t_l)
        for s, pr in toks.items():
            b = C.datetime.fromisoformat(pr["bar_close"])
            rows.append({"snap": name, "as_of": as_of, "symbol": s, "bar_close": b, "P": pr["cell"],
                         "W": (W.get(s) or {}).get("cell") if (W.get(s) or {}).get("bar_close") == pr["bar_close"] else None,
                         "F": F.get(s, {}).get(b)})
    df = pl.DataFrame(rows)
    df.write_parquet(C.OUT / "dcell_rows.parquet")
    n = df.height
    pf = df.filter(pl.col("P") != pl.col("F"))
    wf = df.filter(pl.col("W").is_not_null() & (pl.col("W") != pl.col("F")))
    pw = df.filter(pl.col("W").is_not_null() & (pl.col("P") != pl.col("W")))
    res = {"token_snapshots": n, "snapshots": df["snap"].n_unique(), "symbols": df["symbol"].n_unique(),
           "F_missing": int(df["F"].is_null().sum()), "W_missing": int(df["W"].is_null().sum()),
           "P_ne_F": pf.height, "W_ne_F": wf.height, "P_ne_W": pw.height,
           "P_ne_F_share": pf.height / n if n else None,
           "P_ne_F_by_symbol": pf.group_by("symbol").len().sort("len", descending=True).to_dicts(),
           "P_ne_F_pairs": dict(Counter(f"{a}->{b}" for a, b in zip(pf["P"].to_list(), pf["F"].to_list(), strict=True)).most_common(20)),
           "P_ne_F_by_day": pf.group_by(pl.col("as_of").dt.date().cast(pl.Utf8).alias("d")).len().sort("d").to_dicts(),
           "distinct_symbol_bars_P_ne_F": pf.select("symbol", "bar_close").unique().height,
           "distinct_symbol_bars": df.select("symbol", "bar_close").unique().height}
    res["gate_staleness"] = staleness()
    C.save("dcell.json", res)
    return res


def staleness() -> dict:
    """Universe L, full-history labels: share of 4h decision closes (close hour 4, 8, ..., 20 UTC) whose current cell
    differs from the cell of the row closing at 00:00 UTC that day (the gate's R-MAP cell)."""
    from ai_trader.core.config import load

    L = load().settings["risk_sigma"]["symbols"]
    bars = C.lake_bars("last", L, None)
    F = full_labels(bars)
    out = {}
    for sg, lo, hi in (("IS", C.utc(2021, 1, 1), C.CUT), ("HO", C.CUT, C.utc(2026, 12, 29))):
        tot, diff = 0, 0
        by_h = Counter()
        by_h_n = Counter()
        for _s, m in F.items():
            sod = {k.date(): v for k, v in m.items() if k.hour == 0 and k.minute == 0}
            for k, v in m.items():
                if not (lo <= k < hi) or k.hour % 4 or k.hour == 0 or v is None:
                    continue
                s0 = sod.get(k.date())
                if s0 is None:
                    continue
                tot += 1
                by_h_n[k.hour] += 1
                if v != s0:
                    diff += 1
                    by_h[k.hour] += 1
        out[sg] = {"closes": tot, "differs": diff, "share": diff / tot if tot else None,
                   "share_by_hour": {h: by_h[h] / by_h_n[h] for h in sorted(by_h_n)}}
    return out


if __name__ == "__main__":
    print(study())
    _ = (sys, np)
