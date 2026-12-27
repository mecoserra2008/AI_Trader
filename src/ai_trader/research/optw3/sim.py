"""OPTW3 simulation store helpers: run tranches, keep a tranche table + a long daily table, rebuild daily / weekly series per
execution mode and selection. Shared by skew / tail / income / expiry."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl

from ai_trader.research.optw3 import common as CM

TR_COLS = ["sid", "coin", "entry", "expiry", "S0", "ST", "scale", "gross_mid", "opt_mid", "hedge_pnl", "hedge_cost", "funding", "dfee",
           "vega_book", "debit_mid", "long_mid", "n_legs", "n_print", "n_own_mark", "cross_bp_med", "lag_med", "d_in"] + \
          [f"net_{m}" for m in CM.MODES] + [f"cost_{m}" for m in CM.MODES]


class Store:
    def __init__(self):
        self.rows: list[dict] = []
        self.daily: list[tuple] = []
        self.sid = 0

    def add(self, r: dict | None, **tags) -> int | None:
        if r is None:
            return None
        sid = self.sid
        self.sid += 1
        row = {k: r.get(k) for k in TR_COLS if k in r}
        row.update(sid=sid, d_in=r["_d_in"], **tags)
        self.rows.append(row)
        for dd, v in r["_daily"].items():
            self.daily.append((sid, dd.toordinal(), float(v)))
        return sid

    def frames(self) -> tuple[pl.DataFrame, pl.DataFrame]:
        tr = pl.DataFrame(self.rows, infer_schema_length=None)
        dl = pl.DataFrame(self.daily, schema=["sid", "dord", "v"], orient="row")
        return tr, dl


def series(tr: pl.DataFrame, dl: pl.DataFrame, sids, mode: str, norm: dict | None = None) -> dict:
    """{date: USD} summed over the chosen tranche ids for one execution mode (common daily + mode entry cost on d_in).
    norm: optional {sid: factor} multiplying each tranche (e.g. 1 / CAP or a budget scale)."""
    sids = list(sids)
    if not sids:
        return {}
    s = pl.DataFrame({"sid": sids, "f": [1.0 if norm is None else norm[x] for x in sids]})
    d = dl.join(s, on="sid").with_columns((pl.col("v") * pl.col("f")).alias("v")).group_by("dord").agg(pl.col("v").sum())
    out = {date.fromordinal(int(k)): float(v) for k, v in d.iter_rows()}
    c = tr.join(s, on="sid").select("d_in", (pl.col(f"cost_{mode}") * pl.col("f")).alias("c"))
    for dd, v in c.iter_rows():
        out[dd] = out.get(dd, 0.0) - float(v)
    return out


def pooled_weekly(per_coin: dict[str, dict], start: dict[str, date], end: date) -> tuple[np.ndarray, list[date]]:
    """Per coin {date: USD} -> weekly % of CAP, pooled = mean over coins live that week."""
    cols = {}
    for c, dm in per_coin.items():
        x, ws = CM.to_weekly(dm, start[c], end)
        cols[c] = dict(zip(ws, x / CM.CAP * 100, strict=True))
    weeks = sorted(set().union(*[set(v) for v in cols.values()]))
    out = []
    for w in weeks:
        v = [cols[c][w] for c in cols if w in cols[c]]
        out.append(float(np.mean(v)) if v else 0.0)
    return np.array(out), weeks


def pooled_daily_frac(per_coin: dict[str, dict], start: dict[str, date], end: date) -> dict:
    """Per coin {date: USD} -> {date: fraction of the live coins' capital} (stream for the book test)."""
    out: dict = {}
    d = min(start.values())
    while d <= end:
        live = [c for c in per_coin if d >= start[c]]
        if live:
            out[d] = sum(per_coin[c].get(d, 0.0) for c in live) / (CM.CAP * len(live))
        d += timedelta(days=1)
    return out
