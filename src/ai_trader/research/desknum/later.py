"""AUD-XSREL-4H-L (IP-1 later read of AUD-XSREL-4H; frozen at the DESKNUM premise commit).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.desknum.later read
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.desknum.later record <registration commit> <premise commit>

The registered AUD-XSREL-4H statistic on desk snapshot slots with as_of in [2027-01-01, 2027-04-01): fresh lines (printed age
<= 120 min), rows printing a two-sided rel_4h_aci80_bp, realised relative 4h return over [W0, W0 + 4 h] (W0 = the slot's
as_of floored to the hour) against the printed line's present tokens (>= 5 with both closes), lake Bybit 1h LAST closes;
Part A' / B' = the first ceil(n / 2) / the remaining snapshot days that carry a scored row; day-cluster percentile 90 %
interval (B 2,000, seed SEED + 700 + part). Supports iff both parts' intervals lie inside [0.15, 0.25]; contradicts iff
either part's interval lies wholly above 0.25 or below 0.15; inconclusive otherwise; data-failed (inconclusive, run false)
with fewer than 16 scored snapshot days. Refuses before 2027-04-07 00:00 UTC.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from . import common as C
from . import data as DA
from . import premise as PR

LO, HI = C.ms(2027, 1, 1), C.ms(2027, 4, 1)
READ_AFTER = C.ms(2027, 4, 7)
MIN_DAYS_TOTAL = 16


def read(now_ms: int | None = None) -> dict:
    now_ms = int(datetime.now(UTC).timestamp() * 1000) if now_ms is None else now_ms
    if now_ms < READ_AFTER:
        raise SystemExit("AUD-XSREL-4H-L refuses before 2027-04-07 00:00 UTC")
    C.gate()
    metas, rows = [], []
    for p in DA.slot_files():
        try:
            m, r = DA.slot_rows(Path(p))
        except (OSError, json.JSONDecodeError, ValueError):
            continue
        if m["as_of"] is None or not (LO <= m["as_of"] < HI):
            continue
        metas.append(m)
        rows += r
    S = pl.DataFrame(metas, schema=DA.SLOT_SCHEMA)
    R = pl.DataFrame(rows, schema=DA.ROW_SCHEMA)
    keys = {(i, a) for i, a in S.select("v3_id", "v3_line_as_of").iter_rows() if i and a}
    L = DA.v3_lines(keys)
    D = R.join(S.select("slot", "v3_id", "v3_line_as_of", "v3_age_min"), on="slot", how="left")
    D = D.filter(pl.col("lo").is_not_null() & pl.col("hi").is_not_null() & (pl.col("v3_age_min") <= C.STALE_MIN))
    D = D.with_columns((pl.col("as_of") - pl.col("as_of") % C.H1).alias("W0"), (pl.col("as_of") // C.DAY).alias("day"))
    syms = sorted(set(L["sym"].unique().to_list()) | set(D["sym"].unique().to_list())) if L.height else []
    out = {"slots": S.height, "band_rows": D.height, "run": True}
    if not syms or D.height == 0:
        return {**out, "run": False, "verdict": "inconclusive", "reason": "no printed band rows"}
    Cm, syms, T0 = DA.lake_close_matrix(syms, LO - 8 * C.H1, HI + 5 * C.H1, as_of_ms=now_ms)
    ix = {s: j for j, s in enumerate(syms)}
    M = PR.members(D, L, syms)
    rel = DA.rel4(Cm, T0, D["W0"].to_numpy().astype(np.int64), np.array([ix[s] for s in D["sym"].to_list()]), M)
    lo, hi = D["lo"].to_numpy(), D["hi"].to_numpy()
    y = np.where(np.isfinite(rel), ((rel < lo) | (rel > hi)).astype(float), np.nan)
    day = D["day"].to_numpy()
    days = np.unique(day[np.isfinite(y)])
    out["scored_days"] = int(len(days))
    if len(days) < MIN_DAYS_TOTAL:
        return {**out, "run": False, "verdict": "inconclusive", "reason": f"{len(days)} scored days < {MIN_DAYS_TOTAL}"}
    cut = days[int(math.ceil(len(days) / 2)) - 1]
    part = np.where(day <= cut, "A", "B")
    res, rules = {}, {}
    for j, p in enumerate("AB"):
        sel = part == p
        res[p] = C.share_interval(y[sel], day[sel], seed=C.SEED + 700 + j)
        rules[p] = C.band_part_rule(res[p])
    out |= {"parts": res, "verdict": C.two_part_verdict(rules["A"], rules["B"]),
            "part_labels": {p: ("supports" if rules[p][0] else "contradicts" if rules[p][1] else "inconclusive") for p in "AB"},
            "split_day": C.iso(int(cut) * C.DAY)}
    C.save("later_band.json", out)
    return out


def record(reg_commit: str, premise_commit: str) -> None:
    r = C.load("later_band.json")
    C.record("AUD-XSREL-4H-L", "clean_holdout", r["verdict"], {"registered": reg_commit, "premise_commit": premise_commit, **r},
             note=f"DESKNUM AUD-XSREL-4H-L (2027-01-01 .. 03-31 snapshots): {r['verdict']}", data="data/research/desknum/later_band.json")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "read":
        print(json.dumps(C.jsonable(read()), indent=1))
    else:
        record(a[1], a[2])
