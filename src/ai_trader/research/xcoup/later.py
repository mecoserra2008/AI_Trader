"""XCOUP / CRYSTATE later reads (IP-1; frozen at the premise commit). Registered only for ids whose premise holdout power is < 0.5.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.xcoup.later <id> [--dry-run]

read_x(hid): the id's statistic (stats.cell: D, episode-cluster bootstrap B 10,000 with seed SEED + 901, the 2027 period's own
ordinary-day shift null) on the futures rows of calendar 2027 (data.fut_frame on cotx/raw as extended by a user-approved daily
refresh through 2027-12-31, appended never overwritten; proxy-confirmed roll days removed) paired with BTC-USD's UTC days
(cryeq.data.btc_daily). Supports iff D > 0, lb90 > 0 and D > the 2027 null's q95; contradicts iff ub90 < the 2027 null's median; inconclusive otherwise,
or data-failed (run false) when the futures file's or BTC-USD's last row is before 2027-12-20 or fewer than 8 shock days exist.
read_state(): MEC-CRYEQ-UPSTATE's within-period Delta on the NYSE days of calendar 2027 (cryup.data.pairs('QQQ', 1.5) with the
trailing-60-row correlation state; B 10,000, seed SEED + 902; the 2027 ordinary-day state shift null's q95); supports iff Delta > 0,
lb90 > 0 and Delta > q95; contradicts iff ub90 < the null's median; data-failed with fewer than 5 up-stress days in either state or QQQ's last row
before 2027-12-20. Both refuse before 2028-01-10 unless dry_run (the dry run evaluates the 2026 HO window, never a 2027 value).
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C
from . import data as D
from . import stats as S

LATER = ("2027-01-01", "2028-01-01")
READ_AFTER = "2028-01-10"
LATEST = "2027-12-20"
DRY = ("2026-07-01", "2026-12-22")


def _window(dry_run: bool) -> tuple[str, str]:
    return DRY if dry_run else LATER


def _check_date(dry_run: bool, as_of: str | None) -> str:
    now = as_of or datetime.now(UTC).strftime("%Y-%m-%d")
    if not dry_run and now < READ_AFTER:
        raise SystemExit(f"XCOUP later reads refuse before {READ_AFTER} (today {now})")
    return now


def read_x(hid: str, as_of: str | None = None, dry_run: bool = False) -> dict:
    now = _check_date(dry_run, as_of)
    sp = C.SPEC[hid]
    lo, hi = _window(dry_run)
    f = D.fut_frame(sp["sym"])
    rd = D.roll_days(sp["sym"])
    f = f.filter(pl.col("z_f").is_finite() & ~pl.col("ds").is_in(sorted(rd)))
    b = D.crypto_frame("BTC")
    last_f, last_b = f["ds"].max(), b["ds"].max()
    d = f.join(b, on="ds", how="inner").filter((pl.col("ds") >= lo) & (pl.col("ds") < hi)).sort("ds")
    s, ex = D.signed(d["z_f"].to_numpy(), sp["side"])
    cell = S.cell(d["ds"].to_list(), d["zb"].to_numpy(), s, ex, sp["c"], C.SEED + 901) if (s != 0).any() else {"n_shock": 0}
    run = dry_run or (last_f >= LATEST and last_b >= LATEST and cell.get("n_shock", 0) >= 8)
    v = ("supports" if cell.get("pass") else "contradicts" if cell.get("contra") else "inconclusive") if run else "inconclusive"
    return {"id": f"{hid}-L", "as_of": now, "dry_run": dry_run, "window": [lo, hi], "last_rows": [last_f, last_b], "run": run, "verdict": v, "cell": cell}


def read_state(as_of: str | None = None, dry_run: bool = False) -> dict:
    now = _check_date(dry_run, as_of)
    lo, hi = _window(dry_run)
    p = D.state_pairs()
    last = p["ds"].max()
    x = p.filter((pl.col("ds") >= lo) & (pl.col("ds") < hi))
    f, excl, up, dn, hiv = (x[c].to_numpy() for c in ("ustress", "dstress", "up", "down", "high"))
    ep = C.episodes(x.filter(pl.col("ustress"))["ds"].to_list())
    delta = S.pooled_delta([(up[f], dn[f], hiv[f])])
    nh, nl = int((f & hiv).sum()), int((f & ~hiv).sum())
    bt = S.boot_delta([(up[f], dn[f], hiv[f], ep)], C.N_BOOT, C.SEED + 902) if nh and nl else np.full(2, np.nan)
    nul = S.state_shift_null([(f, excl, up, dn, hiv)])
    nul = nul[np.isfinite(nul)]
    q95 = float(np.quantile(nul, 0.95)) if len(nul) else float("nan")
    lb, ub = (float(np.nanquantile(bt, 0.05)), float(np.nanquantile(bt, 0.95))) if np.isfinite(bt).any() else (float("nan"), float("nan"))
    ok, contra = S.state_rule(delta, lb, ub, q95, float(np.quantile(nul, 0.5)) if len(nul) else float("nan"))
    run = dry_run or (last >= LATEST and nh >= 5 and nl >= 5)
    v = ("supports" if ok else "contradicts" if contra else "inconclusive") if run else "inconclusive"
    return {"id": "MEC-CRYEQ-UPSTATE-L", "as_of": now, "dry_run": dry_run, "window": [lo, hi], "last_row": last, "run": run, "verdict": v,
            "n_high": nh, "n_low": nl, "Delta": delta, "lb90": lb, "ub90": ub, "null_q95": q95}


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    dry = "--dry-run" in sys.argv
    r = read_state(dry_run=dry) if a and a[0] == "MEC-CRYEQ-UPSTATE-L" else read_x(a[0].removesuffix("-L"), dry_run=dry)
    print(json.dumps(C.jsonable(r), indent=1)[:4000])
