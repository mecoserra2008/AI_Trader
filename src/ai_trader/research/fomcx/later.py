"""REP-D2FOMC-ES-L (IP-1 later read of REP-D2FOMC-ES; frozen at the premise commit).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.fomcx.later [--dry-run]

Read on or after 2027-07-06 00:00 UTC: the 2027 H1 scheduled FOMC statements (events.parquet: 2027-01-27, 03-17, 04-28, 06-09),
ES_F / NQ_F 1h from data/raw/ext as appended by a user-approved refresh (yfinance keeps 730 days of 1h; nothing is downloaded
here). Same statistic as REP-D2FOMC-ES's primary: the 'primary' QA variant (TFSESSX's removals except the blanket expiry-week rule)
re-implemented with TFLONG's 2000-2027 NYSE calendar (tfsessx's calendar ends 2026), partial bars dropped against the manifest's
fetch time, S = (r14^2 + r15^2) / scale^2 (trailing 5-day cash-bar RMS), the 8 previous same-weekday usable days with no calendar event, RR ratio of sums; the registered
calibrated rule (D-FOMCX-P's PS-1(d) amendment): thresholds from this segment's own design null (20,000 pseudo-event draws from
the baselines, seeds common.SEED + 901 / 902): supports iff RR >= 1.5 and RR > q95 of the null at RR 1.2; contradicts iff RR <
q05 of the null at RR 1.5; inconclusive otherwise or with fewer than 3 usable events (bootstrap bounds, B 10,000, seed
common.SEED + 900, reported); run false when the ext files hold no ES / NQ bar on or after 2027-06-25.
Refuses before the read date unless dry_run (the dry run evaluates the 2026 HO segment, never a 2027 value).
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C


def _fetched_ms(name: str) -> int:
    m = json.loads((C.EXT / "manifest.json").read_text(encoding="utf-8"))
    key = {"ES_F": "ES=F|1h", "NQ_F": "NQ=F|1h"}[name]
    return int(datetime.fromisoformat(m[key]["fetched"]).timestamp() * 1000)


def fut_days_later(name: str) -> dict[str, tuple[float, float, float]]:
    """The 'primary' QA variant with the 2000-2027 NYSE calendar: {ET date: (r14, r15)}."""
    from ai_trader.research.tflong import common as LC
    from ai_trader.research.tfsessx import common as TC
    from ai_trader.research.tfsessx.data import DEFECT_GAP

    p = C.check_read(C.EXT / f"{name}_1h.parquet")
    d = pl.read_parquet(p).select(pl.col("ts").dt.epoch("ms").alias("t"), pl.col("open").cast(pl.Float64), pl.col("close").cast(pl.Float64))
    d = d.sort("t").unique("t", keep="last").sort("t").filter(pl.col("t") + C.H1 <= _fetched_ms(name))
    t = d["t"].to_numpy().astype(np.int64)
    o, c = d["open"].to_numpy(), d["close"].to_numpy()
    hr, mi, _, ds = TC.ny_parts(t)
    td = TC.trade_date(t).astype(str)
    gap_prev = np.r_[np.inf, np.diff(t)]
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.r_[np.nan, np.log(o[1:] / c[:-1])]
        r = np.log(c / o)
    defect = (gap_prev == C.H1) & (np.abs(g) > DEFECT_GAP)
    bad_dates = set(td[defect])
    remove = (hr == 17) | (mi != 0) | np.array([(x in bad_dates) or (x in LC.EARLY) for x in td])
    from . import data as DA

    return DA.day_table(hr, mi, ds, r, ~remove, LC.nyse_day)


def read(as_of: str | None = None, dry_run: bool = False) -> dict:
    from . import design as DE
    from . import stats as ST

    REPS_CAL = 20_000

    now = as_of or datetime.now(UTC).strftime("%Y-%m-%d")
    if not dry_run and now < C.LATER_READ:
        raise SystemExit(f"REP-D2FOMC-ES-L refuses before {C.LATER_READ} (today {now})")
    seg = {"L": C.LATER_SEG} if not dry_run else {"L": C.ES_SEG["HO"]}
    cache = {(n, "primary"): fut_days_later(n) for n in C.FUT}
    last = max(max(v) for v in (cache[(n, "primary")] for n in C.FUT) if v)
    pp = DE.es_pairs("primary", seg_bounds=seg, days_cache=cache)["pairs"]
    r = ST.ratio_rule(pp, C.RR_H0, C.RR_H1, C.N_BOOT, C.SEED + 900, with_glm=False)
    # the registered calibrated rule: thresholds from this segment's own design null (baselines only)
    thr = ST.thresholds(ST.pseudo_ratio(pp, C.RR_H0, REPS_CAL, C.SEED + 901), ST.pseudo_ratio(pp, C.RR_H1, REPS_CAL, C.SEED + 902))
    ok_pass, ok_fail = ST.cal_flags(r["rr"], thr, C.RR_H1)
    run = dry_run or last >= "2027-06-25"
    if not run or r["events"] < 3:
        v = "inconclusive"
    else:
        v = "supports" if ok_pass else ("contradicts" if ok_fail else "inconclusive")
    return {"as_of": now, "dry_run": dry_run, "last_usable_day": last, "run": run, "verdict": v, "rule": r, "thr": thr,
            "pass": ok_pass, "fail": ok_fail}


if __name__ == "__main__":
    print(json.dumps(C.jsonable(read(dry_run="--dry-run" in sys.argv)), indent=1)[:4000])
