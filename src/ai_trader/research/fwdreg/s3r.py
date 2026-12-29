"""H-FWDREG-S3R: calm-cell shocks reverse over the next 24 h (forward read of the H-S3 lead, block FWDREG).

Event definition, cell assignment and clustering are UNTESTED-1's H-S3 run (untested1.events.h_s3), reproduced here:
the 23-symbol 1h universe of research/vector_study.py, research.frame.market_frame(sym, '1h', as_of, flow=True) on each
symbol's full history, regimes.label(frame, 1.0), evaluate.shock_events(frame, 4.0, 24), outcome sz = fwd_z_24 from
evaluate.forward_paths x the shock sign; low side = cells R1/R4/R7 at the shock bar; events averaged per event_ts (one
cluster per shock hour), Newey-West t with the automatic lag floor(4 (n/100)^(2/9)), Student t(n - 1).

Forward sample: shock bars with event_ts >= 2026-12-30 00:00 UTC (after the registration commit), the FIRST 80 low-side
clusters in time whose every event has a complete 24-bar window. One read when the 80th cluster is complete; before
that read() refuses and status() returns counts only. Registered direction: mean < 0 (reversal).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.fwdreg.s3r status
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.fwdreg.s3r read      # refuses until due
"""

from __future__ import annotations

import sys
from datetime import UTC, date, datetime

import numpy as np
import polars as pl

from ai_trader.research.fwdreg import common as C

HID = "H-FWDREG-S3R"
UNIVERSE = (
    "BTCUSDT ETHUSDT SOLUSDT XRPUSDT DOGEUSDT ADAUSDT LINKUSDT LTCUSDT BCHUSDT AVAXUSDT DOTUSDT BNBUSDT "
    "TRXUSDT NEARUSDT ATOMUSDT ETCUSDT FILUSDT UNIUSDT AAVEUSDT XLMUSDT SUIUSDT ENAUSDT HYPEUSDT"
).split()
LOW = {"R1", "R4", "R7"}
HIGH = {"R2", "R3", "R5", "R6", "R8", "R9"}
Z_THRESH, DECLUSTER, H = 4.0, 24, 24

# Settings the event and cell definitions read through config/settings.yaml, as they stood at registration.
FROZEN_SETTINGS = {
    "regimes": {"confirm_bars": 3, "v0": {"direction_threshold": 0.5, "direction_horizons_hours": [24, 72, 240],
                                          "vol_window_hours": 4320, "vol_low_quantile": 0.33, "vol_high_quantile": 0.67}},
    "research": {"burn_in_days": 14, "burn_in_days_new": 30, "burn_in_new_listing_year": 2023},
}

# Published H-S3 numbers (research/reports/untested1_2026-12-29.md; data/research/untested1/events_results.json).
REPRO_FROM = datetime(2026, 11, 8, tzinfo=UTC)
PUBLISHED = {"low_mean": -0.3390168642314228, "low_t": -2.150431897152339, "low_n_events": 76, "low_n_clusters": 20,
             "high_mean": -0.0789648023865275, "high_t": -0.713827335496717, "high_n_events": 138, "high_n_clusters": 28}


def check_settings() -> None:
    from ai_trader.core.config import load

    s = load().settings
    got = {"regimes": {"confirm_bars": s["regimes"]["confirm_bars"], "v0": dict(s["regimes"]["v0"])},
           "research": {k: s["research"][k] for k in FROZEN_SETTINGS["research"]}}
    if got != FROZEN_SETTINGS:
        C.refuse(HID, f"settings changed since registration: {got} != {FROZEN_SETTINGS}")


def events(as_of: datetime, start: datetime) -> pl.DataFrame:
    """Per shock event with event_ts >= start and a finite outcome: symbol, event_ts, cell, sz (as untested1.events.h_s3)."""
    from ai_trader.research import evaluate as ev
    from ai_trader.research.frame import market_frame
    from ai_trader.research.regimes import label

    rows = []
    for sym in UNIVERSE:
        f = market_frame(sym, "1h", as_of, flow=True)
        if f.height < 500:
            continue
        f = label(f, 1.0)
        evs = ev.shock_events(f, Z_THRESH, DECLUSTER)
        if evs.height == 0:
            continue
        fp = ev.forward_paths(f, [H]).with_columns(f["cell"].alias("cell"))
        sub = fp[evs["i"].to_list()].with_columns(evs["shock_sign"].alias("sign"), pl.lit(sym).alias("symbol"))
        rows.append(sub.filter(pl.col("event_ts") >= start))
    if not rows:
        return pl.DataFrame(schema={"symbol": pl.Utf8, "event_ts": pl.Datetime("us", "UTC"), "cell": pl.Utf8, "sz": pl.Float64})
    p = pl.concat(rows).with_columns((pl.col(f"fwd_z_{H}") * pl.col("sign")).alias("sz"))
    return p.filter(pl.col("sz").is_not_null() & pl.col("sz").is_not_nan()).select("symbol", "event_ts", "cell", "sz").sort("event_ts", "symbol")


def cluster(df: pl.DataFrame, col: str = "sz") -> dict:
    """Events averaged per event_ts; NW t over the time-ordered cluster means (as untested1.events.cluster)."""
    ok = df.filter(pl.col(col).is_not_null() & pl.col(col).is_not_nan())
    g = ok.group_by("event_ts").agg(pl.col(col).mean()).sort("event_ts")
    t = C.nw_t(g[col].to_numpy(), int(np.floor(4 * (max(g.height, 1) / 100) ** (2 / 9))))
    t["n_events"] = ok.height
    t["n_clusters"] = g.height
    t["lag"] = int(np.floor(4 * (max(g.height, 1) / 100) ** (2 / 9)))
    return t


def first_clusters(low: pl.DataFrame, n: int) -> pl.DataFrame:
    hours = low["event_ts"].unique().sort()[:n]
    return low.filter(pl.col("event_ts").is_in(hours.implode()))


def status(as_of: datetime | None = None) -> dict:
    """Counts only (no outcome statistic): low-side clusters and events since S3R_FROM with a complete window."""
    as_of = as_of or datetime.now(UTC)
    e = events(as_of, C.S3R_FROM)
    low = e.filter(pl.col("cell").is_in(list(LOW)))
    return {"id": HID, "as_of": as_of, "low_clusters": int(low["event_ts"].n_unique()), "need": C.N_S3R_CLUSTERS,
            "low_events": low.height, "normal_high_events": int(e.filter(pl.col("cell").is_in(list(HIGH))).height)}


def reproduce() -> dict:
    """H-S3 as published, through this module (pre-registration data; a reproduction, not a result)."""
    e = events(C.REPRO_AS_OF, REPRO_FROM)
    lo, hi = cluster(e.filter(pl.col("cell").is_in(list(LOW)))), cluster(e.filter(pl.col("cell").is_in(list(HIGH))))
    got = {"low_mean": lo["mean"], "low_t": lo["t"], "low_n_events": lo["n_events"], "low_n_clusters": lo["n_clusters"],
           "high_mean": hi["mean"], "high_t": hi["t"], "high_n_events": hi["n_events"], "high_n_clusters": hi["n_clusters"]}
    return {"got": got, "want": PUBLISHED, "max_abs_diff": max(abs(got[k] - PUBLISHED[k]) for k in PUBLISHED)}


def read(as_of: datetime | None = None, today: date | None = None) -> dict:
    """The one read. Refuses until 80 low-side clusters exist (or the backstop rule applies)."""
    today = C.today_utc(today)
    as_of = as_of or datetime.now(UTC)
    check_settings()
    e = events(as_of, C.S3R_FROM)
    low = e.filter(pl.col("cell").is_in(list(LOW)))
    n = C.count_gate(HID, int(low["event_ts"].n_unique()), C.N_S3R_CLUSTERS, today)
    rep = reproduce()
    C.check_repro(HID, rep["got"], PUBLISHED, 1e-6)
    sel = first_clusters(low, n)
    r = cluster(sel)
    last = sel["event_ts"].max()
    nh = e.filter(pl.col("cell").is_in(list(HIGH)) & (pl.col("event_ts") <= last))
    return {"id": HID, "segment": "clean_holdout", "verdict": C.seg_verdict(r["mean"], r["p_lt"], r["p_gt"], sign=-1),
            "low": r, "first": sel["event_ts"].min(), "last": last, "n_used": n, "backstop_read": n < C.N_S3R_CLUSTERS,
            "info_normal_high_same_span": cluster(nh), "reproduction": rep, "as_of": as_of}


if __name__ == "__main__":
    import json

    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    out = {"status": status, "read": read, "reproduce": reproduce}[cmd]()
    print(json.dumps(C.jsonable(out), indent=1, default=str))
