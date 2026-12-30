"""MNT-WICKFADE-BTC-L: the IP-1 later read (registered only if the premise's holdout power at +5 bp is below 0.5).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.edge18.later

MNT-WICKFADE-BTC's design and statistic (fade.design / pnl_bp / era_test, frozen at the premise commit) on origins o in
[2026-10-01, 2027-07-01) whose 24 h + 30 min window ends before 2027-07-01: lake Bybit BTCUSDT last-price 5m bars as on disk
at the read (Lake.read_asof at the read time, one year at a time), the house sigma_1h through redata.wick.sigma_1h, the tick
from the premise's dated table (its last row carried forward), maker 2.0 / taker 5.5 bp. Refuses before 2027-07-08 00:00 UTC or without the premise all_pass. DATA-FAILED (run false) if the 5m grid
does not reach 2027-06-30 23:55 UTC or has a gap inside the window (a lake refresh is a download and the user's decision).
Rule: supports iff mean > 0 and lb90 > 0; contradicts iff ub90 < 0; else inconclusive.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from ai_trader.research.edge18 import common as C
from ai_trader.research.edge18 import fade as F


def read_l(now: datetime | None = None) -> dict:
    from ai_trader.research.redata import wick as W

    now = now or datetime.now(UTC)
    if now < C.LATER_READ:
        raise SystemExit(f"EDGE18: MNT-WICKFADE-BTC-L may not be read before {C.LATER_READ.isoformat()}")
    pr = C.gate()
    lo, hi = C.LATER
    b = F.bars_5m(as_of=now, years=(2026, 2027), start_ms=lo - 86_400_000, end_ms=hi)
    t = b["event_ts"].dt.epoch("ms").to_numpy() if b.height else np.array([], np.int64)
    if not len(t) or t.max() < hi - C.M5 or len(t) != (t.max() - t.min()) // C.M5 + 1:
        out = {"run": False, "verdict": "inconclusive", "why": "DATA-FAILED: the 5m grid does not cover the window without gaps", "rows": int(len(t))}
        C.save("res_later.json", out)
        return out
    g = W.grid(b, C.M5)
    s1 = W.sigma_1h("BTCUSDT", "bybit", now)
    org = W.origins(g, s1, C.HZ_BARS, C.EXTRA)
    keep = (org["o"] >= lo) & (org["o"] + (C.HZ_BARS + C.EXTRA) * C.M5 <= hi)
    org = {k: v[keep] for k, v in org.items()}
    table = pr["pins"]["tick_table_ms"]
    lH, lL, lC = np.log(g["H"]), np.log(g["L"]), np.log(g["Cl"])
    dt = F.tick_frac(org["o"], org["E"], table)
    u = F.fills(lH, lL, org, np.log(org["E"]), dt, C.K)
    fb = u["i"] + np.maximum(u["f"], 0).astype(np.int64)
    m = u["has_fill"]
    y = F.pnl_bp(lC, fb[m], u["lim"][m], u["side"][m], C.OUT_BAR)
    r = F.era_test(y, F.unit_day(fb[m], g))
    out = {"run": True, "window": [C.iso(lo), C.iso(hi)], "origins": int(len(org["o"])), "crossings": int(len(u["o"])), **r}
    C.save("res_later.json", out)
    return out


if __name__ == "__main__":
    read_l()
