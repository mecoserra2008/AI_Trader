"""D2FINE later read MEC-D2FOMC-5M-L (IP-1; registered before any 2027 data).

MEC-D2FOMC-5M's statistic and rule frozen at the premise commit, on the 8 scheduled FOMC meetings of 2027 (events.parquet,
release_ms in [2027-01-01, 2028-01-01)), read from the lake's flow_1m (Bybit linear BTCUSDT; d2fine.data.flow_bars: five
complete 1m rows per 5m bar) on the ET-date grid 2026-11-07 .. 2027-12-31: RV of A (+60 .. +90) and B (+90 .. +120), D2GATE's
matching, the 50 x 56-day cap (FOMC dates left out), pooled ratio of sums; the decision d2fine.stats.decide against 2,000
same-month placebo draws of the 2027 design (seed SEED + 1500; A at 1.2, B at 1.5, the same placebo days).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.d2fine.later read [--allow-changed]

Refuses before 2028-01-10 00:00 UTC, without the D2FINE premise's all_pass (RB-1), or when a pinned file changed
(--allow-changed reads anyway and records every changed pin as a deviation). Supports / contradicts / inconclusive as
MEC-D2FOMC-5M; inconclusive below 5 meetings with a pair in both windows; data-failed (run false) when flow_1m has no
BTCUSDT row on or after 2027-12-30 00:00 UTC.
"""

from __future__ import annotations

import hashlib
import sys
from datetime import UTC, datetime

import numpy as np

from . import common as C

PIN_FILES = ("src/ai_trader/research/d2fine/common.py", "src/ai_trader/research/d2fine/data.py", "src/ai_trader/research/d2fine/stats.py",
             "src/ai_trader/research/relgap/data.py", "src/ai_trader/research/relgap/placebo.py", "src/ai_trader/research/relgap/common.py",
             "src/ai_trader/research/d2gate/common.py")
PINS: dict[str, str] = {
    "src/ai_trader/research/d2fine/common.py": "6eb1b24c9cd1bec2",
    "src/ai_trader/research/d2fine/data.py": "ca44972223827742",
    "src/ai_trader/research/d2fine/stats.py": "8dc7d42557f60b33",
    "src/ai_trader/research/relgap/data.py": "81fef14dd7b517f2",
    "src/ai_trader/research/relgap/placebo.py": "84a8f33330eb4de3",
    "src/ai_trader/research/relgap/common.py": "aa20cd4a33fe7df6",
    "src/ai_trader/research/d2gate/common.py": "327d59c03a8488fb",
}


def pins() -> dict[str, str]:
    out = {}
    for rel in PIN_FILES:
        b = (C.ROOT / rel).read_bytes().replace(b"\r\n", b"\n")
        out[rel] = hashlib.sha256(b).hexdigest()[:16]
    return out


def read(allow_changed: bool = False, now: datetime | None = None) -> dict:
    from ai_trader.research.relgap import data as RDA

    from . import data as DA
    from . import premise as PR
    from . import stats as ST

    now = now or datetime.now(UTC)
    if now < datetime.fromisoformat(C.LATER_READ).replace(tzinfo=UTC):
        raise SystemExit(f"MEC-D2FOMC-5M-L reads on or after {C.LATER_READ}")
    C.gate()
    changed = {k: v for k, v in pins().items() if PINS.get(k) != v}
    if changed and not allow_changed:
        raise SystemExit(f"pins changed: {sorted(changed)} (use --allow-changed to read anyway and record the deviation)")
    t, o, c = DA.flow_bars(C.LATER_D0, C.LATER_D1, as_of=now)
    run = bool(len(t) and t[-1] >= C.ms(2027, 12, 30))
    days = DA.day_grid(C.LATER_D0, C.LATER_D1)
    P = DA.panel_from_bars([(t, o, c)], days)
    S = PR.sets()
    evd = C.event_days()
    fo = PR.fomc_rel()
    an = RDA.anchors_for(fo, evd, C.LATER_LO, C.LATER_HI)
    XA, XB = DA.col(P, "A"), DA.col(P, "B")
    mA, mB = ST.med_for(XA, days, S["fomc"]), ST.med_for(XB, days, S["fomc"])
    pmA, pmB = ST.totals(XA, P["pos"], an, mA), ST.totals(XB, P["pos"], an, mB)
    k = (pmA["D"] > 0) & (pmB["D"] > 0)
    rr_a = float(pmA["N"][k].sum() / pmA["D"][k].sum()) if k.sum() >= C.MIN_REL_LATER else None
    rr_b = float(pmB["N"][k].sum() / pmB["D"][k].sum()) if k.sum() >= C.MIN_REL_LATER else None
    pool = ST.pool_for(P, S["fomc"], S["cpi"] | S["nfp"], evd)
    sim = ST.placebo(XA, XB, P["pos"], an, pool, evd, mA, mB, (C.A_H0,), (C.B_H,), C.N_REF, C.SEED + 1500, C.MIN_REL_LATER)
    dec = ST.decide(rr_a, rr_b, sim["A"][C.A_H0], sim["B"][C.B_H])
    verdict = dec["verdict"] if (run and rr_a is not None) else "inconclusive"
    out = {"run": run, "meetings_with_pair": int(k.sum()), "decision": dec, "verdict": verdict, "changed_pins": changed,
           "meetings": [a[1] for a, kk in zip(an, k, strict=True) if kk]}
    C.save("later_read.json", out)
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "read":
        print(read(allow_changed="--allow-changed" in a))
    elif a and a[0] == "pins":
        print(pins())
