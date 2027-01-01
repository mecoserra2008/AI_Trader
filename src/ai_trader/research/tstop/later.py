"""TSTOP IP-1 later reads (frozen at the premise commit; refuse before 2027-07-13 00:00 UTC).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.tstop.later truth | by

Both read entries 2027-01-04 .. Monday 2027-06-28 00:00 UTC, follow exits on bars opening before 2027-07-13 00:00 UTC,
apply core.cell_sample's censoring rule (open at the data end, elapsed > 72 h, mark-to-market net R > 0 -> a winner held
> 72 h) and the registered rule with thresholds computed at the read by the premise's frozen design null
(core.world_null on the 2027 cell's own entry days and hold ranks; worlds 30 / 90 days, 500 worlds, 500 draws; hi = max
q95, lo = min q05 at a true 0.5): supports iff share(hold > 72 h) > hi, contradicts iff share < lo, else inconclusive.

MEC-TSTOP-TRUTH-L  read_truth(): spec A on universe L from the LAKE's Bybit 1h bars (the desk's own venue; passive feed),
    killmon.stopcap.load_stream_per_symbol with GATEAUD's AS_OF set to 2027-07-13 00:00 UTC for the read only, walked with
    the constant stop 4.0 from each symbol's first close (core.walk_symbol). A venue change from the primary's Binance bars
    (disclosed in the registration). DATA-FAILED (inconclusive) when BTCUSDT has no lake 1h bar opening on or after
    2027-07-12 or fewer than 60 winners exist.
MEC-TSTOP-TRUTH-BY-L  read_by(): CAPTRUE's 595-coin list, casclong/by1h files as on disk at the read (captrue.data with its
    AS_OF / BY_END set to 2027-07-13 for the read only; a by1h refresh through 2027-07-12 is a download and the user's
    decision), stream stop 3.96 from 2024-07-01. DATA-FAILED (inconclusive) when fewer than 100 coins have a bar opening on
    or after 2027-07-12 or fewer than 300 winners exist.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

from . import common as C
from . import core as K

L_START, L_END = C.ms(2027, 1, 4), C.ms(2027, 6, 28)
L_DATA_END = C.ms(2027, 7, 13)
L_AS_OF = datetime(2027, 7, 13, tzinfo=UTC)
READ_DATE = datetime(2027, 7, 13, tzinfo=UTC)
FRESH_MS = C.ms(2027, 7, 12)


def _refuse() -> None:
    from ai_trader.core.time import now

    if now() < READ_DATE:
        raise SystemExit(f"TSTOP later read refuses before {READ_DATE:%Y-%m-%d}")


def rule(closed: list[dict], opened: list[dict], seed: int) -> dict:
    s = K.cell_sample(closed, opened, L_START, L_END)
    hold, ent = s["hold_h"], s["entry_ms"]
    if len(hold) == 0:
        return {"n": 0, "share_gt72": None, "pass": False, "contra": False}
    nul = {w: K.world_null(ent, hold, p_true=C.P0, world_days=w, block_days=(1,), n_world=500, n_boot=500, seed=seed + w) for w in (30, 90)}
    thr = {"hi": max(v["share_q95"] for v in nul.values()), "lo": min(v["share_q05"] for v in nul.values())}
    share = float((hold > C.TS_H).mean())
    return {"n": int(len(hold)), "open_added": s["n_open_added"], "share_gt72": share, **thr, **K.thr_verdict(share, thr)}


def read_truth() -> dict:
    from ai_trader.research.gateaud import common as G
    from ai_trader.research.killmon import stopcap as KS

    _refuse()
    G.AS_OF = L_AS_OF
    sy = KS.load_stream_per_symbol()
    closed, opened = [], []
    for s in sy["symbols"]:
        d = sy["data"][s]
        tr, op = K.walk_symbol(s, d, C.BN_K, 0, L_DATA_END + 10 * C.DAY)
        closed += [K.enrich(t, d) for t in tr]
        if op is not None:
            opened.append(K.enrich_open(op, d))
    btc = sy["data"].get("BTCUSDT")
    fresh = bool(btc is not None and int(btc["path"]["ts"][-1]) >= FRESH_MS)
    r = rule(closed, opened, C.SEED + 901)
    failed = (not fresh) or r["n"] < 60
    verdict = "inconclusive" if failed else ("supports" if r["pass"] else "contradicts" if r["contra"] else "inconclusive")
    return {"id": "MEC-TSTOP-TRUTH-L", "fresh": fresh, "data_failed": failed, **r, "verdict": verdict}


def read_by() -> dict:
    from ai_trader.research.captrue import common as CC

    from . import data as D

    _refuse()
    CC.AS_OF, CC.BY_END = L_AS_OF, L_DATA_END
    old_end = C.BY_END
    C.BY_END = L_DATA_END
    try:
        closed, opened, info = D.by_trades(D.by_universe(), tag="later by")
    finally:
        C.BY_END = old_end
    n_fresh = sum(1 for v in info["coins"].values() if (v.get("last_ms") or 0) >= FRESH_MS)
    r = rule(closed, opened, C.SEED + 902)
    failed = n_fresh < 100 or r["n"] < 300
    verdict = "inconclusive" if failed else ("supports" if r["pass"] else "contradicts" if r["contra"] else "inconclusive")
    return {"id": "MEC-TSTOP-TRUTH-BY-L", "fresh_coins": n_fresh, "data_failed": failed, **r, "verdict": verdict}


if __name__ == "__main__":
    fn = {"truth": read_truth, "by": read_by}[sys.argv[1]]
    C.save(f"later_{sys.argv[1]}.json", fn())
