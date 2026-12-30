"""CAPTRUE IP-1 later reads (frozen at the premise commit; refuse before their read dates).

MEC-STOPTRUTH-BYNEW-L  read_truth(): the premise's Bybit-only coin list (premise_b.json 'new'), casclong/by1h files as on disk
    at the read (a by1h refresh through 2027-07-05 is a download and the user's decision), frames as of 2027-07-06 00:00 UTC,
    bars opening before 2027-07-06; the same stream (stop_k(4.0)) from 2024-07-01 with entries 2027-01-04 .. 2027-06-28 kept;
    core.truth_boot (B 2,000, seed SEED + 901) and core.truth_verdict: supports iff the 90 % interval lies inside [3.8, 4.8],
    contradicts iff it lies outside; DATA-FAILED (inconclusive) when fewer than 100 coins have a bar opening on or after
    2027-07-05 or fewer than 300 winners exist.
OSA-STOPCAP-SHADOW-L  read_shadow(): Bybit universe L from the lake as of 2027-07-06 (killmon.stopcap.load_stream_per_symbol with
    GATEAUD's AS_OF set to that instant for the read only); the IS replay (from 2022-01-01) continued to Monday 2027-06-28,
    marked and targeted from 2027-01-04 (as the HO segment); as-coded path, target and shadow path as run._shadow_seg; core.contest (B 2,000, seed SEED + 902): supports iff q95(d1) < 0 and
    q95(d2) < 0, contradicts iff q05(d2) > 0; DATA-FAILED (inconclusive) when BTCUSDT has no lake 1h bar opening on or after
    2027-07-05 or the target has fewer than 30 winners.
"""

from __future__ import annotations

from datetime import UTC, datetime

from . import common as C

L_START, L_END = C.ms(2027, 1, 4), C.ms(2027, 6, 28)
L_AS_OF = datetime(2027, 7, 6, tzinfo=UTC)
READ_DATE = datetime(2027, 7, 13, tzinfo=UTC)


def _refuse():
    from ai_trader.core.time import now

    if now() < READ_DATE:
        raise SystemExit(f"CAPTRUE later read refuses before {READ_DATE:%Y-%m-%d}")


def read_truth() -> dict:
    import numpy as np
    import polars as pl

    from . import core as K
    from . import data as D

    _refuse()
    new = C.load("premise_b.json")["new"]
    C.AS_OF, C.BY_END = L_AS_OF, C.ms(2027, 7, 6)
    tr, info = D.coins_panel(new, with_mae=True, tag="later truth")
    fresh = sum(1 for i in info.values() if (i.get("last_ms") or 0) >= C.ms(2027, 7, 5))
    t = tr.filter((pl.col("entry_ms") >= L_START) & (pl.col("entry_ms") < L_END) & pl.col("net_r6").is_not_null() & (pl.col("net_r6") > 0)) if tr.height else tr
    b = K.truth_boot(t["mae6"].to_numpy().astype(float), t["entry_ms"].to_numpy().astype(np.int64), seed=C.SEED + 901) if t.height else {"n": 0, "q05": None}
    failed = fresh < 100 or b["n"] < 300
    v = K.truth_verdict(b)
    verdict = "inconclusive" if failed else ("supports" if v["pass"] else "contradicts" if v["contra"] else "inconclusive")
    return {"id": "MEC-STOPTRUTH-BYNEW-L", "fresh_coins": fresh, "data_failed": failed, **b, **v, "verdict": verdict}


def read_shadow() -> dict:
    from ai_trader.research.gateaud import common as G
    from ai_trader.research.killmon import stopcap as KS

    from . import run as R

    _refuse()
    G.AS_OF = L_AS_OF
    sy = KS.load_stream_per_symbol()
    btc = sy["data"].get("BTCUSDT")
    fresh = bool(btc is not None and int(btc["path"]["ts"][-1]) >= C.ms(2027, 7, 5))
    cell = R._shadow_seg(sy, "byL:L", C.BYL_SEGS["IS"][0], L_END, 892, L_START)
    p = cell["primary"]
    p.pop("_d1", None)
    p.pop("_d2", None)
    failed = (not fresh) or (cell["T_n"] or 0) < 30
    verdict = "inconclusive" if failed else ("supports" if p["pass"] else "contradicts" if p["contra"] else "inconclusive")
    return {"id": "OSA-STOPCAP-SHADOW-L", "fresh": fresh, "data_failed": failed, "cell": cell, "verdict": verdict}
