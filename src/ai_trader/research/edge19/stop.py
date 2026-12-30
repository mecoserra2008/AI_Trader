"""OVL-STOP44-WS16 construction: WS16 spec A (trend_zoo_ew) on Binance 4h bars via STOPBN's frozen stream, walked twice by the pinned
trade layer agent.trend_sleeves.walk (stop_k_ 4.0 and 4.4, fixed risk per trade, no cap), net R by agent.trend_sleeves.net_r
(peg entry, taker exit; config/risk.yaml costs read once). Trades are assigned to STOPBN's eras by entry time; closed trades only.
"""

from __future__ import annotations

import numpy as np

from . import common as C


def stream() -> dict:
    from ai_trader.research.stopbn import data as SD

    return SD.bn_stream()


def walk_arm(st: dict, k: float, costs: dict) -> dict:
    from ai_trader.agent import trend_sleeves as TS

    ent, R, sym, why = [], [], [], []
    for s in st["symbols"]:
        d = st["data"][s]
        r = TS.walk(d["close_ms"], d["close"], d["s"], d["sigma"], d["path"], stop_k_=k)
        for tr in r["trades"]:
            ent.append(int(tr["entry_ms"]))
            R.append(TS.net_r(int(tr["side"]), float(tr["entry"]), float(tr["stop"]), float(tr["exit"]), costs=costs))
            sym.append(s)
            why.append(tr["why"])
    o = np.argsort(np.asarray(ent, dtype=np.int64), kind="stable")
    return {"entry_ms": np.asarray(ent, dtype=np.int64)[o], "R": np.asarray(R, float)[o], "sym": np.asarray(sym, dtype=object)[o],
            "why": np.asarray(why, dtype=object)[o]}


def seg_matrix(a0: dict, a1: dict, seg: str, L: int) -> np.ndarray:
    from ai_trader.research.stopbn import common as SC

    lo, hi = SC.ERAS[seg]
    m0 = (a0["entry_ms"] >= lo) & (a0["entry_ms"] < hi)
    m1 = (a1["entry_ms"] >= lo) & (a1["entry_ms"] < hi)
    P = C.paired_day_sums(C.day_index(a0["entry_ms"][m0]), a0["R"][m0], C.day_index(a1["entry_ms"][m1]), a1["R"][m1])
    return C.block_sums(P, C.block_ids(P["day"], L, lo // C.DAY))


def seg_counts(a: dict) -> dict:
    from ai_trader.research.stopbn import common as SC

    out = {}
    for s in C.S_SEGS:
        lo, hi = SC.ERAS[s]
        m = (a["entry_ms"] >= lo) & (a["entry_ms"] < hi)
        out[s] = {"trades": int(m.sum()), "entry_days": int(len(np.unique(C.day_index(a["entry_ms"][m])))), "symbols": int(len(set(a["sym"][m].tolist())))}
    return out
