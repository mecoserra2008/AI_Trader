"""EDGE20 IP-1 later reads (frozen at the premise commit; registered before any 2027 data; read once on or after the stated date).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.edge20.later tstop | cluscap

tstop    OVL-TSTOP72-WS16-L: spec A on the lake's Bybit universe-L bars (edge19.later.bybit_stream: frames as of 2027-09-07 00:00
         UTC, the 4h stop sigma forced to robust_bc, 1h paths from 2026-06-01), walked by tstop.core.walk_symbol at k 4.0 from
         2026-09-01; closed trades entered in [2027-01-04, 2027-06-28); per trade d = R(72 h time stop) - R(signal exit)
         (book.time_stop_r); D, t over 30-day blocks from 2027-01-04 (common.t_stat); pass iff D > 0 and t > the premise's HO
         design-null hi, contra iff D < 0 and t < lo (premise_a.json null.HO.design_t). Refuses before 2027-09-14. Inconclusive
         (data-failed) when fewer than 60 closed trades exist or BTCUSDT has no 1h bar opening on or after 2027-09-06.
cluscap  OVL-CLUSCAP-WS16-L: the same stream and trades (closed and open) entered from 2027-01-04, the 3-slot books with the sector
         labels (config/sectors.yaml as committed on the last origin/main commit before 2027-01-01, clusx.later._raw_labels_at ->
         effective rule: not other / gold / btc) and with monthly clusters cut to the labels' within-pair count on the lake's
         Bybit 1h (deskaud2.sect.load_panel over the labelled coins + universe L; clusx.frozen._part_rows' 'lab' partition at the
         month starts 2027-01-01 .. 2027-06-01, trailing 720 h), btc_beta from the same rows; D = S_clus - S_lab over entries in
         [2027-01-04, 2027-06-28), t over every 30-day block; pass iff D > 0 and t > the premise's HO hi, contra iff D < 0 and
         t < lo (premise_b.json design_t.HO). Refuses before 2027-09-14. Inconclusive (data-failed) when fewer than 4 origins have a
         'lab' partition or fewer than 40 candidates exist.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np

from . import book as B
from . import common as C

READ_ON = datetime(2027, 9, 14, tzinfo=UTC)
AS_OF = datetime(2027, 9, 7, tzinfo=UTC)
WIN = (C.ms(2027, 1, 4), C.ms(2027, 6, 28))
WALK_START = C.ms(2026, 9, 1)
ORIGINS = [C.ms(2027, m, 1) for m in range(1, 7)]
PINS = ("ai_trader.research.edge20.common", "ai_trader.research.edge20.book", "ai_trader.research.edge20.later", "ai_trader.research.edge19.later",
        "ai_trader.research.tstop.core", "ai_trader.research.clusx.frozen", "ai_trader.agent.trend_sleeves")


def pins() -> dict:
    import importlib
    import inspect

    return {m: C.sha_file(inspect.getsourcefile(importlib.import_module(m))) for m in PINS}


def _stream_trades():
    from ai_trader.research.edge19.later import bybit_stream
    from ai_trader.research.tstop import core as TK

    st = bybit_stream(AS_OF)
    closed, opened = [], []
    for s in st["symbols"]:
        tr, op = TK.walk_symbol(s, st["data"][s], C.K, WALK_START, int(AS_OF.timestamp() * 1000))
        closed += [dict(t) for t in tr]
        if op is not None:
            opened.append({**op, "exit_ms": None, "why": "open", "net_r": None})
    return st, closed, opened


def _verdict(cell: dict) -> str:
    return "supports" if cell.get("pass") else ("contradicts" if cell.get("contra") else "inconclusive")


def read_tstop(now: datetime | None = None, record: bool = False) -> dict:
    now = now or datetime.now(UTC)
    if now < READ_ON:
        raise SystemExit(f"OVL-TSTOP72-WS16-L reads on or after {READ_ON:%Y-%m-%d}")
    pr = C.gate()
    thr = C.load("premise_a.json")["null"]["HO"]["design_t"]
    st, closed, _ = _stream_trades()
    tt = [t for t in closed if WIN[0] <= t["entry_ms"] < WIN[1]]
    btc_ok = st["last_1h"].get("BTCUSDT", 0) >= C.ms(2027, 9, 6)
    ok = bool(len(tt) >= 60 and btc_ok)
    cell: dict = {"pass": False, "contra": False, "n": len(tt)}
    if ok:
        d = np.asarray([B.time_stop_r(t, st["data"][t["symbol"]]["path"], C.TS_H)[0] - float(t["net_r"]) for t in tt])
        blk = C.block_ids(np.asarray([t["entry_ms"] for t in tt], np.int64), WIN[0])
        u, inv = np.unique(blk, return_inverse=True)
        D, t = C.t_stat(np.bincount(inv, weights=d), np.bincount(inv).astype(float))
        cell = {"D": float(D[0]), "t": float(t[0]), "hi": thr["hi"], "lo": thr["lo"], "n": len(tt), "blocks": int(len(u)),
                "pass": bool(D[0] > 0 and t[0] > thr["hi"]), "contra": bool(D[0] < 0 and t[0] < thr["lo"])}
    out = {"id": "OVL-TSTOP72-WS16-L", "data_ok": ok, "cell": cell, "verdict": _verdict(cell), "pins": pins(), "premise_all_pass": pr["all_pass"]}
    if record:
        C.record("OVL-TSTOP72-WS16-L", "clean_holdout", out["verdict"], {**cell, "data_ok": ok}, note="EDGE20 later read (edge20.later.read_tstop)")
    return out


def lake_rows(symbols: list[str], labels: dict[str, str]) -> list[dict]:
    """Monthly 'lab' partitions and btc_beta lists on the lake's Bybit 1h, in clusx.frozen's row layout."""
    from ai_trader.research.clusx import frozen as FZ
    from ai_trader.research.deskaud2 import sect as DS

    coins = {s: labels.get(s, "none") for s in set(labels) | set(symbols) if s != "BTCUSDT"}
    P = DS.load_panel(sectors={s: (v if v != "none" else "zz_unlabelled") for s, v in coins.items()}, as_of=AS_OF, end_ms=C.ms(2027, 7, 1, 1))
    syms = list(P["symbols"])
    if "first" not in P:
        fin = np.isfinite(P["R"])
        P["first"] = np.where(fin.any(0), fin.argmax(0), len(P["ts"]))
    P["sectors"] = np.array(["btc"] + [labels.get(s, "none") for s in syms[1:]], dtype=object)
    labm = np.array([False] + [s in labels for s in syms[1:]])
    allm = np.ones(len(syms), bool)
    return FZ._part_rows(P, ORIGINS, {"lab": (labm, "lab"), "all": (allm, "budget")})


def read_cluscap(now: datetime | None = None, record: bool = False) -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.clusx.later import _raw_labels_at
    from ai_trader.research.redata import common as RC

    now = now or datetime.now(UTC)
    if now < READ_ON:
        raise SystemExit(f"OVL-CLUSCAP-WS16-L reads on or after {READ_ON:%Y-%m-%d}")
    pr = C.gate()
    thr = C.load("premise_b.json")["design_t"]["HO"]
    st, closed, opened = _stream_trades()
    raw = _raw_labels_at()
    labels = {s: v for s, v in raw.items() if v and v not in RC.EXCLUDED_SECTORS and s not in RC.EXCLUDED_SYMBOLS and s != "BTCUSDT"}
    rows = lake_rows(st["symbols"], labels)
    n_lab = sum(1 for r in rows if (r["parts"].get("lab") or {}).get("members"))
    K = B.Classes(st["symbols"], labels, rows=rows)
    cd = B.candidates(closed, opened, list(TS.UNIVERSE_L), start_ms=max(WIN[0], int(K.origin_ms[0])) if len(K.origin_ms) else WIN[0])
    ok = bool(n_lab >= 4 and len(cd["sym"]) >= 40)
    cell: dict = {"pass": False, "contra": False, "origins_with_lab": n_lab, "candidates": len(cd["sym"])}
    if ok:
        oidx = K.origin_index(cd["entry_ms"])
        a0 = B.run_book(cd, oidx, K.table("sector"))["admitted"]
        a1 = B.run_book(cd, oidx, K.table(C.PART))["admitted"]
        m = (cd["entry_ms"] >= WIN[0]) & (cd["entry_ms"] < WIN[1]) & np.isfinite(cd["R"])
        nb = int(np.ceil((WIN[1] - WIN[0]) / C.DAY / C.BLOCK_D))
        b = C.block_ids(cd["entry_ms"], WIN[0])
        d = np.zeros(nb)
        np.add.at(d, b[m & a1], cd["R"][m & a1])
        np.add.at(d, b[m & a0], -cd["R"][m & a0])
        w = np.full(nb, float(C.BLOCK_D))
        w[-1] = (WIN[1] - WIN[0]) / C.DAY - C.BLOCK_D * (nb - 1)
        D, t = C.t_stat(d, w)
        cell = {**cell, "D": float(D[0]), "t": float(t[0]), "hi": thr["hi"], "lo": thr["lo"], "n_lab": int((m & a0).sum()), "n_clus": int((m & a1).sum()),
                "pass": bool(D[0] > 0 and t[0] > thr["hi"]), "contra": bool(D[0] < 0 and t[0] < thr["lo"])}
    out = {"id": "OVL-CLUSCAP-WS16-L", "data_ok": ok, "cell": cell, "verdict": _verdict(cell), "pins": pins(), "premise_all_pass": pr["all_pass"]}
    if record:
        C.record("OVL-CLUSCAP-WS16-L", "clean_holdout", out["verdict"], {**cell, "data_ok": ok}, note="EDGE20 later read (edge20.later.read_cluscap)")
    return out


if __name__ == "__main__":
    for part in sys.argv[1:]:
        print({"tstop": read_tstop, "cluscap": read_cluscap}[part]())
