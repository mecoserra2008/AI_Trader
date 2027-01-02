"""LEADS IP-1 later read (frozen at the premise commit; registered before any 2027 data of the window; read once on or after
2027-09-14): MEC-CASC2-BN-L on 2027 H1 states [2027-01-04, 2027-06-28). MEC-DRVHEDGE-BY's holdout power (0.74 at -0.20 hR72) is above
0.5, so IP-1 adds no later read for it (a Bybit-only read would in any case need a by1h refresh, the user's decision).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.leads.later

MEC-CASC2-BN-L  edge19.later.bybit_stream(2027-09-07) (the lake's Bybit universe-L 1h bars, frozen) walked by tstop.core.walk_symbol at
    k 4.0 from 2026-09-01 (sideh.later's construction); pairs / states / classes as the premise (edge20.book.Classes('lab') on CLUSX's
    frozen bn1h rows: the origin in force is 2027-01-01, the last frozen origin); R72 on the stream's own 1h paths; c in the window;
    D = mean R72 (cascade) - mean R72 (one-stop); CR1 over 30-day blocks from 2027-01-04; lines = widest over the premise's families
    (persistent / renamed / monthly placebo partitions, day-shifted labels, whole-block bootstrap both skews; 1,000 each; random-walk
    worlds 500) recomputed on the window; supports iff D < 0 and t < lo; contradicts iff t > hi. Data-failed if BTCUSDT has no 1h bar
    opening on or after 2027-09-06 or fewer than 30 cascade or 30 one-stop states. Refuses before 2027-09-14.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from . import common as C

READ_ON = datetime(2027, 9, 14, tzinfo=UTC)
AS_OF = datetime(2027, 9, 7, tzinfo=UTC)
AS_OF_MS = C.ms(2027, 9, 7)
WIN = (C.ms(2027, 1, 4), C.ms(2027, 6, 28))
WALK_START = C.ms(2026, 9, 1)
FRESH = C.ms(2027, 9, 6)


def _refuse(now: datetime | None) -> None:
    if (now or datetime.now(UTC)) < READ_ON:
        raise SystemExit(f"LEADS later: refuses before {READ_ON.date()}")


def _cell(blk: np.ndarray, lab: np.ndarray, y: np.ndarray, a: int, b: int) -> tuple[float, float, float]:
    bb, G = C.compress(blk)
    return tuple(float(x[0]) for x in C.cstat(C.blocks_cb(bb, lab, y, G, a, b)))


def _verdict(D: float, t: float, thr: dict) -> str:
    return "supports" if (D < 0 and t < thr["lo"]) else ("contradicts" if t > thr["hi"] else "inconclusive")


def _bn_stream():
    from ai_trader.research.edge19.later import bybit_stream
    from ai_trader.research.tstop import core as TK

    st = bybit_stream(AS_OF)
    trades = []
    for s in st["symbols"]:
        tr, op = TK.walk_symbol(s, st["data"][s], C.E20.K, WALK_START, AS_OF_MS)
        trades += [dict(x) for x in tr]
        if op is not None:
            trades.append({**op, "exit_ms": None, "why": "open", "net_r": None})
    return st, trades


def read_casc2(now: datetime | None = None) -> dict:
    _refuse(now)
    from ai_trader.research.clusx import frozen as FZ

    st, trades = _bn_stream()
    if st["last_1h"].get(C.BTC, 0) < FRESH:
        return {"data_ok": False, "verdict": "inconclusive", "reason": "BTCUSDT 1h not fresh"}
    S = C.trades_arrays(trades)
    symbols = list(st["symbols"])
    six = {s: i for i, s in enumerate(symbols)}
    sym_i = np.asarray([six[s] for s in S["symbol"]], np.int64)
    rows = FZ._rows("bn1h")
    T = C.class_table(symbols, rows, C.PART)
    P = C.bn_pairs(S)
    z = C.bn_states(S, P, T, rows, sym_i)
    R, syms_r, first = C.bn_returns(st, C.ms(2026, 6, 1), AS_OF_MS + 10 * C.DAY)
    O = C.bn_outcomes(S, z["so"], z["sc"], {s: st["data"][s]["path"] for s in symbols}, R, syms_r, first, C.ms(2026, 6, 1))
    m = (z["sc"] >= WIN[0]) & (z["sc"] < WIN[1]) & z["E"] & np.isfinite(O["R72"])
    y, lab, sc = O["R72"][m], z["lab"][m], z["sc"][m]
    if min(int((lab == C.CASC).sum()), int((lab == C.ONE).sum())) < 30:
        return {"data_ok": False, "verdict": "inconclusive", "reason": "fewer than 30 cascade or one-stop states"}
    blk, G = C.compress(C.E20.block_ids(sc, WIN[0]))
    rng = np.random.default_rng(C.SEED + 8200)
    fam = {}
    for f in ("persistent", "rename", "monthly"):
        fam[f] = C.cstat(np.stack([C.blocks_cb(blk, C.relabel_lab(T, z, rng, f)[m], y, G, C.CASC, C.ONE) for _ in range(C.N_WORLD)]))[2]
    d_abs = sc // C.DAY
    day, nd = d_abs - d_abs.min(), int(d_abs.max() - d_abs.min() + 1)
    fam["dayshift"] = C.cstat(np.stack([C.blocks_cb(blk, lab[C.CX.shift_pick(day, nd, int(rng.integers(C.SHIFT_MIN_D, max(nd - C.SHIFT_MIN_D, C.SHIFT_MIN_D + 1))), rng)],
                                                    y, G, C.CASC, C.ONE) for _ in range(C.N_WORLD)]))[2]
    cc = C.DX.centred(C.blocks_cb(blk, lab, y, G, C.CASC, C.ONE))
    fam["blockboot+"] = C.resample(cc, C.N_WORLD, rng)[2]
    fam["blockboot-"] = -C.resample(cc, C.N_WORLD, rng)[2]
    fam["rw"] = np.asarray([_cell(blk, lab, C.rw_r72(O["d_stop"][m], O["s1"][m], O["den"][m], np.random.default_rng(C.SEED + 8300 + j)), C.CASC, C.ONE)[2]
                            for j in range(C.N_RW_BN)])
    thr = C.lines(fam)
    D, se, tt = _cell(blk, lab, y, C.CASC, C.ONE)
    ph, pl_ = C.pvals(tt, fam)
    return {"data_ok": True, "D": D, "se": se, "t": tt, "lines": thr, "p_lo": pl_, "p_hi": ph, "n_cascade": int((lab == C.CASC).sum()),
            "n_one": int((lab == C.ONE).sum()), "verdict": _verdict(D, tt, thr)}


if __name__ == "__main__":
    out = {"MEC-CASC2-BN-L": read_casc2()}
    C.save("later.json", out)
    C.log(out)
