"""CRLEAD forward and later reads (frozen at the premise commit; registered before any row of their windows is complete; each read
once).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.crlead.later shortbr | burst [record]

OSA-SHORTBR-TAIL-F (read on or after 2028-01-10): FRAGIL's panel rebuilt by the frozen fragil.data.build('lake') as of 2028-01-03
    00:00 UTC (basket and HAR terms from the lake's Bybit 1h 'last' bars; B_s = fragil's bf10 column: the share of universe-L coins
    whose funding sits at or below p10 of their own last 200 Bybit prints; >= 8 coins), grid end 2027-12-31 00:00 UTC; rows with
    target, HAR terms and B_s finite from 2021-04-01 (fragil.data.rows_mask with xcols ('bf10',)); the registered walk
    (fragil.models.walk: training rows from 2021-04-01, purged monthly origins) with forecast origins from 2027-01-01 (the HAR
    fitted on 2021-26 and rolled monthly through 2027); d = QLIKE(HAR) - QLIKE(HAR + B_s) on rows t in [2027-01-01, 2027-12-29)
    with t + 72 h <= 2027-12-31; DM t (Bartlett lag 24). Lines recomputed on the window: (i) no-signal worlds, B_s circularly
    shifted by >= 1 year over the whole panel (fragil.models.shifts, step 30 rows), (ii) equal-accuracy pairs (fragil.models
    .eq_pairs over 300 AAFT worlds of B_s and over the shift worlds); pass = the larger q95, contra = the smaller q05 of the
    worlds' DM t on the window. Supports iff >= 600 rows, mean d > 0 and t > pass; contradicts iff t < contra; inconclusive
    otherwise. DATA-FAILED (inconclusive, run false): fewer than 600 rows, fewer than 8 basket constituents at the grid end or
    fewer than 8 funding coins on any 2027 row, or FRAGIL's pinned code changed since this premise.
DIR-STOPBURST-BASK-L (read on or after 2028-01-15): edge19.later.bybit_stream as of 2028-01-08 00:00 UTC (the lake's Bybit
    universe-L 1h bars) walked by tstop.core.walk_symbol at k 4.0 from 2026-09-01 (leads.later's construction); stops, K (the
    premise's), dominance 0.75, the non-BTC equal-weight basket on those bars (fragil.data.basket from 2026-06-01), sigma_72, vol
    state and y as the primary; bursts with c in [2027-01-04, 2027-12-28); lines = the widest of the near / far placebo families
    (raw, centred; shifts inside the window) and the centred whole-block bootstrap (30-day blocks from 2027-01-04), 1,000 worlds
    each, recomputed on the window. Supports iff M > 0 and M > hi; contradicts iff M < lo. DATA-FAILED (inconclusive) if BTCUSDT
    has no 1h bar opening on or after 2028-01-07 or fewer than 15 bursts (the IS rate is about 30 a year).
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np

from . import common as C

SHORTBR_AS_OF = datetime(2028, 1, 3, tzinfo=UTC)
BURST_AS_OF = datetime(2028, 1, 8, tzinfo=UTC)
BURST_AS_OF_MS = C.ms(2028, 1, 8)
WALK_START = C.ms(2026, 9, 1)
BASKET_T0 = C.ms(2026, 6, 1)
FRESH = C.ms(2028, 1, 7)
N_AAFT = 300


def _refuse(day: str, now: datetime | None) -> None:
    if (now or datetime.now(UTC)).date().isoformat() < day:
        raise SystemExit(f"CRLEAD later: refuses before {day}")


def read_shortbr(now: datetime | None = None, record: bool = False) -> dict:
    _refuse(C.FWD_READ, now)
    from ai_trader.research.fragil import common as FC
    from ai_trader.research.fragil import data as FD
    from ai_trader.research.fragil import models as FM

    pr = C.gate()
    bad = [k for k, v in (pr.get("fragil_pins") or {}).items() if FC.pins().get(k) != v]
    built = FD.build("lake", as_of=SHORTBR_AS_OF, end_ms=C.FWD_END, fund_bn_arm=False)
    F = FD.to_frame(built["panel"])
    mask = FD.rows_mask(F, xcols=("bf10",))
    tt, y, rv, Xh = FM.design(F, mask)
    x = F["bf10"].to_numpy().astype(float)[mask]
    win = (tt >= C.FWD_WIN[0]) & (tt < C.FWD_WIN[1]) & (tt + C.H_TARGET * C.H1 <= C.FWD_END)
    nb_end = float(F["nbasket"].to_numpy()[-1])
    nf = F["nfund"].to_numpy()[F["t"].to_numpy() >= C.FWD_WIN[0]]
    rng = np.random.default_rng(C.SEED + 9100)

    def dm(X):
        w = FM.walk(tt, y, Xh, X, oos_from=C.FWD_WIN[0], end=C.FWD_END)
        Dm = FM.loss_diff(rv, w)
        m = win & np.all(np.isfinite(Dm), axis=1)
        return Dm, m

    Dr, m = dm(x[:, None])
    mu, t = (float(v[0]) for v in FM.nw_t_mat(Dr[m]))
    Ds, ms_ = dm(FM.shift_worlds(x, FM.shifts(len(x))))
    Da, ma = dm(FM.aaft_worlds(x, N_AAFT, rng))
    ts = FM.nw_t_mat(Ds[ms_])[1]
    E = np.concatenate([FM.eq_pairs(Da), FM.eq_pairs(Ds)], axis=1)
    te = FM.nw_t_mat(E[ms_ & ma])[1]
    lines = {"pass": max(FM.q(ts, 0.95), FM.q(te, 0.95)), "contra": min(FM.q(ts, 0.05), FM.q(te, 0.05)),
             "by_family": {"shift": [FM.q(ts, 0.05), FM.q(ts, 0.95), int(len(ts))], "eqacc": [FM.q(te, 0.05), FM.q(te, 0.95), int(len(te))]}}
    failed = bool(m.sum() < C.FWD_MIN_ROWS or nb_end < 8 or (len(nf) and np.nanmin(nf) < 8) or bad)
    if failed:
        v = "inconclusive"
    elif mu > 0 and t > lines["pass"]:
        v = "supports"
    elif t < lines["contra"]:
        v = "contradicts"
    else:
        v = "inconclusive"
    out = {"n": int(m.sum()), "d": mu, "t": t, "lines": lines, "verdict": v, "data_failed": failed, "fragil_pins_changed": bad}
    if record:
        C.record("OSA-SHORTBR-TAIL-F", "clean_holdout", v, out | {"run": not failed},
                 note="CRLEAD forward read of short-crowding breadth (calendar 2027, lake Bybit bars and funding)")
    C.save("later_shortbr.json", out)
    return out


def _burst_stream():
    from ai_trader.research.edge19.later import bybit_stream
    from ai_trader.research.leads import common as LC
    from ai_trader.research.tstop import core as TK

    st = bybit_stream(BURST_AS_OF)
    trades = []
    for s in st["symbols"]:
        tr, op = TK.walk_symbol(s, st["data"][s], C.E20.K, WALK_START, BURST_AS_OF_MS)
        trades += [dict(x) for x in tr]
        if op is not None:
            trades.append({**op, "exit_ms": None, "why": "open", "net_r": None})
    return st, LC.trades_arrays(trades)


def read_burst(now: datetime | None = None, record: bool = False) -> dict:
    _refuse(C.LATER_READ, now)
    pr = C.gate()
    K = int(pr["K"])
    st, S = _burst_stream()
    if st["last_1h"].get(C.BTC, 0) < FRESH:
        out = {"data_ok": False, "verdict": "inconclusive", "reason": "BTCUSDT 1h not fresh"}
    else:
        B = C.basket_series(st, BASKET_T0, BURST_AS_OF_MS + 10 * C.DAY)
        P = C.grid_panel(S, B, BASKET_T0, BURST_AS_OF_MS, BURST_AS_OF_MS)
        inw = (P["g"] >= C.LATER_WIN[0]) & (P["g"] < C.LATER_WIN[1])
        P["era"] = np.where(inw, 0, -1).astype(np.int64)
        P["blk"] = np.where(inw, C.E20.block_ids(P["g"], C.LATER_WIN[0], C.BLOCK_D), -1)
        Bs = C.burst_set(P, K, C.DOM, "z72", "IS", with_y=True)
        if len(Bs["ib"]) < C.LATER_MIN_BURSTS:
            out = {"data_ok": False, "verdict": "inconclusive", "reason": "fewer than LATER_MIN_BURSTS bursts", "n": int(len(Bs["ib"]))}
        else:
            nfam = C.null_families(P, K, Bs, "z72", np.random.default_rng(C.SEED + 9200))
            L = C.fam_lines(nfam["fam"])
            M = float(np.mean(Bs["y"]))
            ph, pl = C.pvals(M, nfam["fam"])
            r = C.reading(M, L)
            v = "supports" if r["pass"] else ("contradicts" if r["contra"] else "inconclusive")
            out = {"data_ok": True, "n": int(len(Bs["ib"])), "episodes": nfam["episodes"], "M": M, "lines": {"hi": L["hi"], "lo": L["lo"]},
                   "by_family": L["by_family"], "p_hi": ph, "p_lo": pl, "t_cr1": C.mean_cr1(Bs["y"], Bs["blk"])["t"], "verdict": v}
    if record:
        C.record("DIR-STOPBURST-BASK-L", "clean_holdout", out["verdict"], out | {"run": bool(out.get("data_ok"))},
                 note="CRLEAD later read of the stop-burst continuation (calendar 2027, lake Bybit universe-L bars)")
    C.save("later_burst.json", out)
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    rec = "record" in args
    if "shortbr" in args:
        C.log(read_shortbr(record=rec))
    if "burst" in args:
        C.log(read_burst(record=rec))
