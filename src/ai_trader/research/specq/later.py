"""SPECQ IP-1 later reads (frozen at the premise commit; registered before any 2027 data of the window; read once on or after
2027-09-14): MEC-SPECA-VR-BN-L, DIR-SPECA-RATIO-BN-L and OVL-SPECA-HEXIT-BN-L on spec A's 2027 H1 entries on the lake's Bybit
universe-L bars (the venue the desk trades; the bn1h files end 2026-12-28 and no job refreshes them).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.specq.later [record]

stream   EDGE20's 2027 Bybit stream as SIDEH's later reads build it (sideh.later._stream: edge19.later.bybit_stream as of 2027-09-07
         00:00 UTC, walked by tstop.core.walk_symbol at k 4.0 from 2026-09-01); closed non-BTC trades entered in [2027-01-04,
         2027-06-28). Longer 1h paths for VR, the ratios and the basket: the lake's Bybit 1h 'last' bars from 2025-01-01, read as of
         the same instant (Lake.read_asof; read only).
VR-L     VR at entry (H-RG1) from those paths; hR by sideh.later.hedged (SIDEH's registered hedge on the stream's own paths); D =
         side-stratified mean hR (VR > 1.2) - mean hR (VR < 1.0); CR1 over 30-day blocks from 2027-01-04; lines = widest q95 / q05
         over blockboot+-, perm30 and dayshift (centred), 1,000 worlds each, computed on the window; supports iff D > 0 and t > hi;
         contradicts iff t < lo.
RATIO-L  spec A (frozen signal and walk, premise.pair_walk's construction) on ln(alt / BTC) 'close' bars from the longer paths, walked
         from 2025-07-01; pair trades entered in the window; mean pair net R; lines = widest over blockboot+- (2,000 each) and 50
         shifted-BTC worlds (centred and raw); supports iff D > 0 and t > hi; contradicts iff t < lo.
HEXIT-L  the basket-ratio signal from the longer paths (hour grid from 2025-01-01); premise.overlay on the window's trades; mean d;
         lines = widest over blockboot+- (2,000 each), flip (2,000) and placebo_shift (200, centred); supports iff D > 0 and t > hi;
         contradicts iff t < lo.
DATA-FAILED (inconclusive): BTCUSDT has no 1h bar opening on or after 2027-09-06; fewer than 60 non-BTC closed trades (VR-L,
         HEXIT-L) or fewer than 15 in any VR group x side cell (VR-L); fewer than 60 pair trades (RATIO-L). Refuses before 2027-09-14.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np

from . import common as C
from . import premise as P

READ_ON = datetime(2027, 9, 14, tzinfo=UTC)
AS_OF = datetime(2027, 9, 7, tzinfo=UTC)
WIN = (C.ms(2027, 1, 4), C.ms(2027, 6, 28))
T0 = C.ms(2025, 1, 1)
PAIR_START = C.ms(2025, 7, 1)
N_W, N_BOOT, N_PLAC, N_SHIFT = 1000, 2000, 200, 50
PINS = ("ai_trader.research.specq.common", "ai_trader.research.specq.premise", "ai_trader.research.specq.later", "ai_trader.research.sideh.later",
        "ai_trader.research.sideh.common", "ai_trader.research.edge19.later", "ai_trader.research.tstop.core", "ai_trader.agent.trend_sleeves")


def pins() -> dict:
    import importlib
    import inspect

    return {m: C.sha_file(inspect.getsourcefile(importlib.import_module(m))) for m in PINS}


def long_paths(st: dict) -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.storage.lake import Lake

    lk = Lake()
    out = {}
    for s in st["symbols"]:
        b1 = lk.read_asof("bars", AS_OF, symbols=[s], start=datetime(2025, 1, 1, tzinfo=UTC), filters={"venue": "bybit", "price_type": "last", "freq": "1h"})
        if b1.height:
            out[s] = TS._path_from_bars(b1)
    return out


def _blk(e: np.ndarray) -> np.ndarray:
    return C.SH.E20.block_ids(e, WIN[0])


def _read(tn: dict, st1: dict) -> dict:
    thr = C.lines(tn)
    ph, pl = C.pvals(st1["t"], tn)
    c = {**st1, **thr, "p_hi": ph, "p_lo": pl}
    c["verdict"] = "supports" if (c["D"] > 0 and c["t"] > c["hi"]) else ("contradicts" if c["t"] < c["lo"] else "inconclusive")
    return c


def read(record: bool = False, now: datetime | None = None) -> dict:
    from ai_trader.research.sideh import later as SL

    now = now or datetime.now(UTC)
    if now < READ_ON:
        raise SystemExit(f"SPECQ later reads on or after {READ_ON:%Y-%m-%d}")
    st, closed, _ = SL._stream()
    lp = long_paths(st)
    btc_ok = st["last_1h"].get(C.BTC, 0) >= C.ms(2027, 9, 6) and C.BTC in lp
    tt = [t for t in closed if WIN[0] <= t["entry_ms"] < WIN[1] and t["symbol"] != C.BTC]
    rng = np.random.default_rng(C.SEED + 7000)
    out = {"pins": pins(), "n_trades": len(tt), "btc_ok": bool(btc_ok)}
    # ---- VR-L
    H = SL.hedged(st, tt) if tt else {}
    vr = np.asarray([C.vr_at(lp[t["symbol"]]["ts"], lp[t["symbol"]]["c"], int(t["entry_ms"])) if t["symbol"] in lp else np.nan for t in tt])
    g = C.vr_group(vr)
    if tt:
        sd, e = H["side"], H["entry_ms"]
        cells = [int(((g == gg) & (sd == s_)).sum()) for gg in (0, 1) for s_ in (-1, 1)]
    ok = bool(btc_ok and len(tt) >= 60 and min(cells) >= 15) if tt else False
    if ok:
        y, blk = H["hR"], _blk(e)
        day = e // C.DAY - WIN[0] // C.DAY
        dz = {"grp": g, "side": sd, "blk": blk, "day": day, "nd": int(day.max() + 1)}
        W = P.mec_worlds(y, dz, rng, N_W)
        out["MEC-SPECA-VR-BN-L"] = {**_read({f: v["t"] for f, v in W.items()}, C.strat_cell(y, g, sd, blk)), "data_ok": True, "cells": cells,
                                    "raw_net_R": C.strat_cell(H["R"], g, sd, blk)}
    else:
        out["MEC-SPECA-VR-BN-L"] = {"data_ok": False, "verdict": "inconclusive", "n": len(tt)}
    # ---- RATIO-L
    stl = {"symbols": [s for s in st["symbols"] if s in lp], "data": {s: {"path": lp[s]} for s in lp}}
    Q = _pair_walk_window(stl)
    m = (Q["entry_ms"] >= WIN[0]) & (Q["entry_ms"] < WIN[1]) & np.isfinite(Q["R"])
    if btc_ok and m.sum() >= 60:
        y, blk = Q["R"][m], _blk(Q["entry_ms"][m])
        yc = y - y.mean()
        tn = {"blockboot+": C.blockboot1(yc, blk, rng, N_BOOT)["t"], "blockboot-": C.blockboot1(-yc, blk, rng, N_BOOT)["t"]}
        pb = lp[C.BTC]
        span_h = int((pb["ts"][-1] - pb["ts"][0]) // C.H1 + 1)
        Ds, ses = [], []
        for _ in range(N_SHIFT):
            k = int(rng.integers(C.PLACEBO_MIN_D * 24, span_h - C.PLACEBO_MIN_D * 24))
            Qs = _pair_walk_window(stl, btc_path=P.shifted_path(pb, k))
            ms_ = (Qs["entry_ms"] >= WIN[0]) & (Qs["entry_ms"] < WIN[1]) & np.isfinite(Qs["R"])
            r1 = C.mean1(Qs["R"][ms_], _blk(Qs["entry_ms"][ms_])) if ms_.sum() >= 10 else {"D": np.nan, "se": np.nan}
            Ds.append(r1["D"])
            ses.append(r1["se"])
        Ds, ses = np.asarray(Ds, float), np.asarray(ses, float)
        tn["shiftbtc_centred"] = (Ds - np.nanmean(Ds)) / ses
        tn["shiftbtc_raw"] = Ds / ses
        out["DIR-SPECA-RATIO-BN-L"] = {**_read(tn, C.mean1(y, blk)), "data_ok": True}
    else:
        out["DIR-SPECA-RATIO-BN-L"] = {"data_ok": False, "verdict": "inconclusive", "n": int(m.sum())}
    # ---- HEXIT-L
    if btc_ok and len(tt) >= 60:
        syms = [s for s in st["symbols"] if s in lp]
        nh = int((int(AS_OF.timestamp() * 1000) - T0) // C.H1) + 24
        R = np.full((nh, len(syms)), np.nan)
        first = {}
        for j, s in enumerate(syms):
            R[:, j] = C.SH.coin_returns(lp[s]["ts"], lp[s]["c"], T0, nh)
            first[s] = int(lp[s]["ts"][0])
        sig = {}
        for s in syms:
            if s == C.BTC:
                continue
            B = C.basket_index(R, syms, first, s, t0=T0)
            d = C.stream_entry(s, C.to_b1(C.basket_ratio_bars(lp[s], B, t0=T0)))
            cm = np.asarray(st["data"][s]["close_ms"], np.int64)
            sr = np.full(len(cm), np.nan)
            if d is not None:
                j = np.clip(np.searchsorted(d["close_ms"], cm), 0, len(d["close_ms"]) - 1)
                okk = d["close_ms"][j] == cm
                sr[okk] = d["s"][j[okk]]
            sig[s] = sr
        T = P._trades_arrays(tt)
        O = P.overlay(st, T, sig)
        dd = O["R_ovl"] - T["net_r"]
        blk = _blk(T["entry_ms"])
        dc = dd - dd.mean()
        stc = {s: (np.asarray(st["data"][s]["close_ms"], np.int64), np.asarray(st["data"][s]["close"], float)) for s in st["symbols"]}
        Dp = P.placebo_overlay_d(stc, T, sig, np.arange(len(tt)), rng, N_PLAC)
        Dm, sem = [], []
        for row in Dp:
            r1 = C.mean1(row, blk)
            Dm.append(r1["D"])
            sem.append(r1["se"])
        Dm, sem = np.asarray(Dm), np.asarray(sem)
        tn = {"blockboot+": C.blockboot1(dc, blk, rng, N_BOOT)["t"], "blockboot-": C.blockboot1(-dc, blk, rng, N_BOOT)["t"],
              "flip": C.flip1(dd, blk, rng, N_BOOT)["t"], "placebo_shift": (Dm - Dm.mean()) / sem}
        out["OVL-SPECA-HEXIT-BN-L"] = {**_read(tn, C.mean1(dd, blk)), "data_ok": True, "fired": int(O["fired"].sum())}
    else:
        out["OVL-SPECA-HEXIT-BN-L"] = {"data_ok": False, "verdict": "inconclusive", "n": len(tt)}
    C.save("later.json", out)
    if record:
        for hid in ("MEC-SPECA-VR-BN-L", "DIR-SPECA-RATIO-BN-L", "OVL-SPECA-HEXIT-BN-L"):
            r = out[hid]
            C.record(hid, "clean_holdout", r["verdict"], {**r, "prior": C.PRIOR[hid], "family": C.FAMILY[hid], "tier3a": False},
                     note=f"{hid}: " + (f"D {r['D']:+.3f}, t {r['t']:+.2f} vs lo {r['lo']:.3f} / hi {r['hi']:.3f}" if r.get("data_ok") else "DATA-FAILED"),
                     data="data/research/specq/later.json")
    return out


def _pair_walk_window(stl: dict, btc_path: dict | None = None) -> dict:
    """premise.pair_walk's construction on the longer Bybit paths, walked from PAIR_START to AS_OF."""
    from ai_trader.agent.trend_sleeves import _costs

    costs = _costs()
    pb = btc_path if btc_path is not None else stl["data"][C.BTC]["path"]
    rows = {k: [] for k in ("side", "entry_ms", "exit_ms", "E", "S", "X")}
    b0, b1 = [], []
    for s in stl["symbols"]:
        if s == C.BTC:
            continue
        d = C.stream_entry(s, C.to_b1(C.ratio_bars(stl["data"][s]["path"], pb, "close")))
        if d is None:
            continue
        tr, _ = C.walk_entry(s, d, PAIR_START, int(AS_OF.timestamp() * 1000))
        for t in tr:
            for k, kk in (("side", "side"), ("entry_ms", "entry_ms"), ("exit_ms", "exit_ms"), ("E", "entry"), ("S", "stop"), ("X", "exit")):
                rows[k].append(t[kk])
        if tr:
            b0 += list(C.close_at(pb["ts"], pb["c"], [t["entry_ms"] for t in tr]))
            b1 += list(C.close_at(pb["ts"], pb["c"], [t["exit_ms"] for t in tr]))
    out = {k: np.asarray(v) for k, v in rows.items()}
    out["entry_ms"] = out["entry_ms"].astype(np.int64)
    out["R"] = C.pair_r(out["side"], out["E"], out["S"], out["X"], np.asarray(b0), np.asarray(b1), costs) if len(b0) else np.zeros(0)
    return out


if __name__ == "__main__":
    read(record="record" in sys.argv[1:])
