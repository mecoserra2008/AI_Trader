"""CTRPTY forward and IP-1 later reads (frozen at the premise commit; registered before any 2027 data of the window was read; read
once on or after 2028-01-15).

    CTRPTY_SCRATCH=<scratch> PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.ctrpty.later lsr | oiq | vrp [record]

stream   edge19.later.bybit_stream(AS_OF = 2028-01-08 00:00 UTC) (frozen: the lake's Bybit universe-L bars, robust_bc stop sigma, 1h
         paths from 2026-06-01), walked by tstop.core.walk_symbol at k 4.0 from 2026-09-01 (edge20.later's construction).
WINDOW   calendar 2027: entries (LSR-L) in [2027-01-04, 2027-12-24) and closed by AS_OF; states (OIQ-L, VRP-F) at 4h closes in
         [2027-01-04, 2027-12-28) whose horizon ends by AS_OF.
lsr      MEC-LSR-SPECA-SIDE-L: the parent's design on the window's non-BTC closed trades: z = the lake's Bybit ls_ratio 4h buy_ratio z
         (common.zrows, known max(known_ts, event + 4 h), <= 12 h stale), hR = SIDEH's LOO equal-weight alt-basket hedge on the stream's
         own 1h paths (hour grid from 2026-06-01; constituents need a first bar >= 30 days before the entry; >= 5 present per hour);
         side-stratified D = mean over usable sides of [mean hR(against) - mean hR(with)], CR1 over 30-day entry blocks from 2027-01-04;
         lines = widest q95 / q05 over the families recomputed on the window (shift: each coin's z rows rolled by >= 90 days over its
         2021-27 span, raw and centred, 1,000; swap within side, 1,000; rw: day-sign residual worlds, 400; boot: centred 30-day blocks,
         1,000, only with >= 10 blocks); supports iff D > 0 and t > hi; contradicts iff t < lo.
oiq      MEC-OIQUAD-CORE-L: the core = the stream's BTCUSDT and ETHUSDT trades plus BETATR's basket built on the stream's 1h paths
         (betatr.common.basket_index / index_bars, walked as BASKETUSDT through stopbn.data.frame_4h / signals_from_frame as of AS_OF /
         path_1h and tstop.core.walk_symbol k 4.0 from 2026-09-01); the market OI state as the premise (the lake's Bybit OI 4h of the
         20 coins, constant e0 prices from the stream's 1h closes, the basket's log level over the same window); R72 as the premise;
         side-stratified D = mean over sides of [mean R72(new money) - mean R72(unwinding)], CR1 over 30-day state-time blocks; lines =
         widest over shift (the quadrant series rolled by >= 90 days over 2026-07 .. 2027-12, raw and centred), swap within side, rw
         (400, R72 re-simulated with the stop), boot (>= 10 blocks); supports iff D > 0 and t > hi; contradicts iff t < lo.
vrp      PH-VRP-TREND-F: day d's state T_d = d 09:00 UTC: vrp_d = DVOL_d - RV30_d (DVOL = the last lake Deribit BTC dvol_close print known
         by T_d under DCHK19b's W view, <= 3 h old by event; RV30 = sqrt(sum of the 720 squared hourly log returns of the lake's Bybit
         BTCUSDT 1h bars closing in (d 08:00 - 720 h, d 08:00], >= 700 required, x 365 / 30) x 100); class = trailing-year tercile
         (vrptr.common.trailing_class: >= 180 valid days over (d - 365, d]); day grid from 2025-12-01. States: vrptr.common.panel on
         the window's stream trades (oiexh.common.state_idx: >= 24 h after entry, before the own exit); y = BTC-hedged R168
         (vrptr.common.hedged: R168 - beta x side x dlnB / den; BTC's own states excluded); D = mean y(HIGH) - mean y(LOW), CR1 over
         30-day state-time blocks from 2027-01-04; lines = widest over shift (the day-class series rolled by >= 90 days over the
         2026-27 class grid, raw and centred, 1,000), rw (vrptr.common.rw_prep / rw_world at 168 h on R168 UNHEDGED, 400: conservative
         because the hedge removes variance) and boot (centred 30-day blocks, >= 10 blocks); supports iff D > 0 and t > hi;
         contradicts iff t < lo. ETH arm (VAR 12): the same with ETH's DVOL (deribit dvol_close entity ETH) and ETH's RV30.
DATA-FAILED (inconclusive): BTCUSDT has no Bybit 1h bar opening on or after 2028-01-07; LSR-L: fewer than 40 classified trades or no
         usable side; OIQ-L: fewer than 1,000 states or the basket walk not warm by 2027-01-04; VRP-F: fewer than 300 days of 2027 with
         a vrp class or fewer than 300 HIGH or LOW states with a finite y. Refuses before 2028-01-15 unless `smoke` (inputs and counts
         only; no statistic computed).
"""

from __future__ import annotations

import math
import sys
from datetime import UTC, datetime

import numpy as np

from . import common as C

READ_ON = datetime(2028, 1, 15, tzinfo=UTC)
AS_OF = datetime(2028, 1, 8, tzinfo=UTC)
WIN = (C.ms(2027, 1, 4), C.ms(2027, 12, 28))
ENTRY_END = C.ms(2027, 12, 24)
WALK_START = C.ms(2026, 9, 1)
T0 = C.ms(2026, 6, 1)
DAY0 = C.ms(2025, 12, 1)
N_W, N_RW = 1000, 400
PINS = ("ai_trader.research.ctrpty.common", "ai_trader.research.ctrpty.later", "ai_trader.research.edge19.later", "ai_trader.research.tstop.core",
        "ai_trader.research.sideh.common", "ai_trader.research.betatr.common", "ai_trader.research.vrptr.common", "ai_trader.research.oiexh.common",
        "ai_trader.agent.trend_sleeves")


def pins() -> dict:
    import importlib
    import inspect

    return {m: C.sha_file(inspect.getsourcefile(importlib.import_module(m))) for m in PINS}


def _ms(d: datetime) -> int:
    return int(d.timestamp() * 1000)


def stream(as_of: datetime = AS_OF):
    from ai_trader.research.edge19.later import bybit_stream
    from ai_trader.research.tstop import core as TK

    st = bybit_stream(as_of)
    closed, opened = [], []
    for s in st["symbols"]:
        tr, op = TK.walk_symbol(s, st["data"][s], C.E20.K, WALK_START, _ms(as_of))
        closed += [dict(t) for t in tr]
        if op is not None:
            opened.append({**op, "exit_ms": None, "why": "open", "net_r": None})
    return st, closed, opened


def _returns(st: dict, as_of: datetime):
    from ai_trader.research.sideh import common as SH

    syms = list(st["symbols"])
    nh = int((_ms(as_of) - T0) // C.H1) + 24
    R = np.full((nh, len(syms)), np.nan)
    first = {}
    for j, s in enumerate(syms):
        p = st["data"][s]["path"]
        R[:, j] = SH.coin_returns(p["ts"], p["c"], T0, nh)
        first[s] = int(p["ts"][0]) if len(p["ts"]) else C.INF
    return syms, R, first


def _lines_verdict(y, G, side, t, start, fams_t: dict, nblk: int) -> dict:
    B = C.onehot(C.E20.block_ids(t, start))
    r = C.sdiff(y, G, side, B)
    tn = {f: v for f, v in fams_t.items() if not (f == "boot" and nblk < C.MIN_BLOCKS_BOOT)}
    L = C.lines(tn)
    out = {"D": float(r["D"][0]), "se": float(r["se"][0]), "t": float(r["t"][0]), "counts": r["counts"], "sides": r["sides"], "blocks": nblk,
           "hi": L["hi"], "lo": L["lo"], "line_families": list(tn)}
    out["p_hi"], out["p_lo"] = C.pvals(out["t"], tn)
    D, tt = out["D"], out["t"]
    out["verdict"] = "supports" if (D > 0 and tt > L["hi"]) else ("contradicts" if tt < L["lo"] else "inconclusive")
    return out


def _families(y, g, side, t, start, Gshift, Yrw, rng, strata) -> tuple[dict, int]:
    from .premise import sdiff_k

    B = C.onehot(C.E20.block_ids(t, start))
    nblk = B.shape[1]
    sh = sdiff_k(y, Gshift, side, B)
    fams = {"shift": sh["t"], "shift_c": C.centred_t(sh["D"], sh["se"]),
            "swap": sdiff_k(y, None, side, B, gen=lambda nw: C.swap_labels(g.astype(np.int8), strata, rng, nw), k=N_W)["t"],
            "rw": sdiff_k(Yrw, g, side, B)["t"],
            "boot": C.boot_worlds(y, g, side, C.E20.block_ids(t, start), rng, N_W)["t"]}
    return fams, nblk


# ============================================================================ LSR-L
def build_lsr(st, closed, as_of: datetime = AS_OF, win=(WIN[0], ENTRY_END)) -> dict:
    from ai_trader.research.sideh import common as SH

    from . import premise as P

    tt = [t for t in closed if win[0] <= int(t["entry_ms"]) < win[1] and t["symbol"] != C.BTC and t.get("exit_ms") is not None]
    syms, R, first = _returns(st, as_of)
    col = {s: j for j, s in enumerate(syms)}
    T = {"symbol": np.asarray([t["symbol"] for t in tt]), "side": np.asarray([int(t["side"]) for t in tt], np.int64),
         "entry_ms": np.asarray([int(t["entry_ms"]) for t in tt], np.int64)}
    LB = P.ls_build(T) if len(tt) else {"z": np.zeros(0), "zrow_ix": np.zeros(0, np.int64), "series": {}}
    hR, res_l, day_l, scale = [], [], [], []
    d0 = T0 // C.DAY
    for t in tt:
        cols = SH.constituents(syms, first, t["symbol"], int(t["entry_ms"]))
        h0, h1 = SH.window(int(t["entry_ms"]), int(t["exit_ms"]), T0)
        h1 = min(max(h1, h0), R.shape[0])
        bm = SH.basket_mean(R[h0:h1][:, cols]) if cols else np.zeros(h1 - h0)
        s = abs(t["entry"] - t["stop"]) / t["entry"]
        hR.append(float(t["net_r"]) - int(t["side"]) * float(bm.sum()) / s)
        res_l.append(np.nan_to_num(R[h0:h1, col[t["symbol"]]]) - bm)
        day_l.append(((T0 + np.arange(h0, h1, dtype=np.int64) * C.H1) // C.DAY - d0).astype(np.int64))
        scale.append(int(t["side"]) / s)
    g = C.lsr_group(LB["z"], T["side"]) if len(tt) else np.zeros(0, np.int64)
    return {"T": T, "LB": LB, "hR": np.asarray(hR), "g": g, "res": res_l, "days": day_l, "scale": np.asarray(scale),
            "nd": int((_ms(as_of) - T0) // C.DAY) + 2, "n": len(tt), "classified": int((g != 0).sum()) if len(tt) else 0,
            "btc_last_1h": st["last_1h"].get(C.BTC, 0)}


def read_lsr(b: dict) -> dict:
    from . import premise as P

    rng = np.random.default_rng(C.SEED + 9100)
    ok = b["btc_last_1h"] >= C.ms(2028, 1, 7) and b["classified"] >= 40
    if not ok:
        return {"data_ok": False, "n": b["n"], "classified": b["classified"], "verdict": "inconclusive"}
    T, y, g = b["T"], b["hR"], b["g"]
    zr_by = {s: v["zr"] for s, v in b["LB"]["series"].items()}
    Gs = P.shift_lsr(zr_by, T["symbol"].astype(str), b["LB"]["zrow_ix"], T["side"], rng, N_W)
    Yrw = C.rw_resid_worlds(b["res"], b["days"], b["scale"], C.day_signs(b["nd"], rng, N_RW))
    fams, nblk = _families(y, g, T["side"], T["entry_ms"], WIN[0], Gs, Yrw, rng, T["side"])
    out = _lines_verdict(y, g, T["side"], T["entry_ms"], WIN[0], fams, nblk)
    if out["sides"] == 0:
        out["verdict"] = "inconclusive"
        out["data_ok"] = False
    else:
        out["data_ok"] = True
    out["n"], out["classified"] = b["n"], b["classified"]
    return out


# ============================================================================ OIQ-L
def _walk_basket(bars: dict, as_of: datetime):
    import polars as pl

    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.stopbn import data as SD
    from ai_trader.research.tstop import core as TK

    b1 = pl.DataFrame({"ts": bars["ts"].astype(np.int64), "o": bars["o"], "h": bars["h"], "l": bars["l"], "c": bars["c"],
                       "v": np.ones(len(bars["ts"])), "turnover": np.ones(len(bars["ts"]))})
    f4 = SD.frame_4h(C.BASKET, b1)
    sg = TS.signals_from_frame(C.BASKET, f4, as_of)
    lb = TS.lookback_bars()
    sv = np.asarray(sg.s["zoo_ew"], float).copy()
    sv[:lb] = np.nan
    d = {"close_ms": sg.close_ms, "close": sg.close, "sigma": sg.sigma4, "s": sv, "path": SD.path_1h(b1)}
    tr, op = TK.walk_symbol(C.BASKET, d, C.E20.K, WALK_START, _ms(as_of))
    warm = bool(sg.warm and len(sg.close_ms) > lb and int(sg.close_ms[lb]) < WIN[0])
    allt = [dict(t) for t in tr] + ([{**op, "exit_ms": None, "net_r": None}] if op is not None else [])
    return allt, warm


def build_oiq(st, closed, opened, as_of: datetime = AS_OF, win=WIN) -> dict:
    from ai_trader.research.betatr import common as BC
    from ai_trader.research.betatr import premise as BP

    syms, R, first = _returns(st, as_of)
    bi = BC.basket_index(R, syms, first, T0)
    start_h = int(np.argmax(bi["n"] >= BC.MIN_BASKET))
    bars = BC.index_bars(bi["lc"], T0, start_h=start_h)
    bt, warm = _walk_basket(bars, as_of)
    nh = R.shape[0]
    CL = {s: BP.ffill_closes(st["data"][s]["path"]["ts"], st["data"][s]["path"]["c"], nh, T0) for s in syms}
    coins = [s for s in C.LS_MAJORS if s in syms]
    O = C.read_lake("open_interest", "venue=bybit/interval=4h", "open_interest", coins)
    g = np.arange(C.ms(2026, 7, 1), _ms(as_of), C.H4, dtype=np.int64)
    ng = len(g)
    oi0, oi1, p0 = (np.full((ng, len(coins)), np.nan) for _ in range(3))
    e1 = np.full(ng, -1, np.int64)
    for j, s in enumerate(coins):
        if s not in O:
            continue
        d = O[s]
        ev, kn, v = d["ev"], d["kn"], d["open_interest"].astype(float)
        start = ev[0] if ev[0] < C.OI_EARLY else ev[0] + C.OI_LATE_D * C.DAY
        jj = C.asof_rows(kn, ev, g, stale_ms=12 * C.H1)
        e1j = np.where(jj >= 0, ev[np.maximum(jj, 0)], -1)
        pos = {int(x): i for i, x in enumerate(ev)}
        i0 = np.asarray([pos.get(int(x) - C.DAY, -1) if x > 0 else -1 for x in e1j])
        good = (jj >= 0) & (i0 >= 0) & (e1j >= start)
        oi1[good, j] = v[jj[good]]
        oi0[good, j] = v[i0[good]]
        e1 = np.where(good & (e1 < 0), e1j, e1)
        h0 = (e1j - C.DAY - T0) // C.H1 - 1
        okp = good & (h0 >= 0) & (h0 < nh)
        p0[okp, j] = CL[s][h0[okp]]
    doi, _ = C.doi_const(oi0, oi1, p0)
    lc = bi["lc"]
    he1, he0 = (e1 - T0) // C.H1 - 1, (e1 - C.DAY - T0) // C.H1 - 1
    okb = (e1 > 0) & (he0 >= 0) & (he1 < len(lc))
    ret = np.where(okb, lc[np.clip(he1, 0, len(lc) - 1)] - lc[np.clip(he0, 0, len(lc) - 1)], np.nan)
    q = C.quadrant(doi, ret)
    pos_ = [(t["symbol"], t) for t in closed + opened if t["symbol"] in (C.BTC, C.ETH)] + [(C.BASKET, t) for t in bt]
    paths = {C.BTC: st["data"][C.BTC]["path"], C.ETH: st["data"][C.ETH]["path"], C.BASKET: bars}
    cols = {k: [] for k in ("inst", "t", "side", "R72", "dist", "den", "gi")}
    for s, tr in pos_:
        t0 = int(tr["entry_ms"])
        t1 = _ms(as_of) if tr.get("exit_ms") is None else int(tr["exit_ms"])
        a = ((t0 + C.MIN_AGE_H * C.H1 + C.H4 - 1) // C.H4) * C.H4
        tt = np.arange(max(a, win[0]), min(t1, win[1]), C.H4, dtype=np.int64)
        if len(tt) == 0:
            continue
        p = paths[s]
        ts = np.asarray(p["ts"], np.int64)
        ib = np.searchsorted(ts + C.H1, tt, side="left")
        okb2 = (ib < len(ts)) & (ts[np.minimum(ib, len(ts) - 1)] + C.H1 == tt)
        px = np.where(okb2, np.asarray(p["c"], float)[np.minimum(ib, len(ts) - 1)], np.nan)
        side, e, sp = int(tr["side"]), float(tr["entry"]), float(tr["stop"])
        cols["inst"].append(np.full(len(tt), [C.BTC, C.ETH, C.BASKET].index(s)))
        cols["t"].append(tt)
        cols["side"].append(np.full(len(tt), side))
        cols["R72"].append(C.r72_path(side, e, sp, p, tt, px))
        cols["dist"].append(side * (np.log(px) - np.log(sp)))
        cols["den"].append(np.full(len(tt), abs(math.log(sp / e))))
        cols["gi"].append(((tt - g[0]) // C.H4).astype(np.int64))
    P = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in cols.items()}
    for k in ("inst", "t", "side", "gi"):
        P[k] = P[k].astype(np.int64)
    ok = np.isfinite(P["R72"]) if len(P["R72"]) else np.zeros(0, bool)
    P = {k: v[ok] for k, v in P.items()}
    P["q"] = q[P["gi"]] if len(P["gi"]) else np.zeros(0, np.int64)
    P["grp"] = C.oiq_group(P["q"], P["side"])
    P["paths"] = paths
    return {"P": P, "q": q, "g": g, "warm": warm, "n": int(len(P["t"])), "btc_last_1h": st["last_1h"].get(C.BTC, 0),
            "states_with_group": int((P["grp"] != 0).sum())}


def read_oiq(b: dict) -> dict:
    from . import premise as P_

    rng = np.random.default_rng(C.SEED + 9200)
    ok = b["btc_last_1h"] >= C.ms(2028, 1, 7) and b["warm"] and b["n"] >= 1000
    if not ok:
        return {"data_ok": False, "n": b["n"], "warm": b["warm"], "verdict": "inconclusive"}
    P = b["P"]
    Gs = P_.shift_oiq(b["q"], P["gi"], P["side"], rng, N_W)
    prep = P_.rw_prep_core(P)
    Wrw = P_.rw_core_worlds(prep, len(P["R72"]), rng, N_RW)
    fams, nblk = _families(P["R72"], P["grp"], P["side"], P["t"], WIN[0], Gs, Wrw, rng, P["side"])
    out = _lines_verdict(P["R72"], P["grp"], P["side"], P["t"], WIN[0], fams, nblk)
    out["data_ok"] = out["sides"] > 0
    if not out["data_ok"]:
        out["verdict"] = "inconclusive"
    out["n"] = b["n"]
    return out


# ============================================================================ PH-VRP-TREND-F
def vrp_days(entity: str = "BTC", sym: str = C.BTC, as_of: datetime = AS_OF) -> dict:
    from ai_trader.research.vrptr import common as VC
    from ai_trader.storage.lake import Lake

    dvol, info = VC.read_alt_w("deribit", "dvol_close", entity=entity, as_of=as_of)
    lk = Lake()
    b1 = lk.read_asof("bars", as_of, symbols=[sym], start=datetime.fromtimestamp((DAY0 - 35 * C.DAY) / 1000, UTC),
                      filters={"venue": "bybit", "price_type": "last", "freq": "1h"})
    from ai_trader.agent import trend_sleeves as TS

    path = TS._path_from_bars(b1)
    d0 = DAY0 // C.DAY
    d1 = _ms(as_of) // C.DAY
    grid = np.arange(d0, d1, dtype=np.int64)
    t_rv = grid * C.DAY + VC.RV_END_H * C.H1
    bcl = np.asarray(path["ts"], np.int64) + C.H1
    lcl = np.log(np.asarray(path["c"], float))
    rv30 = np.full(len(grid), np.nan)
    for i in range(len(grid)):
        a, bb = np.searchsorted(bcl, t_rv[i] - 720 * C.H1, side="right"), np.searchsorted(bcl, t_rv[i], side="right")
        if bb - a >= 701 and bb > 0 and bcl[bb - 1] == t_rv[i]:
            seg = bcl[a:bb]
            r = np.diff(lcl[a:bb])
            r = r[np.diff(seg) == C.H1]
            if len(r) >= 700:
                rv30[i] = math.sqrt(float(np.sum(r ** 2)) * (720 / len(r)) * 365 / 30) * 100
    dv = VC.asof_value(dvol, VC.t_state(grid), max_age_ms=VC.DVOL_STALE_H * C.H1)
    vrp = dv - rv30
    cls, pct = VC.trailing_class(vrp)
    return {"grid": grid, "d0": int(d0), "vrp": vrp, "cls": cls, "pct": pct, "dvol_info": info,
            "days_2027_with_class": int(np.sum((cls > 0) & (grid >= C.ms(2027, 1, 1) // C.DAY) & (grid < C.ms(2028, 1, 1) // C.DAY)))}


def build_vrp(st, closed, opened, as_of: datetime = AS_OF, entity: str = "BTC", sym: str = C.BTC) -> dict:
    from ai_trader.research.vrptr import common as VC

    V = vrp_days(entity, sym, as_of)
    trades = closed + opened
    Pn = VC.panel(st, trades, end_ms=_ms(as_of), with_beta=True)
    m = (Pn["t"] >= WIN[0]) & (Pn["t"] < WIN[1]) & (Pn["sym"] != st["symbols"].index(C.BTC))
    Pn = {k: (v[m] if hasattr(v, "__len__") and len(v) == len(m) else v) for k, v in Pn.items()}
    y = VC.hedged(Pn)
    lab = VC.labels_at(V["cls"], V["d0"], Pn["t"])
    return {"V": V, "P": Pn, "y": y, "lab": lab, "n_high": int(((lab == VC.HIGH) & np.isfinite(y)).sum()),
            "n_low": int(((lab == VC.LOW) & np.isfinite(y)).sum()), "btc_last_1h": st["last_1h"].get(C.BTC, 0)}


def read_vrp(b: dict, st) -> dict:
    from ai_trader.research.vrptr import common as VC

    from .premise import sdiff_k

    rng = np.random.default_rng(C.SEED + 9300)
    ok = b["btc_last_1h"] >= C.ms(2028, 1, 7) and b["V"]["days_2027_with_class"] >= 300 and min(b["n_high"], b["n_low"]) >= 300
    if not ok:
        return {"data_ok": False, "n_high": b["n_high"], "n_low": b["n_low"], "days": b["V"]["days_2027_with_class"], "verdict": "inconclusive"}
    P, y, lab = b["P"], b["y"], b["lab"]
    use = np.isfinite(y) & np.isin(lab, [VC.LOW, VC.HIGH])
    g = np.where(lab == VC.HIGH, 1, np.where(lab == VC.LOW, -1, 0)).astype(np.int64)
    one = np.ones(len(y), np.int64)
    t = P["t"]
    B = C.onehot(C.E20.block_ids(t[use], WIN[0]))
    nblk = B.shape[1]
    # shift: the day-class grid rolled by >= 90 days over its classed span
    cls = b["V"]["cls"]
    fin = np.flatnonzero(cls > 0)
    a, L = fin[0], fin[-1] - fin[0] + 1
    off = rng.integers(90, L - 90, size=N_W)
    dn = VC.day_of_state(t[use]) - b["V"]["d0"]
    Gs = np.zeros((N_W, int(use.sum())), np.int8)
    for w in range(N_W):
        cc = cls[a + ((dn - a + off[w]) % L)]
        Gs[w] = np.where(cc == VC.HIGH, 1, np.where(cc == VC.LOW, -1, 0))
    sh = sdiff_k(y[use], Gs, one[use], B)
    # rw on unhedged R168
    prep = VC.rw_prep(st, {**P, "R": np.where(use, P["R"], np.nan)})
    Wrw = np.full((N_RW, len(y)), np.nan, np.float32)
    dmin = min(int(q["day"].min()) for q in prep.values())
    dmax = max(int(q["day"].max()) for q in prep.values())
    SG = C.day_signs(dmax - dmin + 1, rng, N_RW)
    for w in range(N_RW):
        Wrw[w] = VC.rw_world(prep, len(y), lambda dd, w=w: SG[w][dd - dmin])
    fams = {"shift": sh["t"], "shift_c": C.centred_t(sh["D"], sh["se"]), "rw": sdiff_k(Wrw[:, use], g[use], one[use], B)["t"],
            "boot": C.boot_worlds(y[use], g[use], one[use], C.E20.block_ids(t[use], WIN[0]), rng, N_W)["t"]}
    out = _lines_verdict(y[use], g[use], one[use], t[use], WIN[0], fams, nblk)
    out["data_ok"] = True
    out["n_high"], out["n_low"] = b["n_high"], b["n_low"]
    return out


# ============================================================================ entry
def main(which: str, record: bool = False, smoke: bool = False) -> dict:
    now = datetime.now(UTC)
    if not smoke and now < READ_ON:
        raise SystemExit(f"CTRPTY later reads on or after {READ_ON:%Y-%m-%d}")
    C.gate()
    as_of = AS_OF if not smoke else datetime(2027, 1, 2, tzinfo=UTC)
    st, closed, opened = stream(as_of)
    if which == "lsr":
        b = build_lsr(st, closed, as_of, win=(WIN[0], ENTRY_END) if not smoke else (C.ms(2026, 10, 1), C.ms(2026, 12, 20)))
        out = {"n": b["n"], "classified": b["classified"]} if smoke else read_lsr(b)
        hid = "MEC-LSR-SPECA-SIDE-L"
    elif which == "oiq":
        b = build_oiq(st, closed, opened, as_of, win=WIN if not smoke else (C.ms(2026, 10, 1), C.ms(2026, 12, 28)))
        out = {"n": b["n"], "with_group": b["states_with_group"], "warm": b["warm"]} if smoke else read_oiq(b)
        hid = "MEC-OIQUAD-CORE-L"
    elif which in ("vrp", "vrp_eth"):
        ent, sym = ("BTC", C.BTC) if which == "vrp" else ("ETH", C.ETH)
        b = build_vrp(st, closed, opened, as_of, ent, sym)
        out = {"n_high": b["n_high"], "n_low": b["n_low"], "days_with_class_after_2026_07": int(np.sum(b["V"]["cls"] > 0))} if smoke else read_vrp(b, st)
        hid = "PH-VRP-TREND-F"
    else:
        raise SystemExit(which)
    out["pins"] = pins()
    C.log(f"[later {which}{' smoke' if smoke else ''}]", {k: v for k, v in out.items() if k != "pins"})
    if smoke:
        return out
    C.save(f"later_{which}.json", out)
    if record and which != "vrp_eth":
        C.record(hid, "clean_holdout", out["verdict"], {k: v for k, v in out.items() if k not in ("pins",)},
                 note=f"CTRPTY later read {which} (frozen at the premise commit)", data="lake Bybit universe L 2027; lake ls / OI / DVOL")
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], record="record" in a, smoke="smoke" in a)
