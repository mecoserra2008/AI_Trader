"""BETATR IP-1 later reads (frozen at the premise commit; registered before any 2027 data of the window; read once on or after
2027-09-14): OVL-BASKTR-NI-BN-L and DIR-ALTLONG-TAIL-BN-L on spec A's 2027 H1 entries on the lake's Bybit universe-L bars (the venue
the desk trades; the bn1h files end 2026-12-28 and no job refreshes them).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.betatr.later [record]

stream   sideh.later._stream (frozen: edge19.later.bybit_stream(2027-09-07 00:00 UTC), robust_bc stop sigma, 1h paths from
         2026-06-01, walked by tstop.core.walk_symbol at k 4.0 from 2026-09-01).
basket   common.basket_index on the stream's own 1h paths (hour grid from 2026-06-01, sideh.common.coin_returns; constituents = non-BTC
         coins whose first path bar opened >= 30 days before the day start; >= 5 constituents), walked as BASKETUSDT through
         stopbn.data.frame_4h / signals_from_frame (as of 2027-09-07) / path_1h and tstop.core.walk_symbol at k 4.0 from 2026-09-01.
window   entries in [2027-01-04, 2027-06-28); daily P&L on the window's 175 calendar days (common.trade_daily with start / day_end =
         the window; trades still open at 2027-06-28 are marked there without an exit cost); the basket pays its rebalancing.
books    alt book = edge20.book.run_book (3 slots, the sector clause with sideh.later's labels and edge20.later.lake_rows btc_beta) on
         the window's non-BTC candidates; core = BTC + ETH + basket trades entered in the window, 1 R each; hedged long sleeve = the
         3-slot long-only non-BTC book, each trade hedged with the leave-one-out basket over its hours (sideh.common construction),
         one basket round trip at taker + slip per trade.
NI-L     dsr = SR(core) - SR(alt book); basic bounds from the widest q05 / q95 over the centred paired stationary bootstrap (20-day
         mean block), the centred paired whole-block (30-day) bootstrap and the centred random three-coin cores (all triples of the
         window stream's coins), 2,000 worlds each; supports iff dsr - q95 > -0.20; contradicts iff dsr - q05 < -0.20.
TAIL-L   dsr = SR(core + sleeve) - SR(core); lines = widest q95 / q05 over the centred whole-block bootstrap (both skews), block sign
         flips of the sleeve and placebo sleeves (side labels permuted within 30-day blocks, 500, centred); supports iff dsr > 0 and
         dsr > hi; contradicts iff dsr < lo.
DATA-FAILED (inconclusive): BTCUSDT has no 1h bar opening on or after 2027-09-06; the basket walk is not warm by 2027-01-04; fewer
         than 20 alt-book admissions or fewer than 8 hedged long-sleeve trades in the window. Refuses before 2027-09-14.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from itertools import combinations

import numpy as np

from . import common as C

READ_ON = datetime(2027, 9, 14, tzinfo=UTC)
AS_OF = datetime(2027, 9, 7, tzinfo=UTC)
WIN = (C.ms(2027, 1, 4), C.ms(2027, 6, 28))
WALK_START = C.ms(2026, 9, 1)
T0 = C.ms(2026, 6, 1)
N_W, N_PL = 2000, 500
PINS = ("ai_trader.research.betatr.common", "ai_trader.research.betatr.premise", "ai_trader.research.betatr.later", "ai_trader.research.sideh.later",
        "ai_trader.research.sideh.common", "ai_trader.research.edge19.later", "ai_trader.research.edge20.later", "ai_trader.research.edge20.book",
        "ai_trader.research.tstop.core", "ai_trader.agent.trend_sleeves")


def pins() -> dict:
    import importlib
    import inspect

    return {m: C.sha_file(inspect.getsourcefile(importlib.import_module(m))) for m in PINS}


def _walk_basket(bars: dict) -> tuple[list[dict], bool]:
    import polars as pl

    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.stopbn import data as SD
    from ai_trader.research.tstop import core as TK

    b1 = pl.DataFrame({"ts": bars["ts"].astype(np.int64), "o": bars["o"], "h": bars["h"], "l": bars["l"], "c": bars["c"],
                       "v": np.ones(len(bars["ts"])), "turnover": np.ones(len(bars["ts"]))})
    f4 = SD.frame_4h(C.BASKET, b1)
    sg = TS.signals_from_frame(C.BASKET, f4, AS_OF)
    lb = TS.lookback_bars()
    sv = np.asarray(sg.s["zoo_ew"], float).copy()
    sv[:lb] = np.nan
    d = {"close_ms": sg.close_ms, "close": sg.close, "sigma": sg.sigma4, "s": sv, "path": SD.path_1h(b1)}
    tr, op = TK.walk_symbol(C.BASKET, d, C.K, WALK_START, int(AS_OF.timestamp() * 1000))
    warm = bool(sg.warm and len(sg.close_ms) > lb and int(sg.close_ms[lb]) < WIN[0])
    allt = [dict(t) for t in tr] + ([{**op, "exit_ms": None, "net_r": None}] if op is not None else [])
    return allt, warm


def _daily(t: dict, cl: np.ndarray, costs: dict, nd: int, rebal=None) -> np.ndarray:
    ex = t.get("exit_ms")
    ex = C.INF if (ex is None or int(ex) > WIN[1]) else int(ex)
    net = float(t["net_r"]) if (ex < C.INF and t.get("net_r") is not None) else np.nan
    return C.trade_daily(int(t["side"]), float(t["entry"]), float(t["stop"]), int(t["entry_ms"]), ex, net, cl, costs, nd=nd, rebal=rebal,
                         t0=T0, start=WIN[0], day_end=WIN[1])


def build(st: dict, closed: list[dict], opened: list[dict]) -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.agent.trend_sleeves import _costs
    from ai_trader.research.clusx.later import _raw_labels_at
    from ai_trader.research.edge20 import book as EB
    from ai_trader.research.edge20 import later as EL
    from ai_trader.research.redata import common as RC
    from ai_trader.research.sideh import common as SH
    from ai_trader.research.sideh import premise as SP

    from . import premise as P

    costs = _costs()
    syms = list(st["symbols"])
    nh = int((int(AS_OF.timestamp() * 1000) - T0) // C.H1) + 24
    nd = int((WIN[1] - WIN[0]) // C.DAY)
    R = np.full((nh, len(syms)), np.nan)
    cl, first = {}, {}
    for j, s in enumerate(syms):
        p = st["data"][s]["path"]
        R[:, j] = SH.coin_returns(p["ts"], p["c"], T0, nh)
        cl[s] = P.ffill_closes(p["ts"], p["c"], nh, T0)
        first[s] = int(p["ts"][0]) if len(p["ts"]) else C.INF
    bi = C.basket_index(R, syms, first, T0)
    start_h = int(np.argmax(bi["n"] >= C.MIN_BASKET))
    bt, warm = _walk_basket(C.index_bars(bi["lc"], T0, start_h=start_h))
    cl[C.BASKET] = 100.0 * np.exp(bi["lc"])
    inwin = [t for t in closed + opened if WIN[0] <= int(t["entry_ms"]) < WIN[1]]
    coin = {s: np.zeros(nd) for s in syms}
    for t in inwin:
        coin[t["symbol"]] += _daily(t, cl[t["symbol"]], costs, nd)
    basket = np.zeros(nd)
    for t in bt:
        if WIN[0] <= int(t["entry_ms"]) < WIN[1]:
            basket += _daily(t, cl[C.BASKET], costs, nd, rebal=bi["turnover"])
    core = coin.get(C.BTC, np.zeros(nd)) + coin.get(C.ETH, np.zeros(nd)) + basket
    raw = _raw_labels_at()
    labels = {s: v for s, v in raw.items() if v and v not in RC.EXCLUDED_SECTORS and s not in RC.EXCLUDED_SYMBOLS and s != C.BTC}
    K = EB.Classes(syms, labels, rows=EL.lake_rows(syms, labels))
    cd = EB.candidates([t for t in closed], [t for t in opened], list(TS.UNIVERSE_L), start_ms=max(WIN[0], int(K.origin_ms[0])) if len(K.origin_ms) else WIN[0])
    cd["side"] = np.asarray([int(t["side"]) for t in cd["trades"]], np.int64)
    inw = cd["entry_ms"] < WIN[1]
    bs = {"cd": cd, "oidx": K.origin_index(cd["entry_ms"]), "table": K.table("sector")}
    nb = np.asarray([s != C.BTC for s in cd["sym"]]) & inw
    Dm = np.vstack([_daily(t, cl[t["symbol"]], costs, nd) for t in cd["trades"]]) if cd["trades"] else np.zeros((0, nd))
    Hm = np.zeros_like(Dm)
    c_rt = 2 * (costs["taker"] + costs["slip"]) / 1e4
    for i, t in enumerate(cd["trades"]):
        if t["symbol"] == C.BTC:
            continue
        cols = SH.constituents(syms, first, t["symbol"], int(t["entry_ms"]))
        ex = t.get("exit_ms")
        end = WIN[1] if (ex is None or int(ex) > WIN[1]) else int(ex)
        h0, h1 = SH.window(int(t["entry_ms"]), end, T0)
        h1 = min(max(h1, h0), nh)
        bm = SH.basket_mean(R[h0:h1][:, cols]) if cols else np.zeros(h1 - h0)
        dd = C.day_of(T0 + (np.arange(h0, h1, dtype=np.int64) + 1) * C.H1 - 1, WIN[0])
        ok = (dd >= 0) & (dd < nd)
        sd = abs(t["entry"] - t["stop"]) / t["entry"]
        np.add.at(Hm[i], dd[ok], -int(t["side"]) * bm[ok] / sd)
        if ex is not None and int(ex) <= WIN[1]:
            Hm[i, min(int(C.day_of(end - 1, WIN[0])), nd - 1)] -= c_rt / sd
    alt_m = SP.sub_book(bs, nb)
    long_m = SP.sub_book(bs, nb & (cd["side"] == 1))
    return {"coin": coin, "core": core, "alt": Dm[alt_m].sum(0), "sleeve": (Dm + Hm)[long_m].sum(0), "D": Dm, "H": Hm, "cd": cd, "bs": bs, "nb": nb,
            "n_alt": int(alt_m.sum()), "n_long": int(long_m.sum()), "basket_warm": warm, "nd": nd}


def read_ni(b: dict, rng) -> dict:
    x, y = b["core"], b["alt"]
    n = len(x)
    dsr = float(C.sharpe_rows(x)[0] - C.sharpe_rows(y)[0])
    ip = C.stat_boot_idx(n, N_W, rng)
    d_st = C.sharpe_rows(x[ip]) - C.sharpe_rows(y[ip]) - dsr
    d_wb = np.asarray([C.sharpe_rows(x[i])[0] - C.sharpe_rows(y[i])[0] for i in C.whole_block_idx(n, N_W, rng)]) - dsr
    tri = list(combinations(sorted(b["coin"]), 3))
    rcs = C.sharpe_rows(np.vstack([sum(b["coin"][s] for s in t) for t in tri])) - C.sharpe_rows(y)[0]
    d_rc = rcs - np.nanmedian(rcs)
    fams = {"paired_stat": d_st, "paired_block30": d_wb, "random_core": d_rc}
    q05 = min(float(np.nanpercentile(v, 5)) for v in fams.values())
    q95 = max(float(np.nanpercentile(v, 95)) for v in fams.values())
    cell = {"dsr": dsr, "q05": q05, "q95": q95, "LB": dsr - q95, "UB": dsr - q05, "data_ok": True}
    cell["verdict"] = "supports" if cell["LB"] > C.NI_MARGIN else ("contradicts" if cell["UB"] < C.NI_MARGIN else "inconclusive")
    return cell


def read_tail(b: dict, rng) -> dict:
    from ai_trader.research.sideh import premise as SP
    from ai_trader.research.specliq import common as SQ

    x, s = b["core"], b["sleeve"]
    n = len(x)
    dsr = float(C.sharpe_rows(x + s)[0] - C.sharpe_rows(x)[0])
    d_wb = np.asarray([C.sharpe_rows(x[i] + s[i])[0] - C.sharpe_rows(x[i])[0] for i in C.whole_block_idx(n, N_W, rng)]) - dsr
    nbk = int(np.ceil(n / C.BLOCK_D))
    flip = np.repeat(rng.choice([-1.0, 1.0], size=(N_W, nbk)), C.BLOCK_D, axis=1)[:, :n]
    d_fl = C.sharpe_rows(x[None, :] + flip * s[None, :]) - C.sharpe_rows(x)[0]
    d_fl = d_fl - np.nanmean(d_fl)
    cd, nb = b["cd"], b["nb"]
    blk = C.E20.block_ids(cd["entry_ms"], WIN[0])
    pl = []
    for _ in range(N_PL):
        L = cd["side"].copy()
        L[nb] = SQ.perm_within(cd["side"][nb], blk[nb], rng)
        pl.append((b["D"] + b["H"])[SP.sub_book(b["bs"], nb & (L == 1))].sum(0))
    d_pl = C.sharpe_rows(x[None, :] + np.vstack(pl)) - C.sharpe_rows(x)[0]
    d_pl = d_pl - np.nanmean(d_pl)
    fams = (d_wb, -d_wb, d_fl, d_pl)
    hi = max(float(np.nanpercentile(v, 95)) for v in fams)
    lo = min(float(np.nanpercentile(v, 5)) for v in fams)
    cell = {"dsr": dsr, "lo": lo, "hi": hi, "data_ok": True}
    cell["verdict"] = "supports" if (dsr > 0 and dsr > hi) else ("contradicts" if dsr < lo else "inconclusive")
    return cell


def read(now: datetime | None = None, record: bool = False) -> dict:
    from ai_trader.research.sideh import later as SL

    now = now or datetime.now(UTC)
    if now < READ_ON:
        raise SystemExit(f"BETATR later reads run on or after {READ_ON:%Y-%m-%d}")
    pr = C.gate()
    st, closed, opened = SL._stream()
    btc_ok = st["last_1h"].get(C.BTC, 0) >= C.ms(2027, 9, 6)
    b = build(st, closed, opened)
    ok = bool(btc_ok and b["basket_warm"] and b["n_alt"] >= 20)
    rng = np.random.default_rng(C.SEED + 9000)
    bad = {"data_ok": False, "verdict": "inconclusive", "n_alt": b["n_alt"], "n_long": b["n_long"], "btc_ok": btc_ok, "basket_warm": b["basket_warm"]}
    ni = read_ni(b, rng) if ok else bad
    tl = read_tail(b, rng) if (ok and b["n_long"] >= 8) else bad
    out = {"OVL-BASKTR-NI-BN-L": ni, "DIR-ALTLONG-TAIL-BN-L": tl, "pins": pins(), "premise_all_pass": pr["all_pass"]}
    C.save("later.json", out)
    if record:
        for hid, cell in (("OVL-BASKTR-NI-BN-L", ni), ("DIR-ALTLONG-TAIL-BN-L", tl)):
            C.record(hid, "clean_holdout", cell["verdict"], cell, note="BETATR later read (betatr.later.read)")
    return out


if __name__ == "__main__":
    print(read(record="record" in sys.argv[1:]))
