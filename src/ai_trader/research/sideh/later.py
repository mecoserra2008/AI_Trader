"""SIDEH IP-1 later reads (frozen at the premise commit; registered before any 2027 data of the window; read once on or after
2027-09-14): MEC-SPECA-SIDEH-BN-L, DIR-SPECA-RESID-BN-L and OVL-SPECA-LONGONLY-BN-L on spec A's 2027 H1 entries on the lake's
Bybit universe-L bars (the venue the desk trades; the bn1h files end 2026-12-28 and no job refreshes them).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.sideh.later [record]

stream   edge19.later.bybit_stream(2027-09-07 00:00 UTC) (frozen: lake Bybit universe L, robust_bc stop sigma, 1h paths from
         2026-06-01), walked by tstop.core.walk_symbol at k 4.0 from 2026-09-01 (edge20.later's construction); closed trades entered in
         [2027-01-04, 2027-06-28); non-BTC for MEC / DIR.
hedge    common's HEDGE CONSTRUCTION on the stream's own 1h paths (hour grid from 2026-06-01; constituents need a first bar >= 30 days
         before the entry; LOO equal-weight alt basket; >= 5 present constituents per hour).
MEC-L    D = mean hR (shorts) - mean hR (longs); CR1 over 30-day blocks from 2027-01-04; lines = widest q95 / q05 over the real-noise
         families of the premise (blockboot+-, perm30 and dayshift centred, coinboot+-, dayboot+-; 1,000 worlds each) computed on the
         window; supports iff D < 0 and t < lo; contradicts iff t > hi.
DIR-L    mean hR; lines from the whole-block bootstrap of both skews (2,000 worlds each); supports iff D > 0 and t > hi; contradicts iff
         t < lo.
OVL-L    the 3-slot books from flat at 2027-01-04 (candidates = the window stream's trades, closed and open, entered from 2027-01-04;
         the sector clause with config/sectors.yaml as committed on the last origin/main commit before 2027-01-01 and btc_beta from the
         lake rows, edge20.later.lake_rows); long-only vs two-sided; D = R per day over every 30-day block of [2027-01-04, 2027-06-28)
         (closed trades' net R by entry); lines = widest over blockboot+- (centred daily blocks, 2,000 each) and perm30 / dayshift
         placebo long books (500 each, centred); supports iff D > 0 and t > hi; contradicts iff t < lo.
DATA-FAILED (inconclusive): BTCUSDT has no 1h bar opening on or after 2027-09-06; fewer than 60 non-BTC closed trades or fewer than
         20 on either side (MEC / DIR); fewer than 10 long-book admissions (OVL). Refuses before 2027-09-14.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np

from . import common as C

READ_ON = datetime(2027, 9, 14, tzinfo=UTC)
AS_OF = datetime(2027, 9, 7, tzinfo=UTC)
WIN = (C.ms(2027, 1, 4), C.ms(2027, 6, 28))
WALK_START = C.ms(2026, 9, 1)
T0 = C.ms(2026, 6, 1)
N_W, N_BOOT, N_BOOK = 1000, 2000, 500
PINS = ("ai_trader.research.sideh.common", "ai_trader.research.sideh.premise", "ai_trader.research.sideh.later", "ai_trader.research.edge19.later",
        "ai_trader.research.edge20.later", "ai_trader.research.edge20.book", "ai_trader.research.tstop.core", "ai_trader.agent.trend_sleeves")


def pins() -> dict:
    import importlib
    import inspect

    return {m: C.sha_file(inspect.getsourcefile(importlib.import_module(m))) for m in PINS}


def _stream():
    from ai_trader.research.edge19.later import bybit_stream
    from ai_trader.research.tstop import core as TK

    st = bybit_stream(AS_OF)
    closed, opened = [], []
    for s in st["symbols"]:
        tr, op = TK.walk_symbol(s, st["data"][s], C.E20.K, WALK_START, int(AS_OF.timestamp() * 1000))
        closed += [dict(t) for t in tr]
        if op is not None:
            opened.append({**op, "exit_ms": None, "why": "open", "net_r": None})
    return st, closed, opened


def hedged(st: dict, tt: list[dict]) -> dict:
    syms = list(st["symbols"])
    nh = int((int(AS_OF.timestamp() * 1000) - T0) // C.H1) + 24
    R = np.full((nh, len(syms)), np.nan)
    first = {}
    for j, s in enumerate(syms):
        p = st["data"][s]["path"]
        R[:, j] = C.coin_returns(p["ts"], p["c"], T0, nh)
        first[s] = int(p["ts"][0]) if len(p["ts"]) else C.INF
    out = {k: [] for k in ("hR", "side", "entry_ms", "R", "h0", "h1", "s")}
    for t in tt:
        cols = C.constituents(syms, first, t["symbol"], int(t["entry_ms"]))
        h0, h1 = C.window(int(t["entry_ms"]), int(t["exit_ms"]), T0)
        mv = float(C.basket_mean(R[h0:h1][:, cols]).sum()) if cols else np.nan
        s = abs(t["entry"] - t["stop"]) / t["entry"]
        out["hR"].append(float(t["net_r"]) - int(t["side"]) * mv / s)
        out["side"].append(int(t["side"]))
        out["entry_ms"].append(int(t["entry_ms"]))
        out["R"].append(float(t["net_r"]))
    return {k: np.asarray(v) for k, v in out.items() if v}


def _verdict(c: dict, lower: bool) -> str:
    if lower:
        return "supports" if (c["D"] < 0 and c["t"] < c["lo"]) else ("contradicts" if c["t"] > c["hi"] else "inconclusive")
    return "supports" if (c["D"] > 0 and c["t"] > c["hi"]) else ("contradicts" if c["t"] < c["lo"] else "inconclusive")


def read_side_resid(st: dict, closed: list[dict]) -> tuple[dict, dict]:
    from ai_trader.research.specliq import common as SQ

    tt = [t for t in closed if WIN[0] <= t["entry_ms"] < WIN[1] and t["symbol"] != C.BTC]
    btc_ok = st["last_1h"].get(C.BTC, 0) >= C.ms(2027, 9, 6)
    H = hedged(st, tt) if tt else {}
    ok = bool(btc_ok and len(tt) >= 60 and min(int(np.sum(H["side"] == -1)), int(np.sum(H["side"] == 1))) >= 20)
    if not ok:
        bad = {"data_ok": False, "n": len(tt), "pass": False, "contra": False}
        return {**bad, "verdict": "inconclusive"}, {**bad, "verdict": "inconclusive"}
    e = H["entry_ms"]
    blk = C.E20.block_ids(e, WIN[0])
    day = e // C.DAY - WIN[0] // C.DAY
    nd = int(day.max() + 1)
    coin = np.unique([t["symbol"] for t in tt], return_inverse=True)[1]
    y, sd = H["hR"], H["side"]
    rng = np.random.default_rng(C.SEED + 7000)
    tn = {}
    for fam in C.SIDE_LINE_FAMS:
        r = SQ.t_worlds(fam, y, sd, -1, 1, blk, blk, day, coin, nd, rng, N_W)
        if fam == "dayshift":
            Dc = r["D"] - np.nanmean(r["D"])
            r = {**r, "t": np.where(r["se"] > 0, Dc / r["se"], np.nan)}
        tn[fam] = r["t"]
    thr = C.lines(tn)
    d = C.diff2(y, sd == -1, sd == 1, blk)
    ph, pl = C.pvals(d["t"], tn)
    mec = {**d, **thr, "p_hi": ph, "p_lo": pl, "data_ok": True, "raw_net_R": C.diff2(H["R"], sd == -1, sd == 1, blk)}
    mec["verdict"] = _verdict(mec, lower=True)
    yc = y - y.mean()
    tn2 = {"blockboot+": C.blockboot1(yc, blk, rng, N_BOOT)["t"], "blockboot-": C.blockboot1(-yc, blk, rng, N_BOOT)["t"]}
    thr2 = C.lines(tn2)
    m1 = C.mean1(y, blk)
    ph2, pl2 = C.pvals(m1["t"], tn2)
    dr = {**m1, **thr2, "p_hi": ph2, "p_lo": pl2, "data_ok": True}
    dr["verdict"] = _verdict(dr, lower=False)
    return mec, dr


def read_book(st: dict, closed: list[dict], opened: list[dict]) -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.clusx.later import _raw_labels_at
    from ai_trader.research.edge20 import book as EB
    from ai_trader.research.edge20 import later as EL
    from ai_trader.research.redata import common as RC
    from ai_trader.research.specliq import common as SQ

    from . import premise as P

    raw = _raw_labels_at()
    labels = {s: v for s, v in raw.items() if v and v not in RC.EXCLUDED_SECTORS and s not in RC.EXCLUDED_SYMBOLS and s != C.BTC}
    rows = EL.lake_rows(st["symbols"], labels)
    K = EB.Classes(st["symbols"], labels, rows=rows)
    cd = EB.candidates(closed, opened, list(TS.UNIVERSE_L), start_ms=max(WIN[0], int(K.origin_ms[0])) if len(K.origin_ms) else WIN[0])
    cd["side"] = np.asarray([int(t["side"]) for t in cd["trades"]], np.int64)
    bs = {"cd": cd, "oidx": K.origin_index(cd["entry_ms"]), "table": K.table("sector")}
    both = P.sub_book(bs, np.ones(len(cd["sym"]), bool))
    lng = P.sub_book(bs, cd["side"] == 1)
    m = (cd["entry_ms"] >= WIN[0]) & (cd["entry_ms"] < WIN[1]) & np.isfinite(cd["R"])
    if int((m & lng).sum()) < 10:
        return {"data_ok": False, "n_long": int((m & lng).sum()), "verdict": "inconclusive"}
    nb = int(np.ceil((WIN[1] - WIN[0]) / C.DAY / C.BLOCK_D))
    w = np.full(nb, float(C.BLOCK_D))
    w[-1] = (WIN[1] - WIN[0]) / C.DAY - C.BLOCK_D * (nb - 1)
    b = C.E20.block_ids(cd["entry_ms"], WIN[0])

    def dvec(a1):
        d = np.zeros(nb)
        np.add.at(d, b[m & a1], cd["R"][m & a1])
        np.add.at(d, b[m & both], -cd["R"][m & both])
        return d

    d = dvec(lng)
    D, t = C.E20.t_stat(d, w)
    D, t = float(D[0]), float(t[0])
    rng = np.random.default_rng(C.SEED + 8000)
    tn = {}
    dc = d - D * w
    for sg, name in ((1.0, "blockboot+"), (-1.0, "blockboot-")):
        idx = rng.integers(0, nb, size=(N_BOOT, nb))
        tn[name] = C.E20.t_stat(sg * dc[idx], w[idx])[1]
    blkc = C.E20.block_ids(cd["entry_ms"], WIN[0])
    day = cd["entry_ms"] // C.DAY - cd["entry_ms"].min() // C.DAY
    nd = int(day.max() + 1)
    for name in ("perm30", "dayshift"):
        Ds, ts_ = [], []
        for _ in range(N_BOOK):
            L = SQ.perm_within(cd["side"], blkc, rng) if name == "perm30" else SQ.shift_labels(cd["side"], day, nd, int(rng.integers(C.SHIFT_MIN_D, max(nd - C.SHIFT_MIN_D, C.SHIFT_MIN_D + 1))), rng)
            Dw, tw = C.E20.t_stat(dvec(P.sub_book(bs, L == 1)), w)
            Ds.append(float(Dw[0]))
            ts_.append(float(tw[0]))
        Ds, ts_ = np.asarray(Ds), np.asarray(ts_)
        with np.errstate(divide="ignore", invalid="ignore"):
            se = np.abs(Ds / ts_)
            tn[name] = (Ds - np.nanmean(Ds)) / se
    thr = C.lines(tn)
    ph, pl = C.pvals(t, tn)
    cell = {"D": D, "t": t, **thr, "p_hi": ph, "p_lo": pl, "n_long": int((m & lng).sum()), "n_both": int((m & both).sum()), "data_ok": True}
    cell["verdict"] = _verdict(cell, lower=False)
    return cell


def read(now: datetime | None = None, record: bool = False) -> dict:
    now = now or datetime.now(UTC)
    if now < READ_ON:
        raise SystemExit(f"SIDEH later reads run on or after {READ_ON:%Y-%m-%d}")
    pr = C.gate()
    st, closed, opened = _stream()
    mec, dr = read_side_resid(st, closed)
    bk = read_book(st, closed, opened)
    out = {"MEC-SPECA-SIDEH-BN-L": mec, "DIR-SPECA-RESID-BN-L": dr, "OVL-SPECA-LONGONLY-BN-L": bk, "pins": pins(), "premise_all_pass": pr["all_pass"]}
    C.save("later.json", out)
    if record:
        for hid, cell in (("MEC-SPECA-SIDEH-BN-L", mec), ("DIR-SPECA-RESID-BN-L", dr), ("OVL-SPECA-LONGONLY-BN-L", bk)):
            C.record(hid, "clean_holdout", cell["verdict"], cell, note="SIDEH later read (sideh.later.read)")
    return out


if __name__ == "__main__":
    print(read(record="record" in sys.argv[1:]))
