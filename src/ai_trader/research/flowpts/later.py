"""MEC-FLOWPTS-R72-F, the forward read (frozen at the premise commit; registered before any 2027 state of the window; read once on or
after the stated date).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.flowpts.later mec

Stream: EDGE20's frozen 2027 stream (edge20.later._stream_trades: the lake's Bybit universe-L bars, frames as of 2027-09-07 00:00 UTC,
1h paths from 2026-06-01, spec A walked by tstop.core.walk_symbol at k 4.0 from 2026-09-01), the same stream as MEC-OIEXH-R72-L and
MEC-DRVEXT-R72-L. States: oiexh.common.state_idx (>= 24 h after entry, strictly before the own exit; open trades to 2027-09-07) at 4h
closes t in [2027-01-04, 2027-07-01). Flow points: the card's own functions on the card's own venue (common.state_points: the frozen
challenge.Data.flow_1m / Data.liquidations called once per symbol as of 2027-09-07, the window (t - 72 h, t - 1 min] of 1 m candles and
liquidations known by t; flow_features / liq_features / build_card's 24 h coverage rule / score_points); F = any of F_imb, F_cvd,
F_large, F_liq on (F_liq as coded); a state is scored iff its 24 h flow coverage is >= 0.5. R72 = oiexh.common.r72 (H-CH3D-1's unit,
stop on 1h bars, rule exit ignored). D = mean R72(F on) - mean R72(F off) over scored states with finite R72; t = D / CR1 se over
30-day state-time blocks from 2027-01-04 (oiexh.common.contrast_t).
Lines (computed at the read, procedure frozen here): common.lines over (i) placebo worlds: each state's label replaced by the frozen
bank's label (data/research/flowpts/bank.json, the 2026-11-10 .. 12-31 flow series, same symbol, side and 4h slot) shifted by every
whole number of days k = 0 .. L - 1 (circular over the bank's L days), t both signed and one-sided; (ii) circular re-pairing of R72
against the real labels, B = 30 and min(90, span / 4) days, both signs; lo = min(smallest q05, -t_{G-1}(0.95)), hi = max(largest q95,
+t_{G-1}(0.95)). supports iff D < 0 and t < lo; contradicts iff D > 0 and t > hi. DATA-FAILED (inconclusive) with fewer than 300 F-on
or F-off scored states with a finite R72, fewer than half of the window's states scored, or no BTCUSDT 1h bar opening on or after
2027-09-06. Companions (no verdict weight): each point's D and t; F with the F_liq USD 5,000 floor; longs / shorts; the scored share.
Refuses before 2027-09-14 and without the premise's all_pass.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np

from . import common as C

READ_ON = datetime(2027, 9, 14, tzinfo=UTC)
AS_OF = datetime(2027, 9, 7, tzinfo=UTC)
WIN = (C.ms(2027, 1, 4), C.ms(2027, 7, 1))
MIN_N = 300
PINS = ("ai_trader.research.flowpts.common", "ai_trader.research.flowpts.later", "ai_trader.research.oiexh.common", "ai_trader.research.edge20.common",
        "ai_trader.research.edge20.later", "ai_trader.research.edge19.later", "ai_trader.research.tstop.core", "ai_trader.agent.trend_sleeves",
        "ai_trader.desk.challenge")


def pins() -> dict:
    import importlib
    import inspect

    return {m: C.sha_file(inspect.getsourcefile(importlib.import_module(m))) for m in PINS}


def state_points(data, sym: str, t_ms: np.ndarray, side: np.ndarray, as_of: datetime) -> dict:
    """Per state (t, side) of one symbol: F / F_floor codes and the four points (-1 = not scored)."""
    t_ms = np.asarray(t_ms, np.int64)
    n = len(t_ms)
    out = {"F": np.full(n, C.NA, np.int8), "F_floor": np.full(n, C.NA, np.int8), **{k: np.full(n, -1, np.int8) for k in C.FLOW_KEYS}}
    if n == 0:
        return out
    from datetime import timedelta

    m1, liq = C.load_symbol(data, sym, datetime.fromtimestamp(int(t_ms.min()) / 1000, UTC) - timedelta(hours=C.WIN_H + 1), as_of)
    for i in range(n):
        t = datetime.fromtimestamp(int(t_ms[i]) / 1000, UTC)
        w, q = C.window(m1, liq, t)
        r = C.points_at(w, q, t, int(side[i]))
        if not r["scored"]:
            continue
        for k in C.FLOW_KEYS:
            out[k][i] = r["pts"].get(k, -1)
        out["F"][i] = C.ON if C.any_on(r["pts"]) else C.OFF
        fp = dict(r["pts"])
        if "F_liq" in fp:
            fp["F_liq"] = int(fp["F_liq"] == 1 and float(r["own"] or 0.0) >= C.LIQ_FLOOR_USD)
        out["F_floor"][i] = C.ON if C.any_on(fp) else C.OFF
    return out


def panel(st: dict, trades: list[dict], data, end_ms: int, win: tuple[int, int], as_of: datetime) -> dict:
    syms = st["symbols"]
    cols = {k: [] for k in ("trade", "sym", "side", "t", "y")}
    for n, tr in enumerate(trades):
        s = tr["symbol"]
        d = st["data"][s]
        ix = C.state_idx(tr, d, end_ms)
        if len(ix) == 0:
            continue
        t = np.asarray(d["close_ms"], np.int64)[ix]
        m = (t >= win[0]) & (t < win[1])
        if not m.any():
            continue
        ix, t = ix[m], t[m]
        cols["trade"].append(np.full(len(ix), n))
        cols["sym"].append(np.full(len(ix), syms.index(s)))
        cols["side"].append(np.full(len(ix), int(tr["side"])))
        cols["t"].append(t)
        cols["y"].append(C.r72(tr, d, ix))
    P = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in cols.items()}
    for k in ("trade", "sym", "side", "t"):
        P[k] = P[k].astype(np.int64)
    labs = {k: np.full(len(P["t"]), C.NA if k.startswith("F") and k in ("F", "F_floor") else -1, np.int8) for k in ("F", "F_floor", *C.FLOW_KEYS)}
    for n_s, s in enumerate(syms):
        m = P["sym"] == n_s
        if not m.any():
            continue
        sp = state_points(data, s, P["t"][m], P["side"][m], as_of)
        for k in labs:
            labs[k][m] = sp[k]
    P.update(labs)
    return P


def evaluate(P: dict, bank: dict, syms: list[str], win0: int) -> dict:
    """The registered reading on a panel (pure given the panel and the bank)."""
    y, lab = P["y"], P["F"]
    fin = np.isfinite(y)
    nA, nB = int(((lab == C.ON) & fin).sum()), int(((lab == C.OFF) & fin).sum())
    cell = {"n_on": nA, "n_off": nB, "n_states": int(len(y)), "scored_share": float(np.mean(lab != C.NA)) if len(y) else 0.0, "pass": False, "contra": False}
    if min(nA, nB) < MIN_N or cell["scored_share"] < 0.5:
        return {**cell, "data_ok": False}
    blk = C.E20.block_ids(P["t"], win0)
    u, inv = np.unique(blk, return_inverse=True)
    G = int(len(u))
    D, t = C.contrast_t(*C.contrast_blocks(inv, lab, y, G, C.ON, C.OFF))
    nd = len(next(iter(bank.values()))["1"]["F"]) // 6
    tk = []
    for k in range(nd):
        lp = C.placebo_labels(bank, syms, P["sym"], P["side"], P["t"], k)
        tk.append(float(C.contrast_t(*C.contrast_blocks(inv, lp, y, G, C.ON, C.OFF))[1][0]))
    tk = np.asarray(tk)
    span = (P["t"].max() - P["t"].min()) / C.DAY
    rep = {f"repair_{B}": C.repair_t(P["t"], lab, y, inv, G, min(B, span / 4)) for B in (30, 90)}
    fams = {"placebo_raw": np.r_[tk, -tk], "placebo_raw_onesided": tk, **{k: np.r_[v, -v] for k, v in rep.items()}}
    thr = C.lines(fams, G)
    comp = {}
    for k in (*C.FLOW_KEYS, "F_floor"):
        lk = P[k] if k == "F_floor" else np.where(P[k] == 1, C.ON, np.where(P[k] == 0, C.OFF, C.NA)).astype(np.int8)
        dd, tt = C.contrast_t(*C.contrast_blocks(inv, lk, y, G, C.ON, C.OFF))
        comp[k] = {"D": float(dd[0]), "t": float(tt[0]), "n_on": int(((lk == C.ON) & fin).sum())}
    for nm, sd in (("longs", 1), ("shorts", -1)):
        mm = P["side"] == sd
        dd, tt = C.contrast_t(*C.contrast_blocks(inv[mm], lab[mm], y[mm], G, C.ON, C.OFF))
        comp[nm] = {"D": float(dd[0]), "t": float(tt[0])}
    return {**cell, "data_ok": True, "D": float(D[0]), "t": float(t[0]), "lo": thr["lo"], "hi": thr["hi"], "lines": thr, "blocks": G,
            "pass": bool(D[0] < 0 and t[0] < thr["lo"]), "contra": bool(D[0] > 0 and t[0] > thr["hi"]), "companions": comp}


def read_mec(now: datetime | None = None, record: bool = False) -> dict:
    from ai_trader.research.edge20 import later as EL

    hid = "MEC-FLOWPTS-R72-F"
    now = now or datetime.now(UTC)
    if now < READ_ON:
        raise SystemExit(f"{hid} reads on or after {READ_ON:%Y-%m-%d}")
    pr = C.gate()
    bank = C.load("bank.json")["bank"]
    st, closed, opened = EL._stream_trades()
    btc_ok = "BTCUSDT" in st["symbols"] and st["last_1h"].get("BTCUSDT", 0) >= C.ms(2027, 9, 6)
    cell: dict = {"pass": False, "contra": False, "data_ok": False}
    if btc_ok:
        data = C.desk_data()
        C.lake_limits(data)
        P = panel(st, closed + opened, data, int(AS_OF.timestamp() * 1000), WIN, AS_OF)
        cell = evaluate(P, bank, st["symbols"], WIN[0])
    v = "supports" if cell.get("pass") else ("contradicts" if cell.get("contra") else "inconclusive")
    out = {"id": hid, "data_ok": bool(cell.get("data_ok")) and btc_ok, "cell": cell, "verdict": v, "pins": pins(), "premise_all_pass": pr["all_pass"]}
    if record:
        C.record(hid, "clean_holdout", v, {**cell, "data_ok": out["data_ok"]}, note="FLOWPTS forward read (flowpts.later.read_mec)")
    return out


if __name__ == "__main__":
    for part in sys.argv[1:]:
        print({"mec": read_mec}[part]())
