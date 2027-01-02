"""MLFILT later read (IP-1; frozen at the registration commit): OVL-MLFILT-BY-L on 2027 H1 Bybit-only spec A entries.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.mlfilt.later

BLOCKED at registration: the Bybit-only universe is not in the lake and no job refreshes data/research/casclong/by1h; the read needs a
user-approved refresh (Bybit USDT perp 1h klines for CAPTRUE's 595 coins through at least 2027-09-07, appended; IDEATION-23 data gap
3). Nothing is downloaded here. Before 2027-09-14 the read refuses.

Construction (the parent's registered statistic; nulls recomputed at the read):
  stream    specliq.later._window_stream (frozen there; bybook.later's construction): trades entered in [2027-01-04, 2027-06-28).
  features  premise.features' eight features on by1h bars opening before 2027-09-07 (sigma recovered from the stop: |ln(stop /
            entry)| / 3.96); breadth B = 0.5 for every window trade unless CLUSX's frozen by1h partitions have an origin in force
            within 35 days of the entry (then CLUSBR's construction is NOT re-run here: B = 0.5 and the read says so).
  filter    the registered logistic walk-forward: origins 2027-01-04 and the month starts 2027-02-01 .. 2027-06-01; training = the
            frozen stream's closed trades plus window trades, entry < origin - 30 days and exit < origin; keep above the training
            median score.
  statistic D = mean net R (kept) - mean net R (all window test trades, closed); CR1 over 30-day blocks from 2027-01-04; lines = widest
            q95 / q05 over perm_month (centred), shufm_real, shufg_real (1,000 worlds each) and the whole-block bootstrap (both skews,
            2,000 each) on the real kept set; supports iff D > 0 and t > hi; contradicts iff t < lo.
  DATA-FAILED (inconclusive) with < 100 coins with a bar opening on or after 2027-09-06 or < 200 closed window trades.
"""

from __future__ import annotations

import numpy as np

from . import common as C

READ_FROM = C.ms(2027, 9, 14)
AS_OF_MS = C.ms(2027, 9, 7)
WIN = (C.ms(2027, 1, 4), C.ms(2027, 6, 28))
MIN_COINS, MIN_TRADES = 100, 200


def _features(S: dict, end_ms: int = AS_OF_MS) -> tuple[np.ndarray, int]:
    from datetime import UTC, datetime

    from ai_trader.research.captrue import common as CC
    from ai_trader.research.captrue import data as CD

    syms = sorted(set(S["symbol"].tolist()))
    n = len(S["entry_ms"])
    d0 = C.GRID_START // C.DAY
    nd = int((end_ms - C.GRID_START) // C.DAY) + 1
    t0 = C.GRID_START
    nh = int((end_ms - C.GRID_START) // C.H1) + 24
    Q = np.zeros((len(syms), nd))
    first = np.full(len(syms), 10**9, np.int64)
    last = np.full(len(syms), -1, np.int64)
    first_ms = np.full(n, C.INF, np.int64)
    s_ent, beta = np.full(n, np.nan), np.full(n, np.nan)
    h_end = ((S["entry_ms"].astype(np.int64) - t0) // C.H1).astype(np.int64)
    old = (CC.AS_OF, CC.BY_END)
    CC.AS_OF, CC.BY_END = datetime.fromtimestamp(end_ms / 1000, UTC), end_ms
    fresh = 0
    try:
        bb = C.SQ.read_bars("BTCUSDT")
        rb = C.SQ.coin_returns(bb, t0, nh, burn=0)
        st, _, _ = CD.coin_stream("BTCUSDT")
        db = st["data"]["BTCUSDT"]
        btc_s = dict(zip(np.asarray(db["close_ms"], np.int64).tolist(), np.asarray(db["s"], float).tolist()))
        for k, s in enumerate(syms):
            ii = np.flatnonzero(S["symbol"] == s)
            b = C.SQ.read_bars(s)
            if b is None:
                continue
            keep = b["ts"] < end_ms
            b = {kk: (v[keep] if isinstance(v, np.ndarray) else v) for kk, v in b.items()}
            if len(b["ts"]) == 0:
                continue
            fresh += int(b["ts"][-1] >= end_ms - C.DAY)
            Q[k], first[k], last[k] = C.SQ.qv_days(b, d0, nd)
            first_ms[ii] = b["first_ms"]
            r = C.SQ.coin_returns(b, t0, nh)
            for i in ii:
                beta[i] = C.beta_at(r, rb, int(h_end[i]))
            cs, _, _ = CD.coin_stream(s)
            if cs is not None:
                cm = np.asarray(cs["data"][s]["close_ms"], np.int64)
                j = np.searchsorted(cm, S["entry_ms"][ii])
                ok = (j < len(cm)) & (cm[np.minimum(j, len(cm) - 1)] == S["entry_ms"][ii])
                s_ent[ii[ok]] = np.asarray(cs["data"][s]["s"], float)[j[ok]]
    finally:
        CC.AS_OF, CC.BY_END = old
    _, T = C.SQ.tercile_table(Q, first, last)
    P = C.pct_rank(T)
    row = np.asarray([syms.index(s) for s in S["symbol"]], np.int64)
    dg = (S["entry_ms"] // C.DAY - d0).astype(np.int64)
    side = S["side"].astype(float)
    sigma = np.abs(np.log(np.asarray(S["stop"], float) / np.asarray(S["entry"], float))) / C.BS.K_STOP
    btc = np.nan_to_num(side * np.asarray([btc_s.get(int(t), np.nan) for t in S["entry_ms"]], float), nan=0.0)
    young = C.young_flag(S["entry_ms"].astype(np.int64), first_ms)
    X = np.c_[np.abs(s_ent), np.log(sigma), P[row, dg], young.astype(float), side, np.full(n, 0.5), btc, beta]
    return X, fresh


def read(now_ms: int | None = None, rng=None) -> dict:
    from ai_trader.core.time import now
    from ai_trader.research.bystream import common as BS
    from ai_trader.research.specliq import later as SL

    t = now_ms if now_ms is not None else int(now().timestamp() * 1000)
    if t < READ_FROM:
        raise SystemExit("MLFILT later read refuses before 2027-09-14")
    rng = rng or np.random.default_rng(C.SEED + 900)
    C.gate()
    S0 = BS.read_stream()
    X0 = C.load_features()["X"]
    S1, _ = SL._window_stream()
    X1, fresh = _features(S1)
    out = {"fresh_coins": fresh, "breadth": "0.5 for every window trade (CLUSBR's construction not re-run)"}
    closed1 = S1["exit_i"] < C.INF
    if fresh < MIN_COINS or closed1.sum() < MIN_TRADES:
        return {**out, "data_failed": True, "closed_window_trades": int(closed1.sum())}
    X = np.r_[X0, X1]
    R = np.r_[S0["R"], S1["R"]]
    e = np.r_[S0["entry_ms"], S1["entry_ms"]].astype(np.int64)
    closed = np.r_[S0["exit_i"] < C.INF, closed1]
    ex = np.where(closed, np.r_[S0["exit_i"], S1["exit_i"]], C.INF).astype(np.int64)
    win = np.r_[np.zeros(len(S0["R"]), bool), np.ones(len(S1["R"]), bool)]
    orgs = [WIN[0]] + [C.ms(2027, m, 1) for m in range(2, 7)]
    blk = (e // C.DAY - WIN[0] // C.DAY) // C.BLOCK_D
    mon = C.month_id(e)

    def stat(kept, tested, y):
        a = tested & win & closed
        ix = np.flatnonzero(a)
        return C.dstat(y[ix], kept[ix], np.ones(len(ix), bool), blk[ix]), ix

    w = C.walk(X, R, e, ex, closed, orgs)
    st, ix = stat(w["kept"], w["tested"], R)
    ci = np.flatnonzero(closed)
    tn = {"perm_month": [], "shufm_real": [], "shufg_real": []}
    for _ in range(C.N_WORLD):
        p = C.perm_within(np.arange(len(ci)), mon[ci], rng)
        Rp = R.copy()
        Rp[ci] = R[ci][p]
        wk = C.walk(X, Rp, e, ex, closed, orgs)
        a, _ = stat(wk["kept"], wk["tested"], Rp)
        b, _ = stat(wk["kept"], wk["tested"], R)
        g = rng.permutation(len(ci))
        Rg = R.copy()
        Rg[ci] = R[ci][g]
        wg = C.walk(X, Rg, e, ex, closed, orgs)
        c, _ = stat(wg["kept"], wg["tested"], R)
        tn["perm_month"].append((a["D"], a["se"]))
        tn["shufm_real"].append(b["t"])
        tn["shufg_real"].append(c["t"])
    pm = np.asarray(tn["perm_month"], float)
    tn["perm_month"] = (pm[:, 0] - np.nanmean(pm[:, 0])) / pm[:, 1]
    tn["shufm_real"] = np.asarray(tn["shufm_real"], float)
    tn["shufg_real"] = np.asarray(tn["shufg_real"], float)
    for sgn, fam in ((1.0, "blockboot+"), (-1.0, "blockboot-")):
        tn[fam] = C.blockboot(R[ix], w["kept"][ix], blk[ix], rng, C.N_BOOT, sgn)["t"]
    thr = C.lines(tn)
    c = C.t_cell(st["D"], st["se"], thr, tn)
    out["OVL-MLFILT-BY-L"] = {**c, "nK": st["nK"], "nA": st["nA"], "verdict": "supports" if c["pass"] else ("contradicts" if c["contra"] else "inconclusive")}
    return out


def main() -> dict:
    res = read()
    C.save("later_res.json", res)
    C.log(res)
    return res


if __name__ == "__main__":
    main()
