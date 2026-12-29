"""MODELRISK later / forward reads (frozen at registration; IP-1). Nothing here runs before its read condition.

  MRA-TZ-3F   the first 30 spec A (trend_zoo_ew) stream trades with entry after 2027-01-01 00:00 UTC, closed, in exit order, from
              trend_sleeves.stream (peg cache data/models/risk/trend_sleeves/peg_checks.json, read only). Null: the same walk on
              full-history signals; 200 seeded start times (4h closes, 2021-07-01 .. 2026-03-31); per start the first n trades
              entered after it, in exit order; stop share. Decisive p = (1 + #{null share >= observed}) / 201; analytic
              companion = exact binomial P(X >= k | n, mean null share). Supports iff decisive p < 0.05; contradicts iff the
              observed share <= the mean null share; otherwise inconclusive. Read on or after the day the 30th trade closes;
              backstop 2027-12-31 with n >= 10 (fewer: inconclusive). If trend_sleeves.walk's source hash differs from WALK_SHA
              the read is recorded inconclusive ('stream code changed'). Spec B reported.
  MRA-NN-3-L  nn.nn3_part on v1 1h rows with as_of in [2027-01-01, 2027-04-01); supports iff pass, contradicts iff fail.
  MRA-NN-2-L  nn.nn2_part on v1 24h rows with as_of in [2027-01-01, 2027-04-01); same rule. Both read on or after 2027-04-03.
              Void (inconclusive) if decision.live_line no longer reads data/journal/live_nn (LIVE_LINE_SHA differs and the
              packet no longer prints the v1 line).
"""

from __future__ import annotations

import hashlib
import inspect
from datetime import UTC, datetime, timedelta

import numpy as np

from ai_trader.research.modelrisk import common as C

TZ_START = datetime(2027, 1, 1, tzinfo=UTC)
TZ_N = 30
TZ_BACKSTOP = datetime(2027, 12, 31, tzinfo=UTC)
TZ_NULL_STARTS = 200
TZ_NULL_WINDOW = (datetime(2021, 7, 1, tzinfo=UTC), datetime(2026, 3, 31, tzinfo=UTC))
TZ_NULL_END = datetime(2026, 7, 1, tzinfo=UTC)
WALK_SHA = "1bd8710278d69fb5"        # src_sha(trend_sleeves.walk) at registration
LIVE_LINE_SHA = "279dd207a033e159"   # src_sha(agent.decision.live_line) at registration


def src_sha(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).replace("\r\n", "\n").encode()).hexdigest()[:16]


def history_trades(sym: str, as_of: datetime, sleeve: str, since: datetime = TZ_NULL_WINDOW[0]) -> list[dict]:
    """Full-history walk of one sleeve on one symbol (the stream's own walk; peg None = taken as filled), entries >= since."""
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.storage.lake import Lake

    sg = TS.symbol_signals(sym, as_of)
    p = TS._path_from_bars(Lake().bars(sym, "1h", as_of, start=since - timedelta(days=30)))
    spec = TS.SLEEVES[sleeve]
    w = TS.walk(sg.close_ms, sg.close, sg.s[spec.signal], sg.sigma4, p, start_ms=None, peg=None)
    t0 = C.to_ms(since)
    return [{**t, "symbol": sym} for t in w["trades"] if t["entry_ms"] >= t0]


def tz_null(n: int, sleeve: str = "trend_zoo_ew", as_of: datetime = C.READ_AS_OF, starts: int = TZ_NULL_STARTS, seed: int = C.SEED) -> dict:
    trades = []
    for sym in C.UNIVERSE_L:
        try:
            trades += history_trades(sym, as_of, sleeve)
        except Exception as e:  # noqa: BLE001
            C.log(f"{sym}: {e!r}"[:200])
    end = C.to_ms(TZ_NULL_END)
    trades = [t for t in trades if t["exit_ms"] <= end]
    rng = np.random.default_rng(seed)
    lo, hi = C.to_ms(TZ_NULL_WINDOW[0]), C.to_ms(TZ_NULL_WINDOW[1])
    grid = np.arange(lo, hi, 4 * C.H1)
    st = np.sort(rng.choice(grid, size=starts, replace=False))
    ent = np.array([t["entry_ms"] for t in trades])
    ext = np.array([t["exit_ms"] for t in trades])
    stp = np.array([t["why"] == "stop" for t in trades])
    shares = []
    for s in st:
        m = ent > s
        if m.sum() < n:
            continue
        order = np.argsort(ext[m], kind="stable")[:n]
        shares.append(float(stp[m][order].mean()))
    return {"n": n, "starts_used": len(shares), "shares": shares, "mean": float(np.mean(shares)) if shares else float("nan"), "trades": len(trades)}


def tz_read(as_of: datetime) -> dict:
    from ai_trader.agent import trend_sleeves as TS

    sha = src_sha(TS.walk)
    mon = C.ROOT / "data" / "models" / "risk" / "trend_sleeves"
    peg = TS.PegChecker(as_of, mon / "peg_checks.json", write=False)
    st = TS.stream(as_of, peg=peg, start=TZ_START)
    out = {"as_of": as_of.isoformat(), "walk_sha": sha, "walk_sha_registered": WALK_SHA}
    for sleeve in ("trend_zoo_ew", "trend_tsmom30"):
        cl = sorted(st[sleeve]["closed"], key=lambda x: (x["exit_ms"], x["entry_ms"], x["symbol"]))
        n = min(len(cl), TZ_N)
        first = cl[:n]
        k = sum(1 for t in first if t["why"] == "stop")
        res = {"n": n, "stops": k, "share": k / n if n else None}
        if n >= 10:
            nul = tz_null(n, sleeve)
            ge = sum(1 for x in nul["shares"] if x >= k / n)
            res.update(null_mean=nul["mean"], null_starts=nul["starts_used"], p=(1 + ge) / (1 + nul["starts_used"]),
                       p_analytic=C.binom_sf(k, n, nul["mean"]))
        out[sleeve] = res
    a = out["trend_zoo_ew"]
    ready = a["n"] >= TZ_N or (as_of >= TZ_BACKSTOP and a["n"] >= 10)
    if WALK_SHA is not None and sha != WALK_SHA:
        v = "inconclusive"
        out["reason"] = "stream code changed"
    elif not ready or "p" not in a:
        v = "inconclusive"
        out["reason"] = "not ready" if as_of < TZ_BACKSTOP else "fewer than 10 trades at the backstop"
    else:
        v = "supports" if a["p"] < 0.05 else ("contradicts" if a["share"] <= a["null_mean"] else "inconclusive")
    out["verdict"] = v
    out["ready"] = ready
    return out


def nn_later(which: str) -> dict:
    from ai_trader.agent.decision import live_line
    from ai_trader.research.modelrisk import nn as N

    sha = src_sha(live_line)
    if which == "MRA-NN-3-L":
        res = N.nn3_part(N.rows(C.NN_V1, "1h", C.NN_LATER))
    else:
        res = N.nn2_part(N.rows(C.NN_V1, "24h", C.NN_LATER))
    v = "supports" if res.get("pass") else "contradicts" if res.get("fail") else "inconclusive"
    if LIVE_LINE_SHA is not None and sha != LIVE_LINE_SHA and "live_nn" not in inspect.getsource(live_line):
        v, res["reason"] = "inconclusive", "the packet no longer prints the v1 line"
    return {**res, "verdict": v, "live_line_sha": sha}
