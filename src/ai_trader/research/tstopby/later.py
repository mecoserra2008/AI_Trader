"""TSTOPBY later reads (IP-1; frozen at the premise commit; registered before any 2027 data; read once on or after the stated date).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.tstopby.later

BLOCKED at registration: the Bybit-only universe is not in the lake and no job refreshes data/research/casclong/by1h; the reads need
a user-approved refresh (Bybit USDT perp 1h klines for CAPTRUE's 595 coins through at least 2027-09-07, appended to the by1h
files; IDEATION-22 data gap 3). Nothing is downloaded here. Before 2027-09-14 the read refuses. Only the ids registered as later
reads are recorded (record.py); the functions below exist for all three so the construction is fixed now.

Construction (the parents' registered statistics; lines recomputed on the 2027 window by the premise's construction):
  stream  CAPTRUE's 595 coins, captrue.data.coin_stream with captrue.common AS_OF / BY_END set to 2027-09-07 00:00 UTC for the read
          only, tstop.core.walk_symbol at stop_k(4.0) = 3.96 from 2026-09-01, edge20.book.time_stop_r at 24 / 72 / 120 / 1,200 h
          per trade, trades open at the as-of instant marked at the last close (tstop.core.enrich_open's m2m_r); entries in
          [2027-01-04, 2027-06-28).
  MEC-TSTOP-R72SIGN-BY-L  closed trades open at the 72 h mark; l - w; lines = common.mec_lines on the window (TSTOPX's shift
          worlds B 30 / 90 and the block-permutation worlds, p 0.3 / 0.5 / 0.7, widest); supports iff l - w > max(0.20, hi),
          contradicts iff l - w < lo. DATA-FAILED with fewer than 100 trades open at the mark or fewer than 20 winners among them.
  OVL-TSTOPDEEP-BY-L  every trade of the window; D = mean(R(deep) - R(signal)); lines = common.ovl_lines(.., 'deep'); supports iff
          D > 0 and t > hi, contradicts iff D < 0 and t < lo. DATA-FAILED with fewer than 200 trades.
  OVL-BACKSTOP50-BY-L  every trade of the window; D = mean(R(backstop) - R(signal)); lines = common.ovl_lines(.., 'backstop');
          supports iff D > -0.05 and (D + 0.05) / se > hi, contradicts iff D < 0 and D / se < lo. DATA-FAILED with fewer than 200
          trades or fewer than 10 trades held past 1,200 h.
  Every read is DATA-FAILED (inconclusive) with fewer than 100 coins with a by1h bar opening on or after 2027-09-06.
"""

from __future__ import annotations

import numpy as np

from . import common as C
from . import run as R

READ_FROM = C.ms(2027, 9, 14)
AS_OF_MS = C.ms(2027, 9, 7)
WIN = (C.ms(2027, 1, 4), C.ms(2027, 6, 28))
WALK_FROM = C.ms(2026, 9, 1)
MIN_COINS, MIN_MEC, MIN_WIN, MIN_TRADES, MIN_HELD = 100, 100, 20, 200, 10


def _stream() -> tuple[dict, int]:
    from datetime import UTC, datetime

    import polars as pl

    from ai_trader.agent.trend_sleeves import stop_k
    from ai_trader.research.captrue import common as CC
    from ai_trader.research.captrue import data as CD
    from ai_trader.research.edge20.book import time_stop_r
    from ai_trader.research.tstop import core as K
    from ai_trader.research.tstop import data as TD

    old = (CC.AS_OF, CC.BY_END)
    CC.AS_OF, CC.BY_END = datetime.fromtimestamp(AS_OF_MS / 1000, UTC), AS_OF_MS
    rows, fresh = [], 0
    try:
        for s in TD.by_universe():
            try:
                st, inf, _ = CD.coin_stream(s)
            except Exception:  # noqa: BLE001 - counted as not fresh
                continue
            if inf.get("last_ms") is not None and inf["last_ms"] >= AS_OF_MS - C.DAY:
                fresh += 1
            if st is None:
                continue
            d = st["data"][s]
            tr, op = K.walk_symbol(s, d, stop_k(4.0), WALK_FROM, AS_OF_MS)
            for t in tr:
                r = {"symbol": s, "entry_ms": int(t["entry_ms"]), "exit_ms": int(t["exit_ms"]), "net_r": float(t["net_r"]), "m2m_r": None}
                for H in (24, 72, 120, 1200):
                    x, f = time_stop_r(t, d["path"], float(H))
                    r[f"ts{H}_r"], r[f"ts{H}_fired"] = x, bool(f)
                rows.append(r)
            if op is not None:
                e = K.enrich_open(op, d)
                r = {"symbol": s, "entry_ms": int(op["entry_ms"]), "exit_ms": None, "net_r": None, "m2m_r": float(e["m2m_r"])}
                for H in (24, 72, 120, 1200):
                    x, f = time_stop_r({**op, "exit_ms": None, "net_r": None}, d["path"], float(H))
                    r[f"ts{H}_r"], r[f"ts{H}_fired"] = x, bool(f)
                rows.append(r)
            del st, d
    finally:
        CC.AS_OF, CC.BY_END = old
    df = pl.DataFrame(rows, infer_schema_length=None).with_columns(pl.col("exit_ms").cast(pl.Int64), pl.col("net_r").cast(pl.Float64),
                                                                    pl.col("m2m_r").cast(pl.Float64))
    df = df.filter((pl.col("entry_ms") >= WIN[0]) & (pl.col("entry_ms") < WIN[1])).sort(["entry_ms", "symbol"])
    S = {c: df[c].to_numpy() for c in df.columns}
    S["symbol"] = np.asarray(df["symbol"].to_list(), dtype=object)
    S["exit_i"] = df["exit_ms"].fill_null(C.INF).to_numpy().astype(np.int64)
    S["R"] = df["net_r"].fill_null(np.nan).to_numpy().astype(float)
    return S, fresh


def read_mec(F: dict, rng) -> dict:
    ms_ = C.mec_sample(F, WIN)
    if len(ms_["ix"]) < MIN_MEC or int(ms_["win"].sum()) < MIN_WIN:
        return {"data_failed": True, "n": int(len(ms_["ix"])), "winners": int(ms_["win"].sum())}
    thr, zs = C.mec_lines(ms_["win"], ms_["r72"], ms_["entry"], WIN, rng)
    r = R.mec_seg(F, WIN, thr, zs)
    return {"data_failed": False, **r, "verdict": "supports" if r["cell"]["pass"] else ("contradicts" if r["cell"]["contra"] else "inconclusive")}


def read_deep(F: dict, rng) -> dict:
    n = int(C.seg_mask(F, WIN).sum())
    if n < MIN_TRADES:
        return {"data_failed": True, "n": n}
    thr, ts = C.ovl_lines(F, WIN, "deep", rng)
    r = R.deep_seg(F, WIN, thr, ts)
    return {"data_failed": False, **r, "verdict": "supports" if r["cell"]["pass"] else ("contradicts" if r["cell"]["contra"] else "inconclusive")}


def read_backstop(F: dict, rng) -> dict:
    me = C.seg_mask(F, WIN)
    if int(me.sum()) < MIN_TRADES or int((me & F["f1200"]).sum()) < MIN_HELD:
        return {"data_failed": True, "n": int(me.sum()), "held1200": int((me & F["f1200"]).sum())}
    thr, ts = C.ovl_lines(F, WIN, "backstop", rng)
    r = R.backstop_seg(F, WIN, thr, ts)
    return {"data_failed": False, **r, "verdict": "supports" if r["cell"]["pass"] else ("contradicts" if r["cell"]["contra"] else "inconclusive")}


def main() -> dict:
    from ai_trader.core.time import now

    if int(now().timestamp() * 1000) < READ_FROM:
        raise SystemExit("TSTOPBY later reads: refuses before 2027-09-14 00:00 UTC")
    C.gate()
    S, fresh = _stream()
    F = C.frame(S)
    rng = np.random.default_rng(C.SEED + 9000)
    if fresh < MIN_COINS:
        out = {k: {"data_failed": True, "fresh_coins": fresh} for k in ("MEC-TSTOP-R72SIGN-BY-L", "OVL-TSTOPDEEP-BY-L", "OVL-BACKSTOP50-BY-L")}
    else:
        out = {"MEC-TSTOP-R72SIGN-BY-L": read_mec(F, rng), "OVL-TSTOPDEEP-BY-L": read_deep(F, rng), "OVL-BACKSTOP50-BY-L": read_backstop(F, rng)}
    out["fresh_coins"] = fresh
    C.save("later.json", out)
    return out


if __name__ == "__main__":
    main()
