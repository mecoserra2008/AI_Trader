"""MEC-CONVX-COST-L (IP-1 later read; frozen at the premise commit; registered before any 2027 outcome; read once on or after
2028-01-10): MEC-CONVX-COST's statistic on the weeks of calendar 2027.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.convx.later [record]

trend    BTCUSDT spec A trades of edge19.later.bybit_stream(AS_OF) (the lake's Bybit bars, the venue the desk trades; the bn1h
         files end 2026-12-28), walked by tstop.core.walk_symbol at k 4.0 from 2026-09-01 (sideh.later's walk); trades entered
         from 2027-01-01, 1 R each, marked on the 08:00 day grid by betatr.common.trade_daily (times shifted by -8 h), open
         trades marked to the grid end without an exit cost; weekly sums over W.
move     x_W from the stream's own 1h closes (forward filled), house robust_bc sigma as in common.moves.
straddle the 7-day ATM straddle of common (hour-07 snapshot of F, nearest strike with both legs, marks x index, Deribit fees,
         |K / S0 - 1| <= 1 %) from data/research/options/btc_2027-MM.parquet (the month-file format of options_download;
         gap 5: a user-approved refresh); S_T = svix deliv if present, else the expiry day's 07:30-08:00 index median, else the
         stream's close at 08:00.
weeks    Fridays 2027-01-08 .. 2027-12-24.
rule     Delta = BE_s - BE_t (common.fit_pair); the premise-fixed rule on the window: hi / lo = common.fixed_lines (widest q95 / q05
         of the 8-week block bootstrap pivot and the planted equal-cost worlds, 2,000 each), b_line = common.b_null (q95 of the
         trend x^2 coefficient in 1,000 shifted-move worlds; random-entry legs are not built for 2027); supports iff
         Delta > max(0, hi) and b_t > b_line; contradicts iff Delta < lo; else inconclusive.
DATA-FAILED (inconclusive, run false): any of the twelve 2027 month files missing, fewer than 35 usable weeks, or no BTCUSDT
         1h bar opening on or after 2027-12-31 08:00. Refuses before 2028-01-10.
"""

from __future__ import annotations

import sys
from datetime import UTC, date, datetime, timedelta

import numpy as np

from . import common as C

READ_ON = datetime(2028, 1, 10, tzinfo=UTC)
AS_OF = datetime(2028, 1, 3, tzinfo=UTC)
F0, F1 = date(2027, 1, 8), date(2027, 12, 24)
WALK_START = C.BC.ms(2026, 9, 1)
MIN_WEEKS = 35
OPT = C.ROOT / "data" / "research" / "options"


def _closes(p: dict, t0: int, nh: int) -> np.ndarray:
    out = np.full(nh, np.nan)
    h = ((np.asarray(p["ts"], np.int64) - t0) // C.H1).astype(np.int64)
    ok = (h >= 0) & (h < nh)
    out[h[ok]] = np.asarray(p["c"], float)[ok]
    idx = np.where(np.isfinite(out), np.arange(nh), 0)
    np.maximum.accumulate(idx, out=idx)
    res = out[idx]
    res[: int(np.argmax(np.isfinite(out)))] = np.nan
    return res


def read(now: datetime | None = None, record: bool = False) -> dict:
    import polars as pl

    from ai_trader.research.edge19.later import bybit_stream
    from ai_trader.research.optw2 import surface as SF
    from ai_trader.research.tstop import core as TK

    from . import premise as P

    now = now or datetime.now(UTC)
    if now < READ_ON:
        raise SystemExit(f"MEC-CONVX-COST-L refuses before {READ_ON:%Y-%m-%d}")
    miss = [m for m in range(1, 13) if not (OPT / f"btc_2027-{m:02d}.parquet").is_file()]
    res: dict = {"missing_months": miss}
    if miss:
        res.update(verdict="inconclusive", run=False, reason="data-failed: 2027 BTC option month files missing (refresh: user)")
        return _out(res, record)
    st = bybit_stream(AS_OF)
    s = "BTCUSDT"
    tr, op = TK.walk_symbol(s, st["data"][s], C.BC.K, WALK_START, int(AS_OF.timestamp() * 1000))
    trades = [dict(t) for t in tr] + ([{**op, "exit_ms": None, "net_r": None}] if op is not None else [])
    trades = [t for t in trades if t["entry_ms"] >= C.BC.ms(2027, 1, 1)]
    t0 = C.BC.ms(2026, 6, 1)
    nh = int((int(AS_OF.timestamp() * 1000) - t0) // C.H1)
    cl = _closes(st["data"][s]["path"], t0, nh)
    if int(st["data"][s]["path"]["ts"][-1]) < C.ms_of(date(2027, 12, 31), 8):
        res.update(verdict="inconclusive", run=False, reason="data-failed: no BTCUSDT bar after 2027-12-31 08:00")
        return _out(res, record)
    from ai_trader.agent.trend_sleeves import _costs

    costs = _costs()
    start, end = C.BC.ms(2027, 1, 1), int(AS_OF.timestamp() * 1000)
    nd = int((end - start) // C.DAY)
    daily = np.zeros(nd)
    for t in trades:
        ex = int(t["exit_ms"]) - C.SH if t.get("exit_ms") is not None else C.INF
        daily += C.BC.trade_daily(int(t["side"]), float(t["entry"]), float(t["stop"]), int(t["entry_ms"]) - C.SH, ex,
                                  float(t["net_r"]) if t.get("net_r") is not None else np.nan, cl, costs, nd=nd, t0=t0 - C.SH,
                                  start=start, day_end=end - C.SH)
    Fs = C.fridays(F0, F1)
    d0 = [int((C.ms_of(F, 8) - C.SH - start) // C.DAY) for F in Fs]
    Pt = np.asarray([daily[d:d + 7].sum() for d in d0])
    sig = C.house_sigma(cl)
    tt = np.asarray([C.ms_of(F, 8) for F in Fs], np.int64)
    c0 = cl[np.clip((tt - t0) // C.H1 - 1, 0, nh - 1)]
    c1 = cl[np.clip((tt + 7 * C.DAY - t0) // C.H1 - 1, 0, nh - 1)]
    x = np.log(c1 / c0) / (sig[np.clip((tt - t0) // C.H1 - 1, 0, nh - 1)] * np.sqrt(168))
    # straddles from the 2027 month files (one at a time)
    entries, settle = {}, {}
    for m in range(1, 13):
        raw = SF.month_rows("BTC", 2027, m)
        raw = raw.with_columns(pl.col("hour").dt.date().alias("day"), pl.col("hour").dt.hour().alias("hh"))
        fr = raw.filter((pl.col("hour").dt.weekday() == 5) & (pl.col("hh") == 7) & pl.col("last_mark").is_not_null() & (pl.col("last_mark") > 0))
        for (d,), g in fr.group_by(["day"]):
            i = int(np.argmax(g["last_ts"].to_numpy()))
            S0 = float(g["last_index"][i])
            tail = g.filter(pl.col("last_ts") >= C.ms_of(d, 8) - 30 * 60_000)
            settle[d] = float(np.median(tail["last_index"].to_numpy())) if tail.height else float("nan")
            ge = g.filter(pl.col("expiry") == d + timedelta(days=7))
            pk = C.pick_straddle(ge["strike"].to_numpy(), ge["cp"].to_numpy(), ge["last_mark"].to_numpy(), ge["last_index"].to_numpy(),
                                 ge["last_ts"].to_numpy(), S0) if ge.height else None
            entries[d] = {"S0": S0, 7: pk}
        del raw, fr
    # a December-31 expiry settles in the 2027-12 file; later expiries use the deliv file or the perp close
    sw = P.straddle_weeks("BTC", Fs, 7, {"entries": entries, "settle": settle}, P.deliv("BTC"), cl, t0)
    u = sw["usable"] & np.isfinite(Pt) & np.isfinite(x) & np.isfinite(sw["P"])
    res["usable_weeks"] = int(u.sum())
    if u.sum() < MIN_WEEKS:
        res.update(verdict="inconclusive", run=False, reason=f"data-failed: {int(u.sum())} usable weeks < {MIN_WEEKS}")
        return _out(res, record)
    rng = np.random.default_rng(C.SEED + 2027)
    f = C.fit_pair(x[u][None], Pt[u][None], sw["P"][u][None])
    fam = C.family_lines(x[u], Pt[u], sw["P"][u], rng)["fam"]
    ln = C.fixed_lines(fam) | C.b_null(x[u], Pt[u], rng)
    dlt = float(f["delta"][0])
    conv = float(f["ct"][0][1]) > ln["b_line"]
    v = "supports" if (dlt > max(0.0, ln["hi"]) and conv) else ("contradicts" if dlt < ln["lo"] else "inconclusive")
    res.update(delta=dlt, be_t=float(f["be_t"][0]), be_s=float(f["be_s"][0]), lines=ln, verdict=v, run=True, trades=len(trades))
    return _out(res, record)


def _out(res: dict, record: bool) -> dict:
    C.log("[later]", res)
    if record:
        C.record("MEC-CONVX-COST-L", "clean_holdout", res["verdict"], res | {"tier3a": False}, "IP-1 later read (convx.later, frozen)",
                 data="lake Bybit BTCUSDT 1h; data/research/options/btc_2027-*.parquet")
    return res


if __name__ == "__main__":
    read(record="record" in sys.argv[1:])
