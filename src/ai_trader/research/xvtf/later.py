"""REP-WICK-TF-X-L and REP-RV4-TF-X-L (block XVTF, IP-1 later reads; frozen at registration; CONDITIONAL on the user
restarting the read-only cTrader FIX QUOTE recorder, scripts/xt_ctrader_fix.py; nothing here starts or connects it).

The parents' frozen statistics on NEW days with a better truth: cTrader FIX top-of-book ticks
(data/research/xt/live/ctrader_fix/ticks/date=D/HH.parquet: recv_ts, symbol, bid, ask) turned into minute bars of the MID
(high / low / close of (bid + ask) / 2 over the ticks received in the minute, tick count), against the lake's flow_1m
(linear, known_ts <= the read time). Pairs and truths as the parents (premise_overlap.json truth; CLUSDT descriptive only
in RV4). K = the parent's registered K (premise_units.json). sigma_1h from the lake's 1h LAST bars as the parent.

QUALIFYING DAY: a UTC weekday (Mon-Fri) D >= 2026-12-30 that has ended, whose FIX ticks exist for >= 3 of the 5 truths.
The read uses the first 10 qualifying days on or before 2027-06-30: Part A' = days 1-5, Part B' = days 6-10. Units are
assigned to the qualifying day of their minute; minutes on other days are not used. Rules, gates and the two-part verdict
exactly as the parents (run.wick_parts / common.mean_cell; REP-RV4-TF-X-L alone, so no Holm). Read once, on or after the
day after the 10th qualifying day; void (inconclusive, run false) if fewer than 10 qualifying days exist by 2027-06-30.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.xvtf.later [--record]
"""

from __future__ import annotations

import sys
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from . import common as C
from . import data as D

FIX = C.LIVE / "ctrader_fix" / "ticks"
FIRST_DAY = date(2026, 12, 30)
LAST_DAY = date(2027, 6, 30)
N_DAYS, N_PART = 10, 5
MIN_TRUTHS = 3
IDS = ("REP-WICK-TF-X-L", "REP-RV4-TF-X-L")


def fix_minutes(day: str, names: list[str]) -> pl.DataFrame:
    """Minute MID bars per symbol from one day of FIX ticks: ts (minute ms), symbol, high, low, close, ticks."""
    files = sorted((FIX / f"date={day}").glob("*.parquet"))
    if not files:
        return pl.DataFrame(schema={"ts": pl.Int64, "symbol": pl.Utf8, "high": pl.Float64, "low": pl.Float64, "close": pl.Float64, "ticks": pl.Int64})
    d = pl.concat([pl.read_parquet(f, columns=["recv_ts", "symbol", "bid", "ask"]) for f in files], how="vertical_relaxed")
    d = d.filter(pl.col("symbol").is_in(names) & (pl.col("bid") > 0) & (pl.col("ask") > 0))
    d = d.with_columns(((pl.col("bid") + pl.col("ask")) / 2).alias("mid"), (pl.col("recv_ts").cast(pl.Int64) // C.MIN * C.MIN).alias("ts")).sort("recv_ts")
    return d.group_by("symbol", "ts").agg(pl.col("mid").max().alias("high"), pl.col("mid").min().alias("low"),
                                          pl.col("mid").last().alias("close"), pl.len().cast(pl.Int64).alias("ticks")).sort("symbol", "ts")


def qualifying_days(truths: list[str], today: date | None = None) -> list[str]:
    today = today or datetime.now(UTC).date()
    out = []
    for p in sorted(FIX.glob("date=*")) if FIX.exists() else []:
        d = date.fromisoformat(p.name.split("=")[1])
        if d < FIRST_DAY or d > LAST_DAY or d >= today or d.weekday() >= 5:
            continue
        syms = set()
        for f in sorted(p.glob("*.parquet")):
            syms |= set(pl.read_parquet(f, columns=["symbol"])["symbol"].unique().to_list())
        if len(syms & set(truths)) >= MIN_TRUTHS:
            out.append(d.isoformat())
    return out[:N_DAYS]


def read(record: bool = False) -> dict:
    from . import premise as P
    from . import run as R

    ov, un = C.load("premise_overlap.json"), C.load("premise_units.json")
    truth, k = ov["truth"], un["wick"]["k_registered"]
    days = qualifying_days(list(truth.values()))
    today = datetime.now(UTC).date()
    if len(days) < N_DAYS:
        if today > LAST_DAY:
            res = {"void": True, "qualifying_days": days}
            if record:
                for h in IDS:
                    C.record(h, "clean_holdout", "inconclusive", {"run": False, "void": True, **res}, note=f"XVTF {h}: void (fewer than 10 FIX days by 2027-06-30)")
            return res
        raise SystemExit(f"later read refuses: {len(days)} of {N_DAYS} qualifying FIX days so far")
    # qualifying_days keeps only days before today, so the read is on or after the day after the 10th qualifying day
    part_of_day = {d: ("A" if i < N_PART else "B") for i, d in enumerate(days)}
    d0 = datetime.fromisoformat(days[0]).replace(tzinfo=UTC)
    t0, t1 = int(d0.timestamp() * 1000), int((datetime.fromisoformat(days[-1]).replace(tzinfo=UTC) + timedelta(days=1)).timestamp() * 1000)
    as_of = int(datetime.now(UTC).timestamp() * 1000)
    perps = list(truth)
    by = D.bybit_1m(perps, t0 - 2 * C.H1, t1, as_of)
    bars = D.bars_1h(perps, t0 - 9 * C.DAY, t1, as_of)
    ctm = pl.concat([fix_minutes(d, list(truth.values())) for d in days], how="vertical_relaxed")
    W, Rr = [], []
    for p in perps:
        ct = ctm.filter(pl.col("symbol") == truth[p]).drop("symbol")
        if ct.height == 0:
            continue
        G = D.grid(p, truth[p], by, t0, t1, 0, ct)
        hrs, sd = C.hourly_sigma(bars.filter(pl.col("symbol") == p)["ts"].to_numpy(), bars.filter(pl.col("symbol") == p)["close"].to_numpy(), t0 - 9 * C.DAY, t1)
        sig = sd[(G["t"] - (t0 - 9 * C.DAY)) // C.H1]
        W += [{"symbol": p, **e} for e in C.wick_events(G["t"], G["hi"], G["lo"], G["cl"], G["ntr"], sig, G["chi"], G["clo"], G["ccl"], G["cfresh"], k)]
        ev, _ = C.rv4_events(G["t"], D.basis_bp(G))
        Rr += [{"symbol": p, **e} for e in ev]

    def tag(rows: list[dict]) -> pl.DataFrame:
        d = pl.DataFrame(rows)
        day = [datetime.fromtimestamp(t / 1000, UTC).date().isoformat() for t in d["t"].to_list()]
        d = d.with_columns(pl.Series("dstr", day), (pl.col("t") // C.DAY).alias("day"),
                           (pl.col("symbol") + "_" + (pl.col("t") // C.DAY).cast(pl.Utf8)).alias("cl"))
        d = d.filter(pl.col("dstr").is_in(days))
        return d.with_columns(pl.col("dstr").replace_strict(part_of_day).alias("part"))

    out = {"days": days, "k": k}
    Wd = tag(W).filter(pl.col("truth")) if W else None
    out["wick"] = R.wick_parts(Wd) if Wd is not None and Wd.height else None
    Rd = tag(Rr).filter(~pl.col("symbol").is_in(list(C.RV4_DESCRIPTIVE_ONLY))) if Rr else None
    out["rv4"] = {q: C.mean_cell(Rd.filter(pl.col("part") == q)["Rc"].to_numpy(), Rd.filter(pl.col("part") == q)["cl"].to_numpy(),
                                 Rd.filter(pl.col("part") == q)["day"].to_numpy(), C.SEED + 20 + j) for j, q in enumerate(C.PARTS)} if Rd is not None and Rd.height else None
    V = {}
    for h, parts in (("REP-WICK-TF-X-L", out["wick"]), ("REP-RV4-TF-X-L", out["rv4"])):
        if not parts:
            V[h] = ("inconclusive", "inconclusive", "inconclusive")
            continue
        a, b = parts["A"], parts["B"]
        V[h] = C.two_seg(a["pass"] and a["p"] < 0.05, a["fail"], b["pass"] and b["p"] < 0.05, b["fail"])
    out["verdicts"] = V
    C.save("later_read.json", out)
    if record:
        for h in IDS:
            va, vb, vo = V[h]
            C.record(h, "clean_holdout", vo, {"part_A_verdict": va, "part_B_verdict": vb, **{k2: v for k2, v in out.items() if k2 != "verdicts"}},
                     note=f"XVTF {h}: {vo} (A' {va}, B' {vb})")
    return out


if __name__ == "__main__":
    C.log(read("--record" in sys.argv[1:]).get("verdicts"))
