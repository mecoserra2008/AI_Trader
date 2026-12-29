"""REP-AS1-MID-L (IP-1 later read of REP-AS1-MID): the frozen mid-tier statistic on January 2027 flow_3s.

Frozen with the MICROREP registration. Refuses before READ_FROM, unless the premise gate passed (RB-1) and unless the
sources of common.AS1Stream, common.seg_test and costaud.common.tier_for hash to the values pinned here.

Data: flow_3s linear, UTC days 2026-12-25 .. 2027-01-31 through Lake.read_asof at the read time (one day partition at a time;
if a day has left the lake, its copy in data/archive/flow_3s is read through the same reader pointed at the archive root).
Tier per (symbol, day) for the January days: live_small.tiers (costaud.common.tier_for) on the latest day d' in [d - 7, d - 1]
with >= 14,400 candles, from d''s flow: turnover = (buy + sell notional) x 28,800 / candles, rank = ordinal rank of that
turnover (descending) among the day's covered linear perps, spread = the median spread_bps of usable candles (COSTAUD's
measure.turnover definition and premise e's rule). Universe: latest instruments symbol_type '' outside the 20 Tier-A perps.
Statistic: AS1Stream over every universe symbol (2026-12-31 is the warm-up day; events scored from 2027-01-01 00:00 to
2027-02-01 00:00), the event-level mean 30 s markout on mid-tier symbol-days (tier 1), symbol-day cluster bootstrap (2,000
draws, seed 20261229) with the CR1 companion; supports iff p(mean > 0) < 0.05 (point >= 0); contradicts iff p(mean < 0) <
0.05; else inconclusive. One id, no Holm. The illiquid tier is reported (descriptive).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.microrep.later
"""

from __future__ import annotations

import hashlib
import inspect
import json
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.microrep import common as C
from ai_trader.research.microrep import flow as F

READ_FROM = date(2027, 2, 3)
L_FIRST = datetime(2026, 12, 25, tzinfo=UTC)          # turnover days needed for the first January tiers
L_WARM = datetime(2026, 12, 31, tzinfo=UTC)
L_START = datetime(2027, 1, 1, tzinfo=UTC)
L_END = datetime(2027, 2, 1, tzinfo=UTC)
PINS = {"AS1Stream": "e6a129aa29ed95a4ef258721944a3e2b9f14e91c0af5d3268662e7b678ac6a9c",
        "seg_test": "8dd89c3eca541faf701f46cc64a4c78aefaf05774a20ac6642fb4418b65fabff",
        "tier_for": "85a6688e07ba75dfc99fe84917512e4f5e82a246fbd795daf3e42b52349d1a16"}   # sha256 of the sources at registration (pins())
COLS_T = ["symbol", "event_ts", "mid", "ofi", "book_cov", "spread_bps", "buy_notional", "sell_notional", "known_ts"]


def pins() -> dict:
    from ai_trader.research.costaud.common import tier_for

    return {"AS1Stream": hashlib.sha256(inspect.getsource(C.AS1Stream).encode()).hexdigest(),
            "seg_test": hashlib.sha256(inspect.getsource(C.seg_test).encode()).hexdigest(),
            "tier_for": hashlib.sha256(inspect.getsource(tier_for).encode()).hexdigest()}


def _check(today: date) -> None:
    if today < READ_FROM:
        raise SystemExit(f"REP-AS1-MID-L is read on or after {READ_FROM}; today is {today}")
    C.gate()
    got = pins()
    for k, v in PINS.items():
        if v is not None and got[k] != v:
            raise SystemExit(f"REP-AS1-MID-L: {k} changed since registration ({got[k]} != {v})")


def _day_reader(lk, day, as_of, syms):
    from ai_trader.research.untested2.flow3s import DayPart

    part = DayPart(lk, day, "linear")
    if not part.exists():
        return
    for i in range(0, len(syms), F.BATCH):
        df = part.read_asof("flow_3s", as_of, symbols=syms[i:i + F.BATCH], start=day, end=day + timedelta(days=1),
                            filters={"venue": "bybit", "category": "linear"}, columns=COLS_T)
        if df.height == 0:
            continue
        df = df.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ms")).sort(["symbol", "ms"])
        for (sym,), g in df.group_by(["symbol"], maintain_order=True):
            g = g.unique("ms", keep="last", maintain_order=True)
            f = lambda c: g[c].cast(pl.Float64).fill_null(np.nan).to_numpy()  # noqa: E731
            arr, _off = C.day_grid(C.ms(day), g["ms"].to_numpy(), {"mid": f("mid"), "ofi": f("ofi"), "cov": f("book_cov"), "spread": f("spread_bps")})
            arr["n"] = g.height
            arr["notional"] = float(np.nansum(f("buy_notional")) + np.nansum(f("sell_notional")))
            yield sym, arr


def run(today: date | None = None) -> dict:
    from ai_trader.research.costaud.common import tier_for
    from ai_trader.research.microrep.premise import symbol_types
    from ai_trader.research.untested2 import flow3s as U
    from ai_trader.storage.lake import Lake

    today = today or datetime.now(UTC).date()
    _check(today)
    as_of = datetime.now(UTC)
    types = symbol_types()
    uni = {s for s, t in types.items() if t == ""} - set(U.PERPS)
    lakes = [F.lake()]
    arch = C.ROOT / "data" / "archive"
    if (arch / "flow_3s").is_dir():
        la = Lake(root=arch)
        la.con.execute("SET memory_limit = '450MB'")
        la.con.execute("SET threads = 1")
        lakes.append(la)
    turn, stream, tracked = [], C.AS1Stream(), set()
    for day in F.days(L_FIRST, L_END):
        lk = next((x for x in lakes if F.day_symbols(x, day, "linear", as_of)), None)
        syms = sorted(set(F.day_symbols(lk, day, "linear", as_of)) & uni) if lk else []
        seen = set()
        for sym, a in (_day_reader(lk, day, as_of, syms) if lk else []):
            cov = np.nan_to_num(a["cov"], nan=0.0)
            usable = np.isfinite(a["mid"]) & (a["mid"] > 0) & (cov >= 0.5)
            sp = a["spread"][usable & np.isfinite(a["spread"])]
            turn.append({"symbol": sym, "day": day.date().isoformat(), "n": a["n"], "turnover": a["notional"] * 28_800 / max(a["n"], 1),
                         "spread": float(np.median(sp)) if len(sp) else np.nan})
            if day >= L_WARM:
                lm, of = C.as1_inputs(a["mid"], a["ofi"], a["cov"])
                stream.step(sym, C.ms(day), lm, of)
                seen.add(sym)
        if day >= L_WARM:
            for sym in tracked - seen:
                stream.step(sym, C.ms(day), None, None)
            tracked |= seen
        C.log("later day", day.date(), len(syms))
    for sym in sorted(tracked):
        stream.flush(sym, C.ms(L_END))
    H = stream.table()
    H = H.filter(pl.col("hour") * C.H1 >= C.ms(L_START))
    T = pl.DataFrame(turn).filter(pl.col("n") >= 14_400).with_columns(pl.col("turnover").rank("ordinal", descending=True).over("day").alias("rank"),
                                                                       pl.col("day").str.to_date().alias("d"))
    tiers = []
    for day in F.days(L_START, L_END):
        d = day.date()
        pr = T.filter((pl.col("d") < d) & (pl.col("d") >= d - timedelta(days=7))).sort("d").group_by("symbol").agg(pl.all().last())
        if pr.height:
            tr = tier_for(pr["rank"].cast(pl.Float64).to_numpy(), pr["turnover"].to_numpy(), pr["spread"].to_numpy())
            tiers.append(pl.DataFrame({"symbol": pr["symbol"], "day": [d.isoformat()] * pr.height, "tier": tr.astype(np.int8)}))
    TT = pl.concat(tiers)
    G = C.symday(H, 30).with_columns(pl.from_epoch(pl.col("day") * C.DAY // 1000, time_unit="s").dt.date().cast(pl.Utf8).alias("dstr"))
    G = G.join(TT, left_on=["symbol", "dstr"], right_on=["symbol", "day"], how="left")
    res = {}
    for name, code in (("mid", 1), ("illiquid", 2)):
        g = G.filter(pl.col("tier") == code)
        r = C.seg_test(g["s"].to_numpy(), g["n"].to_numpy(), 0.0, 0.0, seed=C.SEED)
        r.update(symbols=int(g["symbol"].n_unique()), symbol_days=g.height, events=int(g["n_events"].sum()))
        res[name] = r
    m = res["mid"]
    v = "supports" if m["pass"] else "contradicts" if m["contra"] else "inconclusive"
    out = {"id": "REP-AS1-MID-L", "segment": "clean_holdout", "verdict": v, "mid": m, "illiquid_descriptive": res["illiquid"], "as_of": as_of.isoformat()}
    C.save("later_mid.json", out)
    return out


if __name__ == "__main__":
    print(json.dumps(C.jsonable(run()), indent=1)[:4000])
