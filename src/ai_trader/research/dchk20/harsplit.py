"""D-HARSPLIT-CENSUS (DCHK20 exact check, descriptive): how many lake / desk coins fall on each branch of SIGHAR's narrowed
print rule (AUD-HARSPLIT-L), now and projected by month to 2027-07.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.dchk20.harsplit
      -> data/research/dchk20/d_harsplit_census.json

Branches from history length only (no HAR fitted; first lake 1h bar to the reference date, in days):
  HAR branch          >= 365 days (the default 180-day fit exists and the coin is listed >= 365 days)
  house (180-364)     default fit exists but listed < 365 days -> corrected house
  house (short fit)   60-179 days: market_state's har_short_fit -> treated as unavailable -> corrected house
  house (< 60 days)   market_state har_unavailable (or < 31 days, no HAR block) -> corrected house
  no lake 1h bars     desk tokens without Bybit last 1h bars in the lake -> corrected house
Packet (agent.session._daily_har: 180-day fit, no fallback) is available from about 180 complete days; market_state's
har_sigma_day from 60 (short fit) / 180 days (default). Projection assumes bars keep accruing and no new listing (new listings
only add house-branch coins). Lake files are read for symbol and timestamp columns only.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta

import polars as pl

from . import common as C

LAKE = C.ROOT / "data" / "lake" / "bars" / "venue=bybit" / "price_type=last" / "freq=1h"
DESK = C.ROOT / "research" / "desk"
MONTHS = [date(2027, m, 1) for m in range(1, 8)]
READ0, READ1 = date(2027, 1, 4), date(2027, 6, 30)


def branch(days: float | None) -> str:
    if days is None:
        return "no lake 1h bars"
    if days >= 365:
        return "HAR (>=365 d)"
    if days >= 180:
        return "house (180-364 d)"
    if days >= 60:
        return "house (short fit 60-179 d)"
    return "house (<60 d)"


def run() -> dict:
    files = sorted(LAKE.rglob("*.parquet"))
    lf = pl.scan_parquet([str(f) for f in files])
    cols = lf.collect_schema().names()
    tcol = "event_ts" if "event_ts" in cols else ("ts" if "ts" in cols else cols[0])
    g = lf.group_by("symbol").agg(pl.col(tcol).min().alias("first"), pl.col(tcol).max().alias("last"), pl.len().alias("bars")).collect()
    first = {r["symbol"]: r["first"] for r in g.iter_rows(named=True)}
    last = {r["symbol"]: r["last"] for r in g.iter_rows(named=True)}
    bars = {r["symbol"]: r["bars"] for r in g.iter_rows(named=True)}
    ref = max(last.values())
    ref_d = ref.date() if isinstance(ref, datetime) else ref

    def age(sym, at: date):
        f = first.get(sym)
        if f is None:
            return None
        f = f.date() if isinstance(f, datetime) else f
        return (at - f).days

    slots = sorted(p for p in DESK.glob("2026-12-*/[0-9][0-9][0-9][0-9]") if (p / "xs.json").is_file())
    s = slots[-1]
    xs = json.loads((s / "xs.json").read_text(encoding="utf-8"))
    toks = sorted({t["symbol"] for t in xs.get("tokens", []) if t.get("symbol")})
    if not toks:
        toks = sorted({x for sec in xs.get("sectors", []) for x in sec.get("symbols", [])})

    def census(universe, at: date) -> dict:
        out: dict = {}
        for sym in universe:
            b = branch(age(sym, at))
            out.setdefault(b, []).append(sym)
        return {k: {"n": len(v), "symbols": sorted(v)} for k, v in sorted(out.items())}

    lake_syms = sorted(first)
    now = {"lake": census(lake_syms, ref_d), "desk": census(toks, ref_d)}
    proj = {str(m): {"lake": {k: v["n"] for k, v in census(lake_syms, m).items()},
                     "desk": {k: v["n"] for k, v in census(toks, m).items()}} for m in MONTHS}
    # coin-days on the HAR branch in the read window (by the per-day rule)
    cd = {"lake": 0, "desk": 0}
    d = READ0
    while d <= READ1:
        for lab, U in (("lake", lake_syms), ("desk", toks)):
            cd[lab] += sum(1 for x in U if (age(x, d) or -1) >= 365)
        d += timedelta(days=1)
    n_days = (READ1 - READ0).days + 1
    # packet vs market_state availability by branch (from history lengths)
    avail = {}
    for lab, U in (("lake", lake_syms), ("desk", toks)):
        t = {}
        for x in U:
            a = age(x, ref_d)
            b = branch(a)
            pk = a is not None and a >= 180
            ms = "default" if (a is not None and a >= 180) else ("short_fit" if (a is not None and a >= 60) else "unavailable")
            k = t.setdefault(b, {"packet_available": 0, "packet_nan": 0, "market_state_default": 0, "market_state_short_fit": 0, "market_state_unavailable": 0})
            k["packet_available" if pk else "packet_nan"] += 1
            k[f"market_state_{ms}"] += 1
        avail[lab] = t
    stale = sorted(x for x in lake_syms if (ref - last[x]).total_seconds() > 48 * 3600) if isinstance(ref, datetime) else []
    res = {"reference_last_bar": str(ref), "lake_files": len(files), "lake_symbols": len(lake_syms), "desk_slot": f"{s.parent.name}/{s.name}",
           "desk_tokens": len(toks), "desk_in_lake": sum(1 for x in toks if x in first), "now": now, "projection_month_start": proj,
           "read_window": {"from": str(READ0), "to": str(READ1), "days": n_days, "har_coin_days": cd,
                           "har_coins_mean": {k: v / n_days for k, v in cd.items()}},
           "availability_by_branch": avail, "lake_symbols_last_bar_older_48h": stale,
           "per_symbol": {x: {"first": str(first[x]), "last": str(last[x]), "bars": bars[x], "age_days": age(x, ref_d)} for x in lake_syms}}
    C.save("d_harsplit_census.json", res)
    C.log("lake", len(lake_syms), {k: v["n"] for k, v in now["lake"].items()}, "desk", len(toks), {k: v["n"] for k, v in now["desk"].items()})
    return res


if __name__ == "__main__":
    _ = datetime.now(UTC)
    run()
