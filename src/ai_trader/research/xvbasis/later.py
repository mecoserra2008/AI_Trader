"""REP-D3SE-XV-L (IP-1 later read of REP-D3SE-XV): the frozen statistic on the January 2027 xvenue tape, one part.

Frozen with the XVBASIS registration. Refuses before READ_FROM, unless the premise gate passed (RB-1) and unless the sources
of d3xv.read_mids, d3xv.bybit_states, d3xv.venue_panel, d3xv.part_rule, common.venue_bins and gateaud.d3.part_stats hash to
the values pinned here.

Data at the read time: the xvenue journal data/journal/xvenue 2026-12-27 .. 2027-01-31 (5 warm-up days for the venue's
baseline), the live gate's 1m cache data/live/gates_cache from its first file to 2027-02-01 00:00 UTC and lake liquidations
(gateaud.d3.read_liq). Bins 2027-01-01 00:00 .. 2027-02-01 00:00 UTC, the 11 tape coins, Hyperliquid mids. Statistic:
R_el = sum y / sum mu over elevated ok bins (d3xv.part_rule, day bootstrap 2,000 draws, seed 20261230 + 7); supports iff
lb95 > 1 and R_el >= 1.5429; contradicts iff ub95 < 1.5429; else inconclusive (also if the tape, the cache or the
liquidations are missing). One id, no Holm; read regardless of REP-D3SE-XV's verdict. OKX reported (descriptive).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.xvbasis.later
"""

from __future__ import annotations

import hashlib
import inspect
import json
from datetime import UTC, date, datetime

from ai_trader.research.xvbasis import common as C

READ_FROM = date(2027, 2, 3)
L_START = datetime(2027, 1, 1, tzinfo=UTC)
L_END = datetime(2027, 2, 1, tzinfo=UTC)
PINS: dict[str, str | None] = {   # sha256 of the sources at registration (pins())
    "read_mids": "02a313f99df27a42f1b154e206f3d11a8db4680c8d6be2801185226181001e7f",
    "bybit_states": "688944e263b15cc3b0968b28476562211d20d392af232f3acc88089e1de4146d",
    "venue_panel": "123ef7a4cf724a483fd0f4ee61747ff21bb27cb1c0f89c2f91211e58eb4b9449",
    "part_rule": "dc8d1ee1df1a477f888cf63f356f6f1c7437760dc45a7155d2dd1caeb0fa384a",
    "venue_bins": "5b7d1be830f3e5b14a0deb2561c7f172f8483540d4d5085aee089d8d49b204c5",
    "part_stats": "0a7e25ed930489642208ef97f509807eb6817013d0735f1d220bf489fe14540e"}


def pins() -> dict:
    from ai_trader.research.gateaud import d3 as GD
    from ai_trader.research.xvbasis import d3xv

    fns = {"read_mids": d3xv.read_mids, "bybit_states": d3xv.bybit_states, "venue_panel": d3xv.venue_panel, "part_rule": d3xv.part_rule,
           "venue_bins": C.venue_bins, "part_stats": GD.part_stats}
    return {k: hashlib.sha256(inspect.getsource(f).encode()).hexdigest() for k, f in fns.items()}


def _check(today: date) -> None:
    if today < READ_FROM:
        raise SystemExit(f"REP-D3SE-XV-L is read on or after {READ_FROM}; today is {today}")
    C.gate()
    got = pins()
    for k, v in PINS.items():
        if v is not None and got[k] != v:
            raise SystemExit(f"REP-D3SE-XV-L: {k} changed since registration ({got[k]} != {v})")


def run(today: date | None = None) -> dict:
    from ai_trader.research.xvbasis import d3xv

    _check(today or datetime.now(UTC).date())
    r = d3xv.run_window(L_START, None, L_END, venues=(C.D3_VENUE, C.D3_ARM), seed=C.SEED + 7)
    out = {"REP-D3SE-XV-L": r["venues"][C.D3_VENUE], "okx_descriptive": r["venues"][C.D3_ARM], "meta": r["meta"], "pins": pins()}
    C.save("res_later.json", out)
    return out


if __name__ == "__main__":
    print(json.dumps(C.jsonable(run()), indent=1)[:4000])
