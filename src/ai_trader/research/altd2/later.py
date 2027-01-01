"""ALTD2 later read MEC-D2FOMC-ALT1M-L (IP-1; registered before any 2027 data).

MEC-D2FOMC-ALT1M's statistic and rule (without the era clause: one segment) frozen at the premise commit, on the scheduled FOMC
meetings of 2027 (events.parquet, release_ms in [2027-01-01, 2028-01-01)), read from the Binance USDT-M 1m klines
(data/research/relx/binance_klines_1m, as appended by a user-approved refresh; nothing is downloaded here) on the ET-date grid
2026-07-01 .. 2027-12-31: the equal-weight alt basket of the alts with a full +60 .. +180 coverage window (kept rows) at >= 75 %
of the 2027 meetings, one basket column for every grid day, RV of B (+90 .. +120), D2GATE's matching, the 50 x 56-day cap
(FOMC dates left out), pooled ratio of sums; altd2.stats.decide against 2,000 same-month placebo draws of the 2027 design at
1.2 (seed SEED + 1500).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.altd2.later read [--allow-changed]

Refuses before 2028-01-10 00:00 UTC, without the ALTD2 premise's all_pass (RB-1), or when a pinned file changed
(--allow-changed reads anyway and records every changed pin as a deviation). Inconclusive below 5 meetings with a pair;
data-failed (run false) when BTCUSDT's 1m file has no row on or after 2027-12-30 00:00 UTC.
"""

from __future__ import annotations

import hashlib
import sys
from datetime import UTC, datetime

import numpy as np

from . import common as C

PIN_FILES = ("src/ai_trader/research/altd2/common.py", "src/ai_trader/research/altd2/data.py", "src/ai_trader/research/altd2/stats.py",
             "src/ai_trader/research/relgap/data.py", "src/ai_trader/research/relgap/placebo.py", "src/ai_trader/research/relgap/common.py",
             "src/ai_trader/research/d2gate/common.py", "src/ai_trader/research/repl2/common.py")
PINS: dict[str, str] = {
    "src/ai_trader/research/altd2/common.py": "27c556d134115507",
    "src/ai_trader/research/altd2/data.py": "ba7bda495c5611c7",
    "src/ai_trader/research/altd2/stats.py": "a34a5eaa9e6b657f",
    "src/ai_trader/research/relgap/data.py": "81fef14dd7b517f2",
    "src/ai_trader/research/relgap/placebo.py": "84a8f33330eb4de3",
    "src/ai_trader/research/relgap/common.py": "aa20cd4a33fe7df6",
    "src/ai_trader/research/d2gate/common.py": "327d59c03a8488fb",
    "src/ai_trader/research/repl2/common.py": "92cfc58cc39e19fa",
}


def pins() -> dict[str, str]:
    return {f: hashlib.sha256((C.ROOT / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16] for f in PIN_FILES}


def read(allow_changed: bool = False) -> dict:
    from ai_trader.research.relgap import data as RDA

    from . import data as DA
    from . import premise as PR
    from . import stats as ST

    if datetime.now(UTC) < datetime.fromisoformat(C.LATER_READ).replace(tzinfo=UTC):
        raise SystemExit(f"MEC-D2FOMC-ALT1M-L reads on or after {C.LATER_READ}")
    C.gate()
    changed = {f: v for f, v in pins().items() if PINS.get(f) != v}
    if changed and not allow_changed:
        raise SystemExit(f"pinned files changed: {sorted(changed)} (--allow-changed records them as deviations)")
    days = DA.day_grid(C.LATER_D0, C.LATER_D1)
    K = DA.build(days=days)
    ub = K["syms"].index("BTCUSDT")
    last_btc = DA.read_year("BTCUSDT", 2027)
    run = bool(last_btc is not None and len(last_btc["ts"]) and int(last_btc["ts"][-1]) >= C.ms(2027, 12, 30))
    S = PR.sets()
    evd = C.event_days()
    fo = C.releases(("fomc",))
    an = RDA.anchors_for(fo, evd, C.LATER_LO, C.LATER_HI)
    pos = {d: i for i, d in enumerate(days)}
    idx = [pos[a[1]] for a in an if a[1] in pos]
    mem = DA.members(K, {"L": idx}, C.MEMBER_SHARE)["L"]
    X = DA.window_rv(DA.basket_bars(K["R"], mem, DA.warm(K)), "B")[:, None]
    med = ST.med_for(X, days, S["fomc"])
    ok = [d for i, d in enumerate(days) if np.isfinite(X[i, 0])]
    from ai_trader.research.relgap import placebo as RPL

    pool = RPL.pool(ok, S["fomc"] | S["cpi"] | S["nfp"], evd, nyse_only=False)
    pm = ST.totals(X, pos, an, med, None)
    n_rel = int((pm["D"] > 0).sum())
    rr = ST.rr_sel(pm, None, 1)
    sim = ST.placebo(X, pos, an, pool, evd, med, (C.H0,), C.N_REF, C.SEED + 1500, C.MIN_REL_LATER, eras=None, uo_fn=None)
    dec = ST.decide(rr, sim["rr"][C.H0], None, None, n_rel, C.MIN_REL_LATER)
    verdict = dec["verdict"] if run else "inconclusive"
    _ = ub
    return {"run": run, "verdict": verdict, "decision": dec, "members": [K["syms"][u] for u in mem], "meetings": [a[1] for a in an],
            "changed_pins": changed}


if __name__ == "__main__":
    if sys.argv[1:2] == ["read"]:
        print(read("--allow-changed" in sys.argv))
