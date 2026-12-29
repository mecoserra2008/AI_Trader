"""RULELIVE test run (registered block RULELIVE). RB-1: refuses to start unless every premise part exists with all checks
passed (or a failed check is listed in ALLOWED_FAILS with the registered reason). Per venue, one symbol at a time, writes
data/research/rulelive/units_<venue>/<SYM>.json (units, controls, flush events, baseline, R-PX-2 blocked candidates for
zoo_ew and tsmom_30d), then `stats` aggregates (record.py).

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name rulelive_run_bn -- \
        .venv/Scripts/python.exe -m ai_trader.research.rulelive.run units bn
"""

from __future__ import annotations

import json
import sys

from ai_trader.research.rulelive import common as C
from ai_trader.research.rulelive import core as K

PARTS = ("rules", "labels", "repro", "counts_bn", "counts_by", "pilot", "pit")
ALLOWED_FAILS: dict[str, str] = {      # premise checks that fail for a registered, disclosed reason (block RULELIVE)
    "repro.H-T1_reproduced": "H-T1 (R-PX-2's first evidence) was computed 2026-11-07 by study code that predates the first repository commit "
                             "a69a940; it cannot be rebuilt from its own code. RL-PX2-TREND reuses execution.gate's deviation (reproduced on 3 "
                             "journaled blocks) and trend_sleeves.walk / stream (reproduced on a real packet), not H-T1's code.",
}


def premise_ok() -> tuple[bool, list[str]]:
    bad = []
    for p in PARTS:
        f = C.OUT / f"premise_{p}.json"
        if not f.exists():
            bad.append(f"{p}: missing")
            continue
        for k, v in (json.loads(f.read_text(encoding="utf-8")).get("checks") or {}).items():
            if not v and f"{p}.{k}" not in ALLOWED_FAILS:
                bad.append(f"{p}.{k}")
    return not bad, bad


def units(venue: str) -> None:
    ok, bad = premise_ok()
    if not ok:
        raise SystemExit(f"RB-1: premise not passed: {bad}")
    syms = K.bn_symbols() if venue == "bn" else K.bybit_symbols()
    od = C.OUT / f"units_{venue}"
    for i, s in enumerate(syms):
        p = od / f"{s}.json"
        if p.exists():
            continue
        f1, f4 = K.frames_for(venue, s, oi=True)
        if f1.height == 0 or f4.height == 0:
            C.save(f"units_{venue}/{s}.json", {"symbol": s, "empty": True})
            continue
        r9 = K.r9_units(s, f1, f4, with_controls=True)
        fl = K.flush_units(s, f1, f4) if venue == "bn" else {"events": [], "baseline": []}
        pz = K.px2_units(s, f1, f4, "zoo_ew")
        pt = K.px2_units(s, f1, f4, "tsmom_30d")
        C.save(f"units_{venue}/{s}.json", {"symbol": s, "r9": r9["units"], "controls": r9["controls"], "flush": fl["events"], "baseline": fl["baseline"],
                                            "px2_zoo": pz["rows"], "px2_tsm": pt["rows"], "zoo_trades": pz.get("n_trades"), "tsm_trades": pt.get("n_trades")})
        C.log(venue, i + 1, len(syms), s, len(r9["units"]), len(pz["rows"]))
    C.log("done", venue)


if __name__ == "__main__":
    if sys.argv[1] == "units":
        units(sys.argv[2])
    elif sys.argv[1] == "check":
        print(premise_ok())
