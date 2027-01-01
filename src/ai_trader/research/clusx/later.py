"""CLUSX IP-1 later reads (frozen at the premise commit; read once on or after the stated date).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.clusx.later <unmap|alt>

unmap  MEC-CLUS-UNMAP-L: MEC-CLUS-UNMAP's statistic (budget-matched average-linkage clusters vs N_RANDOM budget-matched random
       partitions, D, NW lag 2, the premise's HO calibrated multipliers) on monthly origins 2027-01-01 .. 2027-06-01 (6;
       windows end by 2027-07-01) on the lake's Bybit linear 1h last bars (deskaud2.sect.load_panel at as_of = the read time)
       for the candidate coins: the by1h crypto universe without a casclong/bn1h file (clusx.core.universe, as on disk at the
       premise) that are unlabelled or 'other' in config/sectors.yaml as committed on the last origin/main commit before
       2027-01-01 (clustr.later.labels_at's rule). Refuses before 2027-07-08. DATA-FAILED if fewer than 4 origins have >= 30
       eligible coins.
alt    OSA-ALTBETA-CLAUSE-L: OSA-ALTBETA-CLAUSE's statistic (clusx.alt.origin_block: the budget-matched top alt-beta block vs
       the labels on CLUSTR's eligible pairs; equal-weight index) on the same origins and OSA-CLUS-SECT-L's panel (the lake's
       Bybit 1h with the labels as committed before 2027-01-01), NW lag 2, the premise's HO multipliers. Refuses before
       2027-07-08. DATA-FAILED if fewer than 4 origins have >= 20 eligible coins.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np

from ai_trader.research.clusx import common as C

READ = datetime(2027, 7, 8, tzinfo=UTC)
ORIGINS = [C.ms(2027, m, 1) for m in range(1, 7)]


def _raw_labels_at(cut: str = "2027-01-01") -> dict[str, str]:
    import subprocess

    import yaml

    h = subprocess.run(["git", "log", "-1", f"--before={cut}T00:00:00Z", "--format=%H", "origin/main", "--", "config/sectors.yaml"], cwd=C.ROOT,
                       capture_output=True, text=True, check=True).stdout.strip()
    y = yaml.safe_load(subprocess.run(["git", "show", f"{h}:config/sectors.yaml"], cwd=C.ROOT, capture_output=True, check=True).stdout.decode("utf-8")) or {}
    m: dict[str, str] = {}
    for key in ("sectors", "overrides"):
        for k, v in (y.get(key) or {}).items():
            if isinstance(k, str) and isinstance(v, str):
                m[k] = v
    return m


def read_unmap() -> dict:
    from ai_trader.research.clusx import core as K
    from ai_trader.research.deskaud2 import sect as DS

    now = datetime.now(UTC)
    if now < READ:
        raise SystemExit(f"MEC-CLUS-UNMAP-L: refuses before {READ:%Y-%m-%d}")
    pr = C.gate()
    raw = _raw_labels_at()
    syms, tags, _ = K.universe()
    cand = {s: "unlab" for s in syms if tags[s] != "bn" and (raw.get(s) in (None, "other"))}
    P = DS.load_panel(sectors=cand, as_of=now, end_ms=C.ms(2027, 7, 1, 1))
    bl = K.seg_blocks(P, ORIGINS, np.ones(len(P["symbols"]), bool), C.SEED + 101, variants=("sm",))
    if sum(1 for b in bl if b["n"] >= 30) < 4:
        return {"verdict": "inconclusive", "data_failed": True, "origins": len(bl)}
    m = pr["mult"]["MEC-CLUS-UNMAP"]["HO"]
    st = C.cal_stat(K.seg_stat(bl), m["pass"], m["contra"])
    C.save("later_unmap.json", {"stat": st, "origins": K.strip(bl)})
    return st


def read_alt() -> dict:
    from ai_trader.research.clustr.later import labels_at
    from ai_trader.research.clusx import alt as A
    from ai_trader.research.deskaud2 import sect as DS

    now = datetime.now(UTC)
    if now < READ:
        raise SystemExit(f"OSA-ALTBETA-CLAUSE-L: refuses before {READ:%Y-%m-%d}")
    pr = C.gate()
    P = DS.load_panel(sectors=labels_at(), as_of=now, end_ms=C.ms(2027, 7, 1, 1))
    bl = [b for b in (A.origin_block(P, o) for o in ORIGINS) if b is not None and "sums" in b]
    if sum(1 for b in bl if b["n"] >= 20) < 4:
        return {"verdict": "inconclusive", "data_failed": True, "origins": len(bl)}
    m = pr["mult"]["OSA-ALTBETA-CLAUSE"]["HO"]
    st = C.cal_stat(A.era_stat(bl), m["pass"], m["contra"])
    C.save("later_alt.json", {"stat": st, "origins": A.strip(bl)})
    return st


if __name__ == "__main__":
    {"unmap": read_unmap, "alt": read_alt}[sys.argv[1]]()
