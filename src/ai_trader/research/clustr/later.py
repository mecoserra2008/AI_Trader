"""CLUSTR IP-1 later reads (frozen at the premise commit; read once on or after the stated date).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.clustr.later <sect|fut>

sect  OSA-CLUS-SECT-L: OSA-CLUS-SECT's statistic (budget-matched average-linkage clusters vs labels, D, NW lag 2, the HO
      calibrated multipliers from premise.json) on monthly origins 2027-01-01 .. 2027-06-01 (6; windows end by 2027-07-01),
      on the lake's Bybit linear 1h last bars (deskaud2.sect.load_panel at as_of = the read time, i.e. H-AUD-SECT-L's panel),
      with the labels of config/sectors.yaml as committed on the last commit before 2027-01-01 (point in time at the period
      start). Refuses before 2027-07-08. DATA-FAILED if fewer than 4 origins have >= 20 eligible coins.
fut   OSA-FUTCLUS-L: OSA-FUTCLUS-CAP's statistic on the quarters 2027Q1 .. 2028Q4 (yearly clusters at 2027-01-01 and
      2028-01-01 from cotx/raw as on disk at the read), NW lag 4, OSA-FUTCLUS-CAP's F2 multipliers (1.94 / 2.07) with the
      nominal t_0.95(T - 1) as a floor (the premise's HO calibration had no draws: 2 quarters). Refuses before 2029-01-15. DATA-FAILED if fewer than 6 quarters have >= 40 rows.
"""

from __future__ import annotations

import subprocess
import sys
from datetime import UTC, datetime

import numpy as np

from ai_trader.research.clustr import common as C

SECT_READ = datetime(2027, 7, 8, tzinfo=UTC)
FUT_READ = datetime(2029, 1, 15, tzinfo=UTC)


def labels_at(cut: str = "2027-01-01") -> dict[str, str]:
    import yaml

    h = subprocess.run(["git", "log", "-1", f"--before={cut}T00:00:00Z", "--format=%H", "origin/main", "--", "config/sectors.yaml"], cwd=C.ROOT,
                       capture_output=True, text=True, check=True).stdout.strip()
    y = yaml.safe_load(subprocess.run(["git", "show", f"{h}:config/sectors.yaml"], cwd=C.ROOT, capture_output=True, check=True).stdout.decode("utf-8")) or {}
    m: dict[str, str] = {}
    for key in ("sectors", "overrides"):   # deskaud2.common.effective_sectors' rule: overrides > sectors
        for k, v in (y.get(key) or {}).items():
            if isinstance(k, str) and isinstance(v, str):
                m[k] = v
    from ai_trader.research.redata import common as RC

    return {s: v for s, v in m.items() if v and v not in RC.EXCLUDED_SECTORS and s not in RC.EXCLUDED_SYMBOLS and s != "BTCUSDT"}


def read_sect() -> dict:
    from ai_trader.research.clustr import crypto as K
    from ai_trader.research.deskaud2 import sect as DS

    now = datetime.now(UTC)
    if now < SECT_READ:
        raise SystemExit(f"OSA-CLUS-SECT-L: refuses before {SECT_READ:%Y-%m-%d}")
    pr = C.gate()
    lab = labels_at()
    P = DS.load_panel(sectors=lab, as_of=now, end_ms=C.ms(2027, 7, 1, 1))
    org = [C.ms(2027, m, 1) for m in range(1, 7)]
    bl = [b for b in (K.origin_block(P, o) for o in org) if b is not None and "sums" in b]
    if sum(1 for b in bl if b["n"] >= 20) < 4:
        return {"verdict": "inconclusive", "data_failed": True, "origins": len(bl)}
    m = pr["mult"]["OSA-CLUS-SECT"]["HO"]
    st = K.era_stat(bl, "sm")
    if st.get("se"):
        st["verdict"] = "supports" if st["D"] - m["pass"] * st["se"] > 0 else ("contradicts" if st["D"] + m["contra"] * st["se"] < 0 else "inconclusive")
    C.save("later_sect.json", {"stat": st, "origins": [K.strip([b])[0] for b in bl]})
    return st


def read_fut() -> dict:
    from ai_trader.research.clustr import fut as F

    if datetime.now(UTC) < FUT_READ:
        raise SystemExit(f"OSA-FUTCLUS-L: refuses before {FUT_READ:%Y-%m-%d}")
    pr = C.gate()
    Z = F.load_z_until("2028-12-31")
    rows = []
    Zv, dates = Z.to_numpy(), Z.index
    iu, ju = np.triu_indices(Zv.shape[1], 1)
    for year in (2027, 2028):
        yp = F.year_parts(Zv, dates, year, False, np.random.default_rng(C.SEED))
        if yp is None:
            continue
        wl = {k: (np.asarray(v)[iu] == np.asarray(v)[ju]) for k, v in yp["parts"].items()}
        for q0, q1, _ in F.quarters(year):
            msk = (dates >= q0) & (dates < q1)
            if msk.sum() < C.MIN_FUT_Q:
                continue
            rp = F.corr(Zv[msk], C.MIN_FUT_Q)[iu, ju]
            ok = np.isfinite(rp)
            rows.append({"era": "L", "q": str(q0.date()), "sums": {k: C.sums(rp[ok], w[ok]) for k, w in wl.items()}})
    if len(rows) < 6:
        return {"verdict": "inconclusive", "data_failed": True, "quarters": len(rows)}
    m = pr["mult"]["OSA-FUTCLUS-CAP"]["F2"]   # the HO calibration had no draws (2 quarters): F2's multipliers, floor nominal t
    st = F.era_stat(rows, "L")
    if st.get("se"):
        q = C.t_q(st["df"])
        mp, mc = max(m["pass"], q), max(m["contra"], q)
        st["verdict"] = "supports" if st["D"] - mp * st["se"] > 0 else ("contradicts" if st["D"] + mc * st["se"] < 0 else "inconclusive")
    C.save("later_fut.json", {"stat": st, "quarters": rows})
    return st


if __name__ == "__main__":
    {"sect": read_sect, "fut": read_fut}[sys.argv[1]]()
