"""H-REP-BASIS-F: forward replication of H-TRT-BASIS on January 2027.

The desk prints basis_bp.mark_index = 1e4 ln(mark / index) per token in xs.json and flags |basis| >= 25 bp
(desk/xs.py FLAG_RULES basis_abs_bp). Per crypto token: the share of recorded snapshot rows with |mark_index| >= 25 bp in
December 2026 (snapshots with as_of in [2026-12-01, 2027-01-01)) and in January 2027 ([2027-01-01, 2027-02-01)); tokens with
>= 100 rows in each month. Read once on or after 2027-02-01 (refuses earlier).

  PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.repl2b.basisf read
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import UTC, date, datetime

import numpy as np

from ai_trader.research.repl2b import common as C

DEC = (C.utc(2026, 12, 1), C.utc(2027, 1, 1))
JAN = (C.utc(2027, 1, 1), C.utc(2027, 2, 1))
EARLIEST = date(2027, 2, 1)
FLAG_BP = 25.0
MIN_OBS = 100
RHO_MIN, RHO_LB, TOP_SHARE = 0.5, 0.3, 0.5
N_TOP = 5


def collect(lo, hi) -> tuple[dict, dict]:
    """symbol -> list of printed mark_index basis values over snapshots with as_of in [lo, hi); symbol -> asset_class."""
    from ai_trader.research.readaud import common as RC

    vals, cls = defaultdict(list), {}
    for _s, d in RC.iter_xs(lo=lo, hi=hi):
        a = datetime.fromisoformat(d["as_of"])
        if not (lo <= a < hi):
            continue
        for t in d["tokens"]:
            b = (t.get("basis_bp") or {}).get("mark_index")
            if b is None:
                continue
            vals[t["symbol"]].append(float(b))
            cls[t["symbol"]] = t.get("asset_class")
    return vals, cls


def stats_of(dec: dict, jan: dict, cls: dict) -> dict:
    from ai_trader.research.costaud import common as CC

    syms = sorted(s for s in set(dec) & set(jan) if cls.get(s) == "crypto" and len(dec[s]) >= MIN_OBS and len(jan[s]) >= MIN_OBS)
    if len(syms) < 10:
        return {"n": len(syms), "verdict": "inconclusive", "reason": "fewer than 10 eligible tokens"}
    fd = np.array([np.mean(np.abs(dec[s]) >= FLAG_BP) for s in syms])
    fj = np.array([np.mean(np.abs(jan[s]) >= FLAG_BP) for s in syms])
    nd = np.array([np.sum(np.abs(dec[s]) >= FLAG_BP) for s in syms], float)
    nj = np.array([np.sum(np.abs(jan[s]) >= FLAG_BP) for s in syms], float)
    r = CC.spearman_boot(fd, fj)
    top = np.argsort(-nd, kind="stable")[:N_TOP]
    share = float(nj[top].sum() / nj.sum()) if nj.sum() > 0 else None
    r.update({"tokens": len(syms), "top5_dec": [syms[i] for i in top], "top5_share_of_jan_flags": share,
              "flags_dec": int(nd.sum()), "flags_jan": int(nj.sum()), "flag_rate_dec": float(nd.sum() / sum(len(dec[s]) for s in syms)),
              "flag_rate_jan": float(nj.sum() / sum(len(jan[s]) for s in syms)),
              "p_analytic": C.fisher_z_p(r.get("rho"), r.get("n"), RHO_LB)})
    passed = r.get("rho") is not None and r["rho"] >= RHO_MIN and r["p10"] > RHO_LB and share is not None and share >= TOP_SHARE
    failed = (r.get("rho") is not None and r["p95"] < RHO_MIN) or (share is not None and share < TOP_SHARE)
    r["verdict"] = "supports" if passed else ("contradicts" if failed else "inconclusive")
    return r


def read(today: date | None = None) -> dict:
    today = today or datetime.now(UTC).date()
    if today < EARLIEST:
        raise SystemExit(f"H-REP-BASIS-F is read on or after {EARLIEST}; today is {today}")
    dec, cls_d = collect(*DEC)
    jan, cls_j = collect(*JAN)
    res = stats_of(dec, jan, {**cls_d, **cls_j})
    C.save("res_basisf.json", res)
    return res


if __name__ == "__main__":
    if (sys.argv[1] if len(sys.argv) > 1 else "") == "read":
        print(json.dumps(C.jsonable(read()), indent=1))
