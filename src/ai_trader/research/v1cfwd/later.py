"""BK-FC-L reader: H-BOOKV1-Fc's statement on 364 book days (2026-12-27 .. 2027-12-25), block V1CFWD. Read once.

    .venv/Scripts/python.exe -m ai_trader.research.v1cfwd.later        # refuses before 2027-12-29 00:00 UTC

Refuses (RuntimeError) before 2027-12-29 00:00 UTC, while the 2027-12-25 row is missing from the first-seen v1c rows
(data/research/bookv1/forward/book_marks_v1c.jsonl), or if any code hash frozen in frozen_spec_v1c.json differs from the
file. Statistics with the frozen functions (bookx.book.sharpe / nw_t, bookv1.spec.max_dd). It returns the verdict dict and
does not write the result row; the caller records it with hypotheses.record("BK-FC-L", "clean_holdout", ...).
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ai_trader.research.v1cfwd import common as CM

HID = "BK-FC-L"
START = pd.Timestamp("2026-12-27")
LAST_DAY = pd.Timestamp("2027-12-25")                    # 364 book days
READ_NOT_BEFORE = datetime(2027, 12, 29, tzinfo=UTC)
P95_V1CP = 0.07583976814068627                           # frozen_spec_v1c.json dd_p95_182d_IS_v1cP
DD_LIMIT = 2.0 * P95_V1CP                                # 0.1516795
T_CRIT = 1.04
COV_NEED, COV_DAYS = 0.70, 0.80


def budget() -> dict[str, float]:
    from ai_trader.research.bookv1 import spec as SP

    return {s: 1 / 12 for s in SP.WS16} | {SP.FUT: 0.5}


def guard(now: datetime, rows: list[dict], fz: dict) -> None:
    if now < READ_NOT_BEFORE:
        raise RuntimeError(f"{HID}: read refused before {READ_NOT_BEFORE.isoformat()} (now {now.isoformat()})")
    if str(LAST_DAY.date()) not in {r["day"] for r in rows}:
        raise RuntimeError(f"{HID}: the {LAST_DAY.date()} v1c row is not finalised yet")
    bad = [k for k, v in fz.get("code_sha256", {}).items() if CM.sha(k) != v]
    if bad:
        raise RuntimeError(f"{HID}: frozen code hash mismatch {bad}")


def verdict(rows: list[dict], cov_share: float) -> dict:
    from ai_trader.research.bookv1 import spec as SP
    from ai_trader.research.bookx import book as B

    w = sorted((r for r in rows if START <= pd.Timestamp(r["day"]) <= LAST_DAY), key=lambda r: r["day"])
    x = np.array([r["v1c_raw"] for r in w], float)
    sh, t, dd = float(B.sharpe(x)), float(B.nw_t(x)), float(SP.max_dd(x))
    sup = sh > 0 and t >= T_CRIT and -dd <= DD_LIMIT and cov_share >= COV_NEED
    con = (sh < 0 and t <= -T_CRIT) or (-dd > DD_LIMIT and sh < 0)
    return {"days": len(x), "sharpe": sh, "nw_t": t, "max_dd": dd, "cum_ret": float(np.prod(1 + x) - 1),
            "coverage_budget_share": cov_share, "verdict": "supports" if sup else ("contradicts" if con else "inconclusive")}


def read(now: datetime | None = None) -> dict:
    from ai_trader.research.bookv1 import spec as SP
    from ai_trader.research.v1cfwd import checks as CK

    now = now or datetime.now(UTC)
    rows = CM.jsonl(CM.BOOKV1_FWD / "book_marks_v1c.jsonl")
    fz = json.loads(CM.FROZEN_SPECS[1].read_text(encoding="utf-8"))
    guard(now, rows, fz)
    w = [r for r in rows if START <= pd.Timestamp(r["day"]) <= LAST_DAY]
    fam_ok = {"WS16-SPEC": CM.family_ok_by_date(CM.bookx_cycles(), "WS16-SPEC"),
              "TRENDSR-FUT": CM.family_ok_by_date(CM.bookx_cycles(), "TRENDSR-FUT")}
    fam_of = {s: "WS16-SPEC" for s in SP.WS16} | {SP.FUT: "TRENDSR-FUT"}
    cov = CK.producer_coverage(w, fam_ok, fam_of, budget())
    impl = CK.producer_coverage(w, {}, fam_of, budget())               # missing list only (as implemented)
    out = verdict(rows, cov["budget_share_with_80pct_days"]) | {"coverage": cov, "coverage_as_implemented_information": impl}
    first182 = [r for r in w if pd.Timestamp(r["day"]) <= START + pd.Timedelta(days=181)]
    out["information_first_182_days"] = verdict(first182, cov["budget_share_with_80pct_days"]) if len(first182) > 20 else None
    return out


if __name__ == "__main__":
    print(json.dumps(read(), indent=1, default=float))
    sys.exit(0)
