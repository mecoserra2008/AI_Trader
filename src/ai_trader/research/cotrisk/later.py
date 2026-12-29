"""COTRISK later read of H-COTR-1 (H-COTR-1L; D-COTR-R branch b): the per-date cross-sectional slope of the frozen
HAR-RS baseline residual on |z156| over the first 52 weekly release-date origins whose report date is after 2026-12-22.

`freeze()` writes the IS-fitted baseline (4 HAR-RS betas + 56 market x side fixed effects; fitted on the llm_in_sample
origins 2000 .. 2026H1, cleaned returns) to research/reports/cotrisk_2026-12-29/frozen_baseline.json (committed).
`read(as_of)` refuses before 52 complete origins exist; it rebuilds the COTX panel from whatever cotx data are on disk
(re-downloaded public CFTC + yfinance data at the read; this module downloads nothing) and applies the frozen baseline.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.cotrisk.later freeze
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.cotrisk.later read      # at the read
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from ai_trader.research.cotrisk import common as C
from ai_trader.research.cotrisk import data as D
from ai_trader.research.cotrisk import panel as PN

FROZEN = C.ROOT / "research" / "reports" / "cotrisk_2026-12-29" / "frozen_baseline.json"
AFTER = pd.Timestamp("2026-12-22")
N_ORIGINS = 52


def freeze() -> dict:
    df, _ = D.build()
    a = PN.frame(df)
    ai = a[a.seg == "IS"]
    b, fe = C.fe_fit(ai, "y", D.HAR, "cell")
    out = {"block": "COTR f54827f", "har": D.HAR, "beta": dict(zip(D.HAR, map(float, b))), "fe": {k: float(v) for k, v in fe.items()},
           "fit": {"rows": int(len(ai)), "first": str(ai.t.min())[:10], "last": str(ai.t.max())[:10]}, "after": str(AFTER.date()), "n_origins": N_ORIGINS}
    FROZEN.parent.mkdir(parents=True, exist_ok=True)
    FROZEN.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    return out


def read(as_of=None) -> dict:
    fz = json.loads(FROZEN.read_text(encoding="utf-8"))
    df, _ = D.build()
    df["seg_all"] = np.where(df["end"].notna(), "ALL", "")          # every origin with a complete 20-session window
    a = D.assemble(df, seg="seg_all")
    new = a[a["t"] > AFTER]
    dates = sorted(new["t"].unique())
    if len(dates) < N_ORIGINS:
        raise SystemExit(f"only {len(dates)} complete weekly origins after {AFTER.date()}; the read needs {N_ORIGINS}")
    new = new[new["t"].isin(dates[:N_ORIGINS])].copy()
    b = np.array([fz["beta"][k] for k in D.HAR])
    fe = pd.Series(fz["fe"])
    new["res"] = new["y"] - C.fe_predict(new, D.HAR, "cell", b, fe)
    s = C.per_date_slope(new, "res", "c", "t")
    v = C.seg_verdict(s["mean_slope"], s["p_gt0"], s["p_lt0"])
    return {"verdict": v, **s, "first_origin": str(dates[0])[:10], "last_origin": str(dates[N_ORIGINS - 1])[:10]}


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "freeze":
        print(json.dumps(freeze()["fit"]))
    elif cmd == "read":
        print(json.dumps(C.jsonable(read())))
    else:
        raise SystemExit("usage: later freeze | later read")
