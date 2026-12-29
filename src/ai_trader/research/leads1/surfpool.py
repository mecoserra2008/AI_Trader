"""H-LEADS1-SP1L: later read of SURF's 1-day 50/50 linear pool (MIX = 0.5 RND* + 0.5 HAR-t) against HAR-t on log score,
BTC + ETH, 08:00 UTC origins 2026-12-30 .. 2027-12-29. Block LEADS1, registered 390f270. Every SURF model is frozen on
SURF's fit window (outcomes ending <= 2024-01-01); the read recomputes the parameters with surf.run.forecasts and refuses
if they differ from research/reports/leads1_2026-12-29/frozen_surf1d.json. Read once, on or after 2028-01-06.

    .venv/Scripts/python.exe -m ai_trader.research.leads1.surfpool
"""

from __future__ import annotations

import json
from datetime import date, datetime, timezone

import numpy as np
import polars as pl

from ai_trader.research.leads1 import common as L

O0 = int(datetime(2026, 12, 30, 8, tzinfo=timezone.utc).timestamp() * 1000)
O1 = int(datetime(2027, 12, 29, 8, tzinfo=timezone.utc).timestamp() * 1000)
MIN_DATES = 250
FROZEN = L.REPORT_DIR / "frozen_surf1d.json"
TOL = 1e-6                 # numerical definition of "differ" (deterministic refit; guards against lake revisions)


def _flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{pre}{k}."))
        elif isinstance(v, list):
            out.update({f"{pre}{k}[{i}]": x for i, x in enumerate(v)})
        else:
            out[f"{pre}{k}"] = v
    return out


def params_match(new: dict, frozen: dict) -> tuple[bool, float]:
    a, b = _flat(new), _flat(frozen)
    keys = [k for k in b if isinstance(b[k], (int, float)) and not k.endswith("n_fit")]
    diff = max(abs(float(a.get(k, np.nan)) - float(b[k])) for k in keys)
    return bool(np.isfinite(diff) and diff <= TOL), float(diff)


def paired_diff(frames: dict[str, pl.DataFrame]) -> np.ndarray:
    """Per-date mean over BTC and ETH of ls(MIX) - ls(HAR-t), dates where both coins are valid, inside the window."""
    parts = []
    for x, f in frames.items():
        g = f.filter(f["ok"] & (pl.col("o") >= O0) & (pl.col("o") <= O1))
        parts.append(pl.DataFrame({"o": g["o"], "v": g["ls_MIX"] - g["ls_HAR-t"], "a": [x] * g.height}))
    q = pl.concat(parts).group_by("o").agg(pl.col("v").mean(), pl.len().alias("k")).filter(pl.col("k") == len(frames)).sort("o")
    return q["v"].to_numpy()


def read_later(as_of: datetime | None = None, today: date | None = None) -> dict:
    from ai_trader.research.surf import data as sd
    from ai_trader.research.surf import density as dn
    from ai_trader.research.surf import run as sr
    from ai_trader.research.surf import scoring as sc
    from ai_trader.storage.lake import Lake

    L.refuse_before("H-LEADS1-SP1L", today)
    as_of = as_of or datetime.now(timezone.utc)
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))["params"]
    lake = Lake()
    frames = {}
    for x in sd.ASSETS:
        df = sd.origins(lake, x, as_of)
        d = sr.cols(df)
        F, diag = dn.rnd_batch(d["iv_atm_7"], d["iv_rr25_7"], d["iv_bf25_7"])
        f, p = sr.forecasts(df, 1, F, diag)
        ok, diff = params_match({"HAR-t": p["HAR-t"], "RND*": p["RND*"]}, {"HAR-t": frozen[x]["HAR-t"], "RND*": frozen[x]["RND*"]})
        if not ok:
            raise SystemExit(f"{x}: refitted SURF parameters differ from the frozen ones (max |diff| {diff}); the read refuses")
        frames[x] = f.select("o", "ok", "ls_MIX", "ls_HAR-t")
    v = paired_diff(frames)
    if len(v) < MIN_DATES:
        raise SystemExit(f"only {len(v)} valid dates in the window; the read needs {MIN_DATES}")
    r = sc.dm_one_sided(v, 1)
    return {"id": "H-LEADS1-SP1L", "segment": "clean_holdout", "verdict": L.seg_verdict(r["mean"], r["p_gt"], r["p_lt"], sign=1), "dm": r}


if __name__ == "__main__":
    print(json.dumps(L.jsonable(read_later()), indent=1, default=str))
