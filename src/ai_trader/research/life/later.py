"""H-LIFE-1L: the later out-of-sample read of H-LIFE-1 with frozen coefficients (registered ee63330).

Read once, on or after 2027-08-02, on Monday origins 2026-11-30 .. 2027-05-31 (targets end <= 2027-07-26), with the frozen
FULL and BASELINE logits in research/reports/life_2026-12-29/frozen_life1.json.

DATA DEPENDENCY (the user's decision; nothing here downloads): the announcement scrape (data/research/wmn/events.parquet)
stopped on 2026-11-27 and the bar panels end on 2026-12-17 / 12-18. The read needs (1) the Bybit / OKX / KuCoin
announcement feed refreshed to >= 2027-07-26 and (2) Bybit daily klines, funding and OI for all USDT perps including closed
ones refreshed to >= 2027-05-30, written to the same input paths that ai_trader.research.life.data reads. The module
refuses earlier, refuses if those inputs are stale, and returns inconclusive with fewer than 20 qualifying events.

    .venv/Scripts/python.exe -m ai_trader.research.life.later      # prints the read; record() is a separate call
"""

from __future__ import annotations

import json
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd

from ai_trader.research.life import common as C

READ_ON_OR_AFTER = date(2027, 8, 2)
ORIG0 = C.ms(2026, 11, 30)
ORIG1 = C.ms(2027, 5, 31)
NOTICES_TO = C.ms(2027, 7, 26)
BARS_TO_DAY = C.ms(2027, 5, 30) // C.DAY
MIN_EVENTS = 20
FROZEN = C.REPORT_DIR / "frozen_life1.json"


def frozen_predict(spec: dict, D: pd.DataFrame) -> np.ndarray:
    """Logit probability from a frozen spec: median imputation, standardisation, coefficients, intercept."""
    X = D[spec["feats"]].to_numpy(float)
    med = np.asarray(spec["median"], float)
    X = np.where(np.isfinite(X), X, med)
    z = (X - np.asarray(spec["mean"], float)) / np.asarray(spec["sd"], float)
    eta = spec["intercept"] + z @ np.asarray(spec["coef"], float)
    return 1.0 / (1.0 + np.exp(-eta))


def score(D: pd.DataFrame, frozen: dict) -> dict:
    D = D.copy()
    D["p_base"] = frozen_predict(frozen["base"], D)
    D["p_full"] = frozen_predict(frozen["full"], D)
    D["d"] = C.logloss(D["y"], D["p_base"]) - C.logloss(D["y"], D["p_full"])
    d = D.groupby("t")["d"].mean()
    events = int(D[D["y"] == 1].groupby("sym")["t"].min().shape[0])
    r = C.dm(d.to_numpy(), 8)
    v = C.seg_is(r["mean_d"] is not None and r["mean_d"] > 0, r["p_gt"], r["p_lt"]) if events >= MIN_EVENTS else "inconclusive"
    return {"id": "H-LIFE-1L", "segment": "clean_holdout", "verdict": v, "dm": r, "events": events, "origins": int(len(d)),
            "base_rate": float(D["y"].mean()), "delong": C.delong(D["y"].to_numpy(), D["p_full"].to_numpy(), D["p_base"].to_numpy()),
            "rel_full": C.reliability(D["y"].to_numpy(), D["p_full"].to_numpy()), "rel_base": C.reliability(D["y"].to_numpy(), D["p_base"].to_numpy())}


def read(today: date | None = None) -> dict:
    today = today or datetime.now(timezone.utc).date()
    if today < READ_ON_OR_AFTER:
        raise SystemExit(f"H-LIFE-1L is read on or after {READ_ON_OR_AFTER}; today is {today}")
    from ai_trader.research.life import data as LD

    ev = pd.read_parquet(LD.WMN, columns=["source", "known_ts"])
    last_bybit = int(ev.loc[ev["source"] == "bybit_ann", "known_ts"].max())
    if last_bybit < NOTICES_TO:
        raise SystemExit("announcement feed not refreshed to 2027-07-26 (user approval needed); the read cannot run")
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    r = LD.build_panel(ORIG0, ORIG1, out_name="panel_later.parquet")
    if r["end_day"] < BARS_TO_DAY:
        raise SystemExit("daily bars not refreshed to 2027-05-30 (user approval needed); the read cannot run")
    return score(r["panel"], frozen)


if __name__ == "__main__":
    print(json.dumps(C.jsonable(read()), indent=1, default=str))
