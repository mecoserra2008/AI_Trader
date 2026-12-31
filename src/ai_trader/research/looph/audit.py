"""AUD-LOOPH-F read (forward audit of the frozen loop-health detector, 2027-01-04 .. 2027-03-31; read on or after 2027-04-07).

    $G .venv/Scripts/python.exe -m ai_trader.research.looph.audit

Runs looph.replay.main on the window with cfgs=[detector.FROZEN] (k 1.5, m 3, P1, E 2) and applies the registered rule
(verdict()). Refuses before READ_FROM. Read only (research/desk, logs/); output data/research/looph/aud_looph_f.json.
"""

from __future__ import annotations

from datetime import datetime, timezone

from . import common as C
from . import detector as D

UTC = timezone.utc
WINDOW = (datetime(2027, 1, 4, tzinfo=UTC), datetime(2027, 4, 1, tzinfo=UTC))
READ_FROM = datetime(2027, 4, 7, tzinfo=UTC)
MIN_SLOTS = 1000
MIN_FEEDS_SHARE = 0.5
LONG_RUN = 6


def verdict(truth_runs: list[dict], false: int, producer_weeks: float) -> dict:
    """Registered rule. truth_runs: [{slots, latency}] (latency None = never flagged); false episodes; producer-weeks."""
    lo, hi = D.poisson_bounds(false, producer_weeks, 0.90)
    has = len(truth_runs) > 0
    recall = has and all(t["latency"] is not None and t["latency"] <= D.DETECT_WITHIN for t in truth_runs)
    missed_long = [t for t in truth_runs if t["slots"] >= LONG_RUN and (t["latency"] is None or t["latency"] > D.DETECT_WITHIN)]
    contra = bool(missed_long) or lo > 1.0
    supp = recall and hi <= 1.0 and not contra
    v = "contradicts" if contra else ("supports" if supp else "inconclusive")
    return {"verdict": v, "truth_runs": len(truth_runs), "recall_clause": ("data_failed" if not has else ("pass" if recall else "fail")),
            "missed_long_runs": len(missed_long), "false": false, "producer_weeks": producer_weeks, "rate": false / producer_weeks if producer_weeks else None,
            "rate_lo90": lo, "rate_hi90": hi}


def read(now: datetime | None = None) -> dict:
    now = now or datetime.now(UTC)
    if now < READ_FROM:
        raise RuntimeError(f"AUD-LOOPH-F refuses before {READ_FROM.isoformat()}")
    from . import replay as R

    try:
        out = R.main(start=WINDOW[0], end=WINDOW[1], cfgs=[D.FROZEN], out_name="aud_looph_f.json")
    except IndexError:                                  # no slot in the window
        out = {"slots": 0, "observed_slots": {}}
    feeds_share = out["observed_slots"].get("snap:feeds", 0) / max(1, out["slots"])
    if out["slots"] < MIN_SLOTS or feeds_share < MIN_FEEDS_SHARE:
        res = {"verdict": "inconclusive", "data_failed": True, "slots": out["slots"], "feeds_share": feeds_share}
    else:
        g = out["grid"][0]
        res = {**verdict(g["truth_runs"], g["false"], out["producer_weeks"]), "data_failed": False, "slots": out["slots"], "feeds_share": feeds_share}
    C.save("aud_looph_f_verdict.json", res)
    return res


if __name__ == "__main__":
    print(read())
