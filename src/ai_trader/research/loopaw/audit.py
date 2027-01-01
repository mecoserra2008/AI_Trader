"""AUD-LOOPH-AWAKE-F read (forward audit: LOOPH's frozen detector with no wake exemptions and artefact ages on the checker's
awake clock, 2027-01-04 .. 2027-03-31; read on or after 2027-04-07).

    $G .venv/Scripts/python.exe -m ai_trader.research.loopaw.audit

Runs looph.replay.main (7b3a4ec) on AUD-LOOPH-F's window with cfgs=[looph.detector.FROZEN] through loopaw.awake.swapped
with the 'main' awake clock built from every desk slot with as_of before the window end (AW), then applies verdict()
(looph.audit.verdict, AUD-LOOPH-F's base rule). Reported beside on the same slots, with no weight: AUD-LOOPH-F's computation
(LN, unchanged), AUD-LOOPH-EV-F's wake source (EV, loopw.wake rule 'main'; the System event log read only, merged with the
data/research/loopw/evlog snapshots) and the arms 'wall', 'excess', 'thr3'. Refuses before READ_FROM.
Read only (research/desk, logs/, the System event log); outputs data/research/loopaw/.
"""

from __future__ import annotations

from datetime import datetime, timezone

from ai_trader.research.looph import audit as LA

from . import awake as A
from . import common as C
from . import replay as R

UTC = timezone.utc
WINDOW = LA.WINDOW                      # [2027-01-04, 2027-04-01) UTC, as AUD-LOOPH-F
READ_FROM = LA.READ_FROM                # 2027-04-07 00:00 UTC
MIN_SLOTS = LA.MIN_SLOTS
MIN_FEEDS_SHARE = LA.MIN_FEEDS_SHARE
ARMS = ("wall", "excess", "thr3")


def verdict(truth_runs: list[dict], false_aw: int, producer_weeks: float) -> dict:
    """Registered rule: AUD-LOOPH-F's (looph.audit.verdict) on the awake-clock run."""
    return LA.verdict(truth_runs, false_aw, producer_weeks)


def clocks(times: list[datetime]) -> dict:
    out = {r: A.Clock(A.asleep_intervals(times, r)) for r in A.RULES}
    out["wall"] = A.Clock([])
    return out


def read(now: datetime | None = None) -> dict:
    now = now or datetime.now(UTC)
    if now < READ_FROM:
        raise RuntimeError(f"AUD-LOOPH-AWAKE-F refuses before {READ_FROM.isoformat()}")
    times, _ = R.check_times(WINDOW[1])
    ck = clocks(times)
    try:
        aw = R.run(WINDOW, "awake", "aud_awake", clk=ck["main"])
        ln = R.run(WINDOW, "ln", "aud_ln")
    except IndexError:                  # no slot in the window
        res = {"verdict": "inconclusive", "data_failed": True, "slots": 0}
        C.save("aud_looph_awake_f_verdict.json", res)
        return res
    sa, sl = R.summary(aw), R.summary(ln)
    try:
        from ai_trader.research.loopw import wake as W

        ev = W.events(live=True, snapshots=True)
        se = R.summary(R.run(WINDOW, "ev", "aud_ev", ev=ev))
    except Exception as x:  # noqa: BLE001
        se = {"error": repr(x)}
    arms = {}
    for arm in ARMS:
        try:
            arms[arm] = R.summary(R.run(WINDOW, "awake", f"aud_{arm}", clk=ck[arm]))
        except Exception as x:  # noqa: BLE001
            arms[arm] = {"error": repr(x)}
    feeds_share = aw["observed_slots"].get("snap:feeds", 0) / max(1, aw["slots"])
    if aw["slots"] < MIN_SLOTS or feeds_share < MIN_FEEDS_SHARE:
        res = {"verdict": "inconclusive", "data_failed": True, "slots": aw["slots"], "feeds_share": feeds_share}
    else:
        g = aw["grid"][0]
        res = {**verdict(g["truth_runs"], g["false"], aw["producer_weeks"]), "data_failed": False, "slots": aw["slots"], "feeds_share": feeds_share}
    res.update({"false_ln": sl["false"], "false_ev": se.get("false"), "aw": sa, "ln": sl, "ev": se, "arms": arms,
                "asleep_intervals_in_window": [[a, b] for a, b in ck["main"].ivs if b > WINDOW[0] and a < WINDOW[1]]})
    C.save("aud_looph_awake_f_verdict.json", res)
    return res


if __name__ == "__main__":
    print({k: v for k, v in read().items() if k not in ("aw", "ln", "ev", "arms", "asleep_intervals_in_window")})
