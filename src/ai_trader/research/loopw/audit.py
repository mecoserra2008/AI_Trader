"""AUD-LOOPH-EV-F read (forward audit: LOOPH's frozen detector with the event-log wake source, 2027-01-04 .. 2027-03-31;
read on or after 2027-04-07).

    $G .venv/Scripts/python.exe -m ai_trader.research.loopw.audit

Runs looph.replay.main (7b3a4ec) on AUD-LOOPH-F's window with cfgs=[looph.detector.FROZEN] twice on the same slots:
  EV  with detector.exempt_indices swapped in memory for loopw.wake's registered rule ('main'), and
  LN  unchanged (the live_nn proxy: AUD-LOOPH-F's own computation),
then applies verdict(). Arms (no weight): the wake rules 'kg1', 'any', 'union', 'standby'. Refuses before READ_FROM.
Read only (research/desk, logs/, the System event log and data/research/loopw/evlog snapshots); outputs data/research/loopw/.
"""

from __future__ import annotations

from datetime import datetime, timezone

from ai_trader.research.looph import audit as LA
from ai_trader.research.looph import detector as LD

from . import common as C
from . import replay as R
from . import wake as W

UTC = timezone.utc
WINDOW = LA.WINDOW                      # [2027-01-04, 2027-04-01) UTC, as AUD-LOOPH-F
READ_FROM = LA.READ_FROM                # 2027-04-07 00:00 UTC
MIN_SLOTS = LA.MIN_SLOTS
MIN_FEEDS_SHARE = LA.MIN_FEEDS_SHARE
LONG_RUN = LA.LONG_RUN
ARMS = ("kg1", "any", "union", "standby")


def verdict(truth_runs: list[dict], false_ev: int, false_ln: int, producer_weeks: float) -> dict:
    """Registered rule. truth_runs of the EV run [{slots, latency}]; false episodes EV and LN on the same slots."""
    base = LA.verdict(truth_runs, false_ev, producer_weeks)
    supp = base["recall_clause"] == "pass" and base["rate_hi90"] <= 1.0 and false_ev < false_ln and base["missed_long_runs"] == 0
    contra = base["missed_long_runs"] > 0 or base["rate_lo90"] > 1.0 or false_ev > false_ln
    v = "contradicts" if contra else ("supports" if supp else "inconclusive")
    return {**base, "verdict": v, "false_ev": false_ev, "false_ln": false_ln, "fewer_than_ln": false_ev < false_ln}


def coverage_ok(ev: list[dict], start=WINDOW[0]) -> bool:
    """The merged events (live query + snapshots) must reach back to the window start and include Kernel-Power events."""
    if not ev:
        return False
    first = C.utc(ev[0]["t"])
    return first is not None and first <= start and any(e["k"] in ("kp506", "kp507", "pt1") for e in ev)


def read(now: datetime | None = None) -> dict:
    now = now or datetime.now(UTC)
    if now < READ_FROM:
        raise RuntimeError(f"AUD-LOOPH-EV-F refuses before {READ_FROM.isoformat()}")
    ev = W.events(live=True, snapshots=True)
    cov = W.coverage(ev)
    fz = [LD.FROZEN]
    try:
        e = R.run(WINDOW, "main", ev, fz, "aud_ev")
        n = R.run(WINDOW, "live_nn", ev, fz, "aud_ln")
    except IndexError:                  # no slot in the window
        res = {"verdict": "inconclusive", "data_failed": True, "slots": 0, "events": cov}
        C.save("aud_looph_ev_f_verdict.json", res)
        return res
    feeds_share = e["observed_slots"].get("snap:feeds", 0) / max(1, e["slots"])
    se, sn = R.summary(e), R.summary(n)
    arms = {}
    for rule in ARMS:
        try:
            arms[rule] = R.summary(R.run(WINDOW, rule, ev, fz, f"aud_{rule}"))
        except Exception as x:  # noqa: BLE001
            arms[rule] = {"error": repr(x)}
    if e["slots"] < MIN_SLOTS or feeds_share < MIN_FEEDS_SHARE or not coverage_ok(ev):
        res = {"verdict": "inconclusive", "data_failed": True, "slots": e["slots"], "feeds_share": feeds_share, "event_coverage_ok": coverage_ok(ev)}
    else:
        g = R.frozen_row(e)
        res = {**verdict(g["truth_runs"], se["false"], sn["false"], e["producer_weeks"]), "data_failed": False, "slots": e["slots"],
               "feeds_share": feeds_share, "event_coverage_ok": True}
    res.update({"events": cov, "ev": se, "ln": sn, "arms": arms})
    C.save("aud_looph_ev_f_verdict.json", res)
    return res


if __name__ == "__main__":
    print({k: v for k, v in read().items() if k not in ("ev", "ln", "arms")})
