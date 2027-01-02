"""AUD-LOOPH-HYB-F read (forward audit: LOOPH's frozen detector with the hybrid loop-health clock, 2027-01-04 .. 2027-03-31;
read on or after 2027-04-07).

    $G .venv/Scripts/python.exe -m ai_trader.research.loophyb.audit

Runs looph.replay.main (7b3a4ec) on AUD-LOOPH-F's window with cfgs=[looph.detector.FROZEN] through loophyb.hybrid.swapped:
the awake clock (loopaw.awake rule main) built from every desk slot with as_of before the window end, the event-log exempt set
of loopw.wake rule 'kg1' from the merged events (one live System-log query, read only, saved to data/research/loophyb/evlog;
loopw's and loophyb's evlog snapshots), fast / slow cut at 3,600 s as frozen in loophyb.hybrid. Then verdict() (AUD-LOOPH-F's
base rule, looph.audit.verdict). Reported beside on the same slots, no weight: F_ln (AUD-LOOPH-F's computation), F_ev
(AUD-LOOPH-EV-F's wake source), F_aw (AUD-LOOPH-AWAKE-F's clock), the kg1 wall arm and the hybrid arms evmain / noxinf /
loopcad. Refuses before READ_FROM. Read only (research/desk, logs/, the System event log); outputs data/research/loophyb/.
"""

from __future__ import annotations

from datetime import datetime, timezone

from ai_trader.research.looph import audit as LA
from ai_trader.research.loopaw import awake as A

from . import common as C
from . import hybrid as H
from . import replay as R

UTC = timezone.utc
WINDOW = LA.WINDOW                      # [2027-01-04, 2027-04-01) UTC, as AUD-LOOPH-F
READ_FROM = LA.READ_FROM                # 2027-04-07 00:00 UTC
MIN_SLOTS = LA.MIN_SLOTS
MIN_FEEDS_SHARE = LA.MIN_FEEDS_SHARE
BESIDE = ("ln", "ev", "awake", "kg1")


def verdict(truth_runs: list[dict], false_hyb: int, producer_weeks: float) -> dict:
    """Registered rule: AUD-LOOPH-F's (looph.audit.verdict) on the hybrid run."""
    return LA.verdict(truth_runs, false_hyb, producer_weeks)


def read(now: datetime | None = None) -> dict:
    now = now or datetime.now(UTC)
    if now < READ_FROM:
        raise RuntimeError(f"AUD-LOOPH-HYB-F refuses before {READ_FROM.isoformat()}")
    ev = H.events(live=True, save_snapshot=True, now=now)
    cov_ok = H.coverage_ok(ev, WINDOW[0])
    clk = A.Clock(A.asleep_intervals(R.check_times(WINDOW[1]), "main"))
    try:
        hy = R.run(WINDOW, "hyb", "aud_hyb", clk=clk, ev=ev)
    except IndexError:                  # no slot in the window
        res = {"verdict": "inconclusive", "data_failed": True, "slots": 0, "event_coverage_ok": cov_ok}
        C.save("aud_looph_hyb_f_verdict.json", res)
        return res
    sh = R.summary(hy)
    beside, arms = {}, {}
    for mode in BESIDE:
        try:
            beside[mode] = R.summary(R.run(WINDOW, mode, f"aud_{mode}", clk=clk, ev=ev))
        except Exception as x:  # noqa: BLE001
            beside[mode] = {"error": repr(x)}
    for a, kw in R.ARMS.items():
        try:
            arms[a] = R.summary(R.run(WINDOW, "hyb", f"aud_{a}", clk=clk, ev=ev, **kw))
        except Exception as x:  # noqa: BLE001
            arms[a] = {"error": repr(x)}
    feeds_share = hy["observed_slots"].get("snap:feeds", 0) / max(1, hy["slots"])
    if hy["slots"] < MIN_SLOTS or feeds_share < MIN_FEEDS_SHARE or not cov_ok:
        res = {"verdict": "inconclusive", "data_failed": True, "slots": hy["slots"], "feeds_share": feeds_share, "event_coverage_ok": cov_ok}
    else:
        g = hy["grid"][0]
        res = {**verdict(g["truth_runs"], g["false"], hy["producer_weeks"]), "data_failed": False, "slots": hy["slots"],
               "feeds_share": feeds_share, "event_coverage_ok": True}
    res.update({f"false_{k}": v.get("false") for k, v in beside.items()})
    from ai_trader.research.loopw import wake as W

    res.update({"events": W.coverage(ev), "hyb": sh, "beside": beside,
                "arms": arms, "asleep_intervals_in_window": [[a, b] for a, b in clk.ivs if b > WINDOW[0] and a < WINDOW[1]]})
    C.save("aud_looph_hyb_f_verdict.json", res)
    return res


if __name__ == "__main__":
    print({k: v for k, v in read().items() if k not in ("hyb", "beside", "arms", "asleep_intervals_in_window")})
