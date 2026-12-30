"""AUD-KILLORD-L later read (registered with block KILLMON; frozen statistic in frozen.py, pinned below).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name killmon --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.killmon.later run [--allow-changed]
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.killmon.later record <registration commit>

Refuses before 2027-06-01 (KILLORD_READ) and when a pinned source changed (--allow-changed reads anyway and records every
changed pin as a deviation). Before 2028-01-10 (KILLORD_FINAL) a sleeve whose first 100 entered trades have not all closed
stops the run without a result (re-run later); from 2028-01-10 such a sleeve makes the read data-failed (run false,
inconclusive). One segment: clean_holdout (entries after FORWARD_START 2026-11-27 08:00 UTC)."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

from . import common as C
from . import frozen as F

PINS: dict[str, str] = {          # sha256 of the pinned sources at registration (frozen.pins())
    "trend_sleeves.stream": "6be03453b0d377b4f9297f0ff2b07c3c26a2d82b88b885dd2c5a1cbc73fd38ec",
    "trend_sleeves.walk": "1bd8710278d69fb5030249486f6a83cfbaf5548d11718c280dd4d159a4ff4c9f",
    "trend_sleeves.net_r": "ff70a928dcce8501335c89e95f7f0120d14a39697b930960416dbd2d9f0ebcc1",
    "trend_sleeves._costs": "9e597fcb2e65df4d01c57b089638c8a431bc8e5299323fadf32bbe479974ad2b",
    "trend_sleeves.symbol_signals": "a2864fcde388b528a5d7983e94d3f3ff9fee51f7dc34d9f514b6400ce0d03cd7",
    "trend_sleeves.signals_from_frame": "775604a6dc97787e5d27b3754fad537502bf0ed0aaaa8430ee54121856491536",
    "trend_sleeves.compute_signals": "74d06c6f859bef456a5229df4ca18933b2ea5ac7499b508d296046808c5e071f",
    "trend_sleeves.stop_sigma_4h": "d7b0d5997189c905dbeceec13d6e10ce9d9142af8ce797ad675637cdfc78c347",
    "trend_sleeves._path_from_bars": "466ac62ada206b5a1c770f5ebe6ba7e2929371fd3941589d7d3c39dd23bd8fba",
    "trend_sleeves.path_1h": "d759dada274a5132204193754b023d38c8b2a9f2b15af0d689b620a7b75aad66",
    "trend_sleeves.prefetch": "e16039190e2803127daf80d68646bfcbbf8d1fde50d3afe824e7ebeccac573dd",
    "trend_sleeves.lookback_bars": "85a1af6745d95910013ccc95e79e579d484e5dcfdedded7282c58480f82f62ce",
    "trend_sleeves.stop_k": "42e01056d4a54e7bf5ce2b654d9724d45b434c8c599a7cf44b79868f1113f5e0",
    "killmon.cohorts": "225da951de043b716588d13be7e77d731f69ba59e56f7e788348dc7d418997a4",
    "killmon.gap_tests": "5a4731c519322eb3a4f857417005dc9da918081f1951abd282293ece4e210d70",
    "killmon.verdict": "d4218c7b1185ba57dac1c8ebc3a49b2c8c4d8262b635c7404ef811351627c8b9",
    "constants": "17e5c249df171d89812fa7f05d1074fe67349fde4ee65f128f2b85beffd4d228",
}


def _gate(now: datetime, allow_changed: bool) -> dict:
    if now < C.KILLORD_READ:
        raise SystemExit(f"{C.KILLORD_ID} is read on or after {C.KILLORD_READ.date()}; now {now.isoformat()}")
    got = F.pins()
    changed = {k: [v, got.get(k)] for k, v in PINS.items() if got.get(k) != v}
    changed.update({k: [None, v] for k, v in got.items() if k not in PINS})
    if changed and not allow_changed:
        raise SystemExit(f"{C.KILLORD_ID}: pinned sources changed since registration: {sorted(changed)} (use --allow-changed to read and record them)")
    return {"changed_pins": changed}


def run(now: datetime, allow_changed: bool = False, stream_fn=None) -> dict:
    """stream_fn(as_of) defaults to trend_sleeves.stream (no peg checker). Tests pass a synthetic stream."""
    g = _gate(now, allow_changed)
    if stream_fn is None:
        from ai_trader.agent import trend_sleeves as TS

        stream_fn = TS.stream
    st = stream_fn(now)
    rows = {s: F.cohorts(st[s]["closed"], st[s]["open"]) for s in C.KILLORD_SLEEVES}
    out = {"id": C.KILLORD_ID, "segment": "clean_holdout", "as_of": now.isoformat(), **g,
           "sleeves": {s: {k: v for k, v in r.items() if k not in ("R_A", "R_B", "day_A", "day_B")} for s, r in rows.items()},
           "errors": {s: st[s].get("errors", {}) for s in C.KILLORD_SLEEVES}}
    not_ready = [s for s, r in rows.items() if not r["ready"]]
    if not_ready and now < C.KILLORD_FINAL:
        C.save("later_killord_notready.json", out)
        raise SystemExit(f"{C.KILLORD_ID}: not ready ({not_ready}: first {C.KILLORD_N} entered not all closed); re-run later")
    if not_ready:
        out.update(verdict="inconclusive", run=False, reason=f"data-failed: {not_ready} not closed by {C.KILLORD_FINAL.date()}")
    else:
        t = F.gap_tests([rows[s] for s in C.KILLORD_SLEEVES])
        out.update(test=t, verdict=F.verdict(t), run=True)
    C.save("later_killord.json", out)
    return out


def record(reg_commit: str) -> dict:
    from ai_trader.research import hypotheses as H

    res = C.load("later_killord.json")
    metrics = {"registered": reg_commit, "family": "DESKAUD", "programme": C.PROGRAMME, "tier3a": False, "run": res.get("run"),
               "as_of": res["as_of"], "changed_pins": res.get("changed_pins"), "sleeves": res["sleeves"], "test": res.get("test")}
    note = f"KILLMON {C.KILLORD_ID}: pooled gap {res.get('test', {}).get('gap_pooled')}; verdict {res['verdict']}"
    return H.record(C.KILLORD_ID, "clean_holdout", res["verdict"], C.jsonable(metrics), note=note, data="data/research/killmon/later_killord.json")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        r = run(datetime.now(UTC), allow_changed="--allow-changed" in sys.argv[2:])
        print(json.dumps(C.jsonable({k: r.get(k) for k in ("id", "verdict", "run", "test", "changed_pins")}), indent=1)[:3000])
    elif sys.argv[1] == "record":
        print(json.dumps(record(sys.argv[2])["note"]))
