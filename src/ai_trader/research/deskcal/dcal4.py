"""H-DCAL-4: the bias ledger's P(claim) is calibrated: at monthly origins 2027-01-01 .. 2027-06-01, P(claim) forecasts the
sign of each rule's NEW evidence over the next 30 days with a lower Brier score than the rule's grade prior (block DESKCAL).

Feed (writer): scripts/ops/biases_hourly.py -> ai_trader.research.biases.update (desk loop `biases`, hourly at hh:05):
  data/research/biases/history.jsonl   one row per pass: {as_of, version 'biases.v1', t: {target: [mu, p_claim, n_eff]}}
  data/research/biases/vetoes.parquet  scored blocked candidates (from the decision sessions, data/sessions/*)
New evidence comes from the same sources the ledger reads (research/hypotheses_results.jsonl and the decision sessions).

Definitions (frozen):
  origin t      2027-01-01, 02-01, 03-01, 04-01, 05-01, 06-01 at 00:00 UTC; window (t, t + 30 d].
  P(claim)      p_claim of the rule in the newest history row with as_of <= t and version biases.v1.
  grade prior   P0 = Phi(z0), z0 the rule's prior pseudo-test from its grade at t (biases.build_targets(biases.rules_at(t)):
                A 2.5, B 1.5, C 0.75, retired 0).
  universe      rules (not tracked hypotheses) live at t (rules_at(t)) with a P(claim) at t.
  new evidence  (a) result items: biases.result_items(all results rows, targets at t, links, as_of t + 30 d, orientation
                overrides) with item ts in (t, t + 30 d], summed as w x z (the ledger's segment weight, no forgetting);
                (b) outcome item: candidates the rule blocked with t0 in (t, t + 30 d - 24 h] (biases.veto_events at
                t + 30 d, scored by biases.score_vetoes on 1h bars read at t + 30 d), z of biases.outcome_track on those
                candidates only (the ledger's one-test z, weight 1).
                y = 1 if the net z (a + b) > 0, else 0; a rule-window with no new item is dropped.
Test: d = (P0 - y)^2 - (P - y)^2 per rule-window; mean d > 0 (H1); rule-clustered bootstrap (10,000 resamples of rules,
seed 20261229), null-centred one-sided p. Read once on or after 2027-07-02; fewer than 20 rule-windows -> inconclusive
(flag underpowered). The read refuses if a pinned research.biases function or parameter set changed (the audited object
changed: the read ends and a new id is needed).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.deskcal.dcal4 status
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.deskcal.dcal4 read      # refuses until due
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np

from ai_trader.research.deskcal import common as C

HID = "H-DCAL-4"
ORIGINS = tuple(datetime(2027, m, 1, tzinfo=UTC) for m in range(1, 7))
WINDOW = timedelta(days=30)
LEDGER_VERSION = "biases.v1"
MIN_WINDOWS = 20
B_BOOT = 10_000
SEED = 20261229
PINS: dict[str, str] = {      # pinned at registration (pins_now())
    "biases.rules_at": "4483c489b6e2711b", "biases.build_targets": "05b3f4e20e49c429", "biases.result_items": "aec49333e915dc88",
    "biases.orientations": "b57daf36f2c8e1de", "biases.row_z": "49db8aa48365e45e", "biases.veto_events": "fbaf805be187b43d",
    "biases.score_vetoes": "2d5fc35c41ba94c9", "biases.score_event": "4cd873279a9514fb", "biases.outcome_track": "20a9a7ea25bd00a3",
    "biases.lake_reader": "12414a3dc7ce95ba", "biases.posterior": "dbd70438d2091730", "biases.strength": "faac680e0fca5572",
    "biases.VERSION": "biases.v1", "biases._params": "8613e6b4b433393e"}


def pins_now() -> dict[str, str]:
    from ai_trader.research import biases as b

    out = {f"biases.{f}": C.src_hash(getattr(b, f)) for f in ("rules_at", "build_targets", "result_items", "orientations", "row_z",
                                                               "veto_events", "score_vetoes", "score_event", "outcome_track",
                                                               "lake_reader", "posterior", "strength")}
    out["biases.VERSION"] = b.VERSION
    out["biases._params"] = hashlib.sha256(json.dumps(b._params(), sort_keys=True, default=str).encode()).hexdigest()[:16]
    return out


def history_path(root: Path | None = None) -> Path:
    return (root or C.ROOT) / "data" / "research" / "biases" / "history.jsonl"


def history_rows(path: Path) -> list[dict]:
    rows = []
    if not path.is_file():
        return rows
    for x in path.read_text(encoding="utf-8").splitlines():
        if not x.strip():
            continue
        try:
            r = json.loads(x)
        except json.JSONDecodeError:
            continue
        if isinstance(r, dict) and isinstance(r.get("as_of"), str):
            rows.append(r)
    return rows


def row_at(rows: list[dict], t: datetime) -> dict | None:
    best = None
    for r in rows:
        if r.get("version") != LEDGER_VERSION:
            continue
        a = C.utc(r["as_of"])
        if a <= t and (best is None or a > C.utc(best["as_of"])):
            best = r
    return best


def status(path: Path | None = None, today: date | None = None) -> dict:
    """Counts only: origins passed, windows closed, and whether a ledger row exists at each origin (no P(claim) is read)."""
    today = C.today_utc(today)
    rows = history_rows(path or history_path())
    now = datetime(today.year, today.month, today.day, tzinfo=UTC)
    return {"id": HID, "origins_passed": sum(t <= now for t in ORIGINS), "windows_closed": sum(t + WINDOW <= now for t in ORIGINS),
            "ledger_row_at_origin": {t.date().isoformat(): row_at(rows, t) is not None for t in ORIGINS if t <= now},
            "read_date": str(C.READ_DATE[HID])}


def phi(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def window_targets(t: datetime):
    """Rules live at t and their grade-prior z0 (biases.build_targets on rules_at(t); hypotheses not tracked here)."""
    from ai_trader.research import biases as b
    from ai_trader.research.hypotheses import registry

    tg = b.build_targets(b.rules_at(t), registry(), [])
    return {k: v for k, v in tg.items() if v.kind != "hypothesis"}


def new_evidence(t: datetime, targets: dict, results_rows: list[dict], sessions_dir: Path, reader=None) -> dict[str, dict]:
    """Per rule: {"z_results", "n_results", "z_outcome", "n_outcome", "net"} over (t, t + 30 d]."""
    from ai_trader.research import biases as b

    t1 = t + WINDOW
    items = b.result_items(results_rows, targets, b.load_links(), t1, b.load_orient())
    out: dict[str, dict] = {}
    for it in items:
        if it.target in targets and t < it.ts <= t1:
            o = out.setdefault(it.target, {"z_results": 0.0, "n_results": 0, "z_outcome": 0.0, "n_outcome": 0})
            o["z_results"] += it.w * it.z
            o["n_results"] += 1
    ev = [e for e in b.veto_events(sessions_dir, t1) if t < e["t0"] <= t1 - timedelta(hours=b.VETO_H_HOURS)]
    scored = b.score_vetoes(ev, t1, reader or b.lake_reader(t1))
    for rid in sorted({r for x in scored for r in x["rules"]}):
        if rid not in targets:
            continue
        tr = b.outcome_track(scored, targets[rid], t1)
        if tr:
            o = out.setdefault(rid, {"z_results": 0.0, "n_results": 0, "z_outcome": 0.0, "n_outcome": 0})
            o["z_outcome"] = float(tr["z"])
            o["n_outcome"] = int(tr["n_events"])
    for o in out.values():
        o["net"] = o["z_results"] + o["z_outcome"]
    return out


def brier_test(recs: list[dict], seed: int = SEED, B: int = B_BOOT) -> dict:
    """Mean d = (P0 - y)^2 - (P - y)^2 with a rule-clustered, null-centred bootstrap (one-sided p for > 0 and < 0)."""
    if not recs:
        return {"n": 0, "mean_d": float("nan"), "p_gt": float("nan"), "p_lt": float("nan")}
    d = np.array([(r["p0"] - r["y"]) ** 2 - (r["p"] - r["y"]) ** 2 for r in recs])
    rules = np.array([r["rule"] for r in recs])
    uniq = np.unique(rules)
    idx = {u: np.where(rules == u)[0] for u in uniq}
    m = float(d.mean())
    rng = np.random.default_rng(seed)
    draws = np.empty(B)
    for i in range(B):
        ii = np.concatenate([idx[u] for u in rng.choice(uniq, size=len(uniq), replace=True)])
        draws[i] = d[ii].mean()
    cen = draws - m
    b1 = float(np.mean([(r["p"] - r["y"]) ** 2 for r in recs]))
    b0 = float(np.mean([(r["p0"] - r["y"]) ** 2 for r in recs]))
    return {"n": len(recs), "rules": len(uniq), "mean_d": m, "brier_pclaim": b1, "brier_prior": b0,
            "brier_skill": float(1 - b1 / b0) if b0 > 0 else float("nan"),
            "p_gt": float((1 + np.sum(cen >= m)) / (B + 1)), "p_lt": float((1 + np.sum(cen <= m)) / (B + 1)),
            "ci90": [float(np.percentile(draws, 5)), float(np.percentile(draws, 95))]}


def read(today: date | None = None, path: Path | None = None, sessions_dir: Path | None = None, record: bool = False) -> dict:
    today = C.today_utc(today)
    C.date_gate(HID, today)
    C.check_pins(HID, pins_now(), PINS)
    from ai_trader.research.hypotheses import results

    rows = history_rows(path or history_path())
    res_rows = results()
    sdir = sessions_dir or C.ROOT / "data" / "sessions"
    recs, per_origin = [], {}
    for t in ORIGINS:
        hr = row_at(rows, t)
        if hr is None:
            per_origin[t.date().isoformat()] = {"ledger_row": None}
            continue
        tg = window_targets(t)
        ev = new_evidence(t, tg, res_rows, sdir)
        n0 = len(recs)
        for rid, tgt in sorted(tg.items()):
            if rid not in hr["t"] or rid not in ev:
                continue
            recs.append({"origin": t.date().isoformat(), "rule": rid, "p": float(hr["t"][rid][1]), "p0": phi(float(tgt.z0)),
                         "y": int(ev[rid]["net"] > 0), **ev[rid]})
        per_origin[t.date().isoformat()] = {"ledger_row": hr["as_of"], "rule_windows": len(recs) - n0}
    bt = brier_test(recs)
    if bt["n"] < MIN_WINDOWS:
        verdict, flag = "inconclusive", "underpowered"
    else:
        verdict, flag = C.seg_verdict(bt["mean_d"], bt["p_gt"], bt["p_lt"], +1), None
    out = {"id": HID, "verdict": verdict, "flag": flag, "test": bt, "per_origin": per_origin, "info": C.ledger_n("DESKCAL")}
    C.write_json("dcal4_read.json", {**out, "records": recs})
    if record:
        from ai_trader.research.hypotheses import record as rec

        rec(HID, "clean_holdout", verdict,
            {"mean_d": bt["mean_d"], "brier_pclaim": bt.get("brier_pclaim"), "brier_prior": bt.get("brier_prior"), "n": bt["n"],
             "rules": bt.get("rules"), "p_gt": bt["p_gt"], "p_lt": bt["p_lt"], "flag": flag, "tier3a": False},
            note=f"{HID}: bias-ledger P(claim) vs grade prior, Brier on the sign of the next-30-day new evidence",
            data="data/research/deskcal/dcal4_read.json")
    return out


def main(argv: list[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else "status"
    if cmd == "status":
        print(json.dumps(status(), indent=1, default=str))
    elif cmd == "read":
        print(json.dumps(C.jsonable(read(record="--record" in argv)), indent=1, default=str))
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
