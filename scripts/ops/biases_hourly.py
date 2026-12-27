"""Hourly bias loop (desk_start.sh `biases`, BIAS stage 2, 2026-12-07). One pass, each step isolated (a failing step is
logged and the next one still runs):

  1. ledger   research.biases.update(now)            -> data/research/biases/{state.json, history.jsonl}, research/live/BIASES.md
  2. srz      research.srz.runner.run(now)           -> data/research/srz/forward/ (emit, resolve with flow_1m, status)
  3. shadow   research.bias_shadow backfill + score  -> data/research/biases/shadow/ (sessions the hook missed; 24 h / stop R)
  4. wkd      research.wkd_forward.run(now), once a day (status older than 20 h) -> data/research/wkd/forward/
  5. view     BIASES.md + forward streams + the shadow graded gate summary

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 2 --name biases -- \
        .venv/Scripts/python.exe scripts/ops/biases_hourly.py

Research only: point in time, read-only on the lake, sessions and the paper book; no orders, no desk process, no limits.

Liveness (SRZ-PERF, 2026-12-27): every pass appends one line to data/research/biases/hourly_passes.jsonl (event "pass": origin,
duration, per-step seconds, missed origins since the previous pass) and prints `### pass duration ...`. A pass that finds the
lock held appends event "skipped" and prints `### WARN biases hourly SKIPPED ...`; a pass that finds hourly origins missing since
the previous pass (the loop waits for the next hh:05 after an overrun) prints `### WARN biases hourly GAP ...`; a pass longer than
OVERRUN_S prints `### WARN biases hourly OVERRUN ...`. Desk: `grep "### WARN" logs/biases_*.log`. Missed origins are never
emitted later (SRZ rows are emitted at their own origin only), so each one is a lost forward hour.
"""

from __future__ import annotations

import json
import math
import sys
import time
import traceback
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PASSES = ROOT / "data" / "research" / "biases" / "hourly_passes.jsonl"
OVERRUN_S = 50 * 60
WKD_EVERY = timedelta(hours=20)
FOCUS = ("R-PX-9", "R-PX-4", "R-GEO-2", "R-PX-2", "R-AVOID-1", "H-WKD-3", "H-SRZ-1", "H-SRZ-2", "H-SRZ-3", "H-SRZ-4")


TIMES: dict[str, float] = {}


def step(name: str, fn, log: list[str]):
    t = time.time()
    try:
        out = fn()
        print(f"[{name}] ok {time.time() - t:.1f}s", flush=True)
        return out
    except Exception as e:  # noqa: BLE001 - one step must not stop the others
        print(f"[{name}] FAILED {type(e).__name__}: {e}", flush=True)
        traceback.print_exc()
        log.append(f"{name}: {type(e).__name__}: {e}")
        return None
    finally:
        TIMES[name] = round(time.time() - t, 1)


def _passes(path: Path = PASSES) -> list[dict]:
    out = []
    if path.exists():
        for x in path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(x))
            except ValueError:
                continue
    return out


def _record(rec: dict, path: Path = PASSES) -> None:
    """Append one liveness line (never fails the pass)."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
    except OSError as e:
        print(f"### WARN biases hourly: could not append {path.name}: {e}", flush=True)


def missed_origins(origin: datetime, passes: list[dict]) -> list[str]:
    """Hourly origins strictly between the newest earlier pass origin and `origin` (no pass ran for them)."""
    prev = [datetime.fromisoformat(r["origin"]) for r in passes if r.get("event") == "pass" and r.get("origin")]
    prev = [t for t in prev if t < origin]
    if not prev:
        return []
    out, t = [], max(prev) + timedelta(hours=1)
    while t < origin:
        out.append(t.isoformat())
        t += timedelta(hours=1)
    return out


def health_md(rec: dict, passes: list[dict]) -> str:
    since = datetime.fromisoformat(rec["origin"]) - timedelta(hours=24)
    lost = sorted({o for r in [*passes, rec] if r.get("event") == "pass" for o in r.get("missed_origins") or []
                   if datetime.fromisoformat(o) >= since})
    sk = [r for r in passes if r.get("event") == "skipped" and datetime.fromisoformat(r["ts"]) >= since]
    durs = [r["duration_s"] for r in passes if r.get("event") == "pass" and r.get("duration_s") is not None
            and datetime.fromisoformat(r["origin"]) >= since]
    return (f"**Loop health** (data/research/biases/hourly_passes.jsonl): this pass started {rec['started'][:16]}, steps "
            f"{json.dumps(rec['steps'])}; last 24 h: {len(durs)} earlier passes, max duration {max(durs) if durs else '-'} s, "
            f"{len(sk)} skipped on the lock, missed SRZ origins {len(lost)}" + (f" ({', '.join(o[5:13] for o in lost)})" if lost else "") + ".")


def _fmt(x, f="+.3f") -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, f)


def extras_md(state: dict | None, srz: dict | None, wkd: dict | None, errs: list[str], health: str = "") -> str:
    from ai_trader.research import bias_shadow as BS

    L = ["", "## BIAS stage 2: forward streams and the shadow graded gate", "",
         f"_Hourly loop `scripts/ops/biases_hourly.py` (desk_start.sh `biases`), pass at {datetime.now(UTC):%Y-%m-%dT%H:%MZ}. "
         "Forward streams enter the ledger as forward items (weight 0.5 x min(1, n / need)) and reach linked rules with the link's sign "
         "(research/bias_links.yaml). The graded gate is SHADOW ONLY: the real gate, approvals and sizing are unchanged._", ""]
    if state:
        T = state["targets"]
        L += ["| id | kind | P(claim) | strength | mu +- sd | n_eff | forward items (n_eff) | flags |", "|---|---|---|---|---|---|---|---|"]
        for k in FOCUS:
            v = T.get(k)
            if not v:
                continue
            fl = " ".join(f for f, on in (("STALE", v["stale"]), ("DRIFT", v["drift"])) if on)
            L.append(f"| {k} | {v['kind']} | {v['p_claim']:.2f} | {v['strength']:.2f} {v['direction']} | {v['mu']:+.2f} +- {v['sd']:.2f} | {v['n_eff']:.1f} | "
                     f"{(v.get('by_source') or {}).get('forward', 0.0):.2f} | {fl} |")
        L.append("")
    L.append("**SRZ stream** (research.srz.runner; touch from lake 1h bars, hold / break from flow_1m, origins >= 2026-12-07):")
    if srz:
        L.append(f"origin {srz.get('origin', '-')[:16]}: emitted {srz.get('emitted')}, resolved {srz.get('resolved')}, scored rows {srz.get('scored_rows')}, "
                 f"errors {srz.get('n_errors')}")
        for h, t in (srz.get("tests") or {}).items():
            L.append(f"- {h}: {t['n_days']} days, {t['n_obs']} rows, est {_fmt(t['est'], '+.4f')}, t {_fmt(t['t'], '+.2f')}")
    else:
        L.append("- no pass this hour")
    L += ["", "**WKD stream** (research.wkd_forward; spec A entries from 2026-12-07, H-WKD-3 forward):"]
    if wkd:
        st = wkd.get("stat") or {}
        L.append(f"- as of {wkd['as_of'][:16]}: {st.get('n_trades', 0)} closed forward trades, {st.get('n_weekend', 0)} weekend entries, weekends "
                 f"{st.get('weekends') or '-'}; D {_fmt(st.get('D'))} R, t(D + 0.10) {_fmt(st.get('t'), '+.2f')}; descriptive {json.dumps(wkd.get('descriptive'))}")
    else:
        p = ROOT / "data" / "research" / "wkd" / "forward" / "status.json"
        L.append(f"- not run this pass (daily); last status {json.loads(p.read_text(encoding='utf-8'))['as_of'][:16] if p.exists() else 'none'}")
    L += ["", "**Shadow graded gate** (research.bias_shadow; `uv run python -m ai_trader.research.biases shadow-report`):", "```"]
    L += BS.report_lines()
    L += ["```"]
    if health:
        L += ["", health]
    if errs:
        L += ["", "Errors this pass: " + "; ".join(errs)]
    return "\n".join(L) + "\n"


def main() -> int:
    """One pass under data/research/biases/.hourly.lock: a duplicated loop (seen 2026-12-11 / 12-12) skips instead of racing."""
    from ai_trader.core.atomic import run_lock

    with run_lock(ROOT / "data" / "research" / "biases" / ".hourly.lock") as got:
        if not got:
            ts = datetime.now(UTC).replace(microsecond=0)
            origin = ts.replace(minute=0, second=0)
            print(f"### WARN biases hourly SKIPPED {ts.isoformat()}: another pass holds data/research/biases/.hourly.lock; "
                  f"SRZ origin {origin:%Y-%m-%dT%H:%MZ} will not be emitted", flush=True)
            _record({"event": "skipped", "ts": ts.isoformat(), "reason": "lock held", "srz_origin_lost": origin.isoformat()})
            return 0
        return _main()


def _main() -> int:
    from ai_trader.core.time import now
    from ai_trader.research import bias_shadow as BS
    from ai_trader.research import biases as B
    from ai_trader.research import wkd_forward as WF
    from ai_trader.research.srz import runner as SR

    t0 = now().replace(microsecond=0)
    print(f"### biases hourly {t0.isoformat()}", flush=True)
    origin = t0.astimezone(UTC).replace(minute=0, second=0)
    passes = _passes()
    missed = missed_origins(origin, passes)
    if missed:
        print(f"### WARN biases hourly GAP: no pass for {len(missed)} hourly origin(s) since the previous pass: "
              f"{', '.join(o[:16] for o in missed)} (SRZ rows for them are lost)", flush=True)
    errs: list[str] = []
    state = step("ledger", lambda: B.update(t0), errs)
    if state:
        T = state["targets"]
        print(f"[ledger] {state['n_targets']} targets, {state['n_items']} items, {state['n_scored_vetoes']} scored vetoes; drift "
              f"{sum(v['drift'] for v in T.values())}, stale {sum(v['stale'] for v in T.values())}; streams {state.get('streams')}", flush=True)
    srz = step("srz", lambda: SR.run(t0), errs)

    def shadow():
        done = BS.backfill(t0)
        sc = BS.score(t0)
        print(f"[shadow] backfilled {done}; scored {len(sc)}", flush=True)
        return sc

    step("shadow", shadow, errs)
    wp = ROOT / "data" / "research" / "wkd" / "forward" / "status.json"
    wkd = None
    due = not wp.exists() or datetime.fromisoformat(json.loads(wp.read_text(encoding="utf-8"))["as_of"]) + WKD_EVERY <= t0
    if due:
        wkd = step("wkd", lambda: WF.run(t0), errs)
    rec = {"event": "pass", "started": t0.isoformat(), "origin": origin.isoformat(), "missed_origins": missed, "steps": dict(TIMES)}
    if state:
        from ai_trader.core.atomic import atomic_write_text

        hl = health_md(rec, passes)
        step("view", lambda: atomic_write_text(ROOT / "research" / "live" / "BIASES.md",
                                               B.render_md(state) + extras_md(state, srz, wkd, errs, hl)), errs)
    end = datetime.now(UTC)
    dur = round((end - t0).total_seconds(), 1)
    rec.update({"ended": end.isoformat(timespec="seconds"), "duration_s": dur, "steps": dict(TIMES), "errors": len(errs),
                "srz_emitted": (srz or {}).get("emitted"), "srz_resolved": (srz or {}).get("resolved")})
    _record(rec)
    print(f"### pass duration {dur:.0f}s steps {json.dumps(TIMES)}", flush=True)
    if dur > OVERRUN_S:
        print(f"### WARN biases hourly OVERRUN: pass took {dur:.0f}s (> {OVERRUN_S}s); the next hourly origin may be missed", flush=True)
    print(f"### done {end.isoformat(timespec='seconds')} errors {len(errs)}", flush=True)
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
