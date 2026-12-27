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
WKD_EVERY = timedelta(hours=20)
FOCUS = ("R-PX-9", "R-PX-4", "R-GEO-2", "R-PX-2", "R-AVOID-1", "H-WKD-3", "H-SRZ-1", "H-SRZ-2", "H-SRZ-3", "H-SRZ-4")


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


def _fmt(x, f="+.3f") -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, f)


def extras_md(state: dict | None, srz: dict | None, wkd: dict | None, errs: list[str]) -> str:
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
    if errs:
        L += ["", "Errors this pass: " + "; ".join(errs)]
    return "\n".join(L) + "\n"


def main() -> int:
    """One pass under data/research/biases/.hourly.lock: a duplicated loop (seen 2026-12-11 / 12-12) skips instead of racing."""
    from ai_trader.core.atomic import run_lock

    with run_lock(ROOT / "data" / "research" / "biases" / ".hourly.lock") as got:
        if not got:
            print("### biases hourly: another pass holds data/research/biases/.hourly.lock; skipping", flush=True)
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
    if state:
        from ai_trader.core.atomic import atomic_write_text

        step("view", lambda: atomic_write_text(ROOT / "research" / "live" / "BIASES.md", B.render_md(state) + extras_md(state, srz, wkd, errs)),
             errs)
    print(f"### done {datetime.now(UTC).isoformat(timespec='seconds')} errors {len(errs)}", flush=True)
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
