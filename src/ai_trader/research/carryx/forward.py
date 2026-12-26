"""CARRYX forward PAPER stream of the H-CARRYX-11 sleeve (H-CARRYX-11F, research/hypotheses_pending/CARRYX_r3.yaml).

Spot-hedged funding carry, leverage 1, 23 slots (one per CARRY-F name), persistent banded gate (carryx.hedge.gate_persistent),
CARRY-F costs. No orders, no keys, no network: it reads the public-data cache that the CARRY-F runner (carry_fwd, hourly at
hh:07) keeps in data/research/carry/forward/raw/ and never writes there. Idempotent; the simulator re-runs from FORWARD_FROM
on closed bars and settled funding, so earlier rows reproduce.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name carryx_fwd -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.carryx.forward run        # daily (desk_start.sh carryx_fwd)
    ... -m ai_trader.research.carryx.forward status
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.carry import data as D
from ai_trader.research.carry import forward as CF
from ai_trader.research.carry import models as M
from ai_trader.research.carry import sim as SIM
from ai_trader.research.carryx import hedge as HG

FORWARD_FROM = datetime(2026, 12, 27, tzinfo=UTC)
NEED_DAYS = 180
CRIT = "daily mean net return on capital of the H-CARRYX-11 sleeve > 0 (one-sided NW lag 5, 180 forward days)"
OUT = D.ROOT / "data" / "research" / "carryx" / "forward"


def run(as_of: datetime | None = None) -> dict:
    as_of = (as_of or datetime.now(UTC)).astimezone(UTC)
    model = CF.load_model()
    syms = [s for s in model["universe"] if s not in D.FORBIDDEN]
    end_ms = int(as_of.timestamp() * 1000) // D.H_MS * D.H_MS
    from_ms = int(FORWARD_FROM.timestamp() * 1000)
    P = CF.panel(syms, end_ms)
    ser = M.series(P)
    L = SIM.liquidity(P)
    cfg = SIM.Config(slots=23, lev=1.0)
    crt = SIM.round_trip(P, L, ser, cfg)
    gate = HG.gate_persistent(ser, crt)
    trace: list[dict] = []
    res = SIM.simulate(P, ser, gate, cfg, L, t_from=from_ms, t_to=end_ms, trace=trace) if end_ms > from_ms else None
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in trace), encoding="utf-8", newline="\n")
    days = pl.DataFrame()
    if res is not None and len(res.days):
        full = res.days >= from_ms // D.DAY_MS
        days = pl.DataFrame({"day": res.days[full], "net": res.net[full], "funding": res.funding[full], "price": res.price[full],
                             "costs": res.costs[full], "rebal": res.rebal[full], "liq": res.liq[full], "n_held": res.n_held[full]})
        days.write_parquet(OUT / "daily.parquet")
    x = days["net"].to_numpy() if days.height else np.zeros(0)
    s = CF._nw(x)
    from scipy import stats as SS

    st = {"as_of": as_of.isoformat(), "version": "carryx.forward.v1", "paper_only": True,
          "tests": [{"hypothesis": "H-CARRYX-11F", "registered": "2026-12-26", "forward_from": FORWARD_FROM.isoformat(), "need": NEED_DAYS,
                     "unit": "forward days", "criterion": CRIT, "n": int(len(x)), "est": s["mean"], "t": s["t"], "se": s["se"],
                     "p_one_sided": float(SS.norm.sf(s["t"])) if s["t"] is not None else None,
                     "ann_ret": float(np.mean(x) * 365) if len(x) else None,
                     "funding_ann": float(days["funding"].mean() * 365) if days.height else None,
                     "costs_ann": float(-(days["costs"] + days["rebal"] + days["liq"]).mean() * 365) if days.height else None,
                     "mean_names": float(days["n_held"].mean()) if days.height else None,
                     "held_now": sorted((res.info.get("open_at_end") or {}).keys()) if res is not None else [],
                     "entries": int(res.info["entries"]) if res is not None else 0, "liquidations": int(res.info["liquidations"]) if res is not None else 0,
                     "verdict": "pending", "status": "collecting" if len(x) < NEED_DAYS else "ready",
                     "source": "src/ai_trader/research/carryx/forward.py", "cell": "P30_band (hedge.gate_persistent, L 1, 23 slots)"}]}
    p = OUT / "status.json"
    p.write_text(json.dumps(st, indent=1, default=lambda o: None if isinstance(o, float) and not math.isfinite(o) else str(o)), encoding="utf-8", newline="\n")
    with (OUT / "status_history.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(st, default=str) + "\n")
    return st


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="carryx.forward")
    ap.add_argument("cmd", choices=["run", "status"])
    ap.add_argument("--as-of", default=None)
    a = ap.parse_args()
    if a.cmd == "run":
        print(json.dumps(run(datetime.fromisoformat(a.as_of) if a.as_of else None)["tests"], indent=1, default=str))
    else:
        p = OUT / "status.json"
        print(p.read_text(encoding="utf-8") if p.is_file() else "{}")
