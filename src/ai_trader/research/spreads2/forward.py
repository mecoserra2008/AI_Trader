"""SPREADS2 forward shadow (H-S2-6): the frozen static-mean replication book, scored daily from the PAIRS public klines.

    python -m ai_trader.research.spreads2.forward freeze   (once, before 2026-12-09 00:00 UTC)
    python -m ai_trader.research.spreads2.forward run      -> forward/status.json + status_history.jsonl (bias-ledger format)

No orders, no fetches: it reads data/research/pairs/raw (refreshed by the daily PAIRS loop at 21:20 UTC).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from ai_trader.research.pairs.study import nw_mean
from ai_trader.research.spreads2 import core as C

SCHEMA = "spreads2.forward.v1"
FWD = pd.Timestamp("2026-12-09", tz="UTC")
NEED = 20
PAIRS = ("PAXG_USDC", "BTC_CAL", "NVDL_NVDA", "CONL_COIN")
LEVEL = "MT"
FDIR = C.OUT / "forward"
CRIT = "mean daily net bp (MT) > 0"


def freeze() -> dict:
    out = {"frozen_at": pd.Timestamp.now(tz="UTC").isoformat(), "fwd_start": FWD.isoformat(), "level": LEVEL, "pairs": {}}
    for pid in PAIRS:
        ps = C.BY_ID[pid]
        p = C.build(ps, end=str(FWD.date()))
        sig = C.robust_sigma(p.d)
        ok = np.isfinite(p.d)
        mean = float(np.mean(p.d[ok]))
        e = p.d - mean
        cells = [(z, T) for z in C.Z for T in C.FAMILY[ps.family]["stops"]]
        ca, cb = p.costs["levels"][LEVEL]
        days = np.unique(p.day[ok])
        srs = [C.sharpe(C.net(C.run_rule(p, e, sig, z, T, 0, len(e)), ca, cb)[days]) for z, T in cells]
        b = int(np.argmax(srs))
        out["pairs"][pid] = {"mean": mean, "z": cells[b][0], "T": cells[b][1], "full_sharpe": srs[b], "levels": p.costs["levels"],
                             "hist_start": str(p.idx[0]), "hist_end": str(p.idx[-1])}
    FDIR.mkdir(parents=True, exist_ok=True)
    (FDIR / "freeze.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def _pair_daily(pid: str, fz: dict, as_of: pd.Timestamp) -> pd.DataFrame:
    ps, f = C.BY_ID[pid], fz["pairs"][pid]
    p = C.build(ps, end=str(as_of.normalize().date()))  # complete UTC days only
    sig = C.robust_sigma(p.d)
    lo = int(np.searchsorted(p.idx, FWD))
    if lo >= len(p.idx) - 3:
        return pd.DataFrame()
    r = C.run_rule(p, p.d - f["mean"], sig, f["z"], int(f["T"]), lo, len(p.idx))
    days = np.unique(p.day[lo:])
    idx = [p.idx[0].normalize() + pd.Timedelta(days=int(d)) for d in days]
    return pd.DataFrame({lv: C.net(r, *f["levels"][lv])[days] for lv in ("TT", "MT", "MM")}, index=idx).assign(trades=r["n"])


def _row(h: str, x: np.ndarray, extra: dict) -> dict:
    s = nw_mean(x, lag=2)
    n = int(s.get("n", 0))
    t = {"hypothesis": h, "criterion": CRIT, "n": n, "need": NEED, "est": s.get("mean"), "se": s.get("se"), "t": s.get("t"),
         "p_one_sided": s.get("p_one_sided"), **extra}
    done = n >= NEED
    t["status"] = "complete" if done else "collecting"
    if done and t["est"] is not None and t["p_one_sided"] is not None:
        t["verdict"] = "supports" if t["est"] > 0 and t["p_one_sided"] < 0.05 else ("contradicts" if t["est"] <= 0 else "inconclusive")
    else:
        t["verdict"] = "pending"
    return t


def score(as_of: pd.Timestamp | None = None) -> dict:
    as_of = as_of or pd.Timestamp.now(tz="UTC")
    fz = json.loads((FDIR / "freeze.json").read_text(encoding="utf-8"))
    per = {}
    tests = []
    for pid in PAIRS:
        try:
            per[pid] = _pair_daily(pid, fz, as_of)
        except FileNotFoundError as e:
            tests.append({"hypothesis": f"X-S2-{pid}", "error": str(e)[:200], "n": 0})
    frames = [d for d in per.values() if len(d)]
    if frames:
        pooled = pd.concat({k: d for k, d in per.items() if len(d)}, axis=1)
        for lv in ("MT", "TT", "MM"):
            x = pooled.xs(lv, axis=1, level=1).mean(1).to_numpy()
            tests.append(_row("H-S2-6" if lv == LEVEL else f"X-S2-pooled-{lv}", x, {"level": lv}))
        for pid, d in per.items():
            if len(d):
                tests.append(_row(f"X-S2-{pid}", d[LEVEL].to_numpy(), {"level": LEVEL, "trades": int(d.trades.iloc[0])}))
    else:
        tests.append(_row("H-S2-6", np.array([]), {"level": LEVEL}))
    for t in tests:
        t["as_of"] = as_of.isoformat()
        t["source"] = "src/ai_trader/research/spreads2/forward.py"
    return {"schema": SCHEMA, "as_of": as_of.isoformat(), "tests": json.loads(json.dumps(tests, default=float))}


def run() -> dict:
    FDIR.mkdir(parents=True, exist_ok=True)
    st = score()
    (FDIR / "status.json").write_text(json.dumps(st, indent=1), encoding="utf-8")
    with (FDIR / "status_history.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"as_of": st["as_of"], "tests": [t for t in st["tests"] if t["hypothesis"].startswith("H-")]}) + "\n")
    return st


if __name__ == "__main__":
    if sys.argv[1:2] == ["freeze"]:
        print(json.dumps(freeze(), indent=1))
    elif sys.argv[1:2] == ["run"]:
        print(json.dumps(run()["tests"], indent=1))
