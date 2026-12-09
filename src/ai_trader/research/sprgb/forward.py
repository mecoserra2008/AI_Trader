"""SPRGB forward shadow (H-SG-5): SOXL_SOXX (EWMA anchor, GARCH width) and IBIT_BTC (expanding mean, rolling sd), hourly.

    python -m ai_trader.research.sprgb.forward freeze   (once, before 2026-12-10 00:00 UTC)
    python -m ai_trader.research.sprgb.forward run      -> forward/status.json + status_history.jsonl (bias-ledger format)

No orders, no fetches: it reads data/research/pairs/raw (refreshed by the daily PAIRS loop at 21:20 UTC). Signals are
recomputed point in time over the whole history each run (anchors lagged, GARCH refit on expanding windows), and only
days on or after FWD are scored.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from ai_trader.research.pairs.study import nw_mean
from ai_trader.research.spreads2 import core as S2
from ai_trader.research.sprgb import core as C
from ai_trader.research.sprgb.study import OUT

SCHEMA = "sprgb.forward.v1"
FWD = pd.Timestamp("2026-12-10", tz="UTC")
NEED = 20
BOOK = {"SOXL_SOXX": "CG", "IBIT_BTC": "UR"}
LEVEL = "MT"
FDIR = OUT / "forward"
CRIT = "mean daily net bp (MT) > 0"


def _signal(pid: str, end: str | None) -> tuple[S2.Panel, np.ndarray, np.ndarray, tuple]:
    ps = S2.BY_ID[pid]
    h, _ = C.hourly(S2.build(ps, end=end))
    fam = S2.FAMILY[ps.family]
    s = h.d
    v = BOOK[pid]
    m = C.anchors(s, fam["hl"] / 12)[v[0]]
    w = C.garch_width(s, 250, 250)[0] if v[1] == "G" else C.rolling_sd(s, 120)
    return h, s - m, w, tuple(max(1, T // 12) for T in fam["stops"])


def freeze() -> dict:
    out = {"frozen_at": pd.Timestamp.now(tz="UTC").isoformat(), "fwd_start": FWD.isoformat(), "level": LEVEL, "pairs": {}}
    for pid, v in BOOK.items():
        h, e, w, stops = _signal(pid, str(FWD.date()))
        cells = [(k, T) for k in C.K_GRID for T in stops]
        ca, cb = h.costs["levels"][LEVEL]
        days = np.unique(h.day)
        srs = [S2.sharpe(S2.net(S2.run_rule(h, e, w, k, T, 0, len(e)), ca, cb)[days]) for k, T in cells]
        b = int(np.argmax(srs))
        out["pairs"][pid] = {"variant": v, "k": cells[b][0], "T": cells[b][1], "full_sharpe": srs[b],
                             "levels": {k: list(x) for k, x in h.costs["levels"].items()},
                             "hist_start": str(h.idx[0]), "hist_end": str(h.idx[-1])}
    FDIR.mkdir(parents=True, exist_ok=True)
    (FDIR / "freeze.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def _pair_daily(pid: str, fz: dict, as_of: pd.Timestamp) -> pd.DataFrame:
    f = fz["pairs"][pid]
    h, e, w, _ = _signal(pid, str(as_of.normalize().date()))  # complete UTC days only
    lo = int(np.searchsorted(h.idx, FWD))
    if lo >= len(h.idx) - 3:
        return pd.DataFrame()
    r = S2.run_rule(h, e, w, f["k"], int(f["T"]), lo, len(h.idx))
    days = np.unique(h.day[lo:])
    idx = [h.idx[0].normalize() + pd.Timedelta(days=int(d)) for d in days]
    return pd.DataFrame({lv: S2.net(r, *f["levels"][lv])[days] for lv in ("TT", "MT", "MM")}, index=idx).assign(trades=r["n"])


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
    per, tests = {}, []
    for pid in BOOK:
        try:
            per[pid] = _pair_daily(pid, fz, as_of)
        except FileNotFoundError as e:
            tests.append({"hypothesis": f"X-SG-{pid}", "error": str(e)[:200], "n": 0})
    frames = {k: d for k, d in per.items() if len(d)}
    if frames:
        pooled = pd.concat(frames, axis=1)
        for lv in ("MT", "TT", "MM"):
            x = pooled.xs(lv, axis=1, level=1).mean(1).to_numpy()
            tests.append(_row("H-SG-5" if lv == LEVEL else f"X-SG-pooled-{lv}", x, {"level": lv}))
        for pid, d in frames.items():
            tests.append(_row(f"X-SG-{pid}", d[LEVEL].to_numpy(), {"level": LEVEL, "trades": int(d.trades.iloc[0])}))
    else:
        tests.append(_row("H-SG-5", np.array([]), {"level": LEVEL}))
    for t in tests:
        t["as_of"] = as_of.isoformat()
        t["source"] = "src/ai_trader/research/sprgb/forward.py"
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
