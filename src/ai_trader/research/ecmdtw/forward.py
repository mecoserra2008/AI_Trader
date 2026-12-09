"""ECMDTW forward shadow (H-ED-5): the frozen log-space VECM book (PAXG_USDC, IBIT_BTC), scored daily at MT cost.

    python -m ai_trader.research.ecmdtw.forward freeze   (once, before 2026-12-10 00:00 UTC)
    python -m ai_trader.research.ecmdtw.forward run      -> forward/status.json + status_history.jsonl (bias-ledger format)

No orders, no fetches: it reads data/research/pairs/raw (refreshed by the daily PAIRS loop at 21:20 UTC). Also writes the
price-space limit anchors P exp(E sum du) of the last bar, for reference only.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from ai_trader.research.ecmdtw import core as E
from ai_trader.research.spreads2 import core as C
from ai_trader.research.spreads2.forward import _row

SCHEMA = "ecmdtw.forward.v1"
FWD = pd.Timestamp("2026-12-10", tz="UTC")
PAIRS = ("PAXG_USDC", "IBIT_BTC")
LEVEL = "MT"
FDIR = E.OUT / "forward"


def _dump(m: E.VECM) -> dict:
    return {"beta": m.beta, "mu": m.mu, "p": m.p, "n": m.n, "bic": m.bic,
            "lags": {f"{a}{b}": list(v) for (a, b), v in m.lags.items()},
            "coef": {eq: {(k if isinstance(k, str) else f"{k[0]}{k[1]}"): float(v) for k, v in c.items()} for eq, c in m.coef.items()}}


def _load(d: dict) -> E.VECM:
    coef = {eq: {(k if k in ("c", "alpha") else (k[0], int(k[1:]))): v for k, v in c.items()} for eq, c in d["coef"].items()}
    return E.VECM(d["beta"], d["mu"], d["p"], {(k[0], k[1]): tuple(v) for k, v in d["lags"].items()}, coef, d["n"], d["bic"])


def _edges(p: C.Panel, L: E.Legs, m: E.VECM, h: int) -> tuple[np.ndarray, tuple]:
    d = p.d if p.ps.kind == "letf" else None
    fc = E.forecast(m, L, E.zseries(L, m.beta, m.mu, d), [h])[h]
    return E.edge_bp(*fc, L, p.hedge), fc


def _rt(p: C.Panel) -> np.ndarray:
    ca, cb = p.costs["levels"]["MT"]
    return 2 * (ca + np.abs(np.where(np.isfinite(p.hedge), p.hedge, -1.0)) * cb)


def freeze() -> dict:
    out = {"frozen_at": pd.Timestamp.now(tz="UTC").isoformat(), "fwd_start": FWD.isoformat(), "level": LEVEL, "pairs": {}}
    for pid in PAIRS:
        ps = C.BY_ID[pid]
        p = C.build(ps, end=str(FWD.date()))
        L = E.legs(p)
        ok = np.isfinite(p.d)
        m = E.fit_vecm(L, p.live, ok, 1.0, p.d if ps.kind == "letf" else None)
        stops = C.FAMILY[ps.family]["stops"]
        ca, cb = p.costs["levels"][LEVEL]
        days = np.unique(p.day[ok])
        rt = _rt(p)
        best = None
        for T in stops:
            e, _ = _edges(p, L, m, T)
            for mg in E.MARGINS:
                sr = C.sharpe(C.net(C.run_rule(p, -e, rt, mg, T, 0, len(e)), ca, cb)[days])
                if best is None or sr > best[0]:
                    best = (sr, mg, T)
        out["pairs"][pid] = {"vecm": _dump(m), "margin": best[1], "T": best[2], "full_sharpe": best[0],
                             "levels": p.costs["levels"], "hist_start": str(p.idx[0]), "hist_end": str(p.idx[-1])}
    FDIR.mkdir(parents=True, exist_ok=True)
    (FDIR / "freeze.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out


def _pair_daily(pid: str, fz: dict, as_of: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    ps, f = C.BY_ID[pid], fz["pairs"][pid]
    p = C.build(ps, end=str(as_of.normalize().date()))  # complete UTC days only
    L = E.legs(p)
    m = _load(f["vecm"])
    e, fc = _edges(p, L, m, int(f["T"]))
    ta, tb = E.price_targets(*fc, L)
    anchor = {"bar": str(p.idx[-1]), "pA": float(L.pA[-1]), "pB": float(L.pB[-1]), "tA": float(ta[-1]), "tB": float(tb[-1]),
              "edge_bp": float(e[-1]), "rt_mt_bp": float(_rt(p)[-1])}
    lo = int(np.searchsorted(p.idx, FWD))
    if lo >= len(p.idx) - 3:
        return pd.DataFrame(), anchor
    r = C.run_rule(p, -e, _rt(p), f["margin"], int(f["T"]), lo, len(p.idx))
    days = np.unique(p.day[lo:])
    idx = [p.idx[0].normalize() + pd.Timedelta(days=int(d)) for d in days]
    return pd.DataFrame({lv: C.net(r, *f["levels"][lv])[days] for lv in ("TT", "MT", "MM")}, index=idx).assign(trades=r["n"]), anchor


def score(as_of: pd.Timestamp | None = None) -> dict:
    as_of = as_of or pd.Timestamp.now(tz="UTC")
    fz = json.loads((FDIR / "freeze.json").read_text(encoding="utf-8"))
    per, anchors, tests = {}, {}, []
    for pid in PAIRS:
        try:
            per[pid], anchors[pid] = _pair_daily(pid, fz, as_of)
        except FileNotFoundError as e:
            tests.append({"hypothesis": f"X-ED-{pid}", "error": str(e)[:200], "n": 0})
    frames = {k: d for k, d in per.items() if len(d)}
    if frames:
        pooled = pd.concat(frames, axis=1)
        for lv in ("MT", "TT", "MM"):
            x = pooled.xs(lv, axis=1, level=1).mean(1).to_numpy()
            tests.append(_row("H-ED-5" if lv == LEVEL else f"X-ED-pooled-{lv}", x, {"level": lv}))
        for pid, d in frames.items():
            tests.append(_row(f"X-ED-{pid}", d[LEVEL].to_numpy(), {"level": LEVEL, "trades": int(d.trades.iloc[0])}))
    else:
        tests.append(_row("H-ED-5", np.array([]), {"level": LEVEL}))
    for t in tests:
        t["as_of"] = as_of.isoformat()
        t["source"] = "src/ai_trader/research/ecmdtw/forward.py"
    return {"schema": SCHEMA, "as_of": as_of.isoformat(), "tests": json.loads(json.dumps(tests, default=float)),
            "limit_anchors": anchors}


def run() -> dict:
    FDIR.mkdir(parents=True, exist_ok=True)
    st = score()
    (FDIR / "status.json").write_text(json.dumps(st, indent=1, default=float), encoding="utf-8")
    with (FDIR / "status_history.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"as_of": st["as_of"], "tests": [t for t in st["tests"] if t["hypothesis"].startswith("H-")]}) + "\n")
    return st


if __name__ == "__main__":
    if sys.argv[1:2] == ["freeze"]:
        print(json.dumps(freeze(), indent=1, default=float)[:3000])
    elif sys.argv[1:2] == ["run"]:
        print(json.dumps(run(), indent=1, default=float)[:3000])
