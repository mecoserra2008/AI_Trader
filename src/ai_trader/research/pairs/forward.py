"""PAIRS forward scorer (H-PAIRS-6, -7, -8 and the shortlisted pairs' frozen books), from 2026-12-09 00:00 UTC.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.pairs.forward freeze   # once, before the forward window
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.pairs.forward run      # collect is separate (pairs.data fetch)
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.pairs.forward status

Reads data/research/pairs/raw/ (extended by `python -m ai_trader.research.pairs.data fetch --no-yahoo`). Point in time:
only closed bars are stored and every signal uses bars up to its close; the score is cut at `as_of`. Idempotent: every run
recomputes the whole forward window from the raw files, writes data/research/pairs/forward/status.json (the bias ledger's
forward-test `tests` list) and appends one line to status_history.jsonl. No orders, no private endpoints.

Frozen at `freeze` (data/research/pairs/forward/frozen.json, never rewritten): the per-leg taker cost per side and the
shortlist from data/research/pairs/shortlist.json. The primary book is L 288 / z_in 2.0 on 5m (L 168 / 2.0 on 1h).

H-PAIRS-6  SOXL / SOXS LETF implied-index book: mean daily (UTC) net P&L over the first 20 UTC days > 0 (one-sided NW lag 3).
H-PAIRS-7  IBIT / BTCUSDT log-ratio book: same criterion.
H-PAIRS-8  pooled LETF / NAV convergence slope of y = s(close) - s(pre-open) on d = s(pre-open) - s(previous close) < 0 over
           the first 20 US trading days (day-clustered SE, one-sided).
H-PAIRS-9  pooled shortlist (CONL/COIN, SOXL/SOXX, NVDL/NVDA): frozen primary book with ONE bar of delay and all-maker costs
           (2.0 bp per leg-side, funding): mean over UTC days of the pair-averaged daily P&L > 0 over the first 20 UTC days.
Shortlisted pairs are also scored one by one with taker-taker costs (monitoring rows, prefix X-, not read by the ledger).
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from ai_trader.research.pairs import book as K
from ai_trader.research.pairs import spread as S
from ai_trader.research.pairs import study as T
from ai_trader.research.pairs import universe as U

SCHEMA = "pairs.forward.v1"
FWD = "2026-12-09"
NEED = 20
FDIR = U.BASE / "forward"
BOOK_HYP = {"SOXL_SOXS": "H-PAIRS-6", "IBIT_BTC": "H-PAIRS-7", "XAUT_PAXG": "H-PAIRS-1", "XAUT_XAU": "H-PAIRS-2",
            "BTC_USDC": "H-PAIRS-3", "BZ_CL": "H-PAIRS-4"}
WARM_DAYS = 10


def freeze() -> dict:
    FDIR.mkdir(parents=True, exist_ok=True)
    p = FDIR / "frozen.json"
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    sl = json.loads((U.BASE / "shortlist.json").read_text(encoding="utf-8"))
    pids = sorted(set([x["pair"] for x in sl["pairs"]]) | {"SOXL_SOXS", "IBIT_BTC"})
    syms = sorted({s for pid in pids + T.LETF_POOL for s in (U.BY_ID[pid].a, U.BY_ID[pid].b)})
    doc = {"frozen_at": pd.Timestamp.now(tz="UTC").isoformat(), "forward_from": FWD, "pairs": pids, "pool": T.LETF_POOL,
           "leg_cost_bp": {s: T.leg_cost(s) for s in syms}, "primary": T.PRIMARY}
    p.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return doc


def _book_test(pid: str, fz: dict, as_of: pd.Timestamp) -> dict:
    pr = U.BY_ID[pid]
    start = (pd.Timestamp(FWD) - pd.Timedelta(days=WARM_DAYS + 5)).strftime("%Y-%m-%d") if pr.tf == "5m" else None
    p = S.panel(pr, start=start)
    step = pd.Timedelta(minutes=S.TF_MIN[pr.tf])
    p = p[p.index + step <= as_of]
    L, z = fz["primary"][pr.tf]
    sp = K.BookSpec(L=int(L), z_in=float(z), c_a=fz["leg_cost_bp"][pr.a], c_b=fz["leg_cost_bp"][pr.b])
    tr, pnl = K.run(p, pr.hedge, sp)
    d = K.daily(pnl, p.index)
    last_close = p.index.max() + step if len(p) else pd.Timestamp(FWD, tz="UTC")
    d = d[(d.index >= pd.Timestamp(FWD, tz="UTC")) & (d.index + pd.Timedelta("1D") <= last_close)].iloc[:NEED]
    hyp = BOOK_HYP.get(pid, f"X-{pid}")
    t = {"hypothesis": hyp, "pair": pid, "registered": "2026-12-08", "forward_from": FWD + "T00:00:00+00:00", "need": NEED,
         "unit": "UTC days", "criterion": "mean daily net P&L (bp of the A leg, taker-taker) of the frozen primary book > 0",
         "n": int(len(d)), "est": None, "se": None, "t": None, "p_one_sided": None,
         "trades": int((tr.entry_ts >= pd.Timestamp(FWD, tz="UTC")).sum()) if len(tr) else 0,
         "z_last": float(K.zscore(p.s.to_numpy(), int(L))[-1]) if len(p) > L else None, "s_last": float(p.s.iloc[-1]) if len(p) else None}
    if len(d) >= 3:
        r = T.nw_mean(d.to_numpy(), lag=3)
        t.update(est=r["mean"], se=r["se"], t=r["t"], p_one_sided=r["p_one_sided"])
    return t


H9_PAIRS = ("CONL_COIN", "SOXL_SOXX", "NVDL_NVDA")


def _pair_daily(pid: str, fz: dict, as_of: pd.Timestamp, c_a: float, c_b: float, delay: int) -> tuple[pd.Series, pd.DataFrame]:
    pr = U.BY_ID[pid]
    start = (pd.Timestamp(FWD) - pd.Timedelta(days=WARM_DAYS + 5)).strftime("%Y-%m-%d")
    p = S.panel(pr, start=start)
    step = pd.Timedelta(minutes=S.TF_MIN[pr.tf])
    p = p[p.index + step <= as_of]
    L, z = fz["primary"][pr.tf]
    tr, pnl = K.run(p, pr.hedge, K.BookSpec(L=int(L), z_in=float(z), c_a=c_a, c_b=c_b), delay=delay)
    d = K.daily(pnl, p.index)
    last_close = p.index.max() + step if len(p) else pd.Timestamp(FWD, tz="UTC")
    d = d[(d.index >= pd.Timestamp(FWD, tz="UTC")) & (d.index + pd.Timedelta("1D") <= last_close)]
    return d, tr


def _h9_test(fz: dict, as_of: pd.Timestamp) -> dict:
    ds = {}
    for pid in H9_PAIRS:
        try:
            ds[pid], _ = _pair_daily(pid, fz, as_of, U.MAKER_BP, U.MAKER_BP, delay=1)
        except FileNotFoundError:
            continue
    m = pd.DataFrame(ds).mean(axis=1).dropna().iloc[:NEED] if ds else pd.Series(dtype=float)
    t = {"hypothesis": "H-PAIRS-9", "registered": "2026-12-08", "forward_from": FWD + "T00:00:00+00:00", "need": NEED,
         "unit": "UTC days", "criterion": "mean pair-averaged daily P&L (delay 1, all-maker 2 bp per leg-side, funding) > 0",
         "pairs": list(ds), "n": int(len(m)), "est": None, "se": None, "t": None, "p_one_sided": None}
    if len(m) >= 3:
        r = T.nw_mean(m.to_numpy(), lag=3)
        t.update(est=r["mean"], se=r["se"], t=r["t"], p_one_sided=r["p_one_sided"])
    return t


def _conv_test(fz: dict, as_of: pd.Timestamp) -> dict:
    rows = []
    start = (pd.Timestamp(FWD) - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
    for pid in fz["pool"]:
        pr = U.BY_ID[pid]
        try:
            p = S.panel(pr, start=start)
        except FileNotFoundError:
            continue
        p = p[p.index + pd.Timedelta("5min") <= as_of]
        cv = T.convergence_rows(p)
        cv = cv[pd.to_datetime(cv.day) >= pd.Timestamp(FWD)]
        rows.append(cv.assign(pair=pid))
    df = pd.concat(rows) if rows else pd.DataFrame(columns=["day", "d", "y", "pair"])
    days = sorted(df.day.unique())[:NEED]
    df = df[df.day.isin(days)]
    r = T.pooled_slope(df) if len(df) else {"n": 0}
    return {"hypothesis": "H-PAIRS-8", "registered": "2026-12-08", "forward_from": FWD + "T00:00:00+00:00", "need": NEED,
            "unit": "US trading days", "criterion": "pooled slope of y = s(close) - s(pre-open) on d = s(pre-open) - s(prev close) < 0",
            "n": int(len(days)), "pair_days": int(len(df)), "est": r.get("slope"), "se": r.get("se"), "t": r.get("t"),
            "p_one_sided": r.get("p_one_sided_lt0")}


def score(as_of: pd.Timestamp | None = None) -> dict:
    as_of = as_of or pd.Timestamp.now(tz="UTC")
    fz = freeze()
    tests = []
    for pid in fz["pairs"]:
        try:
            tests.append(_book_test(pid, fz, as_of))
        except FileNotFoundError as e:
            tests.append({"hypothesis": BOOK_HYP.get(pid, f"X-{pid}"), "pair": pid, "error": str(e)[:200], "n": 0})
    tests.append(_conv_test(fz, as_of))
    tests.append(_h9_test(fz, as_of))
    for t in tests:
        done = t.get("n", 0) >= NEED
        t["status"] = "complete" if done else "collecting"
        sign = -1 if t["hypothesis"] == "H-PAIRS-8" else 1
        est, p = t.get("est"), t.get("p_one_sided")
        if done and est is not None and p is not None:
            right = est * sign > 0
            t["verdict"] = "supports" if right and p < 0.05 else ("contradicts" if not right else "inconclusive")
        else:
            t["verdict"] = "pending"
        t["interim_sign"] = None if est is None else int(np.sign(est))
        t["as_of"] = as_of.isoformat()
        t["source"] = "src/ai_trader/research/pairs/forward.py"
    # the ledger reads registered ids only; monitoring rows for unregistered pairs carry an X- prefix
    return {"schema": SCHEMA, "as_of": as_of.isoformat(), "tests": T._c(tests)}


def run() -> dict:
    FDIR.mkdir(parents=True, exist_ok=True)
    st = score()
    (FDIR / "status.json").write_text(json.dumps(st, indent=1, default=str), encoding="utf-8")
    with (FDIR / "status_history.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"as_of": st["as_of"], "tests": [t for t in st["tests"] if t["hypothesis"].startswith("H-")]}, default=str) + "\n")
    return st


if __name__ == "__main__":
    if sys.argv[1:2] == ["freeze"]:
        print(json.dumps(freeze(), indent=1))
    elif sys.argv[1:2] == ["run"]:
        print(json.dumps(run()["tests"], indent=1, default=str))
    elif sys.argv[1:2] == ["status"]:
        print((FDIR / "status.json").read_text(encoding="utf-8"))
