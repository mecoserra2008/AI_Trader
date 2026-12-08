"""TSX2 forward scorer (H-TSX2-1..5, registered 2026-12-08 before any forward number), from 2026-12-08 00:00 UTC.

    PYTHONIOENCODING=utf-8 uv run python -W ignore -m ai_trader.research.tsx.forward2 run      # score, write status
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.tsx.forward2 status             # print status.json

Also run by `python -m ai_trader.research.tsx.forward run` (the existing daily tsx loop in desk_start.sh), after H-TSX-7/8.

Reads data/research/tsx/raw/ (extended by scripts/ops/tsx_collect.py). Point in time: only bars closed at `as_of` are used and
every signal uses bars up to its own close; signals run on the full history from the perp listing, and only P&L from
2026-12-08 00:00 UTC counts (a position carried from 12-07 is marked from then). Idempotent: every run recomputes the whole
window from the raw files, overwrites status.json and appends one line to status_history.jsonl (bias-ledger forward-test
format: tests[] with hypothesis / criterion / n / need / t). No orders, no private endpoints.

Daily buckets: a bar belongs to the first US close (the close of the 1h bar opening 20:00 UTC on a US trading day) at or
after its own close, so weekend and holiday P&L is booked to the next trading day and a trading day is complete once its
US-close bar has closed.
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd
from scipy import stats

from ai_trader.research.tsx import anchor as A
from ai_trader.research.tsx import book as B
from ai_trader.research.tsx import data as D
from ai_trader.research.tsx import spread as S

SCHEMA = "tsx.forward2.v1"
FWD = "2026-12-08"
NEED = 60
NEED_5 = 20
NW_LAG = 5
FDIR = D.BASE / "forward2"
SOURCE = "src/ai_trader/research/tsx/forward2.py"
REGISTERED = "2026-12-08"
SIGMA_EXPL = 0.0411           # exploratory sd of daily US-close spread changes (anchor.json daily_close_sd), for the RW benchmark
ANCHOR_VALUES = {"cash_close": -0.9263179556326565, "cash_vwap_proxy": -0.9020945943003839, "first_week": -0.7665342374029316,
                 "perp_24h": -0.7366296048312663}   # frozen from data/research/tsx/out2/anchor.json (all known by 2026-06-19)
GRID_1 = [(a, k) for a in ANCHOR_VALUES for k in (0.05, 0.10, 0.20)]
PRIMARY_1 = ("cash_close", 0.10)
GRID_2 = [(hl, z) for hl in (5, 10, 20, 40) for z in (1.5, 2.0)]
PRIMARY_2 = (20, 2.0)
GRID_3 = (1, 2, 3, 5, 10, 15, 20)
PRIMARY_3 = 5
VR_Q = (2, 5, 10)
H5_HORIZONS = (5, 10, 20)


def nw_mean(x: np.ndarray, lag: int = NW_LAG) -> tuple[float, float]:
    x = np.asarray(x, float)
    n = len(x)
    mu = float(x.mean())
    e = x - mu
    v = float(e @ e) / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * float(e[k:] @ e[:-k]) / n
    return mu, math.sqrt(max(v, 0.0) / n)


def bucket_daily(pnl: np.ndarray, idx: pd.DatetimeIndex, closes: pd.DatetimeIndex) -> pd.Series:
    """Sum per-bar P&L of bars opening at or after FWD into the first US close >= the bar's close. Bars after the last
    US close are pending (not booked)."""
    m = np.asarray(idx >= pd.Timestamp(FWD, tz="UTC"))
    c = idx[m] + pd.Timedelta("1h")
    pos = closes.searchsorted(c, side="left")
    ok = pos < len(closes)
    s = pd.Series(pnl[m][ok], index=closes[pos[ok]])
    out = s.groupby(level=0).sum()
    return out.reindex(closes, fill_value=0.0)


def _mean_test(x: np.ndarray, direction: int) -> dict:
    if len(x) < 3:
        return {"est": None, "se": None, "t": None, "p_one_sided": None}
    mu, se = nw_mean(x)
    t = mu / se if se > 0 else float("nan")
    p = float(1 - stats.norm.cdf(t)) if direction > 0 else float(stats.norm.cdf(t))
    return {"est": mu, "se": se, "t": t if math.isfinite(t) else None, "p_one_sided": p if math.isfinite(t) else None}


def _finish(t: dict, direction: int, need: int) -> dict:
    done = t["n"] >= need
    t["status"] = "complete" if done else "collecting"
    if done and t.get("p_one_sided") is not None:
        right = t["est"] * direction > 0
        t["verdict"] = "supports" if right and t["p_one_sided"] < 0.05 else ("contradicts" if not right else "inconclusive")
    else:
        t["verdict"] = "pending"
    t["interim_sign"] = None if t.get("est") is None else int(np.sign(t["est"]))
    t["source"] = SOURCE
    return t


def score(as_of: pd.Timestamp | None = None) -> dict:
    as_of = as_of or pd.Timestamp.now(tz="UTC")
    p = S.panel("1h", A.WARM, None, with_index=False)
    p = p[p.index + pd.Timedelta("1h") <= as_of]
    idx = p.index
    dc_all = A.daily_close(p)                                   # US-close spread, indexed by close time
    fwd_closes = dc_all.index[dc_all.index >= pd.Timestamp(FWD, tz="UTC")]
    base = {"registered": REGISTERED, "forward_from": FWD + "T00:00:00+00:00", "unit": "US trading days", "as_of": as_of.isoformat()}

    def book_test(hid: str, grid: dict, primary: str, criterion: str, need: int) -> dict:
        days = {k: bucket_daily(v, idx, fwd_closes)[:need] for k, v in grid.items()}
        x = days[primary].to_numpy()
        t = {"hypothesis": hid, **base, "need": need, "criterion": criterion, "n": int(len(x)), "primary": primary,
             **_mean_test(x, +1),
             "cum_bp": float(x.sum()), "grid_mean_daily_bp": {k: float(v.mean()) if len(v) else None for k, v in days.items()},
             "grid_cum_bp": {k: float(v.sum()) for k, v in days.items()}}
        return _finish(t, +1, need)

    # H-TSX2-1: fixed IPO anchors
    g1, extra1 = {}, {}
    for an, k in GRID_1:
        known = "2026-06-19 00:00:00+00:00"
        tr, pnl, dev = A.anchor_book(p, ANCHOR_VALUES[an], known, k, "pure")
        key = f"{an}|k{k}"
        g1[key] = pnl
        if (an, k) == PRIMARY_1:
            open_tr = tr[tr.exit_ts >= idx[-1]] if len(tr) else tr
            extra1 = {"position_now": int(open_tr.side.iloc[-1]) if len(open_tr) else 0,
                      "dev_now": float(dev[-1]), "spread_now": float(p.spread.iloc[-1])}
    d_cash = p.spread.to_numpy() - ANCHOR_VALUES["cash_close"]
    fm = np.asarray(idx >= pd.Timestamp(FWD, tz="UTC"))
    d0 = float(d_cash[~fm][-1]) if (~fm).any() else float("nan")
    crossed = bool(fm.any() and (np.sign(d_cash[fm]) != np.sign(d0)).any())
    t1 = book_test("H-TSX2-1", g1, "cash_close|k{}".format(PRIMARY_1[1]),
                   "mean daily net P&L (bp, one leg) of the cash IPO-anchor book (k 0.10, exit at the anchor) > 0, one-sided NW lag 5", NEED)
    t1.update(extra1, dev_at_forward_start=d0, recrossed_anchor=crossed,
              rw_p_recross_in_need=float(2 * (1 - stats.norm.cdf(abs(d0) / (SIGMA_EXPL * math.sqrt(NEED))))) if math.isfinite(d0) else None,
              note="a re-cross is not evidence: a driftless random walk re-crosses with probability rw_p_recross_in_need")

    # H-TSX2-2: EWMA anchor
    g2 = {}
    gate = np.asarray(idx >= pd.Timestamp(A.TRADE_FROM, tz="UTC"))

    for hl, zi in GRID_2:
        z, _ = A.ewma_z(p.spread, hl * 24)
        spec = B.BookSpec(z_in=zi, z_out=0.0, z_stop=zi + 2.5, max_hold=2 * hl * 24, **A.COST)
        _, pnl = B.run(p, z, spec, gate=gate)
        g2[f"ewma|hl{hl}d|z{zi}"] = pnl
    t2 = book_test("H-TSX2-2", g2, "ewma|hl{}d|z{}".format(*PRIMARY_2),
                   "mean daily net P&L (bp, one leg) of the EWMA-anchor book (hl 20 d, z_in 2) > 0, one-sided NW lag 5", NEED)

    # H-TSX2-3: spread TSMOM
    g3 = {}
    for L in GRID_3:
        pnl, _ = A.position_book(p, A.tsmom_target(p, L), **A.COST)
        g3[f"tsmom|L{L}"] = pnl
    t3 = book_test("H-TSX2-3", g3, f"tsmom|L{PRIMARY_3}",
                   "mean daily net P&L (bp, one leg) of spread TSMOM (sign of the 5-close change) > 0, one-sided NW lag 5", NEED)

    # H-TSX2-4: variance ratio of daily US-close changes ending on forward days
    ch = dc_all.diff()
    ch = ch[ch.index >= pd.Timestamp(FWD, tz="UTC")].dropna().iloc[:NEED]
    t4 = {"hypothesis": "H-TSX2-4", **base, "need": NEED, "criterion": "VR(5) - 1 < 0 on US-close log-spread changes (robust z*, one-sided)",
          "n": int(len(ch)), "est": None, "se": None, "t": None, "p_one_sided": None, "vr": {}}
    if len(ch) >= 12:
        for q in VR_Q:
            if len(ch) > 2 * q:
                t4["vr"][str(q)] = A.variance_ratio(ch.to_numpy(), q)
        v5 = t4["vr"].get("5")
        if v5 and math.isfinite(v5["z_robust"]):
            t4.update(est=v5["vr"] - 1, t=v5["z_robust"], p_one_sided=float(stats.norm.cdf(v5["z_robust"])))
    t4 = _finish(t4, -1, NEED)

    # H-TSX2-5: lockup expiry (changes from the 12-08 close on)
    c5 = dc_all.diff()
    c5 = c5[c5.index > pd.Timestamp(FWD, tz="UTC") + pd.Timedelta("1D")].dropna().iloc[:NEED_5]
    t5 = {"hypothesis": "H-TSX2-5", **base, "need": NEED_5, "forward_from": "2026-12-08T21:00:00+00:00",
          "criterion": "mean daily change of the US-close log spread after the 12-08 lockup expiry < 0, one-sided NW lag 5",
          "n": int(len(c5)), **_mean_test(c5.to_numpy(), -1),
          "cum_change": {str(h): float(c5.iloc[:h].sum()) for h in H5_HORIZONS if len(c5) >= h}}
    t5 = _finish(t5, -1, NEED_5)

    tests = [t1, t2, t3, t4, t5]
    ps = {t["hypothesis"]: t["p_one_sided"] for t in tests if t.get("p_one_sided") is not None}
    if ps:
        from ai_trader.research.econ_gate import holm

        adj = holm(ps)
        for t in tests:
            t["p_holm_family"] = adj.get(t["hypothesis"])
    return {"schema": SCHEMA, "source": SOURCE, "as_of": as_of.isoformat(), "last_bar": str(idx[-1]),
            "days_done": [str(c.tz_convert(S.NY).date()) for c in fwd_closes[:NEED]],
            "spread_last": float(p.spread.iloc[-1]), "tests": tests}


def summary(st: dict) -> dict:
    return {"as_of": st["as_of"], "last_bar": st["last_bar"], "spread_last": st["spread_last"],
            "tests": {t["hypothesis"]: {k: t.get(k) for k in ("n", "need", "est", "t", "p_one_sided", "verdict")} for t in st["tests"]}}


def run(as_of: pd.Timestamp | None = None) -> dict:
    FDIR.mkdir(parents=True, exist_ok=True)
    st = score(as_of)
    (FDIR / "status.json").write_text(json.dumps(st, indent=1, default=str), encoding="utf-8")
    with (FDIR / "status_history.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"as_of": st["as_of"], "source": SOURCE, "tests": st["tests"]}, default=str) + "\n")
    return st


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        print(json.dumps(summary(run()), indent=1, default=str))
    elif sys.argv[1:2] == ["status"]:
        print((FDIR / "status.json").read_text(encoding="utf-8"))
