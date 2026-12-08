"""TSX forward scorer for the post-termination regime (H-TSX-7, H-TSX-8), from 2026-12-08 00:00 UTC.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.tsx.forward run      # score from the stored raw files
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.tsx.forward status   # print status.json

Reads data/research/tsx/raw/ (extended by scripts/ops/tsx_collect.py); point in time: only bars closed at the run time are
stored, and the signals use bars up to each close. Idempotent: every run recomputes the whole forward window from the raw
files and appends one line to status_history.jsonl; status.json holds the latest `tests` list in the bias ledger's forward
test format (as fpt.forward). No orders, no private endpoints.

H-TSX-7  the frozen H-TSX-1 primary book (5m log spread, L = 288, z_in 2.0, z_out 0, z_stop 4.5, time stop 288 bars, session
         entries, live cost model) WITH the H-TSX-5 break gate: daily net P&L (bp of one leg's notional, UTC days) over the
         first 20 US trading days from 2026-12-08 has a mean > 0 (one-sided NW, 5 %).
H-TSX-8  the daily correlation of 5m session log returns (SPCX vs TSLA) over the first 20 US trading days from 2026-12-08 is
         lower than its confirmation-segment (talks) mean: mean Fisher-z difference < 0 (one-sided Welch, 5 %).
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd
from scipy import stats

from ai_trader.research.tsx import book as B
from ai_trader.research.tsx import data as D
from ai_trader.research.tsx import spread as S
from ai_trader.research.tsx import study as T

SCHEMA = "tsx.forward.v1"
FWD = "2026-12-08"
NEED_DAYS = 20
FDIR = D.BASE / "forward"


def _nw_mean(x: np.ndarray, lag: int = 3) -> tuple[float, float]:
    x = np.asarray(x, float)
    n = len(x)
    mu = float(x.mean())
    e = x - mu
    v = float(e @ e) / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * float(e[k:] @ e[:-k]) / n
    se = math.sqrt(max(v, 0) / n)
    return mu, se


def score(as_of: pd.Timestamp | None = None) -> dict:
    as_of = as_of or pd.Timestamp.now(tz="UTC")
    p5 = S.panel("5m", T.WARM, None)
    p5 = p5[p5.index + pd.Timedelta("5min") <= as_of]
    days = S.trading_days()
    fwd_days = sorted(d for d in days if d >= pd.Timestamp(FWD).date())
    # trading days observed so far: a day counts once its session closed in the stored bars
    last_bar = p5.index.max()
    done_days = [d for d in fwd_days if pd.Timestamp(d).tz_localize(S.NY) + pd.Timedelta("16h") <= last_bar.tz_convert(S.NY) + pd.Timedelta("5min")]
    # if Yahoo has not yet printed today's daily bar, fall back to weekdays seen in the perp session mask
    sess_days = sorted({d for d in p5.day[p5.session] if d >= pd.Timestamp(FWD).date()})
    done_days = sorted(set(done_days) | {d for d in sess_days if (p5.day[p5.session] == d).sum() >= 78})
    use_days = done_days[:NEED_DAYS]

    # H-TSX-7
    gate, ginfo = T.break_gate(p5)
    L, zi, zo = T.PRIMARY_1
    z = B.zscore(p5.spread.to_numpy(), L)
    spec = B.BookSpec(z_in=zi, z_out=zo, z_stop=zi + 2.5, max_hold=L, **T.COST)
    tr, pnl = B.run(p5, z, spec, gate=gate)
    ser = pd.Series(pnl, index=p5.index)
    ser = ser[ser.index >= pd.Timestamp(FWD, tz="UTC")]
    # P&L on non-trading days (weekends, holidays: the perps trade 24/7) is booked to the next US trading day
    cal = sorted(set(fwd_days) | set(sess_days))
    nyd = np.array(ser.index.tz_convert(S.NY).date)
    if cal:
        pos = np.searchsorted(np.array(cal, dtype=object), nyd, side="left")
        book_day = np.array([cal[i] if i < len(cal) else None for i in pos], dtype=object)
    else:
        book_day = nyd
    dpnl = ser.groupby(book_day).sum()
    dpnl = dpnl[[d in use_days for d in dpnl.index]] if len(use_days) else dpnl.iloc[:0]
    t7 = {"hypothesis": "H-TSX-7", "registered": "2026-12-08", "forward_from": FWD + "T00:00:00+00:00", "need": NEED_DAYS,
          "unit": "US trading days", "criterion": "mean daily net P&L of the gated H-TSX-1 primary book > 0 (one-sided NW lag 3)",
          "n": len(dpnl), "trades": int((tr.entry_ts >= pd.Timestamp(FWD, tz="UTC")).sum()) if len(tr) else 0,
          "gate_on_share": float(gate[p5.index >= pd.Timestamp(FWD, tz="UTC")].mean()) if (p5.index >= pd.Timestamp(FWD, tz="UTC")).any() else None,
          "est": None, "se": None, "t": None, "p_one_sided": None}
    if len(dpnl) >= 3:
        mu, se = _nw_mean(dpnl.to_numpy())
        t = mu / se if se > 0 else float("nan")
        t7.update(est=mu, se=se, t=t, p_one_sided=float(1 - stats.norm.cdf(t)) if np.isfinite(t) else None)
    # H-TSX-8
    dc = T.daily_corr(p5)
    conf = dc[[(pd.Timestamp(T.CONF[0]).date() <= d < pd.Timestamp(T.CONF[1]).date()) for d in dc.index]]
    post = dc[[d in use_days for d in dc.index]]
    t8 = {"hypothesis": "H-TSX-8", "registered": "2026-12-08", "forward_from": FWD + "T00:00:00+00:00", "need": NEED_DAYS,
          "unit": "US trading days", "criterion": "mean Fisher-z(daily 5m session corr) post-termination < confirmation mean (one-sided Welch)",
          "n": len(post), "corr_conf_mean": float(conf.mean()), "corr_post_mean": float(post.mean()) if len(post) else None,
          "est": None, "t": None, "p_one_sided": None}
    if len(post) >= 3:
        a, b = np.arctanh(post.clip(-0.999, 0.999)), np.arctanh(conf.clip(-0.999, 0.999))
        tt = stats.ttest_ind(a, b, equal_var=False, alternative="less")
        t8.update(est=float(a.mean() - b.mean()), t=float(tt.statistic), p_one_sided=float(tt.pvalue))
    for t in (t7, t8):
        done = t["n"] >= NEED_DAYS
        t["status"] = "complete" if done else "collecting"
        if done and t["p_one_sided"] is not None:
            right = (t["est"] > 0) if t["hypothesis"] == "H-TSX-7" else (t["est"] < 0)
            t["verdict"] = "supports" if right and t["p_one_sided"] < 0.05 else ("contradicts" if not right else "inconclusive")
        else:
            t["verdict"] = "pending"
        t["interim_sign"] = None if t["est"] is None else int(np.sign(t["est"]))
        t["as_of"] = as_of.isoformat()
        t["source"] = "src/ai_trader/research/tsx/forward.py"
    trades = tr[tr.entry_ts >= pd.Timestamp(FWD, tz="UTC")] if len(tr) else tr
    return {"schema": SCHEMA, "as_of": as_of.isoformat(), "last_bar": str(last_bar), "days_done": [str(d) for d in use_days],
            "spread_last": float(p5.spread.iloc[-1]), "z_last": float(z[-1]), "gate_last": bool(gate[-1]),
            "trades": trades.astype({"entry_ts": str, "exit_ts": str}).to_dict("records") if len(trades) else [],
            "tests": [t7, t8]}


def run() -> dict:
    FDIR.mkdir(parents=True, exist_ok=True)
    st = score()
    (FDIR / "status.json").write_text(json.dumps(st, indent=1, default=str), encoding="utf-8")
    with (FDIR / "status_history.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"as_of": st["as_of"], "tests": st["tests"]}, default=str) + "\n")
    return st


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        s = run()
        print(json.dumps({k: s[k] for k in ("as_of", "last_bar", "spread_last", "z_last", "gate_last")}, default=str))
        print(json.dumps(s["tests"], indent=1, default=str))
        try:   # TSX2 (H-TSX2-1..5) rides the same daily loop; its failure must not hide the TSX result above
            from ai_trader.research.tsx import forward2

            print(json.dumps(forward2.summary(forward2.run()), indent=1, default=str))
        except Exception as e:  # noqa: BLE001
            print(f"tsx forward2 failed: {e!r}")
    elif sys.argv[1:2] == ["status"]:
        print((FDIR / "status.json").read_text(encoding="utf-8"))
