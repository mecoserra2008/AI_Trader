"""D-KILL5-NOW (DCHK18 exact check 6; descriptive): where would KILLSCALE's option (5) stand today?

Option (5) (KILLSCALE D-KILL-CRYDAY, killscale.cryday + killfut.fut): the daily marked P&L P(D) = M(D) - M(D - 1) in R at UTC
day ends (closed trades at net R on their exit day, open trades at their daily mark), the unit y(D) = P(D) / sd(P over D-90 .. D-1)
(trailing 90 days, lagged), in the calibration's sd units y / y_sd (y_sd = the historical unit's sd, D-KILL-CRYDAY.json); rules
calibrated to 10 % false kills within 3 years at +0.10 R per trade (full-sample thresholds per spec):
  CUSUM  C_t = max(0, C_{t-1} + k - y_t), kill when C_t > h;
  SPRT   S_t = sum (y - k), kill when S_t <= -c;
  GS     yearly looks (day 365, 730, ...): z of the mean vs m0 below -b sqrt(K / j); no look before day 365.
Sleeves (disclosed reading of the ideation's wording):
  * 'live trend sleeve' = the desk's WS16 forward trend sleeves monitored by agent.trend_sleeves (H-WS16-15): trend_zoo_ew
    (spec A, primary) and trend_tsmom30 (spec B, benchmark), entries after FORWARD_START 2026-11-27 08:00 UTC, from
    trend_sleeves.stream as of now (read only; the monitor latch and data/models are not written). The trailing 90-day sd for the
    first forward days comes from the same deterministic stream walked from WALK_START (2025-11-27; the sleeve's own recent
    replay), so the scale is lagged and point in time. Arm: the statistic run from WALK_START (where it would stand had the
    rule started then).
  * 'paper sleeve since 2026-11-07' = the paper book's trend_4h trades (data/exec/paper_book/paper/ai/trades.jsonl, the desk's
    paper trend strategy since the paper book began), marked daily on the lake's Bybit BTCUSDT 1h close; R = side x (close -
    entry) x qty / the trade's risk (the dollar fields are read only to form R and are never stored or printed). Scale: spec A's
    trailing 90-day sd at each day (the trend sleeve unit), thresholds spec A's (disclosed: KILLSCALE calibrated no threshold
    for trend_4h).
The real-money delegated trades (data/live) are not a sleeve with a kill rule and are not read. Output: R and unit values only.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np

from . import common as C

DAY = 86_400_000
NOW = datetime(2026, 12, 30, 15, 0, tzinfo=UTC)
LAST_DAY_END = int(datetime(2026, 12, 30, tzinfo=UTC).timestamp() * 1000)      # last complete UTC day end
PAPER_START = int(datetime(2026, 11, 7, tzinfo=UTC).timestamp() * 1000)
VOL_WIN = 90


def _close_at(path: dict, t_end: int) -> float | None:
    """Close of the 1h bar that ends at t_end (opens at t_end - 1h); else the last close before t_end."""
    ts, c = path["ts"], path["c"]
    i = int(np.searchsorted(ts, t_end - 3_600_000, side="right")) - 1
    return float(c[i]) if i >= 0 else None


def marked_series(trades: list[dict], mark_fn, d0: int, d1: int) -> np.ndarray:
    """M(D) at day ends d0 + DAY .. d1 (inclusive, step DAY): closed R on/after exit, open marks in between."""
    ends = np.arange(d0 + DAY, d1 + 1, DAY, dtype=np.int64)
    M = np.zeros(len(ends))
    for tr in trades:
        e, x = int(tr["entry_ms"]), tr.get("exit_ms")
        for j, t in enumerate(ends):
            if t <= e:
                continue
            if x is not None and t >= int(x):
                M[j] += tr["R"]
            else:
                m = mark_fn(tr, int(t))
                if m is not None:
                    M[j] += m
    return ends, M


def unit(P: np.ndarray, start_idx: int) -> dict:
    """y(D) = P(D) / sd(P over the previous 90 days) for D >= start_idx (requires 90 previous days)."""
    y = np.full(len(P), np.nan)
    for i in range(max(start_idx, VOL_WIN), len(P)):
        s = float(np.std(P[i - VOL_WIN:i], ddof=1))
        if s > 0:
            y[i] = P[i] / s
    return y


def rules(yin: np.ndarray, cal: dict) -> dict:
    y = yin[np.isfinite(yin)]
    k, h, c, b, m0 = cal["k"], cal["h"], cal["c"], cal["b"], cal["m0"]
    C_, Cmax, S = 0.0, 0.0, 0.0
    first_c = first_s = None
    for t, v in enumerate(y):
        C_ = max(0.0, C_ + k - v)
        Cmax = max(Cmax, C_)
        S += v - k
        if first_c is None and C_ > h:
            first_c = t + 1
        if first_s is None and S <= -c:
            first_s = t + 1
    n = len(y)
    gs = None
    if n >= 365:
        m = y[:365].mean()
        z = (m - m0) / (np.std(y[:365], ddof=1) / np.sqrt(365))
        gs = {"z_look1": float(z), "bound": float(-b * np.sqrt(5 / 1))}
    # days to the threshold at the most adverse pace seen so far is not a forecast; state the distance only
    return {"days": n, "cusum": float(C_), "cusum_max": float(Cmax), "cusum_h": h, "cusum_share_of_h": float(C_ / h), "cusum_killed_day": first_c,
            "sprt": float(S), "sprt_minus_c": -c, "sprt_share_of_c": float(-S / c) if S < 0 else 0.0, "sprt_killed_day": first_s,
            "gs": gs if gs else "no look before day 365", "mean_y": float(y.mean()) if n else None, "sum_y": float(y.sum()) if n else None}


def run() -> dict:
    from ai_trader.agent import trend_sleeves as T

    kc = json.loads((C.ROOT / "data" / "research" / "killscale" / "D-KILL-CRYDAY.json").read_text(encoding="utf-8"))["sleeves"]
    costs = T._costs()
    walk = T.stream(NOW, start=T.WALK_START)
    fwd_ms = int(T.FORWARD_START.timestamp() * 1000)
    walk_ms = int(T.WALK_START.timestamp() * 1000)
    paths: dict = {}

    def path(sym):
        if sym not in paths:
            paths[sym] = T.path_1h(sym, NOW)
        return paths[sym]

    def mark_ws(tr, t):
        px = _close_at(path(tr["symbol"]), t)
        return None if px is None else float(T.net_r(tr["side"], tr["entry"], tr["stop"], px, "peg", costs))

    out: dict = {"id": "D-KILL5-NOW", "as_of": NOW.isoformat(), "last_day_end": datetime.fromtimestamp(LAST_DAY_END / 1000, UTC).isoformat(), "sleeves": {}}
    d0 = (walk_ms // DAY) * DAY
    scaleA = None
    for name in ("trend_zoo_ew", "trend_tsmom30"):
        v = walk[name]
        trades = [dict(t) for t in v["closed"]] + [dict(t, exit_ms=None, R=None) for t in v["open"]]
        ends, M = marked_series(trades, mark_ws, d0, LAST_DAY_END)
        P = np.r_[np.nan, np.diff(M)]
        P[0] = M[0]
        y = unit(P, 1)
        cal = kc[name]["calibration"]["full"]
        ysd = kc[name]["unit"]["y_sd"]
        yin = y / ysd
        fi = int(np.searchsorted(ends, fwd_ms, side="right"))            # first day end after FORWARD_START
        fwd_closed = [t for t in v["closed"] if t["entry_ms"] > fwd_ms]
        fwd_open = [t for t in v["open"] if t["entry_ms"] > fwd_ms]
        # forward-only marked series (entries after FORWARD_START), scaled by the walk's trailing sd at each day
        tf = [dict(t) for t in fwd_closed] + [dict(t, exit_ms=None, R=None) for t in fwd_open]
        _, Mf = marked_series(tf, mark_ws, d0, LAST_DAY_END)
        Pf = np.r_[Mf[0], np.diff(Mf)]
        sd_prev = np.array([np.std(P[i - VOL_WIN:i], ddof=1) if i >= VOL_WIN else np.nan for i in range(len(P))])
        yf = Pf / sd_prev / ysd
        res_f = rules(yf[fi:], cal)
        res_w = rules(yin[VOL_WIN:], cal)
        out["sleeves"][name] = {"spec": kc[name]["calibration"] and ("A" if name == "trend_zoo_ew" else "B"),
                                "thresholds_full": {k: cal[k] for k in ("k", "m0", "m1", "h", "c", "b")}, "y_sd_hist": ysd,
                                "forward": {"first_day_end": datetime.fromtimestamp(int(ends[fi]) / 1000, UTC).date().isoformat() if fi < len(ends) else None,
                                            "closed": len(fwd_closed), "open": len(fwd_open), "sum_R_closed": float(sum(t["R"] for t in fwd_closed)),
                                            "open_mark_R_now": float(sum(t["R_mark"] for t in fwd_open)), "marked_R_last_day_end": float(Mf[-1]), **res_f},
                                "arm_from_walk_start": {"first_day_end": datetime.fromtimestamp(int(ends[VOL_WIN]) / 1000, UTC).date().isoformat(),
                                                        "closed": len(v["closed"]), "marked_R_last_day_end": float(M[-1]), **res_w}}
        if name == "trend_zoo_ew":
            scaleA = (ends, sd_prev, ysd, cal)
        C.log("kill5", name, {k: out["sleeves"][name]["forward"][k] for k in ("days", "cusum", "cusum_h", "sprt", "sprt_minus_c", "closed", "open")})
    # paper sleeve: the paper book's trend_4h trades since 2026-11-07
    pb = C.ROOT / "data" / "exec" / "paper_book" / "paper" / "ai" / "trades.jsonl"
    rows = [json.loads(x) for x in pb.read_text(encoding="utf-8").splitlines() if x.strip()]
    tr4 = []
    for r in rows:
        if r.get("strategy") != "trend_4h" or int(r["opened_ts"]) < PAPER_START:
            continue
        sgn = 1.0 if r["side"] == "long" else -1.0
        per_r = float(r["qty"]) / float(r["risk_usd"])                  # R per unit price move (dollar fields not kept)
        tr4.append({"symbol": r["symbol"], "entry_ms": int(r["opened_ts"]), "exit_ms": int(r["closed_ts"]) if r.get("closed_ts") else None,
                    "R": float(r["r_multiple"]), "_k": sgn * per_r, "_e": float(r["entry_price"])})
    pos = json.loads((pb.parent / "positions.json").read_text(encoding="utf-8"))
    open_tr4 = [p for p in (pos.values() if isinstance(pos, dict) else pos) if isinstance(p, dict) and p.get("strategy") == "trend_4h"]

    def mark_pb(tr, t):
        px = _close_at(path(tr["symbol"]), t)
        return None if px is None else tr["_k"] * (px - tr["_e"])

    ends, sdA, ysdA, calA = scaleA
    _, Mp = marked_series(tr4, mark_pb, d0, LAST_DAY_END)
    Pp = np.r_[Mp[0], np.diff(Mp)]
    pi = int(np.searchsorted(ends, PAPER_START, side="right"))
    yp = Pp / sdA / ysdA
    out["sleeves"]["paper_trend_4h"] = {"source": "data/exec/paper_book/paper/ai/trades.jsonl (strategy trend_4h)", "scale_and_thresholds": "spec A (trend_zoo_ew)",
                                        "first_day_end": datetime.fromtimestamp(int(ends[pi]) / 1000, UTC).date().isoformat(), "closed": len(tr4),
                                        "open_now": len(open_tr4), "sum_R_closed": float(sum(t["R"] for t in tr4)), "marked_R_last_day_end": float(Mp[-1]),
                                        **rules(yp[pi:], calA)}
    C.log("kill5 paper", {k: out["sleeves"]["paper_trend_4h"][k] for k in ("days", "cusum", "sprt", "closed")})
    out["result"] = "descriptive"
    C.save("d_kill5.json", out)
    return out


if __name__ == "__main__":
    run()
