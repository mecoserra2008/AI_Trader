"""D-STOPCAP-ORDER (registered 290e05a): is H-STOP1's upward drift (H-AUD-CAP) an exit-order effect?

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.killmon.stopcap    # -> data/research/killmon/D-STOPCAP-ORDER.json

GATEAUD's replay (gateaud.cap.Stepper; the pinned weekly H-STOP1 update feeds the stops it controls through
trend_sleeves.stop_k) re-run with the winner input varied:
  exit   winners closed before the Monday, in exit order (as coded);
  cohort winners entered before the earliest entry still open at the Monday (a fully closed entry prefix);
  week   winners whose entry week has no position still open at the Monday (arm);
and the MAE floor 0.05 (as coded) / 0.25 / 0.5 sigma. The posterior is stop_posterior.prior / update / bounds (pinned code,
read only) with the floor as a parameter. The stream is loaded per symbol (same lake read as GATEAUD, as of 2026-12-29
00:00 UTC) to stay under the 800 MB cap. Truth = gateaud.cap.truth_walk (6-sigma stop) of each variant's own entries.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C

FLOORS = (0.05, 0.25, 0.5)
SELECTORS = ("exit", "cohort", "week")
GATEAUD_IS_CAP, GATEAUD_HO_CAP = 4.9411991389389005, 5.209386428219681


def load_stream_per_symbol() -> dict:
    """gateaud.cap.load_stream with the 1h bars read one symbol at a time (identical inputs)."""
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.frame import market_frame
    from ai_trader.research.gateaud import common as G
    from ai_trader.storage.lake import Lake

    lk = Lake()
    out = {"symbols": [], "data": {}}
    for s in TS.UNIVERSE_L:
        b1 = lk.read_asof("bars", G.AS_OF, symbols=[s], start=datetime(2021, 6, 1, tzinfo=UTC), filters={"venue": "bybit", "price_type": "last", "freq": "1h"})
        if b1.height == 0:
            continue
        f4 = market_frame(s, "4h", G.AS_OF, funding=False, oi=False, lake=lk)
        if f4.height == 0:
            continue
        sg = TS.signals_from_frame(s, f4, G.AS_OF)
        if not sg.warm:
            continue
        out["symbols"].append(s)
        out["data"][s] = {"close_ms": sg.close_ms, "close": sg.close, "sigma": sg.sigma4, "s": sg.s["zoo_ew"], "path": TS._path_from_bars(b1)}
        del b1, f4
    return out


def cap_from(winners_mae: list[float], floor: float) -> tuple[float, float]:
    """(applied cap, predictive q90) from stop_posterior's pinned prior / update with the MAE floor as a parameter."""
    from ai_trader.risk import stop_posterior as SP

    lo, hi = SP.bounds()
    x = np.asarray([m for m in winners_mae if m is not None and np.isfinite(m)], float)
    xs = np.log(np.maximum(x, floor)) if len(x) else np.array([])
    post = SP.update(SP.prior(), xs)
    q = post.quantile(SP.PRIOR_QUANTILE)
    return float(min(max(q, lo), hi)), float(q)


def select(closed: list[dict], open_entries: list[int], b: int, how: str) -> list[dict]:
    w = [t for t in closed if t["exit_ms"] < b and t["net_r"] > 0 and np.isfinite(t["mae_sigma"])]
    if how == "exit":
        return w
    if how == "cohort":
        c = min(open_entries) if open_entries else b
        return [t for t in w if t["entry_ms"] < c]
    if how == "week":
        wk = 7 * C.DAY_MS
        open_weeks = {(e + 3 * C.DAY_MS) // wk for e in open_entries}      # Monday-based weeks (epoch was a Thursday)
        return [t for t in w if (t["entry_ms"] + 3 * C.DAY_MS) // wk not in open_weeks]
    raise ValueError(how)


def replay_variant(st: dict, start_ms: int, end_ms: int, how: str, floor: float) -> dict:
    """gateaud.cap.replay with the winner selector and the floor as parameters (stop multiple = stop_k(cap in force))."""
    from ai_trader.agent.trend_sleeves import stop_k
    from ai_trader.research.gateaud import cap as GC
    from ai_trader.research.gateaud import common as G
    from ai_trader.risk import stop_posterior as SP

    steps = {s: GC.Stepper(s, st["data"][s], start_ms) for s in st["symbols"]}
    mons = G.mondays(start_ms, end_ms + 1)
    bounds = list(mons) + [end_ms]
    path = []
    cap = SP.PRIOR_CAP_SIGMA
    for b in bounds:
        k_now = stop_k(cap)
        for sp in steps.values():
            sp.advance(b, lambda _t, kk=k_now: kk)
        if b == end_ms and b not in mons:
            break
        closed = [t for sp in steps.values() for t in sp.trades if t["exit_ms"] < b]
        open_e = [int(sp.ets) for sp in steps.values() if sp.pos != 0]
        win = select(closed, open_e, b, how)
        cap, q = cap_from([t["mae_sigma"] for t in win], floor)
        n_exit = sum(1 for t in closed if t["net_r"] > 0 and np.isfinite(t["mae_sigma"]))
        path.append({"monday_ms": int(b), "n_winners": len(win), "n_winners_exit": n_exit, "n_closed": len(closed), "n_open": len(open_e), "cap": cap, "q90_predictive": q})
    trades = [t for sp in steps.values() for t in sp.trades]
    return {"trades": pl.DataFrame(trades) if trades else pl.DataFrame(), "path": path}


def stat_at(path: list[dict], trades: pl.DataFrame, truth: pl.DataFrame, monday_ms: int) -> dict:
    hit = next((p for p in path if p["monday_ms"] == monday_ms), None)
    if hit is None:
        return {"cap": None}
    tw = truth.filter((pl.col("entry_ms") < monday_ms) & (pl.col("net_r6") > 0)) if truth.height else truth
    q90 = float(np.quantile(tw["mae6_sigma"].to_numpy(), 0.9)) if tw.height >= 10 else float("nan")
    return {"monday": C.iso(monday_ms), "n_winners_input": hit["n_winners"], "n_winners_exit": hit["n_winners_exit"], "cap": hit["cap"], "truth_q90": q90,
            "truth_n": int(tw.height), "gap": q90 - hit["cap"] if math.isfinite(q90) else float("nan")}


def run() -> dict:
    from ai_trader.research.gateaud import cap as GC
    from ai_trader.research.gateaud import common as G

    st = load_stream_per_symbol()
    C.log(f"[stopcap] {len(st['symbols'])} symbols loaded")
    res = {"id": "D-STOPCAP-ORDER", "symbols": st["symbols"], "segments": {}}
    for seg, (lo, hi) in (("IS", G.CAP_IS), ("HO", G.CAP_HO)):
        base = replay_variant(st, lo, hi, "exit", 0.05)
        hit = next((p for p in base["path"] if p["n_winners"] >= G.CAP_N), base["path"][-1])
        mon_stat, mon_end = hit["monday_ms"], base["path"][-1]["monday_ms"]
        out = {"statistic_monday": C.iso(mon_stat), "end_monday": C.iso(mon_end), "variants": {}}
        for how in SELECTORS:
            for fl in FLOORS:
                rp = base if (how == "exit" and fl == 0.05) else replay_variant(st, lo, hi, how, fl)
                truth = GC.truth_walk(st, rp["trades"])
                caps = [p["cap"] for p in rp["path"]]
                below = sum(1 for c in caps if c < 4.0 / (1 - 0.01))
                out["variants"][f"{how}|{fl}"] = {
                    "at_statistic": stat_at(rp["path"], rp["trades"], truth, mon_stat), "at_end": stat_at(rp["path"], rp["trades"], truth, mon_end),
                    "cap_max": max(caps), "cap_min": min(caps), "weeks": len(caps), "weeks_cap_below_stopk_bind": below,
                    "trades": int(rp["trades"].height),
                    "path": [{"monday": C.iso(p["monday_ms"]), "cap": p["cap"], "n": p["n_winners"], "n_exit": p["n_winners_exit"], "open": p["n_open"]}
                             for p in rp["path"][:: max(1, len(rp["path"]) // 40)]]}
                C.log(f"[stopcap] {seg} {how}|{fl}: cap at stat {out['variants'][f'{how}|{fl}']['at_statistic'].get('cap')}, end {out['variants'][f'{how}|{fl}']['at_end'].get('cap')}")
        res["segments"][seg] = out
    a_is = res["segments"]["IS"]["variants"]["exit|0.05"]["at_statistic"]["cap"]
    a_ho = res["segments"]["HO"]["variants"]["exit|0.05"]["at_end"]["cap"]
    res["premise"] = {"IS_cap": a_is, "IS_gateaud": GATEAUD_IS_CAP, "HO_cap": a_ho, "HO_gateaud": GATEAUD_HO_CAP,
                      "ok": bool(abs(a_is - GATEAUD_IS_CAP) < 1e-9 and abs(a_ho - GATEAUD_HO_CAP) < 1e-9)}
    C.save("D-STOPCAP-ORDER.json", res)
    return res


if __name__ == "__main__":
    r = run()
    print("premise", r["premise"])
