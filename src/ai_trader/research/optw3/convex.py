"""OPTW3 O8 convex trend (family OPTW3-O8): the spec A BTC / ETH trend trades (FUNDR A0 re-walk) expressed with vertical option
spreads instead of perps, same entry / exit times, rolls 2 days before expiry, execution hierarchy at the trade times, daily
marks at 00:00 UTC. Both the actual side and the flipped side are simulated (random-sign placebo), for 9 neighbourhood cells.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name optw3_o8 -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.optw3.convex BTC|ETH
      -> data/research/optw3/o8_<coin>_trades.parquet (one row per trade x cell x side: R per mode, rolls, print share)
         data/research/optw3/o8_<coin>_daily.parquet  (trade x cell x side x day: R per mode; perp daily R per trade x side)
"""

from __future__ import annotations

import math
import sys
import time
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research import optx_core as C
from ai_trader.research.optw2 import books as B
from ai_trader.research.optw3 import common as CM

STRUCTS = ("S25", "S40_15", "ATM")
MIN_DTE = (14, 28, 56)
OPT_START = {"BTC": date(2021, 1, 8), "ETH": date(2024, 11, 22)}
PMODES = ("hier", "model", "model14")
EPOCH_ORD = date(1970, 1, 1).toordinal()


def perp_trades(coin: str) -> tuple[list[dict], dict]:
    """FUNDR A0 re-walk of spec A for <coin>USDT: trades (closed + open) with per-trade daily R for the actual and the flipped
    side (flipped: side -s, stop mirrored at the same distance, same exit time and price; costs and funding re-applied)."""
    from ai_trader.research.fundr import book as FB
    from ai_trader.research.fundr import crypto as FC

    d = FC.coin_inputs(f"{coin}USDT")
    c_in, c_out, c_rs = FC.costs()
    w = FB.walk_gated(d["cms"], d["cl"], d["s"], d["sig"], d["path"])
    items = [(t, True) for t in w["trades"]] + ([(w["open"], False)] if w["open"] else [])
    out = []
    for tr, closed in items:
        rec = {"side": tr["side"], "entry_ms": int(tr["entry_ms"]), "closed": closed}
        for nm, sd in (("act", 1), ("flip", -1)):
            t2 = dict(tr)
            if sd < 0:
                t2["side"] = -tr["side"]
                t2["stop"] = 2 * tr["entry"] - tr["stop"]
            if closed:
                dd, rows = FB.trade_book([t2], None, d["cms"], d["cl"], c_in, c_out, c_rs, d["f_ev"], d["f_rate"])
            else:
                dd, rows = FB.trade_book([], t2, d["cms"], d["cl"], c_in, c_out, c_rs, d["f_ev"], d["f_rate"])
            rec[f"r_{nm}"] = float(rows[0]["r"])
            rec[f"daily_{nm}"] = dict(dd["pnl"])
            rec["exit_ms"] = int(rows[0]["exit_ms"])
        out.append(rec)
    return out, {"n": len(out)}


def pick_legs(ctx: CM.Ctx3, t: int, S: float, side: int, struct: str, min_dte: int) -> list[dict] | None:
    ls = ctx.latest_surface(t)
    if ls is None:
        return None
    surf, end = ls
    d_fit = datetime.fromtimestamp((end - 1) / 1000, UTC).date()
    cands = [e for e in surf if (CM.ms_of(e, 8) - t) / CM.DAY_MS >= min_dte]
    if not cands:
        return None
    e = min(cands, key=lambda x: CM.ms_of(x, 8))
    sr = surf[e]
    cp = "C" if side > 0 else "P"
    sg = 1.0 if side > 0 else -1.0
    if struct == "S25":
        kl, ks = B.strike_atm(ctx, sr, d_fit, e, S, t), B.strike_delta(ctx, sr, d_fit, e, S, t, sg * 0.25, cp)
    elif struct == "S40_15":
        kl, ks = B.strike_delta(ctx, sr, d_fit, e, S, t, sg * 0.40, cp), B.strike_delta(ctx, sr, d_fit, e, S, t, sg * 0.15, cp)
    else:
        kl, ks = B.strike_atm(ctx, sr, d_fit, e, S, t), None
    legs = [{"cp": cp, "K": kl, "e": e, "q": 1.0}]
    if ks is not None:
        if ks == kl:
            return None
        legs.append({"cp": cp, "K": ks, "e": e, "q": -1.0})
    return legs


def _state(ctx: CM.Ctx3, lg: dict, t: int, S: float, prev: float | None) -> dict | None:
    ls = ctx.latest_surface(t)
    if ls is not None and lg["e"] in ls[0]:
        st = CM.leg_state(ls[0][lg["e"]], S, lg["K"], t, lg["e"], lg["cp"])
        if np.isfinite(st["sig"]) and st["sig"] > 0:
            return st
    if prev is None:
        return None
    tau = (CM.ms_of(lg["e"], 8) - t) / CM.YR_MS
    if tau <= 0:
        iv_ = max(S - lg["K"], 0.0) if lg["cp"] == "C" else max(lg["K"] - S, 0.0)
        return {"sig": prev, "F": S, "tau": 0.0, "mid": iv_, "delta": 0.0, "gamma": 0.0, "vega": 0.0}
    sgn = 1.0 if lg["cp"] == "C" else -1.0
    from ai_trader.research.opx_surface import b76

    px, dl, gm, vg = (float(np.asarray(x)) for x in b76(S, lg["K"], tau, prev, sgn))
    return {"sig": prev, "F": S, "tau": tau, "mid": px, "delta": dl, "gamma": gm, "vega": vg}


def trade_fill(ctx, ticks, marks, legs: list[dict], t: int, S: float, opening: bool) -> tuple[dict, float, int, int] | None:
    """Cash flow per mode of opening (pay) or closing (receive) the legs at t; mid value; prints; legs."""
    cash = dict.fromkeys(PMODES, 0.0)
    vmid, npr = 0.0, 0
    for lg in legs:
        st = _state(ctx, lg, t, S, lg.get("sig"))
        if st is None:
            return None
        lg["sig"] = st["sig"]
        side = int(np.sign(lg["q"])) * (1 if opening else -1)       # +1 buy
        f = CM.fills(ctx, ticks, marks, lg["e"], lg["K"], lg["cp"], side, t, st, S)
        vmid += lg["q"] * f["mid"]
        npr += f["hier_kind"] == "print"
        for m in PMODES:
            px = f[m]
            cash[m] += -side * abs(lg["q"]) * px - abs(lg["q"]) * C.option_fee(S, px)
    return cash, vmid, npr, len(legs)


def value_mid(ctx, legs: list[dict], t: int, S: float) -> float:
    v = 0.0
    for lg in legs:
        st = _state(ctx, lg, t, S, lg.get("sig"))
        if st is None:
            return float("nan")
        lg["sig"] = st["sig"]
        v += lg["q"] * st["mid"]
    return v


def sim_trade(ctx, ticks, marks, coin: str, side: int, t_e: int, t_x: int, struct: str, min_dte: int) -> dict | None:
    S = ctx.S_at(t_e)
    if S is None:
        return None
    legs = pick_legs(ctx, t_e, S, side, struct, min_dte)
    if legs is None:
        return None
    r = trade_fill(ctx, ticks, marks, legs, t_e, S, True)
    if r is None:
        return None
    cash, vmid, npr, nleg = r
    D0 = {m: -cash[m] for m in PMODES}
    pts = [(t_e, {m: cash[m] + vmid for m in PMODES})]
    n_roll = 0
    last_S = S
    b = CM.ms_of(datetime.fromtimestamp(t_e / 1000, UTC).date() + timedelta(days=1), 0)
    events = []
    while b < t_x:
        events.append((b, "mark"))
        b += CM.DAY_MS
    t_roll = CM.ms_of(legs[0]["e"] - timedelta(days=2), 8)
    while True:
        roll_due = t_roll < t_x and t_roll > t_e
        evs = sorted([x for x in events if x[0] > pts[-1][0]] + ([(t_roll, "roll")] if roll_due else []) + [(t_x, "exit")])
        done = False
        for tt, kind in evs:
            Sb = ctx.S_at(tt)
            if Sb is None and ticks is not None:
                Sb = ticks.index_at(tt)
            if Sb is None:
                Sb = last_S
            last_S = Sb
            if kind == "mark":
                v = value_mid(ctx, legs, tt, Sb)
                if np.isfinite(v):
                    pts.append((tt, {m: cash[m] + v for m in PMODES}))
            elif kind == "roll":
                rr = trade_fill(ctx, ticks, marks, legs, tt, Sb, False)
                if rr is None:
                    v = value_mid(ctx, legs, tt, Sb)
                    pts.append((tt, {m: cash[m] + (v if np.isfinite(v) else 0.0) for m in PMODES}))
                    return _finish(pts, D0, npr, nleg, n_roll, legs_after_exit=True)
                for m in PMODES:
                    cash[m] += rr[0][m]
                npr += rr[2]
                nleg += rr[3]
                new = pick_legs(ctx, tt, Sb, side, struct, min_dte)
                if new is None:
                    pts.append((tt, dict(cash)))
                    return _finish(pts, D0, npr, nleg, n_roll, legs_after_exit=True)
                ro = trade_fill(ctx, ticks, marks, new, tt, Sb, True)
                if ro is None:
                    pts.append((tt, dict(cash)))
                    return _finish(pts, D0, npr, nleg, n_roll, legs_after_exit=True)
                for m in PMODES:
                    cash[m] += ro[0][m]
                npr += ro[2]
                nleg += ro[3]
                legs = new
                n_roll += 1
                pts.append((tt, {m: cash[m] + ro[1] for m in PMODES}))
                t_roll = CM.ms_of(legs[0]["e"] - timedelta(days=2), 8)
                break
            else:
                rx = trade_fill(ctx, ticks, marks, legs, tt, Sb, False)
                if rx is None:
                    v = value_mid(ctx, legs, tt, Sb)
                    rx = ({m: v for m in PMODES}, v, 0, 0)
                for m in PMODES:
                    cash[m] += rx[0][m]
                npr += rx[2]
                nleg += rx[3]
                pts.append((tt, dict(cash)))
                done = True
                break
        if done:
            return _finish(pts, D0, npr, nleg, n_roll)
        if not evs:
            return None


def _finish(pts, D0, npr, nleg, n_roll, legs_after_exit: bool = False) -> dict:
    out = {"n_print": npr, "n_leg_fills": nleg, "n_roll": n_roll, "D0_hier": D0["hier"], "aborted_roll": legs_after_exit}
    for m in PMODES:
        if not (D0[m] > 0):
            return None
        out[f"R_{m}"] = pts[-1][1][m] / D0[m]
        daily: dict = {}
        prev = 0.0
        for tt, w in pts:
            dd = CM.day_of(tt - 1, 0)
            daily[dd] = daily.get(dd, 0.0) + (w[m] - prev) / D0[m]
            prev = w[m]
        out[f"daily_{m}"] = daily
    return out


def build(coin: str) -> None:
    t_start = time.time()
    perp, _ = perp_trades(coin)
    print(f"{coin} perp trades {len(perp)} {time.time() - t_start:.0f}s", flush=True)
    ctx = CM.Ctx3(coin)
    ticks, marks = CM.Ticks(coin), CM.Marks(coin)
    trows, drows = [], []
    for i, p in enumerate(perp):
        for nm in ("act", "flip"):
            for dd, v in p[f"daily_{nm}"].items():
                drows.append((coin, i, "PERP", nm, EPOCH_ORD + int(dd), float(v), float(v), float(v)))
        trows.append({"coin": coin, "trade": i, "cell": "PERP", "sidek": "act", "side": p["side"], "entry_ms": p["entry_ms"], "exit_ms": p["exit_ms"],
                      "closed": p["closed"], "R_hier": p["r_act"], "R_model": p["r_act"], "R_model14": p["r_act"], "R_flip": p["r_flip"]})
        ed = datetime.fromtimestamp(p["entry_ms"] / 1000, UTC).date()
        if ed < OPT_START[coin]:
            continue
        for struct in STRUCTS:
            for md in MIN_DTE:
                for nm, sd in (("act", p["side"]), ("flip", -p["side"])):
                    try:
                        r = sim_trade(ctx, ticks, marks, coin, sd, p["entry_ms"], p["exit_ms"], struct, md)
                    except (ValueError, ZeroDivisionError, KeyError, IndexError) as ex:
                        print(f"skip {coin} {i} {struct} {md} {nm}: {type(ex).__name__} {ex}", flush=True)
                        r = None
                    cell = f"{struct}_{md}"
                    if r is None:
                        trows.append({"coin": coin, "trade": i, "cell": cell, "sidek": nm, "side": sd, "entry_ms": p["entry_ms"], "exit_ms": p["exit_ms"],
                                      "closed": p["closed"], "missing": True})
                        continue
                    trows.append({"coin": coin, "trade": i, "cell": cell, "sidek": nm, "side": sd, "entry_ms": p["entry_ms"], "exit_ms": p["exit_ms"],
                                  "closed": p["closed"], "missing": False, **{k: v for k, v in r.items() if not k.startswith("daily_")}})
                    days = sorted(set().union(*[set(r[f"daily_{m}"]) for m in PMODES]))
                    for dd in days:
                        drows.append((coin, i, cell, nm, dd.toordinal(), *(float(r[f"daily_{m}"].get(dd, 0.0)) for m in PMODES)))
        if i % 20 == 0:
            print(f"{coin} trade {i}/{len(perp)} {time.time() - t_start:.0f}s", flush=True)
    CM.save(pl.DataFrame(trows, infer_schema_length=None), f"o8_{coin}_trades.parquet")
    dl = pl.DataFrame(drows, schema=["coin", "trade", "cell", "sidek", "dord", "r_hier", "r_model", "r_model14"], orient="row")
    CM.save(dl, f"o8_{coin}_daily.parquet")
    print(f"{coin} O8 done {time.time() - t_start:.0f}s", flush=True)
    _ = math


if __name__ == "__main__":
    build(sys.argv[1])
