"""O6FOMC per-coin build: implied / realised variance on every event and matched day, and the monetisation trades.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.o6fomc.build BTC|ETH
      -> data/research/o6fomc/days_<coin>.parquet    one row per (day): w(D+1), w(e2), RV(D), RV(D+1), fit provenance
         data/research/o6fomc/trades_<coin>.parquet  one row per (day, strategy, hedge): net P&L per execution mode (USD)

Decision time D 08:00 UTC; PIT surface = optw3.common.Ctx3.surface_for(D, 8) (fit on S(D, 07), else the latest fit of that
expiry ending within 24 h). Execution = the OPTW3 hierarchy (optw3.common.fills / tranche). Research only; no network.
"""

from __future__ import annotations

import sys
from datetime import date, timedelta

import numpy as np
import polars as pl

from ai_trader.research import optx_core as C
from ai_trader.research.o6fomc import events as EV
from ai_trader.research.optw1 import core as K1
from ai_trader.research.optw2 import books as B
from ai_trader.research.optw2 import surface as SF
from ai_trader.research.optw3 import common as CM

FIRST = {"BTC": date(2020, 1, 1), "ETH": date(2024, 11, 21)}
LAST = CM.LAST_EXPIRY - timedelta(days=1)          # D+1 expiry must settle inside the perp data (2026-12-18)
MODES = CM.MODES


def _guard_out(name: str):
    EV.OUT.mkdir(parents=True, exist_ok=True)
    p = EV.OUT / name
    CM._guard(p)
    return p


# ====================================================================== implied / realised variance of one day
def atm_w(sr: dict, S0: float, t0: int, e: date) -> tuple[float, float, float]:
    """(total ATM variance sigma^2 tau, sigma, tau) of expiry e at t0 on smile row sr (k = 0 vs the surface forward)."""
    tau = (B.exp_ms(e) - t0) / CM.YR_MS
    sig = float(np.asarray(SF.smile_iv(sr, 0.0)))
    return sig * sig * tau, sig, tau


def rv(path: np.ndarray) -> float:
    r = np.diff(np.log(np.asarray(path, float)))
    return float(np.sum(r * r))


def price_day(ctx: CM.Ctx3, D: date) -> dict | None:
    t0 = CM.ms_of(D, 8)
    S0 = ctx.S_at(t0)
    if S0 is None:
        return None
    surf = ctx.surface_for(D, 8) or {}
    e1 = D + timedelta(days=1)
    sr = surf.get(e1)
    rec: dict = {"day": D, "S0": S0, "has_e1": sr is not None}
    p = ctx.path(t0, 47)                           # opens t0 .. t0 + 49 h
    if p is None:
        p2 = ctx.path(t0, 23)
        rec["rv1"] = rv(p2[:25]) if p2 is not None else float("nan")
        rec["rv2"] = float("nan")
    else:
        rec["rv1"], rec["rv2"] = rv(p[:25]), rv(p[24:49])
    if sr is None or (sr.get("n_strikes") or 0) < 3:
        rec.update(ok=False)
        return rec
    w1, s1, tau1 = atm_w(sr, S0, t0, e1)
    rec.update(ok=bool(np.isfinite(w1) and w1 > 0), w1=w1, sig1=s1, tau1=tau1, fit_day=sr.get("day"), fit_hh=sr.get("hh"),
               n_strikes=sr.get("n_strikes"), rmse=sr.get("rmse"))
    later = sorted(e for e in surf if e > e1 and (surf[e].get("n_strikes") or 0) >= 3)
    if later:
        e2 = later[0]
        w2, s2, tau2 = atm_w(surf[e2], S0, t0, e2)
        rec.update(e2=e2, w2=w2, sig2=s2, tau2=tau2)
    return rec


# ====================================================================== monetisation trades
def _nearest(ks: np.ndarray, F: float) -> float:
    ks = np.asarray(ks, float)
    return float(ks[np.argmin(np.abs(ks - F))])


def straddle(ctx, ticks, marks, D: date, side: int, hedge: str | None, kind: str = "atm", entry: date | None = None) -> dict | None:
    """Short (side -1) / long (+1) straddle (kind 'atm') or 25-delta strangle ('d25') of expiry D+1 entered at entry 08:00
    (default D), 1x CAP notional per leg, held to settlement; OPTW3 tranche engine (BAND10 MCHASE hedge or none)."""
    entry = entry or D
    e = D + timedelta(days=1)
    t0 = CM.ms_of(entry, 8)
    S0 = ctx.S_at(t0)
    surf = ctx.surface_for(entry, 8) or {}
    if S0 is None or e not in surf:
        return None
    sr = surf[e]
    if kind == "atm":
        _, F, _ = B.leg_iv(sr, S0, S0, t0, e)
        K = _nearest(B.listed(ctx, entry, e, S0), F)
        legs = [{"cp": "C", "K": K, "e": e, "w": float(side)}, {"cp": "P", "K": K, "e": e, "w": float(side)}]
    else:
        Kc = B.strike_delta(ctx, sr, entry, e, S0, t0, 0.25, "C")
        Kp = B.strike_delta(ctx, sr, entry, e, S0, t0, -0.25, "P")
        legs = [{"cp": "C", "K": Kc, "e": e, "w": float(side)}, {"cp": "P", "K": Kp, "e": e, "w": float(side)}]
    r = CM.tranche(ctx, ticks, marks, legs, entry, 8, lambda lg, S: CM.CAP / S, hedge=hedge, exe="MCHASE", mark_off=8)
    if r is None:
        return None
    out = {k: r[k] for k in ("S0", "ST", "gross_mid", "opt_mid", "hedge_pnl", "hedge_cost", "funding", "dfee", "n_legs", "n_print",
                             "n_own_mark", "cross_bp_med", "lag_med", "debit_mid")}
    out.update({f"net_{m}": r[f"net_{m}"] for m in MODES})
    out.update({f"cost_{m}": r[f"cost_{m}"] for m in MODES})
    out["K"] = legs[0]["K"]
    out["iv0"] = float(np.mean([lg[4] for lg in r["legs"]]))
    return out


def calendar(ctx, ticks, marks, D: date, hedge: str | None = "BAND10") -> dict | None:
    """M3: sell the D+1 straddle (q1 = CAP / S0 per leg), buy the next-expiry straddle at the same strike, vega-matched at
    entry; the D+1 legs settle at D+1 08:00, the far legs are sold at D+1 08:00 by the execution hierarchy."""
    t0 = CM.ms_of(D, 8)
    e1 = D + timedelta(days=1)
    S0 = ctx.S_at(t0)
    surf = ctx.surface_for(D, 8) or {}
    if S0 is None or e1 not in surf:
        return None
    later = sorted(e for e in surf if e > e1 and (surf[e].get("n_strikes") or 0) >= 3)
    if not later:
        return None
    e2 = later[0]
    _, F1, _ = B.leg_iv(surf[e1], S0, S0, t0, e1)
    k1 = set(np.round(B.listed(ctx, D, e1, S0), 6))
    k2 = set(np.round(B.listed(ctx, D, e2, S0), 6))
    both = np.array(sorted(k1 & k2)) if (k1 & k2) else np.array(sorted(k1))
    K = _nearest(both, F1)
    t1 = CM.ms_of(e1, 8)
    S1 = ctx.S_at(t1)
    surf1 = ctx.surface_for(e1, 8) or {}
    ST1 = ctx.settle(e1)
    nh = 24
    path = ctx.path(t0, nh)
    if S1 is None or e2 not in surf1 or ST1 is None or path is None:
        return None
    st = {(e, cp): CM.leg_state(surf[e], S0, K, t0, e, cp) for e in (e1, e2) for cp in ("C", "P")}
    if not all(np.isfinite(s["sig"]) and s["mid"] > 0 for s in st.values()):
        return None
    q1 = -CM.CAP / S0
    v1 = st[(e1, "C")]["vega"] + st[(e1, "P")]["vega"]
    v2 = st[(e2, "C")]["vega"] + st[(e2, "P")]["vega"]
    q2 = CM.CAP / S0 * v1 / v2
    net = dict.fromkeys(MODES, 0.0)
    cost = dict.fromkeys(MODES, 0.0)
    gross_mid = 0.0
    kinds = []
    dl = np.zeros(nh)
    gm = np.zeros(nh)
    for (e, cp), s in st.items():
        q = q1 if e == e1 else q2
        side = 1 if q > 0 else -1
        f = CM.fills(ctx, ticks, marks, e, K, cp, side, t0, s, S0)
        kinds.append(f["hier_kind"])
        for m in MODES:
            net[m] += -q * f[m] - abs(q) * CM.fee(S0, f[m])
            cost[m] += q * (f[m] - f["mid"]) + abs(q) * CM.fee(S0, f[m])
        gross_mid += -q * f["mid"]
        if e == e1:
            iv_ = max(ST1 - K, 0.0) if cp == "C" else max(K - ST1, 0.0)
            for m in MODES:
                net[m] += q * iv_ - abs(q) * C.delivery_fee(ST1, iv_)
            gross_mid += q * iv_
        else:
            sx = CM.leg_state(surf1[e2], S1, K, t1, e2, cp)
            if not (np.isfinite(sx["sig"]) and sx["mid"] > 0):
                return None
            fx = CM.fills(ctx, ticks, marks, e2, K, cp, -side, t1, sx, S1)
            kinds.append(fx["hier_kind"])
            for m in MODES:
                net[m] += q * fx[m] - abs(q) * CM.fee(S1, fx[m])
                cost[m] += -q * (fx[m] - fx["mid"]) + abs(q) * CM.fee(S1, fx[m])
            gross_mid += q * fx["mid"]
        a, b_ = K1.leg_greeks(path[:nh], K, s["sig"], (CM.ms_of(e, 8) - t0) / CM.H_MS, cp)
        dl += q * a
        gm += q * b_
    hp = hc = fu = 0.0
    if hedge:
        fb, fs = ctx.flags(t0, nh + 1)
        iv_ref = float(np.mean([s["sig"] for s in st.values()]))
        hd = B.hedge_arrays(path, dl, gm, iv_ref, max(abs(q1), abs(q2)), ctx.coin, hedge, "MCHASE", fb, fs)
        f_ = B.funding_hourly(hd["pos"], path, t0, ctx.f_ms, ctx.f_rate, nh)
        hp, hc, fu = float(hd["pnl"].sum()), float(hd["cost"].sum()), float(f_.sum())
    out = {"S0": S0, "ST": ST1, "K": K, "e2": e2, "q2_over_q1": q2 / abs(q1), "gross_mid": gross_mid + hp, "hedge_pnl": hp,
           "hedge_cost": hc, "funding": fu, "n_legs": len(kinds), "n_print": sum(k == "print" for k in kinds),
           "iv0": float(np.mean([s["sig"] for s in st.values()]))}
    for m in MODES:
        out[f"net_{m}"] = net[m] + hp - hc - fu
        out[f"cost_{m}"] = cost[m]
    return out


# ====================================================================== OPTW3 Ctx3 ext-smile fix (local, see diary mistake entry)
def fix_ext(ctx: CM.Ctx3) -> int:
    """optw3.common.Ctx3 adds the SVIX tick-built ext smiles with `if key not in self.surf`, evaluated per ROW: only the first
    expiry of each ext (day, hh) snapshot is kept. Here every expiry of the ext snapshots after the OPTW2 surface end
    (SF.LAST[coin]) is added; OPTW2 snapshots are untouched. Returns the number of expiry rows added."""
    ext = SF.OUT.parent / "svix" / f"ext_{ctx.coin}_smiles.parquet"
    if not ext.exists():
        return 0
    n = 0
    for r in pl.read_parquet(ext).iter_rows(named=True):
        key = (r["day"], int(r["hh"]))
        if r["day"] > SF.LAST[ctx.coin] and r["expiry"] not in ctx.surf.get(key, {}):
            ctx.surf.setdefault(key, {})[r["expiry"]] = r
            if key not in ctx._keys_by_day.get(r["day"], []):
                ctx._keys_by_day.setdefault(r["day"], []).append(key)
            n += 1
    ctx._sf_cache.clear()
    return n


# ====================================================================== driver
def day_sets(coin: str) -> tuple[list[date], dict[date, list[date]], dict[date, list[date]]]:
    sched, every = EV.schedule()
    evs = [d for d, _ in sched if FIRST[coin] <= d <= LAST]
    mt = {d: [m for m in EV.matched_days(d, every) if FIRST[coin] <= m <= LAST] for d in evs}
    mp = {d: [m for m in EV.matched_days(d, every, EV.PIT_WEEKS) if FIRST[coin] <= m <= LAST] for d in evs}
    return evs, mt, mp


def build(coin: str) -> None:
    ctx = CM.Ctx3(coin)
    print(coin, "ext expiry rows added", fix_ext(ctx), flush=True)
    ticks = CM.Ticks(coin)
    marks = CM.Marks(coin, hours=(7,))
    evs, mt, mp = day_sets(coin)
    days = sorted(set(evs) | {m for v in mt.values() for m in v} | {m for v in mp.values() for m in v})
    is_ev = set(evs)
    prow, trow = [], []
    for i, D in enumerate(days):
        pr = price_day(ctx, D)
        if pr is None:
            continue
        pr["is_event"] = D in is_ev
        prow.append(pr)
        if not pr.get("ok"):
            continue
        specs = [("M1", -1, "BAND10", "atm", None), ("M1", -1, None, "atm", None), ("M1b", 1, "BAND10", "atm", None),
                 ("M1b", 1, None, "atm", None), ("STR25", -1, "BAND10", "d25", None), ("M1_2D", -1, "BAND10", "atm", D - timedelta(days=1))]
        for name, side, hedge, kind, entry in specs:
            r = straddle(ctx, ticks, marks, D, side, hedge, kind, entry)
            if r is not None:
                trow.append({"day": D, "strat": name, "hedge": hedge or "none", "is_event": D in is_ev, **r})
        if D in is_ev:
            for hedge in ("BAND10", None):
                r = calendar(ctx, ticks, marks, D, hedge)
                if r is not None:
                    trow.append({"day": D, "strat": "M3", "hedge": hedge or "none", "is_event": True, **r})
        if i % 50 == 0:
            print(coin, i, len(days), D, flush=True)
    pl.DataFrame(prow, infer_schema_length=None).write_parquet(_guard_out(f"days_{coin}.parquet"))
    pl.DataFrame(trow, infer_schema_length=None).write_parquet(_guard_out(f"trades_{coin}.parquet"))
    print(coin, "days", len(prow), "trades", len(trow), flush=True)


if __name__ == "__main__":
    build(sys.argv[1])
