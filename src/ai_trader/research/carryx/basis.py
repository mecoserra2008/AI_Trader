"""CARRYX round 3a: cash-and-carry on Bybit inverse quarterly futures (H-CARRYX-13..16, D-CARRYX-2; CARRYX_r3.yaml).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name carryx_basis -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.carryx.basis --seg is      # or ho

Trade, per coin (BTC, ETH; half of the sleeve's capital each): buy q = N / F0 coins spot and short N USD of the inverse
quarterly future at F0. The coins are the future's collateral, so the position cannot be liquidated (the short's largest
coin loss, as F -> inf, is N / F0 = q) and needs no other capital. USD value V_t = N S_t / F_t, so the return to expiry is
(S_T / F_T) / (S_0 / F_0) - 1 = F_0 / S_0 - 1 at convergence. The payer is the term premium: buyers of dated futures paying
above spot for leveraged long exposure.
  decision  daily at 00:00 UTC on the 00:00 closes, filled at the 01:00 closes (spot and future); flat coins only;
  contract  the listed quarterly (fresh 01:00 bar with volume) with 14 <= tau <= 200 days to expiry and the highest net
            annualised basis nb = (ln(F / S) - c_rt) x 365 / tau;  enter iff nb > h;
  hold      to expiry (08:00 UTC on the last Friday of the quarter): spot sold at the 08:00 close, the future settles at its
            delivery price (the zero-volume bar opening at expiry, else the last close);
  costs     c_rt = 2 x (spot fee 10 bp + spot tier 1 / 3 / 8 bp by 30-day median spot turnover >= 50 M / 5 M / else)
            + future taker 5.5 bp + future tier 2 / 6 / 16 bp (30-day median daily USD volume of the contract >= 100 M / 20 M /
            else) + delivery fee 5 bp (assumed; conservative);
  P&L       daily marks at the 01:00 closes; return on the coin's capital; idle capital earns 0 (excess over cash also
            reported: r - TB3MS / 365, the previous month's value).
USDT is taken as USD (the spot leg is BTCUSDT / ETHUSDT; the future is USD-denominated): a USDT de-peg is unhedged (disclosed).
Grid h in {0, 5 %, 10 %}, primary h = 0. Placebos: the decision on the basis 30 days earlier (stale); always-on (h = -inf).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.carryx import xs as X

ROOT = X.ROOT
FUT = ROOT / "data" / "research" / "carryx" / "futures_1h"
SPOT = (ROOT / "data" / "research" / "carry" / "raw" / "spot_1h", ROOT / "data" / "research" / "carry" / "forward" / "raw" / "spot_1h")
H, DAY = 3_600_000, 86_400_000
EPOCH = date(1970, 1, 1)
CUT_D = (date(2026, 7, 1) - EPOCH).days
SPOT_FEE, FUT_TAKER, DELIVERY = 10e-4, 5.5e-4, 5e-4
SPOT_TIERS = ((50e6, 1e-4), (5e6, 3e-4), (0.0, 8e-4))
FUT_TIERS = ((100e6, 2e-4), (20e6, 6e-4), (0.0, 16e-4))
TAU_MIN, TAU_MAX = 14, 200
GRID = {"h0": 0.0, "h5": 0.05, "h10": 0.10}
PRIMARY = "h0"
COINS = ("BTC", "ETH")
FIRST_DAY = date(2021, 8, 5)        # spot cache starts 2021-07-05; 30 days for the turnover tiers
LAST_DAY = date(2026, 12, 25)
N_TRIALS = 70


def _tier(v: float, tiers) -> float:
    for lo, c in tiers:
        if v >= lo:
            return c
    return tiers[-1][1]


def load_spot(coin: str) -> dict:
    parts = [pl.read_parquet(d / f"{coin}USDT.parquet", columns=["ts", "close", "turnover"]) for d in SPOT if (d / f"{coin}USDT.parquet").is_file()]
    s = pl.concat(parts).unique("ts", keep="first").sort("ts")
    ts = s["ts"].to_numpy()
    return {"ts": ts, "close": s["close"].to_numpy(), "turn": s["turnover"].to_numpy()}


def load_futures(coin: str) -> list[dict]:
    out = []
    for f in sorted(glob.glob(str(FUT / f"{coin}USD*.parquet"))):
        d = pl.read_parquet(f).unique("ts", keep="last").sort("ts")
        exp = int(d["expiry_ms"][0])
        d = d.filter(pl.col("ts") <= exp)
        settle = d.filter(pl.col("ts") == exp)
        live = d.filter(pl.col("ts") + H <= exp)
        out.append({"sym": os.path.basename(f)[:-8], "exp": exp, "ts": live["ts"].to_numpy(), "close": live["close"].to_numpy(),
                    "vol": live["volume"].to_numpy(), "settle": float(settle["close"][0]) if settle.height else float(live["close"][-1])})
    return out


def _at(ts: np.ndarray, x: np.ndarray, t: int) -> float:
    """Close of the bar opening at t (its close is at t + 1h); NaN if missing."""
    i = np.searchsorted(ts, t)
    return float(x[i]) if i < len(ts) and ts[i] == t else float("nan")


def _med30(ts: np.ndarray, x: np.ndarray, t: int) -> float:
    """Median daily sum of x over the 30 UTC days before t."""
    lo = np.searchsorted(ts, t - 30 * DAY)
    hi = np.searchsorted(ts, t)
    if hi - lo < 24:
        return float("nan")
    d = (ts[lo:hi] // DAY)
    return float(np.median(np.bincount(d - d.min(), weights=x[lo:hi])[np.unique(d - d.min())]))


def tbill() -> dict[int, float]:
    """day index -> TB3MS / 100 of the previous calendar month (point in time)."""
    from ai_trader.storage.lake import Lake

    f = Lake().read_asof("alt_series", datetime(2026, 12, 26, tzinfo=UTC), filters={"source": "fred", "series_id": "TB3MS"})
    f = f.select(pl.col("event_ts").dt.date().alias("d"), pl.col("value").cast(pl.Float64)).sort("d")
    m = {(r[0].year, r[0].month): r[1] / 100 for r in f.iter_rows()}
    out, last = {}, 0.0
    for di in range((FIRST_DAY - EPOCH).days, (LAST_DAY - EPOCH).days + 1):
        dd = EPOCH + timedelta(days=di)
        pm = (dd.year - (dd.month == 1), 12 if dd.month == 1 else dd.month - 1)
        last = m.get(pm, last)
        out[di] = last
    return out


def simulate_coin(coin: str, h: float, stale_days: int = 0, sp=None, futs=None) -> dict:
    sp = sp or load_spot(coin)
    futs = futs or load_futures(coin)
    d0, d1 = (FIRST_DAY - EPOCH).days, (LAST_DAY - EPOCH).days
    days = np.arange(d0, d1 + 1)
    r = np.zeros(len(days))
    held = np.zeros(len(days), bool)
    pos = None
    eps = []
    V = 1.0
    for i, di in enumerate(days):
        t01 = int(di) * DAY            # bar opening 00:00 closes at 01:00 (execution); bar opening 23:00 closes at 00:00 (signal)
        v_prev = V
        settled = False
        if pos is not None:
            k = pos["k"]
            if t01 + H >= futs[k]["exp"]:                    # expiry today (08:00): settle
                s_T = _at(sp["ts"], sp["close"], futs[k]["exp"] - H)
                if not np.isfinite(s_T):
                    s_T = float(sp["close"][np.searchsorted(sp["ts"], futs[k]["exp"]) - 1])
                f_T = futs[k]["settle"]
                V = pos["V0"] * (s_T / f_T) / (pos["s0"] / pos["f0"]) * (1 - pos["c_exit"])
                eps.append({"sym": futs[k]["sym"], "t_in": pos["day"], "t_out": int(di), "tau": pos["tau"], "nb_entry": pos["nb"],
                            "ret": V / pos["W0"] - 1})
                pos = None
                settled = True
            else:
                s, f = _at(sp["ts"], sp["close"], t01), _at(futs[k]["ts"], futs[k]["close"], t01)
                if np.isfinite(s) and np.isfinite(f):
                    V = pos["V0"] * (s / f) / (pos["s0"] / pos["f0"])
                held[i] = True
        if pos is None and not settled:
            ts_sig = t01 - H - stale_days * DAY             # bar closing at 00:00 (minus the placebo lag)
            s_sig = _at(sp["ts"], sp["close"], ts_sig)
            s_ex = _at(sp["ts"], sp["close"], t01)
            best = None
            if np.isfinite(s_sig) and np.isfinite(s_ex):
                c_spot = SPOT_FEE + _tier(_med30(sp["ts"], sp["turn"], t01), SPOT_TIERS)
                for k, F in enumerate(futs):
                    tau = (F["exp"] - (t01 + H)) / DAY
                    if not (TAU_MIN <= tau <= TAU_MAX):
                        continue
                    f_sig = _at(F["ts"], F["close"], ts_sig)
                    f_ex = _at(F["ts"], F["close"], t01)
                    j = np.searchsorted(F["ts"], t01)
                    if not (np.isfinite(f_sig) and np.isfinite(f_ex)) or j >= len(F["ts"]) or F["vol"][j] <= 0:
                        continue
                    mv = _med30(F["ts"], F["vol"], t01)
                    c_fut = FUT_TAKER + _tier(mv if np.isfinite(mv) else 0.0, FUT_TIERS)
                    c_rt = 2 * c_spot + c_fut + DELIVERY
                    nb = (math.log(f_sig / s_sig) - c_rt) * 365 / (tau + stale_days)
                    if best is None or nb > best[0]:
                        best = (nb, k, tau, c_spot, c_fut, f_ex)
            if best is not None and best[0] > h:
                nb, k, tau, c_spot, c_fut, f_ex = best
                W0 = V
                V0 = V * (1 - c_spot - c_fut)
                pos = {"k": k, "s0": s_ex, "f0": f_ex, "V0": V0, "W0": W0, "c_exit": c_spot + DELIVERY, "day": int(di), "tau": tau, "nb": nb}
                V = V0
                held[i] = True
        r[i] = V / v_prev - 1
    return {"days": days, "r": r, "held": held, "episodes": eps}


def describe(seg: str) -> dict:
    """D-CARRYX-2: annualised basis ln(F / S) x 365 / tau of the contract nearest 90 days, daily at 01:00, by coin and year,
    with the share above its own cost hurdle and the realised mean annualised perp funding over the same horizon."""
    dl = X.panel("L")
    out = {}
    for coin in COINS:
        sp, futs = load_spot(coin), load_futures(coin)
        j = dl.syms.index(f"{coin}USDT")
        fts, frt = dl.fund[f"{coin}USDT"]
        rows = []
        for di in range((FIRST_DAY - EPOCH).days, (LAST_DAY - EPOCH).days + 1):
            t = di * DAY
            s = _at(sp["ts"], sp["close"], t)
            if not np.isfinite(s):
                continue
            cands = [(abs((F["exp"] - t) / DAY - 90), F) for F in futs if TAU_MIN <= (F["exp"] - t - H) / DAY <= TAU_MAX]
            if not cands:
                continue
            F = min(cands, key=lambda c: c[0])[1]
            f = _at(F["ts"], F["close"], t)
            if not np.isfinite(f):
                continue
            tau = (F["exp"] - t - H) / DAY
            ab = math.log(f / s) * 365 / tau
            m = (fts > t) & (fts <= F["exp"])
            ivl = np.r_[8.0, np.clip(np.diff(fts) / H, 1, 8)][m]
            fund = float(np.mean(frt[m] * 8760 / ivl)) if m.any() else float("nan")
            rows.append((di, ab, tau, fund))
        a = np.array(rows)
        sel = a[:, 0] < CUT_D if seg == "IS" else a[:, 0] >= CUT_D
        a = a[sel]
        yrs = np.array([(EPOCH + timedelta(days=int(x))).year for x in a[:, 0]])
        ok = np.isfinite(a[:, 3])
        out[coin] = {"days": int(len(a)), "basis_ann_mean": float(a[:, 1].mean()), "basis_ann_median": float(np.median(a[:, 1])),
                     "share_basis_ann_gt_5pct": float((a[:, 1] > 0.05).mean()), "share_negative": float((a[:, 1] < 0).mean()),
                     "realised_funding_ann_mean_same_horizon": float(a[ok, 3].mean()) if ok.any() else None,
                     "basis_minus_funding_mean": float((a[ok, 1] - a[ok, 3]).mean()) if ok.any() else None,
                     "by_year": {str(y): {"basis_ann_mean": float(a[yrs == y, 1].mean()), "funding_ann_mean": float(np.nanmean(a[yrs == y, 3]))}
                                 for y in sorted(set(yrs.tolist()))}}
    return out


def run(seg: str) -> dict:
    segs = ("IS",) if seg == "is" else ("IS", "HO")
    data = {c: (load_spot(c), load_futures(c)) for c in COINS}
    rf = tbill()
    res = {"cells": {}, "placebo": {}, "per_coin": {}}

    def sleeve(h, stale=0):
        out = {c: simulate_coin(c, h, stale, *data[c]) for c in COINS}
        days = out[COINS[0]]["days"]
        r = 0.5 * out["BTC"]["r"] + 0.5 * out["ETH"]["r"]
        return days, r, out

    def seg_m(days, sg):
        lo = (FIRST_DAY - EPOCH).days
        return (days >= lo) & (days < CUT_D) if sg == "IS" else (days >= CUT_D) & (days <= (LAST_DAY - EPOCH).days)

    keep = {}
    for k, h in GRID.items():
        days, r, out = sleeve(h)
        keep[k] = (days, r, out)
        exc = r - np.array([rf[int(d)] for d in days]) / 365
        cell = {}
        for sg in segs:
            m = seg_m(days, sg)
            eps = [e for c in COINS for e in out[c]["episodes"] if seg_m(np.array([e["t_out"]]), sg)[0]]
            cell[sg] = {"net": X.stats(r[m], days[m]), "excess_over_tbill": X.stats(exc[m]), "time_in_market": float(np.mean([out[c]["held"][m].mean() for c in COINS])),
                        "episodes_closed": len(eps), "episodes_positive": sum(1 for e in eps if e["ret"] > 0),
                        "episode_ret_mean": float(np.mean([e["ret"] for e in eps])) if eps else None,
                        "episode_ann_mean": float(np.mean([e["ret"] * 365 / max(e["t_out"] - e["t_in"], 1) for e in eps])) if eps else None,
                        "nb_entry_mean": float(np.mean([e["nb_entry"] for e in eps])) if eps else None,
                        "entries_per_year": len(eps) / (m.sum() / 365) if m.any() else None, "tbill_mean": float(np.mean([rf[int(d)] for d in days[m]]))}
            if k == PRIMARY:
                from scipy.stats import binomtest

                cell[sg]["episodes_binom_p"] = float(binomtest(cell[sg]["episodes_positive"], max(len(eps), 1), 0.5, alternative="greater").pvalue) if eps else None
                for c in COINS:
                    res["per_coin"].setdefault(c, {})[sg] = X.stats(out[c]["r"][m], days[m])
        res["cells"][k] = cell
        print(k, {sg: (round(cell[sg]["net"]["ann_ret"], 4), round(cell[sg]["net"]["sharpe"], 2), cell[sg]["episodes_closed"]) for sg in segs}, flush=True)
    for nm, h, st in (("stale30", GRID[PRIMARY], 30), ("always_on", -1e9, 0)):
        days, r, out = sleeve(h, st)
        res["placebo"][nm] = {sg: X.stats(r[seg_m(days, sg)]) for sg in segs}
    days, r, out = keep[PRIMARY]
    res["episodes"] = [dict(e, coin=c) for c in COINS for e in out[c]["episodes"]]
    from scipy.stats import kurtosis, skew

    m = seg_m(days, "IS")
    srs = [keep[k][1][m].mean() / keep[k][1][m].std(ddof=1) for k in keep]
    x = r[m]
    res["dsr_IS"] = {"n_trials": N_TRIALS, "var_sr_day": float(np.var(srs, ddof=1)),
                     "dsr": X.dsr(x.mean() / x.std(ddof=1), len(x), N_TRIALS, max(float(np.var(srs, ddof=1)), 1e-6), float(skew(x)), float(kurtosis(x, fisher=False)))}
    res["neighbourhood"] = {sg: {"cells_excess_pos": sum(1 for k in keep if (keep[k][1][seg_m(days, sg)] - np.array([rf[int(d)] for d in days[seg_m(days, sg)]]) / 365).mean() > 0),
                                 "cells": len(keep)} for sg in segs}
    res["describe"] = {sg: describe(sg) for sg in segs}
    pl.DataFrame({"day": days, "net": r}).write_parquet(X.XOUT / f"basis_primary_{seg}.parquet")
    (X.XOUT / f"basis_results_{seg}.json").write_text(json.dumps(res, indent=1, default=X._js), encoding="utf-8")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="carryx.basis")
    ap.add_argument("--seg", default="is", choices=["is", "ho"])
    run(ap.parse_args().seg)
