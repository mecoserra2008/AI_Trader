"""OPX retest: the folder's C2h (10-delta 7D BTC short strangle, Fri 08:00, daily 08:00 perp hedge, stop at mid >= 2x credit)
replayed on real Deribit prints, 2026-10-02 .. as_of (clean holdout). Registration: research/hypotheses_pending/OPX.yaml
(H-OPXR-1..6). Report: research/reports/opx_retest_2026-12-05.md.

    python -m ai_trader.research.opx_study run        # -> data/research/opx/out/
    python -m ai_trader.research.opx_study record     # results rows (after reading out/results.json)
    python -m ai_trader.research.opx_study sens       # H-OPXR-7/8 (post-hoc): Rm = live Deribit-mark smile
    python -m ai_trader.research.opx_study diag       # 5-min marks and leg prints around every stop

Configs (same trades, different marks / fills):
  R-1m, R-1h, R-08 : real rolling smile (svi_v2 on side-adjusted trade IVs, trailing 60 min, refit every 5 min), stop checked
                     every minute / at hh:00 / at 08:00 only, fills at mid +- h (h = half-spread in IV from taker side vs mark).
  M-1h, M-08       : the folder's mechanism: 08:00 svi_v2 on Deribit mark IVs of [04:00, 08:00) frozen sticky-x until the next
                     08:00, modelled spread max(2.84% mid, 5 USD).
Point in time: every smile / ratio / half-spread used at time t is built from prints with ts < t.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats

from .opx_surface import DAY_MS, H_MS, YEAR, Smile, b76, fit_smile, forward_from_inverse_trade, implied_vol

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "research" / "opx" / "raw"
OUT = ROOT / "data" / "research" / "opx" / "out"
MIN_MS = 60_000
GRID_MS = 5 * MIN_MS
FIRST_ENTRY = dt.datetime(2026, 10, 2, 8, tzinfo=dt.UTC)
CRASH_ENTRY = dt.datetime(2026, 11, 27, 8, tzinfo=dt.UTC)
NAV0 = 1e6
BUDGET, CAP = 0.08, 0.5
IV_SHOCKS, SPOT_SHOCKS, TWIST = (-0.20, 0.0, 0.20, 0.40), (-0.3, -0.2, -0.1, 0.1, 0.2, 0.3), 0.30
BYBIT_OPT, BYBIT_CAP, BYBIT_DELIV, BYBIT_DELIV_CAP = 0.0003, 0.07, 0.00015, 0.125
DERIBIT_OPT, DERIBIT_CAP = 0.0003, 0.125
PERP_COST = 0.00055 + 0.00005
MODEL_REL_SPREAD, TICK = 0.0284, 5.0
SL = 2.0


def ms(d: dt.datetime) -> int:
    return int(d.timestamp() * 1000)


def iso(t: int) -> str:
    return dt.datetime.fromtimestamp(t / 1000, dt.UTC).strftime("%Y-%m-%d %H:%M")


# ====================================================================== data
class Data:
    def __init__(self):
        t = pl.concat([pl.read_parquet(f) for f in sorted((RAW / "opt").glob("*.parquet"))]).unique("ts", keep="first", maintain_order=True) \
            if False else pl.concat([pl.read_parquet(f) for f in sorted((RAW / "opt").glob("*.parquet"))])
        t = t.sort("ts").to_pandas()
        t = t[t["iv"].notna() & t["mark"].notna()].reset_index(drop=True)
        self.as_of = int(t["ts"].max()) + 1
        t["tau"] = (t["exp_ms"] - t["ts"]) / (DAY_MS * YEAR)
        t = t[t["tau"] > 0].reset_index(drop=True)
        self.t = t
        # index at any time: last print's index before t
        self._its = t["ts"].to_numpy()
        self._idx = t["index"].to_numpy()
        k = pl.read_parquet(RAW / "perp_1m.parquet").sort("ts").to_pandas()
        self.perp = pd.Series(k["open"].to_numpy(), index=k["ts"].to_numpy())
        f = pl.read_parquet(RAW / "funding.parquet").sort("ts").to_pandas()
        self.funding = dict(zip(f["ts"].astype(np.int64), f["rate"]))
        d = pl.read_parquet(RAW / "delivery.parquet").to_pandas()
        self.delivery = dict(zip(d["date"], d["delivery_price"]))
        v = pl.read_parquet(RAW / "dvol_1h.parquet").sort("ts").to_pandas()
        self.dvol = pd.Series(v["open"].to_numpy(), index=v["ts"].to_numpy())
        self._ratio_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._h_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._prep_prints()

    def index(self, t):
        t = np.atleast_1d(np.asarray(t, np.int64))
        i = np.searchsorted(self._its, t, side="left") - 1
        return self._idx[np.maximum(i, 0)]

    def perp_open(self, t: int) -> float:
        i = self.perp.index.searchsorted(t, side="left")
        i = min(i, len(self.perp) - 1)
        return float(self.perp.iloc[i])

    # ---- per print: forward ratio, mark IV, delta, x
    def _prep_prints(self):
        t = self.t
        kI = np.log(t["K"] / t["index"])
        ok = (t["iv"] > 1.0) & (kI.abs() < 0.15) & (t["price"] >= 0.001) & (t["tau"] > 1 / YEAR) & ~t["block"] & ~t["combo"]
        F = forward_from_inverse_trade(t.loc[ok, "price"].values, t.loc[ok, "iv"].values / 100, t.loc[ok, "K"].values,
                                       t.loc[ok, "tau"].values, t.loc[ok, "cp"].values, t.loc[ok, "index"].values)
        t["ratio_obs"] = np.nan
        t.loc[ok, "ratio_obs"] = F / t.loc[ok, "index"].values
        # ratio for each print = trailing-24h median of its expiry's ratio_obs, on an hourly grid (as-of)
        t["ratio"] = np.nan
        for e, g in t.groupby("exp_ms"):
            gh, gr = self.ratio_grid(int(e))
            j = np.searchsorted(gh, g["ts"].values, side="right") - 1
            t.loc[g.index, "ratio"] = np.where(j >= 0, gr[np.maximum(j, 0)], np.nan)
        t["ratio"] = t["ratio"].fillna(1.0)
        t["F"] = t["index"] * t["ratio"]
        t["mark_iv"] = implied_vol(t["mark"].values * t["F"].values, t["F"].values, t["K"].values, t["tau"].values, t["cp"].values)
        t["trade_iv"] = t["iv"] / 100.0
        t["x"] = np.log(t["K"] / t["F"]) / np.sqrt(t["tau"])
        _, dlt, _, _ = b76(t["F"].values, t["K"].values, t["tau"].values, np.nan_to_num(t["mark_iv"].values, nan=0.5), t["cp"].values)
        t["delta"] = dlt
        t["otm"] = ((t["cp"] < 0) & (t["K"] < t["F"])) | ((t["cp"] > 0) & (t["K"] >= t["F"]))
        t["clean"] = ~t["block"] & ~t["combo"] & t["mark_iv"].between(0.05, 4.0) & t["trade_iv"].between(0.05, 4.0)
        t["usd"] = t["price"] * t["index"]
        self.t = t

    def ratio_grid(self, e: int):
        """Hourly grid of the trailing-24h median forward ratio of expiry e (prints strictly before each grid time)."""
        if e in self._ratio_cache:
            return self._ratio_cache[e]
        t = self.t
        g = t[(t["exp_ms"] == e) & t["ratio_obs"].notna()]
        lo = (int(t["ts"].min()) // H_MS + 1) * H_MS
        hrs = np.arange(lo, min(e, self.as_of) + H_MS, H_MS, dtype=np.int64)
        ts, r = g["ts"].values, g["ratio_obs"].values
        out = np.full(len(hrs), np.nan)
        a = np.searchsorted(ts, hrs - DAY_MS, side="left"); b = np.searchsorted(ts, hrs, side="left")
        for i in range(len(hrs)):
            if b[i] - a[i] >= 3:
                out[i] = np.median(r[a[i]:b[i]])
        out = pd.Series(out).ffill().bfill().fillna(1.0).to_numpy()
        self._ratio_cache[e] = (hrs, out)
        return hrs, out

    def ratio_at(self, e: int, t: int) -> float:
        h, r = self.ratio_grid(e)
        j = np.searchsorted(h, t, side="right") - 1
        return float(r[max(j, 0)])

    def h_grid(self, e: int):
        """Hourly grid of the half-spread in IV (decimal): 0.5 [med(trade-mark | buy) - med(trade-mark | sell)], trailing 24 h,
        prints of e with |delta| in [0.03, 0.30]; < 10 buys or sells -> prints of all expiries with DTE <= 14 in the window."""
        if e in self._h_cache:
            return self._h_cache[e]
        t = self.t
        base = t[t["clean"] & t["delta"].abs().between(0.03, 0.30)]
        own = base[base["exp_ms"] == e]
        alt = base[(base["tau"] * YEAR <= 14)]
        lo = (int(t["ts"].min()) // H_MS + 1) * H_MS
        hrs = np.arange(lo, min(e, self.as_of) + H_MS, H_MS, dtype=np.int64)
        out = np.full(len(hrs), np.nan)

        def est(g, h0):
            a, b = np.searchsorted(g["ts"].values, [h0 - DAY_MS, h0])
            w = g.iloc[a:b]
            d = (w["trade_iv"] - w["mark_iv"]).values
            sb, ss = d[w["side"].values > 0], d[w["side"].values < 0]
            if len(sb) < 10 or len(ss) < 10:
                return np.nan
            return max(0.0, 0.5 * (np.median(sb) - np.median(ss)))
        for i, h0 in enumerate(hrs):
            v = est(own, h0)
            out[i] = v if v == v else est(alt, h0)
        out = pd.Series(out).ffill().bfill().fillna(0.01).to_numpy()
        self._h_cache[e] = (hrs, out)
        return hrs, out

    def h_at(self, e: int, t) -> np.ndarray:
        h, v = self.h_grid(e)
        j = np.searchsorted(h, np.atleast_1d(t), side="right") - 1
        return v[np.maximum(j, 0)]


# ====================================================================== smiles
def strike_table(w: pd.DataFrame, col: str) -> dict:
    """Per-strike median x, median IV and count (numpy; same as groupby('K').median)."""
    v = w[col].to_numpy()
    ok = np.isfinite(v)
    K, x, v = w["K"].to_numpy()[ok], w["x"].to_numpy()[ok], v[ok]
    if len(K) == 0:
        return {"x": np.array([]), "iv": np.array([]), "n": np.array([])}
    o = np.argsort(K, kind="stable")
    K, x, v = K[o], x[o], v[o]
    u, start, cnt = np.unique(K, return_index=True, return_counts=True)
    xs = np.array([np.median(x[a:a + c]) for a, c in zip(start, cnt)])
    vs = np.array([np.median(v[a:a + c]) for a, c in zip(start, cnt)])
    return {"x": xs, "iv": vs, "n": cnt.astype(float)}


class RealSmiles:
    """Real rolling smile of expiry e on a 5-minute grid: svi_v2 on per-strike medians of side-adjusted trade IVs."""

    def __init__(self, D: Data, e: int, t0: int, t1: int, col: str = "iv_adj", grid_ms: int = GRID_MS):
        """col 'iv_adj' (registered: side-adjusted trade IV) or 'mark_iv' (diagnostic: live Deribit mark IVs)."""
        self.D, self.e = D, e
        t = D.t
        g = t[(t["exp_ms"] == e) & t["clean"] & t["otm"]].copy()
        self.grid = np.arange(t0, t1 + 1, grid_ms, dtype=np.int64)
        self.smiles: list[Smile | None] = []
        self.ratio = np.array([D.ratio_at(e, int(x)) for x in self.grid])
        self.h = D.h_at(e, self.grid)
        self.age = np.zeros(len(self.grid))
        ts = g["ts"].values
        prev, prev_t, warm, last_key = None, t0, None, None
        self.n_fits = 0
        for i, gt in enumerate(self.grid):
            tau = (e - gt) / (DAY_MS * YEAR)
            sm = None
            if tau > 1 / (24 * YEAR):
                for W in (60, 120, 240):
                    a, b = np.searchsorted(ts, [gt - W * MIN_MS, gt])
                    w = g.iloc[a:b]
                    if w.empty:
                        continue
                    if (W, a, b) == last_key and prev is not None:   # same prints in the window: keep the last fit
                        sm = prev
                        break
                    w = w.assign(iv_adj=w["trade_iv"] - w["side"] * D.h_at(e, w["ts"].values))
                    s = strike_table(w, col)
                    if len(s["n"]) >= 6 or (W == 240 and len(s["n"]) >= 4):
                        sm = fit_smile(s["x"], s["iv"], s["n"], tau, warm)
                        last_key = (W, a, b)
                        self.n_fits += 1
                        break
            if sm is None:
                sm = prev
            elif sm is not prev:
                prev, prev_t = sm, gt
                warm = sm.svi if sm.kind == "svi" else None
            self.smiles.append(sm)
            self.age[i] = (gt - prev_t) / MIN_MS
        self.valid = np.array([s is not None for s in self.smiles])

    def gi(self, t: int) -> int:
        return int(np.searchsorted(self.grid, t, side="right") - 1)

    def iv(self, K, cp, t: int, S: float | None = None, bump=0.0):
        i = self.gi(t)
        sm = self.smiles[i]
        S = float(self.D.index(t)[0]) if S is None else S
        F = S * self.ratio[i]
        tau = max((self.e - t) / (DAY_MS * YEAR), 1e-9)
        x = np.log(np.asarray(K, float) / F) / math.sqrt(tau)
        return sm.sig_x(x) + bump * self.h[i], F, tau

    def quote(self, K, cp, t: int, side=0):
        """USD price of strike(s) K at t: side 0 mid, +1 ask (IV + h), -1 bid (IV - h). Returns price, delta."""
        sig, F, tau = self.iv(K, cp, t, bump=side)
        p, d, _, _ = b76(F, K, tau, sig, cp)
        return p, d


class ModelSmiles:
    """Folder mechanism: the day's 08:00 svi_v2 on Deribit MARK IVs of prints in [04:00, 08:00), frozen sticky-x, F = S(t) ratio."""

    def __init__(self, D: Data, e: int, t0: int):
        self.D, self.e = D, e
        t = D.t
        g = t[(t["exp_ms"] == e) & t["clean"] & t["otm"]]
        self.days = list(range(t0, e, DAY_MS))
        self.smiles, self.ratio = [], []
        for d0 in self.days:
            tau = (e - d0) / (DAY_MS * YEAR)
            sm = None
            for lo in (d0 - 4 * H_MS, d0 - 8 * H_MS, d0 - 16 * H_MS):
                w = g[(g["ts"] >= lo) & (g["ts"] < d0)]
                s = strike_table(w, "mark_iv")
                if len(s["n"]) >= 6:
                    break
            sm = fit_smile(s["x"], s["iv"], s["n"], tau) if len(s["n"]) >= 4 else (self.smiles[-1] if self.smiles else None)
            self.smiles.append(sm)
            self.ratio.append(D.ratio_at(e, d0))

    def di(self, t: int) -> int:
        return min(max(int((t - self.days[0]) // DAY_MS), 0), len(self.days) - 1)

    def iv(self, K, cp, t: int, S: float | None = None):
        i = self.di(t)
        S = float(self.D.index(t)[0]) if S is None else S
        F = S * self.ratio[i]
        tau = max((self.e - t) / (DAY_MS * YEAR), 1e-9)
        x = np.log(np.asarray(K, float) / F) / math.sqrt(tau)
        return self.smiles[i].sig_x(x), F, tau

    def quote(self, K, cp, t: int, side=0):
        sig, F, tau = self.iv(K, cp, t)
        p, d, _, _ = b76(F, K, tau, sig, cp)
        hs = 0.5 * np.maximum(MODEL_REL_SPREAD * p, TICK)
        return p + side * hs, d


# ====================================================================== cycle
def bybit_fee(price, index):
    return np.minimum(BYBIT_OPT * index, BYBIT_CAP * np.asarray(price))


def deribit_fee(price, index):
    return np.minimum(DERIBIT_OPT * index, DERIBIT_CAP * np.asarray(price))


def stress_unit(R: RealSmiles, Ks, cps, t0: int, dte: float):
    """c1lib.stress_loss (hedged grid) for a short 1-unit strangle on the R smile at t0."""
    S = float(R.D.index(t0)[0])
    sig, F, tau = R.iv(np.array(Ks), np.array(cps), t0, S)
    p, d, _, _ = b76(F, np.array(Ks), tau, sig, np.array(cps))
    q = -1.0
    delta = float(np.sum(q * d * F / S))
    worst = 0.0
    scen = [(a, s) for a in SPOT_SHOCKS for s in IV_SHOCKS] + [(a, "twist") for a in SPOT_SHOCKS]
    for a, s in scen:
        sh = (TWIST if dte < 21 else 0.0) if s == "twist" else s * math.sqrt(30.0 / max(dte, 1.0))
        p1 = b76(F * (1 + a), np.array(Ks), tau, np.maximum(sig + sh, 0.05), np.array(cps))[0]
        pnl = -delta * a * S + float(np.sum(q * (p1 - p)))
        worst = min(worst, pnl)
    return worst


def pick_strikes(D: Data, R: RealSmiles, e: int, t0: int, target: float, beyond=None):
    t = D.t
    listed = np.sort(t[(t["exp_ms"] == e) & (t["ts"] >= t0 - 3 * DAY_MS) & (t["ts"] < t0)]["K"].unique())
    out = []
    for j, cp in enumerate((1, -1)):
        _, d = R.quote(listed, np.full(len(listed), cp), t0)
        cand = listed
        if beyond is not None:
            cand_mask = listed > beyond[0] if cp > 0 else listed < beyond[1]
            d, cand = d[cand_mask], listed[cand_mask]
        out.append(float(cand[int(np.argmin(np.abs(np.abs(d) - target)))]))
    return out  # [Kc, Kp]


def run_cycle(D: Data, R: RealSmiles, M: ModelSmiles, e: int, t0: int, Ks, n: float, cfg: str, nav0: float,
              fee_fn=bybit_fee, minute_log: list | None = None, Q=None):
    """Simulate one cycle for config cfg in {R-1m, R-1h, R-08, M-1h, M-08}. Returns (record, daily nav dict).
    Q overrides the quote source (diagnostic configs, e.g. Rm = live Deribit-mark smile)."""
    src, mon = cfg.split("-")[:2]
    Q = Q if Q is not None else (R if src == "R" else M)
    K = np.array(Ks); cps = np.array([1, -1])
    tend = min(e, D.as_of - MIN_MS)
    S0 = float(D.index(t0)[0])
    bid0, _ = Q.quote(K, cps, t0, side=-1)
    credit_u = float(bid0.sum())
    fees = float(fee_fn(bid0, S0).sum()) * n
    cash = nav0 + n * credit_u - fees
    pos, perp_cost, funding = 0.0, 0.0, 0.0
    hedge_pnl_cash = 0.0
    daily = {}
    rec = {"cfg": cfg, "entry": iso(t0), "exp": iso(e), "Kc": Ks[0], "Kp": Ks[1], "n": n, "S0": S0, "credit_u": credit_u,
           "fee_entry": fees, "stopped": False, "trigger": None, "reason": "open"}

    def hedge(t):
        nonlocal cash, pos, perp_cost
        _, d = Q.quote(K, cps, t, side=0)
        target = n * float(d.sum())  # short options carry delta -n * sum(d); the perp offsets it
        dq = target - pos
        if abs(dq) > 1e-3:
            P = D.perp_open(t)
            c = abs(dq) * P * PERP_COST
            cash -= dq * P + c
            perp_cost += c
            pos = target

    def nav_at(t):
        mid, _ = Q.quote(K, cps, t, side=0)
        return cash + pos * D.perp_open(t) - n * float(mid.sum())

    hedge(t0)
    daily[t0] = nav_at(t0)
    fund_ts = sorted(x for x in D.funding if t0 < x <= tend)
    if mon == "1m":
        checks = np.arange(t0 + MIN_MS, tend + 1, MIN_MS, dtype=np.int64)
    elif mon == "1h":
        checks = np.arange(t0 + H_MS, tend + 1, H_MS, dtype=np.int64)
    else:
        checks = np.arange(t0 + DAY_MS, tend + 1, DAY_MS, dtype=np.int64)
    checks = checks[checks < e]
    check_set = set(int(x) for x in checks)
    fund_set = set(fund_ts)
    events = sorted(check_set | set(range(t0 + DAY_MS, min(e, tend + 1), DAY_MS)) | fund_set)
    for t in events:
        if t in fund_set:
            r = D.funding[t]
            c = pos * D.perp_open(t) * r
            cash -= c; funding -= c
        if t in check_set:
            mid, _ = Q.quote(K, cps, t, side=0)
            if minute_log is not None:
                minute_log.append({"cfg": cfg, "t": t, "mid": float(mid.sum()), "credit": credit_u, "S": float(D.index(t)[0])})
            if mid.sum() >= SL * credit_u:
                ask, _ = Q.quote(K, cps, t, side=+1)
                S = float(D.index(t)[0])
                fc = float(fee_fn(ask, S).sum()) * n
                cash -= n * float(ask.sum()) + fc
                P = D.perp_open(t + MIN_MS)
                c = abs(pos) * P * PERP_COST
                cash += pos * P - c
                perp_cost += c
                pos = 0.0
                rec.update({"stopped": True, "trigger": iso(t), "trigger_ms": int(t), "trigger_mid_u": float(mid.sum()),
                            "close_ask_u": float(ask.sum()), "fee_exit": fc, "S_trigger": S, "reason": "stop",
                            "G": float(ask.sum()) / credit_u - 2.0, "Gmid": float(mid.sum()) / credit_u - 2.0})
                break
        if (t - t0) % DAY_MS == 0 and t > t0:
            daily[t] = nav_at(t)
            hedge(t)
    else:
        if tend >= e:  # expired
            Dp = D.delivery.get(dt.datetime.fromtimestamp(e / 1000, dt.UTC).strftime("%Y-%m-%d"))
            intr = np.maximum(cps * (Dp - K), 0.0)
            df = float(np.sum(np.where(intr > 0, np.minimum(BYBIT_DELIV * Dp, BYBIT_DELIV_CAP * intr), 0.0))) * n
            cash -= n * float(intr.sum()) + df
            P = D.perp_open(e)
            c = abs(pos) * P * PERP_COST
            cash += pos * P - c
            perp_cost += c
            pos = 0.0
            rec.update({"reason": "expiry", "delivery": Dp, "settle_u": float(intr.sum()), "fee_exit": df})
    nav_end = cash + (pos * D.perp_open(tend) - n * float(Q.quote(K, cps, tend, 0)[0].sum()) if rec["reason"] == "open" else 0.0)
    if rec["reason"] in ("stop", "expiry"):
        daily[e] = nav_end
    else:
        daily[tend] = nav_end
    rec.update({"nav0": nav0, "nav1": nav_end, "ret": nav_end / nav0 - 1, "pnl_credits": (nav_end - nav0) / (n * credit_u),
                "perp_cost": perp_cost, "funding": funding})
    return rec, daily


# ====================================================================== condor (defined risk, H-OPXR-6)
def run_condor(D: Data, R: RealSmiles, e: int, t0: int, Ks, Kw):
    K = np.array([Ks[0], Ks[1], Kw[0], Kw[1]]); cps = np.array([1, -1, 1, -1]); q = np.array([-1, -1, 1, 1.0])
    S0 = float(D.index(t0)[0])
    bid, _ = R.quote(K, cps, t0, side=-1); ask, _ = R.quote(K, cps, t0, side=+1)
    fill0 = np.where(q < 0, bid, ask)
    net_credit = float(-(q * fill0).sum())
    fees = float(bybit_fee(fill0, S0).sum())
    tend = min(e, D.as_of - MIN_MS)
    rec = {"entry": iso(t0), "Kc": Ks[0], "Kp": Ks[1], "Kcw": Kw[0], "Kpw": Kw[1], "net_credit": net_credit, "fee_entry": fees,
           "width": float(max(Kw[0] - Ks[0], Ks[1] - Kw[1])), "reason": "open"}
    pnl = net_credit - fees
    for t in range(t0 + H_MS, min(e, tend + 1), H_MS):
        mid, _ = R.quote(K, cps, t, 0)
        if float(-(q * mid).sum()) >= SL * net_credit:
            b, _ = R.quote(K, cps, t, -1); a, _ = R.quote(K, cps, t, +1)
            fill = np.where(q < 0, a, b)
            fc = float(bybit_fee(fill, float(D.index(t)[0])).sum())
            pnl += float((q * fill).sum()) - fc
            rec.update({"reason": "stop", "trigger": iso(t)})
            break
    else:
        if tend >= e:
            Dp = D.delivery.get(dt.datetime.fromtimestamp(e / 1000, dt.UTC).strftime("%Y-%m-%d"))
            intr = np.maximum(cps * (Dp - K), 0.0)
            df = float(np.sum(np.where(intr > 0, np.minimum(BYBIT_DELIV * Dp, BYBIT_DELIV_CAP * intr), 0.0)))
            pnl += float((q * intr).sum()) - df
            rec.update({"reason": "expiry", "delivery": Dp})
        else:
            mid, _ = R.quote(K, cps, tend, 0)
            pnl += float((q * mid).sum())
    exit_fee_worst = float(np.sum(bybit_fee(np.where(q < 0, rec["width"], 0.0), S0)))
    rec.update({"pnl_per_btc": pnl, "worst_loss_per_btc": rec["width"] - net_credit + fees + exit_fee_worst,
                "worst_loss_001": 0.01 * (rec["width"] - net_credit + fees + exit_fee_worst), "pnl_001": 0.01 * pnl})
    return rec


# ====================================================================== mark bias (H-OPXR-3)
def mark_bias(D: Data, R: RealSmiles, M: ModelSmiles, e: int, t0: int, t_exit: int, Ks, cycle: str):
    t = D.t
    rows = []
    for leg, (K, cp) in enumerate(zip(Ks, (1, -1))):
        g = t[(t["exp_ms"] == e) & (t["K"] == K) & (t["cp"] == cp) & t["clean"] & (t["ts"] >= t0) & (t["ts"] < t_exit)]
        for r in g.itertuples():
            real = r.trade_iv - r.side * float(D.h_at(e, r.ts)[0])
            mi, _, _ = M.iv(K, cp, int(r.ts), S=r.index)
            ri, _, _ = R.iv(K, cp, int(r.ts), S=r.index)
            rows.append({"cycle": cycle, "leg": "call" if cp > 0 else "put", "ts": int(r.ts), "hours": (r.ts - t0) / H_MS,
                         "model_iv": float(np.atleast_1d(mi)[0]), "real_iv": real, "mark_iv": r.mark_iv, "rsmile_iv": float(np.atleast_1d(ri)[0]),
                         "spot_move": math.log(r.index / float(D.index(t0 + ((r.ts - t0) // DAY_MS) * DAY_MS)[0])), "side": r.side})
    return rows


# ====================================================================== DVOL - ATM30 (H-OPXR-5)
def atm30_day(D: Data, d0: int):
    t = D.t
    w = t[(t["ts"] >= d0 - 4 * H_MS) & (t["ts"] < d0) & t["clean"] & t["otm"]]
    S = float(D.index(d0)[0])
    pts = []
    for e, g in w.groupby("exp_ms"):
        tau = (e - d0) / (DAY_MS * YEAR)
        if tau <= 0.5 / YEAR or tau > 400 / YEAR:
            continue
        s = strike_table(g, "mark_iv")
        sm = fit_smile(s["x"], s["iv"], s["n"], tau)
        if sm is None:
            continue
        pts.append((tau, float(sm.sig_x(0.0))))
    if len(pts) < 2:
        return np.nan, len(pts)
    pts.sort()
    taus = np.array([p[0] for p in pts]); sig = np.array([p[1] for p in pts])
    T = 30 / YEAR
    if T <= taus[0]:
        return sig[0], len(pts)
    if T >= taus[-1]:
        return sig[-1], len(pts)
    j = int(np.searchsorted(taus, T))
    w0, w1 = sig[j - 1] ** 2 * taus[j - 1], sig[j] ** 2 * taus[j]
    u = (T - taus[j - 1]) / (taus[j] - taus[j - 1])
    return math.sqrt((w0 + u * (w1 - w0)) / T), len(pts)


# ====================================================================== statistics
def t_one_sided(x, alt="greater"):
    x = np.asarray(x, float)
    n = len(x)
    if n < 2 or np.std(x, ddof=1) == 0:
        return {"n": n, "mean": float(np.mean(x)) if n else np.nan, "t": np.nan, "p": np.nan, "lo95": np.nan, "hi95": np.nan}
    m, se = float(np.mean(x)), float(np.std(x, ddof=1) / math.sqrt(n))
    tt = m / se
    p = float(stats.t.sf(tt, n - 1)) if alt == "greater" else float(2 * stats.t.sf(abs(tt), n - 1))
    q = stats.t.ppf(0.975, n - 1)
    return {"n": n, "mean": m, "se": se, "t": tt, "p": p, "lo95": m - q * se, "hi95": m + q * se}


def sign_flip_p(x):
    x = np.asarray(x, float)
    n = len(x)
    if n == 0 or n > 16:
        return np.nan
    obs = x.mean()
    cnt = 0
    for s in product((1, -1), repeat=n):
        cnt += (np.array(s) * x).mean() >= obs - 1e-15
    return cnt / 2 ** n


def nw_mean(x, lag):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    n = len(x); m = x.mean(); u = x - m
    v = u @ u / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (u[k:] @ u[:-k]) / n
    se = math.sqrt(v / n)
    return {"n": n, "mean": float(m), "median": float(np.median(x)), "nw_se": se, "t": m / se, "p_gt": float(stats.norm.sf(m / se)),
            "lo95": m - 1.96 * se, "hi95": m + 1.96 * se}


def holm(ps: dict) -> dict:
    items = sorted((p, k) for k, p in ps.items() if p == p)
    m, out, run = len(items), {}, 0.0
    for i, (p, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


# ====================================================================== main
CFGS = ("R-1m", "R-1h", "R-08", "M-1h", "M-08")


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    D = Data()
    print("prints", len(D.t), "as_of", iso(D.as_of), flush=True)
    entries = []
    t0 = ms(FIRST_ENTRY)
    while t0 < D.as_of:
        entries.append(t0)
        t0 += 7 * DAY_MS
    nav = {c: NAV0 for c in CFGS}
    nav_der = NAV0
    cyc, daily_all, bias, condor, minute_crash, legs_meta = [], {c: {} for c in CFGS}, [], [], [], []
    daily_der = {}
    for t0 in entries:
        e = t0 + 7 * DAY_MS
        t1 = min(e, D.as_of)
        R = RealSmiles(D, e, t0 - GRID_MS * 0, t1)
        # entry smile must be fitted on prints before t0: grid[0] == t0 uses prints < t0
        M = ModelSmiles(D, e, t0)
        Ks = pick_strikes(D, R, e, t0, 0.10)
        Kw = pick_strikes(D, R, e, t0, 0.05, beyond=Ks)
        L = stress_unit(R, Ks, [1, -1], t0, 7.0)
        S0 = float(D.index(t0)[0])
        ivR, _, _ = R.iv(np.array(Ks), np.array([1, -1]), t0)
        ivM, _, _ = M.iv(np.array(Ks), np.array([1, -1]), t0)
        bR, dR = R.quote(np.array(Ks), np.array([1, -1]), t0, -1)
        bM, _ = M.quote(np.array(Ks), np.array([1, -1]), t0, -1)
        mR, _ = R.quote(np.array(Ks), np.array([1, -1]), t0, 0)
        legs_meta.append({"entry": iso(t0), "S0": S0, "Kc": Ks[0], "Kp": Ks[1], "Kcw": Kw[0], "Kpw": Kw[1],
                          "delta_c": float(dR[0]), "delta_p": float(dR[1]), "ivR_c": float(ivR[0]), "ivR_p": float(ivR[1]),
                          "ivM_c": float(ivM[0]), "ivM_p": float(ivM[1]), "bidR_u": float(bR.sum()), "bidM_u": float(bM.sum()),
                          "midR_u": float(mR.sum()), "h_entry": float(R.h[0]), "stress_unit": L,
                          "fit_age_med_min": float(np.median(R.age)), "fit_age_p95_min": float(np.percentile(R.age, 95)),
                          "fit_kind_svi_share": float(np.mean([s is not None and s.kind == "svi" for s in R.smiles])),
                          "R_fit_rmse_med": float(np.nanmedian([s.rmse for s in R.smiles if s is not None])),
                          "M_kinds": ",".join(s.kind if s else "none" for s in M.smiles),
                          "dvol_entry": float(D.dvol.get(t0, np.nan)), "complete": bool(e <= D.as_of)})
        print(legs_meta[-1], flush=True)
        crash = t0 >= ms(CRASH_ENTRY)
        for c in CFGS:
            n = min(BUDGET * nav[c] / (-L), CAP * nav[c] / S0) if L < 0 else 0.0
            mlog = minute_crash if (crash and c in ("R-1m", "M-1h")) else None
            rec, daily = run_cycle(D, R, M, e, t0, Ks, n, c, nav[c], minute_log=mlog)
            rec["complete"] = bool(e <= D.as_of)
            cyc.append(rec)
            daily_all[c].update(daily)
            nav[c] = rec["nav1"]
            print(c, {k: rec[k] for k in ("reason", "trigger", "ret", "pnl_credits")}, flush=True)
        # Deribit-fee sensitivity for R-1h
        n = min(BUDGET * nav_der / (-L), CAP * nav_der / S0)
        rec, daily = run_cycle(D, R, M, e, t0, Ks, n, "R-1h", nav_der, fee_fn=deribit_fee)
        rec["cfg"] = "R-1h-deribitfee"; rec["complete"] = bool(e <= D.as_of)
        cyc.append(rec); daily_der.update(daily); nav_der = rec["nav1"]
        # mark bias over the R-1h holding period
        r1h = [r for r in cyc if r["cfg"] == "R-1h" and r["entry"] == iso(t0)][0]
        t_exit = r1h.get("trigger_ms", min(e, D.as_of))
        bias += mark_bias(D, R, M, e, t0, t_exit, Ks, iso(t0))
        condor.append(run_condor(D, R, e, t0, Ks, Kw))
        # real fill check for stops: taker-buy prints of each leg within 15 min after the trigger
        for r in [x for x in cyc if x["entry"] == iso(t0) and x.get("stopped")]:
            tt = r["trigger_ms"]
            tp = D.t
            pr = []
            for K, cp in zip(Ks, (1, -1)):
                g = tp[(tp["exp_ms"] == e) & (tp["K"] == K) & (tp["cp"] == cp) & (tp["side"] > 0) & ~tp["block"] & ~tp["combo"]
                       & (tp["ts"] >= tt) & (tp["ts"] < tt + 15 * MIN_MS)]
                pr.append(float(g["usd"].median()) if len(g) else np.nan)
            r["print_buy_c"], r["print_buy_p"] = pr
            r["G_print"] = (np.nansum(pr) / r["credit_u"] - 2.0) if np.isfinite(pr).all() else np.nan
    cy = pd.DataFrame(cyc)
    cy.to_parquet(OUT / "cycles.parquet", compression="zstd")
    pd.DataFrame(legs_meta).to_parquet(OUT / "entries.parquet", compression="zstd")
    pd.DataFrame(bias).to_parquet(OUT / "mark_bias.parquet", compression="zstd")
    pd.DataFrame(condor).to_parquet(OUT / "condor.parquet", compression="zstd")
    pd.DataFrame(minute_crash).to_parquet(OUT / "crash_marks.parquet", compression="zstd")
    navdf = pd.DataFrame({c: pd.Series(daily_all[c]) for c in CFGS} | {"R-1h-deribitfee": pd.Series(daily_der)}).sort_index()
    navdf.index = [iso(int(i)) for i in navdf.index]
    navdf.to_parquet(OUT / "nav.parquet", compression="zstd")
    # DVOL - ATM30
    rows = []
    d0 = ms(dt.datetime(2026, 9, 27, 8, tzinfo=dt.UTC))
    while d0 <= D.as_of:
        a, ne = atm30_day(D, d0)
        rows.append({"day": iso(d0), "atm30": a, "n_exp": ne, "dvol": float(D.dvol.get(d0, np.nan)) / 100})
        d0 += DAY_MS
    dv = pd.DataFrame(rows)
    dv["gap_pts"] = (dv["dvol"] - dv["atm30"]) * 100
    dv.to_parquet(OUT / "dvol_gap.parquet", compression="zstd")
    analyse(D.as_of)


def analyse(as_of: int | None = None):
    cy = pd.read_parquet(OUT / "cycles.parquet")
    nav = pd.read_parquet(OUT / "nav.parquet")
    bias = pd.read_parquet(OUT / "mark_bias.parquet")
    condor = pd.read_parquet(OUT / "condor.parquet")
    dv = pd.read_parquet(OUT / "dvol_gap.parquet")
    ent = pd.read_parquet(OUT / "entries.parquet")
    if as_of is None and (OUT / "as_of.txt").exists():
        as_of = int((OUT / "as_of.txt").read_text())
    elif as_of is not None:
        (OUT / "as_of.txt").write_text(str(as_of))
    res: dict = {"as_of": iso(as_of) if as_of else None}
    comp = cy[cy["complete"]]
    tested = comp[comp["entry"] < iso(ms(CRASH_ENTRY) + 7 * DAY_MS)]
    by = {c: tested[tested["cfg"] == c].sort_values("entry") for c in list(CFGS) + ["R-1h-deribitfee"]}
    # Sharpe on daily 08:00 NAV, through the last complete expiry
    last_exp = tested["exp"].max()
    sh = {}
    grid08 = [iso(t) for t in range(ms(FIRST_ENTRY), ms(dt.datetime.strptime(last_exp, "%Y-%m-%d %H:%M").replace(tzinfo=dt.UTC)) + 1, DAY_MS)]

    def on_grid(s, cyc_c=None):
        # flat days (after a stop, before the next Friday) carry the post-stop NAV: return 0, as in the folder's daily series;
        # the stop loss is booked at the first 08:00 after the trigger
        s = s.dropna()
        s = s[s.index <= last_exp]
        s = s.reindex(sorted(set(s.index) | set(grid08))).ffill().reindex(grid08)
        if cyc_c is not None:
            for r in cyc_c[cyc_c["stopped"]].itertuples():
                m = [(g > r.trigger) and (g <= r.exp) for g in s.index]
                s[m] = r.nav1
        return s
    for c in nav.columns:
        s = on_grid(nav[c], cy[cy["cfg"] == c])
        r = np.log(s).diff().dropna()
        sh[c] = {"sharpe": float(r.mean() / r.std(ddof=1) * math.sqrt(365)), "n_days": int(len(r)), "total_ret": float(s.iloc[-1] / s.iloc[0] - 1),
                 "max_dd": float((s / s.cummax() - 1).min())}
    res["sharpe"] = sh
    res["per_cfg"] = {c: {"n": int(len(d)), "stops": int(d["stopped"].sum()), "mean_ret": float(d["ret"].mean()),
                          "sum_ret": float(d["ret"].sum()), "mean_credits": float(d["pnl_credits"].mean()),
                          "t": t_one_sided(d["ret"].values), "signflip_p": sign_flip_p(d["ret"].values)} for c, d in by.items()}
    h1 = res["per_cfg"]["R-1h"]
    v1 = "supports" if h1["t"]["p"] < 0.05 else ("contradicts" if h1["t"]["hi95"] < 0 else "inconclusive")
    # H2 paired
    dif = by["R-1m"]["ret"].values - by["R-08"]["ret"].values
    h2 = t_one_sided(dif); h2["signflip_p"] = sign_flip_p(dif)
    h2["R1h_minus_R08"] = t_one_sided(by["R-1h"]["ret"].values - by["R-08"]["ret"].values)
    h2["M1h_minus_M08"] = t_one_sided(by["M-1h"]["ret"].values - by["M-08"]["ret"].values)
    v2 = "supports" if h2["p"] < 0.05 else ("contradicts" if h2["hi95"] < 0 else "inconclusive")
    # H3 mark bias: clusters (cycle, leg) within tested cycles
    b = bias[bias["cycle"] < iso(ms(CRASH_ENTRY) + 7 * DAY_MS)].copy()
    b["d_real"] = (b["model_iv"] - b["real_iv"]) * 100
    b["d_mark"] = (b["model_iv"] - b["mark_iv"]) * 100
    b["d_rsmile"] = (b["rsmile_iv"] - b["real_iv"]) * 100
    cl = b.groupby(["cycle", "leg"])["d_real"].mean()
    h3 = t_one_sided(cl.values, alt="two"); h3["n_prints"] = int(len(b))
    h3["by_leg"] = {k: {"mean": float(g["d_real"].mean()), "median": float(g["d_real"].median()), "n": int(len(g))} for k, g in b.groupby("leg")}
    h3["vs_mark"] = {"mean": float(b["d_mark"].mean()), "median": float(b["d_mark"].median())}
    h3["rsmile_vs_real"] = {"mean": float(b["d_rsmile"].mean()), "median": float(b["d_rsmile"].median())}
    b["hb"] = pd.cut(b["hours"] % 24, [0, 1, 4, 12, 24], include_lowest=True).astype(str)
    h3["by_hours_since_0800"] = {k: float(g["d_real"].mean()) for k, g in b.groupby("hb")}
    b["mv"] = pd.cut(b["spot_move"], [-1, -0.03, -0.01, 0.01, 0.03, 1]).astype(str)
    h3["by_spot_move_leg"] = {f"{k[0]}|{k[1]}": {"mean": float(g["d_real"].mean()), "n": int(len(g))} for k, g in b.groupby(["mv", "leg"])}
    e9 = ent[ent["entry"] < iso(ms(CRASH_ENTRY) + 7 * DAY_MS)]
    h3["entry_iv_c_M_minus_R"] = float(((e9["ivM_c"] - e9["ivR_c"]) * 100).mean())
    h3["entry_iv_p_M_minus_R"] = float(((e9["ivM_p"] - e9["ivR_p"]) * 100).mean())
    h3["entry_credit_M_over_R"] = float((e9["bidM_u"] / e9["bidR_u"]).mean())
    if h3["p"] < 0.05:
        v3 = "supports"
    elif h3["lo95"] > -0.5 and h3["hi95"] < 0.5:
        v3 = "contradicts"
    else:
        v3 = "inconclusive"
    # H4 gap-through
    st = by["R-1h"][by["R-1h"]["stopped"]]
    h4 = t_one_sided(st["G"].values) if len(st) >= 2 else {"n": int(len(st)), "mean": float(st["G"].mean()) if len(st) else np.nan}
    h4["by_cfg"] = {c: {"n": int(d["stopped"].sum()), "G_mean": float(d.loc[d["stopped"], "G"].mean()) if d["stopped"].any() else None,
                        "Gmid_mean": float(d.loc[d["stopped"], "Gmid"].mean()) if d["stopped"].any() else None,
                        "G_print_mean": float(d.loc[d["stopped"], "G_print"].mean()) if "G_print" in d and d["stopped"].any() else None}
                    for c, d in by.items()}
    n4 = int(len(st))
    v4 = "inconclusive" if n4 < 3 else ("supports" if h4["p"] < 0.05 else ("contradicts" if h4["hi95"] < 0 else "inconclusive"))
    # H5
    h5 = nw_mean(dv["gap_pts"].values, 7)
    v5 = "supports" if h5["p_gt"] < 0.05 else ("contradicts" if h5["hi95"] < 0 else "inconclusive")
    # H6 condor
    cd = condor.merge(ent[["entry", "complete"]], on="entry")
    cd9 = cd[cd["complete"] & (cd["entry"] < iso(ms(CRASH_ENTRY) + 7 * DAY_MS))]
    h6 = t_one_sided(cd9["pnl_per_btc"].values); h6["signflip_p"] = sign_flip_p(cd9["pnl_per_btc"].values)
    h6["worst_loss_001_mean"] = float(cd9["worst_loss_001"].mean()); h6["worst_loss_001_min"] = float(cd9["worst_loss_001"].min())
    h6["worst_loss_001_max"] = float(cd9["worst_loss_001"].max())
    v6 = "supports" if h6["p"] < 0.05 else ("contradicts" if h6["hi95"] < 0 else "inconclusive")
    hps = {"H-OPXR-1": h1["t"]["p"], "H-OPXR-2": h2["p"], "H-OPXR-6": h6["p"]}
    if (OUT / "cycles_sens_mark.parquet").exists():
        sm_ = pd.read_parquet(OUT / "cycles_sens_mark.parquet")
        sm_ = sm_[sm_["complete"] & (sm_["entry"] < iso(ms(CRASH_ENTRY) + 7 * DAY_MS))]
        bm = {c: sm_[sm_["cfg"] == c].sort_values("entry") for c in ("Rm-1m", "Rm-1h", "Rm-08")}
        for c, d in bm.items():
            res["per_cfg"][c] = {"n": int(len(d)), "stops": int(d["stopped"].sum()), "mean_ret": float(d["ret"].mean()),
                                 "sum_ret": float(d["ret"].sum()), "mean_credits": float(d["pnl_credits"].mean()),
                                 "t": t_one_sided(d["ret"].values), "signflip_p": sign_flip_p(d["ret"].values),
                                 "G_mean": float(d.loc[d["stopped"], "G"].mean()) if d["stopped"].any() else None}
        nm = pd.read_parquet(OUT / "nav_sens_mark.parquet")
        for c in nm.columns:
            s_ = on_grid(nm[c], pd.read_parquet(OUT / "cycles_sens_mark.parquet").query("cfg == @c"))
            r_ = np.log(s_).diff().dropna()
            res["sharpe"][c] = {"sharpe": float(r_.mean() / r_.std(ddof=1) * math.sqrt(365)), "n_days": int(len(r_)),
                                "total_ret": float(s_.iloc[-1] / s_.iloc[0] - 1), "max_dd": float((s_ / s_.cummax() - 1).min())}
        h7 = res["per_cfg"]["Rm-1h"]
        v7 = "supports" if h7["t"]["p"] < 0.05 else ("contradicts" if h7["t"]["hi95"] < 0 else "inconclusive")
        d8 = bm["Rm-1m"]["ret"].values - bm["Rm-08"]["ret"].values
        h8 = t_one_sided(d8); h8["signflip_p"] = sign_flip_p(d8)
        h8["Rm1h_minus_Rm08"] = t_one_sided(bm["Rm-1h"]["ret"].values - bm["Rm-08"]["ret"].values)
        v8 = "supports" if h8["p"] < 0.05 else ("contradicts" if h8["hi95"] < 0 else "inconclusive")
        res["H-OPXR-7"] = {"verdict": v7, **h7}
        res["H-OPXR-8"] = {"verdict": v8, **h8}
        hps.update({"H-OPXR-7": h7["t"]["p"], "H-OPXR-8": h8["p"]})
    hp = holm(hps)
    res.update({"H-OPXR-1": {"verdict": v1, **h1}, "H-OPXR-2": {"verdict": v2, **h2}, "H-OPXR-3": {"verdict": v3, **h3},
                "H-OPXR-4": {"verdict": v4, **h4}, "H-OPXR-5": {"verdict": v5, **h5}, "H-OPXR-6": {"verdict": v6, **h6},
                "holm_opx_pnl": hp})
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k]["verdict"] for k in res if k.startswith("H-")}, indent=1))
    print(json.dumps(res["sharpe"], indent=1))
    return res


def record():
    from .hypotheses import record as rec
    res = json.loads((OUT / "results.json").read_text())
    data = ("Deribit BTC option prints (history.deribit.com, public) 2026-09-25..as_of, DVOL, delivery prices; Bybit BTCUSDT perp 1m "
            "+ funding (public v5); src/ai_trader/research/opx_study.py; data/research/opx/out/")
    for h in ("H-OPXR-1", "H-OPXR-2", "H-OPXR-3", "H-OPXR-4", "H-OPXR-5", "H-OPXR-6", "H-OPXR-7", "H-OPXR-8"):
        if h not in res:
            continue
        m = {k: v for k, v in res[h].items() if k != "verdict"}
        if h in res["holm_opx_pnl"]:
            m["holm_p"] = res["holm_opx_pnl"][h]
        if h in ("H-OPXR-1", "H-OPXR-2", "H-OPXR-7", "H-OPXR-8"):
            m["sharpe"] = res["sharpe"]
        rec(h, "clean_holdout", res[h]["verdict"], m, note=f"OPX retest 2026-12-04, as_of {res['as_of']}; all data post-cutoff", data=data)
    print("recorded")


def sens():
    """H-OPXR-7/8 (post-hoc, registered in OPX_b.yaml): the same trades marked on a live Deribit-MARK smile (svi_v2 on mark IVs
    of the trailing 60-240 min, refit every 15 min), stop every minute / at hh:00 / at 08:00, fills at mark +- h."""
    D = Data()
    ent = pd.read_parquet(OUT / "entries.parquet")
    out, nav = [], {"Rm-1m": NAV0, "Rm-1h": NAV0, "Rm-08": NAV0}
    daily = {k: {} for k in nav}
    for r in ent.itertuples():
        t0 = ms(dt.datetime.strptime(r.entry, "%Y-%m-%d %H:%M").replace(tzinfo=dt.UTC))
        e = t0 + 7 * DAY_MS
        Rm = RealSmiles(D, e, t0, min(e, D.as_of), col="mark_iv", grid_ms=15 * MIN_MS)
        L = r.stress_unit
        for c in nav:
            n = min(BUDGET * nav[c] / (-L), CAP * nav[c] / r.S0)
            rec, dd = run_cycle(D, Rm, None, e, t0, [r.Kc, r.Kp], n, c, nav[c], Q=Rm)
            rec["complete"] = bool(e <= D.as_of)
            out.append(rec); nav[c] = rec["nav1"]; daily[c].update(dd)
            print(c, r.entry, rec["reason"], rec["trigger"], round(rec["ret"], 5), flush=True)
    pd.DataFrame(out).to_parquet(OUT / "cycles_sens_mark.parquet", compression="zstd")
    nd = pd.DataFrame({c: pd.Series(daily[c]) for c in daily}).sort_index()
    nd.index = [iso(int(i)) for i in nd.index]
    nd.to_parquet(OUT / "nav_sens_mark.parquet", compression="zstd")


def diag():
    """Stopped-cycle anatomy: 5-min marks of the strangle (R trade-IV smile, Rm mark smile, M frozen) around each trigger,
    and the prints of the two legs, for the report."""
    D = Data()
    cy = pd.read_parquet(OUT / "cycles.parquet")
    st = cy[cy["stopped"] & cy["cfg"].isin(["R-1m", "R-1h", "R-08", "M-1h", "M-08"])]
    rows, prints = [], []
    for entry, g in st.groupby("entry"):
        r0 = g.iloc[0]
        t0 = ms(dt.datetime.strptime(entry, "%Y-%m-%d %H:%M").replace(tzinfo=dt.UTC))
        e = t0 + 7 * DAY_MS
        tr = int(g["trigger_ms"].min())
        a = max(t0, ((tr - 6 * H_MS) // GRID_MS) * GRID_MS)
        b = min(e, D.as_of, tr + 6 * H_MS)
        R = RealSmiles(D, e, a, b)
        Rm = RealSmiles(D, e, a, b, col="mark_iv")
        M = ModelSmiles(D, e, t0)
        K = np.array([r0.Kc, r0.Kp]); cps = np.array([1, -1])
        cred = {c: float(x) for c, x in zip(g["cfg"], g["credit_u"])}
        for t in range(a, b, GRID_MS):
            rows.append({"entry": entry, "t": iso(t), "S": float(D.index(t)[0]), "R_mid": float(R.quote(K, cps, t)[0].sum()),
                         "Rm_mid": float(Rm.quote(K, cps, t)[0].sum()), "M_mid": float(M.quote(K, cps, t)[0].sum()),
                         "R_age_min": float(R.age[R.gi(t)]), "credit_R": cred.get("R-1h", cred.get("R-1m", np.nan))})
        tp = D.t
        w = tp[(tp["exp_ms"] == e) & tp["K"].isin(K) & (tp["ts"] >= a) & (tp["ts"] < b)]
        for p_ in w.itertuples():
            prints.append({"entry": entry, "t": iso(int(p_.ts)), "K": p_.K, "cp": p_.cp, "side": p_.side, "usd": p_.usd,
                           "trade_iv": p_.trade_iv, "mark_iv": p_.mark_iv, "amount": p_.amount, "block": p_.block})
    pd.DataFrame(rows).to_parquet(OUT / "diag_marks.parquet", compression="zstd")
    pd.DataFrame(prints).to_parquet(OUT / "diag_prints.parquet", compression="zstd")
    print("diag", len(rows), len(prints))


if __name__ == "__main__":
    {"run": run, "analyse": analyse, "record": record, "sens": sens, "diag": diag}[sys.argv[1]]()
