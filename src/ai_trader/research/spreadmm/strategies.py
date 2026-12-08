"""Execution variants on one spread signal. Spread s = log(A) - beta * log(B); +1 unit = long A / short B, N_unit USD
of A against beta * N_unit USD of B (dollar hedge at beta = 1).

Signal (shared): mu = EWMA(s, halflife H candles), sd = EWMA std of s - mu; z_i = (s_i - mu_{i-1}) / sd_{i-1}.
Band state machine: flat -> -1 when z > z_in, +1 when z < -z_in; exit to 0 when z crosses z_out toward the mean
(+1 exits at z >= -z_out); stop at |z| >= z_stop against the position; max hold; after a stop, a cooldown of H/4.

(a) TakerTaker   both legs marketable on every state change.
(b) MakeOne      the maker leg (less liquid by calibration turnover) works a post-only order at its touch toward the
                 target; every fill is hedged on the liquid leg with a taker (immediately, or batched: hedge_batch).
                 Entry orders are cancelled when |z| falls below z_cancel (state back to flat if nothing filled);
                 exits that do not fill within exit_timeout candles, and stops, go taker on both legs.
(c) MakerMaker   both legs work post-only orders at their touches; once one leg is ahead of the other by more than
                 half a unit-equivalent, the lagging leg is completed with a taker after leg_timeout candles.
(d) ASQuote      continuous two-sided post-only quotes on the maker leg at the prices implied by spread levels
                 r -/+ delta (Avellaneda-Stoikov: r = mu - q * gamma * sig_c^2 * tau, delta = gamma * sig_c^2 * tau / 2 +
                 ln(1 + gamma / kappa) / gamma, in log-spread units), each maker fill hedged with a taker on the liquid
                 leg. Inventory q in units, |q| <= q_max. Break guard: no adding quotes while the rolling ADF p of the
                 spread (24 h of 1 m samples, refreshed hourly) > p_max or |z| > z_break; at |z| >= z_stop the inventory
                 is flattened with takers.
(e) options on (b)/(d): hedge_batch (0 = hedge every fill at once; k > 0 = hedge only when the unhedged notional is at
    least k minimum orders or after batch_wait candles) and beta refresh (fixed 1; rolling OLS of 1 m log returns over
    24 h refreshed every beta_every candles).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ai_trader.research.spreadmm.fills import round_px


@dataclass
class SigCfg:
    H: int = 4800  # EWMA halflife in 3 s candles (4800 = 4 h)
    z_in: float = 2.0
    z_out: float = 0.0
    z_stop: float = 4.5
    max_hold: int = 0  # candles; 0 = 4 H
    beta_every: int = 0  # 0 = beta fixed at 1; else refresh every beta_every candles (rolling OLS, 24 h of 1 m returns)
    roll: int = 0  # > 0: rolling mean / sd over `roll` candles instead of the EWMA (the PAIRS book: 24 h)


def rolling_beta(df: pd.DataFrame, every: int, window_min: int = 1440) -> np.ndarray:
    """Point-in-time hedge ratio: OLS slope of 1 m log returns of A on B over the last `window_min` minutes, recomputed
    every `every` candles from data <= the refresh candle; 1.0 until enough data. Clipped to [0.5, 1.5]."""
    n = len(df)
    beta = np.ones(n)
    if every <= 0:
        return beta
    la, lb = df.lmid_a.to_numpy(), df.lmid_b.to_numpy()
    t = df.t.to_numpy()
    minute = t // 60
    last = np.r_[minute[1:] != minute[:-1], True]  # last candle of each minute
    idx = np.where(last)[0]
    ra, rb = np.diff(la[idx], prepend=np.nan), np.diff(lb[idx], prepend=np.nan)
    gapm = np.diff(minute[idx], prepend=-10) > 1
    ra[gapm], rb[gapm] = np.nan, np.nan
    cur = 1.0
    for i in range(0, n, every):
        k = np.searchsorted(idx, i, side="right")  # minutes completed at or before candle i
        lo = max(0, k - window_min)
        x, y = rb[lo:k], ra[lo:k]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() >= 240 and np.var(x[ok]) > 0:
            cur = float(np.clip(np.cov(x[ok], y[ok])[0, 1] / np.var(x[ok], ddof=1), 0.5, 1.5))
        beta[i:i + every] = cur
    return beta


def signal(df: pd.DataFrame, c: SigCfg) -> dict[str, np.ndarray]:
    if "s_ext" in df:  # an externally defined spread and hedge (the LETF implied-index spread, spreadmm.letf)
        s = df.s_ext.to_numpy(float)
        beta = pd.Series(df.beta_ext.to_numpy(float)).ffill().fillna(1.0).to_numpy()
        return _finish(df, c, s, beta, s - (df.lmid_a.to_numpy() - beta * df.lmid_b.to_numpy()))
    beta = rolling_beta(df, c.beta_every)
    la, lb = df.lmid_a.to_numpy(), df.lmid_b.to_numpy()
    # cumulative hedged log return with the hedge ratio known before each step: equals log A - log B (+ const) at
    # beta = 1, and does not re-level when beta is refreshed (a level spread log A - beta_t log B jumps by d beta x log B)
    b_prev = np.r_[beta[0], beta[:-1]]
    s = la[0] - beta[0] * lb[0] + np.r_[0.0, np.cumsum(np.diff(la) - b_prev[1:] * np.diff(lb))]
    off = s - (la - beta * lb)  # s = log A - beta log B + off (used to map spread levels back to leg prices)
    return _finish(df, c, s, beta, off)


def _finish(df: pd.DataFrame, c: SigCfg, s: np.ndarray, beta: np.ndarray, off: np.ndarray) -> dict[str, np.ndarray]:
    ss = pd.Series(s)
    if c.roll > 0:
        mu = ss.rolling(c.roll, min_periods=c.roll // 4).mean().to_numpy()
        sd = ss.rolling(c.roll, min_periods=c.roll // 4).std().to_numpy()
    else:
        mu = ss.ewm(halflife=c.H, min_periods=min(c.H, 2400)).mean().to_numpy()
        sd = (ss - pd.Series(mu)).ewm(halflife=c.H, min_periods=min(c.H, 2400)).std().to_numpy()
    mu1, sd1 = np.r_[np.nan, mu[:-1]], np.r_[np.nan, sd[:-1]]
    z = (s - mu1) / sd1
    # per-candle innovation variance of the spread (for Avellaneda-Stoikov), EWMA over ~1 h
    ds = np.diff(s, prepend=s[0])
    ds[df.gap.to_numpy()] = 0.0
    var_c = pd.Series(ds**2).ewm(halflife=1200, min_periods=200).mean().to_numpy()
    return {"s": s, "mu": mu1, "sd": sd1, "z": z, "beta": beta, "off": off, "var_c": np.r_[np.nan, var_c[:-1]]}


def adf_guard(df: pd.DataFrame, s: np.ndarray, p_max: float = 0.2, window_min: int = 1440, every_min: int = 60) -> np.ndarray:
    """Rolling ADF p-value of the 1 m spread over the last 24 h, recomputed hourly from data <= the refresh time.
    Returns a boolean guard per candle (True = relationship looks broken: p > p_max)."""
    from statsmodels.tsa.stattools import adfuller

    t = df.t.to_numpy()
    minute = t // 60
    last = np.r_[minute[1:] != minute[:-1], True]
    idx = np.where(last)[0]
    s1 = s[idx]
    guard = np.zeros(len(df), bool)
    pv = np.full(len(df), np.nan)
    cur_p = np.nan
    next_refresh = 0
    for k, i in enumerate(idx):
        if k >= next_refresh:
            lo = max(0, k - window_min)
            x = s1[lo:k + 1]
            x = x[np.isfinite(x)]
            if len(x) >= 360:
                try:
                    cur_p = float(adfuller(x, maxlag=10, autolag=None)[1])
                except Exception:  # noqa: BLE001
                    cur_p = np.nan
            next_refresh = k + every_min
        j_end = idx[k + 1] if k + 1 < len(idx) else len(df) - 1
        pv[i + 1:j_end + 1] = cur_p  # known from the next candle on
    guard[:] = np.nan_to_num(pv, nan=0.0) > p_max
    return guard, pv


class Base:
    name = "base"

    def __init__(self, sig: dict, c: SigCfg, maker_leg: int, n_unit: float = 25.0):
        self.sg, self.c, self.L, self.n_unit = sig, c, maker_leg, n_unit
        self.H = 1 - maker_leg
        self.state = 0
        self.entry_i = -1
        self.cool_until = -1
        self.max_hold = c.max_hold or 4 * c.H
        self.round_trips: list[dict] = []
        self.unhedged_since = -1
        self.hedge_lags: list[int] = []
        self.unhedged_max = 0.0

    def attach(self, e) -> None:
        self.e = e

    def on_gap(self, i: int) -> None:
        pass

    # target base quantities for a state
    def target_qty(self, state: int, i: int) -> tuple[float, float]:
        e = self.e
        b = self.sg["beta"][i]
        return state * self.n_unit / e.mid[0][i], -state * b * self.n_unit / e.mid[1][i]

    def next_state(self, i: int) -> int:
        z = self.sg["z"][i]
        c = self.c
        if not math.isfinite(z):
            return self.state
        st = self.state
        if st == 0:
            if i < self.cool_until:
                return 0
            if z > c.z_in:
                return -1
            if z < -c.z_in:
                return 1
            return 0
        held = i - self.entry_i
        if (st > 0 and z <= -c.z_stop) or (st < 0 and z >= c.z_stop):
            self.cool_until = i + self.c.H // 4
            self.stopped = True
            return 0
        if held >= self.max_hold:
            return 0
        if (st > 0 and z >= -c.z_out) or (st < 0 and z <= c.z_out):
            return 0
        return st

    def track_hedge(self, i: int) -> None:
        e = self.e
        un = abs(self.sg["beta"][i] * e.pos[0] * e.mid[0][i] + e.pos[1] * e.mid[1][i])  # hedged: n_B = -beta n_A
        self.unhedged_max = max(self.unhedged_max, un)
        # hedged = within one qty step of either leg (the venue grid) or half a minimum order, whichever is larger
        thr = max(0.5 * min(e.min_notional), max(e.step[j] * e.mid[j][i] for j in (0, 1))) * 1.01
        if un > thr and self.unhedged_since < 0:
            self.unhedged_since = i
        elif un <= thr and self.unhedged_since >= 0:
            self.hedge_lags.append(i - self.unhedged_since)
            self.unhedged_since = -1


class TakerTaker(Base):
    name = "a_taker_taker"

    def step(self, i: int) -> None:
        e = self.e
        ns = self.next_state(i)
        if ns != self.state:
            qa, qb = self.target_qty(ns, i)
            for leg, q in ((0, qa), (1, qb)):
                have = e.pos[leg] + e.pending(leg)  # include takers still in flight (taker_delay > 0)
                d = q - have if ns != 0 else -have
                if abs(d) * e.mid[leg][i] >= 0.5 * e.min_notional[leg] or (ns == 0 and abs(have) > 0):
                    e.take(leg, 1 if d > 0 else -1, abs(d), "sig")
            if ns != 0:
                self.entry_i = i
            self.state = ns
        self.track_hedge(i)


class _Working(Base):
    """Shared machinery for the maker variants: keep one post-only order per leg at the touch toward a target."""

    hedge_batch = 0
    batch_wait = 20

    def work(self, leg: int, target: float, i: int, tag: str) -> None:
        e = self.e
        d = target - e.pos[leg]
        live = e.live_orders(leg)
        min_q = e.min_notional[leg] / e.mid[leg][i]
        if abs(d) < max(0.5 * min_q, e.step[leg]):
            for o in live:
                e.cancel(o)
            return
        side = 1 if d > 0 else -1
        px = e.bid[leg][i] if side > 0 else e.ask[leg][i]
        want = abs(d)
        for o in live:
            # keep an order that is at the touch, on the right side and not larger than needed (queue position matters)
            if o.side == side and abs(o.px - px) < 0.5 * e.tick[leg] and o.qty <= want + 1e-12:
                return
            e.cancel(o)
        e.place(leg, side, px, want, tag)

    def hedge(self, i: int, force: bool = False) -> None:
        """Bring the liquid leg to -beta x the maker leg's notional with a taker (respecting the batching rule)."""
        e = self.e
        L, H = self.L, self.H
        b = self.sg["beta"][i]
        if L == 0:
            want_h = -b * e.pos[0] * e.mid[0][i] / e.mid[1][i]
        else:
            want_h = -e.pos[1] * e.mid[1][i] / (b * e.mid[0][i])
        d = want_h - e.pos[H]
        dn = abs(d) * e.mid[H][i]
        if dn < 0.5 * e.min_notional[H] and not (force and abs(d) > 0):
            return
        if dn < e.min_notional[H] and want_h != 0:  # below the venue minimum: wait (natural batching)
            return
        if self.hedge_batch > 0 and not force:
            since = self.unhedged_since if self.unhedged_since >= 0 else i
            if dn < self.hedge_batch * e.min_notional[H] and i - since < self.batch_wait:
                return
        e.take(H, 1 if d > 0 else -1, abs(d), "hedge")

    def flatten(self, i: int) -> None:
        e = self.e
        for o in e.live_orders():
            e.cancel(o)
        for leg in (0, 1):
            if abs(e.pos[leg]) > 0:
                e.take(leg, -1 if e.pos[leg] > 0 else 1, abs(e.pos[leg]), "flatten")


class MakeOne(_Working):
    name = "b_make_one"

    def __init__(self, *a, z_cancel: float | None = None, exit_timeout: int = 200, hedge_batch: int = 0, **k):
        super().__init__(*a, **k)
        self.z_cancel = z_cancel if z_cancel is not None else 0.8 * self.c.z_in
        self.exit_timeout = exit_timeout
        self.hedge_batch = hedge_batch
        self.exit_i = -1
        self.stopped = False

    def step(self, i: int) -> None:
        e = self.e
        z = self.sg["z"][i]
        self.stopped = False
        ns = self.next_state(i)
        if ns != self.state:
            if ns == 0:
                self.exit_i = i
            else:
                self.entry_i = i
            self.state = ns
        if self.stopped:
            self.flatten(i)
        else:
            tq = self.target_qty(self.state, i)
            filled_any = abs(e.pos[self.L]) * e.mid[self.L][i] >= 0.5 * e.min_notional[self.L]
            if self.state != 0 and not filled_any and math.isfinite(z) and abs(z) < self.z_cancel:
                self.state = 0  # the signal went away before any fill: stand down
                for o in e.live_orders():
                    e.cancel(o)
            elif self.state == 0 and filled_any and self.exit_i >= 0 and i - self.exit_i >= self.exit_timeout:
                self.flatten(i)  # passive exit timed out
                self.track_hedge(i)
                return
            else:
                self.work(self.L, tq[self.L] if self.state != 0 else 0.0, i, "make")
        if not self.stopped:  # never re-hedge in the step that flattened (the flatten already closes both legs)
            self.hedge(i)
        self.track_hedge(i)


class MakerMaker(_Working):
    name = "c_maker_maker"

    def __init__(self, *a, leg_timeout: int = 20, exit_timeout: int = 200, **k):
        super().__init__(*a, **k)
        self.leg_timeout = leg_timeout
        self.exit_timeout = exit_timeout
        self.exit_i = -1
        self.stopped = False

    def step(self, i: int) -> None:
        e = self.e
        z = self.sg["z"][i]
        self.stopped = False
        ns = self.next_state(i)
        if ns != self.state:
            if ns == 0:
                self.exit_i = i
            else:
                self.entry_i = i
            self.state = ns
        if self.stopped:
            self.flatten(i)
            self.track_hedge(i)
            return
        tq = self.target_qty(self.state, i)
        any_pos = any(abs(e.pos[j]) * e.mid[j][i] >= 0.5 * e.min_notional[j] for j in (0, 1))
        if self.state != 0 and not any_pos and math.isfinite(z) and abs(z) < 0.8 * self.c.z_in:
            self.state = 0
            for o in e.live_orders():
                e.cancel(o)
            self.track_hedge(i)
            return
        if self.state == 0 and any_pos and self.exit_i >= 0 and i - self.exit_i >= self.exit_timeout:
            self.flatten(i)
            self.track_hedge(i)
            return
        for leg in (0, 1):
            self.work(leg, tq[leg] if self.state != 0 else 0.0, i, "make")
        # legging control: the leg that lags the other by more than one minimum order is completed with a taker after
        # leg_timeout candles of imbalance
        self.track_hedge(i)
        if self.unhedged_since >= 0 and i - self.unhedged_since >= self.leg_timeout:
            b = self.sg["beta"][i]
            na, nb = e.pos[0] * e.mid[0][i], e.pos[1] * e.mid[1][i]
            lag = 0 if abs(b * na) < abs(nb) else 1  # the leg with less hedge-equivalent exposure lags
            want = (-nb / (b * e.mid[0][i])) if lag == 0 else (-b * na / e.mid[1][i])
            d = want - e.pos[lag]
            if abs(d) * e.mid[lag][i] >= 0.5 * e.min_notional[lag]:
                for o in e.live_orders(lag):
                    e.cancel(o)
                e.take(lag, 1 if d > 0 else -1, abs(d), "leg_complete")


@dataclass
class ASCfg:
    c_skew: float = 0.5  # inventory skew per unit, in units of the spread's sd (sets gamma)
    kappa: float = 0.0  # fill-intensity decay per sd of distance (from calibration); 0 = use delta_floor only
    q_max: int = 2
    p_max: float = 0.2  # ADF guard
    z_break: float = 3.5
    guard: bool = True
    requote_sd: float = 0.25  # move a resting quote when its target moved by more than this many sd (or 2 ticks)
    delta_floor: float = 0.5  # minimum half-width in sd


class ASQuote(_Working):
    name = "d_as_quote"

    def __init__(self, *a, asc: ASCfg | None = None, guard_arr: np.ndarray | None = None, hedge_batch: int = 0, **k):
        super().__init__(*a, **k)
        self.a = asc or ASCfg()
        self.guard = guard_arr
        self.hedge_batch = hedge_batch
        self.q_path_max = 0.0

    def delta_sd(self) -> float:
        """A-S half-width in sd units, with gamma set so that gamma * sig^2 * tau = c_skew sd per unit and kappa in 1/sd:
        delta = c_skew / 2 + ln(1 + gamma / kappa) / gamma with gamma = c_skew (in sd units, tau absorbed)."""
        g, k = self.a.c_skew, self.a.kappa
        d = g / 2 + (math.log(1 + g / k) / g if k > 0 else 0.0)
        return max(d, self.a.delta_floor)

    def units(self, i: int) -> float:
        """Inventory in spread units, measured on the maker leg (+ = long the spread)."""
        e = self.e
        if self.L == 0:
            return e.pos[0] * e.mid[0][i] / self.n_unit
        return -e.pos[1] * e.mid[1][i] / (self.sg["beta"][i] * self.n_unit)

    def leg_px(self, level: float, i: int, side_spread: int) -> tuple[int, float]:
        """Maker-leg order (side, price) that buys (side_spread=+1) or sells the spread at log-spread `level`."""
        e = self.e
        b = self.sg["beta"][i]
        off = self.sg["off"][i] if "off" in self.sg else 0.0
        if self.L == 0:
            lp = level - off + b * math.log(e.mid[1][i])
            side = side_spread
        else:
            lp = (math.log(e.mid[0][i]) + off - level) / b
            side = -side_spread
        return side, round_px(math.exp(lp), e.tick[self.L], side)

    def step(self, i: int) -> None:
        e = self.e
        sg = self.sg
        mu, sd, z = sg["mu"][i], sg["sd"][i], sg["z"][i]
        q = self.units(i)
        self.q_path_max = max(self.q_path_max, abs(q))
        if not (math.isfinite(mu) and math.isfinite(sd) and sd > 0):
            self.hedge(i)
            self.track_hedge(i)
            return
        broken = bool(self.a.guard and ((self.guard is not None and self.guard[i]) or abs(z) > self.a.z_break))
        if abs(z) >= self.c.z_stop and abs(q) > 0.25:
            # the spread ran beyond the stop with inventory on: flatten (both legs taker)
            if (q > 0 and z < 0) or (q < 0 and z > 0):
                self.flatten(i)
                self.track_hedge(i)
                return
        r = mu - q * self.a.c_skew * sd
        dlt = self.delta_sd() * sd
        want = {}
        if q < self.a.q_max - 0.5 and not (broken and q >= 0):
            want[1] = r - dlt  # buy the spread
        if q > -self.a.q_max + 0.5 and not (broken and q <= 0):
            want[-1] = r + dlt  # sell the spread
        live = e.live_orders(self.L)
        L = self.L
        for ss, lvl in want.items():
            side, px = self.leg_px(lvl, i, ss)
            # never cross: clamp to the passive touch
            px = min(px, e.bid[L][i]) if side > 0 and px >= e.ask[L][i] else px
            px = max(px, e.ask[L][i]) if side < 0 and px <= e.bid[L][i] else px
            qty = self.n_unit / e.mid[L][i] if L == 0 else self.sg["beta"][i] * self.n_unit / e.mid[L][i]
            cur = [o for o in live if o.side == side]
            tol = max(2 * e.tick[L], self.a.requote_sd * sd * e.mid[L][i])
            if cur and abs(cur[0].px - px) <= tol:
                for o in cur[1:]:
                    e.cancel(o)
                continue
            for o in cur:
                e.cancel(o)
            e.place(L, side, px, qty, "quote")
        for o in live:
            ss = o.side if L == 0 else -o.side
            if ss not in want:
                e.cancel(o)
        self.hedge(i)
        self.track_hedge(i)


def kappa_from_data(df: pd.DataFrame, sig: dict, maker_leg: int, grid=(0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0)) -> dict:
    """Fill intensity vs distance: for a resting maker-leg order that buys the spread at mu - d * sd (and sells at
    mu + d * sd), the share of candles in which the maker leg's prints trade THROUGH that price. Fit
    log(lambda) = log(A) - kappa * d by OLS. Calibration data only."""
    s, mu, sd = sig["s"], sig["mu"], sig["sd"]
    ok = np.isfinite(mu) & np.isfinite(sd) & (sd > 0)
    L = maker_leg
    lm = df["lmid_a" if L == 0 else "lmid_b"].to_numpy()
    lo = np.log(df["low_a" if L == 0 else "low_b"].to_numpy())
    hi = np.log(df["high_a" if L == 0 else "high_b"].to_numpy())
    # the maker-leg log price that corresponds to spread level x, given the other leg at its current mid
    lam = []
    for d in grid:
        if L == 0:
            buy = lm + (mu - d * sd - s)  # spread level mu - d*sd -> A price
            sell = lm + (mu + d * sd - s)
            buy, sell = np.r_[np.nan, buy[:-1]], np.r_[np.nan, sell[:-1]]  # quoted at i - 1, tested on candle i
            hit = (lo < buy) | (hi > sell)
        else:
            buy = lm - (mu - d * sd - s)  # buying the spread = selling B: B higher when the spread level is lower
            sell = lm - (mu + d * sd - s)
            buy, sell = np.r_[np.nan, buy[:-1]], np.r_[np.nan, sell[:-1]]
            hit = (hi > buy) | (lo < sell)
        v = ok & np.isfinite(lo) & np.isfinite(hi) & np.isfinite(buy) & ~df.gap.to_numpy()
        lam.append(float(np.mean(hit[v])) / 2)
    lam = np.array(lam)
    g = np.array(grid)
    use = lam > 0
    slope, icpt = np.polyfit(g[use], np.log(lam[use]), 1) if use.sum() >= 3 else (float("nan"), float("nan"))
    return {"grid": list(g), "lambda_per_candle": list(lam), "kappa": float(-slope), "A": float(math.exp(icpt))}
