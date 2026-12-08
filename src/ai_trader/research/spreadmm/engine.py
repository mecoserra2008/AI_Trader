"""Event-driven two-leg simulator on the joint 3 s grid (data.load_pair). Research only.

Per candle i, in this order:
  1. gap: if the grid jumped (no data for > GAP_S), every resting order is cancelled at the last candle before the gap
     (the data cannot say what would have filled) and positions are marked through the gap (the move is booked).
  2. funding settlements in (t[i-1], t[i]] are charged on the positions held (long pays a positive rate).
  3. delayed takers (taker_delay = 1) execute at the touch of candle i.
  4. maker fills: every order live in candle i (live_from <= i) is tested against candle i's prints (fills.maker_fill);
     orders whose cancel took effect at i are dropped after this step (a cancel is not instantaneous).
  5. the strategy decides at the close of candle i (it sees only data <= i): place / cancel / take.

Accounting per fill: cash, fee (maker / taker bps of notional), and the execution edge vs a reference mid:
  maker fill in candle i: ref = mid at the close of i - 1 (the last mid the quote was decided on): edge = side*(ref - px)
  taker fill: ref = mid at the decision close: edge = side*(ref - px) (negative: half spread + impact)
Total P&L = edge + inventory (mark-to-market of positions after the fill price is replaced by the reference mid)
            - fees - funding. Inventory P&L is computed as the residual; it contains adverse selection, which is
            measured separately with markouts (mid moves after each fill at the fill-candle close and +9 s / +60 s).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ai_trader.research.spreadmm.fills import Order, is_crossing, join_queue, maker_fill, round_qty, taker_price

MARK_H = {"0-3s": 0, "9s": 3, "60s": 20}  # markout horizons in candles after the fill candle's close


@dataclass
class Fill:
    i: int
    leg: int
    side: int
    qty: float
    px: float
    ref_mid: float
    fee: float
    kind: str  # maker | taker
    how: str  # through | queue | taker
    tag: str


@dataclass
class EngineCfg:
    queue_factor: float = 1.0  # queue ahead = factor x L1 size when joining (1 = back of the full queue)
    touch_share: float = 0.5  # share of a multi-price candle's taker volume attributed to our price
    taker_delay: int = 0  # 0: takers at the decision close's touch; 1: at the next candle's touch
    maker_fee_override: tuple[float | None, float | None] = (None, None)
    fees: tuple[float, float] | None = None  # (maker_bps, taker_bps) on both legs, overriding config/fees.yaml


class Engine:
    def __init__(self, df: pd.DataFrame, funding: pd.DataFrame | None = None, cfg: EngineCfg | None = None):
        self.cfg = cfg or EngineCfg()
        self.df = df
        sp = df.attrs["specs"]
        self.sym = [df.attrs["A"], df.attrs["B"]]
        self.spec = [sp[self.sym[0]], sp[self.sym[1]]]
        self.tick = [s["tick"] for s in self.spec]
        self.step = [s["qty_step"] for s in self.spec]
        self.min_notional = [max(s["min_notional"], s["min_qty"] * 1.0) for s in self.spec]
        mk = [s["maker_bps"] for s in self.spec]
        for j in (0, 1):
            if self.cfg.maker_fee_override[j] is not None:
                mk[j] = self.cfg.maker_fee_override[j]
        self.maker_bps = mk
        self.taker_bps = [s["taker_bps"] for s in self.spec]
        if self.cfg.fees is not None:
            self.maker_bps = [self.cfg.fees[0]] * 2
            self.taker_bps = [self.cfg.fees[1]] * 2
        g = lambda c: [df[c + "_a"].to_numpy(float), df[c + "_b"].to_numpy(float)]  # noqa: E731
        self.hi, self.lo = g("high"), g("low")
        self.bn, self.sn = [np.nan_to_num(x) for x in g("buy_notional")], [np.nan_to_num(x) for x in g("sell_notional")]
        self.bid, self.ask, self.mid = g("bid"), g("ask"), g("mid")
        self.l1b, self.l1a = g("l1_bid"), g("l1_ask")
        self.sig, self.v1m = [np.nan_to_num(x) for x in g("sig1m_bp")], [np.nan_to_num(x) for x in g("v1m")]
        self.db, self.da = [np.nan_to_num(x) for x in g("depth_bid_25")], [np.nan_to_num(x) for x in g("depth_ask_25")]
        self.t = df.t.to_numpy(np.int64)
        self.gap = df.gap.to_numpy(bool)
        self.n = len(df)
        # funding events per leg: arrays of (t, rate)
        self.fund = []
        for s in self.sym:
            f = funding[funding.symbol == s] if funding is not None and len(funding) else pd.DataFrame(columns=["t", "rate"])
            self.fund.append((f.t.to_numpy(np.int64), f.rate.to_numpy(float)))
        self.fptr = [int(np.searchsorted(self.fund[j][0], self.t[0], side="right")) if self.n else 0 for j in (0, 1)]
        self.pos = [0.0, 0.0]
        self.cash = 0.0
        self.fees = 0.0
        self.funding_paid = 0.0
        self.edge = 0.0
        self.orders: list[Order] = []
        self.fills: list[Fill] = []
        self.new_fills: list[Fill] = []
        self.pending_takers: list[tuple] = []
        self._oid = 0
        self.i = 0
        self.n_cancels = 0
        self.n_places = 0
        self.placed_notional = 0.0
        self.n_rejects = 0
        self.n_gap_cancels = 0
        self.eq = np.full(self.n, np.nan)
        self.posA = np.zeros(self.n)
        self.posB = np.zeros(self.n)

    # ------------------------------------------------------------------ strategy API
    def place(self, leg: int, side: int, px: float, qty: float, tag: str = "") -> Order | None:
        i = self.i
        qty = round_qty(qty, self.step[leg])
        if qty <= 0 or not math.isfinite(px) or px <= 0:
            return None
        if is_crossing(side, px, self.bid[leg][i], self.ask[leg][i], self.tick[leg]):
            self.n_rejects += 1
            return None
        l1 = self.l1b[leg][i] if side > 0 else self.l1a[leg][i]
        q = join_queue(side, px, self.bid[leg][i], self.ask[leg][i], self.tick[leg], l1, self.cfg.queue_factor)
        self._oid += 1
        o = Order(self._oid, leg, side, px, qty, i + 1, q, tag=tag, placed_at=i)
        self.orders.append(o)
        self.n_places += 1
        self.placed_notional += qty * px
        return o

    def cancel(self, o: Order) -> None:
        if o.cancel_at is None and o in self.orders:
            o.cancel_at = self.i + 1  # still live during the next candle
            self.n_cancels += 1

    def take(self, leg: int, side: int, qty: float, tag: str = "") -> None:
        qty = round_qty(qty, self.step[leg])
        if qty <= 0:
            return
        if self.cfg.taker_delay > 0:
            self.pending_takers.append((self.i + self.cfg.taker_delay, leg, side, qty, tag, self.mid[leg][self.i]))
        else:
            self._taker(self.i, leg, side, qty, tag, self.mid[leg][self.i])

    def pending(self, leg: int) -> float:
        """Signed base quantity of takers decided but not yet executed (taker_delay > 0)."""
        return sum(p[2] * p[3] for p in self.pending_takers if p[1] == leg)

    def live_orders(self, leg: int | None = None, tag: str | None = None) -> list[Order]:
        return [o for o in self.orders if o.cancel_at is None and (leg is None or o.leg == leg) and (tag is None or o.tag == tag)]

    def notional(self, leg: int, i: int | None = None) -> float:
        return self.pos[leg] * self.mid[leg][self.i if i is None else i]

    # ------------------------------------------------------------------ internals
    def _book(self, i: int, leg: int, side: int, qty: float, px: float, ref: float, kind: str, how: str, tag: str) -> Fill:
        fee = abs(qty * px) * (self.maker_bps[leg] if kind == "maker" else self.taker_bps[leg]) / 1e4
        self.pos[leg] += side * qty
        self.cash -= side * qty * px + fee  # fees are paid in cash (equity is net of fees)
        self.fees += fee
        self.edge += side * (ref - px) * qty
        f = Fill(i, leg, side, qty, px, ref, fee, kind, how, tag)
        self.fills.append(f)
        self.new_fills.append(f)
        return f

    def _taker(self, i: int, leg: int, side: int, qty: float, tag: str, ref: float) -> None:
        qn = qty * self.mid[leg][i]
        depth = self.da[leg][i] if side > 0 else self.db[leg][i]
        px = taker_price(side, self.bid[leg][i], self.ask[leg][i], qn, self.sig[leg][i], self.v1m[leg][i], depth)
        self._book(i, leg, side, qty, px, ref, "taker", "taker", tag)

    def _funding(self, i: int) -> None:
        for j in (0, 1):
            ts, rs = self.fund[j]
            k = self.fptr[j]
            while k < len(ts) and ts[k] <= self.t[i]:
                pay = self.pos[j] * self.mid[j][i] * rs[k]
                self.funding_paid += pay
                self.cash -= pay
                k += 1
            self.fptr[j] = k

    def run(self, strategy) -> "Engine":
        strategy.attach(self)
        for i in range(self.n):
            self.i = i
            self.new_fills = []
            if self.gap[i] and i > 0:
                for o in self.orders:
                    self.n_gap_cancels += 1
                self.orders = []
                strategy.on_gap(i)
            self._funding(i)
            if self.pending_takers:
                due = [p for p in self.pending_takers if p[0] <= i]
                self.pending_takers = [p for p in self.pending_takers if p[0] > i]
                for _, leg, side, qty, tag, ref in due:
                    self._taker(i, leg, side, qty, tag, ref)
            if self.orders:
                keep = []
                for o in self.orders:
                    if o.live_from <= i:
                        leg = o.leg
                        q, how = maker_fill(o, self.lo[leg][i], self.hi[leg][i], self.bn[leg][i], self.sn[leg][i],
                                            self.tick[leg], self.cfg.touch_share)
                        # the venue fills in lot multiples: a queue fill below one lot is lost (conservative)
                        q = min(round_qty(q, self.step[leg]), o.qty) if how == "queue" else q
                        if q > 0:
                            ref = self.mid[leg][i - 1] if i > 0 else self.mid[leg][i]
                            self._book(i, leg, o.side, q, o.px, ref, "maker", how, o.tag)
                            o.qty = round(o.qty - q, 10)
                            o.filled += q
                    if o.qty > 1e-12 and (o.cancel_at is None or o.cancel_at > i):
                        keep.append(o)
                self.orders = keep
            strategy.step(i)
            self.eq[i] = self.cash + self.pos[0] * self.mid[0][i] + self.pos[1] * self.mid[1][i]
            self.posA[i], self.posB[i] = self.pos[0], self.pos[1]
        return self

    # ------------------------------------------------------------------ results
    def fills_frame(self) -> pd.DataFrame:
        if not self.fills:
            return pd.DataFrame(columns=["i", "leg", "side", "qty", "px", "ref_mid", "fee", "kind", "how", "tag"])
        f = pd.DataFrame([vars(x) for x in self.fills])
        f["t"] = self.t[f.i.to_numpy()]
        f["notional"] = f.qty * f.px
        for name, h in MARK_H.items():
            k = np.minimum(f.i.to_numpy() + h, self.n - 1)
            m = np.where(f.leg.to_numpy() == 0, self.mid[0][k], self.mid[1][k])
            # markout vs the fill price (bp): > 0 good for us; and the mid move since the reference (adverse selection)
            f[f"mo_{name}"] = f.side * (m - f.px) / f.px * 1e4
            f[f"as_{name}"] = f.side * (m - f.ref_mid) / f.ref_mid * 1e4
        f["edge_bp"] = f.side * (f.ref_mid - f.px) / f.px * 1e4
        return f
