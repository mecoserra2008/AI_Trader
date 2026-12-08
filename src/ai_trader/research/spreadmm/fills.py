"""Maker / taker fill model on 3 s candles (or 1 s forward bars). Pure functions: unit-tested in tests/test_spreadmm.py.

The rules (diary 2026-12-08 "SPREADMM: fill model ..."), fixed before any P&L was computed:

trade-through   a resting BUY at px fills in full, at px, only if a print in a candle where the order is live is strictly
                below px (by more than half a tick); a SELL only if a print is strictly above px.
touch + queue   if the candle's extreme print equals px, the order fills only after the taker volume attributed to px has
                consumed the queue ahead of it. Attributed volume = the candle's taker notional on the hitting side, all
                of it when the candle printed at a single price (high == low), else `touch_share` of it. The queue ahead
                is set when the order joins (back of the queue: the full L1 size there; zero when the order improves the
                touch) and only trades reduce it: no credit for cancellations ahead of us (pessimistic).
post-only       an order that would cross the opposite touch at activation is rejected.
latency         handled by the engine: an order decided at the close of candle k is live from candle k + 1, and a cancel
                decided at the close of candle k takes effect at the END of candle k + 1 (it can still be filled there).
taker           a marketable order pays the touch plus the IX impact law beyond it (research/reports/ix_2026-12-05.md):
                impact_bp = max(0.378 * sigma_1m_bp * sqrt(Q / V1m), 12.5 * Q / depth25_side), Q in quote currency.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

IX_VOL_COEF = 0.378  # IX section 4: volume law fitted on discovery
IX_DEPTH_COEF = 12.5  # IX section 4: uniform-depth book walk (floor)


@dataclass
class Order:
    """A resting limit order. qty in base units; queue_ahead in quote notional."""

    oid: int
    leg: int  # 0 = leg A, 1 = leg B
    side: int  # +1 buy, -1 sell
    px: float
    qty: float  # remaining base quantity
    live_from: int  # first candle index in which it can fill
    queue_ahead: float  # quote notional ahead of us at our price
    tag: str = ""
    cancel_at: int | None = None  # last candle index in which it can still fill (cancel latency); None = resting
    placed_at: int = 0  # candle index of the decision
    filled: float = 0.0
    meta: dict = field(default_factory=dict)


def is_crossing(side: int, px: float, bid: float, ask: float, tick: float) -> bool:
    """Post-only check: a buy at or above the ask (or a sell at or below the bid) would take liquidity."""
    eps = 0.5 * tick
    return px >= ask - eps if side > 0 else px <= bid + eps


def join_queue(side: int, px: float, bid: float, ask: float, tick: float, l1_notional: float, queue_factor: float = 1.0) -> float:
    """Queue ahead (quote notional) when a post-only order joins at px.

    Improving the touch (inside the spread): nothing ahead. At the touch: the full L1 queue x queue_factor (back of the
    queue). Behind the touch: the size at that level is unknown, so the L1 size x queue_factor is used as well."""
    eps = 0.5 * tick
    if side > 0:
        improves = px > bid + eps
    else:
        improves = px < ask - eps
    return 0.0 if improves else max(l1_notional, 0.0) * queue_factor


def maker_fill(o: Order, low: float, high: float, buy_notional: float, sell_notional: float, tick: float,
               touch_share: float = 0.5) -> tuple[float, str]:
    """Fill of one resting order inside one candle. Returns (filled base qty, how): how in {"", "through", "queue"}.

    Mutates o.queue_ahead (the queue is consumed by trades at our price even when we do not fill). The fill price is
    always o.px (a limit order never fills better than its price on a trade-through of a single level)."""
    if o.qty <= 0 or not (math.isfinite(low) and math.isfinite(high)):
        return 0.0, ""
    eps = 0.5 * tick
    if o.side > 0:
        if low < o.px - eps:
            return o.qty, "through"
        if abs(low - o.px) <= eps:
            hit = sell_notional * (1.0 if high - low <= eps else touch_share)
        else:
            return 0.0, ""
    else:
        if high > o.px + eps:
            return o.qty, "through"
        if abs(high - o.px) <= eps:
            hit = buy_notional * (1.0 if high - low <= eps else touch_share)
        else:
            return 0.0, ""
    if hit <= 0:
        return 0.0, ""
    if o.queue_ahead >= hit:
        o.queue_ahead -= hit
        return 0.0, ""
    excess = hit - o.queue_ahead
    o.queue_ahead = 0.0
    q = min(o.qty, excess / o.px)
    return q, "queue" if q > 0 else ""


def impact_bp(q_notional: float, sigma_1m_bp: float, v1m: float, depth_side: float) -> float:
    """IX slippage beyond the touch, in bp (0 when inputs are missing)."""
    a = IX_VOL_COEF * sigma_1m_bp * math.sqrt(q_notional / v1m) if v1m > 0 and sigma_1m_bp > 0 else 0.0
    b = IX_DEPTH_COEF * q_notional / depth_side if depth_side > 0 else 0.0
    return max(a, b)


def taker_price(side: int, bid: float, ask: float, q_notional: float, sigma_1m_bp: float = 0.0, v1m: float = 0.0,
                depth_side: float = 0.0) -> float:
    """Price of a marketable order: the touch on the far side plus the IX impact beyond it."""
    imp = impact_bp(q_notional, sigma_1m_bp, v1m, depth_side) / 1e4
    return ask * (1 + imp) if side > 0 else bid * (1 - imp)


def round_px(px: float, tick: float, side: int) -> float:
    """Round a quote to the tick, passively (a buy down, a sell up)."""
    k = px / tick
    k = math.floor(k + 1e-9) if side > 0 else math.ceil(k - 1e-9)
    return round(k * tick, 10)


def round_qty(q: float, step: float) -> float:
    return round(math.floor(q / step + 1e-9) * step, 10)
