"""Book v1b crypto trend sleeve as a paper decision-session candidate source (`bookv1_specA`; user-approved 2026-12-26).

Why: of ~2,150 decision-session candidates since November only one was a long. The replay of 2026-12-26
(research/diary/2026-12-26.md) found no side filter: from 2026-11-01 to 12-26 the 8 session symbols (DEFAULT) never had
a 4h close with s >= +0.30 on either sleeve (zoo_ew max +0.23, tsmom_30d max < 0; BTC -45% log over the window), so the
sleeves were genuinely short. The only coin with long signals was ENAUSDT (48 zoo_ew closes >= +0.30 since 12-17),
which is in Book v1b and universe L but not in the session list. This source adds the Book v1b crypto sleeve
(docs/BOOK_V1.md section 1) to the sessions, with both sides.

Spec A per coin, the frozen WS16 implementation (agent.trend_sleeves is imported, never edited: its sha256 is pinned in
the Book v1 frozen spec; nothing is re-fitted):
  coins   BTCUSDT ETHUSDT AVAXUSDT SOLUSDT ENAUSDT SUIUSDT (frozen in Book v1; nothing added or dropped on performance)
  signal  s = trend_zoo.ensemble on Bybit linear 4h closes (trend_sleeves.symbol_signals(sym, as_of)["zoo_ew"])
  entry   flat in this sleeve and |s| >= 0.30 at the latest 4h close, side = sign(s) (long or short)
  stop    4.0 x sigma_risk_next (per 4h bar) from the decision price, never beyond the applied H-STOP1 cap
          (trend_sleeves.stop_k); no target
  exit    the first 4h close with s x side <= 0 (a deterministic rule exit sent by the harness, never Claude's)
  re-entry after a stop: none until s x side <= 0 at a 4h close after the stop
  E[R]    trend_sleeves.PRIOR_NET_R (the WS16 forward expectation of spec A, net of costs), checked by the engine
The candidates go through the same bias gate (as zoo_ensemble), the same paper EV gate, book checks and the same Rust
risk engine as every other candidate (family "trend": risk.yaml max_positions_per_cluster counts them with the WS16
sleeves). The H-WS16-15 kill of spec A (trend_zoo_ew) applies here too: the same signal and trade layer.
On BTC / ETH / SOL / AVAX the candidate is the same bet as trend_zoo_ew's (flagged); it is kept as its own sleeve so
the scorecard can score the Book v1b coin list on its own.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Any

import numpy as np

from ai_trader.agent import trend_sleeves as ts

VERSION = "bookv1_sleeve.v1"
NAME = "bookv1_specA"
PREFIX = "bv1"
SIGNAL = "zoo_ew"                    # spec A
SPEC = "A"
KILL_FROM = "trend_zoo_ew"           # the H-WS16-15 kill latch of spec A also stops this sleeve
FAMILY = "trend"
GATE_STRATEGY = "zoo_ensemble"
COINS = ("BTCUSDT", "ETHUSDT", "AVAXUSDT", "SOLUSDT", "ENAUSDT", "SUIUSDT")
DUPLICATE_OF = {sym: "trend_zoo_ew" for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "AVAXUSDT", "ADAUSDT", "LINKUSDT", "XRPUSDT", "DOGEUSDT")}


def _side(x: Any) -> int:
    return 1 if str(x).lower() == "long" else -1


def candidates(sym: str, px: float, sg: ts.SymbolSignals, *, weekend: bool, cap: float, min_sig: float, cell: str | None,
               cluster: str = "other", with_ws16: bool = True) -> list:
    """The sleeve's entry candidate for `sym` at the latest 4h close of `sg` (point in time: `sg` is as of the session),
    or [] when the coin is not in COINS, the history is too short or |s| < THETA. Book state (flat in the sleeve,
    re-entry, kill, engine caps) is applied by agent.decision.prepare as for the WS16 sleeves. `with_ws16`: the WS16
    sleeves are also built for this symbol this session (the duplicate flag)."""
    from ai_trader.agent.session import TICK_MARGIN, Candidate

    if sym not in COINS or not sg.warm or len(sg) == 0:
        return []
    sig4 = float(sg.sigma4[-1])
    s = sg.last(SIGNAL)
    if not (math.isfinite(s) and abs(s) >= ts.THETA and math.isfinite(sig4) and sig4 > 0):
        return []
    k = ts.stop_k(cap)
    d = 1 if s > 0 else -1
    stop = px * math.exp(-d * k * sig4)
    from ai_trader.agent.session import WEEKEND_ENTRY_OK   # user 2027-01-02: bookv1_specA enters on weekends too

    blocked = "TradFi weekend: no new directional entries (S4)" if weekend and NAME not in WEEKEND_ENTRY_OK else None
    if k < min_sig * (1 + TICK_MARGIN):
        blocked = blocked or f"stop {k:.2f} sigma inside min_stop_distance_sigma {min_sig}"
    flags = [f"stop_capped {ts.STOP_K:.2f}->{k:.2f} sigma (cap {cap:.2f})"] if k < ts.STOP_K * (1 - TICK_MARGIN) - 1e-9 else []
    if with_ws16 and sym in DUPLICATE_OF:
        flags.append(f"same signal and placement as {DUPLICATE_OF[sym]} on {sym} (one bet; one position per symbol)")
    lc = sg.last_close()
    close_iso = lc.isoformat() if lc else None
    return [Candidate(f"{PREFIX}-{sym[:4]}", sym, NAME, "long" if d > 0 else "short", "limit", px, stop, None, None, None, None, blocked,
                      f"Book v1b crypto sleeve, spec {SPEC} {SIGNAL} s {s:+.2f} at the {close_iso[11:16] if close_iso else '?'}Z close in {cell}; "
                      f"exit at the first 4h close with s x side <= 0, no target", cluster, sigma_per_bar=sig4, freq="4h", stop_sigma=k, flags=flags,
                      exit_rule="signal_flat", sleeve_signal=s, expected_r=ts.PRIOR_NET_R, signal_close=close_iso)]


def reentry_block(symbol: str, side: str, trades: list[dict], sg: ts.SymbolSignals) -> str | None:
    """trend_sleeves.reentry_block for this sleeve: no same-side re-entry after a stop until s x side <= 0 at a 4h close
    after it (a flip re-arms at once). `trades`: the paper book's closed trades."""
    mine = [t for t in trades if t.get("strategy") == NAME and t.get("symbol") == symbol]
    if not mine:
        return None
    last = max(mine, key=lambda t: t.get("closed_ts", 0))
    if last.get("exit_reason") != "stop":
        return None
    d = _side(last["side"])
    if _side(side) != d:
        return None
    after = sg.close_ms > int(last["closed_ts"])
    if np.any(sg.s[SIGNAL][after] * d <= ts.EXIT_THR):
        return None
    return (f"no re-entry after the {str(last['side']).lower()} stop at {datetime.fromtimestamp(last['closed_ts'] / 1000, UTC):%m-%d %H:%M}Z "
            f"until s x side <= 0 at a 4h close (spec A trade layer)")


def exits_due(positions: list[dict], as_of: datetime, signals_fn, errors: list[str] | None = None) -> list[dict]:
    """trend_sleeves.exits_due for this sleeve's open positions: the first 4h close after the position opened with
    s x side <= 0 (`late` when it is not the latest close). Same output format, so agent.decision sends them as rule exits."""
    out = []
    for p in positions:
        if p.get("strategy") != NAME or p.get("exit_requested"):
            continue
        try:
            sg = signals_fn(p["symbol"], as_of)
        except Exception as e:
            if errors is None:
                raise
            errors.append(f"{p['symbol']}: {type(e).__name__}: {str(e)[:160]}")
            continue
        d = _side(p["side"])
        idx = np.nonzero((sg.close_ms > int(p["opened_ts"])) & (sg.s[SIGNAL] * d <= ts.EXIT_THR))[0]
        if len(idx) == 0:
            continue
        i = int(idx[0])
        out.append({"position_id": p["id"], "symbol": p["symbol"], "strategy": NAME, "family": p.get("family", FAMILY), "side": str(p["side"]).lower(),
                    "close_ts": datetime.fromtimestamp(int(sg.close_ms[i]) / 1000, UTC).isoformat(), "s": float(sg.s[SIGNAL][i]),
                    "s_now": sg.last(SIGNAL), "late": i != len(sg) - 1, "mark": p.get("mark") or p.get("entry_price")})
    return out


def signal_key(sleeve: str) -> str | None:
    """The trend_sleeves signal key an own-exit sleeve exits on (scorecard): this sleeve's, or a WS16 sleeve's."""
    if sleeve == NAME:
        return SIGNAL
    spec = ts.SLEEVES.get(sleeve)
    return spec.signal if spec is not None else None


def describe() -> str:
    return (f"Book v1b crypto sleeve {NAME} (spec {SPEC} {SIGNAL} per coin on {', '.join(c[:-4] for c in COINS)}; docs/BOOK_V1.md): the same trade layer, "
            f"both sides; the spec A kill applies; on coins shared with trend_zoo_ew it is the same bet (one position per symbol).")


__all__ = ["COINS", "FAMILY", "GATE_STRATEGY", "KILL_FROM", "NAME", "PREFIX", "SIGNAL", "VERSION", "candidates", "describe", "exits_due",
           "reentry_block", "signal_key"]
