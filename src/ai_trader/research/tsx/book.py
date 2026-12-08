"""TSX pair book: z-score mean reversion of a spread signal, executed on two perp legs with real costs and funding.

Execution (conservative, gap-aware): the signal is read at the close of bar t; orders fill at the OPEN of bar t + 1 (so a
gap between bars, e.g. a news jump, is taken in full: no stop is assumed to fill at its trigger level). Exits trigger on
|z| <= z_out (reversion), |z| >= z_stop (stop), a time stop of `max_hold` bars, or the gate switching off; they fill at the
next open as well.

Positions: +1 = long the spread = long SPCX $1, short TSLA $h (h = hedge ratio fixed at entry; 1 for the log ratio).
Dollar P&L uses share counts fixed at entry (simple returns, labelled dollar P&L), per $1 of SPCX-leg notional, in bp.
Costs (per leg, per side, bp of that leg's notional): entries `c_in` (pegged maker 2.0 + 1.3 adverse-fill bp, H-EXE1), exits
`c_out` (taker 5.5 + slippage). Funding at every settlement: a long leg pays rate x notional, a short leg receives it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BookSpec:
    z_in: float = 2.0
    z_out: float = 0.0
    z_stop: float = 4.5
    max_hold: int = 288
    c_in: float = 3.3       # bp per leg
    c_out: float = 7.5      # bp per leg (taker 5.5 + 2 slip)
    entry_session_only: bool = True
    name: str = ""


def zscore(x: np.ndarray, L: int, min_frac: float = 0.8) -> np.ndarray:
    s = pd.Series(x)
    m = s.rolling(L, min_periods=int(L * min_frac)).mean()
    sd = s.rolling(L, min_periods=int(L * min_frac)).std()
    return ((s - m) / sd.where(sd > 0)).to_numpy()


def run(p: pd.DataFrame, z: np.ndarray, spec: BookSpec, hedge: np.ndarray | None = None, gate: np.ndarray | None = None
        ) -> tuple[pd.DataFrame, np.ndarray]:
    """Simulate the book. p: panel with s_o, t_o, fund_s, fund_t, session. Returns (trades, per-bar net P&L in bp)."""
    n = len(p)
    so, to = p.s_o.to_numpy(), p.t_o.to_numpy()
    fs, ft = p.fund_s.to_numpy(), p.fund_t.to_numpy()
    sess = p.session.to_numpy() if spec.entry_session_only else np.ones(n, bool)
    g = np.ones(n, bool) if gate is None else np.asarray(gate, bool)
    h_arr = np.ones(n) if hedge is None else np.asarray(hedge, float)
    pnl = np.zeros(n)
    trades = []
    pos, i = 0, 0
    while i < n - 1:
        zi = z[i]
        if pos == 0:
            if np.isfinite(zi) and sess[i] and g[i] and abs(zi) >= spec.z_in and abs(zi) < spec.z_stop and np.isfinite(h_arr[i]):
                pos = -1 if zi > 0 else 1        # spread rich -> short it
                e = i + 1                         # fill at the open of bar e
                hh = float(h_arr[i])
                ns, nt = 1.0 / so[e], hh / to[e]  # shares per $1 SPCX notional
                cost = spec.c_in * (1 + hh)
                pnl[e] -= cost
                fund = 0.0
                j = e
                reason = "end"
                # mark to market bar by bar: P&L of bar j accrues from open j to open j + 1
                while j < n - 1:
                    d = pos * (ns * (so[j + 1] - so[j]) - nt * (to[j + 1] - to[j])) * 1e4
                    # funding settles at the close of bar j (= open j+1); long pays positive rates
                    f = -pos * (ns * so[j + 1] * fs[j] - nt * to[j + 1] * ft[j]) * 1e4
                    pnl[j] += d + f
                    fund += f
                    zj = z[j]
                    held = j - e + 1
                    if not np.isfinite(zj):
                        pass
                    elif (pos == -1 and zj <= spec.z_out) or (pos == 1 and zj >= -spec.z_out):
                        reason = "revert"
                    elif abs(zj) >= spec.z_stop:
                        reason = "stop"
                    elif held >= spec.max_hold:
                        reason = "time"
                    elif not g[j]:
                        reason = "gate"
                    if reason != "end":
                        break
                    j += 1
                x = j + 1 if j < n - 1 else n - 1     # exit fills at the open of bar x
                notional_out = ns * so[x] + nt * to[x]
                c_exit = spec.c_out * notional_out
                pnl[min(x, n - 1)] -= c_exit
                gross = pos * (ns * (so[x] - so[e]) - nt * (to[x] - to[e])) * 1e4
                trades.append({"entry_ts": p.index[e], "exit_ts": p.index[x], "side": pos, "z_entry": float(zi), "hedge": hh,
                               "bars": int(x - e), "reason": reason, "gross_bp": gross, "cost_bp": cost + c_exit,
                               "funding_bp": fund, "net_bp": gross - cost - c_exit + fund})
                pos = 0
                i = x
                continue
        i += 1
    return pd.DataFrame(trades), pnl


def hourly(pnl: np.ndarray, idx: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(pnl, index=idx).resample("1h").sum()


def daily(pnl: np.ndarray, idx: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(pnl, index=idx).resample("1D").sum()
