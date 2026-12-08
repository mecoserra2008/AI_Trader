"""PAIRS baseline book: z-score band on a pair spread, two perp legs, real costs and funding (taker-taker baseline).

Signal at the close of bar t; fills at the OPEN of bar t + 1 (gaps are taken in full). Enter short the spread at z >= z_in,
long at z <= -z_in (while |z| < z_stop); exit when z crosses 0 (side-aware), at |z| >= z_stop, after max_hold bars, or at
the end of the data. Long the spread = $1 of leg A and $hedge of leg B (hedge = -1 for a log ratio; -k_A / k_B for LETF
implied-index spreads, e.g. +1 for SOXL / SOXS = long both; or a per-bar array, e.g. spread.geared_hedge, read at the
signal bar and fixed for the trade). Share counts are fixed at entry; dollar P&L from simple
returns (labelled dollar P&L) in bp of the A leg's entry notional. Costs per leg per side in bp of that leg's notional.
Funding at every settlement: a long leg pays rate x notional, a short leg receives it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BookSpec:
    L: int = 288
    z_in: float = 2.0
    z_stop_add: float = 3.0
    c_a: float = 6.5      # bp per side on leg A (taker 5.5 + slip)
    c_b: float = 6.5
    max_hold: int | None = None   # default L

    @property
    def z_stop(self) -> float:
        return self.z_in + self.z_stop_add


def zscore(x: np.ndarray, L: int, min_frac: float = 0.8) -> np.ndarray:
    s = pd.Series(np.asarray(x, float))
    m = s.rolling(L, min_periods=int(L * min_frac)).mean()
    sd = s.rolling(L, min_periods=int(L * min_frac)).std()
    return ((s - m) / sd.where(sd > 0)).to_numpy()


def run(p: pd.DataFrame, hedge: float | np.ndarray, spec: BookSpec, z: np.ndarray | None = None, delay: int = 0
        ) -> tuple[pd.DataFrame, np.ndarray]:
    """p: panel with a_o, b_o, fund_a, fund_b, s. Returns (trades, per-bar net P&L in bp of the A leg).
    delay: extra bars between the signal close and the fill (robustness: an edge that is last-price bounce or a stale
    print of a thin leg disappears with one bar of delay; a real deviation with a half-life of hours does not)."""
    n = len(p)
    ao, bo = p.a_o.to_numpy(float), p.b_o.to_numpy(float)
    fa, fb = p.fund_a.to_numpy(float), p.fund_b.to_numpy(float)
    z = zscore(p.s.to_numpy(), spec.L) if z is None else z
    mh = spec.max_hold or spec.L
    h_arr = np.full(n, float(hedge)) if np.isscalar(hedge) else np.asarray(hedge, float)
    pnl = np.zeros(n)
    trades = []
    i = 0
    while i < n - 1:
        zi = z[i]
        if not (np.isfinite(zi) and spec.z_in <= abs(zi) < spec.z_stop and np.isfinite(h_arr[i])):
            i += 1
            continue
        pos = -1 if zi > 0 else 1
        e = i + 1 + delay
        if e >= n - 1:
            break
        hedge = float(h_arr[i])                            # hedge known at the signal close, fixed for the trade
        qa, qb = pos / ao[e], pos * hedge / bo[e]           # shares per $1 of A notional (signed)
        c_in = spec.c_a + spec.c_b * abs(hedge)
        pnl[e] -= c_in
        fund = 0.0
        j, reason = e, "end"
        while j < n - 1:
            d = (qa * (ao[j + 1] - ao[j]) + qb * (bo[j + 1] - bo[j])) * 1e4
            f = -(qa * ao[j + 1] * fa[j] + qb * bo[j + 1] * fb[j]) * 1e4
            pnl[j] += d + f
            fund += f
            zj = z[j]
            if np.isfinite(zj):
                if (pos == -1 and zj <= 0) or (pos == 1 and zj >= 0):
                    reason = "revert"
                elif abs(zj) >= spec.z_stop:
                    reason = "stop"
                elif j - e + 1 >= mh:
                    reason = "time"
            if reason != "end":
                break
            j += 1
        x = min(j + 1 + delay, n - 1)
        for jj in range(j + 1, x):    # the delayed exit keeps the position marked to market until it fills
            pnl[jj] += (qa * (ao[jj + 1] - ao[jj]) + qb * (bo[jj + 1] - bo[jj])) * 1e4
        c_out = spec.c_a * abs(qa) * ao[x] + spec.c_b * abs(qb) * bo[x]
        pnl[x] -= c_out
        gross = (qa * (ao[x] - ao[e]) + qb * (bo[x] - bo[e])) * 1e4
        trades.append({"entry_ts": p.index[e], "exit_ts": p.index[x], "side": pos, "z_entry": float(zi), "bars": int(x - e),
                       "reason": reason, "gross_bp": float(gross), "cost_bp": float(c_in + c_out), "funding_bp": float(fund),
                       "net_bp": float(gross - c_in - c_out + fund)})
        i = x
    return pd.DataFrame(trades), pnl


def daily(pnl: np.ndarray, idx: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(pnl, index=idx).resample("1D").sum()


def trade_stats(tr: pd.DataFrame, a: str | None = None, b: str | None = None) -> dict:
    t = tr
    if len(t) and (a or b):
        m = np.ones(len(t), bool)
        if a:
            m &= t.entry_ts >= pd.Timestamp(a, tz="UTC")
        if b:
            m &= t.entry_ts < pd.Timestamp(b, tz="UTC")
        t = t[m]
    if not len(t):
        return {"trades": 0}
    return {"trades": int(len(t)), "net_bp": float(t.net_bp.mean()), "gross_bp": float(t.gross_bp.mean()),
            "cost_bp": float(t.cost_bp.mean()), "funding_bp": float(t.funding_bp.mean()), "hit": float((t.net_bp > 0).mean()),
            "gross_hit": float((t.gross_bp > 0).mean()), "worst_bp": float(t.net_bp.min()), "median_bars": float(t.bars.median()),
            "reasons": {k: int(v) for k, v in t.reason.value_counts().items()}}
