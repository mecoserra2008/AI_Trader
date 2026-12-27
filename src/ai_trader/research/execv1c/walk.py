"""EXECV1C policy walk: trend_spec.walk for spec A (zoo_ew, theta 0.30, 4-sigma 'price' stop, exit at s x side <= 0) with
the execution policy of the entry and of the signal exit as a parameter (block EXECV1C, common definitions).

OFFICIAL reproduces trend_spec.walk(sig, bars, Spec('zoo_ew')) exactly (tested): entry kind 'peg' at the close, signal
and stop exits taker. Every trade carries its decision time / price and how each leg was filled.
"""

from __future__ import annotations

import math

import numpy as np

from ai_trader.research.execv1c import common as C


def walk_policy(sig: np.ndarray, b, pol: C.Policy, m5: dict | None) -> list[dict]:
    """b: trend_spec.Bars (close_ms, close, sigma, path); m5: {'ts','lo','hi','c'} 5m bars (None -> every maker decision
    falls back to OFFICIAL)."""
    from ai_trader.research import stress as S

    path = b.path
    n = len(sig)
    a = np.searchsorted(path.ts, b.close_ms, side="left")
    a = np.r_[a, len(path)]
    out: list[dict] = []
    pos, entry, stop, ets, ebar, et = 0, 0.0, 0.0, 0, 0, 0
    kind, dec_ms, dec_px = "peg", 0, 0.0
    armed, stopped_side = True, 0
    sig = np.nan_to_num(np.asarray(sig, dtype=float))
    n_skip = 0

    def close_trade(x: float, xms: int, why: str, xkind: str, xdec_ms: int, xdec_px: float) -> None:
        out.append({"side": pos, "entry_ms": ets, "exit_ms": xms, "entry": entry, "stop": stop, "exit": x, "why": why, "gap": False,
                    "kind": kind, "ev": float("nan"), "dec_ms": dec_ms, "dec_px": dec_px, "xkind": xkind, "xdec_ms": xdec_ms,
                    "xdec_px": xdec_px})

    for t in range(n - 1):
        st = sig[t]
        if pos != 0 and st * pos <= 0.0:
            x, xms, xk = float(b.close[t]), int(b.close_ms[t]), "taker"
            if pol.exit == "chase":
                r = C.f5_exit(m5, xms, pos, x, stop, pol.T) if m5 is not None else None
                if r is None:
                    xk = "taker_fallback"
                else:
                    xk, x, xms = r[0], r[1], r[2]
            if np.isfinite(x):
                close_trade(x, xms, "signal" if xk != "stop" else "stop_in_exit", xk, int(b.close_ms[t]), float(b.close[t]))
            pos = 0
        if not armed and st * stopped_side <= 0:
            armed = True
        if pos == 0 and armed and abs(st) >= C.THETA and np.isfinite(b.sigma[t]) and b.sigma[t] > 0:
            side = 1 if st > 0 else -1
            e, e_ms, e_bar, k_ = float(b.close[t]), int(b.close_ms[t]), int(a[t]), "peg"
            if pol.entry == "taker":
                k_ = "taker"
            elif pol.entry in ("chase", "skip"):
                pf = C.f5_fill(m5, e_ms, side > 0, e, pol.T) if m5 is not None else None
                if pf is None:
                    k_ = "peg_fallback"
                elif pf[0]:
                    k_ = "maker"
                elif pol.entry == "skip":
                    e = float("nan")
                    n_skip += 1
                else:
                    e, e_ms, k_ = pf[2], pf[3], "chase"
                    e_bar = int(np.searchsorted(path.ts, e_ms - 3_600_000 + 1, side="left"))
            if np.isfinite(e) and e > 0:
                pos, entry, ets, ebar, et, kind = side, e, e_ms, e_bar, t, k_
                dec_ms, dec_px = int(b.close_ms[t]), float(b.close[t])
                stop = e * math.exp(-pos * C.STOP_K * float(b.sigma[t]))
        if pos != 0:
            for i in range(max(int(a[t]), ebar), int(a[t + 1])):
                if (pos > 0 and path.lo[i] <= stop) or (pos < 0 and path.h[i] >= stop):
                    x, xms, gap = S._stop_fill(path, i, pos, stop, "price")
                    close_trade(x, xms, "stop", "stop", xms, x)
                    out[-1]["gap"] = gap
                    armed, stopped_side, pos = False, pos, 0
                    break
    if pos != 0 and len(path):
        close_trade(float(path.c[-1]), int(path.ts[-1] + path.bar_min * 60_000), "end", "end", 0, float("nan"))
    if out:
        out[0]["_n_skip"] = n_skip
    return out


def leg_costs(kind: np.ndarray, xkind: np.ndarray, taker_bp: float = C.TAKER_BP, maker_bp: float = C.MAKER_BP) -> tuple[np.ndarray, np.ndarray]:
    """Entry / exit cost in bp per trade: maker fills (and OFFICIAL's assumed peg) at maker_bp, everything else taker."""
    c_in = np.where(np.isin(kind, ["peg", "maker", "peg_fallback"]), maker_bp, taker_bp)
    c_out = np.where(xkind == "maker", maker_bp, taker_bp)
    return c_in.astype(float), c_out.astype(float)
