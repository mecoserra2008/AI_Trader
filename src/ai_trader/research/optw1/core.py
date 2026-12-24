"""OPTW1 core: the generic option-leg book with a delta hedge under explicit hedge schemes and execution models
(registered block OPTW1, research/hypotheses.yaml; draft research/hypotheses_pending/OPTW1.yaml).

Hedge schemes (on the hourly perp opens S[0..nh], S[nh] = expiry / exit):
  D24      re-hedge to -delta at hours 0, 24, 48, ...
  BANDb    hourly check; re-hedge to -delta when |-delta - h| > b x q_ref (b = 0.10 / 0.25; q_ref = the reference leg size)
  GAMk     hourly check; band = k x |Gamma| x S x IV_ref x sqrt(1 h / 1 yr) (delta drift of a k one-hour-sigma move)
Execution models:
  TAKER    filled at S_k, cost 7.5 bp (5.5 bp fee + 2 bp) of traded notional
  MCHASE   post-only limit at the touch (S_k, the hourly open); filled iff the price trades THROUGH by >= 1 bp within the
           hour (buy: Binance 1m low <= its own decision-minute open x (1 - 1 bp); sell: high >= open x (1 + 1 bp));
           maker fee 2 bp; unfilled -> crossed as taker at the next hourly open S_{k+1}
  MSKIP    as MCHASE but an unfilled order is dropped; the next scheduled check retries
  A maker fill at the limit S_k inside hour k earns pos x (S_{k+1} - S_k) on the new position exactly, so the hourly
  accounting is exact; the adverse selection is in the conditioning (fills happen when the price moves through).
  The final unwind at expiry / exit uses the same execution model (MSKIP unwinds like MCHASE: it must close).
Delta / gamma: Black-76 at each leg's entry IV (sticky strike), as OPTX / VOLX.
Research / paper only. Options are not authorised live.
"""

from __future__ import annotations

import math

import numpy as np

from ai_trader.research import optx_core as C

TAKER = 7.5e-4
MAKER = 2.0e-4
TT_BP = 1e-4
H_MS = 3_600_000
YEAR = 365.0
SCHEMES = ("D24", "BAND10", "BAND25", "GAM2", "GAM4")
EXECS = ("TAKER", "MCHASE", "MSKIP")


def _ncdf(x: np.ndarray) -> np.ndarray:
    from scipy.special import ndtr

    return ndtr(x)


def leg_greeks(S: np.ndarray, K: float, iv: float, exp_h: float, cp: str) -> tuple[np.ndarray, np.ndarray]:
    """Delta and gamma per unit at hours k = 0..len(S)-1 with tau = (exp_h - k) / 24 / 365 (vectorised Black-76)."""
    k = np.arange(len(S), dtype=float)
    tau = np.maximum((exp_h - k) / 24.0 / YEAR, 0.0)
    out_d = np.zeros(len(S))
    out_g = np.zeros(len(S))
    live = tau > 0
    v = iv * np.sqrt(tau[live])
    d1 = (np.log(S[live] / K) + 0.5 * v * v) / v
    nd = _ncdf(d1)
    out_d[live] = nd if cp == "C" else nd - 1.0
    out_g[live] = np.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi) / (S[live] * v)
    dead = ~live
    if cp == "C":
        out_d[dead] = (S[dead] > K).astype(float)
    else:
        out_d[dead] = -(S[dead] < K).astype(float)
    return out_d, out_g


def hedge(S: np.ndarray, dl: np.ndarray, gm: np.ndarray, iv_ref: float, q_ref: float, coin: str, scheme: str, exe: str,
          fb: np.ndarray | None, fs: np.ndarray | None, cm: float = 1.0) -> dict:
    """Perp hedge of a book with portfolio delta dl[k] / gamma gm[k] (k = 0..nh-1, coin units) on hourly opens S[0..nh+1]
    (S[nh] = expiry / exit, S[nh+1] one hour later for a chased unwind). fb / fs: maker fill flags of hours 0..nh (buy /
    sell); None -> never filled. Returns pnl, cost (USD), pos (length nh+1, pos[nh] = position held in the extra hour),
    n_trades, n_maker, n_chase."""
    nh = len(dl)
    pos = np.zeros(nh + 1)
    h, pnl, cost = 0.0, 0.0, 0.0
    pend = None
    n_tr = n_mk = n_ch = 0
    step = C.HEDGE_STEP[coin]
    tk, mk = cm * TAKER, cm * MAKER
    if scheme.startswith("BAND"):
        band_c = int(scheme[4:]) / 100.0 * q_ref
    elif scheme.startswith("GAM"):
        kg = float(scheme[3:])
    for k in range(nh):
        Sk = S[k]
        if pend is not None:                                    # chased residual: taker at this hourly open
            cost += tk * Sk * abs(pend - h)
            h = pend
            pend = None
            n_ch += 1
        tgt = C.hedge_round(-dl[k], coin)
        if scheme == "D24":
            check = k % 24 == 0
        else:
            if scheme.startswith("BAND"):
                band = band_c
            else:
                band = kg * abs(gm[k]) * Sk * iv_ref * math.sqrt(1.0 / (24 * YEAR))
            check = (k == 0) or abs(-dl[k] - h) > max(band, step)
        if check and abs(tgt - h) >= step / 2:
            dq = tgt - h
            if exe == "TAKER":
                cost += tk * Sk * abs(dq)
                h = tgt
                n_tr += 1
            else:
                fill = (fb is not None and bool(fb[k])) if dq > 0 else (fs is not None and bool(fs[k]))
                if fill:
                    cost += mk * Sk * abs(dq)
                    h = tgt
                    n_tr += 1
                    n_mk += 1
                elif exe == "MCHASE":
                    pend = tgt
                    n_tr += 1
        pos[k] = h
        pnl += h * (S[k + 1] - S[k])
    # unwind at S[nh]
    if pend is not None:
        cost += tk * S[nh] * abs(pend - h)
        h = pend
        n_ch += 1
    if abs(h) > 0:
        if exe == "TAKER":
            cost += tk * S[nh] * abs(h)
        else:
            fill = (fb is not None and bool(fb[nh])) if -h > 0 else (fs is not None and bool(fs[nh]))
            if fill:
                cost += mk * S[nh] * abs(h)
                n_mk += 1
            else:
                pos[nh] = h
                pnl += h * (S[nh + 1] - S[nh])
                cost += tk * S[nh + 1] * abs(h)
                n_ch += 1
    return {"pnl": pnl, "cost": cost, "pos": pos, "n_trades": n_tr, "n_maker": n_mk, "n_chase": n_ch}


def funding_paid(pos: np.ndarray, S: np.ndarray, t0: int, f_ms: np.ndarray, f_rate: np.ndarray) -> float:
    """Funding paid by the hedge (long pays a positive rate) over hours 0..len(pos)-1 (settlements in (t0, t0 + n h])."""
    n = len(pos)
    lo, hi = np.searchsorted(f_ms, [t0 + 1, t0 + n * H_MS + 1])
    tot = 0.0
    for tm, rt in zip(f_ms[lo:hi], f_rate[lo:hi], strict=True):
        j = int((tm - t0) // H_MS)
        k = max(min(j - (1 if (tm - t0) % H_MS == 0 else 0), n - 1), 0)
        tot += pos[k] * S[min(k + 1, len(S) - 1)] * rt
    return float(tot)


def open_legs(legs: list[dict], S0: float, side: int, cm: float) -> tuple[float, float]:
    """Execute legs at entry: side +1 = buy (ask, rounded up), -1 = sell (bid, rounded down). Returns (signed cash per
    unit of the leg quantities as given in lg['q'] sign convention handled by caller, fee). lg: {mid, half}."""
    cash, fee = 0.0, 0.0
    for lg in legs:
        s = side * (1 if lg["q"] > 0 else -1)
        px = C.round_px(lg["mid"] + s * cm * lg["half"], S0, "buy" if s > 0 else "sell")
        lg["px"] = px
        cash += -s * px * abs(lg["q"])
        fee += cm * C.option_fee(S0, px) * abs(lg["q"])
    return cash, fee


def settle(legs: list[dict], ST: float, cm: float) -> tuple[float, float]:
    """Expiry: signed payoff sum q x intrinsic and delivery fees (charged on every ITM leg, long or short)."""
    pay, dfee = 0.0, 0.0
    for lg in legs:
        iv_ = max(ST - lg["K"], 0.0) if lg["cp"] == "C" else max(lg["K"] - ST, 0.0)
        pay += lg["q"] * iv_
        dfee += cm * C.delivery_fee(ST, iv_) * abs(lg["q"])
    return pay, dfee


def book_greeks(legs: list[dict], S: np.ndarray, nh: int) -> tuple[np.ndarray, np.ndarray]:
    """Portfolio delta / gamma (coin units) at hours 0..nh-1; lg['exp_h'] = hours from entry to the leg's expiry."""
    dl = np.zeros(nh)
    gm = np.zeros(nh)
    for lg in legs:
        d, g = leg_greeks(S[:nh], lg["K"], lg["iv"], lg["exp_h"], lg["cp"])
        dl += lg["q"] * d
        gm += lg["q"] * g
    return dl, gm


def gap_stress(legs: list[dict], S0: float, h0: float, g: float, ivm: float) -> float:
    """USD P&L of the book one hour after entry when the underlying gaps by g and every IV is multiplied by ivm (the entry
    hedge h0 earns h0 x S0 x g)."""
    v0 = sum(lg["q"] * C.b76(S0, lg["K"], lg["iv"], lg["exp_h"] / 24 / YEAR, lg["cp"]) for lg in legs)
    v1 = sum(lg["q"] * C.b76(S0 * (1 + g), lg["K"], lg["iv"] * ivm, max(lg["exp_h"] - 1, 0) / 24 / YEAR, lg["cp"]) for lg in legs)
    return float(v1 - v0 + h0 * S0 * g)


def im_entry(legs: list[dict], S0: float, h0: float) -> float:
    """Deribit standard IM of the short legs at entry (no offsets) + 10 % of the perp hedge notional, USD."""
    im = 0.0
    for lg in legs:
        if lg["q"] < 0:
            im += abs(lg["q"]) * C.im_short(lg["cp"], S0, lg["K"], lg["mid"])
    return im + C.perp_im(h0 * S0)
