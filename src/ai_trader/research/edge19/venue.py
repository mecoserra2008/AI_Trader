"""OVL-VENUE-SWITCH construction on FUTCARRY's registered panel (frozen readers; nothing re-implemented).

Panel futcarry.data.panel((15, 0)) (15:00 CT CME settlement vs the Bybit BTCUSDT 1h LAST close at that minute; D-CME-ROLL's
validity rule), Bybit BTCUSDT funding futcarry.data.funding_bybit, intervals futcarry.common.carry_intervals: c = -(d ln(F / P))
- funding a long pays (positive c: the CME leg costs more). Monthly decision at the first valid row of each calendar month
(common.decisions): CME iff trailing 30-day funding (ann.) - CME basis x * 365 / tau > 10 %/yr. Saving per interval = state x (-c)
(state in force at the interval start); cost events common.switch_costs; per segment the month sums and common.v_cell.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from . import common as C


def inputs() -> dict:
    from ai_trader.research.futcarry import data as FD

    c = FD.cme()
    b1 = FD.perp_bars("1h")
    ft, fr = FD.funding_bybit()
    p = FD.panel((15, 0), bars=b1, cme_df=c)
    return {"cme": c, "bars": b1, "ft": ft, "fr": fr, "panel": p}


def ds_of_ms(t: np.ndarray) -> np.ndarray:
    return np.array([datetime.fromtimestamp(int(z) / 1000, UTC).strftime("%Y-%m-%d") for z in t], dtype=object)


def seg_of(ds: np.ndarray) -> np.ndarray:
    from ai_trader.research.futcarry import common as FC

    return np.array([FC.era_of(str(z)) for z in ds], dtype=object)


def build(I: dict, thr: float = C.SWITCH_THR, cme_bp: float = C.CME_LEG_BP, states: np.ndarray | None = None, ft=None, fr=None) -> dict:
    """Intervals, decisions, savings and cost events. `states` overrides the decision states (nulls); ft / fr override funding."""
    from ai_trader.research.futcarry import common as FC
    from ai_trader.research.futcarry import data as FD

    p = I["panel"]
    ft = I["ft"] if ft is None else ft
    fr = I["fr"] if fr is None else fr
    t = p["t"].to_numpy()
    x = p["x"].to_numpy()
    tau = p["tau"].to_numpy()
    valid = p["valid"].to_numpy()
    ds = p["ds"].to_numpy()
    con = FD.contract_id(p["E"].to_list())
    iv = FC.carry_intervals(t, x, con, valid, ft, fr)
    dec = C.decisions(ds, t, x, tau, valid, ft, fr, thr)
    st = dec["state"] if states is None else np.asarray(states, dtype=np.int64)
    s_iv = C.state_at(dec["t"], st, iv["t0"])
    ch = np.where(con[1:] != con[:-1])[0] + 1
    roll_t = t[ch]
    roll_state = C.state_at(dec["t"], st, roll_t - 1)
    ct, cc = C.switch_costs(dec["t"], st, roll_t, roll_state, cme_bp=cme_bp)
    return {"iv": iv, "iv_seg": seg_of(ds[iv["i"]]), "dec": dec, "state": st, "dec_seg": seg_of(dec["ds"]), "s_iv": s_iv,
            "saving": s_iv * (-iv["c"]), "cost_t": ct, "cost_c": cc, "cost_seg": seg_of(ds_of_ms(ct)) if len(ct) else np.zeros(0, dtype=object),
            "roll_t": roll_t, "roll_state": roll_state}


def seg_sums(b: dict, seg: str, saving: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = b["iv_seg"] == seg
    mc = b["cost_seg"] == seg
    s = (b["saving"] if saving is None else saving)[m]
    return C.v_month_sums(s, b["iv"]["e"][m], b["iv"]["t1"][m], b["cost_t"][mc], b["cost_c"][mc])


def cells(b: dict, seed_off: int = 0, B: int = C.V_NBOOT, saving: np.ndarray | None = None) -> dict:
    out = {}
    for k, s in enumerate(C.V_SEGS):
        _, num, den = seg_sums(b, s, saving)
        out[s] = C.v_cell(num, den, C.SEED + 10 + k + seed_off, B=B)
    return out


def counts(b: dict) -> dict:
    """Input-only counts per segment: decisions, CME share, changes of state, rolls on CME, intervals (no saving computed)."""
    out = {}
    st, dseg = b["state"], b["dec_seg"]
    prev = np.r_[0, st[:-1]]
    rs = C.state_at(b["dec"]["t"], st, b["roll_t"] - 1)
    rseg = seg_of(ds_of_ms(b["roll_t"]))
    for s in C.V_SEGS:
        m = dseg == s
        out[s] = {"decisions": int(m.sum()), "cme_months": int(st[m].sum()), "cme_share": float(st[m].mean()) if m.any() else None,
                  "changes": int((st[m] != prev[m]).sum()), "rolls_on_cme": int(((rseg == s) & (rs == 1)).sum()),
                  "intervals": int((b["iv_seg"] == s).sum()), "cme_months_list": [str(z)[:7] for z in b["dec"]["ds"][m][st[m] == 1]],
                  "spread_median": float(np.median(b["dec"]["spread"][m])) if m.any() else None,
                  "min_settlements": int(b["dec"]["n_settle"][m].min()) if m.any() else None}
    return out


def restate(b: dict, st: np.ndarray, cme_bp: float = C.CME_LEG_BP) -> dict:
    """b with the decision states replaced (nulls): savings and cost events recomputed; intervals and decisions kept."""
    st = np.asarray(st, dtype=np.int64)
    s_iv = C.state_at(b["dec"]["t"], st, b["iv"]["t0"])
    rs = C.state_at(b["dec"]["t"], st, b["roll_t"] - 1)
    ct, cc = C.switch_costs(b["dec"]["t"], st, b["roll_t"], rs, cme_bp=cme_bp)
    return {**b, "state": st, "s_iv": s_iv, "saving": s_iv * (-b["iv"]["c"]), "cost_t": ct, "cost_c": cc,
            "cost_seg": seg_of(ds_of_ms(ct)) if len(ct) else np.zeros(0, dtype=object), "roll_state": rs}


def demeaned_c(b: dict) -> np.ndarray:
    """-c with its segment's ratio-of-sums mean removed (zero venue differential per segment): -c_i - m_seg e_i."""
    nc = -b["iv"]["c"].copy()
    e = b["iv"]["e"]
    for s in C.V_SEGS:
        m = b["iv_seg"] == s
        if m.any():
            nc[m] = nc[m] - (nc[m].sum() / e[m].sum()) * e[m]
    return nc
