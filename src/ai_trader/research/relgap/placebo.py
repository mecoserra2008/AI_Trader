"""RELGAP placebo machinery (frozen at the premise commit): the registered reference distribution of each statistic and the
PS-1(d) null / power simulations.

A placebo replaces every real release of a segment by a random date of the same calendar month that is a Tuesday .. Friday
(the release weekdays), holds no row of the event calendar (any kind), is not a CPI / NFP date and (ETF, futures) is an NYSE
trading day; its 08:30 ET bar (or its morning gap) and its own 8 previous same-weekday event-free baseline dates (D2GATE's
matching) are taken as for a release. The real calendar, the real fat tails, the real intraday profile and the real vol
state of the month are kept; no release-day value enters (release dates are never placebo or baseline dates).

The registered rule compares the observed statistic S with the placebo statistics computed with the boundary multiplier h0
injected on the placebo values (c = h0: Q 1, crypto RR 1.2, futures RR 1.5), N_REF = 2,000 placebo draws:
  p = (1 + #{S_placebo >= S}) / (N_REF + 1),   p_low = (1 + #{S_placebo <= S}) / (N_REF + 1).
"""

from __future__ import annotations

from datetime import date

import numpy as np

from . import common as C
from . import data as DA


def pool(days_ok: list[str], exclude: set[str], evd: set[int], nyse_only: bool) -> dict[int, list[str]]:
    from ai_trader.research.tflong.common import nyse_day

    out: dict[int, list[str]] = {}
    for d in days_ok:
        wd = date.fromisoformat(d).isoweekday()
        if wd < 2 or wd > 5 or d in exclude:
            continue
        if nyse_only and not nyse_day(d):
            continue
        if C.et_ms(d, 8, 30) // C.DAY * C.DAY in evd:
            continue
        out.setdefault(C.month_of(d), []).append(d)
    return out


def anchors(an: list, pl_: dict[int, list[str]], evd: set[int], rng) -> list:
    out = []
    for _t, ds, _b in an:
        cands = pl_.get(C.month_of(ds), [])
        if not cands:
            continue
        p = cands[int(rng.integers(0, len(cands)))]
        tp = C.et_ms(p, 8, 30)
        ks = C.baseline_ks(tp, evd)
        out.append((tp, p, [C.add_days(p, -7 * k) for k in ks]))
    return out


def rr_stats(Xd: np.ndarray, pos: dict, an: list, pl_: dict, evd: set[int], effects: tuple, n_rep: int, seed: int,
             unit_ok_row: np.ndarray | None = None, first_ms: np.ndarray | None = None, med: np.ndarray | None = None,
             cap_k: float | None = None) -> dict:
    """{c: array of placebo RR (n_rep; NaN where fewer than MIN_RELEASES placebo releases carry a pair)} plus the per-rep
    release totals at c (for the bootstrap-rule comparison)."""
    rng = np.random.default_rng(seed)
    out = {c: np.full(n_rep, np.nan) for c in effects}
    tot = {c: [] for c in effects}
    for i in range(n_rep):
        pa = anchors(an, pl_, evd, rng)
        uo = np.tile(unit_ok_row, (len(pa), 1)) if unit_ok_row is not None else None
        for c in effects:
            pm = DA.pairs_matrix(Xd, pos, pa, uo, first_ms, med, cap_k, mult=c)
            keep = pm["D"] > 0
            if keep.sum() < C.MIN_RELEASES:
                tot[c].append(None)
                continue
            out[c][i] = pm["N"][keep].sum() / pm["D"][keep].sum()
            tot[c].append((pm["N"][keep], pm["D"][keep]))
    return {"stats": out, "totals": tot}


def q_stats(D: dict, effects: tuple, n_rep: int, seed: int) -> dict:
    """ETF placebo: per release morning a random control morning of the same month becomes the 'release' (all ETFs of that
    date); the remaining control rows (real release rows dropped) are the control; c multiplies the placebo rows' g^2."""
    rng = np.random.default_rng(seed)
    ctl = D["ctl"]
    rel_days = sorted(set(D["ds"][D["rel"]].tolist()))
    by_month: dict[int, list[str]] = {}
    for x in sorted(set(D["ds"][ctl].tolist())):
        by_month.setdefault(C.month_of(x), []).append(x)
    out = {c: np.full(n_rep, np.nan) for c in effects}
    tot = {c: [] for c in effects}
    for i in range(n_rep):
        chosen: set[str] = set()
        for r in rel_days:
            cands = [x for x in by_month.get(C.month_of(r), []) if x not in chosen]
            if cands:
                chosen.add(cands[int(rng.integers(0, len(cands)))])
        plc = ctl & np.isin(D["ds"], list(chosen))
        rest = ctl & ~plc
        for c in effects:
            g2 = np.where(plc, D["g2"] * c, D["g2"])
            T = DA.month_totals(D, plc, rest, g2)
            from .stats import q_point

            out[c][i] = q_point(T)
            tot[c].append(T)
    return {"stats": out, "totals": tot}
