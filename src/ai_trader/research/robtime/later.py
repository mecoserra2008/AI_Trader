"""TRT-FUT-TRENDPERSIST-L and OVL-V11-PERSISTFILT-L (IP-1 later reads; frozen at the premise commit).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.robtime.later [as_of]

Both read V11's frozen engine on the official 46 markets from the trendsr.forward producer's merged cache
(v11hrp.later.setup_forward; all-ones mask), the per-market weekly sleeve rebuilt from it (robtime.common.official_weekly).

TRT-FUT-TRENDPERSIST-L: rho = Spearman rank correlation between the per-market weekly-contribution Sharpes of the 2023-25 block
  (>= 100 live weeks) and of the window 2026-07-01 .. 2027-12-31 (>= 50 live weeks). Lines recomputed on this transition: widest
  q05 / q95 of PERM (labels permuted within class per row, 2,000), AR0 (i.i.d. draws from each row's class pool, 2,000) and the
  centred week bootstrap (2,000). Supports iff rho > 0 and rho > hi; contradicts iff rho < lo.
OVL-V11-PERSISTFILT-L: the 2027 decision (trailing 2021-26 weekly sleeve, the parent's rule) applied on 2027-01-04 .. 2027-12-31;
  D = net Sharpe(filtered, tau re-fitted on P1 2011-18) - net Sharpe(V11) on the window's days. Lines: widest of 100 RX and 100 RXC
  worlds (raw and centred; each its own reduced universe and tau re-fit) and the centred bootstrap of the real paired weeks.
  Supports iff D > 0 and D > hi; contradicts iff D < lo.
DATA-FAILED (inconclusive) if the merged panel ends before 2027-12-24 or the window holds fewer than 200 sessions.
Refuses before 2028-01-15. Nothing is downloaded here (passive cache; yfinance revisions kept, disclosed).
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from ai_trader.research.v11u import fastv11 as F

from . import common as C

W0 = pd.Timestamp("2027-01-04")
W1 = pd.Timestamp("2027-12-31")
TW0 = pd.Timestamp("2026-07-01")
READ_FROM = pd.Timestamp("2028-01-15")
N_T = 2000
N_W = 100
MIN_DAYS = 200
MIN_LIVE_L = 50


def read(as_of: str | None = None) -> dict:
    from ai_trader.research.v11hrp import common as H
    from ai_trader.research.v11hrp import later as LT

    as_of = pd.Timestamp(as_of or pd.Timestamp.now("UTC").tz_localize(None).normalize())
    if as_of < READ_FROM:
        raise SystemExit(f"ROBTIME-L: refuses before {READ_FROM.date()}")
    pre, M = LT.setup_forward()
    if pre.dates[-1] < pd.Timestamp("2027-12-24") or int(((pre.dates >= W0) & (pre.dates <= W1)).sum()) < MIN_DAYS:
        out = {"TRT-FUT-TRENDPERSIST-L": {"verdict": "inconclusive", "data_failed": True},
               "OVL-V11-PERSISTFILT-L": {"verdict": "inconclusive", "data_failed": True}, "panel_end": str(pre.dates[-1].date())}
        C.save("later.json", out)
        return out
    SIG = F.signals(pre, M)
    off, Wk, Lv = C.official_weekly(pre, M, SIG)
    names46 = list(Wk.columns)
    kk = [pre.names.index(n) for n in names46]
    cls = np.array([pre.cls[k] for k in kk])
    mondays = pd.DatetimeIndex(Wk.index)
    Wv, Lvv = Wk.to_numpy(float), Lv.to_numpy(bool)
    rng = np.random.default_rng(C.SEED + 2028)
    # ---------------------------------------------------------------- trait
    masks = [C.week_rows(mondays, pd.Timestamp("2023-01-01"), pd.Timestamp("2025-12-31")), C.week_rows(mondays, TW0, W1)]
    S = np.vstack([C.block_sharpes(Wv, Lvv, masks[:1], C.MIN_LIVE3), C.block_sharpes(Wv, Lvv, masks[1:], MIN_LIVE_L)])
    rho = float(C.rhos(S)[0])
    perm = np.array([C.stat(C.perm_world(S, cls, rng)) for _ in range(N_T)])
    ar0 = np.array([C.stat(np.vstack([C.ar0_world(S[r:r + 1], cls, rng) for r in range(2)])) for _ in range(N_T)])
    elig = np.isfinite(S)
    bs = np.empty(C.N_BOOT)
    for j in range(C.N_BOOT):
        idx = [C.sb_index(int(m.sum()), C.BOOT_BLOCK_W, rng) for m in masks]
        bs[j] = C.stat(C.block_sharpes(Wv, Lvv, masks, 0, elig=elig, idx=idx))
    bc = bs - np.median(bs)
    lt = {"lo": min(C.q(perm, 0.05), C.q(ar0, 0.05), C.q(bc, 0.05)), "hi": max(C.q(perm, 0.95), C.q(ar0, 0.95), C.q(bc, 0.95))}
    trait = {"verdict": C.trait_verdict(rho, lt), "rho": rho, "lines": lt, "n": int((elig[0] & elig[1]).sum())}
    # ---------------------------------------------------------------- filter
    uni = C.universe(pre, M, SIG)
    sch = C.filter_schedule(Wk, Lv, pre.dates, uni[:, kk], years=tuple(range(2011, 2028)))
    target = C.p1_vol(off)

    def exp(d46):
        d = np.zeros(len(pre.names), bool)
        d[np.asarray(kk)[np.asarray(d46, bool)]] = True
        return d

    def wd(a, b):
        j = H.pair_frame(a, b)
        x = j[(j.index >= W0) & (j.index <= W1)]
        return H.sharpe(x.a) - H.sharpe(x.b)

    drops = {Y: exp(d["drop"]) for Y, d in sch.items()}
    s, m = C.filtered_stream(pre, M, drops, target)
    D = wd(s, off)
    cnt = int(sch[2027]["drop"].sum())
    ccnt = {c: int((sch[2027]["drop"] & (cls == c)).sum()) for c in sorted(set(cls))}
    fam = {"rx": [], "rxc": []}
    for _ in range(N_W):
        for k in fam:
            d27 = C.draw_rx(sch[2027]["judged"], cnt, rng) if k == "rx" else C.draw_rxc(sch[2027]["judged"], cls, ccnt, rng)
            dd = dict(drops)
            dd[2027] = exp(d27)
            sw, _ = C.filtered_stream(pre, M, dd, target)
            fam[k].append(wd(sw, off))
    j = H.pair_frame(s, off)
    x = j[(j.index >= W0) & (j.index <= W1)]
    Mw, _ = H.week_moments(x)
    db = H.boot_d(Mw, H.sb_weeks(len(Mw), C.N_BOOT, C.BOOT_BLOCK_W, rng)) - D
    fams = {"boot+": db, "boot-": -db}
    for k, v in fam.items():
        v = np.array(v)
        fams[f"{k}_raw"] = v
        fams[f"{k}_c"] = v - np.median(v)
    ln = H.lines_of(fams)
    fv = "supports" if (D > 0 and D > ln["hi"]) else ("contradicts" if D < ln["lo"] else "inconclusive")
    out = {"TRT-FUT-TRENDPERSIST-L": trait,
           "OVL-V11-PERSISTFILT-L": {"verdict": fv, "D": D, "lines": ln, "tau_mult": m, "n_days": int(len(x)), "n_dropped_2027": cnt},
           "panel_end": str(pre.dates[-1].date()), "as_of": str(as_of.date())}
    C.save("later.json", out)
    return out


if __name__ == "__main__":
    print(read(sys.argv[1] if len(sys.argv) > 1 else None))
