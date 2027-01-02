"""MACRODEC IP-1 later reads (frozen at the premise commit). Nothing is downloaded here.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.macrodec.later smile|tail [as_of]

MEC-V11-SMILE-L: calendar months 2027-01 .. 2028-12 (24) of V11's official 46 markets from the trendsr.forward producer's
  merged cache (v11hrp.later.setup_forward; fastv11 with an all-ones mask) and the same panel's ES, vol-standardised as the
  parent (ex-ante EWM sigma, halflife 42 sessions); c = the e^2 coefficient. Lines = widest q02.5 / q97.5 over the window's
  centred month-block bootstrap and planted linear worlds (v* = beta e + sqrt(1 - beta^2) sd_v t4 / sqrt 2, beta in
  {-0.3, 0, 0.3}, 1000 each, on the window's own e). Supports iff c > hi; contradicts iff c < lo. DATA-FAILED (inconclusive)
  if the panel ends before 2028-12-31 or the window holds fewer than 20 months. Refuses before 2029-01-31.
MEC-V1C-MACROTAIL-L: Monday weeks 2027-01-04 .. 2027-12-27 of Book v1c's daily CRYPTO / FUT contributions as first seen in
  data/research/bookv1/forward/book_marks_v1c.jsonl (weeks with >= 5 marked days), standardised by the parent's weekly EWM
  (halflife 13) seeded on weeks_v1c's history; F = the registered factor fit (factor_fit.json) on innovations from the FRED
  files on disk at the read and the forward panel's ES / NQ; shock = F beyond the parent's IS cutoffs. gap = corr(shock) -
  corr(other). Lines = widest q02.5 / q97.5 over planted Gaussian and Student-t(4) constant-correlation worlds (rho 0 / 0.25 /
  0.5, the window's 5-week RMS vol paths), the vol-matched placebo weeks and the centred week-block bootstrap. Supports iff
  gap > hi; contradicts iff gap < lo. DATA-FAILED (inconclusive) if any FRED input ends before 2027-12-24, the forward panel
  before 2027-12-31, or the window holds fewer than 40 weeks or 5 shock weeks. Refuses before 2028-01-31.
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd

from . import common as C

S0, S1, S_READ = pd.Timestamp("2027-01-01"), pd.Timestamp("2028-12-31"), pd.Timestamp("2029-01-31")
T0, T1, T_READ = pd.Timestamp("2027-01-04"), pd.Timestamp("2027-12-27"), pd.Timestamp("2028-01-31")


def _as_of(a):
    return pd.Timestamp(a or pd.Timestamp.now("UTC").tz_localize(None).normalize())


def read_smile(as_of=None) -> dict:
    as_of = _as_of(as_of)
    if as_of < S_READ:
        raise SystemExit(f"MACRODEC smile-L: refuses before {S_READ.date()}")
    from ai_trader.research.v11hrp import later as LT
    from ai_trader.research.v11u import fastv11 as F

    pre, M = LT.setup_forward()
    off = F.simulate(pre, M, SIGNAL=F.signals(pre, M))["net"]
    es = C.panel_series(pre, "ES")
    sf = C.smile_frame(off, es)
    m = np.asarray((sf.index >= S0) & (sf.index <= S1))
    if pre.dates[-1] < S1 or m.sum() < 20:
        out = {"verdict": "inconclusive", "data_failed": True, "panel_end": str(pre.dates[-1].date()), "n_months": int(m.sum())}
        C.save("later_smile.json", out)
        return out
    v, e = sf.v.to_numpy()[m], sf.e.to_numpy()[m]
    n = len(v)
    rng = np.random.default_rng(C.SEED + 2027)
    c = C.coef_c(v, e)
    fams = {"boot_c": C.coef_c_boot(v, e, C.sb_idx(n, C.N_BOOT, C.BLOCK_M, rng)) - c}
    sd_v = float(np.std(v, ddof=1))
    for b in (-0.3, 0.0, 0.3):
        T4 = sd_v * rng.standard_t(4, (1000, n)) / math.sqrt(2.0)
        fams[f"lin_t4_b{b:+.1f}"] = C.coef_c_many(b * e + math.sqrt(1 - b * b) * T4, e)
    ln = C.lines_of(fams)
    out = {"verdict": C.tail_verdict(c, ln["lo"], ln["hi"]), "c": c, "lines": ln, "n_months": n, "panel_end": str(pre.dates[-1].date()),
           "as_of": str(as_of.date())}
    C.save("later_smile.json", out)
    return out


def read_tail(as_of=None) -> dict:
    as_of = _as_of(as_of)
    if as_of < T_READ:
        raise SystemExit(f"MACRODEC tail-L: refuses before {T_READ.date()}")
    from ai_trader.research.trendhs import panel as TP
    from ai_trader.research.v11u import fastv11 as F

    from .premise import rms5, draw_pair

    rows = [json.loads(s) for s in (C.ROOT / "data" / "research" / "bookv1" / "forward" / "book_marks_v1c.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    seen = {}
    for r in rows:
        seen.setdefault(r["day"], r)            # first seen
    d = pd.DataFrame({"CRYPTO": {k: v["contrib"].get("CRYPTO", 0.0) for k, v in seen.items()},
                      "FUT": {k: v["contrib"].get("FUT", 0.0) for k, v in seen.items()}})
    d.index = C.ns_index(pd.to_datetime(d.index))
    d = d.sort_index()
    ws = (d.index - pd.to_timedelta(d.index.day_of_week, unit="D")).normalize()
    g = d.groupby(ws)
    wf = g.sum()[g.size() >= 5]
    hist = C.v1c_weeks()[["contrib_CRYPTO", "contrib_FUT"]].rename(columns={"contrib_CRYPTO": "CRYPTO", "contrib_FUT": "FUT"})
    allw = pd.concat([hist, wf[wf.index > hist.index[-1]]])
    x, y = C.week_std(allw["CRYPTO"]), C.week_std(allw["FUT"])
    fr, meta, fx, rf = TP.inputs("forward")
    pre = F.precompute(fr, meta, fx, rf)
    es, nq = C.panel_series(pre, "ES"), C.panel_series(pre, "NQ")
    fred_end = min(C.fred_file(sid).obs.max() for sid, _ in C.FRED.values())
    win = (allw.index >= T0) & (allw.index <= T1)
    Z = C.innovations(allw.index[win], es, nq)
    fit = C.load("factor_fit.json")
    Fw = C.factor_scores(Z, fit)
    pr = C.load("premise.json")
    lo_c, hi_c = pr["registered"]["F_cuts"]
    ok = x[win].notna().to_numpy() & y[win].notna().to_numpy() & Fw.notna().to_numpy()
    xs, ysv, Fv = x[win].to_numpy()[ok], y[win].to_numpy()[ok], Fw.to_numpy()[ok]
    sh = (Fv <= lo_c) | (Fv >= hi_c)
    if fred_end < pd.Timestamp("2027-12-24") or pre.dates[-1] < pd.Timestamp("2027-12-31") or len(xs) < 40 or sh.sum() < 5:
        out = {"verdict": "inconclusive", "data_failed": True, "fred_end": str(fred_end.date()), "panel_end": str(pre.dates[-1].date()),
               "n_weeks": int(len(xs)), "n_shock": int(sh.sum())}
        C.save("later_tail.json", out)
        return out
    v = C.ewm_var_before(es.to_numpy(float), C.HL_D, C.SEED_D)
    dd = pd.DataFrame({"l": es.to_numpy(float), "v": v}, index=es.index)
    gw = dd.groupby((dd.index - pd.to_timedelta(dd.index.day_of_week, unit="D")).normalize())
    state = (np.sqrt(gw["l"].apply(lambda s: float((s ** 2).sum()))) / np.sqrt(gw["v"].first() * gw.size())).reindex(allw.index[win]).to_numpy()[ok]
    state = np.where(np.isfinite(state), state, np.nanmedian(state))
    rng = np.random.default_rng(C.SEED + 2028)
    gap = C.gap(xs, ysv, sh)
    sx, sy = rms5(xs), rms5(ysv)
    fams = {}
    for kind in ("g", "t"):
        for rho in (0.0, 0.25, 0.5):
            gs = []
            for _ in range(1000):
                z1, z2 = draw_pair(len(xs), rho, rng, kind)
                gs.append(C.gap(sx * z1, sy * z2, sh))
            fams[f"{kind}_rho{rho:.2f}"] = np.array(gs)
    fams["placebo_raw"] = C.vol_matched(xs, ysv, sh, state, C.N_BOOT, rng)
    fams["boot_c"] = C.gap_boot(xs, ysv, sh, C.sb_idx(len(xs), C.N_BOOT, C.BLOCK_W, rng)) - gap
    ln = C.lines_of(fams)
    out = {"verdict": C.tail_verdict(gap, ln["lo"], ln["hi"]), "gap": gap, "lines": ln, "n_weeks": int(len(xs)), "n_shock": int(sh.sum()),
           "fred_end": str(fred_end.date()), "as_of": str(as_of.date())}
    C.save("later_tail.json", out)
    return out


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "smile"
    a = sys.argv[2] if len(sys.argv) > 2 else None
    print({"smile": read_smile, "tail": read_tail}[which](a))
