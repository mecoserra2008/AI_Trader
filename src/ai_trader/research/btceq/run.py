"""BTCEQ run (frozen at the premise commit; refuses to start before premise.json passes: RB-1).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.btceq.run

MEC-BTCEQ-USHRS: on usable trade days (>= 3 cash and >= 3 Globex pairs, NYSE days, TFSESSX QA), b_cash - b_glob of BTCUSDT's
1h z on NQ_F's 1h z (both over their own trailing 30-day 1h sd), day-cluster bootstrap (5,000 draws, seeds SEED + 100 / 101).
llm_in_sample (trade dates 2024-08-01 .. 2026-06-30) supports iff diff > 0, lb90 > 0 and t = diff / se > the premise's IS
t_pass; contradicts iff ub90 < 0 and t < t_contra; inconclusive otherwise (and under MIN_DAYS days). clean_holdout (2026-07-01
.. 2026-12-22) supports iff llm_in_sample supports and HO passes with the HO lines; contradicts iff HO contradicts; else
inconclusive. Decisive p: norm_sf(t x 1.645 / t_pass) (the calibrated one-sided p).
Arms (no verdict weight): ES_F, ETHUSDT (own premise lines), the 10:00 ET bar alone, the 09:00 ET open-straddle bar, the 16:00
ET post-close bar (each vs Globex), CRYEQ's BTC stress days (BTC-USD UTC-day return < -1.5 trailing sd) and the other days,
Monday trade dates, two IS years (Y1 2024-08 .. 2025-06, Y2 2025-07 .. 2026-06), April 2025 out, leave-one-month-out range, and
session correlations and variance ratios (the Forbes-Rigobon companion: correlation can move while the slope does not).
"""

from __future__ import annotations

import numpy as np

from . import common as C
from . import data as D
from . import stats as S

Z90 = 1.6448536269514722


def _cell(P: dict, m1: np.ndarray, m2: np.ndarray, seed: int, B: int = C.N_BOOT) -> dict:
    di, days = S.day_index(P["td"])
    W = S.counts(len(days), B, seed)
    c = S.diff_cell(di, len(days), P["x"], P["y"], m1, m2, W)
    c["t"] = c["diff"] / c["se"]
    return c


def _companion(P: dict) -> dict:
    out = {}
    for s in ("cash", "glob", "open", "post"):
        m = P["session"] == s
        if m.sum() < 30:
            continue
        x, y = P["x"][m], P["y"][m]
        out[s] = {"n": int(m.sum()), "corr": float(np.corrcoef(x, y)[0, 1]), "var_x": float(np.var(x, ddof=1)), "var_y": float(np.var(y, ddof=1))}
    return out


def _judge(c: dict, lines: dict) -> dict:
    p, k = S.rule(c, lines["pass"], lines["contra"])
    from ai_trader.research.cryeq.common import norm_sf

    c = dict(c)
    c["pass"], c["contra"] = p, k
    c["p_cal"] = float(norm_sf(c["t"] * Z90 / lines["pass"]))
    return c


def main() -> dict:
    pr = C.gate()
    L = pr["t_lines"]
    fs, cs = D.fut_series(C.FUT), D.crypto_series(C.BTC)
    P = D.panel(C.FUT, C.BTC, fs=fs, cs=cs)
    res: dict = {"segments": {}}
    for i, sg in enumerate(("IS", "HO")):
        Q = D.sub(P, P["seg"] == sg)
        c = _cell(Q, Q["session"] == "cash", Q["session"] == "glob", C.SEED + 100 + i)
        c = _judge(c, L[sg])
        c["enough_days"] = bool(c["days"] >= C.MIN_DAYS)
        c["companion"] = _companion(Q)
        res["segments"][sg] = c
    I, H = res["segments"]["IS"], res["segments"]["HO"]
    v_is = "supports" if (I["pass"] and I["enough_days"]) else ("contradicts" if (I["contra"] and I["enough_days"]) else "inconclusive")
    v_ho = "supports" if (v_is == "supports" and H["pass"] and H["enough_days"]) else ("contradicts" if (H["contra"] and H["enough_days"]) else "inconclusive")
    res["verdict"] = {"llm_in_sample": v_is, "clean_holdout": v_ho}
    # ------------------------------------------------------------------ arms (no verdict weight)
    arms: dict = {}
    la = pr["t_lines_arms"]
    for key, (f_, c_) in {"ES_F|BTCUSDT": (D.fut_series(C.FUT_ARM), cs), "NQ_F|ETHUSDT": (fs, D.crypto_series(C.ETH))}.items():
        Pa = D.panel(fs=f_, cs=c_)
        arms[key] = {}
        for i, sg in enumerate(("IS", "HO")):
            Qa = D.sub(Pa, Pa["seg"] == sg)
            arms[key][sg] = _judge(_cell(Qa, Qa["session"] == "cash", Qa["session"] == "glob", C.SEED + 110 + i, 2000), la[key][sg])
            arms[key][sg]["companion"] = _companion(Qa)
    for name, hours in {"bar_10ET_only": (10,), "open_straddle_09ET": (9,), "post_close_16ET": (16,)}.items():
        arms[name] = {}
        for i, sg in enumerate(("IS", "HO")):
            Q = D.sub(P, P["seg"] == sg)
            arms[name][sg] = _cell(Q, np.isin(Q["hour"], hours), Q["session"] == "glob", C.SEED + 120 + i, 2000)
    # CRYEQ stress days (BTC-USD UTC day = trade date)
    from ai_trader.research.cryeq import data as QD

    bd = QD.btc_daily(1.5)
    stress = set(bd.filter(bd["stress"])["ds"].to_list())
    Q = D.sub(P, P["seg"] == "IS")
    st = np.array([d in stress for d in Q["td"]], bool)
    arms["stress_days_IS"] = _cell(D.sub(Q, st), D.sub(Q, st)["session"] == "cash", D.sub(Q, st)["session"] == "glob", C.SEED + 130, 2000) if st.sum() else None
    arms["stress_days_IS"] = arms["stress_days_IS"] | {"n_stress_days": len(set(Q["td"][st].tolist()))} if arms["stress_days_IS"] else None
    arms["other_days_IS"] = _cell(D.sub(Q, ~st), D.sub(Q, ~st)["session"] == "cash", D.sub(Q, ~st)["session"] == "glob", C.SEED + 131, 2000)
    Qh = D.sub(P, P["seg"] == "HO")
    sth = np.array([d in stress for d in Qh["td"]], bool)
    arms["stress_days_HO"] = (_cell(D.sub(Qh, sth), D.sub(Qh, sth)["session"] == "cash", D.sub(Qh, sth)["session"] == "glob", C.SEED + 132, 2000)
                              | {"n_stress_days": len(set(Qh["td"][sth].tolist()))}) if len(set(Qh["td"][sth].tolist())) >= 3 else {"n_stress_days": len(set(Qh["td"][sth].tolist()))}
    from datetime import date

    mon = np.array([date.fromisoformat(d).isoweekday() == 1 for d in Q["td"]], bool)
    arms["monday_IS"] = _cell(D.sub(Q, mon), D.sub(Q, mon)["session"] == "cash", D.sub(Q, mon)["session"] == "glob", C.SEED + 133, 2000)
    for j, (nm, lo, hi) in enumerate((("Y1", "2024-08-01", "2025-07-01"), ("Y2", "2025-07-01", "2026-07-01"))):
        m = (Q["td"] >= lo) & (Q["td"] < hi)
        arms[f"year_{nm}"] = _cell(D.sub(Q, m), D.sub(Q, m)["session"] == "cash", D.sub(Q, m)["session"] == "glob", C.SEED + 134 + j, 2000)
    m = ~np.char.startswith(Q["td"].astype(str), "2025-04")
    arms["april_2025_out_IS"] = _cell(D.sub(Q, m), D.sub(Q, m)["session"] == "cash", D.sub(Q, m)["session"] == "glob", C.SEED + 136, 2000)
    # leave-one-month-out (point estimates only)
    di, days = S.day_index(Q["td"])
    nd = len(days)
    M1 = S.moments(di, nd, Q["x"], Q["y"], Q["session"] == "cash")
    M2 = S.moments(di, nd, Q["x"], Q["y"], Q["session"] == "glob")
    months = sorted({d[:7] for d in days})
    lomo = {}
    for mo in months:
        keep = np.array([not d.startswith(mo) for d in days], bool)
        lomo[mo] = float(S.beta_of(M1[keep].sum(0)) - S.beta_of(M2[keep].sum(0)))
    arms["leave_one_month_out_IS"] = {"min": min(lomo.values()), "max": max(lomo.values()), "argmin": min(lomo, key=lomo.get), "argmax": max(lomo, key=lomo.get)}
    # per-hour betas (descriptive)
    arms["beta_by_et_hour_IS"] = {}
    for h in sorted(set(Q["hour"].tolist())):
        mm = Q["hour"] == h
        Mh = S.moments(di, nd, Q["x"], Q["y"], mm).sum(0)
        arms["beta_by_et_hour_IS"][int(h)] = {"n": int(mm.sum()), "beta": float(S.beta_of(Mh))}
    res["arms"] = arms
    # ------------------------------------------------------------------ multiplicity
    from ai_trader.research.ledger import family_of, n_trials

    root = C.ledger_root()
    fam = family_of(C.FAMILY, root=root)
    nt = {fam: n_trials(fam, root=root), "PROGRAM": n_trials("PROGRAM", root=root)}
    p = I["p_cal"]
    res["multiplicity"] = {"p_decisive_IS": p, "holm_programme": p, "n_trials": nt, "sidak_family": C.sidak(p, nt[fam]), "sidak_program": C.sidak(p, nt["PROGRAM"]),
                           "note": "one id with a verdict today (MEC-BTCEQ-CORR-L reads 2028): Holm over one id is the id's p"}
    res["lines"] = L
    C.save("res.json", res)
    C.log("MEC-BTCEQ-USHRS", res["verdict"], {sg: (round(v["b1"], 4), round(v["b2"], 4), round(v["diff"], 4), round(v["lb90"], 4), round(v["ub90"], 4), round(v["t"], 3))
                                              for sg, v in res["segments"].items()})
    return res


if __name__ == "__main__":
    main()
