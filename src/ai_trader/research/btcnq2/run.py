"""BTCNQ2 run (frozen at the premise commit; refuses to start before premise.json passes: RB-1).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.btcnq2.run

MEC-BTCNQ-TAILBETA: data.daily(BTC_F, NQ_F) with the roll QA; diff = beta_tail - beta_body (|z_N| > 2 vs <= 1), t = diff / se
(HC1). llm_in_sample (2018-01-01 .. 2026-06-30) supports iff >= 60 tail days, t > the premise's IS t_pass and every period's
t_p >= its line (each period >= 8 tail days); contradicts iff t < t_contra; inconclusive otherwise. clean_holdout (2026-07-01 ..
2026-12-21) supports iff llm_in_sample supports and HO t > HO t_pass (>= 5 tail days); contradicts iff HO t < HO t_contra;
inconclusive otherwise. Decisive p = norm_sf(t x 1.645 / t_pass).
Arms (no verdict weight): ES_F for NQ_F (own lines), the series without the roll QA, one-sided tails (slopes through the origin
on z_N < -2 and z_N > 2 against the body's), |z_N| > 3, previous-day VIX top / bottom tercile (the contrast within each state),
leave-one-year-out range, the 1h tail - body contrast within cash and within Globex hours on BTCEQ's panel, and the tail / body
correlations (the Forbes-Rigobon companion).

OSA-NQVAR-TAG: BTCEQ's QA'd 1h panel on hours where tag B is defined; joint moves |z_B| > 2 and |z_N| > 2 of the same sign;
A = the six 10:00-15:00 ET cash bars; B = data.tag_b. llm_in_sample supports iff >= 20 joint moves, recall(B) > recall(A) and
the paired day-cluster sign-flip p_up < 0.05; contradicts iff recall(B) < recall(A) and p_dn < 0.05; inconclusive otherwise.
clean_holdout supports iff llm_in_sample supports and HO supports by the same rule; contradicts iff HO contradicts.
Arms: the ideation's shift-null reading (recall difference against the q95 of BTC z shifted by whole days: the share beyond NQ
variance forecasting), recall among NQ |z| > 2 hours only, |z| > 3 joint moves, precision, realised flag rates.
"""

from __future__ import annotations

import numpy as np

from . import common as C
from . import data as D
from . import stats as S
from .premise import masks


def _tb_seg(Dd: dict, m: np.ndarray) -> dict:
    c = S.one(S.tb(Dd["zb"][m], Dd["za"][m]))
    ct, cb = S.corr_tb(Dd["zb"][m], Dd["za"][m])
    c["corr_tail"], c["corr_body"] = float(ct[0]), float(cb[0])
    return c


def tailbeta(pr: dict) -> dict:
    L = pr["lines"]
    Dd = D.daily(C.BTCF, C.NQF, qa=True)
    M = masks(Dd)
    seg = {k: _tb_seg(Dd, M[k]) for k in ("IS", "HO", *C.PERIODS)}
    I, H = seg["IS"], seg["HO"]
    v_is, per_ok = S.tb_verdict_is(I["t"], {p: seg[p]["t"] for p in C.PERIODS}, L, I["n_tail"], {p: seg[p]["n_tail"] for p in C.PERIODS})
    v1 = S.tb_verdict_one(H["t"], L["HO"], H["n_tail"], C.MIN_TAIL["HO"])
    v_ho = "supports" if (v_is == "supports" and v1 == "supports") else ("contradicts" if v1 == "contradicts" else "inconclusive")
    res = {"segments": seg, "period_ok": per_ok, "verdict": {"llm_in_sample": v_is, "clean_holdout": v_ho}, "lines": L,
           "p_cal_IS": S.p_cal(I["t"], L["IS"]["pass"]), "ho_alone": v1}
    arms: dict = {}
    De = D.daily(C.BTCF, C.ESF, qa=True)
    Me = masks(De)
    arms["ES_F"] = {k: _tb_seg(De, Me[k]) for k in ("IS", "HO")}
    arms["ES_F"]["verdict_IS_alone"] = S.tb_verdict_one(arms["ES_F"]["IS"]["t"], pr["lines_ES"]["IS"], arms["ES_F"]["IS"]["n_tail"], C.MIN_TAIL["IS"])
    Dr = D.daily(C.BTCF, C.NQF, qa=False)
    Mr = masks(Dr)
    arms["no_roll_qa"] = {k: _tb_seg(Dr, Mr[k]) for k in ("IS", "HO")}
    for sg in ("IS", "HO"):
        x, y = Dd["zb"][M[sg]], Dd["za"][M[sg]]
        body = np.abs(x) <= C.BODY
        dn, up = x < -C.TAIL, x > C.TAIL
        arms[f"one_sided_{sg}"] = {"b0_down": S.noslope(x[dn], y[dn]), "n_down": int(dn.sum()), "b0_up": S.noslope(x[up], y[up]), "n_up": int(up.sum()),
                                   "b0_body": S.noslope(x[body], y[body]), "mean_zB_down": float(y[dn].mean()) if dn.any() else None,
                                   "mean_zB_up": float(y[up].mean()) if up.any() else None}
        t3 = np.abs(x) > 3
        bt3, st3 = S.slope_hc(x[t3], y[t3])
        arms[f"tail_gt3_{sg}"] = {"n": int(t3.sum()), "b": float(bt3[0]), "se": float(st3[0]), "diff_vs_body": float(bt3[0] - I["b_body"] if sg == "IS" else bt3[0] - H["b_body"])}
    vs = D.vix_state(Dd["ds"])
    for st in ("hi", "lo"):
        m = M["IS"] & (vs == st)
        arms[f"vix_{st}_IS"] = _tb_seg(Dd, m) | {"days": int(m.sum())}
        arms[f"vix_{st}_all_days_beta"] = float(S.slope_hc(Dd["zb"][m], Dd["za"][m])[0][0])
    yrs = sorted({d[:4] for d in Dd["ds"][M["IS"]]})
    loyo = {}
    for yv in yrs:
        m = M["IS"] & ~np.char.startswith(Dd["ds"].astype(str), yv)
        loyo[yv] = float(S.tb(Dd["zb"][m], Dd["za"][m])["diff"][0])
    arms["leave_one_year_out_IS"] = {"min": min(loyo.values()), "max": max(loyo.values()), "argmin": min(loyo, key=loyo.get), "argmax": max(loyo, key=loyo.get), "all": loyo}
    # 1h contrast within sessions (BTCEQ panel)
    P = D.panel1h()
    for sg in C.SEGS1H:
        for ses in ("cash", "glob"):
            m = (P["seg"] == sg) & (P["session"] == ses)
            arms[f"h1_{ses}_{sg}"] = S.one(S.tb(P["x"][m], P["y"][m]))
    res["arms"] = arms
    return res


def tag(pr: dict) -> dict:
    from ai_trader.research.btceq import data as BD

    fs, cs = BD.fut_series(C.NQF), BD.crypto_series("BTCUSDT")
    P = D.panel1h(fs, cs)
    F = D.nq_forecast(fs)
    TB = D.tag_b(P, F)
    A_all = P["session"] == "cash"
    prd = C.load("premise_d.json")
    res: dict = {"segments": {}}
    for i, sg in enumerate(C.SEGS1H):
        m = (P["seg"] == sg) & TB["avail"]
        x, y, td = P["x"][m], P["y"][m], P["td"][m]
        A, B = A_all[m], TB["flag"][m]
        J = S.joint(x, y)
        c = S.recall_test(J, A, B, td, C.N_FLIP, C.SEED + 300 + i)
        c["verdict_alone"] = S.tag_verdict(c)
        q95 = prd["segments"][sg]["shift_null_recall_diff"]["q95"]
        c["arm_shift_null"] = {"q05": prd["segments"][sg]["shift_null_recall_diff"]["q05"], "q50": prd["segments"][sg]["shift_null_recall_diff"]["q50"],
                               "q95": q95, "beyond_nq_forecasting": bool(c["diff"] > q95)}
        big = np.abs(x) > C.JZ
        c["arm_nq_big_hours"] = {"n": int(big.sum()), "recall_A": float(A[big].mean()), "recall_B": float(B[big].mean()),
                                 "joint_share_of_big_in_A": float(J[big & A].sum() / max(1, (big & A).sum())),
                                 "joint_share_of_big_in_B": float(J[big & B].sum() / max(1, (big & B).sum()))}
        J3 = S.joint(x, y, 3.0)
        c["arm_z3"] = S.recall_test(J3, A, B, td, 5000, C.SEED + 310 + i)
        c["arm_precision"] = {"A": float(J[A].mean()), "B": float(J[B].mean())}
        c["hours"] = int(m.sum())
        c["first_day"] = min(td.tolist())
        res["segments"][sg] = c
    I, H = res["segments"]["IS"], res["segments"]["HO"]
    v_is = I["verdict_alone"]
    v_ho = "supports" if (v_is == "supports" and H["verdict_alone"] == "supports") else ("contradicts" if H["verdict_alone"] == "contradicts" else "inconclusive")
    res["verdict"] = {"llm_in_sample": v_is, "clean_holdout": v_ho}
    res["p_IS"] = I["p_up"]
    return res


def main() -> dict:
    pr = C.gate()
    out = {"MEC-BTCNQ-TAILBETA": tailbeta(pr), "OSA-NQVAR-TAG": tag(pr)}
    from ai_trader.research.ledger import family_of, n_trials

    root = C.ledger_root()
    fam = family_of(C.FAMILY, root=root)
    nt = {fam: n_trials(fam, root=root), "PROGRAM": n_trials("PROGRAM", root=root)}
    ps = {"MEC-BTCNQ-TAILBETA": out["MEC-BTCNQ-TAILBETA"]["p_cal_IS"], "OSA-NQVAR-TAG": out["OSA-NQVAR-TAG"]["p_IS"]}
    hb = C.holm(ps)
    out["multiplicity"] = {"p": ps, "holm": hb, "n_trials": nt, "sidak_family": {k: C.sidak(v, nt[fam]) for k, v in ps.items()},
                           "sidak_program": {k: C.sidak(v, nt["PROGRAM"]) for k, v in ps.items()}}
    C.save("res.json", out)
    T, G = out["MEC-BTCNQ-TAILBETA"], out["OSA-NQVAR-TAG"]
    C.log("TAILBETA", T["verdict"], {k: (round(v["b_tail"], 3), round(v["b_body"], 3), round(v["diff"], 3), round(v["t"], 2), v["n_tail"]) for k, v in T["segments"].items()})
    C.log("TAG", G["verdict"], {k: (v["n_joint"], round(v["recall_A"], 3), round(v["recall_B"], 3), round(v["p_up"], 4), round(v["p_dn"], 4)) for k, v in G["segments"].items()})
    C.log("mult", out["multiplicity"])
    return out


if __name__ == "__main__":
    main()
