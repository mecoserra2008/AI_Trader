"""VIXTIE run (frozen at the premise commit; refuses to start before premise.json passes: RB-1).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.vixtie.run

MEC-VIXTIE-ALT: data.daily_alt(NQ_F) (16:00 ET crypto clock, NQ roll QA), registered VIX state (the close before the window's
opening day, trailing 252 terciles). Raw log-return slopes of ETH (and the basket) on NQ_F within 'hi' / 'lo' days, HC1,
inverse-variance pooled over E1 and E3. llm_in_sample supports iff both states have >= 30 days in E1 and E3, pooled t > the
premise's pass line, each of E1 / E3 t >= its line and the basket's pooled difference > 0; contradicts iff pooled t < the
contra line; inconclusive otherwise. clean_holdout supports iff llm_in_sample supports and HO t > HO pass (>= 20 days per
state); contradicts iff HO t < HO contra. Arms (no verdict weight): the z-slope contrast (its own lines), E2, the naive single
regression pooled over E1 + E3, state correlations, 756-day terciles, ES_F for NQ_F, the ideation's prior-day state, BTC at
the same clock (seen: BTCNQ2's arm), slopes on NQ down / up days within each state.

MEC-VIXTIE-BTC1H: BTCEQ's panel with raw 1h log returns; state = the last VIX close before the Globex trade date; cash and
Globex cells pooled inverse-variance. llm_in_sample supports iff >= 300 hours per state and session, pooled t > pass and each
session's t >= its line; contradicts iff pooled t < contra. clean_holdout as MEC-VIXTIE-ALT (>= 100 hours per state and
session). Arm: BTCEQ's z (its own lines).

OSA-VIXTIE-TRIG: premise.trig_inputs / trig_target (raw 20-row forward beta of BTC_F on NQ_F); A = VIX tercile dummies, B =
log NQ realised variance (20 rows); expanding OLS at monthly origins; DM = mean(e_B^2 - e_A^2) / NW se. llm_in_sample supports
iff DM > the premise's equal-accuracy pass line and MSE(A) < MSE(B); contradicts iff DM < the contra line. clean_holdout
supports iff llm_in_sample supports and the HO mean loss differential > 0; contradicts iff HO DM < the HO contra line. Arms:
the z target, VIX / VIX3M > 1, VVIX tercile, VIX9D / VIX tercile, BTC_F's own realised variance, a constant.
"""

from __future__ import annotations

import numpy as np

from . import common as C
from . import data as D
from . import stats as S
from .premise import masks, trig_dm, trig_inputs, trig_target


def _cells(x, y, st, M) -> dict:
    c = S.alt_stat(x, y, st, M)
    return {k: S.one(v) for k, v in c.items()}


def alt(pr: dict) -> dict:
    L = pr["lines_alt"]
    P = D.daily_alt(C.NQF)
    st = D.daily_state(P["ds"])
    M = masks(P, "ETH")
    Ve, Vb = D.raw_view(P, "ETH"), D.raw_view(P, "BASKET")
    eth, bsk = _cells(Ve["rb"], Ve["ra"], st, M), _cells(Vb["rb"], Vb["ra"], st, M)
    v_is, det = S.alt_verdict_is(eth, bsk, L)
    H = eth["HO"]
    v1 = S.one_verdict(H["t"], L["HO"], H["n_hi"], H["n_lo"], C.MIN_STATE["HO"])
    v_ho = "supports" if (v_is == "supports" and v1 == "supports") else ("contradicts" if v1 == "contradicts" else "inconclusive")
    res = {"eth": eth, "basket": bsk, "verdict": {"llm_in_sample": v_is, "clean_holdout": v_ho}, "detail": det, "ho_alone": v1, "lines": L,
           "p_cal_IS": S.p_cal(eth["POOL"]["t"], L["IS"]["pass"])}
    arms: dict = {}
    Lz = pr["lines_alt_z"]
    ez = _cells(P["zb"], P["ys"]["ETH"]["z"], st, M)
    bz = _cells(P["zb"], P["ys"]["BASKET"]["z"], st, M)
    arms["z_slope"] = {"eth": ez, "basket": bz, "verdict_IS_alone": S.alt_verdict_is(ez, bz, Lz)[0], "lines": Lz}
    arms["corr_state"] = {seg: S.corr_split(P["zb"], P["ys"]["ETH"]["z"], st, M[seg]) for seg in ("E1", "E2", "E3", "HO")}
    for name, stx, Lx in (("vix756", D.daily_state(P["ds"], win=C.VIX_WIN_ARM), pr["lines_756"]),
                          ("prior_day_state", D.daily_state(P["ds"], prior_day=True), pr["lines_prior_day"])):
        e2, b2 = _cells(Ve["rb"], Ve["ra"], stx, M), _cells(Vb["rb"], Vb["ra"], stx, M)
        arms[name] = {"eth": e2, "basket": b2, "verdict_IS_alone": S.alt_verdict_is(e2, b2, Lx)[0]}
    Pe = D.daily_alt(C.ESF)
    ste = D.daily_state(Pe["ds"])
    Me = masks(Pe, "ETH")
    Ee, Eb = D.raw_view(Pe, "ETH"), D.raw_view(Pe, "BASKET")
    e3, b3 = _cells(Ee["rb"], Ee["ra"], ste, Me), _cells(Eb["rb"], Eb["ra"], ste, Me)
    arms["ES_F"] = {"eth": e3, "basket": b3, "verdict_IS_alone": S.alt_verdict_is(e3, b3, pr["lines_ES"])[0]}
    Vc = D.raw_view(P, "BTC")
    Mb = masks(P, "BTC")
    arms["BTC_bn_clock_seen"] = {"raw": _cells(Vc["rb"], Vc["ra"], st, Mb), "z": _cells(P["zb"], P["ys"]["BTC"]["z"], st, Mb)}
    ud = {}
    for side, sm in (("down", Ve["rb"] < 0), ("up", Ve["rb"] > 0)):
        ud[side] = {seg: S.one(S.split(Ve["rb"], Ve["ra"], st, M[seg] & sm)) for seg in ("E1", "E3", "HO")}
    arms["nq_down_up_within_state"] = ud
    res["arms"] = arms
    return res


def btc1h(pr: dict) -> dict:
    from ai_trader.research.btceq import data as BD

    L = pr["lines_1h"]
    fs, cs = BD.fut_series(C.NQF), BD.crypto_series(C.BTC)
    P = D.add_raw_1h(D.panel1h(fs, cs), fs, cs)
    st = D.hourly_state(P["td"])
    M = {sg: P["seg"] == sg for sg in C.SEGS1H}
    c = S.h1_stat(P["xr"], P["yr"], st, P["session"], M)
    v_is, det = S.h1_verdict_is(c, L)
    H = c["HO"]
    nmin = min(min(H[s]["n_hi"], H[s]["n_lo"]) for s in C.SESSIONS)
    v1 = S.one_verdict(float(np.ravel(H["POOL"]["t"])[0]), L["HO"], float(np.ravel(nmin)[0]), float(np.ravel(nmin)[0]), C.MIN_STATE_1H["HO"])
    v_ho = "supports" if (v_is == "supports" and v1 == "supports") else ("contradicts" if v1 == "contradicts" else "inconclusive")
    one = {sg: {k: S.one(v) for k, v in c[sg].items()} for sg in c}
    cz = S.h1_stat(P["x"], P["y"], st, P["session"], M)
    onez = {sg: {k: S.one(v) for k, v in cz[sg].items()} for sg in cz}
    return {"cells": one, "verdict": {"llm_in_sample": v_is, "clean_holdout": v_ho}, "detail": det, "ho_alone": v1, "lines": L,
            "p_cal_IS": S.p_cal(one["IS"]["POOL"]["t"], L["IS"]["pass"]),
            "arms": {"z_slope": {"cells": onez, "verdict_IS_alone": S.h1_verdict_is(cz, pr["lines_1h_z"])[0], "lines": pr["lines_1h_z"]},
                     "hours": {sg: {f"{s}_{t}": int((M[sg] & (P["session"] == s) & (st == t)).sum()) for s in C.SESSIONS for t in ("hi", "lo")} for sg in M}}}


def trig(pr: dict) -> dict:
    L = pr["lines_trig"]
    I = trig_inputs()
    T = I["T"]
    y = trig_target(T)
    r_is = trig_dm(I["FA"], I["FB"], y, I["is_o"])
    r_ho = trig_dm(I["FA"], I["FB"], y, I["ho_o"])
    if r_is["dm"] > L["IS"]["pass"] and r_is["mse_A"] < r_is["mse_B"]:
        v_is = "supports"
    elif r_is["dm"] < L["IS"]["contra"]:
        v_is = "contradicts"
    else:
        v_is = "inconclusive"
    if v_is == "supports" and r_ho["mean_d"] > 0:
        v_ho = "supports"
    elif np.isfinite(r_ho["dm"]) and r_ho["dm"] < L["HO"]["contra"]:
        v_ho = "contradicts"
    else:
        v_ho = "inconclusive"
    # arms
    ds = T["ds"]
    vd, vc = D.vix()
    arms = {}
    feats = {}
    v3d, v3c = D.vix("IDX_VIX3M_1d")
    inv = D.last_before(vd, vc, ds) / D.last_before(v3d, v3c, ds)
    feats["inversion"] = np.where(np.isfinite(inv), (inv > 1).astype(float), np.nan)[:, None]
    vvd, vvc = D.vix("IDX_VVIX_1d")
    feats["vvix_tercile"] = S.state_features(D.tercile_state(vvd, vvc, ds))
    v9d, v9c = D.vix("IDX_VIX9D_1d")
    r9 = D.last_before(v9d, v9c, ds) / D.last_before(vd, vc, ds)
    # VIX9D / VIX tercile of its own trailing 252 values (rows strictly before the origin's date)
    rr = np.full(len(ds), "", dtype=object)
    for i in range(len(ds)):
        w = r9[max(0, i - 252):i]
        w = w[np.isfinite(w)]
        if len(w) >= 200 and np.isfinite(r9[i]):
            lo, hi = np.quantile(w, [1 / 3, 2 / 3])
            rr[i] = "hi" if r9[i] > hi else ("lo" if r9[i] < lo else "mid")
    feats["vix9d_ratio_tercile"] = S.state_features(rr)
    ok = np.isfinite(T["za"]) & np.isfinite(T["zb"])
    feats["btc_own_rv"] = D.log_rv(np.where(ok, T["ra"], np.nan))[:, None]
    for name, F in feats.items():
        a = trig_dm(F, I["FB"], y, I["is_o"])
        arms[name] = {"mse": a["mse_A"], "dm_vs_B": a["dm"], "mse_B": a["mse_B"]}
    cst = S.expanding_forecast(np.zeros((len(y), 0)), y, I["is_o"])
    e0 = cst - y[I["is_o"]]
    fA = S.expanding_forecast(I["FA"], y, I["is_o"]) - y[I["is_o"]]
    fB = S.expanding_forecast(I["FB"], y, I["is_o"]) - y[I["is_o"]]
    arms["constant"] = {"mse": float(np.nanmean(e0 ** 2)), "dm_A_vs_const": S.dm(fA, e0)["dm"], "dm_B_vs_const": S.dm(fB, e0)["dm"]}
    yz = S.fwd_beta(T["za"], T["zb"])
    arms["z_target"] = {"IS": trig_dm(I["FA"], I["FB"], yz, I["is_o"]), "HO": trig_dm(I["FA"], I["FB"], yz, I["ho_o"])}
    return {"IS": r_is, "HO": r_ho, "verdict": {"llm_in_sample": v_is, "clean_holdout": v_ho}, "lines": L, "arms": arms,
            "p_cal_IS": S.p_cal(r_is["dm"], L["IS"]["pass"]), "origins": {"IS": len(I["is_o"]), "HO": len(I["ho_o"])}}


def main() -> dict:
    pr = C.gate()
    out = {"MEC-VIXTIE-ALT": alt(pr), "MEC-VIXTIE-BTC1H": btc1h(pr), "OSA-VIXTIE-TRIG": trig(pr)}
    from ai_trader.research.ledger import family_of, n_trials

    root = C.ledger_root()
    fam = family_of(C.FAMILY, root=root)
    nt = {fam: n_trials(fam, root=root), "PROGRAM": n_trials("PROGRAM", root=root)}
    ps = {k: out[k]["p_cal_IS"] for k in out}
    out["multiplicity"] = {"p": ps, "holm": C.holm(ps), "n_trials": nt, "sidak_family": {k: C.sidak(v, nt[fam]) for k, v in ps.items()},
                           "sidak_program": {k: C.sidak(v, nt["PROGRAM"]) for k, v in ps.items()}}
    C.save("res.json", out)
    A, B, T = out["MEC-VIXTIE-ALT"], out["MEC-VIXTIE-BTC1H"], out["OSA-VIXTIE-TRIG"]
    C.log("ALT", A["verdict"], {k: (round(v["diff"], 4), round(v["t"], 2)) for k, v in A["eth"].items()}, "basket", round(A["basket"]["POOL"]["diff"], 4))
    C.log("BTC1H", B["verdict"], {sg: (round(v["POOL"]["diff"], 4), round(v["POOL"]["t"], 2)) for sg, v in B["cells"].items()})
    C.log("TRIG", T["verdict"], T["IS"], T["HO"])
    C.log("mult", out["multiplicity"])
    return out


if __name__ == "__main__":
    main()
