"""SPREADSB summary: ladder scoreboard, DSR (cumulative N) and PBO over variants, OOS likelihood tests, weak exogeneity /
IRF, walk-forward check of V0 vs the chosen variant, hypothesis verdicts (H-SB-1..11), streams for phase C.

    python -m ai_trader.research.spreadsb.summary [--record]
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd

from ai_trader.research import econ_gate as GT
from ai_trader.research.spreads2 import core as C
from ai_trader.research.spreadsb import ladder as LD
from ai_trader.research.spreadsb import models as MD
from ai_trader.research.spreadsb import stats as ST

OUT = LD.OUT
N_PHASE_A = 1080
STRAT = ("PAXG_USDC", "IBIT_BTC", "EWY_KODEX200", "GLD_XAU", "CRACK321", "CRUSH")
CTRL = ("BZ_CL", "SPCX_TSLA")
KEYS = ("sharpe", "cagr", "ann_vol", "sortino", "maxdd", "calmar", "hit_trades", "trades_per_day", "n_trades",
        "turnover_x_year", "cost_share")


def load(sid: str) -> dict:
    return json.loads((OUT / "ladder" / f"{sid}.json").read_text(encoding="utf-8"))


def streams(sid: str) -> pd.DataFrame:
    return pd.read_parquet(OUT / "streams" / f"{sid}.parquet")


def rk(lad: dict) -> str:
    return f"{lad['real'][0]}_{lad['real'][1]}"


def primary(sid: str) -> str:
    return "E" if sid == "EWY_KODEX200" else "V0"


# ------------------------------------------------------------------------------------------------------------ scoreboard
def scoreboard(sids) -> tuple[list[dict], dict]:
    rows, mats = [], {}
    for sid in sids:
        lad = load(sid)
        st = streams(sid)
        k = rk(lad)
        cv = st[(st.seg == "cv") & (st.combo == k)].pivot_table(index="date", columns="variant", values="r", aggfunc="sum")
        mats[sid] = cv.fillna(0.0)
        for v, r in lad["variants"].items():
            row = {"sid": sid, "var": v, "seg": "cv", **{x: r["cv"][k].get(x) for x in KEYS}}
            row.update({"MT_i": r["cv"].get("MT_i", {}).get("sharpe"), "ii_miss": r["cv"].get("MT_ii_miss", {}).get("sharpe"),
                        "TT": r["cv"].get("TT_i", {}).get("sharpe"), "po": r["cv"]["po"].get("sharpe"),
                        "pbo_cells": r.get("pbo_cells")})
            if "ho" in r:
                h = r["ho"][k]
                row.update({f"ho_{x}": h.get(x) for x in KEYS})
                row["ho_po"] = r["ho"]["po"].get("sharpe")
            x = cv[v].to_numpy() if v in cv else np.zeros(0)
            t, p = ST.nw_t(x, 5)
            row["nw_t"], row["nw_p"] = t, p
            rows.append(row)
    return rows, mats


def dsr_pbo(rows: list[dict], mats: dict) -> dict:
    n_b = sum(9 for _ in rows)
    N = N_PHASE_A + n_b
    srs = []
    for sid, M in mats.items():
        for v in M.columns:
            x = M[v].to_numpy()
            if np.std(x) > 0:
                srs.append(x.mean() / x.std(ddof=1))
    var_sr = float(np.var(srs, ddof=1)) if len(srs) > 2 else 0.0
    for row in rows:
        M = mats[row["sid"]]
        x = M[row["var"]].to_numpy() if row["var"] in M else np.zeros(0)
        d = GT.deflated_sharpe(x, N, var_sr) if len(x) >= 20 else {"dsr": float("nan")}
        row["dsr"] = d.get("dsr")
        row["psr0"] = d.get("psr0")
        row["sr0_ann"] = d.get("sr0_ann")
    pbo = {}
    for sid, M in mats.items():
        r = GT.pbo_cscv(M.to_numpy(), 16)
        pbo[sid] = r.get("pbo")
    return {"N_phaseB_trials": n_b, "N_cumulative": N, "var_sr_daily": var_sr, "pbo_variants": pbo}


# ------------------------------------------------------------------------------------------------------------ likelihood
def ll_daily(sid: str, a: str, b: str) -> pd.Series:
    z = np.load(OUT / "ll" / f"{sid}.npz")
    if a not in z or b not in z:
        return pd.Series(dtype=float)
    x, y, day = z[a].astype(float), z[b].astype(float), z["day"]
    ok = np.isfinite(x) & np.isfinite(y)
    ud, s = ST.daily_sums(np.where(ok, x - y, np.nan), day)
    S = LD.build(sid)
    d0 = S.P.p.idx[0].normalize().tz_localize(None)
    return pd.Series(s, index=d0 + pd.to_timedelta(ud, unit="D"))


def ll_test(var: str, seg: str = "cv", sids=STRAT) -> dict:
    per = {}
    for sid in sids:
        s = ll_daily(sid, f"{seg}_{var}", f"{seg}_V0")
        if len(s):
            per[sid] = s
    if not per:
        return {"n": 0}
    D = pd.concat(per, axis=1)
    pooled = D.mean(axis=1, skipna=True)
    t, p = ST.nw_t(pooled.to_numpy(), 5)
    out = {"days": int(len(pooled)), "mean_per_day": float(pooled.mean()), "nw_t": t, "p": p, "per": {}}
    for sid, s in per.items():
        tt, pp = ST.nw_t(s.to_numpy(), 5)
        out["per"][sid] = {"days": int(len(s)), "mean_per_day": float(s.mean()), "nw_t": tt, "p": pp}
    return out


# ------------------------------------------------------------------------------------------------------------ exogeneity
def exogeneity(sids=("PAXG_USDC", "IBIT_BTC", "EWY_KODEX200")) -> dict:
    out = {}
    for sid in sids:
        S = LD.build(sid)
        P = S.P
        L, live, mask = P.L, P.p.live, (S.is_m if S.long else P.hist)
        beta = LD.E.johansen_beta(L.uA, L.uB, mask) if P.p.ps.control else 1.0
        m = MD.fit_linear(L, live, mask, beta)
        h = MD.hac_alphas(L, live, mask, beta, m.p)
        thin = P.p.thin
        deep = "a" if thin == "b" else "b"
        tA, tB = h["t_alpha_A"], h["t_alpha_B"]
        aA, aB = h["alpha_A"], h["alpha_B"]
        # correcting signs: alpha_A < 0, alpha_B > 0 (z = uA - beta uB)
        corr = {"A": aA < 0 and abs(tA) > 1.96, "B": aB > 0 and abs(tB) > 1.96}
        sig = {"A": abs(tA) > 1.96, "B": abs(tB) > 1.96}
        thin_l, deep_l = thin.upper(), deep.upper()
        ok = corr[thin_l] and not sig[deep_l]
        irf = MD.irf_z(m, L, live, mask, horizons=(1, 12, 48, 288) if S.freq == "5m" else (1, 5, 10, 20),
                       nboot=200, block=288 if S.freq == "5m" else 20, deep="B" if deep == "b" else "A")
        out[sid] = {"thin": thin_l, "deep": deep_l, "hac": h, "deep_weakly_exogenous_thin_adjusts": bool(ok),
                    "kappa": aA - beta * aB, "half_life_bars": math.log(2) / abs(aA - beta * aB) if aA != beta * aB else None,
                    "irf_z": irf}
    return out


# ------------------------------------------------------------------------------------------------------------ walk-forward
def wf_check(sid: str, variants: list[str]) -> dict:
    S = LD.build(sid)
    base = S.base
    days = np.unique(S.P.p.day[base])
    blocks = C.day_blocks(S.P.p.day[base], S.K)
    folds = []
    for k in range(1, len(blocks)):
        te = np.isin(S.P.p.day, blocks[k]) & base
        tr = base.copy()
        tr[max(0, int(np.flatnonzero(te)[0]) - S.emb):] = False
        if tr.sum() >= 50 and te.sum() >= 5:
            folds.append((k, tr, te))
    S.folds = folds
    out = {"blocks": len(folds), "days": int(len(days))}
    for v in variants:
        r = LD.run_variant(S, v)
        k = f"{S.real[0]}_{S.real[1]}"
        out[v] = {x: r["cv"][k].get(x) for x in ("sharpe", "cagr", "maxdd", "n_trades")}
    return out


# ------------------------------------------------------------------------------------------------------------ verdicts
def verdicts(rows, ll, ewy, quotes, stress) -> dict:
    by = {(r["sid"], r["var"]): r for r in rows}

    def sh(sid, v, seg="cv"):
        r = by.get((sid, v))
        if r is None:
            return None
        return r["sharpe"] if seg == "cv" else r.get("ho_sharpe")

    V = {}
    # H-SB-1
    l5, l5h = ll["V5"], ll.get("V5_ho", {})
    sup = (l5.get("p") or 1) < 0.05 and (l5h.get("mean_per_day") or -1) > 0
    con = (l5.get("mean_per_day") or 0) <= 0
    V["H-SB-1"] = {"pooled": l5, "clean_holdout": l5h, "verdict": "supports" if sup else ("contradicts" if con else "inconclusive")}

    def sharpe_diff(var, base_of=lambda s: "V0"):
        d = [(sh(s, var) or 0) - (sh(s, base_of(s)) or 0) for s in STRAT if by.get((s, var)) is not None]
        dh = [(sh(s, var, "ho") or 0) - (sh(s, base_of(s), "ho") or 0) for s in ("GLD_XAU", "CRACK321", "CRUSH")
              if by.get((s, var)) is not None]
        return d, dh

    for hid, var in (("H-SB-2", "V5"), ("H-SB-3", "V7")):
        d, dh = sharpe_diff(var)
        w = ST.wilcoxon_greater(d)
        hm = float(np.median(dh)) if dh else None
        sup = (w["p"] or 1) < 0.05 and (hm or -1) > 0
        con = (w["median"] or 0) <= 0
        V[hid] = {"diffs": d, "wilcoxon": w, "holdout_diffs": dh, "holdout_median": hm,
                  "verdict": "supports" if sup else ("contradicts" if con else "inconclusive")}
    d, dh = sharpe_diff("V8")
    w = ST.wilcoxon_greater(d)
    l8 = ll["V8"]
    hm = float(np.median(dh)) if dh else None
    sup = (l8.get("p") or 1) < 0.05 and (w["median"] or -1) > 0 and (hm or -1) > 0
    con = (l8.get("mean_per_day") or 0) <= 0
    V["H-SB-4"] = {"ll": l8, "ll_holdout": ll.get("V8_ho"), "diffs": d, "wilcoxon": w, "holdout_diffs": dh,
                   "verdict": "supports" if sup else ("contradicts" if con else "inconclusive")}
    # H-SB-5 controls
    ctrl = {}
    holm_any = False
    dsr_ok = True
    for sid in CTRL:
        ps = {r["var"]: r["nw_p"] for r in rows if r["sid"] == sid and r["nw_p"] == r["nw_p"]}
        hp = ST.holm(ps)
        best = max((r for r in rows if r["sid"] == sid), key=lambda r: r["sharpe"] or -9)
        ctrl[sid] = {"holm": hp, "best_var": best["var"], "best_sharpe": best["sharpe"], "best_dsr": best.get("dsr"),
                     "best_ho_sharpe": best.get("ho_sharpe"), "max_dsr": max((r.get("dsr") or 0) for r in rows if r["sid"] == sid)}
        holm_any |= any(v is not None and v < 0.05 for v in hp.values())
        dsr_ok &= ctrl[sid]["max_dsr"] < 0.5
    V["H-SB-5"] = {"controls": ctrl, "verdict": "contradicts" if holm_any else ("supports" if dsr_ok else "inconclusive")}
    # H-SB-6, 7, 11b from ewy
    if ewy:
        c = ewy["capture"]
        sup = c["share"] >= 0.5 and c["p_share_le_timeshare"] < 0.05
        con = c["share"] <= c["held_time_share"]
        V["H-SB-6"] = {"capture": c, "verdict": "supports" if sup else ("contradicts" if con else "inconclusive")}
        rc = ewy["recost"]
        sup = rc["sharpe_session_costs"] > 0 and (rc["nw_p"] or 1) < 0.05
        con = rc["sharpe_session_costs"] <= 0
        V["H-SB-7"] = {"recost": rc, "verdict": "supports" if sup else ("contradicts" if con else "inconclusive")}
    # H-SB-8
    if quotes:
        pa, ib = quotes["pairs"]["PAXG_USDC"], quotes["pairs"]["IBIT_BTC"]
        i_ok = all((q.get("wilson95") or [0])[0] == (q.get("wilson95") or [0])[0] and (q.get("share_outside") or 0) >= 0.3
                   for q in (pa, ib))
        nlt = pa.get("ratio_lt1", 0) + ib.get("ratio_lt1", 0)
        npairs = pa.get("edge_pairs", 0) + ib.get("edge_pairs", 0)
        from scipy.stats import binomtest

        p2 = float(binomtest(nlt, npairs, 0.5, alternative="greater").pvalue) if npairs else 1.0
        med = float(np.median([pa.get("ratio_median") or 1, ib.get("ratio_median") or 1]))
        sup = i_ok and p2 < 0.05
        con = med >= 1
        V["H-SB-8"] = {"paxg": {k: v for k, v in pa.items() if k != "trades"}, "ibit": {k: v for k, v in ib.items() if k != "trades"},
                       "pooled_sign_p": p2, "part_i_both": i_ok,
                       "verdict": "supports" if sup else ("contradicts" if con else "inconclusive")}
    # H-SB-9 tweaks
    tw = {}
    ps = {}
    for t in LD.TWEAKS:
        d = [(sh(s, t) or 0) - (sh(s, primary(s)) or 0) for s in STRAT if by.get((s, t)) is not None]
        dh = [(sh(s, t, "ho") or 0) - (sh(s, primary(s), "ho") or 0) for s in ("GLD_XAU", "CRACK321", "CRUSH") if by.get((s, t))]
        w = ST.wilcoxon_greater(d)
        tw[t] = {"diffs": d, "wilcoxon": w, "holdout_diffs": dh, "holdout_median": float(np.median(dh)) if dh else None}
        ps[t] = w["p"]
    hp = ST.holm(ps)
    for t in tw:
        tw[t]["holm"] = hp[t]
    sup = any((hp[t] or 1) < 0.05 and (tw[t]["holdout_median"] or -1) > 0 for t in tw)
    con = all((tw[t]["wilcoxon"]["median"] or 0) <= 0 for t in tw)
    V["H-SB-9"] = {"tweaks": tw, "verdict": "supports" if sup else ("contradicts" if con else "inconclusive")}
    # H-SB-10 kill rules
    if stress:
        kr = {}
        pp = {}
        for K in ("K1", "K2", "K3", "K4"):
            dd = [stress[s]["kill"][K]["d_maxdd"] for s in STRAT if s in stress]
            ds = [stress[s]["kill"][K]["d_sharpe"] for s in STRAT if s in stress]
            w = ST.wilcoxon_less(dd)
            kr[K] = {"d_maxdd": dd, "d_sharpe": ds, "median_d_sharpe": float(np.median(ds)), "wilcoxon_maxdd": w}
            pp[K] = w["p"]
        hp = ST.holm(pp)
        for K in kr:
            kr[K]["holm"] = hp[K]
        sup = any((hp[K] or 1) < 0.05 and kr[K]["median_d_sharpe"] >= 0 for K in kr)
        con = all(kr[K]["median_d_sharpe"] < 0 and not ((hp[K] or 1) < 0.05) for K in kr)
        V["H-SB-10"] = {"rules": kr, "verdict": "supports" if sup else ("contradicts" if con else "inconclusive")}
    # H-SB-11 weak exogeneity (exogeneity.json from exogeneity(); session alphas from ewy.json)
    ex = json.loads((OUT / "exogeneity.json").read_text(encoding="utf-8")) if (OUT / "exogeneity.json").is_file() else {}
    if ex and ewy:
        a_ok = sum(bool(d["deep_weakly_exogenous_thin_adjusts"]) for d in ex.values())
        bs = ewy["alpha_sessions"]["by_session"]
        b_ok = (bs["alpha_krx_B"] > 0 and abs(bs["t_alpha_krx_B"]) > 1.96 and bs["alpha_nyse_A"] < 0
                and abs(bs["t_alpha_nyse_A"]) > 1.96)
        V["H-SB-11"] = {"a_count": a_ok, "b_holds": bool(b_ok), "session_alphas": bs,
                        "per": {k: {kk: d["hac"][kk] for kk in ("alpha_A", "t_alpha_A", "alpha_B", "t_alpha_B")} | {"thin": d["thin"]}
                                for k, d in ex.items()},
                        "verdict": "supports" if (a_ok >= 2 and b_ok) else ("contradicts" if a_ok == 0 else "inconclusive")}
    return V


def main(record: bool = False) -> dict:
    sids = [s for s in LD.STRATS if (OUT / "ladder" / f"{s}.json").is_file()]
    rows, mats = scoreboard(sids)
    meta = dsr_pbo(rows, mats)
    ll = {"V5": ll_test("V5"), "V8": ll_test("V8"), "V7": ll_test("V7"), "V1": ll_test("V1"), "V3": ll_test("V3"),
          "V6": ll_test("V6"),
          "V5_ho": ll_test("V5", "ho", ("GLD_XAU", "CRACK321", "CRUSH")), "V8_ho": ll_test("V8", "ho", ("GLD_XAU", "CRACK321", "CRUSH"))}
    ll_ctrl = {v: ll_test(v, "cv", CTRL) for v in ("V5", "V8")}
    rd = lambda p: json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}  # noqa: E731
    ewy = rd(OUT / "ewy.json")
    quotes = rd(OUT / "quotes" / "quotes.json")
    stress = rd(OUT / "stress" / "stress.json")
    V = verdicts(rows, ll, ewy, quotes, stress)
    out = {"rows": rows, "meta": meta, "ll": ll, "ll_controls": ll_ctrl, "verdicts": V}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=LD._js), encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT / "scoreboard.csv", index=False)
    if record:
        record_all(V, meta)
    return out


def record_all(V: dict, meta: dict) -> None:
    from ai_trader.research.hypotheses import record

    seg_of = {"H-SB-1": "pooled", "H-SB-2": "pooled", "H-SB-3": "pooled", "H-SB-4": "pooled", "H-SB-5": "pooled",
              "H-SB-6": "pooled", "H-SB-7": "pooled", "H-SB-8": "clean_holdout", "H-SB-9": "pooled", "H-SB-10": "pooled",
              "H-SB-11": "pooled"}
    for hid, v in V.items():
        m = json.loads(json.dumps(v, default=LD._js))
        m["n_trials_cumulative"] = meta["N_cumulative"]
        record(hid, seg_of[hid], v["verdict"], m, note="SPREADSB phase B; exploratory unless stated; report research/reports/spreadsb_2026-12-10.md",
               data="data/research/spreadsb/summary.json")


if __name__ == "__main__":
    o = main(record="--record" in sys.argv)
    print(json.dumps(o["meta"], indent=1, default=LD._js))
    for h, v in o["verdicts"].items():
        print(h, v["verdict"])
