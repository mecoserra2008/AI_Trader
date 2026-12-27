"""V11U book level (D-V11U-4 .. -6, registered ae39979): the combined de-biased Book v1c / v1c' expectation (V1CH's coin
correction plus the futures-market correction), the frozen Fc / Fb / FcP odds with the V1CH simulator, and the DSR.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 2000 --slots light --threads 1 --name v11u_book -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.v11u.book      # -> data/research/v11u/book.json, odds.json, books.parquet
"""

from __future__ import annotations

import json
import math
import time
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ai_trader.research.v11u import common as C

THR_FCP = 2.0 * 0.0905693566
RULES = ("PIT-LIQ50", "PIT-LIQ20", "PIT-LIQ200", "PIT-COT", "PIT-AGE10", "PIT-ALL", "FUT-ONLY", "CLASS-EQ", "LIQ-T23", "PIT-LIQ50-EQ")


def fut_stream(x: pd.Series) -> pd.Series:
    """Trading-day sleeve stream -> calendar days 0-filled inside its span (v1ch.futures.to_calendar; from 2005-01-04)."""
    from ai_trader.research.v1ch import futures as FU

    return FU.to_calendar(x.loc[FU.T0:].dropna())


def run() -> dict:
    from ai_trader.research.v1ch import book as VB
    from ai_trader.research.v1ch import common as V
    from ai_trader.research.v1ch import select as SE

    t0 = time.time()
    S, med, _meta = VB.load()
    idx = S.index
    Vc = V.vol_scale_daily(S)
    six = SE.six_mask(idx, S.columns)
    liq = SE.mask(idx, S.columns, SE.liq_sets(med))
    st = pd.read_parquet(C.OUT / "streams.parquet")
    rz = np.load(C.OUT / "rand.npz")
    core = json.loads((C.OUT / "core.json").read_text(encoding="utf-8"))
    dates = st.index

    def vf(x: pd.Series, name: str = "F") -> pd.Series:
        return V.vol_scale_daily(fut_stream(x).to_frame(name))[name]

    is_ = lambda x: V.seg(x, V.IS0, V.CUT - pd.Timedelta(days=1))
    ho_ = lambda x: V.seg(x, V.CUT, V.END)
    off = VB.official()["v1cP"]
    S_off = V.sharpe(is_(off))
    books = {}
    for nm in ("OFFICIAL", *RULES, "ORACLE-T23"):
        f = vf(st[nm])
        books[f"SIX|{nm}"] = V.compose_analog(Vc, six, f)
        books[f"LIQ6-H|{nm}"] = V.compose_analog(Vc, liq, f)
    print("rule books", round(time.time() - t0), flush=True)
    v1 = pd.read_parquet(V.OUT / "books.parquet")
    recon = {k: float((books[f"{k}|OFFICIAL"] - v1[f"{k}|V11"]).abs().max()) for k in ("SIX", "LIQ6-H")}
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "recon_vs_v1ch_books_max_abs": recon, "S_off_v1cP_IS2022": S_off,
           "S_off_v1c_IS2021": V.sharpe(V.seg(VB.official()["v1c"], V.OFF0, V.CUT - pd.Timedelta(days=1)))}
    A = {k: {"IS": V.sharpe(is_(b)), "HO": V.sharpe(ho_(b))} for k, b in books.items()}
    res["analog_sharpes"] = A
    A6 = A["SIX|OFFICIAL"]["IS"]
    A_liq_off = A["LIQ6-H|OFFICIAL"]["IS"]
    n = len(is_(off))
    bidx = V.sb_idx(n)
    b_off = V.boot_sharpes(is_(off), bidx)
    b_six = V.boot_sharpes(is_(books["SIX|OFFICIAL"]), bidx)
    b_liq_off = V.boot_sharpes(is_(books["LIQ6-H|OFFICIAL"]), bidx)
    deb = {}
    for nm in (*RULES, "ORACLE-T23"):
        ar = A[f"LIQ6-H|{nm}"]["IS"]
        tot = A6 - ar
        e = {"A_rule_LIQ6H": ar, "A_rule_SIX": A[f"SIX|{nm}"]["IS"], "delta_total": tot, "delta_crypto": A6 - A_liq_off,
             "delta_market": A_liq_off - ar, "delta_fut_six": A6 - A[f"SIX|{nm}"]["IS"], "S_d2": S_off - tot, "ratio": S_off * ar / A6,
             "combined_share": tot / S_off}
        e["interaction"] = tot - e["delta_crypto"] - e["delta_fut_six"]
        b_r = V.boot_sharpes(is_(books[f"LIQ6-H|{nm}"]), bidx)
        bs = b_off - (b_six - b_r)
        e["S_d2_boot"] = V.q(bs)
        e["S_d2_boot_sd"] = float(np.nanstd(bs, ddof=1))
        e["delta_market_boot"] = V.q(b_liq_off - b_r)
        e["delta_total_boot"] = V.q(b_six - b_r)
        if nm == "PIT-LIQ50":
            np.save(C.OUT / "S_d2_boot_primary.npy", bs)
        deb[nm] = e
    res["debias"] = deb
    # random FUT streams at book level (LIQ6-H coins)
    rnd = {}
    for fam in ("BOOT", "RAND_T23"):
        X = rz[f"{fam}_streams"]
        a = np.full((X.shape[0], 2), np.nan)
        for i in range(X.shape[0]):
            b = V.compose_analog(Vc, liq, vf(pd.Series(X[i].astype(float), index=dates)))
            a[i] = (V.sharpe(is_(b)), V.sharpe(ho_(b)))
            if i % 100 == 0:
                print(fam, i, round(time.time() - t0), flush=True)
        rnd[fam] = a
    np.savez_compressed(C.OUT / "book_rand.npz", **rnd)
    sdb = S_off - (A6 - rnd["BOOT"][:, 0])
    res["boot_book"] = {"A_LIQ6H_IS": C.q(rnd["BOOT"][:, 0]), "A_LIQ6H_IS_mean": float(np.nanmean(rnd["BOOT"][:, 0])),
                        "A_LIQ6H_IS_sd": float(np.nanstd(rnd["BOOT"][:, 0], ddof=1)), "S_d_boot_fut": C.q(sdb), "S_d_boot_fut_mean": float(np.nanmean(sdb)),
                        "pct_official_fut": float(np.mean(rnd["BOOT"][:, 0] <= A_liq_off)), "HO_mean": float(np.nanmean(rnd["BOOT"][:, 1]))}
    t23m = float(np.nanmean(rnd["RAND_T23"][:, 0]))
    bound_gap = A["LIQ6-H|ORACLE-T23"]["IS"] - t23m
    res["t23_book"] = {"A_LIQ6H_IS_mean": t23m, "A_LIQ6H_IS": C.q(rnd["RAND_T23"][:, 0]), "A_LIQ6H_HO_mean": float(np.nanmean(rnd["RAND_T23"][:, 1])),
                       "LIQ-T23": A["LIQ6-H|LIQ-T23"], "ORACLE-T23": A["LIQ6-H|ORACLE-T23"], "bound_gap_book": bound_gap,
                       "liq_selection_book": A["LIQ6-H|LIQ-T23"]["IS"] - t23m}
    p = deb["PIT-LIQ50"]
    res["primary"] = {"S_d2": p["S_d2"], "interval80": [p["S_d2_boot"]["p10"], p["S_d2_boot"]["p90"]],
                      "interval90": [p["S_d2_boot"]["p05"], p["S_d2_boot"]["p95"]], "delta_crypto": p["delta_crypto"], "delta_market": p["delta_market"],
                      "delta_total": p["delta_total"], "combined_share": p["combined_share"], "ratio": p["ratio"],
                      "debiased_1.40": res["S_off_v1c_IS2021"] - p["delta_total"], "share_of_1.40": p["delta_total"] / res["S_off_v1c_IS2021"],
                      "rule_range_S_d2": [min(e["S_d2"] for k, e in deb.items() if k in RULES), max(e["S_d2"] for k, e in deb.items() if k in RULES)],
                      "boot_mean_S_d": res["boot_book"]["S_d_boot_fut_mean"], "bound_S_d2": p["S_d2"] - bound_gap, "bound_gap_book": bound_gap}
    v1b = json.loads((V.OUT / "book.json").read_text(encoding="utf-8"))
    res["v1ch_primary"] = v1b["debias"]["primary"]
    # recommendation rule D-V11U-R
    res["rec"] = {"R1_delta_market": p["delta_market"], "R1_2027_differs_by": core["pit_liq50_2027_differs_by"],
                  "R1_recommend_shadow": bool(p["delta_market"] >= 0.10 and core["pit_liq50_2027_differs_by"] >= 3),
                  "R2_bound_gap_book": bound_gap, "R2_recommend_data": bool(bound_gap >= 0.15)}
    res["dsr"] = dsr(st, core)
    res["elapsed_s"] = round(time.time() - t0)
    (C.OUT / "book.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    pd.DataFrame({"official_v1cP": off.reindex(idx), **books}).to_parquet(C.OUT / "books.parquet")
    return res


def dsr(st: pd.DataFrame, core: dict) -> dict:
    from scipy.stats import norm

    from ai_trader.research.v1ch import futures as FU

    D = FU.load()
    var13 = float(np.var([FU.sharpe252(D.loc[:FU.IS_END_FUT, c]) for c in FU.VARS13], ddof=1))
    srs = [core["official"]["IS"]["sharpe"]] + [core["rules"][r]["stats"]["IS"]["sharpe"] for r in RULES]
    varU = float(np.var(srs, ddof=1))
    out = {"var_sr_13_trendsr": var13, "var_sr_v11u_universes": varU, "n_universes": len(srs)}
    for nm in ("OFFICIAL", "PIT-LIQ50"):
        x = C.seg(st[nm], "IS")
        sr = C.sharpe252(x)
        nobs = len(x)
        d = {"sharpe_IS": sr, "n_obs": nobs}
        for N in (13, 424, C.N_TRIALS):
            for vk, vv in (("v13", var13), ("vU", varU)):
                s0 = FU.sr0(vv, N)
                d[f"SR0_N{N}_{vk}"] = s0
                d[f"DSR_N{N}_{vk}"] = float(norm.cdf((sr - s0) / math.sqrt(252) * math.sqrt(nobs - 1)))
        out[nm] = d
    return out


def odds() -> dict:
    from ai_trader.research.bookv1 import v1c as VC
    from ai_trader.research.v1ch import common as V
    from ai_trader.research.v1ch import odds as OD

    bk = json.loads((C.OUT / "book.json").read_text(encoding="utf-8"))
    o = VC.books("v1bP")["v1c"].loc[V.OFF0:V.CUT - pd.Timedelta(days=1)].fillna(0.0).to_numpy(float)
    sd_d = float(o.std(ddof=1))
    z = (o - o.mean()) / sd_d
    idx = OD.path_idx(len(z), V.H_DAYS, OD.N_PATHS)
    boot = np.load(C.OUT / "S_d2_boot_primary.npy")
    boot = boot[np.isfinite(boot)]
    rng = np.random.default_rng(V.SEED + 1)
    S_pred = rng.choice(boot, size=OD.N_PATHS, replace=True)
    br = np.load(C.OUT / "book_rand.npz")["BOOT"][:, 0]
    br = br[np.isfinite(br)]
    rng2 = np.random.default_rng(V.SEED + 2)
    S_predM = S_pred + rng2.choice(br - br.mean(), size=OD.N_PATHS, replace=True)
    p = bk["primary"]
    scen = {"S_off (official v1cP IS 2022-2026H1)": bk["S_off_v1cP_IS2022"], "V1CH S_d (coins only)": bk["v1ch_primary"]["S_d"],
            "S_d2 (combined, primary)": p["S_d2"], "S_d2 p10": p["interval80"][0], "S_d2 p90": p["interval80"][1],
            "BOOT mean S_d": p["boot_mean_S_d"], "bound (oracle survivorship)": p["bound_S_d2"], "zero": 0.0}
    thr = {"Fc": V.THR_C, "Fb": V.THR_B, "FcP": THR_FCP}
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "n_paths": OD.N_PATHS, "days": V.H_DAYS, "vol_ann_base": sd_d * math.sqrt(365),
           "thresholds": thr, "scenarios": {}}
    for nm, S in scen.items():
        X = OD.simulate(z, sd_d, idx, S)
        res["scenarios"][nm] = {"S": S}
        for rk, th in thr.items():
            r = OD.rules(X, th)
            r.pop("_sr")
            res["scenarios"][nm][rk] = {k: r[k] for k in ("P_success", "P_inconclusive", "P_contradicts", "P_K2")} | (
                {"realised_sharpe": r["realised_sharpe"]} if rk == "Fc" else {})
    for nm, Sp in (("PREDICTIVE (S ~ S_d2 bootstrap)", S_pred), ("PREDICTIVE+M (+ market bootstrap dispersion)", S_predM)):
        X = OD.simulate(z, sd_d, idx, Sp)
        res["scenarios"][nm] = {"S_mean": float(Sp.mean()), "S_sd": float(Sp.std())}
        for rk, th in thr.items():
            r = OD.rules(X, th)
            r.pop("_sr")
            res["scenarios"][nm][rk] = {k: r[k] for k in ("P_success", "P_inconclusive", "P_contradicts", "P_K2")}
    # FcP sensitivity: the LIQ6-H|OFFICIAL analog's return shape and vol (IS 2022-01 .. 2026-06)
    a = pd.read_parquet(C.OUT / "books.parquet")["LIQ6-H|OFFICIAL"]
    a = V.seg(a, V.IS0, V.CUT - pd.Timedelta(days=1))
    sd_a = float(a.std(ddof=1))
    za = (a - a.mean()) / sd_a
    idx_a = OD.path_idx(len(za), V.H_DAYS, OD.N_PATHS)
    res["FcP_analog_shape"] = {"vol_ann": sd_a * math.sqrt(365)}
    for nm, S in (("S_d2", p["S_d2"]), ("PREDICTIVE", S_pred), ("zero", 0.0)):
        r = OD.rules(OD.simulate(za, sd_a, idx_a, S), THR_FCP)
        r.pop("_sr")
        res["FcP_analog_shape"][nm] = {k: r[k] for k in ("P_success", "P_inconclusive", "P_contradicts", "P_K2")}
    (C.OUT / "odds.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2 or sys.argv[1] == "book":
        r = run()
        print(json.dumps({k: r[k] for k in ("recon_vs_v1ch_books_max_abs", "primary", "rec", "boot_book", "t23_book")}, indent=1, default=float))
    if len(sys.argv) < 2 or sys.argv[1] in ("odds", "all"):
        r = odds()
        print(json.dumps({n: {k: (v.get("P_success"), v.get("P_inconclusive"), v.get("P_contradicts")) for k, v in s.items() if isinstance(v, dict) and "P_success" in v}
                          for n, s in r["scenarios"].items()}, indent=1, default=float))
