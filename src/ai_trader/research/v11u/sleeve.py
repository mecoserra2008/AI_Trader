"""V11U sleeve level (D-V11U-1 .. -3, registered ae39979): V11 unchanged on point-in-time universes, random universes,
the hindsight bound and influence runs.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1500 --slots light --threads 1 --name v11u_core -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.v11u.sleeve core      # -> data/research/v11u/core.json, streams.parquet
    ... -m ai_trader.research.v11u.sleeve random                                       # -> data/research/v11u/rand.npz, rand.json
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ai_trader.research.v11u import common as C
from ai_trader.research.v11u import fastv11 as F
from ai_trader.research.v11u import universes as U

N_RAND = 500


def setup():
    from ai_trader.research.trendsr import data as D
    from ai_trader.research.trendsr import run as R

    fr, meta, _cls = C.panel_frames()
    fx, rf = R.fx_dict(), D.irx()
    pre = F.precompute(fr, meta, fx, rf)
    dv = C.dollar_volume(fr, meta, fx)
    L = C.liquidity_table(dv)
    oi = C.cot_oi_table(fr, meta, fx)
    cx = U.Ctx(fr, meta, L, oi)
    return fr, meta, fx, rf, pre, cx


def full(pre, s: pd.Series) -> pd.Series:
    return s.reindex(pre.dates)


def rules(cx) -> dict[str, tuple[dict, bool]]:
    return {"PIT-LIQ50": (U.pit_liq(cx, 50e6), False), "PIT-LIQ20": (U.pit_liq(cx, 20e6), False), "PIT-LIQ200": (U.pit_liq(cx, 200e6), False),
            "PIT-COT": (U.pit_cot(cx), False), "PIT-AGE10": (U.pit_liq(cx, 50e6, min_sessions=2520), False), "PIT-ALL": (U.pit_all(cx), False),
            "FUT-ONLY": (U.fixed([n for n in cx.official if not cx.is_proxy(n)]), False), "CLASS-EQ": (U.fixed(cx.official), True),
            "LIQ-T23": (U.liq_t23(cx), False), "PIT-LIQ50-EQ": (U.pit_liq(cx, 50e6), True)}


def core() -> dict:
    t0 = time.time()
    fr, meta, fx, rf, pre, cx = setup()
    C.OUT.mkdir(parents=True, exist_ok=True)
    cx.L.to_csv(C.OUT / "liquidity_L.csv")
    cx.oi.to_csv(C.OUT / "cot_notional_oi.csv")
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "names": pre.names, "classes": dict(cx.cls),
           "segments": {"IS": [str(C.IS0.date()), str(C.IS1.date())], "HO": [str(C.CUT.date()), str(pre.dates[-1].date())]}}
    off = F.run(pre, U.fixed(cx.official), keep_inst=True)
    ref = pd.read_parquet(C.ROOT / "data" / "research" / "trendsr" / "daily_futures.parquet")["V11_trendonly"].dropna()
    j = pd.concat([off["net"], ref], axis=1, join="inner")
    res["recon_official"] = {"n": len(j), "max_abs_diff": float((j.iloc[:, 0] - j.iloc[:, 1]).abs().max()), "n_ref": len(ref)}
    assert res["recon_official"]["max_abs_diff"] < 1e-9 and len(j) == len(ref), res["recon_official"]
    S = {"OFFICIAL": full(pre, off["net"])}
    inst = off["inst"]
    is_pnl = inst.loc[C.IS0:C.IS1].sum()
    res["official_inst_IS_pnl"] = {k: float(v) for k, v in is_pnl.items()}
    res["official_class_IS_sharpe"] = {c: C.sharpe252(inst.loc[C.IS0:C.IS1, [n for n in inst.columns if cx.cls[n] == c]].sum(axis=1))
                                       for c in sorted(set(cx.cls.values()))}
    res["official"] = C.stats(off["net"])
    res["n_markets_official"] = {str(y): len([n for n in cx.official if n in cx.pool(y)]) for y in cx.years}
    print("official", round(time.time() - t0), res["official"]["IS"]["sharpe"], flush=True)
    # ------------------------------------------------------------------ rules
    res["rules"] = {}
    rl = rules(cx)
    rl["ORACLE-T23"] = (U.oracle_t23(cx, res["official_inst_IS_pnl"]), False)
    for nm, (sets, ceq) in rl.items():
        r = F.run(pre, sets, class_eq=ceq)
        S[nm] = full(pre, r["net"])
        res["rules"][nm] = {"stats": C.stats(r["net"]), "diff_IS": C.diff_vs(r["net"], off["net"], "IS"), "diff_HO": C.diff_vs(r["net"], off["net"], "HO"),
                            "class_eq": ceq, "sets_vs_official": U.diff_official(cx, sets) if len(sets) > 1 else None,
                            "class_shares": U.class_shares(cx, sets), "mean_idm_IS": float(np.nanmean(r["idm"][(pre.dates >= C.IS0) & (pre.dates <= C.IS1)]))}
        print(nm, round(time.time() - t0), round(res["rules"][nm]["stats"]["IS"]["sharpe"], 3), flush=True)
    so = res["official"]["IS"]["sharpe"]
    sp = res["rules"]["PIT-LIQ50"]["stats"]["IS"]["sharpe"]
    res["h_F_primary"] = (so - sp) / so
    res["sets_2027"] = {nm: sorted(sets[2027]) for nm, (sets, _c) in rl.items() if 2027 in sets}
    res["pit_liq50_2027_vs_official"] = {"missing": sorted(set(cx.official) - set(rl["PIT-LIQ50"][0][2027])),
                                         "extra": sorted(set(rl["PIT-LIQ50"][0][2027]) - set(cx.official))}
    res["pit_liq50_2027_differs_by"] = len(res["pit_liq50_2027_vs_official"]["missing"]) + len(res["pit_liq50_2027_vs_official"]["extra"])
    # ------------------------------------------------------------------ influence
    loo = {}
    for n in cx.official:
        r = F.run(pre, U.fixed([x for x in cx.official if x != n]))
        loo[n] = {k: C.stats(r["net"])[k].get("sharpe") for k in ("IS", "HO")}
    res["loo_market"] = loo
    looc = {}
    for c in sorted(set(cx.cls.values())):
        r = F.run(pre, U.fixed([x for x in cx.official if cx.cls[x] != c]))
        looc[c] = {k: C.stats(r["net"])[k].get("sharpe") for k in ("IS", "HO")}
        S[f"LOO-{c}"] = full(pre, r["net"])
    res["loo_class"] = looc
    print("loo", round(time.time() - t0), flush=True)
    # ------------------------------------------------------------------ exact-engine check on 5 random fixed subsets
    res["recon_subsets"] = recon_subsets(fr, meta, fx, rf, pre, cx)
    print("recon", round(time.time() - t0), flush=True)
    pd.DataFrame(S).to_parquet(C.OUT / "streams.parquet")
    res["elapsed_s"] = round(time.time() - t0)
    (C.OUT / "core.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def recon_subsets(fr, meta, fx, rf, pre, cx, n: int = 5) -> list[dict]:
    from ai_trader.research.trendsr import engine as E
    from ai_trader.research.trendsr import run as R

    rng = np.random.default_rng(C.SEED + 9)
    out = []
    for _ in range(n):
        sub = sorted(rng.choice(cx.official, size=30, replace=False))
        fast = F.run(pre, U.fixed(sub))["net"]
        _P, s = R.run_book({k: fr[k] for k in sub}, {k: meta[k] for k in sub}, E.Cfg(sleeves=("trend",)), fx, rf, tag="exact subset")
        ex = R.series(s)
        j = pd.concat([fast, ex], axis=1, join="inner").dropna()
        out.append({"subset": sub, "n": len(j), "corr": float(j.corr().iloc[0, 1]), "max_abs_diff": float((j.iloc[:, 0] - j.iloc[:, 1]).abs().max()),
                    "sharpe_fast_IS": C.sharpe252(C.seg(fast, "IS")), "sharpe_exact_IS": C.sharpe252(C.seg(ex, "IS"))})
    return out


def random() -> dict:
    t0 = time.time()
    _fr, _meta, _fx, _rf, pre, cx = setup()
    core_ = json.loads((C.OUT / "core.json").read_text(encoding="utf-8"))
    out = {}
    store = {}
    shares = {}
    sets_keep = {}
    fams = (("BOOT", U.boot, C.SEED), ("RAND-T23", U.rand_t23, C.SEED + 1), ("RAND-U23", U.rand_u23, C.SEED + 2))
    for fam, fn, seed in fams:
        rng = np.random.default_rng(seed)
        sh = np.full((N_RAND, 2), np.nan)
        X = np.full((N_RAND, len(pre.dates)), np.nan, np.float32)
        shr = []
        keep = []
        for i in range(N_RAND):
            sets = fn(cx, rng)
            r = F.run(pre, sets)
            x = r["net"]
            sh[i] = (C.sharpe252(C.seg(x, "IS")), C.sharpe252(C.seg(x, "HO")))
            X[i] = full(pre, x).to_numpy(np.float32)
            shr.append(U.class_shares(cx, sets))
            if i < 5:
                keep.append({str(y): v for y, v in sets.items() if y in (2005, 2015, 2026, 2027)})
            if i % 50 == 0:
                print(fam, i, round(time.time() - t0), flush=True)
        store[fam] = sh
        if fam in ("BOOT", "RAND-T23"):
            store[f"{fam}_streams"] = X
        shares[fam] = shr
        sets_keep[fam] = keep
        so = core_["official"]["IS"]["sharpe"]
        out[fam] = {"IS": C.q(sh[:, 0]), "IS_mean": float(np.nanmean(sh[:, 0])), "IS_sd": float(np.nanstd(sh[:, 0], ddof=1)),
                    "HO": C.q(sh[:, 1]), "HO_mean": float(np.nanmean(sh[:, 1])), "pct_official_IS": float(np.mean(sh[:, 0] <= so)),
                    "pct_official_HO": float(np.mean(sh[:, 1] <= core_["official"]["HO"]["sharpe"])), "bias_IS": float(np.nanmean(sh[:, 0]) - so),
                    "examples": keep}
    lt = core_["rules"]["LIQ-T23"]["stats"]
    orc = core_["rules"]["ORACLE-T23"]["stats"]
    out["RAND-T23"]["pct_LIQ-T23_IS"] = float(np.mean(store["RAND-T23"][:, 0] <= lt["IS"]["sharpe"]))
    out["RAND-T23"]["pct_LIQ-T23_HO"] = float(np.mean(store["RAND-T23"][:, 1] <= lt["HO"]["sharpe"]))
    out["RAND-T23"]["pct_ORACLE_IS"] = float(np.mean(store["RAND-T23"][:, 0] <= orc["IS"]["sharpe"]))
    out["liq_selection_effect_IS"] = lt["IS"]["sharpe"] - out["RAND-T23"]["IS_mean"]
    out["oracle_gain_IS"] = orc["IS"]["sharpe"] - out["RAND-T23"]["IS_mean"]
    out["oracle_gain_HO"] = orc["HO"]["sharpe"] - out["RAND-T23"]["HO_mean"]
    out["class_regression"] = class_ols(store["RAND-U23"][:, 0], shares["RAND-U23"], core_["rules"], cx)
    np.savez_compressed(C.OUT / "rand.npz", **{k.replace("-", "_"): v for k, v in store.items()})
    (C.OUT / "rand_shares.json").write_text(json.dumps(shares), encoding="utf-8")
    out["elapsed_s"] = round(time.time() - t0)
    (C.OUT / "rand.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out


def class_ols(y: np.ndarray, shares: list[dict], rules_: dict, cx) -> dict:
    import statsmodels.api as sm

    cl = sorted(shares[0])
    Xd = pd.DataFrame(shares)[cl]
    base = "Equity"
    Xr = sm.add_constant(Xd.drop(columns=[base]))
    m = sm.OLS(y, Xr, missing="drop").fit(cov_type="HC1")
    off_sh = pd.Series({c: v for c, v in U.class_shares(cx, U.fixed(cx.official)).items()})
    eq = pd.Series({c: 1.0 / len(cl) for c in cl})

    def pred(s):
        x = np.r_[1.0, s.drop(base).reindex(Xr.columns[1:]).to_numpy()]
        return float(m.params.to_numpy() @ x)

    return {"base_class": base, "params": m.params.to_dict(), "bse_hc1": m.bse.to_dict(), "pvalues": m.pvalues.to_dict(), "r2": float(m.rsquared),
            "n": int(m.nobs), "official_shares": off_sh.to_dict(), "pred_at_official_mix": pred(off_sh), "pred_at_equal_mix": pred(eq),
            "note": "coefficients: Sharpe change per unit class share moved from Equity (shares sum to 1)"}


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "core"
    r = core() if cmd == "core" else random()
    print(json.dumps({k: v for k, v in r.items() if k in ("recon_official", "official", "h_F_primary", "pit_liq50_2027_vs_official",
                                                           "liq_selection_effect_IS", "oracle_gain_IS", "elapsed_s")}, indent=1, default=float))
