"""D-DDMETH: which drawdown-threshold method covers the next 26 weeks on BOOKX?

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name killfut --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.killfut.ddmeth pairs      # -> ddmeth_pairs.parquet
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.killfut.ddmeth summarise  # -> D-DDMETH.json

D-DDP95's design (ideation14.book._pairs): vol-scaled BOOKX streams with >= 4 years, semiannual origins 2008-01-01 ..
2026-01-01, trailing 1,096 calendar days, next 182 days; the same exclusions; ONC families from D-BOOKX-FAM. Per pair,
thresholds at p90 / p95 / p99 of the 182-day max drawdown (compounded) from:
  A   rolling 182-day windows of the trailing 3 years (bookv1.spec.dd_p95, the K2 / FcP method; RB-1: D-DDP95's 13.0 %);
  B   stationary bootstrap block 20 (1,000 x 182, ideation14 seed; RB-1: D-DDP95's 7.3 %);
  B5 / B10 / B40   the same at mean blocks 5 / 10 / 40;
  BPW the same at the Politis-White automatic stationary block (arch.bootstrap.optimal_block_length, rounded, 1..200);
  C   iid bootstrap (block 1);
  D   GARCH(1,1)-t fitted to the trailing window (arch, constant mean, x100), 1,000 simulated 182-day paths from the last
      conditional variance;
  E   drifted Brownian motion at the trailing mean and vol (Gaussian daily increments, 1,000 paths);
  F   B with the trailing mean halved (Sharpe haircut x 0.5).
Coverage = share of pairs whose realised next-182-day max DD exceeds the threshold (nominal 10 / 5 / 1 %), pooled and
family-weighted with origin-cluster bootstrap intervals (ideation14.book._shares), by ONC family, BOOKX family, calendar,
scope and era (origins 2008-2016 vs 2017-2026); calibration slope = OLS of the observed exceedance rate on the nominal one
over the levels 0.50 / 0.75 / 0.90 / 0.95 / 0.99 (PIT of the realised DD under each method).
"""

from __future__ import annotations

import gc
import sys
import time
import warnings

import numpy as np
import pandas as pd

from . import common as C

TRAIL, H = 1096, 182
NSIM = 1000
LEVELS = (0.90, 0.95, 0.99)
PIT_LEVELS = (0.50, 0.75, 0.90, 0.95, 0.99)
I14_SEED = 20261230
METHODS = ("A", "B", "B5", "B10", "B40", "BPW", "C", "D", "E", "F")


def _idx(block: float) -> np.ndarray:
    from ai_trader.research.v1ch import odds as OD

    return OD.path_idx(TRAIL, H, NSIM, block=block, seed=I14_SEED)


def garch_sim(tr: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray | None, dict]:
    from arch import arch_model

    y = tr * 100.0
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = arch_model(y, mean="Constant", vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off", show_warning=False)
        p = res.params
        mu, om, al, be, nu = float(p["mu"]), float(p["omega"]), float(p["alpha[1]"]), float(p["beta[1]"]), float(p["nu"])
        if not all(np.isfinite([mu, om, al, be, nu])) or nu <= 2.05 or om <= 0:
            return None, {"fail": "params"}
        pers = al + be
        if pers >= 0.999:
            sc = 0.999 / pers
            al, be = al * sc, be * sc
        s2_last = float(res.conditional_volatility[-1]) ** 2
        e_last = float(y[-1] - mu)
        s2 = np.full(NSIM, om + al * e_last**2 + be * s2_last)
        tsc = np.sqrt((nu - 2.0) / nu)
        X = np.empty((NSIM, H))
        for t in range(H):
            e = np.sqrt(s2) * rng.standard_t(nu, NSIM) * tsc
            X[:, t] = (mu + e) / 100.0
            s2 = om + al * e**2 + be * s2
        return X, {"persistence": pers, "nu": nu}
    except Exception as ex:  # noqa: BLE001
        return None, {"fail": type(ex).__name__}


def pw_block(tr: np.ndarray) -> int:
    from arch.bootstrap import optimal_block_length

    try:
        b = float(optimal_block_length(tr)["stationary"].iloc[0])
        return int(min(200, max(1, round(b)))) if np.isfinite(b) else 20
    except Exception:  # noqa: BLE001
        return 20


def pairs() -> pd.DataFrame:
    from numpy.lib.stride_tricks import sliding_window_view

    from ai_trader.research.bookx import book as B
    from ai_trader.research.bookx import streams as ST
    from ai_trader.research.ideation14 import book as IB

    t00 = time.time()
    fam = C.load_json(C.R / "ideation14" / "D-BOOKX-FAM.json")["labels"]
    W, meta = ST.load()
    W = W.loc[:B.END]
    V = B.vol_scale(W, B.kind_of(meta))
    first = pd.to_datetime(meta["first"]).reindex(W.columns)
    last = pd.to_datetime(meta["last"]).reindex(W.columns)
    idx = W.index.to_numpy()
    span = (idx[:, None] >= first.to_numpy()[None, :]) & (idx[:, None] <= last.to_numpy()[None, :])
    S = V.fillna(0.0).where(span)
    del V, W, span
    gc.collect()
    first = pd.to_datetime(meta["first"])
    last = pd.to_datetime(meta["last"])
    span_y = (last - first).dt.days / 365.25
    pos = {d: i for i, d in enumerate(S.index)}
    cache = {b: _idx(b) for b in (20.0, 5.0, 10.0, 40.0, 1.0)}
    rng_d, rng_e = np.random.default_rng(C.SEED + 31), np.random.default_rng(C.SEED + 32)
    rows, n_ex = [], 0
    for si, sid in enumerate(S.columns):
        if span_y[sid] < 4.0:
            continue
        x_all = S[sid].to_numpy(float)
        for o in IB._origins():
            lo, hi = o - pd.Timedelta(days=TRAIL), o + pd.Timedelta(days=181)
            if first[sid] > lo or last[sid] < hi or lo not in pos or hi not in pos:
                continue
            i0, io, ih = pos[lo], pos[o], pos[hi]
            tr = np.nan_to_num(x_all[i0:io])
            fw = np.nan_to_num(x_all[io:ih + 1])
            if len(tr) != TRAIL or len(fw) != H:
                continue
            nz = int((tr != 0).sum())
            if nz < 60 or (tr <= -1).any() or (fw <= -1).any():
                n_ex += 1
                continue
            wA = IB._wdd(sliding_window_view(tr, H))
            if float(np.quantile(wA, 0.95)) <= 0:
                n_ex += 1
                continue
            real = float(IB._wdd(fw))
            dists = {"A": wA, "B": IB._wdd(tr[cache[20.0]]), "B5": IB._wdd(tr[cache[5.0]]), "B10": IB._wdd(tr[cache[10.0]]), "B40": IB._wdd(tr[cache[40.0]]),
                     "C": IB._wdd(tr[cache[1.0]])}
            pb = pw_block(tr)
            if float(pb) not in cache:
                cache[float(pb)] = _idx(float(pb))
            dists["BPW"] = IB._wdd(tr[cache[float(pb)]])
            Xg, ginfo = garch_sim(tr, rng_d)
            dists["D"] = IB._wdd(Xg) if Xg is not None else None
            mu, sd = float(tr.mean()), float(tr.std(ddof=1))
            dists["E"] = IB._wdd(mu + sd * rng_e.standard_normal((NSIM, H)))
            dists["F"] = IB._wdd((tr - 0.5 * mu)[cache[20.0]])
            row = {"sid": sid, "origin": o, "fam": fam.get(sid), "bx_family": meta.loc[sid, "family"], "calendar": meta.loc[sid, "calendar"],
                   "scope": meta.loc[sid, "scope"], "real": real, "pw_block": pb, "garch_fail": ginfo.get("fail"), "garch_pers": ginfo.get("persistence"),
                   "trail_sharpe": mu / sd * np.sqrt(365) if sd > 0 else np.nan}
            for m, dv in dists.items():
                for lv in LEVELS:
                    row[f"q{round(lv * 100)}_{m}"] = float(np.quantile(dv, lv)) if dv is not None else np.nan
                row[f"pit_{m}"] = float(np.mean(dv < real)) if dv is not None else np.nan
            rows.append(row)
        if si % 20 == 0:
            C.log(f"[ddmeth] stream {si}/{S.shape[1]}: {len(rows)} pairs, {len(cache)} block caches ({time.time() - t00:.0f}s)")
            if rows:
                pd.DataFrame(rows).to_parquet(C.guard(C.OUT / "ddmeth_pairs.parquet"))
    P = pd.DataFrame(rows)
    P.to_parquet(C.guard(C.OUT / "ddmeth_pairs.parquet"))
    C.save("ddmeth_pairs_meta.json", {"pairs": len(P), "excluded": n_ex, "elapsed_s": time.time() - t00, "pw_blocks": sorted(int(b) for b in cache)})
    return P


def _calib(P: pd.DataFrame, m: str) -> dict:
    pit = P[f"pit_{m}"].to_numpy()
    pit = pit[np.isfinite(pit)]
    nom = np.array([1 - lv for lv in PIT_LEVELS])
    obs = np.array([float(np.mean(pit > lv)) for lv in PIT_LEVELS])
    b, a = np.polyfit(nom, obs, 1)
    return {"nominal": nom.tolist(), "observed": obs.tolist(), "slope": float(b), "intercept": float(a), "n": int(len(pit))}


def summarise() -> dict:
    from ai_trader.research.ideation14 import book as IB

    P = pd.read_parquet(C.OUT / "ddmeth_pairs.parquet")
    ref = C.load_json(C.R / "ideation14" / "D-DDP95.json")["primary_vol_scaled_3y"]
    P["ex1_A_rb"] = P["real"] > P["q95_A"]
    P["ex1_B_rb"] = P["real"] > P["q95_B"]
    rbA, rbB = IB._shares(P, "ex1_A_rb"), IB._shares(P, "ex1_B_rb")
    rb = {"A": {"mine": rbA["family_weighted"], "ref": ref["ex1_A"]["family_weighted"], "pairs": rbA["pairs"], "ref_pairs": ref["ex1_A"]["pairs"]},
          "B": {"mine": rbB["family_weighted"], "ref": ref["ex1_B"]["family_weighted"]}}
    rb_ok = abs(rb["A"]["mine"] - rb["A"]["ref"]) < 1e-12 and abs(rb["B"]["mine"] - rb["B"]["ref"]) < 1e-12 and rbA["pairs"] == ref["ex1_A"]["pairs"]
    C.log(f"[ddmeth] RB-1 {rb_ok}: {rb}")
    out = {"id": "D-DDMETH", "rb1": {"ok": bool(rb_ok), **rb}, "pairs": int(len(P)), "streams": int(P["sid"].nunique()), "families": int(P["fam"].nunique()),
           "garch_failures": int(P["garch_fail"].notna().sum()), "pw_block": C.q(P["pw_block"], (0.1, 0.5, 0.9)), "methods": {}}
    early = P["origin"] < pd.Timestamp("2017-01-01")
    for m in METHODS:
        mo = {"levels": {}}
        for lv in LEVELS:
            col = f"ex{round(lv * 100)}_{m}"
            Q = P[np.isfinite(P[f"q{round(lv * 100)}_{m}"])].copy()
            Q[col] = Q["real"] > Q[f"q{round(lv * 100)}_{m}"]
            s = IB._shares(Q, col)
            e1 = IB._shares(Q[Q["origin"] < pd.Timestamp("2017-01-01")], col)
            e2 = IB._shares(Q[Q["origin"] >= pd.Timestamp("2017-01-01")], col)
            mo["levels"][f"p{round(lv * 100)}"] = {"nominal": round(1 - lv, 2), "pooled": s["pooled"], "family_weighted": s["family_weighted"],
                                                   "family_weighted_ci95": s["family_weighted_ci95"], "origin_mean": s["origin_mean"],
                                                   "by_calendar": s["by_calendar"], "by_bx_family": s["by_bx_family"],
                                                   "by_scope": {k: {"n": len(g), "share": float(g[col].mean())} for k, g in Q.groupby("scope")},
                                                   "era_2008_2016": {"family_weighted": e1["family_weighted"], "ci95": e1["family_weighted_ci95"], "pairs": e1["pairs"]},
                                                   "era_2017_2026": {"family_weighted": e2["family_weighted"], "ci95": e2["family_weighted_ci95"], "pairs": e2["pairs"]},
                                                   "families_above_nominal": int(sum(1 for v in s["by_onc_family"].values() if v["share"] > 1 - lv)),
                                                   "families": s["families"], "ratio_real_over_threshold_median": float(np.median(Q["real"] / Q[f"q{round(lv * 100)}_{m}"]))}
        mo["calibration"] = _calib(P, m)
        mo["calibration_era_2008_2016"] = _calib(P[early], m)
        mo["calibration_era_2017_2026"] = _calib(P[~early], m)
        mo["median_p95_threshold"] = float(np.nanmedian(P[f"q95_{m}"]))
        out["methods"][m] = mo
        C.log(f"[ddmeth] {m}: p95 fw {mo['levels']['p95']['family_weighted']:.3f} slope {mo['calibration']['slope']:.2f}")
    out["result"] = "descriptive"
    C.save("D-DDMETH.json", out)
    return out


if __name__ == "__main__" and sys.argv[1:] and sys.argv[1] != "posthoc":
    for a in sys.argv[1:]:
        {"pairs": pairs, "summarise": summarise}[a]()


# ------------------------------------------------------------------------------------------------ post hoc arm (NOT registered)
def posthoc_garch_active() -> dict:
    """POST HOC diagnostic, written after method D's 42 % exceedance was seen (not registered, decides nothing): GARCH(1,1)-t
    fitted on the trailing window's NON-ZERO days only, simulated for round(182 x the trailing non-zero share) active days
    from the last conditional variance. Explains whether D's failure is the zero-filled calendar series."""
    from ai_trader.research.bookx import book as B
    from ai_trader.research.bookx import streams as ST
    from ai_trader.research.ideation14 import book as IB

    P = pd.read_parquet(C.OUT / "ddmeth_pairs.parquet")
    W, meta = ST.load()
    W = W.loc[:B.END]
    V = B.vol_scale(W, B.kind_of(meta))
    first = pd.to_datetime(meta["first"]).reindex(W.columns)
    last = pd.to_datetime(meta["last"]).reindex(W.columns)
    idx = W.index.to_numpy()
    span = (idx[:, None] >= first.to_numpy()[None, :]) & (idx[:, None] <= last.to_numpy()[None, :])
    S = V.fillna(0.0).where(span)
    del V, W, span
    gc.collect()
    pos = {d: i for i, d in enumerate(S.index)}
    rng = np.random.default_rng(C.SEED + 33)
    rows = []
    t0 = time.time()
    for k, r in enumerate(P.itertuples(index=False)):
        o = r.origin
        i0, io = pos[o - pd.Timedelta(days=TRAIL)], pos[o]
        tr = np.nan_to_num(S[r.sid].to_numpy(float)[i0:io])
        act = tr[tr != 0]
        n_act = int(round(H * len(act) / len(tr)))
        q = {"sid": r.sid, "origin": o, "n_active_trail": len(act), "n_active_sim": n_act}
        Xg, info = (None, {"fail": "few"}) if (len(act) < 100 or n_act < 5) else garch_sim_n(act, rng, n_act)
        dv = IB._wdd(Xg) if Xg is not None else None
        for lv in LEVELS:
            q[f"q{round(lv * 100)}_Dact"] = float(np.quantile(dv, lv)) if dv is not None else np.nan
        q["pit_Dact"] = float(np.mean(dv < r.real)) if dv is not None else np.nan
        q["fail"] = info.get("fail")
        q["pers"] = info.get("persistence")
        rows.append(q)
        if k % 500 == 0:
            C.log(f"[ddmeth posthoc] {k}/{len(P)} ({time.time() - t0:.0f}s)")
    Q = pd.DataFrame(rows)
    Q.to_parquet(C.guard(C.OUT / "ddmeth_posthoc_garch_active.parquet"))
    M = P.merge(Q, on=["sid", "origin"])
    out = {"label": "POST HOC, not registered; written after method D was seen", "pairs": int(len(M)), "fails": int(M["fail"].notna().sum()),
           "persistence": C.q(M["pers"], (0.1, 0.5, 0.9)), "levels": {}}
    for lv in LEVELS:
        col = f"ex{round(lv * 100)}_Dact"
        Z = M[np.isfinite(M[f"q{round(lv * 100)}_Dact"])].copy()
        Z[col] = Z["real"] > Z[f"q{round(lv * 100)}_Dact"]
        s = IB._shares(Z, col)
        out["levels"][f"p{round(lv * 100)}"] = {"family_weighted": s["family_weighted"], "ci95": s["family_weighted_ci95"], "pooled": s["pooled"], "by_calendar": s["by_calendar"]}
    out["calibration"] = _calib(M.rename(columns={"pit_Dact": "pit_Dact"}), "Dact")
    d = C.load("D-DDMETH.json")
    d["posthoc_D_active_days"] = out
    D = P[np.isfinite(P["q95_D"])]
    d["method_D_diagnostic"] = {"persistence": C.q(P["garch_pers"], (0.1, 0.25, 0.5, 0.9)), "share_persistence_ge_0.98": float((P["garch_pers"] >= 0.98).mean()),
                                "fails": int(P["garch_fail"].notna().sum()), "median_q95_D_over_q95_B": float(np.median(D["q95_D"] / D["q95_B"]))}
    C.save("D-DDMETH.json", d)
    C.log(f"[ddmeth posthoc] {out}")
    return out


def garch_sim_n(y_act: np.ndarray, rng: np.random.Generator, n: int) -> tuple[np.ndarray | None, dict]:
    """garch_sim on an active-day series for n steps."""
    from arch import arch_model

    y = y_act * 100.0
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = arch_model(y, mean="Constant", vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off", show_warning=False)
        p = res.params
        mu, om, al, be, nu = float(p["mu"]), float(p["omega"]), float(p["alpha[1]"]), float(p["beta[1]"]), float(p["nu"])
        if not all(np.isfinite([mu, om, al, be, nu])) or nu <= 2.05 or om <= 0:
            return None, {"fail": "params"}
        pers = al + be
        if pers >= 0.999:
            sc = 0.999 / pers
            al, be = al * sc, be * sc
        s2 = np.full(NSIM, om + al * float(y[-1] - mu) ** 2 + be * float(res.conditional_volatility[-1]) ** 2)
        tsc = np.sqrt((nu - 2.0) / nu)
        X = np.empty((NSIM, n))
        for t in range(n):
            e = np.sqrt(s2) * rng.standard_t(nu, NSIM) * tsc
            X[:, t] = (mu + e) / 100.0
            s2 = om + al * e**2 + be * s2
        return X, {"persistence": pers}
    except Exception as ex:  # noqa: BLE001
        return None, {"fail": type(ex).__name__}


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "posthoc":
    posthoc_garch_active()
