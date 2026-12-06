"""FPT stage 0: descriptive calibration of the analytic baselines on llm_in_sample ONLY.

    ... governor ... -- uv run python -m ai_trader.research.fpt.calib run     -> data/research/fpt/out/stage0_*.json / .parquet

Descriptive, computed after the ladder was registered (H-FPT-1..15). The Student-t is fitted on ALL in-sample rows here (a
description, not a stage-A test; stage A refits it inside each fold). Inference: per-UTC-day means, Newey-West lag 5.
Sections:
  A  window Student-t fits (B0 form) per h
  B  unconditional touch rates vs ANALYTIC-N / ANALYTIC-T per (k, side, h), log loss, constant-recalibration gap
  C  conditional miscalibration: realised / predicted by groups (vol surprise lu_m24, v0 vol state, hour block, weekend,
     jump flag, year, BTC+ETH vs alts) and the share of Brier uncertainty each grouping resolves (an upper bound on what a
     model using that information could gain, in-sample)
  D  time shape: touch of a fixed level by 1, 2, 4, 8, 12, 24 h vs sqrt-time (uniform variance) and the desk profile
  E  symmetric pairs: exit probability vs the band formulas, same-bar ambiguity, overall up-first share
  F  fine tier: label agreement with the hourly tier, 15-min windows, ordering inside ambiguous hours, OHLC convention
  G  Monte Carlo check of the analytic t mixture and of iid fat-tailed steps
  H  structural levels: counts and distances only (touch rates are S4's stage A, not described here)
"""

from __future__ import annotations

import sys
import time

import numpy as np
import polars as pl

from ai_trader.research.fpt import analytic as A
from ai_trader.research.fpt import common as C
from ai_trader.research.fpt import targets as TG
from ai_trader.research.fpt.labels import load_hourly

GROUP_FEATS = ("v0_vol", "lu_m24", "jump24")


def _features(df: pl.DataFrame) -> dict[str, np.ndarray]:
    P = C.load_panel_is(("ts", "symbols", "X", "features"))
    names = [str(x) for x in P["features"]]
    ti = np.searchsorted(P["ts"], df["ts"].to_numpy())
    j = df["sym"].to_numpy().astype(np.int64)
    out = {f: P["X"][ti, j, names.index(f)].astype(np.float64) for f in GROUP_FEATS}
    del P
    return out


def groupings(df: pl.DataFrame, F: dict) -> dict[str, np.ndarray]:
    ts = df["ts"].to_numpy()
    hour = (ts // C.HOUR) % 24
    dow = ((ts // C.DAY) + 3) % 7  # 0 = Monday (1970-01-01 was a Thursday)
    years = pl.Series(ts).cast(pl.Datetime("us")).dt.year().to_numpy()
    lu = F["lu_m24"]
    qs = np.nanquantile(lu, [0.2, 0.4, 0.6, 0.8])
    g = {
        "vol_surprise_q": np.where(np.isfinite(lu), np.searchsorted(qs, lu), -1),
        "v0_vol": np.where(np.isfinite(F["v0_vol"]), F["v0_vol"], -1).astype(int),
        "hour_block": (hour // 6).astype(int),
        "weekend": (dow >= 5).astype(int),
        "jump24": np.where(np.isfinite(F["jump24"]), F["jump24"] > 0.5, False).astype(int),
        "year": years.astype(int),
        "btc_eth": (df["sym"].to_numpy() <= 1).astype(int),
        "cell": df["cell"].to_numpy().astype(int),
    }
    return g


def section_ab(df, Y, sig) -> tuple[dict, dict]:
    ts = df["ts"].to_numpy()
    tf = {h: A.fit_t(df[f"r{h}"].to_numpy() / sig[h]) for h in C.H_HOURS}
    rows = []
    names = TG.target_names()
    for c, nm in enumerate(names):
        k, side, h = nm.split("_")
        k, h = float(k), int(h)
        y = Y[:, c]
        ok = np.isfinite(y)
        pN = float(A.p_touch_bm(k))
        pT = float(A.p_touch_t(k, tf[h]["nu"], tf[h]["c"]))
        rate = float(y[ok].mean())
        dN = C.nw_mean(C.daily_mean(y - pN, ts))
        dT = C.nw_mean(C.daily_mean(y - pT, ts))
        llN = float(C.logloss(np.full(ok.sum(), pN), y[ok]).mean())
        llT = float(C.logloss(np.full(ok.sum(), pT), y[ok]).mean())
        llR = float(C.logloss(np.full(ok.sum(), rate), y[ok]).mean())
        rows.append({"k": k, "side": side, "h": h, "n": int(ok.sum()), "rate": rate, "p_N": pN, "p_T": pT,
                     "ratio_N": rate / pN, "ratio_T": rate / pT, "t_vs_T": dT["t"], "t_vs_N": dN["t"],
                     "ll_N": llN, "ll_T": llT, "ll_const": llR})
    tab = pl.DataFrame(rows)
    tls = {"N": float(tab["ll_N"].mean()), "T": float(tab["ll_T"].mean()), "const": float(tab["ll_const"].mean())}
    # daily paired TLS difference T - N (all 30 targets), descriptive
    diff = np.zeros(len(Y))
    cnt = np.zeros(len(Y))
    for r in rows:
        c = names.index(f"{r['k']:g}_{r['side']}_{r['h']}")
        y = Y[:, c]
        ok = np.isfinite(y)
        dd = C.logloss(np.full(len(y), r["p_T"]), np.nan_to_num(y)) - C.logloss(np.full(len(y), r["p_N"]), np.nan_to_num(y))
        diff += np.where(ok, dd, 0.0)
        cnt += ok
    tls["T_minus_N_daily"] = C.nw_mean(C.daily_mean(np.where(cnt > 0, diff / np.maximum(cnt, 1), np.nan), ts))
    return {"tfit": tf, "table": tab.to_dicts(), "tls": tls}, tf


def section_c(df, Y, tf, G) -> dict:
    names = TG.target_names()
    out = {}
    for gname, g in G.items():
        res = []
        for h in C.H_HOURS:
            for k in (0.5, 1.0, 2.0, 3.0):
                cu = names.index(f"{k:g}_up_{h}")
                cd = names.index(f"{k:g}_dn_{h}")
                y = np.concatenate([Y[:, cu], Y[:, cd]])
                gg = np.concatenate([g, g])
                ok = np.isfinite(y) & (gg >= 0)
                y, gg = y[ok], gg[ok]
                pT = float(A.p_touch_t(k, tf[h]["nu"], tf[h]["c"]))
                rbar = y.mean()
                lv, inv = np.unique(gg, return_inverse=True)
                n_g = np.bincount(inv)
                r_g = np.bincount(inv, weights=y) / n_g
                resol = float((n_g * (r_g - rbar) ** 2).sum() / len(y))
                unc = float(rbar * (1 - rbar))
                ll_const = float(C.logloss(np.full(len(y), rbar), y).mean())
                ll_grp = float(C.logloss(r_g[inv], y).mean())
                res.append({"h": h, "k": k, "levels": lv.tolist(), "n": n_g.tolist(), "rate": r_g.tolist(),
                            "ratio_T": (r_g / pT).tolist(), "brier_resolution_share": resol / unc if unc > 0 else 0.0,
                            "ll_gain_pct": 100 * (ll_const - ll_grp) / ll_const})
        out[gname] = res
    return out


def section_d(df, U, D, sig, tf) -> dict:
    """Touch of fixed levels (k sig_24 and k sig_1) by each grid time, pooled sides."""
    vprof = TG.baseline_var_profile(df)  # sig_1^2 units, columns GRID_H
    s1 = sig[1]
    out = []
    for base_h, ks in ((24, (1.0, 2.0)), (1, (1.0, 2.0))):
        for k in ks:
            d = k * sig[base_h]
            row = {"level": f"{k:g} x sig_{base_h}", "t": list(C.GRID_H), "rate": [], "bm_sqrt_t": [], "bm_profile": [],
                   "t_profile": []}
            for gi, tj in enumerate(C.GRID_H):
                up = U[:, tj - 1] >= d
                dn = D[:, tj - 1] <= -d
                ok = np.isfinite(U[:, tj - 1]) & np.isfinite(D[:, tj - 1])
                row["rate"].append(float(np.concatenate([up[ok], dn[ok]]).mean()))
                # uniform variance from the base window: V(t) = sig_base^2 * t / base_h
                row["bm_sqrt_t"].append(float(A.p_touch_bm(k / np.sqrt(tj / base_h))))
                x = (d / s1) / np.sqrt(vprof[:, gi])
                row["bm_profile"].append(float(np.mean(A.p_touch_bm(x[ok]))))
                hh = 1 if tj <= 1 else (4 if tj <= 4 else 24)
                row["t_profile"].append(float(np.mean(A.p_touch_t(x[ok], tf[hh]["nu"], tf[hh]["c"]))))
            out.append(row)
    return {"rows": out}


def section_e(df, U, D, sig, tf) -> dict:
    ts = df["ts"].to_numpy()
    rows = []
    for h in C.H_HOURS:
        for k in C.K:
            oc, fu, fd = TG.pair_outcome(U, D, sig[h], k, h)
            known = oc >= 0
            ex = known & (oc > 0)
            pe_N = float(1 - A.p_noexit_bm(k))
            pe_T = float(1 - A.p_noexit_t(k, tf[h]["nu"], tf[h]["c"], m=200))
            unamb = known & ((oc == 1) | (oc == 2))
            upf = (oc[unamb] == 1).astype(float)
            dd = C.daily_mean(np.where(unamb, (oc == 1).astype(float) - 0.5, np.nan), ts)
            rows.append({"h": h, "k": k, "n": int(known.sum()), "exit_rate": float(ex[known].mean()), "exit_N": pe_N,
                         "exit_T": pe_T, "ambiguous_share_of_exits": float((oc[ex] == 3).mean()) if ex.any() else 0.0,
                         "upfirst_share_unamb": float(upf.mean()) if len(upf) else float("nan"),
                         "upfirst_minus_half_t": C.nw_mean(dd)["t"]})
    return {"rows": rows}


def section_f(tf) -> dict:
    """Fine tier: agreement, 15-min windows, ordering inside ambiguous hours, OHLC convention."""
    files = sorted(C.sub("labels_fine").glob("*.parquet"))
    out = {"sources": {}}
    for f in files:
        src, sym = f.stem.split("_", 1)
        fd = pl.read_parquet(f)
        j = int(fd["sym"][0])
        hp = C.sub("labels_h") / f"{sym}.parquet"
        if not hp.is_file():
            continue
        hd = pl.read_parquet(hp).filter(pl.col("sym") == j).join(fd, on=["ts", "sym"], how="inner")
        if not hd.height:
            continue
        sig = TG.sig_cols(hd)
        U, D = TG.paths(hd)
        rec = {"n_origins": int(fd.height), "step_min": int(fd["step_min"][0]), "agree": {}, "touch15": {}, "order": {}}
        # agreement of touch labels at 1/4/24 h (should be ~1: 1h highs are the max of sub-bar highs)
        for h, hm in ((1, 60), (4, 240), (24, 1440)):
            agr = []
            for k in C.K:
                tu = hd[f"tu_{k:g}_{hm}"].to_numpy()
                kn = hd[f"known_{k:g}_{hm}"].to_numpy()
                hu = U[:, h - 1] >= k * sig[h]
                ok = kn & np.isfinite(U[:, h - 1])
                agr.append(float((np.isfinite(tu[ok]) == hu[ok]).mean()) if ok.any() else float("nan"))
            rec["agree"][str(h)] = agr
        # 15-minute windows (pooled sides) vs N and T (1h t fit)
        for k in C.K:
            kn = hd[f"known_{k:g}_15"].to_numpy()
            if not kn.any():
                continue
            y = np.concatenate([np.isfinite(hd[f"tu_{k:g}_15"].to_numpy()[kn]), np.isfinite(hd[f"td_{k:g}_15"].to_numpy()[kn])])
            rec["touch15"][f"{k:g}"] = {"rate": float(y.mean()), "p_N": float(A.p_touch_bm(k)),
                                        "p_T_1hfit": float(A.p_touch_t(k, tf[1]["nu"], tf[1]["c"])), "n": int(kn.sum())}
        # ordering: hourly-ambiguous pairs resolved at the sub-bar
        upb = hd["upbars"].to_numpy()
        for h, hm in ((1, 60), (4, 240), (24, 1440)):
            for k in (1.0, 2.0):
                oc, fu, fdn = TG.pair_outcome(U, D, sig[h], k, h)
                amb = oc == 3
                tu = hd[f"tu_{k:g}_{hm}"].to_numpy()
                td = hd[f"td_{k:g}_{hm}"].to_numpy()
                fa = hd[f"amb_{k:g}_{hm}"].to_numpy()
                res = amb & np.isfinite(tu) & np.isfinite(td) & ~fa
                fine_up = tu < td
                conv = TG.ohlc_order(upb, fu) == 1
                rec["order"][f"{k:g}_{h}"] = {
                    "hourly_ambiguous_share_of_exits": float(amb.sum() / max(((oc > 0) & (oc <= 3)).sum(), 1)),
                    "n_ambiguous": int(amb.sum()), "resolved_at_subbar": int(res.sum()),
                    "fine_upfirst_share": float(fine_up[res].mean()) if res.any() else float("nan"),
                    "ohlc_convention_accuracy": float((conv[res] == fine_up[res]).mean()) if res.any() else float("nan")}
        out["sources"][f.stem] = rec
    return out


def section_g(tf) -> dict:
    ks = list(C.K)
    res = {}
    for h in (1, 24):
        nu, c = tf[h]["nu"], tf[h]["c"]
        mix = A.mc_touch(ks, nu, c, mode="mixture", n_paths=100_000, n_steps=96, seed=1)
        iid = A.mc_touch(ks, nu, c, mode="iid", n_paths=100_000, n_steps=96, seed=2)
        res[str(h)] = {"analytic_T": [float(A.p_touch_t(k, nu, c)) for k in ks],
                       "analytic_N_same_variance": [float(A.p_touch_bm(k / (c * np.sqrt(nu / (nu - 2))))) for k in ks],
                       "mc_mixture": mix["touch_up"], "mc_iid_t_steps": iid["touch_up"],
                       "exit_T": [float(1 - A.p_noexit_t(k, nu, c, m=200)) for k in ks], "mc_mixture_exit": mix["exit"],
                       "mc_mixture_upfirst": mix["upfirst_given_exit"]}
    return res


def section_h() -> dict:
    fs = sorted(C.sub("levels_h").glob("*.parquet"))
    from ai_trader.research.fpt.levels import TYPES

    cols = [f"{t}_d" for t in TYPES]
    L = pl.concat([pl.read_parquet(f, columns=cols) for f in fs])
    out = {}
    for t in TYPES:
        d = L[f"{t}_d"].to_numpy()
        ok = np.isfinite(d)
        a = np.abs(d[ok])
        out[t] = {"available": float(ok.mean()), "median_abs_d_sig1": float(np.median(a)),
                  "q10_q90": [float(np.quantile(a, 0.1)), float(np.quantile(a, 0.9))],
                  "share_within_3sig1": float((a <= 3).mean())}
    out["rows"] = int(L.height)
    return out


def run() -> None:
    t0 = time.time()
    df = load_hourly()
    df = df.sort(["ts", "sym"])
    sig = TG.sig_cols(df)
    U, D = TG.paths(df)
    df = df.drop([f"U{i}" for i in range(1, 25)] + [f"D{i}" for i in range(1, 25)])  # memory: paths live in U, D
    Y = TG.touch_matrix(df, U, D, sig)
    F = _features(df)
    G = groupings(df, F)
    res = {"created": C.utc_now(), "segment": "llm_in_sample", "n_rows": int(df.height),
           "n_days": int(len(np.unique(df["ts"].to_numpy() // C.DAY))), "symbols": int(df["sym"].n_unique())}
    ab, tf = section_ab(df, Y, sig)
    res["A_B"] = ab
    print("A/B done", round(time.time() - t0), flush=True)
    res["C"] = section_c(df, Y, tf, G)
    print("C done", round(time.time() - t0), flush=True)
    res["D"] = section_d(df, U, D, sig, tf)
    res["E"] = section_e(df, U, D, sig, tf)
    print("D/E done", round(time.time() - t0), flush=True)
    del U, D, Y
    res["F"] = section_f(tf)
    print("F done", round(time.time() - t0), flush=True)
    res["G"] = section_g(tf)
    res["H"] = section_h()
    res["seconds"] = round(time.time() - t0, 1)
    out = C.sub("out")
    C.write_json(out / "stage0_calibration.json", res)
    pl.DataFrame(ab["table"]).write_parquet(out / "stage0_touch_table.parquet")
    print("written", out / "stage0_calibration.json", res["seconds"], flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        run()
