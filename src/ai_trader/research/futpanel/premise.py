"""D-FUTPANEL-P: FUTPANEL premise step (charter v3 PS-1 / RB-1), run and committed before the registration. Reproductions,
counts, mechanics, synthetic metric checks and pilot powers only: no statistic on any FUTPANEL target (no ratio forecast,
reversion speed, bias, range-forecast loss or spread-book P&L).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name futpanel --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.futpanel.premise

Checks (premise.json, all_pass):
  a. RB-1: (1) D-FUTRV-LIST's counts per spread (first common session, IS / HO overlap, one- and both-leg roll days)
     rebuilt exactly from futpanel.data's legs; (2) D-FUT-OHLC's drop rule and 18-market drop list rebuilt exactly;
     (3) fastv11 Pre.sigma equal to an independent engine.instrument_signals recomputation (daily_vol_abs x mult x sqrt(252)
     x FX) on every market's own bars; (4) SIGAUD's recorded TRT-SIGBIAS partials re-read (comparator only).
  b. Counts: spreads and origins per segment (training-length only), HL pairs per window (sessions only), SIGBIAS origins
     per window, vol markets and sessions.
  c. Forward feed: spread inputs and the V11 sigma rebuilt from data/research/trendsr/forward/raw equal the frozen cache's
     on the frozen dates; YM's presence; last forward bar.
  d. Metric sanity on synthetic data.
  e. Pilot powers (synthetic; OSA-FUTVOL-RANGE from IS blocks of the comparator contrast CC-HAR vs V11, disclosed).
  f. Runtime and peak RSS (< 1,000 MB).
  g. later.PINS equal to the pins computed now (frozen code).
  h. Bad prints: |r| > 0.3 days listed; none above 0.5 on or after TRAIN0 (every fit starts at TRAIN0 = 2002-03-01).
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import common as C
from . import data as DA
from . import rv as RV
from . import traits as TR
from . import vol as VO


FEED_EQ_END = "2026-11-30"


def _rss_mb() -> float:
    try:
        import psutil

        mi = psutil.Process().memory_info()
        return float(getattr(mi, "peak_wset", mi.rss)) / 1e6
    except Exception:  # noqa: BLE001
        return float("nan")


# ============================================================================ a. reproductions
def check_a(SP: dict, fr: dict, pre, frames: dict, meta: dict) -> dict:
    out = {}
    ref = json.loads((C.ROOT / "data" / "research" / "ideation13" / "D-FUTRV-LIST.json").read_text(encoding="utf-8"))
    IS0, IS1, CUT = pd.Timestamp(C.IS0), pd.Timestamp(C.IS1), pd.Timestamp(C.HO0)
    rows, bad = {}, []
    for r in ref["spreads"]:
        sid = r["id"]
        S = SP[sid]
        legs = DA.legs_of(sid)
        idx = S.index
        nroll = sum(fr[lg]["roll"].reindex(idx).fillna(False).astype(int) for lg in legs)
        isx, hox = (idx >= IS0) & (idx <= IS1), idx >= CUT
        mine = {"legs": legs, "first_common": str(idx.min().date()), "overlap_sessions": len(idx), "overlap_IS": int(isx.sum()), "overlap_HO": int(hox.sum()),
                "one_leg_roll_days_IS": int(((nroll == 1) & isx).sum()), "both_leg_roll_days_IS": int(((nroll >= 2) & isx).sum())}
        same = all(mine[k] == r[k] for k in mine)
        rows[sid] = mine | {"equal": same}
        if not same:
            bad.append(sid)
    out["futrv_list"] = {"spreads": rows, "mismatch": bad, "ids_equal": [r["id"] for r in ref["spreads"]] == DA.SIDS, "pass": not bad and [r["id"] for r in ref["spreads"]] == DA.SIDS}
    oref = json.loads((C.ROOT / "data" / "research" / "ideation13" / "D-FUT-OHLC.json").read_text(encoding="utf-8"))
    mm, maxd = [], 0.0
    drop = []
    for c, v in oref["markets"].items():
        m = DA.ohlc_rule(c)
        d = max(abs((m["inconsistent_IS"] or 0) - (v["IS"]["inconsistent"] or 0)), abs(m["degenerate_IS"] - v["degenerate_IS"]))
        maxd = max(maxd, d)
        if m["drop"] != v["drop"] or m["sessions_IS"] != v["IS"]["sessions"]:
            mm.append(c)
        if m["drop"]:
            drop.append(c)
    kept = sorted(c for c in oref["markets"] if c not in drop)
    out["fut_ohlc"] = {"dropped": sorted(drop), "kept": kept, "n_kept": len(kept), "max_abs_diff": maxd, "mismatch": mm,
                       "pass": bool(not mm and sorted(drop) == sorted(oref["dropped"]) and maxd < 1e-12)}
    from ai_trader.research.trendsr import engine as E

    cfg = E.Cfg(sleeves=("trend",))
    worst = 0.0
    nchk = 0
    for k, n in enumerate(pre.names):
        b = np.flatnonzero(pre.has_bar[:, k])
        va = E.instrument_signals(frames[n], cfg)["daily_vol_abs"].to_numpy(float)
        ind = va * meta[n]["mult"] * np.sqrt(cfg.ppy) * pre.fx[b, k]
        got = pre.sigma[b, k]
        ok = np.isfinite(ind) & np.isfinite(got)
        if (np.isfinite(ind) != np.isfinite(got)).any():
            worst = np.inf
        if ok.any():
            worst = max(worst, float(np.max(np.abs(ind[ok] - got[ok]) / np.maximum(np.abs(got[ok]), 1e-300))))
            nchk += int(ok.sum())
    out["v11_sigma"] = {"markets": len(pre.names), "values_checked": nchk, "max_rel_diff": worst, "pass": bool(worst < 1e-12 and len(pre.names) == 46)}
    p = C.ROOT / "data" / "research" / "sigaud" / "res_sigbias.json"
    sg = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    seg = sg.get("segments", {})
    got = {s: (seg.get(s, {}).get("primary", {}) or {}).get("rho") for s in ("IS", "HO")}
    out["sigaud_reread"] = {"partial": got, "expected": {"IS": 0.343, "HO": 0.512},
                            "pass": bool(all(v is not None for v in got.values()) and abs(got["IS"] - 0.343) < 0.0005 and abs(got["HO"] - 0.512) < 0.0005)}
    out["pass"] = bool(all(out[k]["pass"] for k in ("futrv_list", "fut_ohlc", "v11_sigma", "sigaud_reread")))
    return out


# ============================================================================ b. counts (no outcome)
def hl_counts(LI: dict, pairs: list, windows: dict) -> dict:
    out = {}
    for a, b in pairs:
        idx = LI[a].index.intersection(LI[b].index)
        out[f"{a}|{b}"] = {w: int(((idx >= pd.Timestamp(lo)) & (idx <= pd.Timestamp(hi))).sum()) for w, (lo, hi) in windows.items()}
    return out


def sig_counts(pre, windows: dict) -> dict:
    out = {}
    for k, n in enumerate(pre.names):
        o = TR.sig_origins(pre, k)
        d = o["dates"]
        nn = len(d)
        end = np.full(nn, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
        end[:nn - C.H] = d.values[C.H:]
        ok = np.isfinite(o["F"]) & (o["F"] > 0) & np.isfinite(o["RV"]) & np.isfinite(o["rel"]) & (o["rel"] > 0) & ~np.isnat(end)
        out[n] = {w: int((ok & (d.values >= np.datetime64(lo)) & (end <= np.datetime64(hi))).sum()) for w, (lo, hi) in windows.items()}
    return out


def check_b(SP: dict, fr: dict, pre, frames: dict, meta: dict, ohlc_kept: list) -> dict:
    cal = DA.union_calendar(fr)
    g_is, g_ho, g_l = DA.origin_dates(cal, C.IS0, C.IS1), DA.origin_dates(cal, C.HO0), DA.origin_dates(cal, C.LATER[0], C.LATER[1])
    sp = {}
    for sid, S in SP.items():
        x = S["x_raw"].to_numpy(float)
        y = DA.target(S, C.H)
        cs = RV._cums(x, y, RV.pairs_ok(S, x, y))
        p1 = RV.origin_positions(S, g_is, C.IS1)
        p2 = RV.origin_positions(S, g_ho, C.DATA_END)
        trained = lambda p: [i for i in p if i - C.H >= 0 and cs["n"][i - C.H] >= C.MIN_TRAIN]  # noqa: E731
        gi = DA.origin_dates(cal, C.IS0, C.IS1)
        pos_all = np.unique(np.searchsorted(S.index.values, gi.values, side="right") - 1)
        roll_excl = int(sum(1 for i in pos_all if 0 <= i < len(S) and S["roll"].iloc[i]))
        sp[sid] = {"sessions": len(S), "origins_IS_grid": len(p1), "origins_IS_trained": len(trained(p1)), "origins_HO": len(trained(p2)),
                   "excluded_roll_IS": roll_excl, "beta": "trailing" if sid in ("ZT_ZN", "ZN_ZB") else "fixed"}
    rv_units = [s for s in DA.SIDS if sp[s]["origins_IS_trained"] >= C.MIN_ORIG_IS]
    cls = {n: meta[n]["cls"] for n in frames}
    pairs = TR.within_class_pairs(list(frames), cls)
    LI = TR.log_indices(frames)
    hc = hl_counts(LI, pairs, {"H1": C.H1, "H2": C.H2, "HOa": C.HO_H1, "HOb": C.HO_H2})
    hl_is = [p for p, v in hc.items() if v["H1"] >= C.MIN_SESS_HALF and v["H2"] >= C.MIN_SESS_HALF]
    hl_ho = [p for p, v in hc.items() if v["HOa"] >= C.MIN_SESS_HO_HALF and v["HOb"] >= C.MIN_SESS_HO_HALF]
    by_class = pd.Series([cls[p[0]] for p in pairs]).value_counts().to_dict()
    sc = sig_counts(pre, {"H1": C.H1, "H2": C.H2, "HOa": C.HO_H1, "HOb": C.HO_H2})
    sig_is = sorted(n for n, v in sc.items() if v["H1"] >= C.MIN_ORIG_SIG_HALF and v["H2"] >= C.MIN_ORIG_SIG_HALF)
    sig_ho = sorted(n for n, v in sc.items() if v["HOa"] >= C.MIN_ORIG_SIG_HO and v["HOb"] >= C.MIN_ORIG_SIG_HO)
    groups = {n: C.GROUP.get(str(c), str(c)) for n, c in zip(pre.names, pre.cls, strict=True)}
    vol = {}
    for c in ohlc_kept:
        F = DA.ohlc_frame(c)
        m_is = (F.index >= pd.Timestamp(C.IS0)) & (F.index <= pd.Timestamp(C.IS1))
        m_ho = F.index >= pd.Timestamp(C.HO0)
        vol[c] = {"sessions_IS": int(m_is.sum()), "sessions_HO": int(m_ho.sum()), "first": str(F.index.min().date()),
                  "bad_bar_share_IS": float(F["bad"][m_is].mean()), "roll_days_IS": int(F["roll"][m_is].sum())}
    res = {"spreads": sp, "rv_units": rv_units, "n_rv_units": len(rv_units), "origins_IS_total": int(sum(sp[s]["origins_IS_trained"] for s in rv_units)),
           "origins_HO_total": int(sum(sp[s]["origins_HO"] for s in rv_units)), "later_grid_dates": int(len(g_l)),
           "n_pairs_all": len(pairs), "pairs_by_class": by_class, "hl_units_IS": len(hl_is), "hl_units_HO": len(hl_ho),
           "hl_markets_IS": len({x for p in hl_is for x in p.split("|")}), "hl_median_sessions": {w: float(np.median([hc[p][w] for p in (hl_is if w in ("H1", "H2") else hl_ho)])) for w in ("H1", "H2", "HOa", "HOb")},
           "sig_units_IS": sig_is, "n_sig_units_IS": len(sig_is), "sig_units_HO": sig_ho, "n_sig_units_HO": len(sig_ho),
           "sig_groups_IS": pd.Series([groups[n] for n in sig_is]).value_counts().to_dict(), "sig_counts": sc,
           "sig_median_origins": {w: float(np.median([sc[n][w] for n in (sig_is if w in ("H1", "H2") else sig_ho)])) for w in ("H1", "H2", "HOa", "HOb")},
           "vol_markets": ohlc_kept, "n_vol_markets": len(ohlc_kept), "vol": vol}
    res["pass"] = bool(len(rv_units) >= C.MIN_SPREADS and len(hl_is) >= C.MIN_UNITS and len(sig_is) >= C.MIN_UNITS and len(ohlc_kept) >= C.MIN_UNITS)
    return res


# ============================================================================ c. forward feed
def check_c(SP: dict, pre) -> dict:
    from ai_trader.research.trendsr import forward as FW

    SPw, frw = DA.spreads("forward")
    end = pd.Timestamp(FEED_EQ_END)
    diffs = {}
    for sid, S in SP.items():
        W = SPw[sid].reindex(S.index)
        m = S.index <= end
        d = {}
        for col in ("LA", "LB", "x_raw", "beta"):
            a, b = S.loc[m, col].to_numpy(float), W.loc[m, col].to_numpy(float)
            # LA / LB are cumulative from the first session: compare their daily changes (levels shift with any later revision)
            if col in ("LA", "LB"):
                a, b = np.diff(a), np.diff(b)
            ok = np.isfinite(a) | np.isfinite(b)
            d[col] = float(np.nanmax(np.abs(a[ok] - b[ok]))) if ok.any() else 0.0
        d["roll_mismatch"] = int((S.loc[m, "roll"].to_numpy(bool) != W.loc[m, "roll"].fillna(False).to_numpy(bool)).sum())
        late = (S.index > end) & (S.index <= pd.Timestamp(C.DATA_END))
        d["late_roll_mismatch_dates"] = [str(x.date()) for x in S.index[late][S.loc[late, "roll"].to_numpy(bool) != W.loc[late, "roll"].fillna(False).to_numpy(bool)]]
        d["late_x_raw_max_abs_diff"] = float(np.nanmax(np.abs(S.loc[late, "x_raw"].to_numpy(float) - W.loc[late, "x_raw"].to_numpy(float)))) if late.any() else 0.0
        d["forward_last"] = str(SPw[sid].index.max().date())
        diffs[sid] = d
    prew, _fw, _mw = DA.v11_pre("forward")
    T = min(len(pre.dates), int(np.searchsorted(prew.dates.values, np.datetime64(FEED_EQ_END), side="right")))
    k = [list(prew.names).index(n) for n in pre.names]
    a = pre.sigma[:T]
    b = prew.sigma[:T][:, k]
    same_dates = bool((pre.dates[:T] == prew.dates[:T]).all())
    ok = np.isfinite(a) | np.isfinite(b)
    sdiff = float(np.nanmax(np.abs(a[ok] - b[ok]) / np.maximum(np.abs(a[ok]), 1e-300))) if same_dates else None
    ym_fwd = (FW.FRAW / "YM_F.parquet").exists()
    worst = max(max(v[c] for c in ("LA", "LB", "x_raw", "beta")) for v in diffs.values())
    rollmm = sum(v["roll_mismatch"] for v in diffs.values())
    res = {"spread_diffs": diffs, "max_abs_diff_frozen_dates": worst, "roll_mismatch_total": rollmm, "v11_sigma_same_dates": same_dates,
           "v11_sigma_max_rel_diff_frozen_dates": sdiff, "ym_in_forward_raw": ym_fwd, "forward_last_bar_v11": str(prew.dates.max().date()),
           "equality_through": FEED_EQ_END,
           "note": "equality is required through 2026-11-30: the frozen cache's last bar (2026-12-22) is a partial session that the forward cache "
                   "revised, and roll windows still open at the frozen end (December) are re-decided once later sessions exist; those late "
                   "differences are listed per spread (they touch only HO windows ending in late December). ES_YM has no forward feed (YM is not "
                   "in the producer's list): it has no 2027 origins in OSA-FUTRV-AR-L unless the feed adds YM"}
    res["pass"] = bool(worst < 1e-9 and rollmm == 0 and same_dates and sdiff is not None and sdiff < 1e-9)
    del prew, SPw, frw
    return res


# ============================================================================ d. metric sanity (synthetic)
def synth_spread(n: int, kappa: float, rng, start: str = "2000-09-01", sd: float = 0.01) -> pd.DataFrame:
    e = rng.normal(0, sd, n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = (1 - kappa) * x[t - 1] + e[t]
    idx = pd.bdate_range(start, periods=n)
    return pd.DataFrame({"LA": x, "LB": np.zeros(n), "beta": np.ones(n), "x_raw": x, "x_adj": x, "dS": np.r_[0.0, np.diff(x)], "roll": np.zeros(n, bool)}, index=idx)


def check_d() -> dict:
    rng = np.random.default_rng(7)
    S_fast = synth_spread(4000, 0.05, rng)
    S_rw = synth_spread(4000, 0.0, rng)
    g = S_fast.index[1000::20]
    r_fast = RV.primary_rows("A", S_fast, g, str(S_fast.index[-1].date()))
    r_rw = RV.primary_rows("B", S_rw, g, str(S_rw.index[-1].date()))
    t_fast = RV.cw_pool(r_fast, reps=200)
    t_rw = RV.cw_pool(r_rw, reps=200)
    f = np.array([0.5, 1.0, 2.0])
    q_same = VO.qlike(f, f)
    q_off = VO.qlike(f, 2 * f)
    hl_rw = TR.hl_window(pd.Series(np.cumsum(rng.normal(0, 0.01, 3000)), index=pd.bdate_range("2005-01-03", periods=3000)),
                         pd.Series(np.zeros(3000), index=pd.bdate_range("2005-01-03", periods=3000)), "2005-01-01", "2020-12-31")
    S2 = synth_spread(3000, 0.03, rng, start="2005-01-03")
    hl_ar = TR.hl_window(S2["LA"], S2["LB"], "2005-01-01", "2020-12-31")
    u = [f"M{i}|M{j}" for i in range(8) for j in range(i + 1, 8)]
    k1 = rng.normal(size=len(u))
    X = rng.normal(size=(len(u), 2))
    same = TR.pair_test(k1, k1.copy(), X, X.copy(), u, reps=200)
    few = TR.pair_test(k1[:10], k1[:10], X[:10], X[:10], u[:10], reps=50)
    # sigma bias on a perfect-scale forecast: b_level ~ 0
    o = {"dates": pd.bdate_range("2010-01-04", periods=800), "F": np.full(800, 20.0), "RV": rng.chisquare(20, 800), "rel": np.full(800, 0.01)}
    sw = TR.sig_window(o, "2010-01-01", "2014-12-31")
    # MON on a synthetic mean-reverting spread with two legs priced around 100
    S3 = synth_spread(3000, 0.02, rng, start="2003-01-01", sd=0.01)
    pa = 100 * np.exp(S3["LA"])
    fr3 = {"AAA": pd.DataFrame({"close": pa, "adj": pa, "rollcost": False}, index=S3.index),
           "BBB": pd.DataFrame({"close": 100.0, "adj": 100.0, "rollcost": False}, index=S3.index)}
    import ai_trader.research.futpanel.data as DD

    DD.SPREADS.append(("SYN", "synthetic", ("AAA", 1.0), "BBB", "fixed"))
    try:
        uni = {"AAA": (None, "X", "F", "USD", 10, 0.01, "", 0), "BBB": (None, "X", "F", "USD", 10, 0.01, "", 0)}
        m = RV.mon_spread("SYN", S3, fr3, uni, start="2005-01-03")
    finally:
        DD.SPREADS.pop()
    checks = {"ar_fast_passes": bool(t_fast["verdict_pass"]), "rw_finite": bool(np.isfinite(t_rw["mean_f_pooled"])),
              "qlike_zero_at_truth": bool(np.allclose(q_same, 0)), "qlike_positive_off": bool((q_off > 0).all()),
              "kappa_rw_near_0": bool(abs(hl_rw["kappa"]) < 0.01), "kappa_ar_near_true": bool(abs(hl_ar["kappa"] - 0.0305) < 0.01),
              "pair_identical_supports": TR.hl_is_rule(same)["verdict"] == "supports", "pair_few_inconclusive": TR.hl_is_rule(few)["verdict"] == "inconclusive",
              "sig_level_near_0": bool(abs(sw["b_level"]) < 0.05), "mon_trades_and_costs": bool((m["pos"] != 0).any() and m["cost"].sum() > 0),
              "mon_no_position_before_start": bool((m["pos"].loc[:"2005-01-03"] == 0).all())}
    return {"checks": checks, "rw_mean_f": t_rw["mean_f_pooled"], "pass": bool(all(checks.values()))}


# ============================================================================ e. pilot powers (synthetic; vol from the comparator contrast)
def power_rv(hls=(120, 250, 500), reps: int = 40) -> dict:
    rng = np.random.default_rng(11)
    end_ho = pd.Timestamp(C.DATA_END)
    out = []
    for hl in hls:
        kap = np.log(2) / hl
        res = {"IS": 0, "HO": 0, "later": 0}
        for _ in range(reps):
            ris, rho, rl = [], [], []
            for j in range(19):
                S = synth_spread(7200, kap, rng)
                idx = S.index
                cal = idx
                ris.append(RV.primary_rows(f"S{j}", S, DA.origin_dates(cal, C.IS0, C.IS1), C.IS1))
                rho.append(RV.primary_rows(f"S{j}", S, DA.origin_dates(cal, C.HO0), str(end_ho.date())))
                rl.append(RV.primary_rows(f"S{j}", S, DA.origin_dates(cal, C.LATER[0], C.LATER[1]), C.LATER[1]))
            for key, rr in (("IS", ris), ("HO", rho), ("later", rl)):
                t = RV.cw_pool(pd.concat(rr, ignore_index=True), reps=150, seed=int(rng.integers(1e9)))
                res[key] += int(t["verdict_pass"])
        out.append({"half_life_days": hl, **{k: v / reps for k, v in res.items()}})
    return {"assumption": "19 independent AR(1) log ratios (sd 1 % per day), the real origin grids; cross-spread correlation ignored (optimistic)", "grid": out, "reps": reps}


def power_hl(n_pairs: int, n_sess: dict, reps: int = 40) -> dict:
    from ai_trader.research.trendhs import common as TH

    rng = np.random.default_rng(12)
    out = []
    for tau in (0.5, 1.0):
        for phi in (1.0, 0.5):
            hit = {"IS": 0, "HO": 0, "later": 0}
            for _ in range(reps):
                c = rng.normal(0, tau * np.sqrt(phi), n_pairs)
                mu = np.log(np.log(2) / 250)
                est = {}
                for w, n in (("H1", n_sess["H1"]), ("H2", n_sess["H2"]), ("HOa", n_sess["HOa"]), ("HOb", n_sess["HOb"]), ("ISF", n_sess["H1"] + n_sess["H2"]),
                             ("L", 250)):
                    kap = np.exp(mu + c + rng.normal(0, tau * np.sqrt(1 - phi), n_pairs))
                    kap = np.minimum(kap, 0.5)
                    x = np.zeros(n_pairs)
                    xs = np.empty((int(n), n_pairs))
                    for t in range(int(n)):
                        x = (1 - kap) * x + rng.normal(0, 1, n_pairs)
                        xs[t] = x
                    dx, xl = np.diff(xs, axis=0), xs[:-1]
                    xm = xl - xl.mean(0)
                    phi_h = (xm * (dx - dx.mean(0))).sum(0) / (xm * xm).sum(0)
                    est[w] = -np.log(np.clip(1 + phi_h, 1e-6, None))
                r = TH.spearman(est["H1"], est["H2"])
                f = TH.fisher(r, n_pairs, 2)
                hit["IS"] += int(r >= C.PART_BAR and f["lb90"] is not None and f["lb90"] > C.LB_BAR)
                for key, (a, b) in (("HO", ("HOa", "HOb")), ("later", ("ISF", "L"))):
                    r2 = TH.spearman(est[a], est[b])
                    f2 = TH.fisher(r2, n_pairs, 2)
                    hit[key] += int(r2 > 0 and f2["p_pos"] is not None and f2["p_pos"] < C.LEVEL)
            out.append({"tau_log_kappa": tau, "phi": phi, **{k: v / reps for k, v in hit.items()}})
    return {"assumption": "independent pairs (shared legs ignored: optimistic), log-kappa cross-sectional sd tau around a 250-day half-life, share phi "
                          "persistent; Fisher bounds at n pairs stand in for the market-block bootstrap; controls ignored; later = IS full period vs 250 "
                          "sessions of 2027", "grid": out, "reps": reps}


def power_sig(n_units: int, n_orig: dict, reps: int = 2000) -> dict:
    from ai_trader.research.trendhs import common as TH

    rng = np.random.default_rng(13)
    out = []
    sd_ln = 0.6
    for tau in (0.05, 0.10, 0.20):
        for phi in (1.0, 0.5):
            hit = {"IS": 0, "HO": 0, "later": 0, "joint": 0}
            for _ in range(reps):
                c = rng.normal(0, tau * np.sqrt(phi), n_units)
                b = {}
                for w, n in (("H1", n_orig["H1"]), ("H2", n_orig["H2"]), ("HOa", n_orig["HOa"]), ("HOb", n_orig["HOb"]), ("ISF", n_orig["H1"] + n_orig["H2"]),
                             ("L", 230)):
                    se = sd_ln / np.sqrt(max(n / C.H, 1.0))
                    b[w] = c + rng.normal(0, tau * np.sqrt(1 - phi), n_units) + rng.normal(0, se, n_units)
                ok = {}
                for key, (a, bb) in (("IS", ("H1", "H2")), ("HO", ("HOa", "HOb")), ("later", ("ISF", "L"))):
                    r = TH.spearman(b[a], b[bb])
                    f = TH.fisher(r, n_units, 6)
                    ok[key] = bool(r >= C.PART_BAR and f["lb90"] is not None and f["lb90"] > C.LB_BAR)
                    hit[key] += int(ok[key])
                hit["joint"] += int(ok["IS"] and ok["HO"])
            out.append({"tau_b": tau, "phi": phi, **{k: v / reps for k, v in hit.items()}})
    return {"assumption": f"per-market b = persistent part (cross-sectional sd tau, share phi) + noise sd {sd_ln} / sqrt(origins / 20); Fisher lb90 (k 6) "
                          "for the bootstrap bound; controls ignored; later = IS full period vs ~230 origins of 2027", "grid": out, "reps": reps}


def power_vol(codes: list, reps: int = 150) -> dict:
    """HO power of the registered GK-vs-CC rule from 122-session blocks of the IS comparator contrast d0 = QLIKE(V11) -
    QLIKE(CC-HAR) (CC-HAR and V11 only; no range forecast is computed): d_sim = s x (d0 - its market mean) + gain x
    QLIKE(CC); s = 1 (noise of a CC-vs-V11 contrast, conservative) and 0.5."""
    rows = []
    for c in codes:
        rows.append(VO.market_forecasts(c, C.VOL_H, proxies=("CC",)))
    df = VO.segment(pd.concat(rows, ignore_index=True), C.IS0, C.IS1)
    df["d0"] = df["q_V11"] - df["q_CC"]
    df["d0c"] = df["d0"] - df.groupby("code")["d0"].transform("mean")
    dates = np.array(sorted(df["date"].unique()))
    rng = np.random.default_rng(14)
    out = []
    import itertools

    for (L_, nm), s, gain in itertools.product(((122, "HO"), (250, "later")), (1.0, 0.5), (0.02, 0.03, 0.05)):
        hit = 0
        for _ in range(reps):
            i = int(rng.integers(0, len(dates) - L_))
            blk = df[(df["date"] >= dates[i]) & (df["date"] <= dates[i + L_ - 1])].copy()
            qcc = blk["q_CC"].to_numpy()
            blk["q_SIM"] = qcc - (s * blk["d0c"].to_numpy() + gain * qcc)
            t = VO.gain_test(blk, "SIM", "CC", C.VOL_H, reps=200, seed=int(rng.integers(1e9)))
            hit += int(t["pass"])
        out.append({"window": nm, "sessions": L_, "noise_scale": s, "true_gain": gain, "power": hit / reps})
    cc_vs_v11 = float(1 - df["q_CC"].sum() / df["q_V11"].sum())
    return {"assumption": "HO (later) = a random contiguous 122 (250)-session IS block of all markets; GK-vs-CC differential noise taken from the "
                          "CC-HAR vs V11 contrast (scale 1 conservative, 0.5 closer forecasts)", "grid": out, "reps": reps, "markets": len(codes),
            "comparator_contrast_seen_gain_CC_HAR_vs_V11_IS": cc_vs_v11}


def check_e(cnt: dict) -> dict:
    t0 = time.time()
    rvp = power_rv()
    C.log("power rv", rvp["grid"])
    hlp = power_hl(cnt["hl_units_IS"], cnt["hl_median_sessions"])
    C.log("power hl", hlp["grid"])
    sgp = power_sig(cnt["n_sig_units_IS"], cnt["sig_median_origins"])
    C.log("power sig", sgp["grid"])
    vop = power_vol(cnt["vol_markets"])
    C.log("power vol", vop["grid"])
    p3 = next(g["power"] for g in vop["grid"] if g["window"] == "HO" and g["noise_scale"] == 1.0 and g["true_gain"] == 0.03)
    vol_prior = 0.167 if p3 >= 0.5 else 0.10
    return {"rv": rvp, "hl": hlp, "sig": sgp, "vol": vop, "vol_HO_power_at_3pct_conservative": p3, "vol_prior": vol_prior, "seconds": round(time.time() - t0, 1),
            "pass": True}


# ============================================================================ h. bad prints
def check_h() -> dict:
    """Daily roll-cleaned log moves |r| > 0.3 on every TRENDSR F / S market and YM (counts and dates; no target statistic).
    Passes iff no |r| > 0.5 falls on or after TRAIN0 (the two known bad prints, 6J 2001-12-17 and PL 2000-04-25/26, are
    before it)."""
    out, late = {}, []
    with DA.source_ctx("frozen") as D:
        for c, v in D.UNIVERSE.items():
            if not v[0] or v[2] not in "FS":
                continue
            f = D.roll_frame(c, mode="cal")
            if f is None:
                continue
            r = np.log1p(f["r_cc"].astype(float).clip(lower=-0.95)).to_numpy()
            big = np.flatnonzero(np.abs(r) > 0.3)
            if len(big):
                out[c] = [(str(f.index[i].date()), float(r[i])) for i in big]
            late += [(c, str(f.index[i].date()), float(r[i])) for i in np.flatnonzero(np.abs(r) > 0.5) if f.index[i] >= pd.Timestamp(C.TRAIN0)]
    return {"moves_gt_0.3": out, "gt_0.5_on_or_after_TRAIN0": late, "train0": C.TRAIN0, "pass": not late}


# ============================================================================ run
def run() -> dict:
    t0 = time.time()
    res = {"ts": C.iso_now(), "version": C.VERSION}
    SP, fr = DA.spreads("frozen")
    pre, frames, meta = DA.v11_pre("frozen")
    C.log("loaded", round(time.time() - t0, 1))
    res["a"] = check_a(SP, fr, pre, frames, meta)
    C.log("a", res["a"]["pass"], {k: res["a"][k]["pass"] for k in ("futrv_list", "fut_ohlc", "v11_sigma", "sigaud_reread")})
    res["c"] = check_b(SP, fr, pre, frames, meta, res["a"]["fut_ohlc"]["kept"])
    C.log("b(counts)", res["c"]["n_rv_units"], res["c"]["hl_units_IS"], res["c"]["n_sig_units_IS"], res["c"]["n_vol_markets"])
    res["feed"] = check_c(SP, pre)
    C.log("c(feed)", res["feed"]["pass"], res["feed"]["max_abs_diff_frozen_dates"], res["feed"]["v11_sigma_max_rel_diff_frozen_dates"])
    res["d"] = check_d()
    C.log("d", res["d"]["checks"])
    res["h"] = check_h()
    C.log("h", res["h"]["pass"], res["h"]["moves_gt_0.3"])
    res["e"] = check_e(res["c"])
    rss = _rss_mb()
    res["f"] = {"total_s": round(time.time() - t0, 1), "peak_rss_mb": rss, "pass": bool(not np.isfinite(rss) or rss < 1000)}
    from . import later as L

    pins = L.pins()
    res["g"] = {"pins": pins, "embedded_equal": pins == L.PINS, "changed": sorted(k for k in set(pins) | set(L.PINS) if pins.get(k) != L.PINS.get(k))}
    res["g"]["pass"] = bool(res["g"]["embedded_equal"])
    res["checks"] = {"a_reproductions": res["a"]["pass"], "b_counts": res["c"]["pass"], "c_feed": res["feed"]["pass"], "d_sanity": res["d"]["pass"],
                     "e_power": res["e"]["pass"], "f_runtime": res["f"]["pass"], "g_pins": res["g"]["pass"], "h_bad_prints": res["h"]["pass"]}
    res["all_pass"] = bool(all(res["checks"].values()))
    C.save("premise.json", res)
    C.log("checks", res["checks"], "all_pass", res["all_pass"])
    return res


if __name__ == "__main__":
    run()
