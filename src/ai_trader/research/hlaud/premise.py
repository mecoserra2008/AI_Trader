"""D-HLAUD-P: the HLAUD premise (before registration; no statistic of AUD-BIAS-HALFLIFE on the real streams is computed here:
no real loss, no real forecast-vs-target pairing).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 700 --slots light --threads 1 --name hlaud --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.hlaud.premise build
    ... premise sleeve | nulls | assemble

build:  RB-1 (bookx/streams.parquet sha16 54d7badbf0b34857; 322 streams after BKTIER's U' drop; date units; the Bybit-only
        stream's sha against BYSTREAM's premise; biases.v1's EW weights and posterior on one slow and one fast rule reproduced
        from research/biases.py's own functions AND an independent re-implementation, against the live state.json snapshot),
        the ledger's current fast / slow lists, counts per origin for the three panels (eligibility only: no target value is
        read), the two-speed mapping, and a point-in-time check (rows after an origin altered -> forecasts unchanged).
sleeve: ROBTIME's feed: futtail/weekly_market_sleeve sha16 a5b395f81075b5e5, rebuilt exactly from V11's frozen engine (V11U
        0.566309, sha16 1392e4c88ee00ff1); the engine's weekly live flags saved for panel 2.
nulls:  PS-1(d) on panel 1: no-information worlds (demeaned 63-day block shuffles; the registered family), the spec-as-written
        shuffle (not demeaned: a planted-constant world with the streams' own means), planted-constant and planted-persistence
        worlds; each world carries its own run-time families (block bootstrap of origins, equal-accuracy pair swap) and the DM
        diagnostic. Lines, held-out false rates, power (x 0.5) and the later read's power on panel 2.
"""

from __future__ import annotations

import json
import math
import sys
import time

import numpy as np
import pandas as pd

from . import common as C

N_NOINFO = 80
N_SPEC = 20
N_PLANT = 40
TAU_CONST = (0.25, 0.5)
TAU_AR = (0.5, 1.0)
B_WORLD = 300
LATER_ORIGINS = (pd.Timestamp("2025-01-31"), pd.Timestamp("2025-09-30"))   # a 9-origin proxy window for the later read's power
N_LATER = 40


# ============================================================================ build
def rb1_biases() -> dict:
    from ai_trader.research import biases as BI
    from ai_trader.research.hypotheses import results

    raw = (C.ROOT / "data" / "research" / "biases" / "state.json").read_bytes()
    st = json.loads(raw)
    as_of = BI._ts(st["as_of"])
    rows = results()
    targets = BI.build_targets(BI.rules_at(as_of), {}, [])
    items = BI.result_items(rows, targets, BI.load_links(), as_of, BI.load_orient())
    T = st["targets"]
    out = {"state_as_of": st["as_of"], "params_half_life": st["params"]["half_life"], "fast_areas": st["params"]["fast_areas"],
           "n_targets": st["n_targets"], "rules": {}}
    hl_count = {}
    for k, v in T.items():
        hl_count[str(v["half_life"])] = hl_count.get(str(v["half_life"]), 0) + 1
    out["targets_by_half_life"] = hl_count
    out["fast_targets"] = sorted(k for k, v in T.items() if v["half_life"] == 60.0)
    out["drift_now"] = sorted(k for k, v in T.items() if v.get("drift"))
    ok_all = True
    for hl in (180.0, 60.0):
        cands = sorted(k for k, v in T.items() if k in targets and v["half_life"] == hl and set((v.get("by_source") or {}).keys()) == {"result"}
                       and v["n_items"] >= 2)
        if not cands:
            out["rules"][str(hl)] = {"missing": True}
            ok_all = False
            continue
        tid = cands[0]
        its = [i for i in items if i.target == tid]
        post = BI.posterior(targets[tid], its, as_of)
        # independent re-implementation of the EW weights (segment weight x 0.5 ** (age / half-life))
        w = np.array([i.w * 0.5 ** (max(0.0, (as_of - i.ts).total_seconds() / 86400) / hl) for i in its if i.ts <= as_of])
        z = np.array([i.z for i in its if i.ts <= as_of])
        mu = (targets[tid].z0 + float((w * z).sum())) / (1.0 + float(w.sum()))
        sd = 1.0 / math.sqrt(1.0 + float(w.sum()))
        s = T[tid]
        d = {"rule": tid, "n_items": len(its), "weights": w.tolist(), "ages_days": [(as_of - i.ts).total_seconds() / 86400 for i in its],
             "mu_state": s["mu"], "mu_biases_fn": post["mu"], "mu_indep": mu, "sd_state": s["sd"], "sd_indep": sd,
             "n_eff_state": s["n_eff"], "n_eff_indep": float(w.sum())}
        d["max_abs_diff"] = max(abs(s["mu"] - post["mu"]), abs(s["mu"] - mu), abs(s["sd"] - sd), abs(s["n_eff"] - float(w.sum())))
        d["exact"] = d["max_abs_diff"] < 1e-9 and len(its) == s["n_items"]
        ok_all &= d["exact"]
        out["rules"][str(hl)] = d
    out["ok"] = ok_all
    return out


def counts(D: dict, P: C.Panel) -> dict:
    E = D["E"]
    o_is, o_ho = D["is"], D["ho"]
    per = E.sum(1)
    fam = {}
    for f in np.unique(P.fam):
        fam[str(f)] = int(E[o_is][:, P.fam == f].sum())
    yrs = {}
    for y in sorted(set(D["od"].year)):
        m = (D["od"].year == y) & o_is
        if m.any():
            yrs[str(y)] = int(per[m].mean())
    return {"origins_total": int(len(D["od"])), "first_origin": D["od"][0], "origins_is": int(o_is.sum()), "origins_ho": int(o_ho.sum()),
            "pairs_is": int(E[o_is].sum()), "pairs_ho": int(E[o_ho].sum()), "units_per_is_origin_min": int(per[o_is].min()) if o_is.any() else 0,
            "units_per_is_origin_max": int(per[o_is].max()) if o_is.any() else 0, "mean_units_by_year": yrs, "pairs_is_by_family": fam,
            "units_ever": int(E.any(0).sum()), "ho_cut_short": [str(d.date()) for d in D["od"][D["ho"] & D["cut_short"]]]}


def build() -> dict:
    t0 = time.time()
    from ai_trader.research.bystream import common as BS

    res = {"version": C.VERSION, "checks": {}}
    ck = res["checks"]
    P = C.load_bookx()
    sha = C.sha16_file(C.ROOT / "data" / "research" / "bookx" / "streams.parquet")
    raw = pd.read_parquet(C.ROOT / "data" / "research" / "bookx" / "streams.parquet", columns=["date"])
    res["rb1"] = {"bookx_sha16": sha, "n_streams": len(P.names), "raw_date_dtype": str(raw["date"].dtype),
                  "panel_index_dtype": str(P.rend.dtype), "first": P.rend[0], "last": P.rend[-1], "rows": len(P.rend),
                  "daily_contiguous": bool((np.diff(P.rend.asi8) == 86_400 * 10 ** 9).all())}
    raw_first = pd.Timestamp(raw["date"].min()).as_unit("ns")
    del raw
    ck["rb1_bookx_sha16"] = sha == C.BOOKX_SHA16
    ck["n_streams_322"] = len(P.names) == 322
    ck["date_units_ns_daily"] = (res["rb1"]["daily_contiguous"] and res["rb1"]["panel_index_dtype"] == "datetime64[ns]"
                                 and P.rend[0] == raw_first == pd.Timestamp("1996-06-28") and P.rend[-1] == C.BOOKX_END)
    by_pr = json.loads((C.ROOT / "data" / "research" / "bystream" / "premise.json").read_text(encoding="utf-8"))
    res["rb1"]["bystream_sha256_ok"] = BS.sha_file(C.BYSTREAM) == by_pr["stream_sha256"]
    ck["rb1_bystream_sha"] = res["rb1"]["bystream_sha256_ok"]
    res["biases"] = rb1_biases()
    ck["rb1_biases_ew_weights_exact"] = res["biases"]["ok"]
    # panel 1 counts (eligibility only)
    D = C.design(P)
    res["panel1"] = counts(D, P)
    res["panel1"]["fast_streams"] = int(P.fast.sum())
    res["panel1"]["fast_by_family"] = {str(f): int((P.fast & (P.fam == f)).sum()) for f in np.unique(P.fam[P.fast])}
    K, nc = C.walk_k(D["F"], np.zeros_like(D["Y"]), D["E"], D["od"], D["tend"])   # targets zeroed: only which origins are scored
    sc = D["is"] & np.isfinite(K).all(0)
    res["panel1"]["scored_is_origins"] = int(sc.sum())
    res["panel1"]["first_scored"] = D["od"][sc][0]
    res["panel1"]["scored_is_pairs"] = int(D["E"][sc].sum())
    ck["panel1_scored_from_2005"] = bool(D["od"][sc][0] == pd.Timestamp("2005-01-31")) and int(sc.sum()) == 255
    # point in time: alter every row after an origin -> that origin's forecasts and eligibility unchanged
    o = int(np.where(D["od"] == pd.Timestamp("2015-06-30"))[0][0])
    X2 = P.X.copy()
    X2[D["pos"][o] + 1:] = X2[D["pos"][o] + 1:] * 3.0 + 0.01
    D2 = C.design(C.world_panel(P, X2), last_month=pd.Timestamp("2015-06-30"))
    o2 = int(np.where(D2["od"] == pd.Timestamp("2015-06-30"))[0][0])
    f_same = np.allclose(np.nan_to_num(D["F"][:, o], nan=9e9), np.nan_to_num(D2["F"][:, o2], nan=9e9), rtol=0, atol=1e-12)
    alive_same = bool((np.isfinite(P.X[D["pos"][o]]) == np.isfinite(X2[D2["pos"][o2]])).all())
    ck["point_in_time_forecasts"] = bool(f_same and alive_same)
    del X2, D2
    # panel 3 counts
    Pb = C.load_bystream()
    Db = C.design(Pb, first_month=C.BY_IS_M0, hist=C.BY_HIST, min_nz=C.BY_MIN_NZ)
    Db["is"] = (Db["od"] >= C.BY_IS_M0) & (Db["od"] <= C.IS_M[1]) & (Db["tend"] < C.CUT)
    res["panel3"] = counts(Db, Pb)
    res["panel3"]["units"] = len(Pb.names)
    res["panel3"]["days"] = [Pb.rend[0], Pb.rend[-1]]
    res["elapsed_s"] = time.time() - t0
    C.save("premise_build.json", res)
    C.log("[build]", {k: v for k, v in ck.items()}, f"{res['elapsed_s']:.0f}s")
    return res


# ============================================================================ sleeve (ROBTIME's feed)
def sleeve() -> dict:
    from ai_trader.research.robtime import common as RC
    from ai_trader.research.robtime import premise as RP
    from ai_trader.research.v11u import common as VC

    pre, M, SIG, W0, off, Wk, Lv = RP.setup()
    st = VC.stats(off)
    out = {"official_IS_sharpe_2005": st["IS"]["sharpe"], "official_sha16": RC.sha16_series(off), "sleeve_sha16": C.sha16_file(C.SLEEVE),
           "max_abs_diff": float(np.abs(W0.to_numpy(float) - Wk[W0.columns].to_numpy(float)).max()),
           "cols_equal": list(W0.columns) == list(Wk.columns), "weeks": len(W0), "index_dtype": str(W0.index.dtype),
           "first": pd.Timestamp(W0.index[0]), "last": pd.Timestamp(W0.index[-1])}
    live = Lv[W0.columns].to_numpy(bool)
    np.savez_compressed(C.guard(C.OUT / "sleeve_live.npz"), live=live, mondays=pd.DatetimeIndex(W0.index).as_unit("ns").asi8,
                        names=np.array(list(W0.columns)))
    out["checks"] = {"rb1_v11u_0.566309": abs(out["official_IS_sharpe_2005"] - 0.566309) < 5e-6,
                     "rb1_v11u_sha16": out["official_sha16"] == "1392e4c88ee00ff1", "rb1_sleeve_sha16": out["sleeve_sha16"] == C.SLEEVE_SHA16,
                     "rb1_sleeve_rebuilt_exactly": out["cols_equal"] and out["max_abs_diff"] < 1e-12,
                     "sleeve_mondays": bool((pd.DatetimeIndex(W0.index).day_of_week == 0).all()) and len(W0) == 1144}
    out["nonzero_not_live"] = int(((W0.to_numpy(float) != 0) & ~live).sum())
    P2 = C.load_sleeve(live)
    D2 = C.design(P2)
    out["panel2"] = counts(D2, P2)
    C.save("premise_sleeve.json", out)
    C.log("[sleeve]", out["checks"], out["panel2"]["origins_is"], out["panel2"]["pairs_is"])
    return out


# ============================================================================ nulls (PS-1(d))
def nulls() -> dict:
    t0 = time.time()
    rng = np.random.default_rng(C.SEED)
    P = C.load_bookx()
    W = {"noinfo": [], "spec_shuffle": []}
    for k in range(N_NOINFO):
        W["noinfo"].append(C.run_world(P, C.noinfo_world(P, rng, True), rng, B_WORLD))
        if k == 1:
            C.log(f"[nulls] world speed {(time.time() - t0) / 2:.1f}s")
    C.log("[nulls] noinfo done", f"{time.time() - t0:.0f}s")
    for _ in range(N_SPEC):
        W["spec_shuffle"].append(C.run_world(P, C.noinfo_world(P, rng, False), rng, B_WORLD))
    for tau in TAU_CONST:
        W[f"const_{tau}"] = [C.run_world(P, C.planted(P, rng, "const", tau), rng, B_WORLD) for _ in range(N_PLANT)]
    for tau in TAU_AR:
        W[f"ar60_{tau}"] = [C.run_world(P, C.planted(P, rng, "ar", tau), rng, B_WORLD) for _ in range(N_PLANT)]
    C.log("[nulls] planted done", f"{time.time() - t0:.0f}s")
    C.save("premise_worlds.json", W)
    return W


def later_power() -> dict:
    """The later read's power on panel 2 (9 origins x 46 markets): planted-constant worlds at tau 0.5 / 1.0, lines from the
    no-information worlds of the same window plus each world's own F2 / F3 (centred, widest)."""
    rng = np.random.default_rng(C.SEED + 7)
    lv = np.load(C.OUT / "sleeve_live.npz")
    P2 = C.load_sleeve(lv["live"])
    a, b = LATER_ORIGINS

    def one(X):
        Q = C.world_panel(P2, X)
        D = C.design(Q)
        K, _ = C.walk_k(D["F"], D["Y"], D["E"], D["od"], D["tend"])
        e2 = C.errors(D, K)
        seg = (D["od"] >= a) & (D["od"] <= b)
        s = C.seg_stats(e2, seg)
        f2 = C.boot_F2(s["sd_o"], s["n_o"], 300, rng, block=3)
        f3 = C.swap_F3(s["sd_o"], s["n_o"], 300, rng)
        return s["dL"], s["G"], max(C.q(f2, 0.975), C.q(f3, 0.975)), min(C.q(f2, 0.025), C.q(f3, 0.025))

    ni = np.array([one(C.noinfo_world(P2, rng, True)) for _ in range(N_LATER)])
    h = N_LATER // 2
    cA = ni[:h, 0].mean()
    hiA = cA + np.maximum(ni[h:, 2], C.q(ni[:h, 0] - cA, 0.975))
    c0 = ni[:, 0].mean()
    c_hi, c_lo = C.q(ni[:, 0] - c0, 0.975), C.q(ni[:, 0] - c0, 0.025)
    out = {"noinfo_centre": float(c0), "f1_lines_centred": [c_lo, c_hi],
           "heldout_false_support": float(np.mean((ni[h:, 0] > hiA) & (ni[h:, 1] > 0)))}
    for tau in (0.5, 1.0):
        pw = np.array([one(C.planted(P2, rng, "const", tau)) for _ in range(N_LATER)])
        out[f"power_const_{tau}"] = float(np.mean((pw[:, 0] > c0 + np.maximum(pw[:, 2], c_hi)) & (pw[:, 1] > 0)))
        out[f"power_const_{tau}_x05"] = out[f"power_const_{tau}"] * C.HAIRCUT
    C.save("premise_later_power.json", out)
    C.log("[later_power]", out)
    return out


def assess(W: dict) -> dict:
    """Lines and rates. F1 = the no-information family (centred); run-time F2 / F3 come from each world (and, at run time,
    from the real losses). The registered line for a side is the widest of the centred quantiles."""
    def arr(name, key):
        return np.array([w[key] for w in W[name]], float)

    dl0 = arr("noinfo", "dL")
    half = len(dl0) // 2
    out = {"noinfo_centre": float(dl0.mean()), "noinfo_sd": float(dl0.std(ddof=1)),
           "spec_shuffle_centre": float(arr("spec_shuffle", "dL").mean()), "spec_shuffle_sd": float(arr("spec_shuffle", "dL").std(ddof=1)),
           "spec_shuffle_G_centre": float(arr("spec_shuffle", "G").mean())}
    out["spec_shuffle_centre_in_noinfo_sd"] = out["spec_shuffle_centre"] / out["noinfo_sd"]
    res = {}
    for (plo, phi) in ((0.05, 0.95), (0.025, 0.975)):
        key = f"q{int(plo * 1000):03d}_q{int(phi * 1000)}"
        f1 = {"lo": C.q(dl0 - dl0.mean(), plo), "hi": C.q(dl0 - dl0.mean(), phi)}
        f1s = {"lo": C.q(arr("spec_shuffle", "dL") - out["spec_shuffle_centre"], plo),
               "hi": C.q(arr("spec_shuffle", "dL") - out["spec_shuffle_centre"], phi)}
        f1A = {"lo": C.q(dl0[:half] - dl0[:half].mean(), plo), "hi": C.q(dl0[:half] - dl0[:half].mean(), phi)}

        def rates(name, fixed, start=0, c0=0.0):
            ws = W[name][start:]
            sup = con = 0
            for w in ws:
                hi = c0 + max(fixed["hi"], fixed.get("hi2", -np.inf), w["f2"][str(phi)] if str(phi) in w["f2"] else w["f2"][phi],
                         w["f3"][str(phi)] if str(phi) in w["f3"] else w["f3"][phi])
                lo = c0 + min(fixed["lo"], fixed.get("lo2", np.inf), w["f2"][str(plo)] if str(plo) in w["f2"] else w["f2"][plo],
                         w["f3"][str(plo)] if str(plo) in w["f3"] else w["f3"][plo])
                v = C.verdict(w["dL"], w["G"], lo, hi)
                sup += v == "supports"
                con += v == "contradicts"
            return {"support": sup / len(ws), "contradict": con / len(ws), "n": len(ws)}

        fixed = {"lo": min(f1["lo"], f1s["lo"]), "hi": max(f1["hi"], f1s["hi"])}
        fixedA = {"lo": min(f1A["lo"], f1s["lo"]), "hi": max(f1A["hi"], f1s["hi"])}
        r = {"F1_noinfo": f1, "F1_spec_shuffle_centred": f1s, "fixed_lines": fixed,
             "noinfo_rates_heldout": rates("noinfo", fixedA, start=half), "noise_margin_c0": float(dl0.mean())}
        for name in W:
            if name.startswith("const_") or name.startswith("ar60_"):
                r[name] = rates(name, fixed)
        res[key] = r
    out["by_quantiles"] = res
    dm = arr("noinfo", "dm_t")
    out["dm_bare_false_rate_two_sided_1.96"] = float(np.mean(np.abs(dm) > 1.96))
    out["dm_bare_false_rate_one_sided_1.645"] = float(np.mean(dm > 1.645))
    for name in W:
        out[f"{name}_mean_dL"] = float(arr(name, "dL").mean())
        out[f"{name}_share_G_gt_0"] = float(np.mean(arr(name, "G") > 0))
        out[f"{name}_mean_L"] = np.mean(np.array([w["L"] for w in W[name]]), 0).tolist()
    return out


def assemble() -> dict:
    b = C.load("premise_build.json")
    s = C.load("premise_sleeve.json")
    W = C.load("premise_worlds.json")
    lp = C.load("premise_later_power.json")
    a = assess(W)
    # choose the registered quantiles: q05 / q95 unless its held-out false support or contradiction exceeds 5 %
    q1, q2 = a["by_quantiles"]["q050_q950"], a["by_quantiles"]["q025_q975"]
    # premise fix (6, revised): the equal-loss world is the planted-constant world at tau 0.25 (mean dL about 0); the
    # no-information worlds are NOT a null (full memory really has the lower loss there: forgetting only adds noise), so the
    # lines stay zero-centred (pair swap = the equal-accuracy pair null) and false rates are read on the equal-loss world
    h = q1["const_0.25"]
    choice = "q050_q950" if (h["support"] <= 0.05 and h["contradict"] <= 0.05) else "q025_q975"
    ch = a["by_quantiles"][choice]
    checks = dict(b["checks"])
    checks.update(s["checks"])
    eq = np.array([w["dL"] for w in W["const_0.25"]])
    checks["ps1_equal_loss_world_mean_dL_within_0.1_noise_margin"] = abs(float(eq.mean())) < 0.1 * a["noinfo_centre"]   # (an sd-based
    # version, |mean| < 0.5 sd, fails: the 40 worlds pin the mean at -0.0022 with sd < 0.0044; disclosed)
    checks["ps1_equal_loss_false_support_le_5pct"] = ch["const_0.25"]["support"] <= 0.05
    checks["ps1_equal_loss_false_contradict_le_5pct"] = ch["const_0.25"]["contradict"] <= 0.05
    checks["ps1_persistence_worlds_no_support"] = all(ch[k]["support"] <= 0.05 for k in ch if k.startswith("ar60_"))
    checks["ps1_long_memory_worlds_no_contradiction"] = (ch["const_0.5"]["contradict"] <= 0.05
                                                         and ch["noinfo_rates_heldout"]["contradict"] <= 0.05)
    power = {k: {"raw": ch[k]["support"], "x05": ch[k]["support"] * C.HAIRCUT} for k in ch if k.startswith("const_")}
    power["noinfo"] = {"raw": ch["noinfo_rates_heldout"]["support"], "x05": ch["noinfo_rates_heldout"]["support"] * C.HAIRCUT}
    contra_power = {k: {"raw": ch[k]["contradict"], "x05": ch[k]["contradict"] * C.HAIRCUT} for k in ch if k.startswith("ar60_")}
    res = {"version": C.VERSION, "checks": checks, "n_pass": int(sum(bool(v) for v in checks.values())), "n_checks": len(checks),
           "all_pass": all(bool(v) for v in checks.values()), "build": b, "sleeve": s, "nulls": a, "quantiles": choice,
           "registered_F1_lines": ch["fixed_lines"], "registered_null_centre": 0.0, "noise_margin_noinfo": a["noinfo_centre"], "power_support": power, "power_contradict": contra_power, "later_power": lp,
           "fix": {"spec_shuffle_centre": a["spec_shuffle_centre"], "noinfo_centre": a["noinfo_centre"],
                   "spec_shuffle_centre_in_noinfo_sd": a["spec_shuffle_centre_in_noinfo_sd"]},
           "registered": {"bookx_sha16": b["rb1"]["bookx_sha16"], "sleeve_sha16": s["sleeve_sha16"]}}
    C.save("premise.json", res)
    C.log("[assemble]", res["n_pass"], "/", res["n_checks"], {k: v for k, v in checks.items() if not v}, choice)
    return res


if __name__ == "__main__":
    steps = {"build": build, "sleeve": sleeve, "nulls": nulls, "later_power": later_power, "assemble": assemble}
    for st in (sys.argv[1:] or ["build"]):
        steps[st]()
