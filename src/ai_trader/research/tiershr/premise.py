"""D-TIERSHR-P and D-TIERSTRICT-POWER (IDEATION-27 2027-01-02f section 7 rows 1-2): RB-1 reproductions of BKTIER, counts at
the nine unprinted origins, the units check, PS-1(d) null families in planted worlds, IP-1 power, and the stricter-arm MDE
table. No observed statistic of MEC-TIER-SHRINK-1218, REP-BOOKTIER-1218 or PH-TIERSTRICT-1218 is computed: forward rows
of 2010-18 enter only demeaned (planted worlds, time-block widths) or through random / permuted selections; the selected
books and the real forward Sharpes of the unprinted origins are never scored.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.tiershr.premise [part]

parts: rb1 | counts | slope | rep | strict | assemble (default: all in sequence, each saved to data/research/tiershr/).
"""

from __future__ import annotations

import json
import math
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats as sst

from ai_trader.research.bktier import common as BK
from ai_trader.research.bktier import premise as BKP
from ai_trader.research.bktier import run as BKR
from ai_trader.research.bookx import streams as ST

from . import common as C

REPS_W = 200          # in-world draws per family
WORLDS = 300
REPS_T = 300          # time-block width draws
Z_LINE = 2.1          # the widest calibrated line's z (IDEATION-27 section 0)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ============================================================================ RB-1
def rb1(P: BK.Panel) -> dict:
    """BKTIER's 2019-07 origin (E 196, S 4, the four TRENDSR streams) and its pooled D and per-origin books, recomputed with
    BKTIER's frozen code and compared with data/research/bktier/res.json (printed numbers; seen)."""
    out = {"streams_sha": C.sha16(ST.OUT / "streams.parquet")}
    out["sha_ok"] = out["streams_sha"] == BK.STREAMS_SHA
    stored = json.loads((BK.OUT / "res.json").read_text(encoding="utf-8"))["AUD"]["IS"]
    origs = [BK.Origin(P, T) for T in BK.ORIGINS_IS]
    per, dmax = [], 0.0
    for o, s in zip(origs, stored["per_origin"]):
        bS, bE = o.books()
        row = {"T": str(o.T.date()), "E": len(o.E), "S": o.k, "sr_S": BK.sr(bS), "sr_E": BK.sr(bE), "D": BK.sr(bS) - BK.sr(bE)}
        for k in ("sr_S", "sr_E", "D"):
            dmax = max(dmax, abs(row[k] - s[k]))
        row["E_ok"], row["S_ok"] = row["E"] == s["E"], row["S"] == s["S"]
        row["selected_ok"] = [o.E[i] for i in o.S] == s["selected"]
        per.append(row)
    Dm = float(np.mean([r["D"] for r in per]))
    first = per[0]
    out["origin_2019"] = first | {"spec": {"E": 196, "S": 4}, "ok": first["E"] == 196 and first["S"] == 4 and first["selected_ok"]}
    out["pooled_D"] = {"recomputed": Dm, "stored": stored["D"], "abs_diff": abs(Dm - stored["D"])}
    out["per_origin"] = per
    out["max_abs_diff"] = dmax
    out["ok"] = bool(out["sha_ok"] and out["origin_2019"]["ok"] and dmax <= 1e-5 and abs(Dm - stored["D"]) <= 1e-5
                     and all(r["E_ok"] and r["S_ok"] and r["selected_ok"] for r in per))
    return out


# ============================================================================ counts and units
def counts(P: BK.Panel, so: list[C.SlopeOrigin]) -> dict:
    rows = []
    for o, e_spec in zip(so, C.SPEC_E):
        scr = o.origin.scr
        e = scr[scr["eligible"]]
        r15, r05 = BK.select(scr, "R15s"), BK.select(scr, "R05s")
        fam = pd.Series(o.fam).value_counts()
        s = o.s[o.ok]
        rows.append({"T": str(o.T.date()), "window": [str(o.a.date()), str(o.b.date())], "days": len(o.R), "eligible": len(o.E),
                     "spec_eligible": e_spec, "n_regression": int(o.ok.sum()), "n_dropped_nan": int((~o.ok).sum()),
                     "R15s": len(r15), "R05s": len(r05), "strict_only": len(r05), "tier_only": len(set(r15) - set(r05)),
                     "R15s_by_family": pd.Series([BK.prefix(x) for x in r15]).value_counts().to_dict() if r15 else {},
                     "eligible_by_family": fam.to_dict(), "n_families": int(len(fam)),
                     "family_herfindahl": float(((fam / fam.sum()) ** 2).sum()), "n_eff_families": float(1 / ((fam / fam.sum()) ** 2).sum()),
                     "is_sr_q": [float(np.quantile(s, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)], "is_sr_sd": float(s.std(ddof=1)),
                     "winsorised": int((np.abs(o.s_raw[np.isfinite(o.s_raw)]) > C.WINS).sum()),
                     "cells_eligible": e["cell15"].value_counts().to_dict()})
    # reconcile with the ideation's pilot counts (U with 323 streams; history-only rule vs BKTIER's alive / scalar clauses)
    Pu = BK.Panel(drop=())
    rec = []
    for T, e_spec in zip(C.ORIGINS, C.SPEC_E):
        e0 = T - pd.DateOffset(months=BK.PHO_M) - pd.DateOffset(months=BK.ELIG_M)
        hist = np.array([pd.notna(f) and f <= e0 for f in Pu.first])
        alive = np.array([pd.notna(l) and l >= T - pd.Timedelta(days=BK.ALIVE_DAYS) for l in Pu.last])
        sig = Pu.sigma(T)
        rec.append({"T": str(T.date()), "spec": e_spec, "U323_history_only": int(hist.sum()), "U323_history_alive": int((hist & alive).sum()),
                    "U323_bktier_rule": int((hist & alive & np.isfinite(sig) & (sig > 0)).sum()),
                    "ext_carry_eligible": bool(hist[Pu.sids.index("PORT|ext_carry")] and alive[Pu.sids.index("PORT|ext_carry")])})
    explained = all(r["spec"] in (r["U323_history_only"], r["U323_history_alive"], r["U323_bktier_rule"]) for r in rec)
    return {"origins": rows, "eligible_match_spec": [r["eligible"] for r in rows] == C.SPEC_E, "spec_reconcile": rec,
            "spec_counts_explained": explained}


def units(P: BK.Panel, so: list[C.SlopeOrigin]) -> dict:
    """Premise fix 1: share of weekday-only streams (NaN on most weekend days) and the zero-fill vs finite-row ratio of the
    forward Sharpe estimator computed on demeaned rows plus a unit planted Sharpe (no real forward mean enters)."""
    idx = P.idx
    wk = np.asarray(idx.day_of_week >= 5)
    share = []
    for j in range(len(P.sids)):
        x = P.X[P.i_first[j]:P.i_last[j] + 1, j]
        w = wk[P.i_first[j]:P.i_last[j] + 1]
        share.append(float(np.isnan(x[w]).mean()) if w.any() else 0.0)
    share = np.asarray(share)
    ratios = []
    for o in so:
        R0 = C.world_rows(o)
        m = np.nan_to_num(1.0 / math.sqrt(C.PPY) * o.sd, nan=0.0)      # Sharpe 1 in finite-row units for every stream
        Rw = R0 + m[None, :]
        y1, y0 = C.nansharpe(Rw), C.zerofill_sharpe(Rw)
        f = np.isfinite(y1) & np.isfinite(y0) & o.ok
        ratios.append(float(np.median(y0[f] / y1[f])))
    return {"streams_weekend_nan_gt_90pct": int((share > 0.9).sum()), "streams_weekend_nan_lt_10pct": int((share < 0.1).sum()),
            "n_streams": len(share), "zero_fill_over_finite_median_per_origin": ratios,
            "weekday_by_family": pd.Series(share > 0.9, index=P.fam).groupby(level=0).mean().round(3).to_dict(),
            "date_units": {"index_dtype": str(P.idx.dtype), "first": str(P.idx[0].date()), "last": str(P.idx[-1].date()),
                           "daily_calendar": bool((np.diff(P.idx.values).astype("timedelta64[D]").astype(int) == 1).all())}}


# ============================================================================ slope calibration and power
def slope_block(so: list[C.SlopeOrigin], rng) -> dict:
    tw_dev = C.dev_time(so, REPS_T, rng, R_override=[C.world_rows(o) for o in so])
    tw = {"q05": float(np.quantile(tw_dev, 0.05)), "q95": float(np.quantile(tw_dev, 0.95)), "sd": float(tw_dev.std())}
    log("time-block width", tw)
    cal = {}
    for bt in (0.0, 0.1, 0.3, 0.5):
        cal[f"{bt:.1f}"] = C.world_calib(so, bt, WORLDS, REPS_W, rng, tw)
        log("world", bt, {k: cal[f"{bt:.1f}"][k] for k in ("supports_rate", "contradicts_rate", "b_q50", "upper_median")})
    for bt in (0.1, 0.5):                              # heterogeneity / planted-persistence variant (u_fam sd 0.3, u_stream sd 0.5)
        cal[f"het_{bt:.1f}"] = C.world_calib(so, bt, WORLDS, REPS_W, rng, tw, het=(0.3, 0.5))
        log("world het", bt, {k: cal[f"het_{bt:.1f}"][k] for k in ("supports_rate", "contradicts_rate", "b_q50", "upper_median")})
    size = max(cal["0.5"]["supports_rate"], cal["het_0.5"]["supports_rate"])
    out = {"time_block": tw, "calibration": cal, "size_at_0.5": size, "rule": "q95"}
    if size > 0.05:                                 # premise fix: widen to q975 and re-check
        cal2 = {f"{bt:.1f}": C.world_calib(so, bt, WORLDS, REPS_W, rng, tw, q=0.975) for bt in (0.0, 0.1, 0.3, 0.5)}
        cal2["het_0.5"] = C.world_calib(so, 0.5, WORLDS, REPS_W, rng, tw, q=0.975, het=(0.3, 0.5))
        out["calibration_q975"] = cal2
        out["rule"] = "q975" if max(cal2["0.5"]["supports_rate"], cal2["het_0.5"]["supports_rate"]) <= 0.05 else "fail"
    best = out.get("calibration_q975", cal) if out["rule"] == "q975" else cal
    out["power_raw"] = {k: v["supports_rate"] for k, v in best.items() if k not in ("0.5", "het_0.5")}
    out["size_raw"] = {k: best[k]["supports_rate"] for k in ("0.5", "het_0.5") if k in best}
    out["power_x05"] = {k: C.HAIRCUT * v for k, v in out["power_raw"].items()}
    return out


def tier_subset_counts(so: list[C.SlopeOrigin]) -> dict:
    n = [int((o.sel & o.ok).sum()) for o in so]
    return {"selected_per_origin": n, "total": int(sum(n))}


# ============================================================================ REP-BOOKTIER-1218 (BKTIER's frozen premise block)
def rep_block(P: BK.Panel, rng) -> dict:
    origs = [BK.Origin(P, T) for T in C.ORIGINS]
    ks = [o.k for o in origs]
    res = {"S_per_origin": ks, "E_per_origin": [len(o.E) for o in origs], "origins_with_S0": [str(o.T.date()) for o in origs if o.k == 0]}
    use = [o for o in origs if o.k > 0]
    res["n_origins_used"] = len(use)
    blk = BKP.aud_block("REP9", use, rng, {}, 2000, 300, 400)
    res |= {"lines_real": blk["lines_real"], "calibration": blk["calibration"], "size": blk["size"],
            "size_common_drift": blk["size_common_drift"], "power_k05_raw": blk["power_k05_raw"], "power_k05_x05": blk["power_k05_x05"],
            "power_k1_raw": blk["power_k1_raw"]}
    res["size_max"] = max(blk["size"], blk["size_common_drift"])
    res["rule"] = "q95"
    if res["size_max"] > 0.05:                       # premise fix: BKTIER's q95 rule over-supports in common-drift worlds here
        mw = BK.pick_mats(use, 300, rng)
        be = blk["lines_real"]["boot_expected"]
        res["calibration_q975"] = {w: BK.world_calib(use, mw, kk, 400, rng, be["q95_max"], be["q05_mean"], common=(w == "common_drift"), q=0.975)
                                   for w, kk in (("k0", 0.0), ("k05", 0.5), ("common_drift", None))}
        cq = res["calibration_q975"]
        res["size_max_q975"] = max(cq["k0"]["supports_rate"], cq["common_drift"]["supports_rate"])
        res["rule"] = "q975" if res["size_max_q975"] <= 0.05 else "fail"
        res["power_k05_x05_q975"] = C.HAIRCUT * cq["k05"]["supports_rate"]
    res["frozen_aud_read"] = "bktier.run.aud_read (frozen at 6c042fb); lines at the rule's quantile"
    _ = BKR                                           # run code imported to pin it
    return res


# ============================================================================ D-TIERSTRICT-POWER
def _annual_sharpes(P: BK.Panel, T: pd.Timestamp, cols: np.ndarray, years: int = 5) -> np.ndarray:
    """IS side only: annual Sharpes (finite-row estimator) of the given columns over the `years` 12-month blocks ending at
    T - 6 months (rows < T - 6 months)."""
    h0 = T - pd.DateOffset(months=BK.PHO_M)
    out = []
    for k in range(years, 0, -1):
        a, b = h0 - pd.DateOffset(months=12 * k), h0 - pd.DateOffset(months=12 * (k - 1))
        out.append(C.nansharpe(P.X[P.pos(a):P.pos(b)][:, cols]))
    return np.vstack(out)                              # years x streams


def strict_block(P: BK.Panel) -> dict:
    """MDE of each stricter-arm design from group sizes and the IS side's noise only (no forward row is read).

    Groups at each origin: strict = R05s (p < 0.05 and a same-sign 6-month pseudo-holdout); tier-only = R15s minus R05s.
    Noise: sigma = within-stream sd of IS annual Sharpes; ICC = within family-year correlation of stream-demeaned annual
    Sharpes; rho_book = correlation of the two groups' equal-risk daily books over the 365 days before T."""
    rows = []
    for T in C.ORIGINS + C.SEEN_ORIGINS:
        o = BK.Origin(P, T)
        e = o.scr[o.scr["eligible"]]
        r05 = set(BK.select(o.scr, "R05s"))
        r15 = set(BK.select(o.scr, "R15s"))
        g_s = np.array([i for i, s in enumerate(o.E) if s in r05], dtype=int)
        g_a = np.array([i for i, s in enumerate(o.E) if s in r15 - r05], dtype=int)
        A = _annual_sharpes(P, T, o.cols)
        Ad = A - np.nanmean(A, 0)[None, :]
        sig = float(np.sqrt(np.nanmean(np.nanvar(A, axis=0, ddof=1))))
        # ICC: variance of family-year means of demeaned annual Sharpes vs total (one-way decomposition)
        fam = o.fam
        cells, tot = [], np.nanvar(Ad)
        for f in np.unique(fam):
            j = np.where(fam == f)[0]
            if len(j) >= 2:
                cells.append((len(j), np.nanmean(Ad[:, j], axis=1)))
        mbar = np.mean([n for n, _ in cells]) if cells else 1.0
        vb = np.nanmean([np.nanvar(m) for _, m in cells]) if cells else 0.0
        icc = float(np.clip((vb - tot / mbar) / (tot - tot / mbar), 0, 1)) if tot > 0 and mbar > 1 else 0.0
        i = P.pos(T)
        Xp = P.X[max(0, i - 365):i][:, o.cols] / o.scale[None, :]
        Xp = np.nan_to_num(Xp)
        rb = float(np.corrcoef(Xp[:, g_s].mean(1), Xp[:, g_a].mean(1))[0, 1]) if len(g_s) and len(g_a) else float("nan")

        def de(g):
            if not len(g):
                return float("nan")
            m = pd.Series(fam[g]).value_counts()
            mm = float((m ** 2).sum() / m.sum())                  # size-weighted members per family
            return 1 + (mm - 1) * icc
        rows.append({"T": str(T.date()), "seen": T in C.SEEN_ORIGINS, "n_strict": len(g_s), "n_tier_only": len(g_a), "sigma": sig,
                     "icc": icc, "rho_book": rb, "de_strict": de(g_s), "de_tier_only": de(g_a)})
    df = pd.DataFrame(rows)

    def pw(se, delta=0.3):
        return float(sst.norm.cdf(delta / se - Z_LINE)) if np.isfinite(se) and se > 0 else 0.0

    def mde(se):
        return float((Z_LINE + 0.8416) * se) if np.isfinite(se) else float("nan")

    def stream_se(d):
        v = d["sigma"] ** 2 * (d["de_strict"] / d["n_strict"].clip(lower=1) + d["de_tier_only"] / d["n_tier_only"].clip(lower=1))
        ok = (d["n_strict"] > 0) & (d["n_tier_only"] > 0)
        return float(np.sqrt(v[ok].mean() / ok.sum())) if ok.any() else float("nan"), int(ok.sum())
    u, s = df[~df["seen"]], df
    designs = {}
    rb_u = float(np.nanmean(u["rho_book"]))
    n_b = int(((u["n_strict"] > 0) & (u["n_tier_only"] > 0)).sum())
    se = math.sqrt(2 * (1 - rb_u) / max(n_b, 1))
    designs["A_book_sharpe_paired_daily_2010_18"] = {"se": se, "n_years": n_b, "rho_book": rb_u}
    se_b, nb = stream_se(u)
    designs["B_stream_pooled_annual_2010_18"] = {"se": se_b, "n_origins": nb}
    designs["C_stream_pooled_monthly_stagger_2010_18"] = {"se": se_b * math.sqrt(2 / 3), "n_origins": 97,
                                                           "note": "12-month windows at monthly origins: variance factor 2/3 against annual (triangular overlap)"}
    se_d, nd = stream_se(s)
    designs["D_arm_2010_25_with_seen_half_annual"] = {"se": se_d, "n_origins": nd, "arm": True}
    designs["E_arm_2010_25_with_seen_half_monthly"] = {"se": se_d * math.sqrt(2 / 3), "arm": True}
    for k, v in designs.items():
        v["power_delta_0.3_raw"] = pw(v["se"])
        v["power_delta_0.3_x05"] = C.HAIRCUT * v["power_delta_0.3_raw"]
        v["mde_80"] = mde(v["se"])
    gate_designs = {k: v for k, v in designs.items() if not v.get("arm")}
    best = max(gate_designs, key=lambda k: gate_designs[k]["power_delta_0.3_raw"])
    return {"per_origin": rows, "designs": designs, "best_unseen_design": best, "best_power_raw": gate_designs[best]["power_delta_0.3_raw"],
            "launch_PH_TIERSTRICT": gate_designs[best]["power_delta_0.3_raw"] >= 0.25,
            "gate_note": "the gate reads unseen-origin designs only (2010-18); the 2010-25 designs include BKTIER's seen origins and are arms"}


# ============================================================================ main
def main(part: str = "all") -> None:
    t0 = time.time()
    rng = np.random.default_rng(C.SEED)
    P = BK.Panel()
    if part in ("all", "rb1"):
        log("rb1")
        r = rb1(P)
        C.save("premise_rb1.json", r)
        log("rb1 ok", r["ok"], r["pooled_D"], r["origin_2019"]["E"], r["origin_2019"]["S"])
    if part in ("all", "counts", "slope"):
        so = [C.SlopeOrigin(P, T) for T in C.ORIGINS]
    if part in ("all", "counts"):
        log("counts")
        c = counts(P, so) | {"units": units(P, so), "tier_subset": tier_subset_counts(so)}
        C.save("premise_counts.json", c)
        log("counts", [r["eligible"] for r in c["origins"]], c["eligible_match_spec"], c["units"]["zero_fill_over_finite_median_per_origin"])
    if part in ("all", "slope"):
        log("slope worlds")
        sb = slope_block(so, np.random.default_rng(C.SEED + 1))
        C.save("premise_slope.json", sb)
        log("slope", sb["rule"], sb["power_raw"], sb["power_x05"])
    if part in ("all", "rep"):
        log("rep block")
        rp = rep_block(P, np.random.default_rng(C.SEED + 2))
        C.save("premise_rep.json", rp)
        log("rep", rp["S_per_origin"], rp["size"], rp["power_k05_x05"], rp["lines_real"]["hi_with_boot"])
    if part in ("all", "strict"):
        log("strict power")
        sp = strict_block(P)
        C.save("premise_strict.json", sp)
        log("strict", sp["best_unseen_design"], sp["best_power_raw"], sp["launch_PH_TIERSTRICT"])
    if part in ("all", "assemble"):
        assemble()
    log("done", f"{round(time.time() - t0)}s")


def assemble() -> dict:
    from ai_trader.research import ledger as LG
    r, c, s, p, t = (C.load(f"premise_{k}.json") for k in ("rb1", "counts", "slope", "rep", "strict"))
    labels = {"DESKAUD": LG.family_of("DESKAUD"), "BOOKX-1": LG.family_of("BOOKX-1")}
    checks = {"rb1": r["ok"], "eligible_spec_explained": c["spec_counts_explained"], "regression_n_ge_80": min(o["n_regression"] for o in c["origins"]) >= 80,
              "slope_rule_calibrated": s["rule"] in ("q95", "q975"), "rep_rule_calibrated": p["rule"] in ("q95", "q975"),
              "labels": labels["DESKAUD"] == "FORECAST" and labels["BOOKX-1"] == "TREND",
              "units_daily_calendar": c["units"]["date_units"]["daily_calendar"]}
    out = {"programme": "TIERSHR", "checks": checks, "all_pass": all(checks.values()), "labels": labels,
           "files": ["premise_rb1.json", "premise_counts.json", "premise_slope.json", "premise_rep.json", "premise_strict.json"],
           "streams_sha": r["streams_sha"]}
    C.save("premise.json", out)
    log("assemble", checks, out["all_pass"])
    return out


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
