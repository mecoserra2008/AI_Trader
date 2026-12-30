"""FUNDTOT premise step D-FUNDTOT-P (charter v4 PS-1 / PS-1(d) / RB-1 / IP-1; before registration). Reproductions, the
Binance 2021-22 funding QA (D-BNFUND21-QA), counts, null simulations of the registered metrics, pilot powers and code pins
only: no statistic on a FUNDTOT target. No total-calibrated phi is fitted, no Binance realised funding is summed against a
cost, no rolling-vs-flat funding comparison is made. Bybit's realised totals at phi 0.40 (FUNDDECAY's post hoc diagnostic,
seen) give the pilot SE, and V1CCOST's per-side-year funding means (published) give the rolling term's pilot; both disclosed.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name fundtot --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.fundtot.premise [parts]

parts: repro (a), qa (b: D-BNFUND21-QA and counts), null (c: PS-1(d)), pilot (d), pins (e), merge.
"""

from __future__ import annotations

import gc
import json
import math
import sys

import numpy as np
import polars as pl

from . import common as C
from . import data as D

PARTS = ("repro", "qa", "null", "pilot", "pins")
FD = C.ROOT / "data" / "research" / "funddecay"
R2B = C.ROOT / "data" / "research" / "repl2b"
V1C = C.ROOT / "data" / "research" / "v1ccost"


def _close(a, b, tol=1e-9) -> bool:
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def _save(part: str, checks: dict, info: dict) -> dict:
    out = {"part": part, "checks": {k: bool(v) for k, v in checks.items()}, "all_pass": all(checks.values()), **info}
    C.save(f"premise_{part}.json", out)
    C.log(part, "all_pass", out["all_pass"], {k: v for k, v in checks.items() if not v})
    return out


def _frames_equal(a: pl.DataFrame, b: pl.DataFrame, cols) -> bool:
    if a.height != b.height:
        return False
    a, b = a.sort(["symbol", "t"]), b.sort(["symbol", "t"])
    for c in cols:
        x, y = a[c].to_numpy(), b[c].to_numpy()
        if x.dtype.kind == "f" or y.dtype.kind == "f":
            if not np.array_equal(np.asarray(x, float), np.asarray(y, float), equal_nan=True):
                return False
        elif not np.array_equal(x, y):
            return False
    return True


# ================================================================================================ (a) reproductions (RB-1)
def part_repro() -> dict:
    from ai_trader.research.funddecay import data as FDD
    from ai_trader.research.funddecay import run as FDR
    from ai_trader.research.readaud import fread as F

    checks, info = {}, {}
    # R1 the Bybit panel: allperp manifest = FUNDDECAY's premise manifest; stored rows = a raw rebuild for named symbols
    fpr = json.loads((FD / "premise.json").read_text(encoding="utf-8"))
    man = FDD.manifest()
    checks["R1 allperp manifest = FUNDDECAY's premise manifest (1,127 files)"] = man == fpr["manifest"]
    E = pl.read_parquet(FD / "eligible.parquet")
    syms = ["BTCUSDT", "WIFUSDT", "ONDOUSDT", "1000PEPEUSDT"]
    rb = D.bybit_rebuild(syms)
    st = E.filter(pl.col("symbol").is_in(syms))
    cols = ["seg", "kind", "pct", "last", "mean_90", "interval_h", "real24", "real7", "E085", "in_S"]
    checks["R1 FUNDDECAY eligible rows rebuilt from raw allperp (4 symbols, every column used)"] = _frames_equal(rb, st, cols)
    info["R1"] = {"manifest": man, "eligible_sha256": C.file_sha(FD / "eligible.parquet"), "rebuild_rows": rb.height, "stored_rows": st.height,
                  "counts": E.group_by(["kind", "seg"]).len().sort(["kind", "seg"]).to_dicts()}
    C.log("repro step", '# R2 OSA-FPH')
    # R2 OSA-FPHI-REFIT: phi 0.40 refitted with FUNDDECAY's frozen code; D(0.40) rows and the medians
    ref = json.loads((FD / "res_refit.json").read_text(encoding="utf-8"))
    Q = E.filter(pl.col("kind") == "crypto")
    IS, HO = Q.filter(pl.col("seg") == "IS"), Q.filter(pl.col("seg") == "HO")
    f = FDR.fit(IS)
    med = {}
    for sg, x in (("IS", IS), ("HO", HO)):
        _, m, _, _, _, y1, _, _ = FDR._inputs(x, f["phi"], "mean_90", 24.0, "real24")
        med[sg] = {"rows": int(m.sum()), "median": float(np.median(y1))}
    checks["R2 OSA-FPHI-REFIT phi_hat 0.40 refitted"] = f["phi"] == ref["phi_hat"] == 0.40
    checks["R2 D(0.40) rows 19,927 / 7,141 and medians equal res_refit.json"] = (
        med["IS"]["rows"] == ref["segments"]["IS"]["rows"] == 19927 and med["HO"]["rows"] == ref["segments"]["HO"]["rows"] == 7141
        and _close(med["IS"]["median"], ref["segments"]["IS"]["part"]["median"], 1e-12) and _close(med["HO"]["median"], ref["segments"]["HO"]["part"]["median"], 1e-12))
    info["R2"] = {"phi": f["phi"], "medians": med}
    C.log("repro step", '# R3 FUNDDEC')
    # R3 FUNDDECAY's post hoc ratio-of-sums diagnostic (point estimates and its bootstrap, same seed and draw order)
    ph = json.loads((FD / "posthoc_ratio_of_sums.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(20261245 + 99)
    r3, ok3 = {}, True
    for sg in ("IS", "HO"):
        for cell, cond in (("all", pl.lit(True)), ("4h", pl.col("interval_h") == 4), ("8h", pl.col("interval_h") == 8)):
            x = Q.filter((pl.col("seg") == sg) & cond)
            last, mu, iv, real = (x[c].to_numpy() for c in ("last", "mean_90", "interval_h", "real24"))
            s = np.sign(last)
            e0, e1 = C.cost(last, mu, iv, 24.0, 0.85), C.cost(last, mu, iv, 24.0, 0.40)
            m = (e0 > 0) & (e1 > 0)
            r, e0, e1 = s[m] * real[m], e0[m], e1[m]
            d = x["t"].to_numpy()[m] // C.DAY
            _, inv = np.unique(d, return_inverse=True)
            G = inv.max() + 1
            sr, s0, s1 = (np.bincount(inv, weights=v, minlength=G) for v in (r, e0, e1))
            bs0, bs1 = [], []
            for _ in range(1000):
                w = np.bincount(rng.integers(0, G, G), minlength=G)
                bs0.append((w @ sr) / (w @ s0))
                bs1.append((w @ sr) / (w @ s1))
            k = f"{sg}|{cell}"
            mine = {"rows": int(m.sum()), "ratio_085": float(r.sum() / e0.sum()), "ci90_085": [float(np.quantile(bs0, .05)), float(np.quantile(bs0, .95))],
                    "ratio_refit": float(r.sum() / e1.sum()), "ci90_refit": [float(np.quantile(bs1, .05)), float(np.quantile(bs1, .95))]}
            eq = mine["rows"] == ph[k]["rows"] and all(_close(mine[q], ph[k][q], 1e-10) for q in ("ratio_085", "ratio_refit")) and \
                all(_close(a, b, 1e-10) for q in ("ci90_085", "ci90_refit") for a, b in zip(mine[q], ph[k][q], strict=True))
            ok3 &= eq
            r3[k] = mine | {"equal": eq}
    checks["R3 FUNDDECAY post hoc ratio of sums (0.60 / 0.67 at 0.85, 1.41 / 1.60 at 0.40, cells, intervals) reproduced"] = ok3
    info["R3"] = r3
    C.log("repro step", '# R4 H-REP-F')
    # R4 H-REP-FREAD-BN (7D_LAST, 24H_LAST) from REPL-2b's stored Binance origins; three symbols rebuilt from raw
    rj = json.loads((R2B / "res_fread_bn.json").read_text(encoding="utf-8"))
    bo = pl.read_parquet(D.BN_ORIGINS)
    el = F.eligible(bo)
    r4 = {}
    for arm in ("7D_LAST", "24H_LAST"):
        for sg in ("IS", "HO"):
            y, g = F.arm_values(el.filter(pl.col("seg") == sg), arm)
            t = F.test_median(y, g)
            rf = rj[arm][sg]
            eq = t["n"] == rf["n"] and _close(t["median"], rf["median"], 1e-12) and _close(t["p_reg"], rf["p_reg"], 1e-12) and \
                all(_close(a, b, 1e-12) for a, b in zip(t["ci90"], rf["ci90"], strict=True))
            r4[f"{arm}_{sg}"] = {"n": t["n"], "median": t["median"], "ci90": t["ci90"], "p_reg": t["p_reg"], "equal": eq}
            checks[f"R4 H-REP-FREAD-BN {arm} {sg} reproduced (n, median, ci90, p_reg)"] = eq
    C.log("repro step", 'bsyms = [')
    bsyms = ["BTCUSDT", "ETHUSDT", "1000BONKUSDT", "DOGEUSDT"]
    brb = D.binance_rebuild(bsyms)
    bst = bo.filter(pl.col("symbol").is_in(bsyms))
    bcols = ["seg", "pct", "n", "last", "mean_7d", "mean_90", "interval_h", "switch", "n7_exp", "n7_act", "n24_act", "real7", "real24", "decay7"]
    checks["R4 REPL-2b Binance origins rebuilt from raw funding with the filler rule (4 symbols, every column)"] = _frames_equal(brb, bst, bcols)
    info["R4"] = {"tests": r4, "rebuild_rows": brb.height, "stored_rows": bst.height, "bn_origins_sha256": C.file_sha(D.BN_ORIGINS),
                  "counts": rj["counts"] | {"symbols_with_extreme": rj["counts"]["symbols_with_extreme"]}}
    C.log("repro step", '# R5 Deribit')
    # R5 Deribit rows (FUNDDECAY's dbt_rows, REP-DECAY-DBT counts 872 / 56 with a positive 0.85 cost)
    dr = D.deribit()
    dj = json.loads((FD / "res_dbt.json").read_text(encoding="utf-8"))
    n_pos = {sg: int(dr.filter((pl.col("seg") == sg) & (pl.col("E085") > 0)).height) for sg in ("IS", "HO")}
    checks["R5 Deribit eligible rows with a positive 0.85 cost 872 / 56 (= REP-DECAY-DBT's n)"] = \
        n_pos == {"IS": 872, "HO": 56} and dj["tests"]["IS"]["n"] == 872 and dj["tests"]["HO"]["n"] == 56
    info["R5"] = {"positive_cost_rows": n_pos, "dbt_rows_sha256": C.file_sha(FD / "dbt_rows.parquet")}
    C.log("repro step", '# R6 AUD-ER-')
    # R6 AUD-ER-FUND (V1CCOST) means and per-side means; TRENDCOST's trailing-365 flat = this module's roll on every row
    er = D.er_fund()
    vj = json.loads((V1C / "res_er.json").read_text(encoding="utf-8"))
    r6 = {}
    for sg in ("IS", "HO"):
        x = er.filter(pl.col("seg") == sg)
        r6[sg] = {"n": x.height, "mean": float(x["F_R"].mean()), "long": float(x.filter(pl.col("side") == 1)["F_R"].mean()),
                  "short": float(x.filter(pl.col("side") == -1)["F_R"].mean())}
    checks["R6 AUD-ER-FUND n and mean F_R per segment reproduced (4,597 / 344; 0.0504 / 0.0185 R)"] = all(
        r6[sg]["n"] == vj["segments"][sg]["n"] and _close(r6[sg]["mean"], vj["segments"][sg]["mean"], 1e-12) for sg in ("IS", "HO"))
    # exact against res_er.json by_side (the V1CCOST report prints the HO short mean -0.00148 as -0.002: a rounding slip)
    checks["R6 V1CCOST per-side means (longs +0.1175 / +0.0381 R, shorts -0.0111 / -0.0015 R) equal res_er.json by_side"] = all(
        _close(r6[sg][nm], vj["segments"][sg]["by_side"][nm]["mean"], 1e-12) and x.filter(pl.col("side") == sd).height == vj["segments"][sg]["by_side"][nm]["n"]
        for sg in ("IS", "HO") for nm, sd in (("long", 1), ("short", -1)) for x in (er.filter(pl.col("seg") == sg),))
    T = D.roll_table(er)
    ref_t = pl.read_parquet(D.ERFC_TABLE).select("symbol", "sleeve", "entry_ms", "flat", "n_flat")
    J = T.join(ref_t, on=["symbol", "sleeve", "entry_ms"], how="left", suffix="_tc")
    a, b = J["roll"].to_numpy(), J["flat_tc"].to_numpy()
    both = np.isfinite(a) & np.isfinite(b)
    checks["R6 TRENDCOST's flat (trailing-365 same-side mean, >= 30 trades) = this module's roll on every row"] = bool(
        J.height == er.height and np.array_equal(np.isfinite(a), np.isfinite(b)) and both.sum() > 4000 and np.max(np.abs(a[both] - b[both])) <= 1e-12)
    info["R6"] = {"segments": r6, "er_fund_sha256": C.file_sha(D.ER_FUND), "roll_rows": int(np.isfinite(a).sum()),
                  "max_abs_diff_roll_vs_trendcost_flat": float(np.max(np.abs(a[both] - b[both]))) if both.any() else None}
    del E, Q, bo, el
    gc.collect()
    return _save("repro", checks, info)


# ================================================================================================ (b) D-BNFUND21-QA and counts
def _bn_counts(A: pl.DataFrame, seg: str) -> dict:
    """Counts known at the origin only (no realised value is read)."""
    from ai_trader.research.readaud import fread as F

    x = A.filter(pl.col("seg") == seg)
    xc = x.filter(~pl.col("tradfi"))
    ext = xc.filter((pl.col("pct") >= F.DECILE_HI) | (pl.col("pct") <= F.DECILE_LO))
    el = D.eligible24(ext)
    el = D.with_e085(el)
    d85 = el.filter(pl.col("E085") > 0)
    iv = {str(k): int(v) for k, v in zip(*np.unique(d85["interval_h"].to_numpy(), return_counts=True), strict=True)} if d85.height else {}
    yrs = {}
    if d85.height:
        yy = pl.from_epoch(d85["t"], time_unit="ms").dt.year().to_numpy()
        yrs = {str(k): int(v) for k, v in zip(*np.unique(yy, return_counts=True), strict=True)}
    return {"origins": x.height, "origins_crypto": xc.height, "tradfi_origins": x.height - xc.height, "extremes": ext.height,
            "extreme_symbols": ext["symbol"].n_unique() if ext.height else 0,
            "eligible": el.height, "excluded_switch": ext.filter(pl.col("switch") != 0).height,
            "excluded_missing7": ext.filter((pl.col("switch") == 0) & (pl.col("n7_act") != pl.col("n7_exp"))).height,
            "excluded_last_zero": ext.filter(pl.col("last") == 0).height,
            "excluded_missing24": D.with_e085(F.eligible(ext)).height - el.height,
            "D085": d85.height, "D085_symbols": d85["symbol"].n_unique() if d85.height else 0,
            "D085_days": int(len(np.unique(d85["t"].to_numpy() // C.DAY))) if d85.height else 0,
            "D085_top": d85.filter(pl.col("pct") >= 0.9).height, "D085_bottom": d85.filter(pl.col("pct") <= 0.1).height,
            "D085_interval": iv, "D085_by_year": yrs, "share_E085_positive": d85.height / el.height if el.height else None}


def part_qa() -> dict:
    from ai_trader.research.readaud import fread as F

    checks, info = {}, {}
    A = D.binance_all(realised=False)
    checks["premise Binance frame holds no realised column"] = not any(c in A.columns for c in D.REALISED)
    syms = sorted(A["symbol"].unique().to_list())
    info["tradfi_symbols"] = sorted({s for s in syms if D.bn_tradfi(s)})
    info["counts"] = {sg: _bn_counts(A, sg) for sg in ("EARLY", "MID", "HO")}
    ce, ch = info["counts"]["EARLY"], info["counts"]["HO"]
    checks["EARLY extremes = IDEATION-15's pilot 3,333 (35 symbols) under fread's mid-rank flag"] = ce["extremes"] == 3333 and ce["extreme_symbols"] == 35
    checks["EARLY D(0.85) >= 1,500 rows over >= 300 days and >= 25 symbols"] = ce["D085"] >= 1500 and ce["D085_days"] >= 300 and ce["D085_symbols"] >= 25
    checks["HO D(0.85) >= 1,500 rows over >= 120 days and >= 100 symbols"] = ch["D085"] >= 1500 and ch["D085_days"] >= 120 and ch["D085_symbols"] >= 100
    checks["no TradFi origin in EARLY"] = ce["tradfi_origins"] == 0
    # outcome windows inside the data (EARLY and MID windows close before the cutoff; HO by repl2b's last full-7d origin)
    checks["EARLY / MID 7-day windows close by the cutoff; HO origins end at repl2b's last full-7d origin"] = \
        C.BN_EARLY[1] + C.WEEK <= C.CUT and C.BN_MID[1] + C.WEEK <= C.CUT and C.BN_HO[1] == C.ms(2026, 11, 23)
    # intervals, gaps and coverage in EARLY (raw series of every EARLY symbol, timestamps only)
    early_syms = sorted(A.filter(pl.col("seg") == "EARLY")["symbol"].unique().to_list())
    gaps, tie, ivs = {}, {"mid_rank_extremes": 0, "tie_inclusive_extremes": 0, "origins": 0, "pct_equal": True, "last_at_mode": 0}, {}
    first = {}
    for s in early_syms:
        ts, r = D.binance_raw(s)
        m = (ts >= C.BN_EARLY[0] - 91 * C.DAY) & (ts <= C.BN_EARLY[1] + 8 * C.DAY)
        tt, rr = ts[m], r[m]
        dif = np.diff(tt) / C.H1
        first[s] = C.iso(ts[0])
        ivs[s] = {str(k): int(v) for k, v in zip(*np.unique(np.round(dif, 3), return_counts=True), strict=True)}
        gaps[s] = float(dif.max()) if len(dif) else None
        # tie rule on every EARLY origin of the symbol: fread's mid-rank vs a tie-inclusive rank (share <= last)
        o = F.origins(ts)
        o = o[(ts[o] >= C.BN_EARLY[0]) & (ts[o] <= C.BN_EARLY[1])]
        if not len(o):
            continue
        feat = F.origin_features(ts, r, o, realised=False)
        stored = A.filter((pl.col("symbol") == s) & (pl.col("seg") == "EARLY")).sort("t")
        tie["pct_equal"] &= bool(len(o) == stored.height and np.array_equal(feat["pct"], stored["pct"].to_numpy()))
        for j, i in enumerate(o):
            lo = np.searchsorted(ts, ts[i] - 90 * C.DAY, "right")
            w = r[lo:i + 1]
            last = r[i]
            p_inc = round(float(np.mean(w <= last)), 3)
            p_mid = feat["pct"][j]
            tie["origins"] += 1
            tie["mid_rank_extremes"] += int(p_mid >= 0.9 or p_mid <= 0.1)
            tie["tie_inclusive_extremes"] += int(p_inc >= 0.9 or p_inc <= 0.1)
            if p_mid >= 0.9 or p_mid <= 0.1:
                vals, cnt = np.unique(w, return_counts=True)
                tie["last_at_mode"] += int(last == vals[np.argmax(cnt)])
    tie["inflation_tie_inclusive_over_mid_rank"] = tie["tie_inclusive_extremes"] / max(1, tie["mid_rank_extremes"])
    info["tie_rule"] = tie
    info["early_intervals"] = ivs
    info["early_max_gap_h"] = gaps
    info["early_first_print"] = first
    checks["tie rule: stored pct = fread's mid-rank pct recomputed from raw on every EARLY origin"] = tie["pct_equal"]
    checks["tie rule: mid-rank extremes = the 3,333 EARLY extremes"] = tie["mid_rank_extremes"] == 3333
    big = {s: g for s, g in gaps.items() if g is not None and g > 8.001}
    info["early_symbols_with_gap_over_8h"] = big
    # coverage of the realised columns on eligible extremes (finiteness only; no realised value is summed or compared)
    R_ = D.binance(realised=True)
    cov = {sg: {"eligible": R_.filter(pl.col("seg") == sg).height, "real24_finite": int(R_.filter(pl.col("seg") == sg)["real24"].is_finite().sum()),
                "real7_finite": int(R_.filter(pl.col("seg") == sg)["real7"].is_finite().sum())} for sg in ("EARLY", "MID", "HO")}
    del R_
    info["realised_coverage"] = cov
    checks["coverage: real24 and real7 finite on every eligible extreme (EARLY, MID, HO)"] = all(
        v["real24_finite"] == v["eligible"] == v["real7_finite"] for v in cov.values())
    # payer sign: Binance vs Bybit (allperp) daily funding on overlapping symbols and days (2024-12 .. 2026-11)
    from ai_trader.research.funddecay import data as FDD

    apf = {f.stem: f for f in FDD.files()}
    agree, n_days, rho = [], 0, []
    for s in syms:
        if s not in apf or D.bn_tradfi(s):
            continue
        ts, r = D.binance_raw(s)
        ta, ra = FDD.series(apf[s])
        if len(ts) < 100 or len(ta) < 100:
            continue
        db = pl.DataFrame({"d": ts // C.DAY, "r": r}).group_by("d").agg(pl.col("r").sum().alias("b"))
        da = pl.DataFrame({"d": ta // C.DAY, "r": ra}).group_by("d").agg(pl.col("r").sum().alias("a"))
        j = db.join(da, on="d", how="inner").filter((pl.col("a").abs() >= 1e-4) & (pl.col("b").abs() >= 1e-4))
        if j.height < 30:
            continue
        a_, b_ = j["a"].to_numpy(), j["b"].to_numpy()
        agree.append(float(np.mean(np.sign(a_) == np.sign(b_))))
        n_days += j.height
        rho.append(float(pl.DataFrame({"a": a_, "b": b_}).select(pl.corr("a", "b", method="spearman")).item()))
    info["payer_sign"] = {"symbols": len(agree), "symbol_days": n_days, "median_sign_agreement": float(np.median(agree)) if agree else None,
                          "median_spearman": float(np.median(rho)) if rho else None, "share_symbols_agreement_gt_0.7": float(np.mean(np.array(agree) > 0.7)) if agree else None}
    checks["payer sign: Binance and Bybit daily funding agree in sign (median over >= 50 symbols > 0.8, Spearman > 0.5)"] = (
        len(agree) >= 50 and np.median(agree) > 0.8 and np.median(rho) > 0.5)
    # EARLY positive-print share (the 2021 bull: longs pay); counts only
    e = A.filter((pl.col("seg") == "EARLY") & ~pl.col("tradfi"))
    info["early_last_positive_share"] = float((e["last"] > 0).mean()) if e.height else None
    # Bybit counts (fit venue) and the lake (later read)
    B = D.bybit(realised=False)
    info["bybit"] = {sg: {"eligible": B.filter(pl.col("seg") == sg).height, "D085": B.filter((pl.col("seg") == sg) & (pl.col("E085") > 0)).height,
                          "symbols": B.filter((pl.col("seg") == sg) & (pl.col("E085") > 0))["symbol"].n_unique(),
                          "days": int(len(np.unique(B.filter((pl.col("seg") == sg) & (pl.col("E085") > 0))["t"].to_numpy() // C.DAY)))} for sg in ("IS", "HO")}
    from datetime import UTC, datetime

    ser, li = FDD.lake_series(datetime(2026, 12, 30, 0, 0, tzinfo=UTC), C.ms(2026, 6, 1))
    lake_syms = sorted(ser)
    lastp = {s: int(v[0][-1]) for s, v in ser.items() if len(v[0])}
    info["lake"] = li | {"symbols": lake_syms, "reaching_2026-12-29": sum(v >= C.ms(2026, 12, 29) for v in lastp.values())}
    lk = B.filter((pl.col("seg") == "HO") & (pl.col("E085") > 0) & pl.col("symbol").is_in(lake_syms))
    info["lake_subset_HO_D085"] = {"rows": lk.height, "symbols": lk["symbol"].n_unique() if lk.height else 0,
                                   "days": int(len(np.unique(lk["t"].to_numpy() // C.DAY))) if lk.height else 0}
    checks["lake: >= 50 crypto Bybit symbols with funding to 2026-12-29"] = info["lake"]["reaching_2026-12-29"] >= 50
    # Deribit and the trend trades (counts)
    dr = D.deribit()
    info["deribit"] = {sg: int(dr.filter((pl.col("seg") == sg) & (pl.col("E085") > 0)).height) for sg in ("IS", "HO")}
    T = D.roll_table()
    U = T.filter(pl.col("roll").is_finite() & pl.col("flat").is_finite() & (pl.col("rseg") != ""))
    info["roll_counts"] = {sg: {"trades": U.filter(pl.col("rseg") == sg).height, "weeks": U.filter(pl.col("rseg") == sg)["week"].n_unique(),
                                "longs": U.filter((pl.col("rseg") == sg) & (pl.col("side") == 1)).height,
                                "no_forecast": T.filter((pl.col("rseg") == sg) & ~(pl.col("roll").is_finite() & pl.col("flat").is_finite())).height}
                           for sg in ("ERA1", "ERA2", "HO")}
    checks["OSA-ERFUND-ROLL: >= 1,000 usable trades in each IS era and >= 300 in HO"] = (
        info["roll_counts"]["ERA1"]["trades"] >= 1000 and info["roll_counts"]["ERA2"]["trades"] >= 1000 and info["roll_counts"]["HO"]["trades"] >= 300)
    return _save("qa", checks, info)


# ================================================================================================ (c) PS-1(d) null simulations
def ar1_panel(rng, phi: float, n_sym: int = 60, days: int = 520, mu=1e-4, sd=2e-4, df: float = 5.0, iv_h: int = 8, mix=None) -> pl.DataFrame:
    """Synthetic funding: per symbol an AR(1) per settlement r_t = mu_s + phi (r_{t-1} - mu_s) + sd_s t_df; mix = (phi_a, phi_b)
    gives half the symbols each persistence. READAUD's origins / features (realised), decile extremes, eligible24, E085."""
    from ai_trader.research.readaud import fread as F

    rows = []
    per_day = 24 // iv_h
    for k in range(n_sym):
        ph = phi if mix is None else (mix[0] if k % 2 == 0 else mix[1])
        n = days * per_day
        m_s = mu * rng.uniform(-0.5, 2.0)
        s_s = sd * rng.uniform(0.5, 2.0)
        e = rng.standard_t(df, n) * s_s
        r = np.empty(n)
        r[0] = m_s
        for i in range(1, n):
            r[i] = m_s + ph * (r[i - 1] - m_s) + e[i]
        ts = (C.ms(2021, 1, 1) + np.arange(n) * iv_h * C.H1).astype(np.int64)
        o = F.origins(ts)
        f = F.origin_features(ts, r, o, realised=True)
        d = {"symbol": [f"S{k}"] * len(o), "t": ts[o]}
        d.update(f)
        rows.append(pl.DataFrame(d))
    P = pl.concat(rows)
    P = P.filter((pl.col("pct") >= 0.9) | (pl.col("pct") <= 0.1))
    return D.with_e085(D.eligible24(P))


def _seg_stat(x: pl.DataFrame, phi: float, edge: bool, seed: int, B: int) -> dict:
    last, mu, iv, real = (x[c].to_numpy() for c in ("last", "mean_90", "interval_h", "real24"))
    num, den = np.sign(last) * real, C.cost(last, mu, iv, 24.0, phi)
    day = C.band_test(num, den, x["t"].to_numpy() // C.DAY, B=B, seed=seed)
    sym = C.band_test(num, den, x["symbol"].to_numpy(), B=B, seed=seed + 1)
    return C.total_part(day, sym, edge)


def part_null() -> dict:
    checks, info = {}, {}
    rng = np.random.default_rng(C.SEED + 7)
    # 1. bootstrap weights = concatenated cluster draws (ratio of sums)
    ok = True
    for _ in range(20):
        n = int(rng.integers(20, 80))
        a, b = rng.lognormal(0, 1, n), rng.lognormal(0, 1, n)
        g = rng.integers(0, int(rng.integers(3, 15)), n)
        seed = int(rng.integers(1e9))
        L = C.ratio_boot(a, b, g, B=15, seed=seed)
        _, inv = np.unique(g, return_inverse=True)
        G = inv.max() + 1
        r2 = np.random.default_rng(seed)
        for k in range(15):
            pick = r2.integers(0, G, G)
            idx = np.concatenate([np.flatnonzero(inv == c) for c in pick])
            ok &= abs(math.log(a[idx].sum() / b[idx].sum()) - L[k]) < 1e-12
    checks["ratio_boot = ln ratio of the concatenated drawn clusters"] = bool(ok)
    # 2. AR(1) null with a known phi: the total objective recovers phi; the registered band rule passes at the true phi
    rec = {}
    for true in (0.40, 0.65, 0.85):
        P = ar1_panel(rng, true)
        X = P.filter(pl.col("E085") > 0)
        f = C.total_fit(X["real24"].to_numpy(), X["last"].to_numpy(), X["mean_90"].to_numpy(), X["interval_h"].to_numpy())
        st = _seg_stat(X, f["phi"], f["edge"], C.SEED + 11, 400)
        rec[str(true)] = {"phi_hat": f["phi"], "rows": X.height, "L_at_true": C.log_total(np.sign(X["last"].to_numpy()) * X["real24"].to_numpy(),
                                                                                           C.cost(X["last"].to_numpy(), X["mean_90"].to_numpy(), X["interval_h"].to_numpy(), 24.0, true)),
                          "pass_at_fit": st["pass"], "L_at_fit": st["L"]}
    info["ar1_recovery"] = rec
    checks["AR(1) null: total fit recovers phi 0.40 / 0.65 / 0.85 within 0.05"] = all(rec[k]["phi_hat"] is not None and abs(rec[k]["phi_hat"] - float(k)) <= 0.05 for k in rec)
    checks["AR(1) null: L at the true phi within ln 1.1 of 0 (selection at extremes does not bias the total)"] = all(abs(rec[k]["L_at_true"]) <= math.log(1.1) for k in rec)
    # 3. size at the band edge: realised scaled so the true total sits at ratio 1.25; the rule must pass <= ~5 % (+ MC error)
    P = ar1_panel(rng, 0.65, n_sym=40, days=420)
    X = P.filter(pl.col("E085") > 0)
    last, mu, iv, real = (X[c].to_numpy() for c in ("last", "mean_90", "interval_h", "real24"))
    s = np.sign(last)
    e = C.cost(last, mu, iv, 24.0, 0.65)
    k0 = 1.25 * e.sum() / (s * real).sum()
    t, sy = X["t"].to_numpy() // C.DAY, X["symbol"].to_numpy()
    n_pass, nsim = 0, 120
    for i in range(nsim):
        # resample symbols (a new world with the same design), scale to the edge
        u = np.unique(sy)
        pick = rng.choice(u, len(u), replace=True)
        idx = np.concatenate([np.flatnonzero(sy == q) for q in pick])
        num, den = k0 * s[idx] * real[idx], e[idx]
        ks = 1.25 * den.sum() / num.sum()           # each world exactly at the edge
        gg = np.concatenate([np.full((sy == q).sum(), j) for j, q in enumerate(pick)])
        d = C.band_test(ks * num, den, t[idx], B=200, seed=C.SEED + 100 + i)
        sm = C.band_test(ks * num, den, gg, B=200, seed=C.SEED + 400 + i)
        n_pass += int(C.total_part(d, sm, False)["pass"])
    info["edge_size"] = {"sims": nsim, "pass_rate": n_pass / nsim}
    checks["band rule at the edge (true ratio 1.25): pass rate <= 0.10 (nominal 0.05, 120 sims)"] = n_pass / nsim <= 0.10
    # 4. contradiction: phi 0.40 on a phi-0.85 world lies above the band (totals understated) and contradicts
    P = ar1_panel(rng, 0.85)
    X = P.filter(pl.col("E085") > 0)
    st = _seg_stat(X, 0.40, False, C.SEED + 21, 400)
    info["understated_world"] = st
    checks["phi 0.40 on a phi-0.85 world contradicts above the band"] = st["contra"] and st["side"] == "above"
    # 5. mixed persistence (half 0.5, half 0.9): the total fit lands between, the median fit lower (the FUNDDECAY mechanism)
    from ai_trader.research.funddecay.common import fit_phi

    P = ar1_panel(rng, 0.0, mix=(0.5, 0.9))
    X = P.filter(pl.col("E085") > 0)
    a = (X[c].to_numpy() for c in ("real24", "last", "mean_90", "interval_h"))
    real, last, mu, iv = a
    ft = C.total_fit(real, last, mu, iv)
    fm = fit_phi(real, last, mu, iv)
    info["mixed"] = {"phi_total": ft["phi"], "phi_median": fm["phi"]}
    checks["mixed null: 0.5 < total phi < 0.9"] = ft["phi"] is not None and 0.5 < ft["phi"] < 0.9
    # 6. tie rule on a Binance-like null (70 % of prints at the 0.01 % default): fread's mid-rank flag keeps the extreme share
    #    near 20 %, a tie-inclusive flag inflates it
    from ai_trader.research.readaud import fread as F

    n_mid = n_inc = n_or = 0
    for k in range(30):
        n = 3 * 400
        p_tie = (0.5, 0.7, 0.9)[k % 3]                            # share of prints at the 0.01 % default (runs of the default)
        r = np.where(rng.random(n) < p_tie, 1e-4, np.round(rng.normal(1e-4, 3e-4, n), 6))
        ts = (C.ms(2021, 1, 1) + np.arange(n) * 8 * C.H1).astype(np.int64)
        o = F.origins(ts)
        f = F.origin_features(ts, r, o)
        for j, i in enumerate(o):
            lo = np.searchsorted(ts, ts[i] - 90 * C.DAY, "right")
            w = r[lo:i + 1]
            p_inc = round(float(np.mean(w <= r[i])), 3)
            n_inc += int(p_inc >= 0.9 or p_inc <= 0.1)
            n_mid += int(f["pct"][j] >= 0.9 or f["pct"][j] <= 0.1)
            n_or += 1
    info["tie_null"] = {"origins": n_or, "mid_rank_share": n_mid / n_or, "tie_inclusive_share": n_inc / n_or}
    checks["tie null: mid-rank extreme share <= 0.22, tie-inclusive share >= 1.5x it"] = n_mid / n_or <= 0.22 and n_inc >= 1.5 * n_mid
    # 7. OSA-ERFUND-ROLL nulls on the real design (entries, exits, sides, weeks of er_fund; F_R replaced)
    T = D.er_fund()
    side, en, ex, wk = (T[c].to_numpy() for c in ("side", "entry_ms", "exit_ms", "week"))
    yr = (en - C.ms(2020, 1, 1)) / (365.25 * C.DAY)

    def sim_rule(F, seed):
        roll, _ = C.side_windows(side, en, ex, F, C.ROLL_DAYS)
        flat, _ = C.side_windows(side, en, ex, F, None)
        out = {}
        for nm, (a_, b_) in (("ERA1", C.ERA1), ("ERA2", C.ERA2), ("HO", C.HO_R)):
            m = (en >= a_) & (en < b_) & np.isfinite(roll) & np.isfinite(flat)
            out[nm] = C.roll_segment(F[m], roll[m], flat[m], wk[m], seed, B=200)
        return out

    res_c, res_d = [], []
    for i in range(60):
        base = np.where(side == 1, 0.04, -0.005)
        noise = (rng.lognormal(-4.0, 1.3, len(side)) - math.exp(-4.0 + 1.3 ** 2 / 2)) * 3
        Fc = base + noise
        Fd = np.where(side == 1, np.maximum(0.10 - 0.016 * yr, 0.01), -0.005) + noise
        res_c.append(sim_rule(Fc, C.SEED + 600 + i))
        res_d.append(sim_rule(Fd, C.SEED + 700 + i))
    pc = {nm: float(np.mean([r[nm]["pass"] for r in res_c])) for nm in ("ERA1", "ERA2", "HO")}
    pd_ = {nm: float(np.mean([r[nm]["pass"] for r in res_d])) for nm in ("ERA1", "ERA2", "HO")}
    calib = {nm: float(np.nanmedian([r[nm]["L"] for r in res_c])) for nm in ("ERA1", "ERA2", "HO")}
    strict = {nm: float(np.mean([r[nm]["pass_strict_band"] for r in res_d])) for nm in ("ERA1", "ERA2", "HO")}
    gain_d = {nm: float(np.mean([r[nm]["p_gain"] < 0.05 for r in res_d])) for nm in ("ERA1", "ERA2", "HO")}
    worse = {nm: float(np.mean([r[nm]["p_worse"] < 0.05 for r in res_c])) for nm in ("ERA1", "ERA2", "HO")}
    info["roll_null"] = {"constant_mean_pass_rate": pc, "constant_mean_median_L": calib, "constant_mean_rolling_worse_rate": worse,
                         "declining_mean_pass_rate": pd_, "declining_mean_strict_band_pass_rate": strict, "declining_mean_gain_rate": gain_d, "sims": 60}
    checks["ERFUND constant-mean null: the rule passes in <= 10 % of worlds per segment (the rolling term cannot beat the full mean)"] = all(v <= 0.10 for v in pc.values())
    checks["ERFUND constant-mean null: median L within ln 1.25 of 0 (calibrated up to the window's noise)"] = all(abs(v) <= math.log(1.25) for v in calib.values())
    return _save("null", checks, info)


# ================================================================================================ (d) pilot power (IP-1)
def part_pilot() -> dict:
    checks, info = {}, {}
    qa = C.load("premise_qa.json")
    rng = np.random.default_rng(C.SEED + 31)
    B = D.bybit()
    # SE of L (ln total) at phi 0.40 (FUNDDECAY's post hoc, seen) on Bybit designs matched to each Binance segment
    def se_design(x: pl.DataFrame, n_sym: int, reps: int = 200) -> dict:
        syms = x.group_by("symbol").len().filter(pl.col("len") >= 5)["symbol"].to_list()
        last, mu, iv, real = (x[c].to_numpy() for c in ("last", "mean_90", "interval_h", "real24"))
        num, den = np.sign(last) * real, C.cost(last, mu, iv, 24.0, 0.40)
        sy, t = x["symbol"].to_numpy(), x["t"].to_numpy() // C.DAY
        sd_, ss_, Ls = [], [], []
        for _ in range(reps):
            pick = set(rng.choice(syms, min(n_sym, len(syms)), replace=False))
            m = np.isin(sy, list(pick))
            sd_.append(C.delta_se(num[m], den[m], t[m]))
            ss_.append(C.delta_se(num[m], den[m], sy[m]))
            Ls.append(C.log_total(num[m], den[m]))
        return {"se_day": float(np.nanmedian(sd_)), "se_symbol": float(np.nanmedian(ss_)), "sd_L_across_subsets": float(np.nanstd(Ls, ddof=1)),
                "se": float(max(np.nanmedian(sd_), np.nanmedian(ss_), np.nanstd(Ls, ddof=1)))}
    bis = B.filter((pl.col("seg") == "IS") & (pl.col("E085") > 0))
    bho = B.filter((pl.col("seg") == "HO") & (pl.col("E085") > 0))
    ce, ch = qa["counts"]["EARLY"], qa["counts"]["HO"]
    early = se_design(bis, ce["D085_symbols"])
    ho = se_design(bho, ch["D085_symbols"])
    lake_syms = set(qa["lake"]["symbols"])
    lk = bho.filter(pl.col("symbol").is_in(list(lake_syms)))
    last, mu, iv, real = (lk[c].to_numpy() for c in ("last", "mean_90", "interval_h", "real24"))
    num, den = np.sign(last) * real, C.cost(last, mu, iv, 24.0, 0.40)
    se_l = max(C.delta_se(num, den, lk["t"].to_numpy() // C.DAY), C.delta_se(num, den, lk["symbol"].to_numpy()))
    info["se"] = {"EARLY_design": early, "HO_design": ho, "lake_subset_HO": {"rows": lk.height, "se": se_l}}
    # drift scenarios: 0, +-0.1, +-0.2 and the Binance median deviations at 0.40 (FUNDDECAY arm, seen: +0.407 H-AUD-DECAY IS 2023-26, +0.168 HO)
    sc = {"0": 0.0, "+0.10": 0.10, "-0.10": -0.10, "+0.20": 0.20, "-0.20": -0.20, "bn_median_IS_+0.407": 0.407, "bn_median_HO_+0.168": 0.168}
    pw = {}
    for k, dl in sc.items():
        pe, ph_ = C.power_band(dl, early["se"]), C.power_band(dl, ho["se"])
        pw[k] = {"EARLY": pe, "HO": ph_, "joint": pe * ph_, "contra_EARLY": C.power_contra(dl, early["se"]), "contra_HO": C.power_contra(dl, ho["se"]),
                 "L": C.power_band(dl, se_l)}
    info["total_power"] = pw
    # stated: a mixture, half the mass at no venue drift, half at the Binance median drift (+0.168 HO; +0.20 for the 2021-22 regime)
    pe = 0.5 * C.power_band(0.0, early["se"]) + 0.5 * C.power_band(0.20, early["se"])
    ph_ = 0.5 * C.power_band(0.0, ho["se"]) + 0.5 * C.power_band(0.168, ho["se"])
    pl_ = 0.5 * C.power_band(0.0, se_l) + 0.5 * C.power_band(0.168, se_l)
    info["total_power_stated"] = {"EARLY": pe, "HO": ph_, "joint": pe * ph_, "L": pl_}
    # OSA-ERFUND-ROLL: the real design with F_R = side-year mean (V1CCOST's published per-year drag) + within-side-year deviations
    #  resampled by entry-week blocks of the same side-year (seen data; disclosed)
    T = D.roll_table()
    side, en, ex, wk, F = (T[c].to_numpy() for c in ("side", "entry_ms", "exit_ms", "week", "F_R"))
    yr = pl.from_epoch(T["entry_ms"], time_unit="ms").dt.year().to_numpy()
    cell = side * 10000 + yr
    mean_c = {c: float(F[cell == c].mean()) for c in np.unique(cell)}
    base = np.array([mean_c[c] for c in cell])
    dev = F - base
    res = []
    for i in range(100):
        Fs = base.copy()
        for c in np.unique(cell):
            m = np.flatnonzero(cell == c)
            Fs[m] += rng.choice(dev[m], len(m), replace=True)
        roll, _ = C.side_windows(side, en, ex, Fs, C.ROLL_DAYS)
        flat, _ = C.side_windows(side, en, ex, Fs, None)
        out = {}
        for nm, (a_, b_) in (("ERA1", C.ERA1), ("ERA2", C.ERA2), ("HO", C.HO_R)):
            m = (en >= a_) & (en < b_) & np.isfinite(roll) & np.isfinite(flat)
            out[nm] = C.roll_segment(Fs[m], roll[m], flat[m], wk[m], C.SEED + 900 + i, B=200)
        res.append(out)
    pr = {nm: float(np.mean([r[nm]["pass"] for r in res])) for nm in ("ERA1", "ERA2", "HO")}
    prc = {nm: float(np.mean([r[nm]["contra"] for r in res])) for nm in ("ERA1", "ERA2", "HO")}
    joint = float(np.mean([all(r[nm]["pass"] for nm in ("ERA1", "ERA2", "HO")) for r in res]))
    band = {nm: float(np.mean([r[nm]["inside_band"] for r in res])) for nm in ("ERA1", "ERA2", "HO")}
    gain = {nm: float(np.mean([r[nm]["p_gain"] < 0.05 for r in res])) for nm in ("ERA1", "ERA2", "HO")}
    info["roll_power"] = {"pass": pr, "contra": prc, "joint": joint, "band_inside": band, "gain_significant": gain, "sims": 100,
                          "side_year_means": {str(k): v for k, v in mean_c.items()}}
    checks["pilot powers computed"] = all(np.isfinite(v["joint"]) for v in pw.values()) and np.isfinite(joint)
    return _save("pilot", checks, info)


# ================================================================================================ (e) code pins
def pins() -> dict:
    from ai_trader.desk import xs as XS
    from ai_trader.research.funddecay import common as FDC
    from ai_trader.research.funddecay import data as FDD
    from ai_trader.research.readaud import fread as F

    from . import later as L
    from . import run as R

    fns = {"readaud.origins": F.origins, "readaud.origin_features": F.origin_features, "readaud.eligible": F.eligible, "desk.decay_cost": XS.decay_cost,
           "funddecay.decay_sum": FDC.decay_sum, "funddecay.eligibility_ts": FDC.eligibility_ts, "funddecay.window_mean": FDC.window_mean,
           "funddecay.data.eligible": FDD.eligible, "funddecay.data.lake_series": FDD.lake_series, "funddecay.data.panel_from_series": FDD.panel_from_series,
           "funddecay.data.allperp_map": FDD.allperp_map, "funddecay.data.series": FDD.series, "funddecay.data.files": FDD.files,
           "funddecay.data.universe": FDD.universe, "funddecay.data.kind_of": FDD.kind_of,
           "fundtot.cost": C.cost, "fundtot.log_total": C.log_total, "fundtot.total_fit": C.total_fit, "fundtot.cluster_sums": C.cluster_sums,
           "fundtot.ratio_boot": C.ratio_boot, "fundtot.delta_se": C.delta_se, "fundtot.norm_sf": C.norm_sf, "fundtot.band_test": C.band_test,
           "fundtot.total_part": C.total_part, "fundtot.data.with_e085": D.with_e085, "fundtot.data.later_panel": D.later_panel,
           "fundtot.run.seg_eval": R.seg_eval, "fundtot.later.total_l": L.total_l, "fundtot.later.parent_phi": L.parent_phi}
    return {k: C.src_sha(f) for k, f in fns.items()} | {
        "constants": f"PHI_DESK={C.PHI_DESK};GRID={C.PHI_GRID[0]}..{C.PHI_GRID[-1]}/{len(C.PHI_GRID)};LO={C.LO};HI={C.HI};B={C.N_BOOT};SEED={C.SEED};"
                     f"TOTAL_L={C.TOTAL_L};READ={C.TOTAL_L_READ};LAKE_FROM={C.LAKE_FROM};MIN_ROWS_L={C.MIN_ROWS_L};MIN_DAYS_L={C.MIN_DAYS_L};"
                     f"MIN_ALLPERP_L={C.MIN_ALLPERP_L};desk_phi={XS.FUNDING_PHI_8H};readaud_hi_lo={F.DECILE_HI},{F.DECILE_LO};TRADFI={','.join(FDC.TRADFI)}"}


def part_pins() -> dict:
    from . import later as L

    now = pins()
    diff = sorted(k for k in set(now) | set(L.PINS) if now.get(k) != L.PINS.get(k))
    return _save("pins", {"later.PINS equal the code at the premise": not diff}, {"pins": now, "diff": diff})


def merge() -> dict:
    parts = {p: C.load(f"premise_{p}.json") for p in PARTS}
    checks = {f"{p}.{k}": v for p, x in parts.items() for k, v in x["checks"].items()}
    out = {"all_pass": all(checks.values()), "checks": checks, "parts": list(PARTS),
           "inputs": {"allperp_manifest": parts["repro"]["R1"]["manifest"], "eligible_sha256": parts["repro"]["R1"]["eligible_sha256"],
                      "bn_origins_sha256": parts["repro"]["R4"]["bn_origins_sha256"], "dbt_rows_sha256": parts["repro"]["R5"]["dbt_rows_sha256"],
                      "er_fund_sha256": parts["repro"]["R6"]["er_fund_sha256"]}}
    C.save("premise.json", out)
    C.log("premise all_pass", out["all_pass"], sum(checks.values()), "/", len(checks))
    return out


FN = {"repro": part_repro, "qa": part_qa, "null": part_null, "pilot": part_pilot, "pins": part_pins, "merge": merge}

if __name__ == "__main__":
    for p in sys.argv[1:] or [*PARTS, "merge"]:
        FN[p]()
        gc.collect()
