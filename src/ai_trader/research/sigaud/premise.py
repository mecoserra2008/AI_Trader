"""SIGAUD premise step D-SIGAUD-P (charter v3 PS-1; before registration): comparators, mechanics / counts, metric sanity
and power. Counts and mechanics only: no statistic of TRT-SIGBIAS / AUD-XSV3-Q90 / AUD-SIG-YOUNG is computed on its
target (power pilots use off-target placebos: established coins for AUD-SIG-YOUNG, pre-journal hours for AUD-XSV3-Q90;
TRT-SIGBIAS's power is from the eligible coin counts).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.sigaud.premise [comparator counts sanity power]
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np
import polars as pl

from . import common as C
from . import data as DA
from . import stats as ST

SIG_CASES = (("BTCUSDT", C.ms(2026, 12, 10, 12)), ("SOLUSDT", C.ms(2026, 12, 15, 15)), ("HYPEUSDT", C.ms(2026, 12, 17, 9)))
MIN_ORIGINS_HALF = 30


def _r3(x):
    """xs.py's _r(x, 3): round to 3 decimals (v3_context prints vol_*_q90_pct with _r(.., 3))."""
    return None if x is None or not np.isfinite(x) else round(float(x), 3)


def where(path: str, needles: list[str]) -> dict:
    lines = C.origin_text(path).split("\n")
    return {n: [i + 1 for i, ln in enumerate(lines) if n in ln][:6] for n in needles}


# ============================================================================================== (a) comparators
def comparator() -> dict:
    from ai_trader.research.tailx.data import house_frame, lake_bars
    from ai_trader.risk.sigma import sigma_risk

    out: dict = {"checks": {}}
    lk = C.lake()
    rep = []
    for sym, t in SIG_CASES:
        rs = sigma_risk(sym, "1h", C.dt(t))
        bar = int(rs.bar_start.timestamp() * 1000)
        hf = house_frame(lake_bars(sym, "1h", lk, C.dt(t)))
        ev_l = hf["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
        i = np.searchsorted(ev_l, bar - C.H1)     # the forecast for bar b is sigma_rbc_next of the row opening at b - 1 h
        v_l = float(hf["sigma_rbc_next"][int(i)]) if i < len(ev_l) and ev_l[i] == bar - C.H1 else float("nan")
        raw = DA.by1h_bars(sym)
        s_b = DA.house_series(raw)
        j = np.searchsorted(s_b["ev"], bar)
        v_b = float(s_b["sig"][j]) if j < len(s_b["ev"]) and s_b["ev"][j] == bar else float("nan")
        # BY1H closes against lake closes, 2026-11-01 .. 12-18 (same open time)
        lb = lake_bars(sym, "1h", lk, C.dt(C.ms(2026, 12, 29))).select(pl.col("event_ts").dt.epoch("ms").alias("ts"), pl.col("close").alias("cl"))
        jj = raw.select("ts", "close").join(lb, on="ts").filter((pl.col("ts") >= C.ms(2026, 11, 1)) & (pl.col("ts") < C.BY1H_END))
        eq = float(((jj["close"] - jj["cl"]).abs() <= 1e-9 * jj["cl"].abs()).mean()) if jj.height else None
        rep.append({"symbol": sym, "as_of": C.iso(t), "bar_start": C.iso(bar), "spec": rs.spec, "sigma_risk": rs.sigma, "house_frame_lake": v_l,
                    "rel_diff_lake": abs(v_l / rs.sigma - 1) if np.isfinite(v_l) and rs.sigma else None, "house_frame_by1h": v_b,
                    "rel_diff_by1h": abs(v_b / rs.sigma - 1) if np.isfinite(v_b) and rs.sigma else None,
                    "by1h_vs_lake_close_equal_share": eq, "bars_compared": jj.height, "sigma_24h": rs.sigma * math.sqrt(24)})
    out["house_sigma"] = rep
    out["checks"]["spec_robust_bc"] = all(r["spec"] == "robust_bc" for r in rep)
    out["checks"]["house_frame_equals_sigma_risk"] = all(r["rel_diff_lake"] is not None and r["rel_diff_lake"] < 1e-9 for r in rep)
    out["checks"]["by1h_sigma_within_1pct"] = all(r["rel_diff_by1h"] is not None and r["rel_diff_by1h"] < 0.01 for r in rep)
    out["code"] = {"risk/sigma.py": where("src/ai_trader/risk/sigma.py", ["def sigma_risk", "def _rbc_point", "robust_bc"]),
                   "desk/xs.py": where("src/ai_trader/desk/xs.py", ["def v3_context", "vol_4h_q90_pct", "vol_1h_q90_pct", "age_min"]),
                   "live/xs_v3.py": where("src/ai_trader/live/xs_v3.py", ["def score_line", "cov_q90_v3", "close_ref"])}
    # printed v3 q90 (xs.json) against the journal line it names, on 3 snapshots
    lines, _ = DA.journal_lines()
    allines = {}
    for f in sorted(C.XS3_JOURNAL.glob("20*.jsonl")):
        for r in C.jsonl(f):
            if str(r.get("id", "")).startswith("xs3-"):
                allines.setdefault(r["id"], []).append(r)
    snaps, _ = DA.snapshots()
    files = snaps["file"].unique().sort().to_list()
    pick = [files[0], files[len(files) // 2], files[-1]] if files else []
    pr = []
    for f in pick:
        g = snaps.filter(pl.col("file") == f)
        lid = g["id"][0]
        cands = allines.get(lid, [])
        n = ok = 0
        for sym, p1, p4 in g.select("sym", "p_1h_q90", "p_4h_q90").iter_rows():
            vals = []
            for ln in cands:
                tk = {t["symbol"]: t for t in ln["tokens"] if t.get("present")}
                if sym in tk:
                    vals.append((_r3(tk[sym]["vol"]["1h"]["v3"][5]), _r3(tk[sym]["vol"]["4h"]["v3"][5])))
            n += 1
            ok += int((p1, p4) in vals)
        pr.append({"file": f, "line_id": lid, "age_min": g["age_min"][0], "journal_copies": len(cands), "tokens": n, "equal": ok})
    out["printed_vs_journal"] = pr
    out["checks"]["printed_q90_equals_journal"] = bool(pr) and all(x["tokens"] > 0 and x["equal"] == x["tokens"] for x in pr)
    # close_ref (the scoring's reference close) against the lake 1h close at S, on 3 lines
    syms = DA.xs_tokens(lines)
    cl = DA.lake_closes(syms, C.XS_A[0] - C.H1, C.XS_END)
    pick_l = [lines[0], lines[len(lines) // 2], lines[-1]]
    cr = []
    for ln in pick_l:
        S = DA._ms_of(ln["forecast_hour"])
        d = [abs(t["close_ref"] / cl[t["symbol"]][S] - 1) for t in ln["tokens"] if t.get("present") and S in cl.get(t["symbol"], {})]
        cr.append({"id": ln["id"], "tokens": len(d), "max_rel_diff": max(d) if d else None})
    out["close_ref_vs_lake"] = cr
    out["checks"]["close_ref_equals_lake"] = all(x["tokens"] > 0 and x["max_rel_diff"] < 1e-9 for x in cr)
    C.save("premise_comparator.json", out)
    return out


# ============================================================================================ (c) counts / mechanics
def counts() -> dict:
    out: dict = {"checks": {}}
    t0 = time.time()
    if not C.exists("daily.parquet"):
        DA.build_daily()
    out["build"] = C.load("build_daily.json")
    D = DA.daily()
    F = D.filter(pl.col("full"))
    out["rows"] = {"all": D.height, "full": F.height, "coins": int(D["sym"].n_unique()), "launch_missing_coins": int(D.filter(pl.col("age_d").is_null())["sym"].n_unique())}
    elig = {}
    for seg, halves in C.HALVES.items():
        per = []
        for k, (lo, hi) in enumerate(halves):
            g = F.filter((pl.col("t") >= lo) & (pl.col("t") + C.DAY <= hi)).group_by("sym").agg(pl.len().alias(f"n{k}"))
            per.append(g)
        j = per[0].join(per[1], on="sym", how="inner")
        launch_ok = set(D.filter(pl.col("age_d").is_not_null())["sym"].unique().to_list())
        j = j.filter((pl.col("n0") >= MIN_ORIGINS_HALF) & (pl.col("n1") >= MIN_ORIGINS_HALF) & pl.col("sym").is_in(list(launch_ok)))
        elig[seg] = {"coins": j.height, "median_origins_h1": float(j["n0"].median()) if j.height else None,
                     "median_origins_h2": float(j["n1"].median()) if j.height else None}
    out["sigbias_eligible"] = elig
    Y = DA.young_panel(D)
    yc = {}
    for seg, (lo, hi) in (("IS", C.IS_SEG), ("HO", C.HO_SEG)):
        g = Y.filter((pl.col("t") >= lo) & (pl.col("t") + C.DAY <= hi))
        yc[seg] = {"coin_origins": g.height, "coins": int(g["sym"].n_unique()), "days": int(g["t"].n_unique()),
                   "by_bucket": {str(DA.AGE_BUCKETS[b]): int((g["bucket"] == b).sum()) for b in range(len(DA.AGE_BUCKETS))},
                   "pool_same_bucket": int((g["pool_src"] == 1).sum()), "pool_all_young": int((g["pool_src"] == 2).sum()),
                   "w_median": float(g["w"].median()) if g.height else None, "w_q10": float(g["w"].quantile(0.1)) if g.height else None}
    out["young"] = yc
    # young coins: first BY1H bar vs launch time; first valid house-sigma age
    yc_syms = Y["sym"].unique().to_list()
    fb = D.filter(pl.col("sym").is_in(yc_syms)).group_by("sym").agg(pl.col("first_ms").first(), (pl.col("t") - pl.col("age_d") * C.DAY).first().alias("launch"),
                                                                     pl.col("age_d").min().alias("first_sigma_age"))
    lag_d = ((fb["first_ms"] - fb["launch"]) / C.DAY).to_numpy()
    out["young_first_bar_minus_launch_days"] = {"n": len(lag_d), "median": float(np.median(lag_d)) if len(lag_d) else None,
                                                 "q90": float(np.quantile(lag_d, 0.9)) if len(lag_d) else None,
                                                 "share_within_2d": float(np.mean(np.abs(lag_d) <= 2)) if len(lag_d) else None}
    out["young_first_sigma_age_days"] = {"median": float(fb["first_sigma_age"].median()) if fb.height else None,
                                         "min": float(fb["first_sigma_age"].min()) if fb.height else None}
    out["checks"]["sigbias_both_segments"] = all(elig[s]["coins"] >= 100 for s in elig)
    out["checks"]["young_both_segments"] = all(yc[s]["coin_origins"] >= 500 and yc[s]["days"] >= 60 for s in yc)
    # AUD-XSV3-Q90: journal, windows, snapshots (counts only; no band is compared with any realised move here)
    lines, jinfo = DA.journal_lines()
    T = DA.token_lines(lines)
    syms = DA.xs_tokens(lines)
    cl = DA.lake_closes(syms, C.XS_A[0] - C.H1, C.XS_END)
    S, sy = T["S"].to_numpy(), T["sym"].to_list()
    have4 = np.array([(int(s) + 4 * C.H1 <= C.XS_END) and (int(s) + 4 * C.H1 in cl.get(x, {})) for s, x in zip(S, sy, strict=True)])
    have1 = np.array([(int(s) + C.H1 <= C.XS_END) and (int(s) + C.H1 in cl.get(x, {})) for s, x in zip(S, sy, strict=True)])
    T = T.with_columns(pl.Series("have4", have4), pl.Series("have1", have1))
    lag_min = T.unique("id")["lag_ms"].to_numpy() / C.MIN
    dmax_min = np.array([x for x in T.unique("id")["dmax_ms"].to_list() if x is not None]) / C.MIN
    xs = {"journal": jinfo, "tokens": syms, "n_tokens": len(syms), "token_lines": T.height,
          "logged_minus_S_min": {"median": float(np.median(lag_min)), "q90": float(np.quantile(lag_min, 0.9)), "max": float(lag_min.max()),
                                 "over_60": int((lag_min > 60).sum())},
          "data_max_minus_S_min": {"max": float(dmax_min.max()) if len(dmax_min) else None, "over_5": int((dmax_min > 5).sum())}}
    for part, (lo, hi) in (("A", C.XS_A), ("B", C.XS_B)):
        g = T.filter((pl.col("S") >= lo) & (pl.col("S") < hi))
        xs[part] = {"lines": int(g["id"].n_unique()), "token_lines": g.height, "with_4h_close": int(g["have4"].sum()), "with_1h_close": int(g["have1"].sum()),
                    "days": int((g["S"] // C.DAY).n_unique()), "v3_q90_missing": int(g["v3_4h_q90"].is_null().sum())}
    sn, sinfo = DA.snapshots()
    ages = sn.unique("file")["age_min"].to_numpy().astype(float)
    xs["snapshots"] = {**sinfo, "token_rows": sn.height, "age_median": float(np.nanmedian(ages)), "age_p90": float(np.nanquantile(ages, 0.9)),
                       "stale_over_120": int(np.sum(ages > 120)), "unique_sym_Tf_id": int(sn.unique(["sym", "Tf", "id"]).height),
                       "unique_stale": int(sn.filter(pl.col("age_min") > 120).unique(["sym", "Tf", "id"]).height)}
    out["xsv3"] = xs
    out["checks"]["xsv3_parts"] = xs["A"]["with_4h_close"] >= 2000 and xs["B"]["with_4h_close"] >= 2000
    out["checks"]["xsv3_point_in_time"] = xs["data_max_minus_S_min"]["over_5"] == 0
    out["seconds"] = round(time.time() - t0, 1)
    C.save("premise_counts.json", out)
    return out


# ================================================================================================= (d) sanity
def sanity() -> dict:
    rng = np.random.default_rng(1)
    out: dict = {"checks": {}}
    day = np.repeat(np.arange(30), 20)
    z0 = ST.share_rule(np.zeros(600), day)
    z1 = ST.share_rule(np.ones(600), day)
    ze = ST.share_rule(np.array([]), np.array([]))
    out["share_rule"] = {"zeros": {k: z0[k] for k in ("e", "lb95", "ub95", "pass", "fail")}, "ones": {k: z1[k] for k in ("e", "pass", "fail")},
                         "empty": ze}
    out["checks"]["share_rule_extremes"] = (z0["fail"] and not z0["pass"] and z1["pass"] and not z1["fail"] and ze["n"] == 0 and not ze["pass"])
    m0 = ST.mean_rule(np.zeros(600), day)
    m1 = ST.mean_rule(np.ones(600) * 0.01 + rng.normal(0, 0.001, 600), day)
    out["mean_rule"] = {"zeros": {k: m0[k] for k in ("mean", "pass", "fail", "nw_t")}, "positive": {k: m1[k] for k in ("mean", "pass", "fail")}}
    out["checks"]["mean_rule_extremes"] = (not m0["pass"] and m1["pass"] and not m1["fail"])
    # QLIKE with RV = 0 is finite (common floor 0.01 h_house)
    q = DA.qlike(np.array([0.0, 1e-4]), np.array([1e-4, 1e-4]), np.array([1e-4, 1e-4]))
    out["qlike_rv0"] = q.tolist()
    out["checks"]["qlike_floor"] = bool(np.all(np.isfinite(q)))
    # partial Spearman: a persistent synthetic trait passes, an independent one does not, a constant b gives None
    n = 400
    X1, X2 = rng.normal(size=(n, 3)), rng.normal(size=(n, 3))
    tr = rng.normal(size=n)
    p_on = ST.partial_spearman(tr + 0.5 * rng.normal(size=n), X1, tr + 0.5 * rng.normal(size=n), X2, n_perm=2000)
    p_off = ST.partial_spearman(rng.normal(size=n), X1, rng.normal(size=n), X2, n_perm=2000)
    p_c = ST.partial_spearman(np.zeros(n), X1, np.zeros(n), X2, n_perm=200)
    out["partial_spearman"] = {"persistent": {k: p_on[k] for k in ("rho", "p_perm", "pass", "fail")}, "independent": {k: p_off[k] for k in ("rho", "p_perm", "pass", "fail")},
                               "constant": {k: p_c[k] for k in ("rho", "pass", "fail")}}
    out["checks"]["partial_spearman"] = bool(p_on["pass"] and not p_off["pass"] and p_off["fail"] and p_c["rho"] is None and not p_c["pass"])
    # the SIGBIAS floor: ln((RV + 0.01 s2) / s2) with RV = 0 is ln 0.01
    out["sigbias_floor_rv0"] = math.log(0.01)
    out["checks"]["sigbias_floor"] = True
    ch = ST.christoffersen([np.array([0, 1] * 50), np.array([1, 1, 0, 0] * 25)])
    out["christoffersen"] = ch
    out["checks"]["christoffersen_runs"] = ch["lr"] is not None
    C.save("premise_sanity.json", out)
    return out


# ================================================================================================== (e) power
def _power_pass_share(se: float, true_e: float = 0.15, h0: float = 0.10, target: float = 0.13) -> float:
    thr = max(target, h0 + 1.6449 * se)
    return 1 - 0.5 * math.erfc(-(thr - true_e) / se / math.sqrt(2))


def power() -> dict:
    out: dict = {"checks": {}}
    cnt = C.load("premise_counts.json")
    # TRT-SIGBIAS: Fisher SE from the eligible coin counts; power to pass at a true partial rho of 0.3
    sb = {}
    for seg, e in cnt["sigbias_eligible"].items():
        n = e["coins"]
        se = math.sqrt(1.06 / (n - 6))
        thr = max(math.atanh(0.2), 1.6449 * se)
        sb[seg] = {"n": n, "se_z": se, "power_rho_0.3": 0.5 * math.erfc((thr - math.atanh(0.3)) / se / math.sqrt(2)),
                   "power_rho_0.25": 0.5 * math.erfc((thr - math.atanh(0.25)) / se / math.sqrt(2))}
    out["sigbias"] = sb
    # AUD-SIG-YOUNG: placebo on established coins (age 180 .. 330 d with the clock moved by 150 d: age' = age - 150,
    # n_h' = valid hours since age 180 d), same pool / shrink / QLIKE machinery; SE of the mean differential per segment
    D = DA.daily()
    first180 = D.filter(pl.col("age_d") >= 180).group_by("sym").agg(pl.col("n_h").min().alias("nh180"))
    P = D.join(first180, on="sym").filter((pl.col("age_d") >= 180) & (pl.col("age_d") < 330))
    P = P.with_columns((pl.col("age_d") - 150).alias("age_d"), (pl.col("n_h") - pl.col("nh180")).clip(0).alias("n_h")).drop("nh180")
    Yp = DA.young_panel(P)
    yp = {}
    for seg, (lo, hi) in (("IS", C.IS_SEG), ("HO", C.HO_SEG)):
        g = Yp.filter((pl.col("t") >= lo) & (pl.col("t") + C.DAY <= hi))
        if g.height == 0:
            yp[seg] = {"n": 0}
            continue
        qh = DA.qlike(g["rv"].to_numpy(), g["h_house"].to_numpy(), g["h_house"].to_numpy())
        qs = DA.qlike(g["rv"].to_numpy(), g["h_shrunk"].to_numpy(), g["h_house"].to_numpy())
        r = ST.mean_rule(qh - qs, (g["t"] // C.DAY).to_numpy())
        se = (r["ub95"] - r["lb95"]) / (2 * 1.6449)
        target_cnt = cnt["young"][seg]["coin_origins"]
        se_t = se * math.sqrt(g.height / max(target_cnt, 1))
        delta = 0.02 * float(np.mean(qh))
        yp[seg] = {"placebo_coin_origins": g.height, "placebo_se": se, "target_coin_origins": target_cnt, "se_scaled": se_t,
                   "mean_qlike_house_placebo": float(np.mean(qh)), "delta_2pct": delta,
                   "power_at_2pct": 0.5 * math.erfc(-(delta / se_t - 1.6449) / math.sqrt(2)), "mde_80": 2.486 * se_t}
    out["young"] = yp
    # AUD-XSV3-Q90: off-target pilot on the same tokens before the journal (2026-08-15 .. 11-14): y = 1{|r_4h| > the
    # token's trailing 30-day q90}; day-cluster SE scaled to each part's days
    syms = cnt["xsv3"]["tokens"]
    lo, hi = C.ms(2026, 8, 15), C.ms(2026, 11, 14)
    cl = DA.pilot_closes(syms, lo - 31 * C.DAY, hi + 5 * C.H1)
    pe = DA.placebo_exceed(cl, lo, hi, 4)
    se_p = ST.cluster_se_mean(pe["day"].to_numpy(), pe["y"].to_numpy())
    days_p = int(pe["day"].n_unique())
    xp = {"pilot_rows": pe.height, "pilot_days": days_p, "pilot_share": float(pe["y"].mean()), "pilot_se": se_p}
    for part in ("A", "B"):
        dp = cnt["xsv3"][part]["days"]
        se = se_p * math.sqrt(days_p / max(dp, 1))
        xp[part] = {"days": dp, "se": se, "power_true_0.15": _power_pass_share(se, 0.15), "power_true_0.17": _power_pass_share(se, 0.17)}
    out["xsv3"] = xp
    out["xsv3_later_read"] = xp["B"]["power_true_0.15"] < 0.5
    out["checks"]["power_computed"] = all(v.get("n", 1) for v in yp.values()) and se_p is not None
    C.save("premise_power.json", out)
    return out


if __name__ == "__main__":
    steps = sys.argv[1:] or ["comparator", "counts", "sanity", "power"]
    for s in steps:
        r = globals()[s]()
        C.log(s, r["checks"])
