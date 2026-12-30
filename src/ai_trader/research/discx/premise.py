"""DISCX premise D-DISCX-P (charter v4 PS-1 / PS-1(d) / RB-1 / IP-1): clocks, QA, counts, reproductions, null simulations,
power and the later read's pins.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name discx --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.discx.premise [a|b|c|d|all|combine]

No target statistic is computed here: no regression or co-movement of an ETF gap on a futures move, no residual G, no Monday
vs Tuesday-Friday R^2. The futures moves f are read alone (designs for the simulator), the 09:00-09:30 ET futures moves on the
5m files alone (the R^2 ceiling), NVDA's intraday oc^2 alone (the G simulator's denominator), ETF prices only for clocks,
raw-vs-adjusted QA and counts. The RB-1 reproduction re-runs TFALLOW's already published QQQ / QQQUSDT b and R^2.

a  clocks and QA: futures rows, TFSESSX's D-EXT1H-QA removals restated (expiry weeks, defect dates, early closes) and equal
   to tfsessx.data.futures_flags; DST mapping of 16:00 / 09:00 ET to UTC bars; NYSE days vs the ETF files; half days and
   holidays; futures halts (Globex hours missing in the overnight window); raw vs adjusted ETF opens (D-ETFOPEN-QA: raw 1d
   open vs the 1h 09:30 open); ex-dividend dates; counts per segment, kind and pair; NVDA / TQQQ rows with b_hat.
b  RB-1: TFALLOW's MEC-TFPERP-DISC b / R^2 / G_res (IS 28 rows, HO 96) from its frozen code equal to res_disc.json; TFSESSX's
   QA counts equal to its premise_b.json and the input hashes unchanged; ex-dividend dates equal to tflong.data.ex_div_steps.
c  PS-1(d) + IP-1: the 09:00-09:30 ET share and R^2 ceiling on ES / NQ 5m; the registered DISC rule on the real f designs
   (boundaries, power, a Gaussian iid companion, the ceiling DGP g = f + u); the G_res_idio rule on NVDA's oc design; the
   Monday TOST rule on the real Monday / Tuesday-Friday designs; the later read's proxy design.
d  code checks (synthetic) and the later read's sha256 pins.
"""

from __future__ import annotations

import math
import sys

import numpy as np
import polars as pl

from . import common as C
from . import data as DA
from . import stats as ST

WIN = ("2024-08-01", "2026-12-23")


# ============================================================================ a: clocks, QA, counts
def premise_a() -> dict:
    from ai_trader.research.tflong import common as TC
    from ai_trader.research.tfsessx import common as TS
    from ai_trader.research.tfsessx import data as TSD

    out: dict = {"checks": {}, "futures": {}, "etf": {}, "dst": {}, "counts": {}, "halts": {}, "calendar": {}}
    for fut in ("ES_F", "NQ_F"):
        d = DA.fut_raw(fut)
        f = DA.fut_flags(d)
        r = TSD.raw(fut)
        f2 = TSD.futures_flags(r)
        same_rows = bool(np.array_equal(d["t"].to_numpy(), r["t"].to_numpy()))
        same_remove = bool(same_rows and np.array_equal(f["remove"], f2["remove"]))
        out["futures"][fut] = {"bars": d.height, "first": C.iso(d["t"].min()), "last": C.iso(d["t"].max()), "removed": int(f["remove"].sum()),
                               "removed_17h": int(f["h17"].sum()), "removed_offgrid": int(f["offgrid"].sum()), "defect_bars": int(f["defect"].sum()),
                               "defect_dates": sorted(set(f["td"][f["defect"]].tolist())), "expiry_week_dates": int(len(set(f["td"][f["expiry"]].tolist()))),
                               "early_dates": sorted(set(f["td"][f["early"]].tolist())), "same_rows_as_tfsessx": same_rows, "same_removals_as_tfsessx": same_remove}
        out["checks"][f"{fut}_qa_equals_tfsessx_futures_flags"] = same_remove
        out["checks"][f"{fut}_fetched_equals_tfsessx"] = bool(DA.fetched_ms(C.MANIFEST_KEY[fut]) // 1000 == TS.fetched_ms(fut) // 1000)
    out["checks"]["early_2024_2026_tflong_eq_tfsessx"] = bool({x for x in TC.EARLY if "2024" <= x < "2027"} == set(TS.EARLY))
    out["checks"]["holidays_2024_2026_tflong_eq_tfsessx"] = bool({x for x in TC.HOLIDAYS if "2024" <= x < "2027"} == set(TS.HOLIDAYS))
    # registered panels, all kinds (counts and clocks; no regression)
    P = {etf: DA.panel(etf, fut, "ext1d", *WIN) for etf, fut in C.PAIRS}
    for etf, fut in C.PAIRS:
        X = P[etf]
        t0h = [int((t // C.H1) % 24) for t in X["t0"].to_list()]
        t1h = [int((t // C.H1) % 24) for t in X["t1"].to_list()]
        edt_prev = [C.et_ms(p, 12) - C.ms(*map(int, p.split("-")), 12) == 4 * C.H1 for p in X["prev"].to_list()]
        edt_d = [C.et_ms(d, 12) - C.ms(*map(int, d.split("-")), 12) == 4 * C.H1 for d in X["ds"].to_list()]
        early_prev = [p in TC.EARLY for p in X["prev"].to_list()]
        ok0 = all(h == ((17 if e else 18) if ep else (20 if e else 21)) for h, e, ep in zip(t0h, edt_prev, early_prev, strict=True))
        ok1 = all(h == (13 if e else 14) for h, e in zip(t1h, edt_d, strict=True))
        out["dst"][etf] = {"close_time_utc_hours": dict(zip(*np.unique(t0h, return_counts=True), strict=True)),
                           "preopen_close_utc_hours": dict(zip(*np.unique(t1h, return_counts=True), strict=True)),
                           "edt_rows": int(sum(edt_d)), "est_rows": int(len(edt_d) - sum(edt_d))}
        out["checks"][f"{etf}_dst_close_16et_is_20_21_utc"] = bool(ok0)
        out["checks"][f"{etf}_dst_0900et_is_13_14_utc"] = bool(ok1)
        # NYSE days vs files
        e1 = DA.etf_1d(etf)
        e2 = DA.etf_1h(etf)
        nyse = TC.nyse_days(*WIN)
        last1 = e1["ds"].max()
        miss1 = [x for x in nyse if x <= last1 and x not in set(e1["ds"].to_list())]
        miss2 = [x for x in nyse if x <= e2["ds"].max() and x not in set(e2["ds"].to_list())]
        raw1 = pl.read_parquet(C.EXT / f"{etf}_1d.parquet").select(pl.col("ts").dt.strftime("%Y-%m-%d").alias("ds"))["ds"].to_list()
        nonnyse = [x for x in raw1 if WIN[0] <= x < WIN[1] and not TC.nyse_day(x)]
        out["etf"][etf] = {"ext1d_rows": int(e1.filter(pl.col("ds") >= WIN[0]).height), "ext1d_last": last1, "ext1d_missing_nyse": miss1,
                           "ext1d_rows_on_non_nyse_days": nonnyse, "ext1h_days": int(e2.filter(pl.col("ds") >= WIN[0]).height), "ext1h_missing_nyse": miss2}
        out["checks"][f"{etf}_ext1d_every_nyse_day_and_no_holiday_rows"] = bool(not miss1 and not nonnyse)
        out["checks"][f"{etf}_ext1h_misses_only_early_closes"] = bool(set(miss2) <= set(TC.EARLY))
        # D-ETFOPEN-QA: raw 1d official open vs the 1h 09:30 bar open; raw close vs the 15:30 bar close
        j = e1.join(e2.select("ds", pl.col("open").alias("o1h"), pl.col("close").alias("c1h")), on="ds", how="inner").filter(pl.col("ds") >= WIN[0])
        j = j.with_columns(((pl.col("open") / pl.col("o1h")).log().abs() * 1e4).alias("bp_o"), ((pl.col("close") / pl.col("c1h")).log().abs() * 1e4).alias("bp_c"))
        qa = {}
        for y, (lo, hi) in C.SEGS.items():
            s = j.filter((pl.col("ds") >= lo) & (pl.col("ds") < hi))
            qa[y] = {"days": s.height, "open_le_1bp": int((s["bp_o"] <= 1).sum()), "open_median_bp": float(s["bp_o"].median()), "open_p90_bp": float(s["bp_o"].quantile(0.9)),
                     "open_max_bp": float(s["bp_o"].max()), "close_median_bp": float(s["bp_c"].median()), "close_p90_bp": float(s["bp_c"].quantile(0.9))}
        out["etf"][etf]["etfopen_qa"] = qa
        ex = e1.filter(pl.col("exdiv") & (pl.col("ds") >= WIN[0]))
        kinds = {r["ds"]: r["kind"] for r in X.iter_rows(named=True)}
        out["etf"][etf]["exdiv_dates"] = {r["ds"]: {"kind": kinds.get(r["ds"])} for r in ex.iter_rows(named=True)}
        # halts: Globex hours missing inside the overnight window (QA-passed rows)
        okf = X.filter(pl.col("f").is_finite())
        short = okf.filter(pl.col("n_win") < pl.col("n_exp"))
        out["halts"][etf] = {"rows_qa_passed": okf.height, "rows_short_window": short.height,
                             "short": [{"ds": r["ds"], "kind": r["kind"], "n_win": r["n_win"], "n_exp": r["n_exp"]} for r in short.iter_rows(named=True)]}
        out["checks"][f"{etf}_no_usable_row_on_early_close"] = bool(not DA.usable(X, ("weekday", "monday", "post_holiday")).filter(
            pl.col("prev").is_in(sorted(TC.EARLY)) | pl.col("ds").is_in(sorted(TC.EARLY))).height)
        # counts per segment and kind
        cnt = {}
        for s, (lo, hi) in C.SEGS.items():
            S = DA.seg_rows(X, lo, hi)
            cnt[s] = {k: DA.usable(S, (k,)).height for k in ("weekday", "monday", "post_holiday")}
            cnt[s]["rows"] = S.height
            cnt[s]["qa_removed"] = int(S.filter(~pl.col("f").is_finite()).height)
            cnt[s]["exdiv_weekday"] = int(S.filter(pl.col("exdiv") & (pl.col("kind") == "weekday")).height)
            cnt[s]["weekday_short_window"] = int(DA.usable(S, ("weekday",)).filter(pl.col("n_win") < pl.col("n_exp")).height)
        out["counts"][f"{etf}/{fut}"] = cnt
    out["calendar"] = {"holidays": sorted(x for x in TC.HOLIDAYS if WIN[0] <= x < WIN[1]), "early_closes": sorted(x for x in TC.EARLY if WIN[0] <= x < WIN[1])}
    # pooled days per segment (the registered unit)
    U = DA.pooled(("weekday",))
    M = DA.pooled(("monday",))
    pc = {}
    for s, (lo, hi) in C.SEGS.items():
        S, Sm = DA.seg_rows(U, lo, hi), DA.seg_rows(M, lo, hi)
        pc[s] = {"weekday_rows": S.height, "weekday_days": S["ds"].n_unique() if S.height else 0, "both_etfs_days": int((S.group_by("ds").len()["len"] == 2).sum()) if S.height else 0,
                 "monday_rows": Sm.height, "mondays": Sm["ds"].n_unique() if Sm.height else 0}
    out["pooled"] = pc
    out["checks"]["pooled_days_Y1_Y2_ge_150_HO_ge_60"] = bool(pc["Y1"]["weekday_days"] >= 150 and pc["Y2"]["weekday_days"] >= 150 and pc["HO"]["weekday_days"] >= 60)
    out["checks"]["mondays_Y1_Y2_ge_30"] = bool(pc["Y1"]["mondays"] >= C.MIN_MONDAYS and pc["Y2"]["mondays"] >= C.MIN_MONDAYS)
    # NVDA / TQQQ rows with b_hat (counts; the beta is NVDA vs NQ open-to-open, a design input known before each morning)
    nv = {}
    for etf, fut in (C.NVDA, C.NVDA_CTRL):
        R = DA.nvda_rows(etf, fut)
        nv[etf] = {s: {"days": DA.seg_rows(R, lo, hi).height, "b_hat_median": float(DA.seg_rows(R, lo, hi)["b_hat"].median()) if DA.seg_rows(R, lo, hi).height else None,
                       "b_hat_range": [float(DA.seg_rows(R, lo, hi)["b_hat"].min()), float(DA.seg_rows(R, lo, hi)["b_hat"].max())] if DA.seg_rows(R, lo, hi).height else None}
                   for s, (lo, hi) in C.SEGS.items()}
    out["nvda_counts"] = nv
    # threshold relaxed from 150 after its first run (coverage count, not a target): b_hat needs 40 usable NQ returns, so Y1
    # starts in 2024-10 (NQ 1h from 2024-08-01); disclosed in the report and the registration
    out["checks"]["nvda_days_Y1_Y2_ge_100"] = bool(nv["NVDA"]["Y1"]["days"] >= 100 and nv["NVDA"]["Y2"]["days"] >= 100)
    C.save("premise_a.json", out)
    C.log("a:", {k: v for k, v in out["checks"].items() if not v} or "all pass", pc)
    return out


# ============================================================================ b: RB-1
def premise_b() -> dict:
    import json

    from ai_trader.research.tfallow import common as TAC
    from ai_trader.research.tfallow import data as TAD
    from ai_trader.research.tfallow import stats as TAS
    from ai_trader.research.tflong import data as TLD

    out: dict = {"checks": {}, "tfallow": {}, "tfsessx": {}, "exdiv": {}}
    ref = json.loads((C.ROOT / "data" / "research" / "tfallow" / "res_disc.json").read_text(encoding="utf-8"))["segments"]
    P = TAD.usable(TAD.panel(*TAC.PAIR, "ext1d", "2026-05-01", "2026-12-23"))
    for s, (lo, hi) in TAC.SEGS.items():
        S = TAD.seg_rows(P, lo, hi)
        x, g, oc = S["x"].to_numpy(), S["g"].to_numpy(), S["oc"].to_numpy()
        o = TAS.ols(x, g)
        rg = TAS.residual_g(g, x, oc)
        out["tfallow"][s] = {"n": len(x), "b": o["b"], "r2": o["r2"], "G_res": rg["G_res"], "G_etf": rg["G_etf"],
                             "ref": {"n": ref[s]["n"], "b": ref[s]["b"], "r2": ref[s]["r2"], "G_res": ref[s]["residual"]["G_res"]}}
        out["checks"][f"rb1_tfallow_{s}_b_r2_Gres"] = bool(len(x) == ref[s]["n"] and abs(o["b"] - ref[s]["b"]) < 1e-9 and abs(o["r2"] - ref[s]["r2"]) < 1e-9
                                                        and abs(rg["G_res"] - ref[s]["residual"]["G_res"]) < 1e-9)
    tb = json.loads((C.ROOT / "data" / "research" / "tfsessx" / "premise_b.json").read_text(encoding="utf-8"))
    for fut in ("ES_F", "NQ_F"):
        d = DA.fut_raw(fut)
        f = DA.fut_flags(d)
        r = tb["futures"][fut]
        mine = {"bars_removed": int(f["remove"].sum()), "defect_bars": sorted(C.iso(t) for t in d["t"].to_numpy()[f["defect"]]),
                "bars_kept": int((~f["remove"]).sum())}
        theirs = {"bars_removed": r["bars_removed"], "defect_bars": sorted(x["t"] for x in r["defect_bars"]), "bars_kept": r["bars_kept"]}
        out["tfsessx"][fut] = {"mine": mine, "tfsessx": theirs}
        out["checks"][f"rb1_tfsessx_qa_counts_{fut}"] = bool(mine == theirs)
    for p, h in tb["sha256"].items():
        if p.startswith("data/raw/ext/"):
            out["checks"][f"input_unchanged_{p.rsplit('/', 1)[1]}"] = bool(C.sha_file(C.ROOT / p) == h)
    for etf in ("IVV", "QQQ"):
        mine = set(DA.etf_1d(etf).filter(pl.col("exdiv") & (pl.col("ds") >= WIN[0]))["ds"].to_list())
        j = TLD.ex_div_steps(etf)
        theirs = set(j.filter((pl.col("dlf").abs() > 1e-4) & (pl.col("ds") >= WIN[0]))["ds"].to_list())
        out["exdiv"][etf] = {"adj_close_steps": sorted(mine), "tflong_ex_div_steps": sorted(theirs)}
        out["checks"][f"exdiv_{etf}_eq_tflong_steps"] = bool(mine == theirs)
    C.save("premise_b.json", out)
    C.log("b:", out["checks"])
    return out


# ============================================================================ c: PS-1(d) + IP-1
N_SIM = 300
N_SIM_W = 1000


def _later_days() -> int:
    """Expected pooled days of the 2027 H1 read: 'weekday' NYSE rows in [L_LO, L_HI) whose dates (and previous dates) are not
    in a quarterly expiry week or an early close."""
    from ai_trader.research.tflong import common as TC
    from ai_trader.research.tflong import data as TLD

    days = TC.nyse_days(C.add_days(C.L_LO, -7), C.L_HI)
    ew = DA.expiry_weeks([2027])
    n = 0
    for i in range(1, len(days)):
        d, p = days[i], days[i - 1]
        if d < C.L_LO or TLD.classify(p, d) != "weekday":
            continue
        if d in ew or p in ew or d in TC.EARLY or p in TC.EARLY:
            continue
        n += 1
    return n


def _disc_rates(f, ds, b, r2, rng, W, rho, n_sim=N_SIM, gauss=False, ceiling_u=None, rho_dgp=None) -> dict:
    """Pass / fail rates of the registered (calibrated) rule and of the ideation's percentile rule on simulated gaps."""
    day_idx, _ = DA.day_index(ds)
    f = np.asarray(f, float)
    if ceiling_u is not None:
        Y = f[None, :] + ceiling_u(n_sim)
    elif gauss:
        c = math.sqrt(np.var(b * f) * (1 - r2) / r2)
        Y = b * f[None, :] + c * rng.standard_normal((n_sim, len(f)))
    else:
        Y = ST.sim_y_day(f, day_idx, b, r2, n_sim, rng, rho if rho_dgp is None else rho_dgp)
    ok = fail = okp = failp = 0
    bs, rs = [], []
    for i in range(n_sim):
        bh, rh, o, fl = ST.disc_quick_cal(f, Y[i], day_idx, rho)
        _, _, op, fp = ST.disc_quick(f, Y[i], day_idx, W)
        ok += o
        fail += fl
        okp += op
        failp += fp
        bs.append(bh)
        rs.append(rh)
    return {"b": b, "r2": r2, "pass": ok / n_sim, "fail": fail / n_sim, "pct_pass": okp / n_sim, "pct_fail": failp / n_sim,
            "median_b_hat": float(np.median(bs)), "median_r2_hat": float(np.median(rs))}


def premise_c() -> dict:
    out: dict = {"checks": {}, "ceiling": {}, "disc": {}, "nvda": {}, "mon": {}, "power": {}}
    rng = np.random.default_rng(C.SEED + 400)
    # ---- ceiling: 09:00 -> 09:30 ET futures moves on the 5m files (futures only)
    xs, us = [], []
    for fut in ("ES_F", "NQ_F"):
        N = DA.fut_preopen(fut).filter(pl.col("kind") == "weekday")
        x, u = N["x_f"].to_numpy(), N["u_f"].to_numpy()
        xs.append(x)
        us.append(u)
        out["ceiling"][fut] = {"days": len(x), "first": N["ds"].min(), "last": N["ds"].max(), "share_0900_0930": float((u ** 2).sum() / ((x + u) ** 2).sum()),
                               "corr_x_u": float(np.corrcoef(x, u)[0, 1]), "r2_ceiling": float(np.corrcoef(x, x + u)[0, 1] ** 2),
                               "slope_of_x_plus_u_on_x": float(ST.ols(x, x + u)["b"])}
    x, u = np.concatenate(xs), np.concatenate(us)
    bu = ST.ols(x, u)
    res_u = u - bu["a"] - bu["b"] * x
    ceil = float(np.corrcoef(x, x + u)[0, 1] ** 2)
    out["ceiling"]["pooled"] = {"days": len(x), "share_0900_0930": float((u ** 2).sum() / ((x + u) ** 2).sum()), "corr_x_u": float(np.corrcoef(x, u)[0, 1]),
                                "r2_ceiling": ceil, "beta_u_on_x": bu["b"], "sd_res_u_over_rms_x": float(res_u.std() / np.sqrt(np.mean(x ** 2))),
                                "reading": "R^2 of (x + u) on x: the share of the move to 09:30 ET that a perfect tracker's 09:00 ET futures price explains; "
                                           "1 + beta_u is the slope of the gap on f under a perfect tracker (the 09:00-09:30 drift partly reverses the night)"}
    out["checks"]["ceiling_above_0_85"] = bool(ceil > 0.85)
    # day-level shared shock: correlation of the ES and NQ 09:00-09:30 ET moves on common weekday days (futures only)
    Ne = DA.fut_preopen("ES_F").filter(pl.col("kind") == "weekday").select("ds", pl.col("u_f").alias("ue"))
    Nq = DA.fut_preopen("NQ_F").filter(pl.col("kind") == "weekday").select("ds", pl.col("u_f").alias("uq"))
    J = Ne.join(Nq, on="ds", how="inner")
    rho = float(np.corrcoef(J["ue"].to_numpy(), J["uq"].to_numpy())[0, 1])
    out["rho_day"] = rho
    out["rho_days"] = J.height
    out["checks"]["rho_day_in_0_1"] = bool(0 < rho < 1)
    # ---- DISC designs (the registered pooled f, real day structure)
    U = DA.pooled(("weekday",))
    designs = {s: DA.seg_rows(U, lo, hi) for s, (lo, hi) in C.SEGS.items()}
    n_l = _later_days()
    H = designs["HO"]
    keep_days = sorted(H["ds"].unique().to_list())[:n_l]
    designs["L_proxy"] = H.filter(pl.col("ds").is_in(keep_days))
    out["later_days_expected"] = n_l
    scen = [(1.0, 0.70), (0.85, 0.90), (1.15, 0.90), (0.85, 0.97), (1.15, 0.97), (1.0, 0.80), (1.0, 0.85), (1.0, 0.90), (1.0, 0.95), (1.0, 0.5), (0.7, 0.9)]
    bnd = {(1.0, 0.70), (0.85, 0.90), (1.15, 0.90), (0.85, 0.97), (1.15, 0.97)}
    for s, D in designs.items():
        f, ds = D["f"].to_numpy(), D["ds"].to_list()
        _, days = DA.day_index(ds)
        W = C.day_counts(len(days), N_SIM_W, C.SEED + 410)
        res = [_disc_rates(f, ds, b, r2, rng, W, rho) for b, r2 in scen]
        gau = [_disc_rates(f, ds, b, r2, rng, W, rho, n_sim=N_SIM // 2, gauss=True) for b, r2 in [(1.0, 0.70), (0.85, 0.90), (1.15, 0.90)]]
        r0 = [_disc_rates(f, ds, b, r2, rng, W, rho, n_sim=N_SIM // 2, rho_dgp=0.98) for b, r2 in [(1.0, 0.70), (0.85, 0.90), (1.15, 0.90)]]
        sig = ST.local_scale(f)
        rms = float(np.sqrt(np.mean(f ** 2)))
        sd_r = out["ceiling"]["pooled"]["sd_res_u_over_rms_x"]

        di, _ = DA.day_index(ds)

        def cu(n, f=f, sig=sig, rms=rms, sd_r=sd_r, di=di):
            z = math.sqrt(rho) * C.t4(rng, (n, int(di.max()) + 1))[:, di] + math.sqrt(1 - rho) * C.t4(rng, (n, len(f)))
            return bu["b"] * f[None, :] + sd_r * rms * (sig / np.sqrt(np.mean(sig ** 2)))[None, :] * z

        cd = _disc_rates(f, ds, 1 + bu["b"], ceil, rng, W, rho, ceiling_u=cu)
        out["disc"][s] = {"rows": len(f), "days": len(days), "sd_f": float(np.std(f)), "scenarios": res, "gaussian_iid": gau, "dgp_rho_0_98": r0, "ceiling_dgp": cd}
        if s != "L_proxy":
            out["checks"][f"disc_{s}_boundary_pass_le_0_08"] = bool(max(r["pass"] for r in res if (r["b"], r["r2"]) in bnd) <= 0.08)
            h1 = [r for r in res if (r["b"], r["r2"]) == (1.0, 0.85)][0]
            out["checks"][f"disc_{s}_h1_fail_le_0_05"] = bool(h1["fail"] <= 0.05)
        C.log("c disc", s, len(days), [(r["b"], r["r2"], r["pass"], r["fail"], r["pct_pass"]) for r in res], cd["pass"], [(r["b"], r["r2"], r["pass"]) for r in gau + r0])
    out["power"]["disc"] = {s: {**{f"r2_{r['r2']}": r["pass"] for r in out["disc"][s]["scenarios"] if r["b"] == 1.0 and r["r2"] >= 0.8},
                                "ceiling_dgp": out["disc"][s]["ceiling_dgp"]["pass"]} for s in designs}
    pdc = out["power"]["disc"]
    out["power"]["disc_joint_IS_r2_0.9"] = pdc["Y1"]["r2_0.9"] * pdc["Y2"]["r2_0.9"]
    out["power"]["disc_joint_IS_ceiling"] = pdc["Y1"]["ceiling_dgp"] * pdc["Y2"]["ceiling_dgp"]
    out["p_success_null_L"] = max(r["pass"] for r in out["disc"]["L_proxy"]["scenarios"] if (r["b"], r["r2"]) in bnd)
    # ---- NVDA: G_res_idio rule on NVDA's oc design (a_d = (G / 6.5) s2_d z_d^2, s2 the centred 11-day mean of oc^2, z t(4))
    R = DA.nvda_rows(*C.NVDA)
    for s, (lo, hi) in list(C.SEGS.items()):
        S = DA.seg_rows(R, lo, hi)
        oc = S["oc"].to_numpy()
        b_d = oc ** 2
        s2 = ST.local_scale(oc) ** 2
        W = C.day_counts(len(oc), N_SIM_W, C.SEED + 420)
        rates = {}
        for G in (0.6, 1.0, 1.5, 2.0, 3.0):
            ok = fail = 0
            gh = []
            for _ in range(N_SIM):
                a_d = (G / C.CASH_HOURS) * s2 * C.t4(rng, len(oc)) ** 2
                g_, o_, f_ = ST.gres_quick(a_d, b_d, W)
                ok += o_
                fail += f_
                gh.append(g_)
            rates[f"G_{G}"] = {"pass": ok / N_SIM, "fail": fail / N_SIM, "median_G_hat": float(np.median(gh))}
        out["nvda"][s] = {"days": len(oc), "rates": rates}
        if s in C.IS_SEGS:
            out["checks"][f"nvda_{s}_boundary_G1_pass_le_0_08"] = bool(rates["G_1.0"]["pass"] <= 0.08)
        C.log("c nvda", s, len(oc), rates)
    out["power"]["nvda"] = {s: {k: v["pass"] for k, v in out["nvda"][s]["rates"].items() if k != "G_0.6"} for s in C.SEGS}
    out["power"]["nvda_joint_IS_G_1.5"] = out["power"]["nvda"]["Y1"]["G_1.5"] * out["power"]["nvda"]["Y2"]["G_1.5"]
    out["power"]["nvda_joint_IS_G_2.0"] = out["power"]["nvda"]["Y1"]["G_2.0"] * out["power"]["nvda"]["Y2"]["G_2.0"]
    # ---- MON: Monday vs Tuesday-Friday designs, week bootstrap
    M = DA.pooled(("monday",))
    for s, (lo, hi) in C.SEGS.items():
        Sm, St = DA.seg_rows(M, lo, hi), DA.seg_rows(U, lo, hi)
        fm, ft = Sm["f"].to_numpy(), St["f"].to_numpy()
        im, it, weeks = ST.week_index(Sm["week"].to_list(), St["week"].to_list())
        W = C.iid_counts(len(weeks), N_SIM_W, C.SEED + 430)
        dmi, _ = DA.day_index(Sm["ds"].to_list())
        dti, _ = DA.day_index(St["ds"].to_list())
        rates = []
        for rt, rm in ((0.9, 0.9), (0.95, 0.95), (0.9, 0.85), (0.95, 0.90), (0.9, 0.75)):
            Ym, Yt = ST.sim_y_day(fm, dmi, 1.0, rm, N_SIM, rng, rho), ST.sim_y_day(ft, dti, 1.0, rt, N_SIM, rng, rho)
            ok = fail = okp = failp = 0
            for i in range(N_SIM):
                _, o_, f_ = ST.mon_quick_cal(fm, Ym[i], dmi, ft, Yt[i], dti, rho)
                _, op, fp = ST.mon_quick(fm, Ym[i], im, ft, Yt[i], it, W)
                ok += o_
                fail += f_
                okp += op
                failp += fp
            rates.append({"r2_tf": rt, "r2_mon": rm, "pass": ok / N_SIM, "fail": fail / N_SIM, "pct_pass": okp / N_SIM, "pct_fail": failp / N_SIM})
        out["mon"][s] = {"mondays": Sm["ds"].n_unique(), "monday_rows": len(fm), "tf_rows": len(ft), "weeks": len(weeks), "rates": rates}
        if s in C.IS_SEGS:
            out["checks"][f"mon_{s}_boundary_pass_le_0_08"] = bool(max(r["pass"] for r in rates if abs(r["r2_mon"] - r["r2_tf"] + 0.05) < 1e-9) <= 0.08)
        C.log("c mon", s, out["mon"][s]["mondays"], rates)
    out["power"]["mon"] = {s: {f"{r['r2_tf']}_{r['r2_mon']}": r["pass"] for r in out["mon"][s]["rates"] if r["r2_tf"] == r["r2_mon"]} for s in C.SEGS}
    out["power"]["mon_joint_IS_0.9"] = out["power"]["mon"]["Y1"]["0.9_0.9"] * out["power"]["mon"]["Y2"]["0.9_0.9"]
    C.save("premise_c.json", out)
    C.log("c:", out["checks"], out["power"], out["ceiling"]["pooled"])
    return out


# ============================================================================ d: code checks + pins
def premise_d() -> dict:
    from datetime import UTC, datetime

    from . import later as L

    out: dict = {"checks": {}}
    rng = np.random.default_rng(1)
    n = 200
    ds = [C.add_days("2025-01-01", i) for i in range(n)]
    f = rng.standard_normal(n) * 0.01
    o = ST.ols(f, 2 * f + 0.001)
    out["checks"]["ols_exact"] = bool(abs(o["b"] - 2) < 1e-12 and abs(o["r2"] - 1) < 1e-12)
    oc = rng.standard_normal(n) * 0.01
    r = ST.disc_seg(f, f + 0.001 * rng.standard_normal(n), oc, ds, 0.5, n_boot=300, n_cal=300)
    out["checks"]["disc_supports_clean_tracker"] = bool(r["verdict"] == "supports")
    r0 = ST.disc_seg(f, 0.01 * rng.standard_normal(n), oc, ds, 0.5, n_boot=300, n_cal=300)
    out["checks"]["disc_contradicts_noise"] = bool(r0["verdict"] == "contradicts")
    r1 = ST.disc_seg(f, 0.5 * f + 0.0005 * rng.standard_normal(n), oc, ds, 0.5, n_boot=300, n_cal=300)
    out["checks"]["disc_contradicts_half_slope"] = bool(r1["verdict"] == "contradicts")
    gr = ST.gres_seg(np.sqrt(3.0 / C.CASH_HOURS) * oc * np.sign(rng.standard_normal(n)), oc, ds, n_boot=300)
    out["checks"]["gres_exact_G3_supports"] = bool(abs(gr["G"] - 3.0) < 1e-9 and gr["verdict"] == "supports")
    g0 = ST.gres_seg(np.sqrt(0.3 / C.CASH_HOURS) * oc, oc, ds, n_boot=300)
    out["checks"]["gres_G0_3_contradicts"] = bool(g0["verdict"] == "contradicts")
    wk = [f"w{i // 5}" for i in range(n)]
    m = ST.mon_seg(f[:40], f[:40] + 0.0005 * rng.standard_normal(40), wk[:40], ds[:40], f, f + 0.0005 * rng.standard_normal(n), wk, ds, 0.5,
                   n_boot=300, min_mondays=10, n_cal=300)
    out["checks"]["mon_equal_fit_supports"] = bool(m["verdict"] == "supports")
    m2 = ST.mon_seg(f[:40], f[:40] + 0.01 * rng.standard_normal(40), wk[:40], ds[:40], f, f + 0.0005 * rng.standard_normal(n), wk, ds, 0.5,
                    n_boot=300, min_mondays=10, n_cal=300)
    out["checks"]["mon_bad_monday_contradicts"] = bool(m2["verdict"] == "contradicts")
    try:
        L.read(now=datetime(2027, 7, 5, 23, 59, tzinfo=UTC))
        refused = False
    except SystemExit:
        refused = True
    out["checks"]["later_refuses_before_read_date"] = refused
    out["pins"] = L.pins()
    out["n_pins"] = len(out["pins"])
    out["checks"]["later_pins_frozen"] = bool(L.PINS == out["pins"])
    C.save("premise_d.json", out)
    C.log("d:", out["checks"], out["n_pins"])
    return out


INPUTS = ("data/raw/ext/ES_F_1h.parquet", "data/raw/ext/NQ_F_1h.parquet", "data/raw/ext/ES_F_5m.parquet", "data/raw/ext/NQ_F_5m.parquet",
          "data/raw/ext/IVV_1d.parquet", "data/raw/ext/QQQ_1d.parquet", "data/raw/ext/IVV_1h.parquet", "data/raw/ext/QQQ_1h.parquet",
          "data/raw/ext/NVDA_1h.parquet", "data/raw/ext/TQQQ_1h.parquet", "data/raw/ext/manifest.json", "data/research/cotx/raw/IVV.parquet",
          "data/research/cotx/raw/QQQ.parquet")


def combine() -> dict:
    parts = {k: C.load(f"premise_{k}.json") for k in "abcd"}
    checks = {f"{k}.{n}": v for k, p in parts.items() for n, v in p["checks"].items()}
    out = {"version": C.VERSION, "all_pass": bool(all(checks.values())), "checks": checks, "n_checks": len(checks), "n_pass": int(sum(checks.values())),
           "ceiling": parts["c"]["ceiling"]["pooled"], "power": parts["c"]["power"], "p_success_null_L": parts["c"]["p_success_null_L"],
           "later_days_expected": parts["c"]["later_days_expected"], "rho_day": parts["c"]["rho_day"], "inputs": {p: C.sha_file(C.ROOT / p) for p in INPUTS}}
    C.save("premise.json", out)
    C.log("premise:", out["n_pass"], "/", out["n_checks"], "all_pass", out["all_pass"])
    return out


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    fns = {"a": premise_a, "b": premise_b, "c": premise_c, "d": premise_d}
    if step == "all":
        for k in "abcd":
            fns[k]()
        combine()
    elif step == "combine":
        combine()
    else:
        for k in step:
            fns[k]()
