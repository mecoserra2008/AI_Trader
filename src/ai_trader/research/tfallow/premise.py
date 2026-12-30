"""TFALLOW premise D-TFALLOW-P (charter v4 PS-1 / PS-1(d) / RB-1 / IP-1), with the exact check D-TFPERP-ALIGN inside.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name tfallow --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.tfallow.premise [a|b|c|d|e|all]

No target statistic is computed here: no regression or co-movement of an ETF gap on a perp move, no quarterly G forecast
error. The perp moves (x) and the futures / perp pre-open moves are read alone (designs for the simulator); ETF gaps are read
only for TFLONG's G reproduction (already published) and for counts.

a  D-TFPERP-ALIGN: perp 1h grid, continuity and as_of; ET mapping across DST (16:00 / 09:00 ET -> UTC bars) and TFRISK's
   session_of; QQQ raw daily open vs the 1h 09:30 open (TFLONG's D-ETFOPEN-QA halves reproduced), ex-dividend dates and
   the adjusted-minus-raw gap on them; NYSE holidays / early closes in the window against the ETF files; eq/klines vs lake
   overlap; flat-bar shares; per-symbol day counts by kind and segment; flow_3s and NQ 5m coverage.
b  RB-1: TFLONG's REP-ONGAP-ETF G per era through tflong code (2.260 / 4.340 / 4.884) and the same G from this programme's
   own day arrays (gt_days).
c  counts: DISC rows per segment / arm; GTRAIL quarters per era; the 2027 H1 later-read calendar.
d  PS-1(d) + IP-1: the DISC rule on the real designs under the simulator (sizes at the boundaries, power), the percentile
   bootstrap rule's boundary rates (why it was replaced), an alternative Gaussian iid DGP, the pre-open ceiling (NQ 5m and
   the perp's flow_3s 09:00-09:30 share); GTRAIL's constant-G null (the design bias of mean ln(G_next / G_trail) under
   t(4), registered as the bias correction) and power under a 2008-2013 step.
e  code checks (synthetic) and the later read's sha256 pins.
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import polars as pl

from . import common as C
from . import data as DA
from . import stats as ST

SYMS = {"QQQUSDT": "QQQ", "IWMUSDT": "IWM", "TLTUSDT": "TLT", "NVDAUSDT": "NVDA"}
ARM_SRC = {"QQQ": "ext1d", "IWM": "cotx", "TLT": "cotx", "NVDA": "ext1h"}
WIN = ("2026-05-01", "2026-12-23")


# ============================================================================ a: D-TFPERP-ALIGN
def _bars_report(sym: str) -> dict:
    lk = DA.lake_bars(sym)
    ek = DA.eqk_bars(sym)
    t = lk["t"].to_numpy()
    step = np.diff(t)
    o, c = lk["o"].to_numpy(), lk["c"].to_numpy()
    out = {"lake_bars": lk.height, "lake_first": C.iso(t.min()) if len(t) else None, "lake_last": C.iso(t.max()) if len(t) else None,
           "on_hour_grid": bool((t % C.H1 == 0).all()), "steps_not_1h": int((step != C.H1).sum()),
           "open_ne_prev_close": int((np.abs(o[1:] / c[:-1] - 1) > 1e-9).sum()), "known_le_as_of": bool((lk["known"].to_numpy() <= C.AS_OF).all()),
           "eqk_bars": ek.height, "eqk_first": C.iso(ek["t"].min()) if ek.height else None, "eqk_last": C.iso(ek["t"].max()) if ek.height else None}
    if ek.height and lk.height:
        j = ek.join(lk.select("t", pl.col("o").alias("lo"), pl.col("h").alias("lh"), pl.col("l").alias("ll"), pl.col("c").alias("lc")), on="t", how="inner")
        if j.height:
            rd = {k: np.abs(np.log(j[k].to_numpy() / j[f"l{k}"].to_numpy())) * 1e4 for k in ("o", "h", "l", "c")}
            out["overlap"] = {"bars": j.height, "first": C.iso(j["t"].min()), "last": C.iso(j["t"].max()),
                              **{f"{k}_le_1bp": int((v <= 1).sum()) for k, v in rd.items()}, **{f"{k}_max_bp": float(v.max()) for k, v in rd.items()},
                              "c_median_bp": float(np.median(rd["c"])), "c_p99_bp": float(np.quantile(rd["c"], 0.99))}
    b = DA.perp_bars(sym)
    if b.height:
        from ai_trader.research.tfrisk import common as TR

        ses = TR.session_of(b["t"].to_numpy() + 2 * C.MIN)
        flat = (b["h"] == b["l"]).to_numpy()
        out["flat_share_by_session"] = {s: float(flat[ses == s].mean()) for s in sorted(set(ses.tolist()))}
        out["bars_by_session"] = {s: int((ses == s).sum()) for s in sorted(set(ses.tolist()))}
    return out


def premise_a() -> dict:
    from ai_trader.research.tflong import common as TC
    from ai_trader.research.tflong import data as TD
    from ai_trader.research.tfrisk import common as TR

    out: dict = {"checks": {}, "bars": {}, "dst": {}, "etf": {}, "counts": {}}
    for s in SYMS:
        out["bars"][s] = _bars_report(s)
        r = out["bars"][s]
        out["checks"][f"{s}_grid_continuous"] = bool(r["on_hour_grid"] and r["steps_not_1h"] == 0 and r["open_ne_prev_close"] == 0 and r["known_le_as_of"])
        if "overlap" in r:
            out["checks"][f"{s}_eqk_equals_lake_close_p99_le_10bp"] = bool(r["overlap"]["c_p99_bp"] <= 10.0)
    # DST and session mapping on the registered panel
    P = DA.panel(*C.PAIR, "ext1d", *WIN)
    t0h = [int((t // C.H1) % 24) for t in P["t0"].to_list()]
    t1h = [int((t // C.H1) % 24) for t in P["t1"].to_list()]
    edt = [d < "2026-11-02" for d in P["ds"].to_list()]
    ok0 = all((h == (20 if e else 21)) or (ep and h == (17 if e else 18)) for h, e, ep in
              zip(t0h, [p < "2026-11-01" for p in P["prev"].to_list()], P["early_prev"].to_list(), strict=True))
    ok1 = all(h == (13 if e else 14) for h, e in zip(t1h, edt, strict=True))
    s_close = TR.session_of(np.array(P["t0"].to_list()) - C.H1 + 2 * C.MIN)
    s_open = TR.session_of(np.array(P["t1"].to_list()) - C.H1 + 2 * C.MIN)
    out["dst"] = {"close_bar_utc_hours": dict(zip(*np.unique(t0h, return_counts=True), strict=True)),
                  "preopen_bar_close_utc_hours": dict(zip(*np.unique(t1h, return_counts=True), strict=True)),
                  "close_bar_session": dict(zip(*np.unique(s_close, return_counts=True), strict=True)),
                  "preopen_bar_session": dict(zip(*np.unique(s_open, return_counts=True), strict=True)), "dst_switch": "2026-11-01"}
    out["checks"]["dst_16et_close_bar_is_20_or_21_utc"] = bool(ok0)
    out["checks"]["dst_09et_close_is_13_or_14_utc"] = bool(ok1)
    out["checks"]["close_bar_is_us_cash_and_preopen_bar_is_extended"] = bool(set(s_close.tolist()) == {"us_cash"} and set(s_open.tolist()) == {"extended"})
    # QQQ raw daily vs the 1h bars (TFLONG's D-ETFOPEN-QA halves) and the dividend steps
    from ai_trader.research.tflong import premise as TP

    j = TD.ex_div_steps("QQQ")
    h1 = TP._intraday_open("QQQ", "1h")
    k = j.join(h1, on="ds", how="inner").with_columns(((pl.col("ro") / pl.col("o_1h")).log().abs() * 1e4).alias("bp_raw"),
                                                       ((pl.col("rc") / pl.col("c1530_1h")).log().abs() * 1e4).alias("bp_close"))
    halves = {}
    for hn, (lo, hi) in TP.HALVES.items():
        x = k.filter((pl.col("ds") >= lo) & (pl.col("ds") < hi))
        halves[hn] = {"days": x.height, "raw_open_vs_1h_le_1bp": int((x["bp_raw"] <= 1).sum()), "raw_open_vs_1h_median_bp": float(x["bp_raw"].median()),
                      "raw_close_vs_1530_close_median_bp": float(x["bp_close"].drop_nulls().median())}
    tfl = json.loads((C.ROOT / "data" / "research" / "tflong" / "premise_b.json").read_text(encoding="utf-8"))["etf"]["QQQ"]["halves"]
    out["etf"]["QQQ_halves"] = halves
    out["checks"]["rb1_tflong_etfopen_QQQ_halves"] = bool(all(halves[h]["days"] == tfl[h]["days"] and halves[h]["raw_open_vs_1h_le_1bp"] == tfl[h]["raw_open_vs_1h_le_1bp"]
                                                             for h in tfl))
    w = k.filter((pl.col("ds") >= WIN[0]) & (pl.col("ds") < WIN[1]))
    out["etf"]["QQQ_window"] = {"days": w.height, "raw_open_vs_1h_le_1bp": int((w["bp_raw"] <= 1).sum()), "raw_open_vs_1h_median_bp": float(w["bp_raw"].median()),
                                "raw_open_vs_1h_p90_bp": float(w["bp_raw"].quantile(0.9)), "raw_close_vs_1530_median_bp": float(w["bp_close"].drop_nulls().median())}
    exd = sorted(DA.exdiv_dates("QQQ"))
    exw = [d for d in exd if WIN[0] <= d < WIN[1]]
    steps = j.filter(pl.col("ds").is_in(exw)).select("ds", "dlf")
    out["etf"]["QQQ_exdiv_in_window"] = {r["ds"]: {"adj_minus_raw_gap_bp": -1e4 * r["dlf"]} for r in steps.iter_rows(named=True)}
    out["checks"]["QQQ_three_exdiv_dates_in_window"] = bool(len(exw) == 3)
    # NYSE holidays / early closes in the window vs the ETF files
    hol = sorted(d for d in TC.HOLIDAYS if WIN[0] <= d < WIN[1])
    early = sorted(d for d in TC.EARLY if WIN[0] <= d < WIN[1])
    nyse = TC.nyse_days(*WIN)
    for sym, src in (("QQQ", "ext1d"), ("QQQ", "ext1h"), ("IWM", "cotx"), ("TLT", "cotx"), ("NVDA", "ext1h")):
        e = DA.etf_daily(sym, src)
        ds = set(e.filter((pl.col("ds") >= WIN[0]) & (pl.col("ds") < WIN[1]))["ds"].to_list())
        last = e["ds"].max()
        miss = [d for d in nyse if d not in ds and d <= last]
        out["etf"][f"{sym}_{src}"] = {"rows": len(ds), "last": last, "missing_nyse_days": miss}
        if src == "ext1h":       # yfinance serves no 12:30-13:00 ET half bar: the 1h source drops early-close days (disclosed)
            out["checks"][f"{sym}_{src}_misses_only_early_closes"] = bool(set(miss) <= set(TC.EARLY))
        else:
            out["checks"][f"{sym}_{src}_every_nyse_day"] = bool(len(miss) == 0)
    raw_h = pl.read_parquet(C.EXT / "QQQ_1h.parquet").with_columns(pl.col("ts").dt.convert_time_zone("America/New_York").dt.strftime("%Y-%m-%d").alias("ds"))
    early_bars = {d: int((raw_h["ds"] == d).sum()) for d in early}
    on_hol = int(raw_h.filter(pl.col("ds").is_in(hol)).height)
    out["calendar"] = {"holidays": hol, "early_closes": early, "QQQ_1h_bars_on_early_closes": early_bars, "QQQ_1h_bars_on_holidays": on_hol}
    out["checks"]["early_closes_have_le_4_bars_and_no_bars_on_holidays"] = bool(all(v <= 4 for v in early_bars.values()) and on_hol == 0)
    # per-symbol rows by kind and segment
    for perp, etf in SYMS.items():
        Pk = DA.panel(etf, perp, ARM_SRC[etf], *WIN)
        cnt = {}
        for seg, (lo, hi) in {**C.SEGS, **C.ARM_SEGS}.items():
            S = DA.seg_rows(Pk, lo, hi)
            cnt[seg] = {kd: DA.usable(S, (kd,), exdiv=False).height for kd in ("weekday", "monday", "post_holiday")}
            cnt[seg]["weekday_incl_exdiv"] = DA.usable(S, ("weekday",), exdiv=True).height
            cnt[seg]["incomplete_window"] = int(S.filter(pl.col("n_win") != pl.col("n_expect")).height)
        flat = float(Pk["n_flat"].sum() / max(Pk["n_win"].sum(), 1))
        out["counts"][f"{etf}/{perp}"] = {"src": ARM_SRC[etf], "rows": Pk.height, "first_usable": DA.usable(Pk)["ds"].min() if DA.usable(Pk).height else None,
                                          "segments": cnt, "flat_bar_share_closed_session": flat}
        if perp == "QQQUSDT":
            out["checks"]["QQQ_flat_share_closed_session_lt_1pct"] = bool(flat < 0.01)
            out["checks"]["QQQ_rows_IS_ge_25_HO_ge_60"] = bool(cnt["IS"]["weekday"] >= 25 and cnt["HO"]["weekday"] >= 60)
    # pre-open coverage (perp / futures only)
    F = DA.flow_preopen("QQQUSDT")
    Fn = F.filter(pl.Series([TC.nyse_day(d) for d in F["ds"].to_list()], dtype=pl.Boolean)) if F.height else F
    N = DA.nq_preopen("NQ_F")
    out["preopen_coverage"] = {"flow_3s_days": F.height, "flow_3s_nyse_days": Fn.height, "flow_first": F["ds"].min() if F.height else None,
                               "flow_last": F["ds"].max() if F.height else None, "flow_max_stale_s": float(Fn.select(pl.max_horizontal("stale0900_s", "stale0930_s")).max().item()) if Fn.height else None,
                               "nq_5m_days": N.height, "nq_weekday_days": int((N["kind"] == "weekday").sum()) if N.height else 0}
    out["checks"]["preopen_coverage_flow_ge_15_nq_ge_30"] = bool(Fn.height >= 15 and out["preopen_coverage"]["nq_weekday_days"] >= 30)
    C.save("premise_a.json", out)
    C.log("a:", {k: v for k, v in out["checks"].items() if not v} or "all pass")
    return out


# ============================================================================ b: RB-1
TFLONG_G = {"A": 2.259741195344951, "B": 4.339817748441477, "HO": 4.883733117561183}
TFLONG_LB = {"A": 2.0156451703053717, "B": 3.493213546532289, "HO": 2.9558211366956324}


def premise_b() -> dict:
    from ai_trader.research.tflong import common as TC
    from ai_trader.research.tflong import data as TD
    from ai_trader.research.tflong import stats as TS

    out: dict = {"checks": {}, "tflong": {}, "own": {}}
    tabs = TD.equity_tables()
    segs = {**TC.ERAS, "HO": TC.HO}
    for i, (e, (lo, hi)) in enumerate(segs.items()):
        M = TD.day_matrix(tabs, lo, hi)
        r = TS.g_test(M["A"], M["B"], seed=TC.SEED + 10 * i)
        out["tflong"][e] = {"G": r["G"], "lb95": r["lb95"], "ub95": r["ub95"], "days": r["days"]}
        out["checks"][f"rb1_tflong_G_{e}"] = bool(abs(r["G"] - TFLONG_G[e]) < 1e-9 and abs(r["lb95"] - TFLONG_LB[e]) < 1e-9)
    D = DA.gt_days()
    ds = D["days"].astype(str)
    for e, (lo, hi) in segs.items():
        m = (ds >= lo) & (ds < hi)
        G = C.CASH_HOURS * D["a"][m].sum() / D["b"][m].sum()
        out["own"][e] = {"G": G, "days": int(m.sum())}
        out["checks"][f"own_day_arrays_G_{e}"] = bool(abs(G - TFLONG_G[e]) < 1e-9)
    C.save("premise_b.json", out)
    C.log("b:", out["checks"])
    return out


# ============================================================================ c: counts
def premise_c() -> dict:
    from ai_trader.research.tflong import common as TC
    from ai_trader.research.tflong import data as TD

    out: dict = {"checks": {}, "gtrail": {}, "later": {}}
    D = DA.gt_days()
    for e, (lo, hi) in C.GT_SEGS.items():
        Q = DA.gt_quarters(D["days"], lo, hi)
        out["gtrail"][e] = {"quarters": len(Q), "first": Q[0]["q"] if Q else None, "last": Q[-1]["q"] if Q else None,
                            "days_min": min(q["n_days"] for q in Q) if Q else None, "days_max": max(q["n_days"] for q in Q) if Q else None}
    out["checks"]["gtrail_A_48_B_50_HO_2"] = bool(out["gtrail"]["A"]["quarters"] == 48 and out["gtrail"]["B"]["quarters"] == 50 and out["gtrail"]["HO"]["quarters"] == 2)
    days = TC.nyse_days(C.L_LO, C.L_HI)
    kinds = [TD.classify(days[i - 1], days[i]) for i in range(1, len(days))]
    out["later"] = {"nyse_days": len(days), "first": days[0], "last": days[-1], "weekday_rows": kinds.count("weekday"), "monday_rows": kinds.count("monday"),
                    "post_holiday_rows": kinds.count("post_holiday"), "early_closes": sorted(d for d in TC.EARLY if C.L_LO <= d < C.L_HI)}
    out["checks"]["later_calendar_ge_80_weekday_rows"] = bool(out["later"]["weekday_rows"] >= 80)
    C.save("premise_c.json", out)
    C.log("c:", out["checks"], out["later"])
    return out


# ============================================================================ d: PS-1(d) + IP-1
def _pct_rule(x: np.ndarray, y: np.ndarray, W: np.ndarray) -> tuple[bool, bool]:
    """The ideation's percentile-bootstrap rule (b's 5-95 % inside [0.8, 1.2], R^2 >= 0.6; fail: R^2 ub90 < 0.4) - disclosure."""
    o = ST.ols(x, y)
    bb, rr = ST.wols(x, y, W)
    b5, b95 = np.quantile(bb, [0.05, 0.95])
    ub = np.quantile(rr, 0.95)
    return bool(b5 >= C.B_LO and b95 <= C.B_HI and o["r2"] >= C.R2_BAR), bool(ub < C.R2_CONTRA or b95 < C.B_LO or b5 > C.B_HI)


def _rates(x: np.ndarray, b: float, r2: float, n_sim: int, rng, gauss: bool = False, pct_W: np.ndarray | None = None) -> dict:
    sig = np.ones(len(x)) * float(np.sqrt(np.mean(x ** 2))) if gauss else None
    if gauss:
        c = math.sqrt(np.var(b * x) * (1 - r2) / r2)
        Y = b * x[None, :] + c * rng.standard_normal((n_sim, len(x)))
    else:
        Y = ST.sim_y(x, b, r2, n_sim, rng, sig)
    ok = fail = okp = failp = 0
    r2s = []
    for i in range(n_sim):
        _, rr, o, f = ST.disc_quick(x, Y[i], n_cal=C.N_CAL_SIM)
        ok += o
        fail += f
        r2s.append(rr)
        if pct_W is not None:
            a1, a2 = _pct_rule(x, Y[i], pct_W)
            okp += a1
            failp += a2
    out = {"b": b, "r2": r2, "pass": ok / n_sim, "fail": fail / n_sim, "median_r2_hat": float(np.median(r2s))}
    if pct_W is not None:
        out |= {"pct_pass": okp / n_sim, "pct_fail": failp / n_sim}
    return out


def premise_d() -> dict:
    from ai_trader.research.tflong import common as TC

    out: dict = {"checks": {}, "disc": {}, "ceiling": {}, "gtrail": {}}
    rng = np.random.default_rng(C.SEED + 400)
    P = DA.usable(DA.panel(*C.PAIR, "ext1d", *WIN))
    designs = {s: DA.seg_rows(P, lo, hi)["x"].to_numpy() for s, (lo, hi) in C.SEGS.items()}
    later_n = C.load("premise_c.json")["later"]["weekday_rows"]
    designs["L_proxy"] = designs["HO"][:later_n] if len(designs["HO"]) >= later_n else designs["HO"]
    scen = [(1.0, 0.6), (1.0, 0.4), (0.8, 0.8), (0.8, 0.95), (1.2, 0.8), (1.2, 0.95), (1.0, 0.3), (0.5, 0.9),
            (1.0, 0.7), (1.0, 0.8), (1.0, 0.9), (1.0, 0.95)]
    for s, x in designs.items():
        W = C.stationary_counts(len(x), 1000, C.SEED + 410)
        res = [_rates(x, b, r2, C.N_SIM, rng, pct_W=W if s != "L_proxy" else None) for b, r2 in scen]
        gau = [_rates(x, b, r2, C.N_SIM // 2, rng, gauss=True) for b, r2 in [(1.0, 0.6), (0.8, 0.9), (1.0, 0.8)]]
        out["disc"][s] = {"n": len(x), "sd_x": float(np.std(x)), "scenarios": res, "gaussian_iid": gau}
        bnd = [r for r in res if (r["b"], r["r2"]) in {(1.0, 0.6), (0.8, 0.8), (0.8, 0.95), (1.2, 0.8), (1.2, 0.95)}]
        out["checks"][f"disc_{s}_boundary_pass_le_0_08"] = bool(max(r["pass"] for r in bnd) <= 0.08)
        h1 = [r for r in res if (r["b"], r["r2"]) == (1.0, 0.7)][0]
        out["checks"][f"disc_{s}_h1_fail_le_0_05"] = bool(h1["fail"] <= 0.05)
    out["power"] = {s: {f"r2_{r['r2']}": r["pass"] for r in out["disc"][s]["scenarios"] if r["b"] == 1.0 and r["r2"] >= 0.7} for s in designs}
    # pre-open ceiling: NQ 5m and the perp's own 09:00 -> 09:30 ET move (no ETF value)
    N = DA.nq_preopen("NQ_F")
    Nw = N.filter(pl.col("kind") == "weekday")
    xf, uf = Nw["x_f"].to_numpy(), Nw["u_f"].to_numpy()
    F = DA.flow_preopen("QQQUSDT")
    F = F.filter(pl.Series([TC.nyse_day(d) for d in F["ds"].to_list()], dtype=pl.Boolean)) if F.height else F
    Pf = P.join(F.select("ds", "u3"), on="ds", how="inner") if F.height else pl.DataFrame()
    xp, up = (Pf["x"].to_numpy(), Pf["u3"].to_numpy()) if Pf.height else (np.array([]), np.array([]))

    def share(x, u):
        return float((u ** 2).sum() / ((x + u) ** 2).sum()) if len(x) else None

    def ceil(x, u):
        if len(x) < 3:
            return None
        return float(np.corrcoef(x, x + u)[0, 1] ** 2)

    out["ceiling"] = {"nq_weekday_days": len(xf), "nq_share_0900_0930": share(xf, uf), "nq_r2_ceiling": ceil(xf, uf), "nq_corr_x_u": float(np.corrcoef(xf, uf)[0, 1]),
                      "perp_days": len(xp), "perp_share_0900_0930": share(xp, up), "perp_r2_ceiling": ceil(xp, up),
                      "perp_corr_x_u": float(np.corrcoef(xp, up)[0, 1]) if len(xp) > 2 else None,
                      "reading": "R^2 of (x + u) on x: the share of the move to 09:30 ET a perfect tracker's 09:00 ET price explains (u = 09:00-09:30 ET)"}
    cl = min(v for v in (out["ceiling"]["nq_r2_ceiling"], out["ceiling"]["perp_r2_ceiling"]) if v is not None)
    out["ceiling"]["registered_ceiling"] = cl
    out["checks"]["ceiling_above_0_7"] = bool(cl > C.R2_EFFECT)
    for s in ("IS", "HO", "L_proxy"):
        out["power"][s]["at_ceiling"] = _rates(designs[s], 1.0, min(cl, 0.98), C.N_SIM, rng)["pass"]
    out["power"]["joint_IS_HO_r2_0.8"] = out["power"]["IS"]["r2_0.8"] * out["power"]["HO"]["r2_0.8"]
    out["power"]["joint_IS_HO_r2_0.9"] = out["power"]["IS"]["r2_0.9"] * out["power"]["HO"]["r2_0.9"]
    out["power"]["joint_IS_HO_ceiling"] = out["power"]["IS"]["at_ceiling"] * out["power"]["HO"]["at_ceiling"]
    out["p_success_null_L"] = max(r["pass"] for r in out["disc"]["L_proxy"]["scenarios"] if (r["b"], r["r2"]) in {(1.0, 0.6), (0.8, 0.8), (0.8, 0.95), (1.2, 0.8), (1.2, 0.95)})
    # GTRAIL: constant-G null on the real design (bias) and a 2008-2013 step (power)
    D = DA.gt_days()
    ds = D["days"].astype(str)
    b = D["b"]
    yrs = np.array([int(d[:4]) + (int(d[5:7]) - 1) / 12 for d in ds])
    for e in ("A", "B", "gap", "HO"):
        Q = DA.gt_quarters(D["days"], *C.GT_SEGS[e])
        if not Q:
            continue
        res = {"const": [], "step": []}
        for scen_name in ("const", "step"):
            for _ in range(C.N_SIM_GT):
                if scen_name == "const":
                    Gt = np.full(len(ds), TFLONG_G["A" if e == "A" else "B"])
                else:
                    Gt = np.where(yrs < 2008, 2.3, np.where(yrs >= 2013, 4.3, 2.3 + (yrs - 2008) / 5 * 2.0))
                z = C.t4(rng, len(ds))
                a = Gt / C.CASH_HOURS * b * z * z
                S = ST.gt_series(a, b, Q)
                res[scen_name].append((float(S["e_trail"].mean()), S["e_trail"], S["e_exp"]))
        bias = float(np.mean([r[0] for r in res["const"]]))
        vc = [ST.gt_test(r[1], r[2], bias=bias, min_q=1) for r in res["const"]]
        vs = [ST.gt_test(r[1], r[2], bias=bias, min_q=1) for r in res["step"]]
        out["gtrail"][e] = {"quarters": len(Q), "bias_const_G": bias, "sd_mean_e_const": float(np.std([r[0] for r in res["const"]])),
                            "const_pass": float(np.mean([v["pass"] for v in vc])), "const_band_in": float(np.mean([v["band_in"] for v in vc])),
                            "const_fail": float(np.mean([v["fail"] for v in vc])), "const_dm_p_lt_0_10": float(np.mean([v["p_dm"] < 0.10 for v in vc])),
                            "step_pass": float(np.mean([v["pass"] for v in vs])), "step_band_in": float(np.mean([v["band_in"] for v in vs])),
                            "step_fail": float(np.mean([v["fail"] for v in vs])), "step_dm_p_lt_0_10": float(np.mean([v["p_dm"] < 0.10 for v in vs])),
                            "step_mean_e_trail": float(np.mean([r[0] for r in res["step"]])) - bias}
    out["gt_bias"] = {e: out["gtrail"][e]["bias_const_G"] for e in out["gtrail"]}
    for e in ("A", "B"):
        out["checks"][f"gtrail_{e}_const_G_pass_le_0_10"] = bool(out["gtrail"][e]["const_pass"] <= 0.10)
        out["checks"][f"gtrail_{e}_const_G_fail_le_0_05"] = bool(out["gtrail"][e]["const_fail"] <= 0.05)
    out["power"]["gtrail_step_A"] = out["gtrail"]["A"]["step_pass"]
    out["power"]["gtrail_step_B"] = out["gtrail"]["B"]["step_pass"]
    out["power"]["gtrail_step_joint"] = out["gtrail"]["A"]["step_pass"] * out["gtrail"]["B"]["step_pass"]
    C.save("premise_d.json", out)
    C.log("d:", out["checks"], out["power"], out["ceiling"], out["gt_bias"])
    return out


# ============================================================================ e: code checks + pins
def premise_e() -> dict:
    from datetime import UTC, datetime

    from . import later as L

    out: dict = {"checks": {}}
    rng = np.random.default_rng(1)
    x = rng.standard_normal(200) * 0.01
    o = ST.ols(x, 2 * x + 0.001)
    out["checks"]["ols_exact"] = bool(abs(o["b"] - 2) < 1e-12 and abs(o["r2"] - 1) < 1e-12)
    cal = ST.disc_cal(x, 0.95, n_cal=500)
    out["checks"]["cal_ordered"] = bool(cal["b_con_lo"] < C.B_LO < cal["b_lo"] < cal["b_hi"] < C.B_HI < cal["b_con_hi"] and cal["r2_con"] < C.R2_CONTRA < C.R2_BAR < cal["r2_pass"])
    y = x + 0.002 * rng.standard_normal(200)
    r = ST.disc_test(x, y, n_boot=200)
    out["checks"]["disc_passes_clean_tracker"] = bool(r["verdict"] == "supports")
    r0 = ST.disc_test(x, rng.standard_normal(200) * 0.01, n_boot=200)
    out["checks"]["disc_fails_noise"] = bool(r0["verdict"] == "contradicts")
    days = np.array(["2001-01-02", "2001-03-30", "2001-04-02", "2001-06-29"])
    out["checks"]["gt_quarters_drop_short"] = bool(DA.gt_quarters(days, "2001-01-01", "2002-01-01", trail=1, min_days=1) == [{"q": "2001Q2", "i0": 2, "i1": 4, "t0": 1, "n_days": 2}])
    a, b = np.ones(10), np.ones(10) * C.CASH_HOURS
    S = ST.gt_series(a, b, [{"q": "x", "i0": 5, "i1": 10, "t0": 2}])
    out["checks"]["gt_series_unit"] = bool(abs(S["G_next"][0] - 1) < 1e-12 and abs(S["e_trail"][0]) < 1e-12)
    try:
        L.read(now=datetime(2027, 7, 5, 23, 59, tzinfo=UTC))
        refused = False
    except SystemExit:
        refused = True
    out["checks"]["later_refuses_before_read_date"] = refused
    out["pins"] = L.pins()
    out["n_pins"] = len(out["pins"])
    out["checks"]["later_pins_frozen"] = bool(L.PINS == out["pins"])
    C.save("premise_e.json", out)
    C.log("e:", out["checks"], out["n_pins"])
    return out


def combine() -> dict:
    parts = {k: C.load(f"premise_{k}.json") for k in "abcde"}
    checks = {f"{k}.{n}": v for k, p in parts.items() for n, v in p["checks"].items()}
    out = {"version": C.VERSION, "all_pass": bool(all(checks.values())), "checks": checks, "n_checks": len(checks), "n_pass": int(sum(checks.values())),
           "gt_bias": parts["d"]["gt_bias"], "ceiling": parts["d"]["ceiling"]["registered_ceiling"], "power": parts["d"]["power"],
           "p_success_null_L": parts["d"]["p_success_null_L"],
           "inputs": {p: C.sha_file(C.ROOT / p) for p in ("data/raw/ext/QQQ_1d.parquet", "data/raw/ext/QQQ_1h.parquet", "data/raw/ext/NVDA_1h.parquet",
                                                        "data/raw/ext/NQ_F_5m.parquet", "data/research/cotx/raw/IVV.parquet", "data/research/cotx/raw/QQQ.parquet",
                                                        "data/research/cotx/raw/DIA.parquet", "data/research/cotx/raw/IWM.parquet", "data/research/cotx/raw/TLT.parquet",
                                                        "data/research/eq/klines/1h/QQQUSDT.parquet", "data/research/eq/klines/1h/IWMUSDT.parquet",
                                                        "data/research/eq/klines/1h/TLTUSDT.parquet", "data/research/eq/klines/1h/NVDAUSDT.parquet")}}
    C.save("premise.json", out)
    C.log("premise:", out["n_pass"], "/", out["n_checks"], "all_pass", out["all_pass"])
    return out


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    fns = {"a": premise_a, "b": premise_b, "c": premise_c, "d": premise_d, "e": premise_e}
    if step == "all":
        for k in "abcde":
            fns[k]()
        combine()
    elif step == "combine":
        combine()
    else:
        fns[step]()
