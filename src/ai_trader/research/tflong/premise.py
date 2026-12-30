"""TFLONG premise D-TFLONG-P (charter v4 PS-1 / PS-1(d) / RB-1 / IP-1), with the exact check D-ETFOPEN-QA inside. Before
registration and before any statistic on a target: no overnight-gap variance, G, M or window hit-ratio of any ETF or era is
computed here (the null simulations replace every value).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name tflong --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.tflong.premise [a b c d e f]

a  RB-1: TFSESSX's REP-TFOPEN-ETF gap-alone arm (6.668 IS / 16.93 HO) rebuilt with tfsessx code; SESSIG's AUD-SIG-TF4H
   (stock / ETF cash2h 2.77x IS / 1.94x HO) rebuilt with sessig / tfrisk code and again through tflong.later's frozen path;
   TFSESSX's futures hit rates by origin ET hour (k = 3, H = 4, unscaled) rebuilt through tflong.stops; the later universe's
   2026 HO 4h value (the power design of AUD-SIG-TF4H-L).
b  D-ETFOPEN-QA: why the cotx/raw daily open never matched the ext 1h 09:30 open to 1 bp (IVV 0 / 729): adjusted vs raw
   (cotx/raw close vs ext adj_close; one factor for O / H / L / C; factor steps = ex-dividend dates), the raw daily open vs the
   1h 09:30 bar open and the first 5m print by half-year 2024 .. 2026 (a mid-2025 convention break as on the futures?), the raw
   daily close vs the 15:30 bar close, ex-dividend days, early closes, stale opens on every ETF used.
c  Calendar and counts: the NYSE 2000-2027 rule calendar vs features.seasonality (2020-2027), tfsessx (2024-2026) and the days
   missing from the equity ETF files; rows, kinds, flags and days per era and ETF (counts only).
d  PS-1(d) null simulations on the real designs (row dates, ETF-days, weeks; values simulated) and IP-1 power: G, M, the
   REP-ONGAP-ETF-L design, AUD-SIG-TF4H-L on the 2026 HO later-universe design, OSA-TFWIN-FACT on the HO origin design.
e  Code checks (classify, bootstrap index, windows, slot factors on a toy profile).
f  Later-read pins: tflong.later.pins() equal to the frozen PINS.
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

SEED_SIM = C.SEED + 500
N_SIM = 200
N_SIM_SIZE = 1000


# ================================================================================================ a: RB-1 reproductions
def premise_a() -> dict:
    out = {"checks": {}}
    from ai_trader.research.tfsessx import build as TB
    from ai_trader.research.tfsessx import common as TC
    from ai_trader.research.tfsessx import data as TD
    from ai_trader.research.tfsessx import stats as TS

    pub = TC.load("res_tfopen.json")["segments"]
    ed = {s: TD.etf_days(TD.etf_panel(s)) for s in TC.ETFS}
    rep = {}
    for seg in TC.SEGMENTS:
        _, A, B = TB.g_arrays(ed, seg, open_col="gap")
        r = TS.g_test(A, B, seed=TC.SEED + 22)
        p = pub[seg]["gap_alone"]
        rep[seg] = {"G": r["G"], "days": r["days"], "lb95": r["G_lb95"], "published_G": p["G"], "published_days": p["days"],
                    "published_lb95": p["G_lb95"], "dG": abs(r["G"] - p["G"]), "dlb": abs(r["G_lb95"] - p["G_lb95"])}
        out["checks"][f"rb1_tfopen_gap_{seg}"] = bool(rep[seg]["dG"] < 1e-9 and rep[seg]["dlb"] < 1e-9 and r["days"] == p["days"])
    out["tfopen_gap_alone"] = rep
    C.log("a: tfopen gap", {k: (v["G"], v["published_G"]) for k, v in rep.items()})

    # AUD-SIG-TF4H: sessig path (as TFSESSX's premise) and tflong.later's frozen path
    from ai_trader.research.sessig import common as SC
    from ai_trader.research.sessig import data as SD
    from ai_trader.research.sessig import fp as SF
    from ai_trader.research.tfrisk import stats as TRS

    from . import later as L

    pub4 = SC.load("res_tf4h.json")["segments"]
    tf2 = SC.tradfi_types()
    uni = list(SC.load("universe.json")["universe"])
    p4 = pl.concat([x for x in (SD.panel_4h(s) for s in uni) if x.height], how="diagonal_relaxed")
    p4 = p4.with_columns(pl.col("symbol").map_elements(lambda s: SC.arm_of(s, tf2), return_dtype=pl.Utf8).alias("arm"))
    p4 = p4.with_columns(pl.Series("seg", SF.seg_of(p4["ts"].to_numpy()).astype(str)), np.log(pl.col("close") / pl.col("open")).alias("r"),
                         (pl.col("symbol") + "_" + pl.col("day").cast(pl.Utf8)).alias("cl"))
    pl4 = L.panel4h([s for s in uni if SC.arm_of(s, tf2) == "stock_etf"], SC.READ_AS_OF, SC.END)
    rep4 = {}
    for seg, (lo, hi) in SC.SEGMENTS.items():
        a = p4.filter((pl.col("seg") == seg) & (pl.col("arm") == "stock_etf") & pl.col("sig4").is_finite() & (pl.col("cash_min") >= 120))
        r = TRS.tfsess(a["r"].to_numpy(), a["sig4"].to_numpy(), a["cl"].to_numpy())
        lb = float(np.nanquantile(r["boot"], 0.05))
        rl = L.stat4h(pl4, lo, hi, h0=math.log(1.1), target=math.log(1.3))
        p = pub4[seg]["stock_etf:cash2h"]
        rep4[seg] = {"L": r["L"], "ratio": math.exp(r["L"]), "lb95": lb, "n": r["n"], "later_path_L": rl["L"], "later_path_lb95": rl["lb95"],
                     "later_path_n": rl["n"], "published_L": p["L"], "published_lb95": p["lb95"], "published_n": p["n"],
                     "cash_min_equal": bool((pl4.filter((pl.col("ts") >= lo) & (pl.col("ts") < hi))["cash_min"]
                                             == pl4.filter((pl.col("ts") >= lo) & (pl.col("ts") < hi))["cash_min_l"]).all())}
        out["checks"][f"rb1_tf4h_{seg}"] = bool(abs(r["L"] - p["L"]) < 1e-9 and abs(lb - p["lb95"]) < 1e-9 and r["n"] == p["n"])
        out["checks"][f"rb1_tf4h_later_path_{seg}"] = bool(abs(rl["L"] - p["L"]) < 1e-9 and abs(rl["lb95"] - p["lb95"]) < 1e-9 and rl["n"] == p["n"])
    out["tf4h"] = rep4
    C.log("a: tf4h", {k: (v["ratio"], v["later_path_L"], v["published_L"]) for k, v in rep4.items()})
    # the later universe on the 2026 HO (power design of AUD-SIG-TF4H-L; the parent's segment, so not a new outcome)
    from ai_trader.research.tflate import common as TFC

    pu = L.panel4h(list(TFC.LATER_UNIVERSE), SC.READ_AS_OF, SC.END)
    lo, hi = SC.HO
    ru = L.stat4h(pu, lo, hi)
    des = pu.filter((pl.col("ts") >= lo) & (pl.col("ts") < hi) & pl.col("sig4").is_finite() & (pl.col("cash_min_l") >= 120))
    des.select("symbol", "ts", "sig4", "cl").write_parquet(C.guard(C.OUT / "tf4h_ho_design.parquet"))
    out["later_universe_HO_2026"] = {k: ru.get(k) for k in ("L", "ratio", "lb95", "ub95", "n", "clusters", "symbols", "bars")}
    out["checks"]["later_universe_HO_symbols_ge_15"] = bool(ru["symbols"] >= C.TF4H_MIN_SYMBOLS)

    # TFSESSX's futures hit rates by origin ET hour (unscaled k = 3, H = 4, clock-hour grid) through tflong.stops
    from . import stops as SP

    sp = TC.load("res_span.json")["segments"]
    fp = {s: SP.fut_panel(s) for s in SP.FUT}
    for seg in TC.SEGMENTS:
        hh = {}
        for s in SP.FUT:
            t = SP.origin_table(SP._fut_arrays(fp[s]), C.WIN_K, C.WIN_H, "none", None, False, C.H1, False).filter(pl.col("ok") & (pl.col("seg") == seg))
            for h, y in zip(t["hr"].to_list(), t["y"].to_list(), strict=True):
                a = hh.setdefault(str(int(h)), [0.0, 0])
                a[0] += float(y)
                a[1] += 1
        got = {h: {"rate": v[0] / v[1], "n": v[1]} for h, v in hh.items()}
        pubh = sp[seg]["fut_hit_by_et_hour"]
        same = set(got) == set(pubh) and all(got[h]["n"] == pubh[h]["n"] and abs(got[h]["rate"] - pubh[h]["rate"]) < 1e-12 for h in pubh)
        out["checks"][f"rb1_span_hours_{seg}"] = bool(same)
        out[f"span_hours_{seg}"] = {"hours": len(got), "max_abs_rate_diff": max(abs(got[h]["rate"] - pubh[h]["rate"]) for h in pubh if h in got)}
    C.save("premise_a.json", out)
    return out


# ================================================================================================ b: D-ETFOPEN-QA
HALVES = {"2024": ("2024-01-01", "2025-01-01"), "2025H1": ("2025-01-01", "2025-07-01"), "2025H2": ("2025-07-01", "2026-01-01"),
          "2026": ("2026-01-01", "2027-01-01")}
OPEN_MATCH_MIN = 0.85                          # IVV raw daily open = 1h 09:30 open (1 bp) on >= 85 % of days in every half


def _intraday_open(sym: str, freq: str) -> pl.DataFrame:
    d = pl.read_parquet(C.EXT / f"{sym}_{freq}.parquet").with_columns(pl.col("ts").dt.convert_time_zone("America/New_York").alias("et"))
    first = d.filter((pl.col("et").dt.hour() == 9) & (pl.col("et").dt.minute() == 30))
    out = first.select(pl.col("et").dt.strftime("%Y-%m-%d").alias("ds"), pl.col("open").alias(f"o_{freq}"), pl.col("close").alias(f"c930_{freq}"))
    if freq == "1h":
        last = d.filter((pl.col("et").dt.hour() == 15) & (pl.col("et").dt.minute() == 30)).select(pl.col("et").dt.strftime("%Y-%m-%d").alias("ds"),
                                                                                               pl.col("close").alias("c1530_1h"))
        out = out.join(last, on="ds", how="left")
    return out


def premise_b() -> dict:
    out = {"checks": {}, "etf": {}}
    for sym in ("IVV", "QQQ"):
        j = DA.ex_div_steps(sym)
        n = j.height
        adj_eq = int((((j["ac"] / j["adj"]) - 1).abs() < 1e-6).sum())
        same_fac = int(((j["f_open"] / j["f"] - 1).abs() < 1e-6).sum())
        steps = j.filter(pl.col("dlf").abs() > 1e-4)         # ex-dividend steps (quarterly, 1e-3 .. 1e-2); fetch rounding is ~1e-7
        noise = np.abs(j.filter(pl.col("dlf").abs() <= 1e-4)["dlf"].drop_nulls().to_numpy())
        st_years = steps.with_columns(pl.col("ds").str.slice(0, 4).alias("y")).group_by("y").len().sort("y")
        fac1_from = j.filter((pl.col("f") - 1).abs() < 1e-9)["ds"].min()
        h1 = _intraday_open(sym, "1h")
        m5 = _intraday_open(sym, "5m")
        k = j.join(h1, on="ds", how="inner").join(m5, on="ds", how="left")
        k = k.with_columns(((pl.col("ao") / pl.col("o_1h")).log().abs() * 1e4).alias("bp_adj"), ((pl.col("ro") / pl.col("o_1h")).log().abs() * 1e4).alias("bp_raw"),
                           ((pl.col("rc") / pl.col("c1530_1h")).log().abs() * 1e4).alias("bp_close"), ((pl.col("ro") / pl.col("o_5m")).log().abs() * 1e4).alias("bp_5m"),
                           ((pl.col("o_1h") / pl.col("o_5m")).log().abs() * 1e4).alias("bp_1h5m"))
        halves = {}
        for hname, (lo, hi) in HALVES.items():
            x = k.filter((pl.col("ds") >= lo) & (pl.col("ds") < hi))
            halves[hname] = {"days": x.height, "adj_open_vs_1h_le_1bp": int((x["bp_adj"] <= 1).sum()), "raw_open_vs_1h_le_1bp": int((x["bp_raw"] <= 1).sum()),
                             "raw_open_vs_1h_median_bp": float(x["bp_raw"].median()), "raw_open_vs_1h_p90_bp": float(x["bp_raw"].quantile(0.9)),
                             "raw_open_vs_1h_max_bp": float(x["bp_raw"].max()), "raw_close_vs_1530_close_le_1bp": int((x["bp_close"].drop_nulls() <= 1).sum()),
                             "raw_close_vs_1530_close_median_bp": float(x["bp_close"].drop_nulls().median()) if x["bp_close"].drop_nulls().len() else None,
                             "factor_one_days": int(((x["f"] - 1).abs() < 1e-9).sum())}
        adj_matches_only_fac1 = bool(k.filter(pl.col("bp_adj") <= 1).filter((pl.col("f") - 1).abs() > 1e-9).height == 0)
        y = k.filter(pl.col("o_5m").is_not_null())
        # ex-dividend days in the 1h window: adjusted gap - raw gap = - step of ln f (the dividend added back)
        ex = steps.filter(pl.col("ds") >= "2024-01-01")["ds"].to_list()
        out["etf"][sym] = {"rows_common": n, "cotx_close_eq_ext_adj_close": adj_eq, "one_factor_for_open_and_close": same_fac,
                           "factor_noise_p99_off_step": float(np.quantile(noise, 0.99)), "factor_step_median": float(steps["dlf"].abs().median()),
                           "factor_steps": steps.height, "factor_steps_per_year": dict(zip(st_years["y"].to_list(), st_years["len"].to_list(), strict=True)),
                           "factor_equal_one_from": fac1_from, "halves": halves, "adj_matches_only_where_factor_is_1": adj_matches_only_fac1,
                           "five_min_days": y.height, "raw_open_vs_5m_first_le_1bp": int((y["bp_5m"] <= 1).sum()),
                           "open_1h_eq_5m_first_le_0_1bp": int((y["bp_1h5m"] <= 0.1).sum()), "ex_dividend_dates_2024_2026": ex}
        out["checks"][f"etfopen_{sym}_cotx_is_adjusted"] = bool(adj_eq >= 0.99 * n and same_fac >= 0.99 * n)
        out["checks"][f"etfopen_{sym}_adj_matches_only_factor_1"] = adj_matches_only_fac1
        full = [v for y, v in zip(st_years["y"].to_list(), st_years["len"].to_list(), strict=True) if "2007" <= y <= "2025"]   # QQQ paid annually / semi-annually before 2006
        out["checks"][f"etfopen_{sym}_factor_steps_quarterly"] = bool(full and all(3 <= v <= 6 for v in full))
        if sym == "IVV":
            out["checks"]["etfopen_IVV_raw_open_is_0930_open_every_half"] = bool(all(v["raw_open_vs_1h_le_1bp"] >= OPEN_MATCH_MIN * v["days"] for v in halves.values()))
    # stale opens, bad opens, open == close, extra rows per ETF and era (equity + non-equity + index arm)
    flags = {}
    for sym in C.EQUITY_ETFS + C.NONEQ_ETFS:
        r = DA.rows(sym)
        flags[sym] = _flag_counts(r) | {"first": r["ds"].min(), "last": r["ds"].max(), "extra_rows_non_nyse": int(r["n_extra_rows"][0])}
    for sym in C.INDEX_ARM:
        r = DA.rows(sym, "index").filter(pl.col("ds") >= "2000-01-01")
        flags[f"IDX_{sym}"] = _flag_counts(r) | {"first": r["ds"].min(), "last": r["ds"].max()}
    out["flags"] = flags
    out["checks"]["equity_etf_stale_opens_le_5_per_era"] = bool(all(flags[s]["stale"].get(e, 0) <= 5 for s in C.EQUITY_ETFS for e in ("A", "B", "HO")))
    out["finding"] = ("cotx/raw holds yfinance auto_adjust=True OHLC (every price scaled by the dividend / split factor; close = the raw "
                      "file's adj_close), while the ext 1h bars are raw: the pilot compared an adjusted daily open with a raw 1h open, so "
                      "they matched only after the last ex-dividend date (factor 1). The raw daily open is the 09:30 bar's open.")
    C.save("premise_b.json", out)
    C.log("b:", out["checks"])
    return out


def _flag_counts(r: pl.DataFrame) -> dict:
    res = {}
    for nm, m in (("stale", pl.col("stale") & pl.col("kind").is_in(["weekday", "monday", "post_holiday"])), ("bad", pl.col("bad")),
                  ("oc0", pl.col("oc0")), ("hole", pl.col("kind") == "hole")):
        x = r.filter(m).group_by("seg").len()
        res[nm] = dict(zip(x["seg"].to_list(), x["len"].to_list(), strict=True))
    return res


# ================================================================================================ c: calendar and counts
def premise_c() -> dict:
    from ai_trader.features.seasonality import NYSE_HOLIDAYS
    from ai_trader.research.tfsessx import common as TC

    out = {"checks": {}}
    rule = {x for x in C.HOLIDAYS if "2020" <= x[:4] <= "2027"}
    seas = {d.isoformat() for d in NYSE_HOLIDAYS}
    out["checks"]["calendar_eq_seasonality_2020_2027"] = rule == seas
    out["calendar_vs_seasonality"] = {"only_rule": sorted(rule - seas), "only_seasonality": sorted(seas - rule)}
    r24 = {x for x in C.HOLIDAYS if "2024" <= x[:4] <= "2026"}
    out["checks"]["calendar_eq_tfsessx_2024_2026"] = r24 == set(TC.HOLIDAYS)
    out["checks"]["early_eq_tfsessx_2024_2026"] = {x for x in C.EARLY if "2024" <= x[:4] <= "2026"} == set(TC.EARLY)
    # the data: weekdays with no row in any equity ETF file, 2000-05-26 (IWM listed) .. 2026-12-21
    have = set()
    raw = {s: DA.read_daily(s) for s in C.EQUITY_ETFS}
    for s in C.EQUITY_ETFS:
        have |= set(raw[s].filter((pl.col("ds") >= "2000-05-26") & (pl.col("ds") <= "2026-12-21"))["ds"].to_list())
    from datetime import date, timedelta

    d, e, missing = date(2000, 5, 26), date(2026, 12, 21), set()
    while d <= e:
        if d.weekday() <= 4 and d.isoformat() not in have:
            missing.add(d.isoformat())
        d += timedelta(days=1)
    hol = {x for x in C.HOLIDAYS if "2000-05-26" <= x <= "2026-12-21"}
    out["calendar_vs_data"] = {"missing_weekdays": len(missing), "rule_holidays": len(hol), "missing_not_holiday": sorted(missing - hol),
                               "holiday_with_rows": sorted(hol - missing)}
    out["checks"]["calendar_eq_data_2000_2026"] = missing == hol
    # counts per era and ETF (rows used, kinds) -- counts only
    counts = {}
    for s in C.EQUITY_ETFS + C.NONEQ_ETFS:
        u = DA.used(DA.rows(s))
        x = u.group_by(["seg", "kind"]).len()
        counts[s] = {f"{a}:{b}": int(n) for a, b, n in zip(x["seg"], x["kind"], x["len"], strict=True)}
    tabs = DA.equity_tables()
    seg_days = {}
    for e, (lo, hi) in list(C.ERAS.items()) + [("gap", C.GAP_ARM), ("HO", C.HO)]:
        M = DA.day_matrix(tabs, lo, hi)
        seg_days[e] = {"days": len(M["days"]), "etf_days": float(M["N"].sum()), "mondays_etf_rows": float(M["N"][M["kind"] == "monday"].sum()),
                       "post_holiday_etf_rows": float(M["N"][M["kind"] == "post_holiday"].sum()), "weeks": int(len(np.unique(M["week"]))),
                       "early_days": int(sum(1 for x in M["days"] if x in C.EARLY))}
    out["counts"] = counts
    out["segments"] = seg_days
    out["checks"]["eras_ge_3000_days"] = bool(all(seg_days[e]["days"] >= 3000 for e in C.ERAS))
    out["checks"]["ho_ge_100_days"] = bool(seg_days["HO"]["days"] >= 100)
    out["checks"]["mondays_ge_100_per_etf_per_era"] = bool(all(seg_days[e]["mondays_etf_rows"] / 4 >= C.MIN_MONDAYS for e in C.ERAS))
    C.save("premise_c.json", out)
    C.log("c:", out["checks"], seg_days)
    return out


# ================================================================================================ d: null simulations and power
def _t4(rng, shape) -> np.ndarray:
    return rng.standard_t(4, shape) / math.sqrt(2.0)


def _sim_values(M: dict, rng, c_gap: float, m_mon: float = 1.0, rho: float = 0.8, phi: float = 0.98, sd: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """Simulated A = g^2, B = oc^2 on the real design (day x ETF used mask): a common daily log-variance AR(1) (phi, sd; t(4)
    shocks), cross-ETF correlation rho in the shocks, oc variance v, gap variance c v / 6.5 (x m on Mondays)."""
    n, S = M["N"].shape
    lv = np.empty(n)
    lv[0] = 0.0
    e = _t4(rng, n) * sd * math.sqrt(1 - phi * phi)
    for i in range(1, n):
        lv[i] = phi * lv[i - 1] + e[i]
    v = np.exp(lv - lv.mean())[:, None]
    z1, z2 = _t4(rng, (n, 1)), _t4(rng, (n, 1))
    oc = np.sqrt(v) * (math.sqrt(rho) * z1 + math.sqrt(1 - rho) * _t4(rng, (n, S)))
    mult = np.where(M["kind"] == "monday", m_mon, 1.0)[:, None]
    g = np.sqrt(c_gap * v * mult / C.CASH_HOURS) * (math.sqrt(rho) * z2 + math.sqrt(1 - rho) * _t4(rng, (n, S)))
    return (g ** 2) * M["N"], (oc ** 2) * M["N"]


def premise_d() -> dict:
    out = {"checks": {}, "G": {}, "M": {}}
    tabs = DA.equity_tables()
    segs = {**C.ERAS, "HO": C.HO}
    Ms = {e: DA.day_matrix(tabs, lo, hi) for e, (lo, hi) in segs.items()}
    Wg = {e: C.stationary_counts(len(Ms[e]["days"]), C.N_BOOT, SEED_SIM + 1 + i) for i, e in enumerate(segs)}
    rng = np.random.default_rng(SEED_SIM)
    for c in (1.0, 1.25, 1.5, 3.0, 6.0):
        res = {e: {"G": [], "pass": [], "fail": []} for e in segs}
        joint = []
        for _ in range(N_SIM_SIZE if c == 1.0 else N_SIM):
            ok_all = True
            for e in segs:
                A, B = _sim_values(Ms[e], rng, c)
                G, ps, fl = ST.g_quick(A, B, Wg[e])
                res[e]["G"].append(G)
                res[e]["pass"].append(ps)
                res[e]["fail"].append(fl)
                ok_all &= ps
            joint.append(ok_all)
        out["G"][f"c={c}"] = {e: {"mean_G": float(np.mean(v["G"])), "pass": float(np.mean(v["pass"])), "fail": float(np.mean(v["fail"]))} for e, v in res.items()}
        out["G"][f"c={c}"]["joint_pass"] = float(np.mean(joint))
        C.log("d: G", c, out["G"][f"c={c}"])
    g1 = out["G"]["c=1.0"]
    # sizes at the boundary (1,000 replications): IS eras <= 0.07; the 121-day holdout <= 0.10 (ratio-of-sums small-sample
    # bias under t(4) shocks; disclosed, the boundary is far below every plausible level); recovery within 5 % (IS) / 10 % (HO)
    out["checks"]["G_null_size_IS_le_0_07"] = bool(all(g1[e]["pass"] <= 0.07 for e in C.ERAS))
    out["checks"]["G_null_size_HO_le_0_10"] = bool(g1["HO"]["pass"] <= 0.10)
    out["checks"]["G_null_recovers_c"] = bool(all(abs(out["G"][f"c={c}"][e]["mean_G"] / c - 1) < (0.10 if e == "HO" else 0.05)
                                                  for c in (1.0, 1.5, 6.0) for e in segs))
    # M: Monday gap variance = m x the weekday gap variance (no weekend news: m = 1)
    Wm = {}
    Tm = {}
    for i, e in enumerate(C.ERAS):
        M = Ms[e]
        T = ST.week_totals(M["A"], M["N"], M["kind"], M["week"])
        Wm[e] = C.iid_counts(len(T["weeks"]), C.N_BOOT, SEED_SIM + 20 + i)
        Tm[e] = T
    for m in (1.0, 1.25, 1.6, 2.0):
        res = {e: {"M": [], "pass": [], "fail": []} for e in C.ERAS}
        joint = []
        for _ in range(N_SIM):
            ok_all = True
            for e in C.ERAS:
                M = Ms[e]
                A, _B = _sim_values(M, rng, 1.0, m_mon=m)
                T = ST.week_totals(A, M["N"], M["kind"], M["week"])
                Mv, ps, fl = ST.m_quick(T, Wm[e], math.log(C.M_BAR))
                res[e]["M"].append(Mv)
                res[e]["pass"].append(ps)
                res[e]["fail"].append(fl)
                ok_all &= ps
            joint.append(ok_all)
        out["M"][f"m={m}"] = {e: {"mean_M": float(np.mean(v["M"])), "pass": float(np.mean(v["pass"])), "fail": float(np.mean(v["fail"]))} for e, v in res.items()}
        out["M"][f"m={m}"]["joint_pass"] = float(np.mean(joint))
        C.log("d: M", m, out["M"][f"m={m}"])
    out["checks"]["M_no_weekend_news_never_passes"] = bool(all(out["M"]["m=1.0"][e]["pass"] <= 0.01 for e in C.ERAS))
    out["checks"]["M_boundary_size_le_0_07"] = bool(all(out["M"]["m=1.25"][e]["pass"] <= 0.07 for e in C.ERAS))
    out["checks"]["M_null_recovers_m"] = bool(all(abs(out["M"]["m=2.0"][e]["mean_M"] / 2.0 - 1) < 0.08 for e in C.ERAS))
    # REP-ONGAP-ETF-L: the 2026 HO design stands in for 2027 H1 (about 120 days x 4 ETFs)
    out["ONGAP_L_power_on_HO_design"] = {f"c={c}": out["G"][f"c={c}"]["HO"]["pass"] for c in (1.0, 1.5, 3.0, 6.0)}
    out["tf4h_l"] = sim_tf4h()
    out["checks"]["tf4h_l_boundary_size_le_0_07"] = bool(out["tf4h_l"]["R=1.25"]["pass"] <= 0.07)
    out["checks"]["tf4h_l_ratio1_never_passes"] = bool(out["tf4h_l"]["R=1.0"]["pass"] <= 0.01)
    out["tfwin"] = sim_tfwin()
    # the ETF arm cannot pass a max / min rule at realistic HO hit counts (TFSESSX HO: 1.5 hits in 954 non-spanning ETF origins):
    # design change before registration, the verdict rests on the futures arm; the ETF arm is reported
    out["checks"]["tfwin_futures_equal_rates_power_ge_0_5"] = bool(out["tfwin"]["equal|futures"]["pass"] >= 0.5)
    out["checks"]["tfwin_futures_equal_rates_rarely_fail"] = bool(out["tfwin"]["equal|futures"]["fail"] <= 0.05)
    C.save("premise_d.json", out)
    return out


def sim_tf4h(n_sim: int = 150) -> dict:
    """AUD-SIG-TF4H-L statistic on the 2026 HO later-universe design (real sig4, real symbol-day clusters): r = sqrt(R) sig4 t4."""
    from ai_trader.research.sessig import stats as SST
    from ai_trader.research.tfrisk import stats as TRS

    d = pl.read_parquet(C.OUT / "tf4h_ho_design.parquet")
    sig, cl = d["sig4"].to_numpy(), d["cl"].to_numpy()
    rng = np.random.default_rng(SEED_SIM + 40)
    out = {}
    for R in (1.0, 1.25, 1.5, 1.94, 2.77):
        ps = []
        for _ in range(n_sim):
            r = math.sqrt(R) * sig * _t4(rng, len(sig))
            res = TRS.tfsess(r, sig, cl, n_boot=1000, seed=int(rng.integers(1 << 30)))
            rule = SST.lr_rule(res, C.TF4H_BAR, C.TF4H_BAR, "up")
            ps.append(bool(rule["bound_ok"] and rule["point_ok"] and (rule["p"] or 1) < 0.05))
        out[f"R={R}"] = {"pass": float(np.mean(ps)), "bars": len(sig), "symbols": int(d["symbol"].n_unique())}
        C.log("d: tf4h_l", R, out[f"R={R}"])
    return out


def sim_tfwin(n_sim: int = 200) -> dict:
    """OSA-TFWIN-FACT rule on the HO origin design (origins per bucket per day of each arm, from the windows only: no hit is
    read): hits ~ (Bernoulli(p) + Bernoulli(p)) / 2 with p = 0.02 in every bucket ('equal') or 2x / 3x in one bucket."""
    from . import stops as SP

    fp = {s: SP.fut_panel(s) for s in SP.FUT}
    eg = {s: SP.etf_grid(s) for s in SP.WIN_ETFS}
    design = {}
    rows = []
    for s in SP.FUT:
        a = SP._fut_arrays(fp[s])
        idx, valid = ST.windows(a["t"], C.WIN_H, C.H1, False)
        ok = valid & a["start_ok"] & np.isfinite(a["h"][idx]).all(axis=1) & (a["seg"] == "HO")
        b = SP.fut_bucket(a["hr"])
        rows.append((a["td"][ok & (b != "")], b[ok & (b != "")]))
    design["futures"] = (np.concatenate([r[0] for r in rows]), np.concatenate([r[1] for r in rows]), list(C.FUT_BUCKETS))
    rows = []
    for s in SP.WIN_ETFS:
        a = SP._etf_arrays(eg[s])
        idx, valid = ST.windows(a["t"], C.WIN_H, 1, False)
        ok = valid & a["start_ok"] & np.isfinite(a["h"][idx]).all(axis=1) & (a["seg"] == "HO")
        rows.append((a["td"][ok], SP.etf_bucket(a["hr"][ok])))
    design["etf"] = (np.concatenate([r[0] for r in rows]), np.concatenate([r[1] for r in rows]), list(C.ETF_BUCKETS))
    rng = np.random.default_rng(SEED_SIM + 60)
    out = {"origins": {k: int(len(v[0])) for k, v in design.items()}}
    for nm, mult in (("equal", 1.0), ("one_bucket_2x", 2.0), ("one_bucket_3x", 3.0)):
        for arm, (td, bk, buckets) in design.items():
            ps, fl = [], []
            for _ in range(n_sim):
                p = np.full(len(td), 0.02)
                p[bk == buckets[0]] *= mult
                y = (rng.random(len(td)) < p).astype(float) / 2 + (rng.random(len(td)) < p).astype(float) / 2
                T = ST.bucket_totals(td, bk, y, buckets)
                r = ST.maxmin_test(T, n_boot=500, seed=int(rng.integers(1 << 30)))
                ps.append(r["pass"])
                fl.append(r["fail"])
            out[f"{nm}|{arm}"] = {"pass": float(np.mean(ps)), "fail": float(np.mean(fl))}
            C.log("d: tfwin", nm, arm, out[f"{nm}|{arm}"])
    for nm in ("equal", "one_bucket_2x", "one_bucket_3x"):
        out[nm] = {"pass": out[f"{nm}|futures"]["pass"] * out[f"{nm}|etf"]["pass"], "fail": 1 - (1 - out[f"{nm}|futures"]["fail"]) * (1 - out[f"{nm}|etf"]["fail"])}
    return out


# ================================================================================================ e: code checks
def premise_e() -> dict:
    from . import stops as SP

    ch = {}
    ch["classify_weekday"] = DA.classify("2024-03-05", "2024-03-06") == "weekday"
    ch["classify_monday"] = DA.classify("2024-03-01", "2024-03-04") == "monday"
    ch["classify_post_holiday_mlk"] = DA.classify("2024-01-12", "2024-01-16") == "post_holiday"
    ch["classify_post_holiday_july4"] = DA.classify("2024-07-03", "2024-07-05") == "post_holiday"
    ch["classify_hole"] = DA.classify("2024-03-01", "2024-03-05") == "hole"
    ch["classify_sandy"] = DA.classify("2012-10-26", "2012-10-31") == "post_holiday"
    rng = np.random.default_rng(1)
    idx = C.stationary_idx(1000, rng)
    ch["stationary_idx_range"] = bool(idx.min() >= 0 and idx.max() < 1000 and len(idx) == 1000)
    runs = np.sum(np.diff(idx) != 1)
    ch["stationary_idx_mean_block_near_5"] = bool(3.5 < 1000 / (runs + 1) < 7.0)
    t = np.array([0, 1, 2, 4, 5, 6, 7]) * C.H1
    _, v = ST.windows(t, 3, C.H1, False)
    ch["windows_break"] = v.tolist() == [True, False, False, True, True, False, False]
    f = {h: 1.0 for h in range(24)}
    f.pop(17)
    sf = SP.slot_factors(f)
    ch["slot_factors_mean_1"] = abs(np.mean(list(sf.values())) - 1) < 1e-12
    ch["slot_factor_open_largest"] = sf[0] == max(sf.values())
    ch["g_test_ratio"] = abs(ST.g_test(np.full((100, 1), 2.0), np.full((100, 1), 6.5), n_boot=50)["G"] - 2.0) < 1e-12
    out = {"checks": {f"code_{k}": bool(v) for k, v in ch.items()}}
    C.save("premise_e.json", out)
    return out


# ================================================================================================ f: pins
def premise_f() -> dict:
    from . import later as L

    got = L.pins()
    same = bool(L.PINS) and got == L.PINS
    out = {"checks": {"later_pins_frozen": same}, "n_pins": len(got), "pins": got, "diff": sorted(k for k in got if L.PINS.get(k) != got[k])}
    C.save("premise_f.json", out)
    return out


STEPS = {"a": premise_a, "b": premise_b, "c": premise_c, "d": premise_d, "e": premise_e, "f": premise_f}


def combine() -> dict:
    checks, have = {}, {}
    for k in STEPS:
        if C.exists(f"premise_{k}.json"):
            p = C.load(f"premise_{k}.json")
            checks.update(p["checks"])
            have[k] = True
        else:
            have[k] = False
    pr = {"all_pass": bool(all(have.values()) and all(checks.values())), "checks": checks, "steps": have,
          "n_pins": C.load("premise_f.json")["n_pins"] if have["f"] else None}
    C.save("premise.json", pr)
    return pr


if __name__ == "__main__":
    for s in sys.argv[1:] or list(STEPS):
        t0 = time.time()
        STEPS[s]()
        C.log(s, "done", f"{time.time() - t0:.0f}s")
    pr = combine()
    print({"all_pass": pr["all_pass"], "failed": [k for k, v in pr["checks"].items() if not v]})
