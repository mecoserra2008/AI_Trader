"""TFSESSX premise D-TFSESSX-P (charter v4 PS-1 / PS-1(d) / RB-1 / IP-1), run before registering and before any statistic on
a TFSESSX target.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 \
        --name tfsessx -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.tfsessx.premise [a b c d e] [final]

  a  RB-1 reproductions: AUD-SIG-TFSESS (TFRISK, 2.50x IS / 2.05x HO) rebuilt from the lake with tfrisk.data / tfrisk.stats;
     AUD-SIG-TF4H (SESSIG, 2.77x / 1.94x) rebuilt with sessig.data.panel_4h / tfrisk.stats; the house sigma path used here
     (tfrisk.dchecks.house_sigma_series) equals SIGAUD's (sigaud.data.house_series = research.frame.add_robust_vol) on a perp
     test series (BY1H BTCUSDT 2026-07 .. 11) and on ES itself, and features.vol_models.run(bias_correct, no weekend).
  b  D-EXT1H-QA: alignment, DST, the 17:00-18:00 ET break, holidays and early closes against the ETF bars, duplicates,
     partial bars, defect bars and dates, expiry weeks, removed shares, the session function against tfrisk's on 2026 and
     against features.seasonality's closures, TFTRAIT's bucket mapping, the first-cash-bar gap definition; input sha256.
  c  counts per id and segment (no statistic on a target).
  d  PS-1(d) null simulations: every registered metric on simulated bars with the real design (timestamps, removals,
     sessions, segments, house sigma, clusters) and no intraday seasonality (iid Student-t 5; GARCH(1,1)-t with ES's IS
     persistence): R, R4, G, the span ratio and the transfer metric must sit at their null values within the MC band.
  e  realistic power: the same simulators with the pre-stated smaller effects injected (R 1.7, R4 1.6, G 3.0, span 3.25,
     transfer mismatch curve); analytic rule per replicate (disclosed: the run's decisive p is the bootstrap's).
  final  premise.json (all checks, sha256 pins, powers) for RB-1.
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np
import polars as pl

from . import build as BU
from . import common as C
from . import data as DA
from . import stats as ST

N_NULL = 200
N_GARCH = 60
N_POW = 150
SEED_SIM = C.SEED + 500


# ================================================================================================ a: RB-1 reproductions
def premise_a() -> dict:
    out = {"checks": {}}
    # AUD-SIG-TFSESS (tfrisk.run.tfsess's stock / ETF cash arm, recomputed here; nothing written to tfrisk's folder)
    from ai_trader.research.tfrisk import common as TC
    from ai_trader.research.tfrisk import data as TD
    from ai_trader.research.tfrisk import stats as TS
    from ai_trader.research.tfrisk.run import arm_of

    pub = TC.load("res_tfsess.json")["segments"]
    tf = TC.tradfi_types()
    panel = pl.concat([x for x in (TD.tfsess_symbol(s) for s in sorted(tf)) if x.height])
    panel = panel.with_columns(pl.col("symbol").map_elements(lambda s: arm_of(s, tf), return_dtype=pl.Utf8).alias("arm"),
                               (pl.col("symbol") + "_" + pl.col("day").cast(pl.Utf8)).alias("cl"))
    rep = {}
    for seg, (lo, hi) in (("IS", TD.IS), ("HO", TD.HO)):
        q = panel.filter((pl.col("ts") >= lo) & (pl.col("ts") < hi) & pl.col("sig").is_finite() & (pl.col("arm") == "stock_etf")
                         & (pl.col("session") == "us_cash"))
        r = TS.tfsess_rule(TS.tfsess(q["r"].to_numpy(), q["sig"].to_numpy(), q["cl"].to_numpy()), math.log(1.2), math.log(1.5), "up")
        p = pub[seg]["stock_etf:cash"]
        rep[seg] = {"L": r["L"], "ratio": r["ratio"], "lb95": r["lb95"], "n": r["n"], "published_L": p["L"], "published_lb95": p["lb95"],
                    "published_n": p["n"], "dL": abs(r["L"] - p["L"]), "dlb": abs(r["lb95"] - p["lb95"])}
        out["checks"][f"rb1_tfsess_{seg}"] = bool(rep[seg]["dL"] < 1e-9 and rep[seg]["dlb"] < 1e-9 and r["n"] == p["n"])
    out["tfsess"] = rep
    C.log("a: tfsess", {k: (v["ratio"], v["published_L"]) for k, v in rep.items()})
    # AUD-SIG-TF4H (sessig.run.tf4h's stock / ETF cash2h arm)
    from ai_trader.research.sessig import common as SC
    from ai_trader.research.sessig import data as SD
    from ai_trader.research.sessig import fp as SF

    pub4 = SC.load("res_tf4h.json")["segments"]
    tf2 = SC.tradfi_types()
    uni = list(SC.load("universe.json")["universe"])
    p4 = pl.concat([x for x in (SD.panel_4h(s) for s in uni) if x.height], how="diagonal_relaxed")
    p4 = p4.with_columns(pl.col("symbol").map_elements(lambda s: SC.arm_of(s, tf2), return_dtype=pl.Utf8).alias("arm"))
    p4 = p4.with_columns(pl.Series("seg", SF.seg_of(p4["ts"].to_numpy()).astype(str)), np.log(pl.col("close") / pl.col("open")).alias("r"),
                         (pl.col("symbol") + "_" + pl.col("day").cast(pl.Utf8)).alias("cl"))
    rep4 = {}
    for seg in ("IS", "HO"):
        a = p4.filter((pl.col("seg") == seg) & (pl.col("arm") == "stock_etf") & pl.col("sig4").is_finite() & (pl.col("cash_min") >= 120))
        r = TS.tfsess(a["r"].to_numpy(), a["sig4"].to_numpy(), a["cl"].to_numpy())
        lb = float(np.nanquantile(r["boot"], 0.05))
        p = pub4[seg]["stock_etf:cash2h"]
        rep4[seg] = {"L": r["L"], "ratio": math.exp(r["L"]), "lb95": lb, "n": r["n"], "published_L": p["L"], "published_lb95": p["lb95"],
                     "published_n": p["n"], "dL": abs(r["L"] - p["L"]), "dlb": abs(lb - p["lb95"])}
        out["checks"][f"rb1_tf4h_{seg}"] = bool(rep4[seg]["dL"] < 1e-9 and rep4[seg]["dlb"] < 1e-9 and r["n"] == p["n"])
    out["tf4h"] = rep4
    C.log("a: tf4h", {k: (v["ratio"], v["published_L"]) for k, v in rep4.items()})
    out |= house_equality()
    out["checks"].update(out.pop("house_checks"))
    C.save("premise_a.json", out)
    return out


def house_equality() -> dict:
    """The house sigma path here (tfrisk.dchecks.house_sigma_series) = SIGAUD's (sigaud.data.house_series, the research.frame
    path) = features.vol_models.run(VolModel(bias_correct=True, use_weekend=False)) on a perp test series and on ES."""
    from ai_trader.features.vol_models import VolModel, run
    from ai_trader.research.sigaud import common as SGC
    from ai_trader.research.sigaud.data import house_series

    res, chk = {}, {}
    by = pl.read_parquet(SGC.BY1H / "BTCUSDT.parquet", columns=["ts", "open", "high", "low", "close"]).sort("ts").unique("ts", keep="last").sort("ts")
    by = by.filter((pl.col("ts") >= C.ms(2026, 7, 1)) & (pl.col("ts") < C.ms(2026, 12, 1)))
    es = DA.raw("ES_F")
    f = DA.futures_flags(es)
    a = DA.adjust(es["t"].to_numpy().astype(np.int64), *(es[k].to_numpy().astype(float) for k in ("open", "high", "low", "close")), ~f["remove"])
    series = {"perp_BTCUSDT_by1h_2026H2": (by["ts"].to_numpy().astype(np.int64), by["open"].to_numpy(), by["high"].to_numpy(), by["low"].to_numpy(), by["close"].to_numpy()),
              "ES_F_adjusted": (a["t"], a["open"], a["high"], a["low"], a["close"])}
    for name, (t, o, h, lo, c) in series.items():
        tt, sig = DA.house(t, o, h, lo, c)
        s = house_series(pl.DataFrame({"ts": t, "open": o, "high": h, "low": lo, "close": c}))
        m1 = dict(zip(tt.tolist(), sig.tolist(), strict=True))
        m2 = dict(zip(s["ev"].tolist(), s["sig"].tolist(), strict=True))
        common_t = [x for x in tt.tolist() if x in m2 and np.isfinite(m1[x]) and np.isfinite(m2[x])]
        d12 = max(abs(m1[x] / m2[x] - 1) for x in common_t) if common_t else None
        # features.vol_models.run on the same post-burn-in returns
        keep = np.isin(t, tt)
        cc = c[keep]
        rr = np.r_[np.nan, np.diff(np.log(cc))]
        v = run(np.nan_to_num(rr), np.zeros(len(rr), bool), VolModel(bias_correct=True, use_weekend=False))["v_next"]
        s3 = np.r_[np.nan, np.sqrt(v)[:-1]]
        ok3 = np.isfinite(s3) & np.isfinite(sig)
        d13 = float(np.max(np.abs(s3[ok3] / sig[ok3] - 1))) if ok3.any() else None
        res[name] = {"n_compared_sigaud": len(common_t), "max_rel_diff_sigaud": d12, "n_compared_vol_models": int(ok3.sum()), "max_rel_diff_vol_models": d13}
        chk[f"house_eq_sigaud_{name}"] = bool(d12 is not None and d12 < 1e-9 and len(common_t) > 1000)
        chk[f"house_eq_vol_models_{name}"] = bool(d13 is not None and d13 < 1e-9)
    C.log("a: house", res)
    return {"house_sigma": res, "house_checks": chk}


# ======================================================================================================== b: D-EXT1H-QA
def premise_b() -> dict:
    from ai_trader.features.seasonality import NYSE_HOLIDAYS
    from ai_trader.research.tfrisk import common as TC
    from ai_trader.research.tflate import common as LC

    out = {"checks": {}, "futures": {}, "etf": {}}
    # session function and calendar
    hol = {d.isoformat() for d in NYSE_HOLIDAYS if 2024 <= d.year <= 2026}
    out["checks"]["holidays_eq_seasonality"] = hol == set(C.HOLIDAYS)
    out["checks"]["holidays_2026_eq_tfrisk"] = {d for d in C.HOLIDAYS if d.startswith("2026")} == set(TC.HOLIDAYS)
    out["checks"]["early_2026_eq_tfrisk"] = {d for d in C.EARLY if d.startswith("2026")} == set(TC.EARLY)
    grid = np.arange(C.ms(2026, 1, 1), C.ms(2026, 12, 31), 30 * C.MIN, dtype=np.int64)
    out["checks"]["session_eq_tfrisk_2026"] = bool(np.all(C.session_of(grid) == TC.session_of(grid)))
    out["checks"]["session_eq_tflate_2026"] = bool(np.all(C.session_of(grid) == LC.session_of(grid)))
    out["session_grid_points"] = int(len(grid))
    # ETFs
    for s in C.ETFS:
        d0 = pl.read_parquet(C.EXT / f"{s}_1h.parquet")
        d = DA.raw(s)
        p = DA.etf_panel(s)
        days = DA.nyse_days_between(p["ds"].min(), p["ds"].max())
        have = set(p["ds"].to_list())
        # early closes: the day's last bar opens before 15:30 ET (yfinance drops the final 12:30-13:00 half hour, so early-close
        # days hold the 09:30 .. 11:30 bars); the partial last data day (fetched 13:32 ET) is not a calendar fact and is skipped
        last_slot = p.group_by("ds").agg(pl.col("slot").max()).filter((pl.col("slot") < 6) & (pl.col("ds") != p["ds"].max()))["ds"].to_list()
        ed = sorted(set(last_slot))
        dt = DA.etf_days(p)
        ok_gap = dt.filter(pl.col("r_open").is_not_null())
        ident = (ok_gap["r_open"] - ok_gap["gap"] - ok_gap["intra"]).abs().max()
        rec = {"rows_file": d0.height, "rows_kept": d.height, "partial_dropped": d0.height - d.height, "first": C.iso(int(d["t"].min())),
               "last": C.iso(int(d["t"].max())), "dupes": int(d0["ts"].is_duplicated().sum()), "minutes": sorted(set(p["et_min"].to_list())),
               "et_hours": sorted(set(p["et_hour"].to_list())), "nyse_days": len(days), "nyse_days_missing": sorted(set(days) - have),
               "non_nyse_days_with_bars": sorted(have - set(days)), "early_close_days_seen": ed,
               "early_expected": sorted(d for d in C.EARLY if p["ds"].min() <= d <= p["ds"].max()),
               "open_bar_days": int(p.filter(pl.col("slot") == 0).height), "days_complete": int(dt["complete"].sum()),
               "days_prev_ok": int(dt["prev_ok"].sum()), "gap_identity_max_abs": float(ident) if ident is not None else None,
               "bars_off_grid": int((p["slot"] < 0).sum()), "nan_sigma_share": float(p["sig"].is_nan().mean())}
        dst = p.filter(pl.col("slot") == 0).with_columns(pl.col("t").map_elements(lambda x: (x // C.H1) % 24, return_dtype=pl.Int64).alias("utc_h"))
        rec["open_bar_utc_hours"] = dst.group_by("utc_h").len().sort("utc_h").to_dicts()
        out["etf"][s] = rec
        out["checks"][f"etf_{s}_grid"] = bool(rec["minutes"] == [30] and rec["bars_off_grid"] == 0 and rec["dupes"] == 0)
        out["checks"][f"etf_{s}_holidays"] = bool(not rec["nyse_days_missing"] and not rec["non_nyse_days_with_bars"])
        out["checks"][f"etf_{s}_early"] = bool(ed == rec["early_expected"])
        out["checks"][f"etf_{s}_gap_identity"] = bool(rec["gap_identity_max_abs"] is not None and rec["gap_identity_max_abs"] < 1e-12)
        out["checks"][f"etf_{s}_dst"] = bool({r["utc_h"] for r in rec["open_bar_utc_hours"]} == {13, 14})
    # futures
    for s in C.FUTURES:
        d0 = pl.read_parquet(C.EXT / f"{s}_1h.parquet")
        d = DA.raw(s)
        f = DA.futures_flags(d)
        p = DA.futures_panel(s)
        days = DA.nyse_days_between(min(f["ds"]), max(f["ds"]))
        e9 = set(np.asarray(f["ds"])[(f["et_hour"] == 9) & (f["et_min"] == 0)].tolist())
        miss9 = [x for x in days if x not in e9 and x not in C.EARLY]
        hols = sorted(set(np.asarray(f["ds"])[[x in C.HOLIDAYS for x in f["ds"]]].tolist()))
        per_day = p.filter(pl.col("seg").is_not_null()).group_by("td").len()
        rec = {"rows_file": d0.height, "rows_kept_raw": d.height, "partial_dropped": d0.height - d.height, "first": C.iso(int(d["t"].min())),
               "last": C.iso(int(d["t"].max())), "dupes": int(d0["ts"].is_duplicated().sum()), "bars_17h_removed": int(f["h17"].sum()),
               "bars_offgrid_removed": int(f["offgrid"].sum()), "offgrid_dates": sorted(set(np.asarray(f["ds"])[f["offgrid"]].tolist())),
               "defect_bars": [{"t": C.iso(int(t)), "open_gap": float(g)} for t, g in zip(d["t"].to_numpy()[f["defect"]], f["open_gap"][f["defect"]], strict=True)],
               "defect_dates": sorted(set(np.asarray(f["td"])[f["defect_date"]].tolist())), "expiry_week_dates_in_data": sorted(set(np.asarray(f["td"])[f["expiry"]].tolist())),
               "bars_removed": int(f["remove"].sum()), "share_removed": float(f["remove"].mean()), "bars_kept": p.height,
               "after_gap_bars": int(p["after_gap"].sum()), "scored": int(p["scored"].sum()),
               "nyse_days": len(days), "nyse_days_without_0900_bar": miss9, "holiday_dates_with_bars": hols,
               "bars_per_trade_date_median": float(per_day["len"].median()) if per_day.height else None,
               "nan_sigma_share_kept": float(p["sig"].is_nan().mean())}
        m9 = (p["et_hour"].to_numpy() == 9) & np.array([C.nyse_day(x) for x in p["ds"].to_list()])
        dst = p.filter(pl.Series(m9))
        rec["bar_0900_utc_hours"] = dst.with_columns(((pl.col("t") // C.H1) % 24).alias("utc_h")).group_by("utc_h").len().sort("utc_h").to_dicts()
        # TFTRAIT's bucket mapping (session at bar open) vs TFRISK's (bar midpoint), kept bars
        t = p["t"].to_numpy()
        so = C.session_of(t)
        sm = p["ses"].to_numpy()
        rec["bucket_mapping_open_vs_mid"] = pl.DataFrame({"open": so.astype(str), "mid": sm.astype(str)}).group_by(["open", "mid"]).len().sort(["open", "mid"]).to_dicts()
        out["futures"][s] = rec
        out["checks"][f"fut_{s}_no_dupes"] = rec["dupes"] == 0
        out["checks"][f"fut_{s}_dst"] = {r["utc_h"] for r in rec["bar_0900_utc_hours"]} == {13, 14}
        out["checks"][f"fut_{s}_0900_coverage"] = len(miss9) <= 0.05 * len(days)
        out["checks"][f"fut_{s}_removed_share_below_15pct"] = rec["share_removed"] < 0.15
        out["checks"][f"fut_{s}_offgrid_are_early_closes"] = set(rec["offgrid_dates"]) <= set(C.EARLY)
        out["checks"][f"fut_{s}_no_cash_bar_17h"] = rec["bars_17h_removed"] <= 20
    # input pins
    files = [f"data/raw/ext/{s}_1h.parquet" for s in (*C.FUTURES, *C.ETFS)] + ["data/research/tftrait/bars_screen.parquet"]
    out["sha256"] = {f: C.sha_file(C.ROOT / f) for f in files}
    import json

    tp = json.loads((C.TFT_OUT / "premise.json").read_text(encoding="utf-8"))
    out["checks"]["bars_screen_eq_tftrait_pin"] = out["sha256"]["data/research/tftrait/bars_screen.parquet"] == tp["sha256"]["bars_screen.parquet"]
    C.save("premise_b.json", out)
    C.log("b:", {k: v for k, v in out["checks"].items() if not v} or "all pass")
    return out


# ================================================================================================= c: counts per id / seg
def panels():
    return {s: DA.futures_panel(s) for s in C.FUTURES}


def premise_c() -> dict:
    fp = panels()
    f4 = {s: DA.futures_4h(s) for s in C.FUTURES}
    ep = {s: DA.etf_panel(s) for s in C.ETFS}
    ed = {s: DA.etf_days(ep[s]) for s in C.ETFS}
    out = {"REP-TFSESS-ES": {}, "REP-TF4H-ES": {}, "REP-TFOPEN-ETF": {}, "MEC-TFOPEN-SPAN": {}, "OSA-TFSESS-XFER": {}}
    for seg in C.SEGMENTS:
        r = {}
        for b in (*C.WEEKDAY_BUCKETS, "weekend"):
            days, _, _, n = BU.fut_totals(list(fp.values()), seg, (b,))
            r[b] = {"bars_pooled": n, "days": len(days)}
            for s in C.FUTURES:
                dd, _, _, ns = BU.fut_totals([fp[s]], seg, (b,))
                r[b][s] = {"bars": ns, "days": len(dd)}
        out["REP-TFSESS-ES"][seg] = r
        r4 = {}
        for kind in ("cash2h", "none", "partial", "all"):
            days, _, _, n = BU.fut4h_totals(list(f4.values()), seg, kind)
            r4[kind] = {"bars_pooled": n, "days": len(days)}
        out["REP-TF4H-ES"][seg] = r4
        days, _, _ = BU.g_arrays(ed, seg)
        out["REP-TFOPEN-ETF"][seg] = {"days_union": len(days)}
        out["REP-TFOPEN-ETF"][seg]["per_symbol_used"] = {s: int(ed[s].filter(pl.col("complete") & pl.col("prev_ok") & (pl.col("seg") == seg)).height) for s in C.ETFS}
        dg, _, _ = BU.fut_g_arrays(fp, seg)
        out["REP-TFOPEN-ETF"][seg]["fut_arm_days"] = len(dg)
        fr = [BU.fut_span_rows(fp[s]) for s in C.FUTURES]
        er = [BU.etf_span_rows(DA.etf_slots(ep[s])) for s in C.SPAN_ETFS]
        tf, te = BU.span_totals(fr, seg), BU.span_totals(er, seg)
        out["MEC-TFOPEN-SPAN"][seg] = {"futures": {"days": len(tf["days"]), "origins_span": float(tf["Ns"].sum()), "origins_other": float(tf["Nn"].sum())},
                                       "etf": {"days": len(te["days"]), "origins_span": float(te["Ns"].sum()), "origins_other": float(te["Nn"].sum())}}
    pp = DA.perp_panel()
    out["OSA-TFSESS-XFER"] = {"bars": pp.height, "symbols": int(pp["sym"].n_unique()), "clusters": int(pp["cl"].n_unique()),
                              "bars_by_bucket": pp.group_by("ses").len().sort("ses").to_dicts(), "first": C.iso(int(pp["ev"].min())), "last": C.iso(int(pp["ev"].max()))}
    chk = {}
    for seg in C.SEGMENTS:
        chk[f"tfsess_cash_days_{seg}"] = out["REP-TFSESS-ES"][seg]["us_cash"]["days"] >= (400 if seg == "IS" else 100)
        chk[f"tf4h_cash_days_{seg}"] = out["REP-TF4H-ES"][seg]["cash2h"]["days"] >= (400 if seg == "IS" else 100)
        chk[f"tfopen_days_{seg}"] = out["REP-TFOPEN-ETF"][seg]["days_union"] >= (400 if seg == "IS" else 100)
        chk[f"span_origins_{seg}"] = min(out["MEC-TFOPEN-SPAN"][seg]["futures"]["origins_span"], out["MEC-TFOPEN-SPAN"][seg]["etf"]["origins_span"]) >= 300
    chk["xfer_symbols"] = out["OSA-TFSESS-XFER"]["symbols"] >= 100
    out["checks"] = chk
    C.save("premise_c.json", out)
    C.log("c:", chk)
    return out


# ================================================================================================= d / e: simulations
def _t5(rng, shape):
    return rng.standard_t(5, size=shape) / math.sqrt(5 / 3)


def garch_params() -> dict:
    """GARCH(1,1)-t on ES's DAILY IS log returns (ES_F_1d, 2015-01-01 .. 2026-06-30). The null applies the simulated daily
    variance h_d to every bar of a trade date (the instrument's persistence at its own frequency, no intraday shape). Two
    earlier variants were dropped in the premise: an hourly fit (degenerates to IGARCH, alpha + beta = 1, because intraday
    seasonality looks like ARCH) and the daily persistence mapped to hourly (p ** (1 / 23) = 0.99992: the hourly variance
    path collapses over 12k bars)."""
    from arch import arch_model

    d = pl.read_parquet(C.EXT / "ES_F_1d.parquet").sort("ts")
    d = d.filter((pl.col("ts") >= pl.datetime(2015, 1, 1, time_zone="UTC")) & (pl.col("ts") < pl.datetime(2026, 7, 1, time_zone="UTC")))
    r = np.diff(np.log(d["close"].to_numpy().astype(float)))
    m = arch_model(r * 100, mean="Zero", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
    pr = m.params
    return {"alpha": float(pr["alpha[1]"]), "beta": float(pr["beta[1]"]), "nu": float(pr["nu"]),
            "persistence": float(pr["alpha[1]"] + pr["beta[1]"]), "n_days": int(len(r)), "level": "daily, applied per trade date"}


def _garch_scale(rng, days, g: dict | None) -> np.ndarray:
    """Per bar sqrt(h_d) of its trade date from a daily GARCH(1,1) with Student-t 5 innovations (1 when g is None)."""
    days = np.asarray(days).astype(str)
    if g is None:
        return np.ones(len(days))
    u, inv = np.unique(days, return_inverse=True)
    a, b = g["alpha"], g["beta"]
    w = max(1 - a - b, 1e-6)
    z = _t5(rng, len(u))
    h = np.empty(len(u))
    hv = 1.0
    for i in range(len(u)):
        h[i] = hv
        hv = w + a * hv * z[i] ** 2 + b * hv
    return np.sqrt(h / h.mean())[inv]


def sim_bars(n: int, sd: np.ndarray, rng, gap_sd: np.ndarray | None = None, sub: int = 12) -> dict[str, np.ndarray]:
    """n bars with per-bar sd (incl. any GARCH / seasonal factor), `sub` Student-t substeps, open = previous close + gap."""
    z = _t5(rng, (n, sub)) * (sd[:, None] / math.sqrt(sub))
    path = np.cumsum(z, axis=1)
    ret = path[:, -1]
    hi = np.maximum(0, path.max(axis=1))
    lo = np.minimum(0, path.min(axis=1))
    gap = np.zeros(n) if gap_sd is None else _t5(rng, n) * gap_sd
    lo_ = np.cumsum(np.r_[0.0, ret[:-1]]) + np.cumsum(gap)
    base = 8.0
    return {"open": np.exp(base + lo_), "close": np.exp(base + lo_ + ret), "high": np.exp(base + lo_ + hi), "low": np.exp(base + lo_ + lo)}


def sim_fut(p: pl.DataFrame, rng, g: dict | None, mult: np.ndarray | None = None) -> pl.DataFrame:
    """Simulated twin of a kept futures panel: same timestamps / labels / removals; r, sig, OHLC simulated."""
    n = p.height
    sd = 0.001 * _garch_scale(rng, p["td"].to_numpy(), g) * (np.sqrt(mult) if mult is not None else 1.0)
    b = sim_bars(n, sd, rng)
    t = p["t"].to_numpy().astype(np.int64)
    tt, sig = DA.house(t, b["open"], b["high"], b["low"], b["close"])
    sm = dict(zip(tt.tolist(), sig.tolist(), strict=True))
    s = np.array([sm.get(int(x), np.nan) for x in t], float)
    r = np.log(b["close"] / b["open"])
    sc = np.isfinite(s) & (s > 0) & ~p["after_gap"].to_numpy()
    return p.with_columns(pl.Series("r", r), pl.Series("sig", s), pl.Series("open", b["open"]), pl.Series("high", b["high"]),
                          pl.Series("low", b["low"]), pl.Series("close", b["close"]), pl.Series("scored", sc))


def sim_fut4h(p: pl.DataFrame) -> pl.DataFrame:
    """The primary 4h construction (complete quartets, link4h) on a simulated kept 1h panel."""
    a = {"t": p["t"].to_numpy().astype(np.int64), "open": p["open"].to_numpy(), "high": p["high"].to_numpy(), "low": p["low"].to_numpy(),
         "close": p["close"].to_numpy(), "after_gap": p["after_gap"].to_numpy()}
    q = DA.link4h(a, DA.agg4h(a["t"], a["open"], a["high"], a["low"], a["close"]))
    tt, sig = DA.house(q["t"], q["open"], q["high"], q["low"], q["close"])
    sm = dict(zip(tt.tolist(), sig.tolist(), strict=True))
    s = np.array([sm.get(int(x), np.nan) for x in q["t"]], float)
    r = np.log(q["close"] / q["open"])
    return pl.DataFrame({"t": q["t"], "r": r, "sig": s, "cash_min": DA.cash_minutes(q["t"]), "td": C.trade_date(q["t"]).astype(str),
                         "seg": C.seg_of(q["t"]).astype(str), "scored": np.isfinite(r) & np.isfinite(s) & (s > 0)})


def sim_etf(p: pl.DataFrame, rng, g: dict | None, gap_var: float = 0.0, open_mult: float = 1.0) -> pl.DataFrame:
    """Simulated twin of an ETF bar panel: per-hour variance 1 (the 15:30 bar 1/2), overnight gap variance gap_var (0: no
    seasonality), optional first-hour multiplier."""
    n = p.height
    slot = p["slot"].to_numpy()
    v = np.where(slot == 6, 0.5, 1.0) * np.where(slot == 0, open_mult, 1.0)
    gs = _garch_scale(rng, p["ds"].to_numpy(), g)
    sd = 0.002 * gs * np.sqrt(v)
    gsd = np.where(slot == 0, 0.002 * math.sqrt(gap_var) * gs, 0.0)
    b = sim_bars(n, sd, rng, gap_sd=gsd)
    t = p["t"].to_numpy().astype(np.int64)
    tt, sig = DA.house(t, b["open"], b["high"], b["low"], b["close"])
    sm = dict(zip(tt.tolist(), sig.tolist(), strict=True))
    s = np.array([sm.get(int(x), np.nan) for x in t], float)
    return p.with_columns(pl.Series("open", b["open"]), pl.Series("high", b["high"]), pl.Series("low", b["low"]), pl.Series("close", b["close"]),
                          pl.Series("sig", s), pl.Series("r_cc", np.r_[np.nan, np.diff(np.log(b["close"]))]), pl.Series("r_in", np.log(b["close"] / b["open"])))


def _band(x) -> dict:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "mean": float(x.mean()), "q025": float(np.quantile(x, 0.025)), "q975": float(np.quantile(x, 0.975))}


def null_fut(fp: dict, rng, g: dict | None, reps: int, mult_fn=None) -> dict:
    """R (cash), extended, closed weekday, R4 (cash2h), the 09:00 ET no-gap arm and the futures span ratio per segment."""
    res = {seg: {"R": [], "R_pass": [], "R4": [], "R4_pass": [], "ext": [], "closed": [], "span": [], "span_pass": [], "g_fut": []} for seg in C.SEGMENTS}
    for _ in range(reps):
        sims = {}
        for s, p in fp.items():
            mult = mult_fn(p) if mult_fn else None
            sims[s] = sim_fut(p, rng, g, mult)
        s4 = [sim_fut4h(x) for x in sims.values()]
        rows = [BU.fut_span_rows(x) for x in sims.values()]
        for seg in C.SEGMENTS:
            _, A, B, _ = BU.fut_totals(list(sims.values()), seg, ("us_cash",))
            qr = ST.ratio_quick(A, B, C.H0_R)
            res[seg]["R"].append(math.exp(qr["L"]))
            res[seg]["R_pass"].append(qr["pass_an"])
            for nm, b in (("ext", "extended"), ("closed", "closed_weekday")):
                _, A, B, _ = BU.fut_totals(list(sims.values()), seg, (b,))
                res[seg][nm].append(float(A.sum() / B.sum()))
            _, A, B, _ = BU.fut4h_totals(s4, seg, "cash2h")
            q4 = ST.ratio_quick(A, B, C.H0_R)
            res[seg]["R4"].append(math.exp(q4["L"]))
            res[seg]["R4_pass"].append(q4["pass_an"])
            sq = ST.span_quick(BU.span_totals(rows, seg))
            res[seg]["span"].append(sq["ratio"])
            res[seg]["span_pass"].append(sq["pass_an"])
            _, A, B = BU.fut_g_arrays(sims, seg)
            if A.shape[0]:
                res[seg]["g_fut"].append(math.exp(ST.g_quick(A, B)["L"]))
    out = {}
    for seg, r in res.items():
        out[seg] = {k: (_band(v) if not k.endswith("_pass") else float(np.mean(v)) if v else None) for k, v in r.items()}
    return out


def null_etf(ep: dict, rng, g: dict | None, reps: int, gap_var: float = 0.0, open_mult: float = 1.0) -> dict:
    res = {seg: {"G": [], "G_pass": [], "span": [], "span_pass": []} for seg in C.SEGMENTS}
    for _ in range(reps):
        sims = {s: sim_etf(p, rng, g, gap_var, open_mult) for s, p in ep.items()}
        dt = {s: DA.etf_days(x) for s, x in sims.items()}
        rows = [BU.etf_span_rows(DA.etf_slots(sims[s])) for s in C.SPAN_ETFS]
        for seg in C.SEGMENTS:
            _, A, B = BU.g_arrays(dt, seg)
            qg = ST.g_quick(A, B)
            res[seg]["G"].append(math.exp(qg["L"]))
            res[seg]["G_pass"].append(qg["pass_an"])
            sq = ST.span_quick(BU.span_totals(rows, seg))
            res[seg]["span"].append(sq["ratio"])
            res[seg]["span_pass"].append(sq["pass_an"])
    return {seg: {k: (_band(v) if not k.endswith("_pass") else float(np.mean(v))) for k, v in r.items()} for seg, r in res.items()}


def xfer_sim(pp: pl.DataFrame, rng, f_true: dict, L_fut: dict, reps: int) -> dict:
    """Perp design (real sigma, sessions, clusters); r^2 = f_b sigma^2 z^2 (Student-t 5). Analytic rule per replicate."""
    ses = pp["ses"].to_numpy().astype(str)
    s2 = pp["s2"].to_numpy()
    u, inv = np.unique(pp["cl"].to_numpy().astype(str), return_inverse=True)
    k = len(u)
    fb = np.ones(len(ses))
    for b, f in f_true.items():
        fb[ses == b] = f
    passes, Lx = [], {b: [] for b in C.WEEKDAY_BUCKETS}
    for _ in range(reps):
        r2 = fb * s2 * _t5(rng, len(s2)) ** 2
        inside, gains, infl = True, [], np.zeros(k)
        for b in C.WEEKDAY_BUCKETS:
            m = ses == b
            A = np.bincount(inv[m], weights=r2[m], minlength=k)
            B = np.bincount(inv[m], weights=s2[m], minlength=k)
            Lh = math.log(A.sum() / B.sum())
            Lp = Lh - L_fut[b]
            zb = A / A.mean() - B / B.mean()
            se = math.sqrt(np.var(zb, ddof=1) / k)
            inside &= (C.BAND[0] <= Lp - 1.6449 * se) and (Lp + 1.6449 * se <= C.BAND[1])
            gains.append(abs(Lh) - abs(Lp))
            infl += (np.sign(Lh) - np.sign(Lp)) * zb / 3
            Lx[b].append(Lp)
        gain = float(np.mean(gains))
        seg_ = float(np.sqrt(np.var(infl, ddof=1) / k))
        p = ST.norm_sf(gain / seg_) if seg_ > 0 else 1.0
        passes.append(bool(inside and p < 0.05))
    return {"pass_rate": float(np.mean(passes)), "L_xfer": {b: _band(v) for b, v in Lx.items()}}


def premise_d() -> dict:
    rng = np.random.default_rng(SEED_SIM)
    fp = panels()
    ep = {s: DA.etf_panel(s) for s in C.ETFS}
    g = garch_params()
    C.log("d: garch", g)
    out = {"garch": g, "futures_iid": null_fut(fp, rng, None, N_NULL), "futures_garch": null_fut(fp, rng, g, N_GARCH)}
    C.log("d: futures done")
    out["etf_iid"] = null_etf(ep, rng, None, N_NULL // 2)
    out["etf_garch"] = null_etf(ep, rng, g, N_GARCH // 2)
    C.log("d: etf done")
    pp = DA.perp_panel()
    jan = {"us_cash": 2.051309567308735, "extended": 0.8585540532704785, "closed_weekday": 0.6298851146975408}   # JANREP frozen (TFRISK HO)
    out["xfer_exact_transfer"] = xfer_sim(pp, rng, jan, {b: math.log(v) for b, v in jan.items()}, 100)
    out["xfer_no_perp_seasonality"] = xfer_sim(pp, rng, dict.fromkeys(C.WEEKDAY_BUCKETS, 1.0), {b: math.log(v) for b, v in jan.items()}, 50)
    chk = {}

    def inband(b: dict, v: float = 1.0, tol: float = 0.10) -> bool:
        return bool(b.get("n", 0) > 0 and b["q025"] <= v <= b["q975"] and abs(b["mean"] - v) < tol)

    for nm in ("futures_iid", "futures_garch"):
        for seg in C.SEGMENTS:
            r = out[nm][seg]
            chk[f"null_{nm}_R_{seg}"] = inband(r["R"])
            chk[f"null_{nm}_R4_{seg}"] = inband(r["R4"])
            chk[f"null_{nm}_span_{seg}"] = inband(r["span"], 1.0, 0.25)
            chk[f"null_{nm}_fp_R_{seg}"] = (r["R_pass"] or 0) <= 0.05
            chk[f"null_{nm}_fp_R4_{seg}"] = (r["R4_pass"] or 0) <= 0.05
    for nm in ("etf_iid", "etf_garch"):
        for seg in C.SEGMENTS:
            r = out[nm][seg]
            chk[f"null_{nm}_G_{seg}"] = inband(r["G"], 1.0, 0.15)
            chk[f"null_{nm}_fp_G_{seg}"] = (r["G_pass"] or 0) <= 0.05
            chk[f"null_{nm}_fp_span_{seg}"] = (r["span_pass"] or 0) <= 0.05
    for b in C.WEEKDAY_BUCKETS:
        chk[f"null_xfer_exact_{b}"] = abs(out["xfer_exact_transfer"]["L_xfer"][b]["mean"]) < 0.03
    out["checks"] = chk
    C.save("premise_d.json", out)
    C.log("d:", {k: v for k, v in chk.items() if not v} or "all pass")
    return out


def _cash_mult(v: float, col: str = "ses"):
    def f(p: pl.DataFrame) -> np.ndarray:
        return np.where(p[col].to_numpy() == "us_cash", v, 1.0)
    return f


def _open_mult(v: float, cash: float = 1.0):
    def f(p: pl.DataFrame) -> np.ndarray:
        nyse = np.array([C.nyse_day(x) for x in p["ds"].to_list()])
        m = np.where(p["ses"].to_numpy() == "us_cash", cash, 1.0)
        return np.where((p["et_hour"].to_numpy() == 9) & nyse, v * cash, m)
    return f


def premise_e() -> dict:
    """Realistic power (GARCH-t base at ES's persistence; analytic rule per replicate). Effects are calibrated on short pilot
    runs so the simulated statistic's mean equals the pre-stated smaller effect."""
    rng = np.random.default_rng(SEED_SIM + 1)
    fp = panels()
    ep = {s: DA.etf_panel(s) for s in C.ETFS}
    g = C.load("premise_d.json")["garch"]
    out = {"calibration": {}}

    # R: find the cash multiplier giving mean R 1.7; R4 the one giving R4 1.6
    grid = (1.5, 2.0, 2.5, 3.0)
    cal = {v: null_fut(fp, rng, g, 6, _cash_mult(v)) for v in grid}
    rm = np.array([cal[v]["IS"]["R"]["mean"] for v in grid])
    r4 = np.array([cal[v]["IS"]["R4"]["mean"] for v in grid])
    vR = float(np.interp(C.EFFECT_R, rm, grid))
    vR4 = float(np.interp(C.EFFECT_R4, r4, grid))
    out["calibration"]["R_by_cash_mult"] = dict(zip(map(str, grid), rm.tolist(), strict=True))
    out["calibration"]["R4_by_cash_mult"] = dict(zip(map(str, grid), r4.tolist(), strict=True))
    out["calibration"]["v_R"], out["calibration"]["v_R4"] = vR, vR4
    C.log("e: calibration", out["calibration"])
    pr = null_fut(fp, rng, g, N_POW // 3, _cash_mult(vR))
    p4 = null_fut(fp, rng, g, N_POW // 3, _cash_mult(vR4))
    out["REP-TFSESS-ES"] = {"effect_R": {s: pr[s]["R"] for s in C.SEGMENTS}, "power_IS": pr["IS"]["R_pass"], "power_HO": pr["HO"]["R_pass"]}
    out["REP-TF4H-ES"] = {"effect_R4": {s: p4[s]["R4"] for s in C.SEGMENTS}, "power_IS": p4["IS"]["R4_pass"], "power_HO": p4["HO"]["R4_pass"]}
    # G: open-hour (gap + first hour) variance = 3 x an hour: gap variance 2
    pg = null_etf(ep, rng, g, N_POW // 3, gap_var=C.EFFECT_G - 1.0)
    out["REP-TFOPEN-ETF"] = {"effect_G": {s: pg[s]["G"] for s in C.SEGMENTS}, "power_IS": pg["IS"]["G_pass"], "power_HO": pg["HO"]["G_pass"]}
    # span: futures open-bar multiplier and ETF gap variance calibrated to a mean ratio about 3.25
    sg = (1.5, 2.0, 3.0, 4.0)
    cf = {v: null_fut(fp, rng, g, 4, _open_mult(v)) for v in sg}
    sf = np.array([cf[v]["IS"]["span"]["mean"] for v in sg])
    v_open = float(np.interp(3.25, sf, sg))
    eg = (0.25, 0.5, 1.0, 2.0)
    ce = {v: null_etf(ep, rng, g, 4, gap_var=v) for v in eg}
    se_ = np.array([ce[v]["IS"]["span"]["mean"] for v in eg])
    v_gap = float(np.interp(3.25, se_, eg))
    out["calibration"]["span_fut_by_open_mult"] = dict(zip(map(str, sg), sf.tolist(), strict=True))
    out["calibration"]["span_etf_by_gap_var"] = dict(zip(map(str, eg), se_.tolist(), strict=True))
    out["calibration"]["v_open"], out["calibration"]["v_gap"] = v_open, v_gap
    psf = null_fut(fp, rng, g, N_POW // 5, _open_mult(v_open))
    pse = null_etf(ep, rng, g, N_POW // 5, gap_var=v_gap)
    out["MEC-TFOPEN-SPAN"] = {"effect_fut": {s: psf[s]["span"] for s in C.SEGMENTS}, "effect_etf": {s: pse[s]["span"] for s in C.SEGMENTS},
                              "power_fut_IS": psf["IS"]["span_pass"], "power_fut_HO": psf["HO"]["span_pass"],
                              "power_etf_IS": pse["IS"]["span_pass"], "power_etf_HO": pse["HO"]["span_pass"]}
    m = out["MEC-TFOPEN-SPAN"]
    m["power_IS"], m["power_HO"] = m["power_fut_IS"] * m["power_etf_IS"], m["power_fut_HO"] * m["power_etf_HO"]
    # transfer: mismatch curve of the cash factor (other buckets exact)
    pp = DA.perp_panel()
    jan = {"us_cash": 2.051309567308735, "extended": 0.8585540532704785, "closed_weekday": 0.6298851146975408}
    curve = {}
    for dlt in (-0.2, -0.1, 0.0, 0.1, 0.2):
        Lf = {b: math.log(v) for b, v in jan.items()}
        Lf["us_cash"] += dlt
        curve[str(dlt)] = xfer_sim(pp, rng, jan, Lf, 40)["pass_rate"]
    out["OSA-TFSESS-XFER"] = {"pass_rate_by_cash_mismatch": curve, "power_HO": float(np.mean(list(curve.values())))}
    for h in ("REP-TFSESS-ES", "REP-TF4H-ES", "REP-TFOPEN-ETF", "MEC-TFOPEN-SPAN"):
        out[h]["power_joint"] = out[h]["power_IS"] * out[h]["power_HO"]
    out["OSA-TFSESS-XFER"]["power_joint"] = out["OSA-TFSESS-XFER"]["power_HO"]
    out["later_read_needed"] = {h: (out[h]["power_HO"] < 0.5) for h in ("REP-TFSESS-ES", "REP-TF4H-ES", "REP-TFOPEN-ETF", "MEC-TFOPEN-SPAN", "OSA-TFSESS-XFER")}
    out["checks"] = {"power_computed": True}
    C.save("premise_e.json", out)
    C.log("e:", {h: (out[h].get("power_IS"), out[h]["power_HO"]) for h in ("REP-TFSESS-ES", "REP-TF4H-ES", "REP-TFOPEN-ETF", "MEC-TFOPEN-SPAN", "OSA-TFSESS-XFER")})
    return out


def final() -> dict:
    parts = {k: C.load(f"premise_{k}.json") for k in "abcde"}
    checks = {f"{k}:{n}": bool(v) for k, p in parts.items() for n, v in p.get("checks", {}).items()}
    pins = {"tfsessx.data.futures_flags": C.src_sha(DA.futures_flags), "tfsessx.data.adjust": C.src_sha(DA.adjust),
            "tfsessx.data.futures_panel": C.src_sha(DA.futures_panel), "tfsessx.data.etf_days": C.src_sha(DA.etf_days),
            "tfsessx.stats.ratio_test": C.src_sha(ST.ratio_test), "tfsessx.stats.g_test": C.src_sha(ST.g_test),
            "tfsessx.stats.span_test": C.src_sha(ST.span_test), "tfsessx.stats.xfer_test": C.src_sha(ST.xfer_test),
            "tfsessx.common.session_of": C.src_sha(C.session_of)}
    out = {"checks": checks, "all_pass": all(checks.values()), "sha256": parts["b"]["sha256"], "code_pins": pins,
           "power": {h: {k: v for k, v in parts["e"][h].items() if k.startswith("power")} for h in ("REP-TFSESS-ES", "REP-TF4H-ES", "REP-TFOPEN-ETF", "MEC-TFOPEN-SPAN", "OSA-TFSESS-XFER")},
           "later_read_needed": parts["e"]["later_read_needed"]}
    C.save("premise.json", out)
    C.log("final: all_pass", out["all_pass"], [k for k, v in checks.items() if not v])
    return out


RUN = {"a": premise_a, "b": premise_b, "c": premise_c, "d": premise_d, "e": premise_e, "final": final}

if __name__ == "__main__":
    for name in sys.argv[1:] or ["b", "c", "a", "d", "e", "final"]:
        t0 = time.time()
        RUN[name]()
        C.log(name, "done", f"{time.time() - t0:.0f}s")
