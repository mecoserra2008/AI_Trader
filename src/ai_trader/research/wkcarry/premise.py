"""WKCARRY premise D-WKCARRY-P (with D-FUTOPEN-QA inside it), run before registration; no REP-SUNGAP-FUT statistic (no
weekend-gap variance, W or net ratio) is computed here.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 \
        --name wkcarry -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.wkcarry.premise [a b c d e f]

a  RB-1: SESSIG's MEC-TFWKND-GAP rebuilt from SESSIG's cached panel (commodity Sunday 18:00 ET arm 11.07x IS / 12.55x HO and the
   stock / ETF Monday 04:00 ET primary) with sessig's own code path, and the frozen later-read path (wkcarry.later.arm_stat) on
   the same bars, both equal to res_wknd.json.
b  D-FUTOPEN-QA: is the Monday-row open of a yfinance continuous future the Sunday 18:00 ET Globex reopen? ES / NQ daily rows
   against the 1h bars (data/raw/ext, 2024-08 ..), by half-year: Monday open == the Sunday 18:00 ET bar open (one tick), weekday
   open == the previous day's 18:00 ET bar open, Monday open inside the Sunday 18:00 .. Monday 17:00 1h range, Friday close ==
   the 17:00 ET last trade; the commodity perps' scaled Sunday-Monday range as a coarse check (2026); per market-year open-type
   screen (weekday-gap share of weekday r^2; stale Monday opens; bad opens; roll exclusions).
c  counts per era and market (weekend gaps, weekday rows), flagged market-years, roll / candidate removals; arm markets.
d  PS-1(d) null simulations of the registered metric with the real design (the actual row dates and weeks of every market and
   era after the exclusions): no weekend news (weekend gap variance one hour) gives W = 1; the boundary W = 4 rejects <= 5 %;
   power at 6 / 8 / 11; REP-SUNGAP-TF-L's statistic on SESSIG's 2026 HO commodity design: ratio 1 null, boundary 3, power.
e  code checks: era_stat on deterministic synthetic rows returns the known ratios; the exclusion rules.
f  later-read pins (wkcarry.later.PINS) computed for the registration.
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.wkcarry import common as C
from ai_trader.research.wkcarry import fut as F


# ============================================================================ a: RB-1 MEC-TFWKND-GAP
def step_a() -> dict:
    from ai_trader.research.sessig import data as SD
    from ai_trader.research.sessig import fp as SFP
    from ai_trader.research.sessig import stats as SST
    from ai_trader.research.tfrisk import stats as TS
    from ai_trader.research.wkcarry import later as L

    ref = json.loads((C.ROOT / "data" / "research" / "sessig" / "res_wknd.json").read_text(encoding="utf-8"))
    p1 = SD.all_1h()
    fl = SD.reopen_flags(p1["ts"].to_numpy())
    p1 = p1.with_columns(*(pl.Series(k, v) for k, v in fl.items()), pl.Series("seg", SFP.seg_of(p1["ts"].to_numpy()).astype(str)),
                         np.log(pl.col("close") / pl.col("open")).alias("r"))
    out, ok = {}, True
    for seg in ("IS", "HO"):
        for name, arm, flag in (("commodity:sunday_1800", "commodity", "sunday_1800"), ("stock_etf:monday_0400", "stock_etf", "monday_0400")):
            g = p1.filter((pl.col("seg") == seg) & (pl.col("arm") == arm) & pl.col(flag) & pl.col("sig").is_finite())
            r = SST.lr_rule(TS.tfsess(g["r"].to_numpy(), g["sig"].to_numpy(), g["week"].to_numpy()), math.log(1.2), math.log(2.0), "up")
            rr = ref["segments"][seg][name]
            m = abs(r["L"] - rr["L"]) < 1e-12 and r["n"] == rr["n"] and abs(r["lb95"] - rr["lb95"]) < 1e-12 and r["clusters"] == rr["clusters"]
            out[f"{seg}:{name}"] = {"L": r["L"], "ratio": math.exp(r["L"]), "n": r["n"], "clusters": r["clusters"], "lb95": r["lb95"], "ref_L": rr["L"], "match": bool(m)}
            ok &= bool(m)
    # the later-read path on the same (cached) bars, 2026 windows
    pc = p1.filter(pl.col("arm") == "commodity")
    for seg, (lo, hi) in (("IS", ("2026-03-09", "2026-07-01")), ("HO", ("2026-07-01", "2026-12-29"))):
        r = L.arm_stat(pc, lo, hi)
        rr = ref["segments"][seg]["commodity:sunday_1800"]
        m = abs(r["L"] - rr["L"]) < 1e-12 and r["n"] == rr["n"] and r["clusters"] == rr["clusters"]
        out[f"{seg}:later_path"] = {"L": r["L"], "ratio_vs_bar3": math.exp(r["L"]) / 3, "n": r["n"], "clusters": r["clusters"], "se_an": r["se_an"],
                                    "lb95": r["lb95"], "ub95": r["ub95"], "match": bool(m), "verdict_rule_at_3x": L.verdict_of(r)}
        ok &= bool(m)
    res = {"pass": bool(ok), "rows": out, "panel_sha256": C.sha_file(C.ROOT / "data" / "research" / "sessig" / "panel_1h.parquet")}
    C.save("premise_a.json", res)
    return res


# ============================================================================ b: D-FUTOPEN-QA
def _half(t: pd.Timestamp) -> str:
    return f"{t.year}H{1 if t.month <= 6 else 2}"


def futopen_es_nq() -> dict:
    from zoneinfo import ZoneInfo

    NY = ZoneInfo("America/New_York")
    out = {}
    for code in ("ES", "NQ"):
        tick = 0.25
        d = pd.read_parquet(C.ROOT / "data" / "research" / "cotx" / "raw" / f"{code}_F.parquet")
        d["date"] = pd.to_datetime(d["date"])
        d = d.drop_duplicates("date", keep="last").set_index("date").sort_index()
        h = pd.read_parquet(C.ROOT / "data" / "raw" / "ext" / f"{code}_F_1h.parquet")
        h["ny"] = h["ts"].dt.tz_convert(NY)
        h = h.set_index("ny").sort_index()
        st: dict[str, dict] = {}
        for day in d.index[d.index >= "2024-08-02"]:
            k = _half(day)
            s = st.setdefault(k, {"mondays": 0, "mon_open_eq_sun18": 0, "mon_open_in_range": 0, "weekdays": 0, "wd_open_eq_prev18": 0,
                                  "fridays": 0, "fri_close_eq_1700_last": 0})
            wd = day.day_of_week
            if wd == 0:
                sun = pd.Timestamp((day - pd.Timedelta(days=1)).date(), tz=NY)
                w = h[(h.index >= sun + pd.Timedelta(hours=18)) & (h.index < sun + pd.Timedelta(hours=41))]
                if len(w) and w.index[0] == sun + pd.Timedelta(hours=18):
                    o = d.loc[day, "open"]
                    s["mondays"] += 1
                    s["mon_open_eq_sun18"] += int(abs(w.open.iloc[0] - o) <= tick + 1e-9)
                    s["mon_open_in_range"] += int(w.low.min() - tick <= o <= w.high.max() + tick)
            elif wd <= 4:
                t18 = pd.Timestamp((day - pd.Timedelta(days=1)).date(), tz=NY) + pd.Timedelta(hours=18)
                if t18 in h.index:
                    s["weekdays"] += 1
                    s["wd_open_eq_prev18"] += int(abs(h.loc[t18, "open"] - d.loc[day, "open"]) <= tick + 1e-9)
            if wd == 4:
                t16 = pd.Timestamp(day.date(), tz=NY) + pd.Timedelta(hours=16)
                if t16 in h.index:
                    s["fridays"] += 1
                    s["fri_close_eq_1700_last"] += int(abs(h.loc[t16, "close"] - d.loc[day, "close"]) <= tick + 1e-9)
        for s in st.values():
            s["mon_match_rate"] = s["mon_open_eq_sun18"] / s["mondays"] if s["mondays"] else None
            s["wd_match_rate"] = s["wd_open_eq_prev18"] / s["weekdays"] if s["weekdays"] else None
        out[code] = st
    return out


def futopen_commodity_perps() -> dict:
    """Coarse 2026 check: yfinance Monday open inside the perp's Sunday 18:00 .. Monday 17:00 ET range (scaled by the Monday
    close ratio, 0.1 % tolerance). The perp trades through the weekend, so this cannot identify the reopen print exactly."""
    from zoneinfo import ZoneInfo

    NY = ZoneInfo("America/New_York")
    P = pl.read_parquet(C.ROOT / "data" / "research" / "sessig" / "panel_1h.parquet").select("symbol", "ts", "open", "high", "low", "close").to_pandas()
    P["ny"] = pd.to_datetime(P.ts, unit="ms", utc=True).dt.tz_convert(NY)
    out = {}
    for code, sym in (("CL", "CLUSDT"), ("BZ", "BZUSDT"), ("GC", "XAUUSDT"), ("SI", "XAGUSDT")):
        d = pd.read_parquet(C.ROOT / "data" / "research" / "cotx" / "raw" / f"{code}_F.parquet")
        d["date"] = pd.to_datetime(d["date"])
        d = d.drop_duplicates("date", keep="last").set_index("date")
        p = P[P.symbol == sym].set_index("ny").sort_index()
        st: dict[str, list] = {}
        for m in d.index[(d.index >= "2026-03-01") & (d.index.day_of_week == 0)]:
            sun = pd.Timestamp((m - pd.Timedelta(days=1)).date(), tz=NY)
            w = p[(p.index >= sun + pd.Timedelta(hours=18)) & (p.index < sun + pd.Timedelta(hours=41))]
            t16 = sun + pd.Timedelta(hours=40)
            if len(w) < 20 or t16 not in p.index:
                continue
            sc = d.loc[m, "close"] / p.loc[t16, "close"]
            o = d.loc[m, "open"]
            s = st.setdefault(_half(m), [0, 0])
            s[0] += 1
            s[1] += int(w.low.min() * sc * 0.999 <= o <= w.high.max() * sc * 1.001)
        out[code] = {k: {"mondays": v[0], "open_in_scaled_range": v[1]} for k, v in st.items()}
    return out


def step_b() -> dict:
    es = futopen_es_nq()
    valid, broken = [], []
    for k in sorted(set(es["ES"]) & set(es["NQ"])):
        r = min(es["ES"][k]["mon_match_rate"] or 0, es["NQ"][k]["mon_match_rate"] or 0)
        (valid if r >= 0.9 else broken).append(k)
    cands = F.missed_candidates()
    screen = {}
    for code in C.PRIMARY_MARKETS + sum(C.ARMS.values(), ()):
        d = F.market_frame(code, cands)
        if d is None:
            screen[code] = None
            continue
        sc = F.open_type_screen(d[d.index >= "2005-01-01"])
        screen[code] = {"flagged_years": sorted(F.flagged_years(d[d.index >= "2005-01-01"])), "years": sc.to_dict("records")}
    res = {"es_nq": es, "proxy_valid_halves": valid, "proxy_broken_halves": broken,
           "proxy_break": C.PROXY_BREAK, "break_consistent": bool(valid == ["2024H2", "2025H1"] and all(k >= "2025H2" for k in broken)),
           "commodity_perp_range": futopen_commodity_perps(), "open_type_screen": screen,
           "reading": ("Monday-row open == Sunday 18:00 ET 1h open on ES / NQ in 2024-08 .. 2025-06; from 2025-07 it is not (yfinance changed "
                       "the Monday bar), and the Friday close switched from the settlement to the 17:00 ET last trade. The proxy holds through "
                       "2025-06 only; the clean holdout 2026-07 .. 12 cannot be read from daily opens.")}
    res["pass"] = bool(res["break_consistent"])
    C.save("premise_b.json", res)
    return res


# ============================================================================ c: counts
def step_c() -> dict:
    out = {}
    cands = F.missed_candidates()
    for group, codes in (("primary", C.PRIMARY_MARKETS),) + tuple(C.ARMS.items()):
        g = {}
        for era, (lo, hi) in C.ERAS.items():
            parts, flags = F.build_parts(codes, lo, hi, cands)
            g[era] = {c: {"weekends": int(len(p["weekend"])), "weekday_r": int(len(p["weekday"])), "weekday_gaps": int(len(p["weekday_gap"])),
                          "holiday_gaps": int(len(p["holiday"])), "flagged_years": flags[c],
                          "first": str(p["weekday"].index.min().date()) if len(p["weekday"]) else None} for c, p in parts.items()}
            g[era]["eligible"] = [c for c, v in g[era].items() if isinstance(v, dict) and v["weekends"] >= C.MIN_WEEKENDS]
        out[group] = g
    rem = {}
    for code in C.PRIMARY_MARKETS:
        d = F.market_frame(code, cands)
        x = d[(d.index >= "2005-01-01") & (d.index < C.PROXY_BREAK) & (d.kind == "weekend")]
        rem[code] = {"weekends_all": int(len(x)), "roll": int(x.roll.sum()), "missed_candidate": int((x.cand & ~x.roll).sum()),
                     "bad_open": int((x.bad_open & ~x.excl).sum())}
    out["weekend_removals"] = rem
    prim = out["primary"]
    out["pass"] = bool(all(len(prim[e]["eligible"]) >= C.MIN_MARKETS for e in C.ERAS))
    C.save("premise_c.json", out)
    return out


# ============================================================================ d: null simulations and power
def _sim_parts(real: dict, W_true: float, c_wd: float, rng, phi: float = 0.98, eta: float = 0.15, df: int = 4) -> dict:
    """Replace every value of the real design by a simulated one: log hour-variance AR(1) per market (phi, innovation sd eta) on
    the market's business-day calendar, Student-t(df) shocks scaled to unit variance: weekday r ~ sqrt(23 h), weekday gap ~
    sqrt(c_wd h), weekend gap ~ sqrt(W_true h)."""
    sc = math.sqrt(df / (df - 2))
    out = {}
    for code, p in real.items():
        dates = sorted(set(p["weekend"].index) | set(p["weekday"].index) | set(p["holiday"].index))
        n = len(dates)
        z = np.empty(n)
        z[0] = 0.0
        e = rng.normal(0, eta, n)
        for i in range(1, n):
            z[i] = phi * z[i - 1] + e[i]
        h = pd.Series(np.exp(z - 0.5 * eta ** 2 / (1 - phi ** 2)), index=dates) * 1e-5
        q = {}
        for key, val, mult in (("weekend", "gap", W_true), ("weekday", "r", C.HOURS_PER_DAY), ("weekday_gap", "gap", c_wd), ("holiday", "gap", 1.0)):
            f = p[key][["week"]].copy()
            hh = h.reindex(f.index).to_numpy()
            f[val] = np.sqrt(mult * hh) * rng.standard_t(df, len(f)) / sc
            if key == "weekday":
                f["gap"] = np.nan
            q[key] = f
        out[code] = q
    return out


def step_d(reps: int = 150, n_boot: int = 400) -> dict:
    from ai_trader.research.wkcarry import later as L

    rng = np.random.default_rng(C.SEED + 100)
    real = {e: F.build_parts(C.PRIMARY_MARKETS, lo, hi)[0] for e, (lo, hi) in C.ERAS.items()}
    scen = {"null_W1": (1.0, 1.0), "boundary_W4": (4.0, 1.0), "W6": (6.0, 1.5), "W8": (8.0, 1.5), "W11": (11.0, 1.5)}
    res = {}
    for name, (W_true, c_wd) in scen.items():
        r = {}
        for e in C.ERAS:
            Ws, passes, fails = [], 0, 0
            for k in range(reps):
                s = F.era_stat(_sim_parts(real[e], W_true, c_wd, rng), n_boot=n_boot, seed=C.SEED + 1000 + k)
                Ws.append(s.get("W", np.nan))
                passes += int(s.get("pass", False))
                fails += int(s.get("fail", False))
            r[e] = {"mean_W": float(np.nanmean(Ws)), "median_W": float(np.nanmedian(Ws)), "sd_W": float(np.nanstd(Ws)), "pass_rate": passes / reps,
                    "fail_rate": fails / reps}
        r["joint_pass_rate_assuming_independence"] = r["A"]["pass_rate"] * r["B"]["pass_rate"]
        res[name] = r
    checks = {"null_W_close_to_1": all(abs(res["null_W1"][e]["mean_W"] - 1) < 0.15 for e in C.ERAS),
              "null_never_passes": all(res["null_W1"][e]["pass_rate"] == 0 for e in C.ERAS),
              "boundary_size_le_5pct": all(res["boundary_W4"][e]["pass_rate"] <= 0.05 for e in C.ERAS)}
    # REP-SUNGAP-TF-L on SESSIG's 2026 HO commodity design (bars, weeks, sigmas from the cached panel; r simulated)
    from ai_trader.research.sessig import data as SD

    p1 = SD.all_1h().filter(pl.col("arm") == "commodity")
    fl = SD.reopen_flags(p1["ts"].to_numpy())
    p1 = p1.with_columns(*(pl.Series(k, v) for k, v in fl.items()))
    g = p1.filter(pl.col("sunday_1800") & pl.col("sig").is_finite())
    g = g.filter(pl.Series(L._ny_date_ok(g["ts"].to_numpy(), "2026-07-01", "2026-12-29")))
    tf = {}
    for name, ratio in (("null_1x", 1.0), ("boundary_3x", 3.0), ("shrunk_6x", 6.0), ("parent_12x", 12.5)):
        pas = fail = 0
        Ls = []
        for k in range(200):
            sim = g.with_columns((pl.col("sig") * math.sqrt(ratio) * pl.Series(rng.standard_t(4, g.height) / math.sqrt(2.0))).alias("r"))
            rule = L.arm_stat(sim, "2026-07-01", "2026-12-29", n_boot=400, seed=C.SEED + 2000 + k)
            Ls.append(rule["L"])
            v = L.verdict_of(rule)
            pas += int(v == "supports")
            fail += int(v == "contradicts")
        tf[name] = {"mean_ratio": float(np.exp(np.mean(Ls))), "pass_rate": pas / 200, "fail_rate": fail / 200, "bars": g.height,
                    "weeks": int(g["week"].n_unique())}
    checks |= {"tf_null_never_passes": tf["null_1x"]["pass_rate"] == 0, "tf_boundary_size_le_5pct": tf["boundary_3x"]["pass_rate"] <= 0.05}
    out = {"fut": res, "tf_later": tf, "checks": checks, "pass": bool(all(checks.values())), "reps": reps, "n_boot_sim": n_boot,
           "design": "real row dates / weeks after exclusions; log hour-variance AR(1) phi 0.98, eta 0.15; t(4) shocks; c_wd = weekday-gap hours"}
    C.save("premise_d.json", out)
    return out


# ============================================================================ e: code checks
def step_e() -> dict:
    weeks = np.arange(202001, 202041)
    idx = pd.bdate_range("2020-01-06", periods=200)
    wk = pd.DataFrame({"week": [int(f"{d.isocalendar().year}{d.isocalendar().week:02d}") for d in idx]}, index=idx)
    mon = wk[idx.day_of_week == 0].copy()
    oth = wk[idx.day_of_week > 0].copy()
    parts = {}
    for i, c in enumerate("ABCD"):
        h = 1e-5 * (i + 1)
        g = mon.copy()
        g["gap"] = math.sqrt(5.0 * h) * np.where(np.arange(len(g)) % 2 == 0, 1, -1)
        r = oth.copy()
        r["r"] = math.sqrt(23 * h) * np.where(np.arange(len(r)) % 2 == 0, 1, -1)
        r["gap"] = math.sqrt(1.0 * h) * np.where(np.arange(len(r)) % 2 == 0, 1, -1)
        parts[c] = {"weekend": g, "weekday": r, "weekday_gap": r, "holiday": g.iloc[:0]}
    s = F.era_stat(parts, n_boot=200, min_weekends=10, min_markets=4)
    checks = {"W_exact": abs(s["W"] - 5.0) < 1e-9, "Wwd_exact": abs(s["W_wd"] - 1.0) < 1e-9, "net_exact": abs(s["net"] - 4.0) < 1e-9,
              "boot_degenerate": abs(s["lb95"] - 5.0) < 1e-6}
    d = F.market_frame("CL")
    k = d[d.index >= "2010-01-01"]
    checks["weekend_kind_is_fri_mon"] = bool(((k[k.kind == "weekend"].index.day_of_week == 0).all()) and (k[k.kind == "weekend"].step == 3).all())
    checks["weekday_kind_step1"] = bool((k[k.kind == "weekday"].step == 1).all())
    checks["no_spy"] = all(F.universe_spec(c)[0] not in C.EXCLUDED for c in C.PRIMARY_MARKETS + sum(C.ARMS.values(), ()))
    out = {"checks": checks, "pass": bool(all(checks.values())), "synthetic": {k2: s.get(k2) for k2 in ("W", "W_wd", "net", "lb95", "ub95")}}
    _ = weeks
    C.save("premise_e.json", out)
    return out


# ============================================================================ f: pins
def step_f() -> dict:
    from ai_trader.research.wkcarry import later as L

    got = L.pins()
    out = {"pins": got, "n_pins": len(got), "frozen_in_code": L.PINS == got, "pass": True}
    C.save("premise_f.json", out)
    return out


STEPS = {"a": step_a, "b": step_b, "c": step_c, "d": step_d, "e": step_e, "f": step_f}


def combine() -> dict:
    parts = {k: C.load(f"premise_{k}.json") for k in STEPS}
    checks = {f"premise_{k}": bool(v.get("pass")) for k, v in parts.items()}
    checks["pins_frozen_in_code"] = bool(parts["f"]["frozen_in_code"])
    out = {"checks": checks, "all_pass": bool(all(checks.values())), "n_pins": parts["f"]["n_pins"]}
    C.save("premise.json", out)
    return out


if __name__ == "__main__":
    names = sys.argv[1:] or list(STEPS)
    for n in names:
        if n == "combine":
            print(json.dumps(combine(), indent=1))
            continue
        C.log(n, "start")
        r = STEPS[n]()
        C.log(n, "pass" if r.get("pass") else "FAIL")
