"""RELGAP premise D-RELGAP-P (charter v4 PS-1 / PS-1(d) / RB-1 / IP-1), with the exact check D-RELCAL inside. Committed alone
before registration and before any statistic on a RELGAP target. No release-day value is read: every data builder here runs
with mask=True (finite release-day values replaced by the sentinel -1, so only their validity is known).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name relgap --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.relgap.premise [a b c d e]

a  D-RELCAL: events.parquet against NYSE days and the ideation's counts per era, the October 2025 shutdown, holiday releases,
   DST (every CPI / NFP at 08:30 ET, FOMC at 14:00 ET), schedule_known_ts, 2027 counts, ETF / ES / bn1h coverage of releases.
b  RB-1: TFLONG's G by era (2.26 / 4.34 / 4.88) rebuilt with tflong code; D2GATE's matching (every release's 8 baseline weeks
   in bins.parquet = d2gate.common.baseline_days = relgap's anchors) and AUD-D2-TAIL-0830 / -FOMC RR (1.616 / 1.458; 13.86 /
   8.0) rebuilt from bins.parquet with d2gate.stats; TFSESSX: relgap.data.fut_panel = tfsessx.data.futures_panel (kept bars
   and r) on ES / NQ, and REP-TFSESS-ES's cash ratio 1.974 / 1.535 rebuilt with tfsessx code.
c  counts per segment (masked design): ETF release / control mornings and ETF-rows; ES / NQ pairs; bn1h units, releases, pairs.
d  PS-1(d) placebo nulls on the real design: each release replaced by a random event-free weekday of the same month (real
   calendar, real fat tails, real intraday profile, real vol state); the registered statistic on the placebo days (null) and
   with an injected multiplier c on the placebo days (power); IP-1 powers for the three ids and the two later reads.
e  code checks (synthetic) and the later-read pins.
"""

from __future__ import annotations

import math
import sys
from datetime import UTC, date, datetime

import numpy as np
import polars as pl

from . import common as C
from . import data as DA
from . import stats as ST

IDEATION_COUNTS = {"cpi": [35, 30, 11, 6], "nfp": [35, 29, 10, 6], "fomc": [39, 28, 8, 4]}
REL_ERAS = [("2020-01-01", "2023-01-01"), ("2023-01-01", "2025-07-01"), ("2025-07-01", "2026-07-01"), ("2026-07-01", "2026-12-22")]
FOMC_ERAS = [("2017-01-01", "2022-01-01"), ("2022-01-01", "2025-07-01"), ("2025-07-01", "2026-07-01"), ("2026-07-01", "2026-12-22")]


def _nyse():
    from ai_trader.research.tflong.common import nyse_day

    return nyse_day


# =============================================================================================================== (a) D-RELCAL
def premise_a() -> dict:
    nyse_day = _nyse()
    ev = C.events_all()
    ch: dict[str, bool] = {}
    out: dict = {"rows_by_kind": dict(zip(*[ev.group_by("kind").len().sort("kind")[c].to_list() for c in ("kind", "len")], strict=True))}
    allrel = C.releases(("cpi", "nfp", "fomc"))
    out["hm"] = {k: sorted(set(allrel.filter(pl.col("kind") == k)["hm"].to_list())) for k in ("cpi", "nfp", "fomc")}
    ch["dst_cpi_nfp_0830_et"] = out["hm"]["cpi"] == ["08:30"] and out["hm"]["nfp"] == ["08:30"]
    ch["dst_fomc_1400_et"] = out["hm"]["fomc"] == ["14:00"]
    # UTC hour follows the DST offset (12:30 UTC in EDT, 13:30 UTC in EST)
    bad_utc = 0
    for t, ds in zip(allrel.filter(pl.col("kind") != "fomc")["release_ms"].to_list(), allrel.filter(pl.col("kind") != "fomc")["ds"].to_list(), strict=True):
        if t != C.et_ms(ds, 8, 30):
            bad_utc += 1
    ch["utc_equals_et_0830"] = bad_utc == 0
    lag = (ev["scheduled_ts"] - ev["schedule_known_ts"]).dt.total_days()
    out["known_lag_days"] = {"min": float(lag.min()), "max": float(lag.max())}
    ch["schedule_known_before_release"] = bool((ev.filter(pl.col("kind").is_in(["cpi", "nfp", "fomc"]))["schedule_known_ts"]
                                              <= ev.filter(pl.col("kind").is_in(["cpi", "nfp", "fomc"]))["scheduled_ts"]).all())
    ch["no_drops_by_known_rule"] = allrel.height == ev.filter(pl.col("kind").is_in(["cpi", "nfp", "fomc"])).height
    rng = {k: (allrel.filter(pl.col("kind") == k)["ds"].min(), allrel.filter(pl.col("kind") == k)["ds"].max()) for k in ("cpi", "nfp", "fomc")}
    out["range"] = rng
    ch["cpi_nfp_from_2020"] = rng["cpi"][0][:7] == "2020-01" and rng["nfp"][0][:7] == "2020-01"
    ch["fomc_from_2017"] = rng["fomc"][0][:4] == "2017"
    counts = {}
    for k, eras in (("cpi", REL_ERAS), ("nfp", REL_ERAS), ("fomc", FOMC_ERAS)):
        dss = allrel.filter(pl.col("kind") == k)["ds"].to_list()
        counts[k] = [sum(1 for d in dss if lo <= d < hi and nyse_day(d)) for lo, hi in eras]
    out["nyse_day_counts"] = counts
    for k in counts:
        ch[f"counts_eq_ideation_{k}"] = counts[k] == IDEATION_COUNTS[k]
    hol = [(k, d) for k, d in zip(allrel["kind"].to_list(), allrel["ds"].to_list(), strict=True) if k in ("cpi", "nfp") and d <= "2026-12-31" and not nyse_day(d)]
    out["holiday_releases"] = hol
    ch["holiday_releases_1cpi_3nfp"] = sum(1 for k, _ in hol if k == "cpi") == 1 and sum(1 for k, _ in hol if k == "nfp") == 3
    cpi = set(allrel.filter(pl.col("kind") == "cpi")["ds"].to_list())
    nfp = set(allrel.filter(pl.col("kind") == "nfp")["ds"].to_list())
    out["shutdown"] = {"cpi_2025_10_24": "2025-10-24" in cpi, "cpi_in_2025_11": any(d.startswith("2025-11") for d in cpi),
                       "nfp_2025_11_20": "2025-11-20" in nfp, "nfp_2025_12_16": "2025-12-16" in nfp,
                       "nfp_2025_10": any(d.startswith("2025-10") for d in nfp)}
    ch["shutdown_dates"] = (out["shutdown"]["cpi_2025_10_24"] and not out["shutdown"]["cpi_in_2025_11"] and out["shutdown"]["nfp_2025_11_20"]
                            and out["shutdown"]["nfp_2025_12_16"] and not out["shutdown"]["nfp_2025_10"])
    both = sorted(cpi & nfp)
    out["cpi_and_nfp_same_day"] = both
    per_month = {}
    for k, s in (("cpi", cpi), ("nfp", nfp)):
        m = {}
        for d in s:
            m[d[:7]] = m.get(d[:7], 0) + 1
        per_month[k] = {mm: n for mm, n in m.items() if n != 1}
        out[f"months_without_{k}_2020_2026"] = sorted({f"{y}-{mo:02d}" for y in range(2020, 2027) for mo in range(1, 13)} - set(m))
    out["months_with_two"] = per_month
    out["y2027"] = {k: sum(1 for d in s if d.startswith("2027")) for k, s in (("cpi", cpi), ("nfp", nfp))} | {
        "fomc": sum(1 for d in allrel.filter(pl.col("kind") == "fomc")["ds"].to_list() if d.startswith("2027")),
        "cpi_h1": sum(1 for d in cpi if "2027-01" <= d[:7] <= "2027-06"), "nfp_h1": sum(1 for d in nfp if "2027-01" <= d[:7] <= "2027-06"),
        "fomc_h1": sum(1 for d in allrel.filter(pl.col("kind") == "fomc")["ds"].to_list() if "2027-01" <= d[:7] <= "2027-06")}
    ch["y2027_24_releases"] = out["y2027"]["cpi"] == 12 and out["y2027"]["nfp"] == 12
    ch["y2027_h1_6_6"] = out["y2027"]["cpi_h1"] == 6 and out["y2027"]["nfp_h1"] == 6
    # coverage: ETF rows on release mornings (row exists, kind)
    reld = cpi | nfp
    cov = {}
    for s in C.ETFS:
        r = DA.etf_rows(s)
        kinds = dict(zip(r["ds"].to_list(), r["kind"].to_list(), strict=True))
        cov[s] = {}
        for lo, hi in REL_ERAS:
            dd = [d for d in reld if lo <= d < hi and nyse_day(d)]
            cov[s][lo] = {"release_nyse_days": len(dd), "rows": sum(1 for d in dd if d in kinds),
                          "weekday_kind": sum(1 for d in dd if kinds.get(d) == "weekday"),
                          "other_kind": sorted((d, kinds[d]) for d in dd if d in kinds and kinds[d] != "weekday")}
    out["etf_coverage"] = cov
    ch["etf_rows_on_every_release_morning"] = all(v["rows"] == v["release_nyse_days"] for s in cov for v in cov[s].values())
    # ES / NQ: release dates with a kept 08:00 ET bar, and why the others are missing
    fp = {s: DA.fut_panel(s) for s in C.FUTURES}
    esc = {}
    for s, p in fp.items():
        h8 = set(p.filter(pl.col("et_hour") == 8)["ds"].to_list())
        d_in = sorted(d for d in reld if "2024-08-01" <= d < "2026-12-23" and nyse_day(d))
        esc[s] = {"release_nyse_days": len(d_in), "with_0800_bar": sum(1 for d in d_in if d in h8),
                  "missing": sorted(d for d in d_in if d not in h8)}
    out["fut_coverage"] = esc
    from ai_trader.research.tfsessx.common import expiry_weeks
    expw = expiry_weeks((2024, 2025, 2026))
    out["fut_missing_in_expiry_weeks"] = {s: sum(1 for d in v["missing"] if d in expw) for s, v in esc.items()}
    C.save("premise_a.json", {"checks": ch, **out})
    C.log("a", ch)
    return ch


# =============================================================================================================== (b) RB-1
def premise_b() -> dict:
    ch: dict[str, bool] = {}
    out: dict = {}
    # TFLONG's G by era (REP-ONGAP-ETF rows at a8c0e22)
    from ai_trader.research.tflong import common as TC
    from ai_trader.research.tflong import data as TD

    tabs = TD.equity_tables("cotx")
    ref = {"A": 2.259741195344951, "B": 4.339817748441477, "HO": 4.883733117561183}
    win = {"A": TC.ERAS["A"], "B": TC.ERAS["B"], "HO": TC.HO}
    for e, (lo, hi) in win.items():
        M = TD.day_matrix(tabs, lo, hi)
        G = TC.CASH_HOURS * M["A"].sum() / M["B"].sum()
        out[f"tflong_G_{e}"] = G
        ch[f"rb1_tflong_G_{e}"] = abs(G - ref[e]) < 1e-9
    del tabs
    # D2GATE: matching and the 0830 / FOMC RR from bins.parquet
    from ai_trader.research.d2gate import stats as DS
    from ai_trader.research.d2gate.common import OUT as DOUT
    from ai_trader.research.d2gate.common import SEG, TARGET

    pl.enable_string_cache()
    B = pl.read_parquet(DOUT / "bins.parquet", columns=["symbol", "release_ms", "kind", "k", "off_min", "ok", "y"]).with_columns(
        pl.col("symbol").cast(pl.Categorical), pl.col("kind").cast(pl.Categorical))
    evd = C.event_days()
    ks = B.filter(pl.col("k") > 0).group_by("release_ms").agg(pl.col("k").unique().sort().alias("ks")).sort("release_ms")
    rel = C.releases(("cpi", "nfp", "fomc"))
    anchors = {a[0]: a for a in DA.anchors_for(rel, evd, 0, 2 ** 62)}
    mism, mism2 = 0, 0
    for t, kk in zip(ks["release_ms"].to_list(), ks["ks"].to_list(), strict=True):
        exp = sorted(C.baseline_ks(int(t), evd))
        if list(kk) != exp:
            mism += 1
        a = anchors.get(int(t))
        if a is None or sorted(a[2]) != sorted(C.add_days(a[1], -7 * k) for k in kk):
            mism2 += 1
    out["d2gate_releases_in_bins"] = ks.height
    ch["rb1_d2gate_matching_eq_baseline_days"] = mism == 0 and ks.height > 150
    ch["rb1_d2gate_matching_eq_relgap_anchors"] = mism2 == 0
    V = B.filter(pl.col("symbol").cast(pl.String) != "BTCUSDT")
    base = DS.pair_sums(V, *TARGET)
    elig = base.filter((pl.col("N") >= 6) & (pl.col("M") >= 48)).select("symbol", "release_ms")
    P = base.join(elig, on=["symbol", "release_ms"], how="semi")
    refs = {("IS", "0830"): 1.6157907605975337, ("HO", "0830"): 1.4583333333333333, ("IS", "fomc"): 13.858325337010088, ("HO", "fomc"): 8.0}
    for (s, k), v in refs.items():
        a_, b_ = SEG[s]
        q = P.filter((pl.col("release_ms") >= a_) & (pl.col("release_ms") < b_))
        q = q.filter(pl.col("kind").cast(pl.String).is_in(["cpi", "nfp"])) if k == "0830" else q.filter(pl.col("kind").cast(pl.String) == "fomc")
        rr = DS.rr_of(q["J"], q["N"], q["B"], q["M"])
        out[f"d2gate_rr_{s}_{k}"] = rr
        ch[f"rb1_d2gate_rr_{s}_{k}"] = rr is not None and abs(rr - v) < 1e-9
    del B, V, base, P
    # TFSESSX: panel equality and REP-TFSESS-ES's cash ratio
    from ai_trader.research.tfsessx import build as TB
    from ai_trader.research.tfsessx import data as TSD

    fp = {s: TSD.futures_panel(s) for s in C.FUTURES}
    for s in C.FUTURES:
        mine = DA.fut_panel(s)
        theirs = fp[s]
        eq_t = mine["t"].to_list() == theirs["t"].to_list()
        eq_r = eq_t and bool(np.allclose(mine["r"].to_numpy(), theirs["r"].to_numpy(), rtol=0, atol=1e-15, equal_nan=True))
        eq_h = eq_t and mine["et_hour"].to_list() == theirs["et_hour"].cast(pl.Int16).to_list() and mine["ds"].to_list() == theirs["ds"].to_list()
        out[f"fut_panel_{s}"] = {"mine": mine.height, "tfsessx": theirs.height}
        ch[f"rb1_fut_panel_eq_tfsessx_{s}"] = bool(eq_t and eq_r and eq_h)
    ref_t = {"IS": 1.9741081356387882, "HO": 1.5353590760551583}
    for seg, v in ref_t.items():
        _, A, Bb, n = TB.fut_totals(list(fp.values()), seg, ("us_cash",))
        r = float(A.sum() / Bb.sum())
        out[f"tfsessx_cash_ratio_{seg}"] = r
        ch[f"rb1_tfsessx_cash_ratio_{seg}"] = abs(r - v) < 1e-9
    C.save("premise_b.json", {"checks": ch, **out})
    C.log("b", ch)
    return ch


# =============================================================================================================== designs
def etf_designs(mask: bool = True, syms=C.ETFS, src: str = "cotx") -> dict:
    sets = C.release_day_sets()
    reld = sets.get("cpi", set()) | sets.get("nfp", set())
    tabs = {s: DA.etf_rows(s, src) for s in syms}
    return {seg: DA.etf_design(tabs, lo, hi, reld, mask=mask) for seg, (lo, hi) in C.ETF_SEGS.items()}


def bn_et_matrix(P: dict, after: int = 0) -> np.ndarray:
    """Per ET date: the coin row of the bar holding 08:30 ET (+ `after` hours)."""
    X = np.full((len(P["days"]), len(P["syms"])), np.nan)
    for i, d in enumerate(P["days"]):
        h = DA.bar_hour_0830(d) + after
        X[i] = P["X"][h][i]
    return X


def bn_unit_ok(P: dict, seg: str, E: int) -> np.ndarray:
    ok = np.array([n[seg] >= C.BN_MIN_BARS for n in P["nseg"]], bool)
    return np.tile(ok, (E, 1))


def es_rel(rel: pl.DataFrame) -> pl.DataFrame:
    nyse_day = _nyse()
    return rel.filter(pl.Series([nyse_day(d) for d in rel["ds"].to_list()]))


# =============================================================================================================== (c) counts
def premise_c() -> dict:
    ch: dict[str, bool] = {}
    out: dict = {}
    D = etf_designs(mask=True)
    for seg, d in D.items():
        rel_days = sorted(set(d["ds"][d["rel"]].tolist()))
        out[f"etf_{seg}"] = {"release_mornings": len(rel_days), "release_rows": int(d["rel"].sum()), "control_rows": int(d["ctl"].sum()),
                             "control_mornings": len(set(d["ds"][d["ctl"]].tolist())), "months": len(set(d["month"].tolist())),
                             "release_value_masked": bool(np.all(d["g2"][d["rel"]] == -1.0))}
    ch["etf_masked"] = all(out[f"etf_{s}"]["release_value_masked"] for s in D)
    ch["etf_is_eras_reach_min"] = all(out[f"etf_{s}"]["release_mornings"] >= C.MIN_REL_DAYS for s in ("A", "B"))
    rel = C.releases()
    sets = C.release_day_sets()
    reld = sets["cpi"] | sets["nfp"]
    evd = C.event_days()
    # ES / NQ
    FA = es_inputs(mask=True)
    for seg, (lo, hi) in C.ES_SEGS.items():
        an = DA.anchors_for(es_rel(rel), evd, lo, hi)
        pm = DA.pairs_matrix(FA["X"], FA["pos"], an, None, None, FA["med"], C.CAP_K)
        out[f"es_{seg}"] = {"releases_in_window": len(an), "releases_with_pair": int((pm["pairs"] > 0).sum()), "pairs": int(pm["pairs"].sum()),
                            "cpi": sum(1 for a in an if a[1] in sets["cpi"]), "nfp": sum(1 for a in an if a[1] in sets["nfp"])}
    ch["es_is_reach_min"] = out["es_IS"]["releases_with_pair"] >= C.MIN_RELEASES
    ch["es_ho_reach_min"] = out["es_HO"]["releases_with_pair"] >= C.MIN_RELEASES
    # bn1h
    P = bn_inputs(mask=True)
    Xet = P["Xet"]
    out["bn_coins"] = len(P["syms"])
    ch["bn_spy_absent"] = "SPYUSDT" not in P["syms"]
    for seg, (lo, hi) in C.BN_SEGS.items():
        an = DA.anchors_for(rel, evd, lo, hi)
        pm = DA.pairs_matrix(Xet, P["pos"], an, bn_unit_ok(P, seg, len(an)), P["first_ms"], P["med"], C.CAP_K)
        units = int(sum(1 for n in P["nseg"] if n[seg] >= C.BN_MIN_BARS))
        out[f"bn_{seg}"] = {"units": units, "releases_in_window": len(an), "releases_with_pair": int((pm["pairs"] > 0).sum()),
                            "pairs": int(pm["pairs"].sum()), "median_coins_per_release": float(np.median(pm["pairs"][pm["pairs"] > 0])) if (pm["pairs"] > 0).any() else 0}
    ch["bn_eras_reach_min"] = all(out[f"bn_{s}"]["releases_with_pair"] >= C.MIN_RELEASES for s in C.BN_SEGS)
    out["bn_filler_removed_total"] = int(sum(P["removed"].values()))
    C.save("premise_c.json", {"checks": ch, **out})
    C.log("c", ch, {k: v for k, v in out.items() if k.startswith(("etf_", "es_", "bn_"))})
    return ch


# =============================================================================================================== inputs
def es_inputs(mask: bool) -> dict:
    sets = C.release_day_sets()
    reld = sets["cpi"] | sets["nfp"]
    fp = {s: DA.fut_panel(s) for s in C.FUTURES}
    FA = DA.fut_array(fp, C.ES_HOUR, reld, mask=mask)
    excl = np.array([d in reld for d in FA["days"]])
    FA["med"] = DA.trailing_median(FA["X"], excl, C.MED_WINDOW, C.MED_MIN)
    FA["fp"] = fp
    return FA


def bn_inputs(mask: bool) -> dict:
    sets = C.release_day_sets()
    reld = sets["cpi"] | sets["nfp"]
    P = DA.bn_panel(rel_days=reld, mask=mask)
    P["Xet"] = bn_et_matrix(P)
    excl = np.array([d in reld for d in P["days"]])
    P["med"] = DA.trailing_median(P["Xet"], excl, C.MED_WINDOW, C.MED_MIN)
    return P


# =============================================================================================================== (d) PS-1(d)
def _eval(stats: dict, ref_c: float, n_ref: int, point) -> dict:
    """Placebo draws [0, n_ref) at the boundary are the reference; draws [n_ref, end) at each c are tested with the rule."""
    ref = stats[ref_c][:n_ref]
    out = {}
    for c, v in stats.items():
        t = v[n_ref:]
        t = t[np.isfinite(t)]
        res = [ST.calib_rule(x, ref, point(x)) for x in t]
        fin = v[np.isfinite(v) & (v > 0)]
        out[str(c)] = {"median": float(np.median(fin)), "mean_log": float(np.mean(np.log(fin))),
                       "pass_rate": float(np.mean([r["pass"] for r in res])) if res else None,
                       "fail_rate": float(np.mean([r["fail"] for r in res])) if res else None, "n_test": len(t)}
    return out


def _boot_rule_rates(totals: list, h0: float, h1: float, n: int = 200, seed: int = 1) -> dict:
    """The bootstrap rule of the ideation (lb95 > h0, ub95 < h0) on the first n placebo draws: disclosed comparison."""
    rng = np.random.default_rng(seed)
    ps = fs = k = 0
    for t in totals[:n]:
        if t is None:
            continue
        N, D = t
        W = C.cluster_counts(len(N), 2000, int(rng.integers(0, 2 ** 31)))
        _, ok, fail = ST.rr_quick(N, D, W, h0, h1)
        ps += ok
        fs += fail
        k += 1
    return {"pass_rate": ps / max(k, 1), "fail_rate": fs / max(k, 1), "n": k}


def premise_d(n_rep: int = 2000) -> dict:
    from . import placebo as PL

    ch: dict[str, bool] = {}
    half = n_rep // 2
    # boundary size is <= alpha by exchangeability of placebo draws; the simulation estimates it with the Monte Carlo error of
    # both the reference and the tested draws: band 0.05 + 2.576 sqrt(2 x 0.05 x 0.95 / n) (99 %). (The first run's band,
    # 1.645 sqrt(0.05 x 0.95 / n), ignored the reference's own error; disclosed in the premise report.)
    tol = 0.05 + 2.576 * math.sqrt(2 * 0.05 * 0.95 / half)
    out: dict = {"n_rep": n_rep, "n_ref": half, "size_tolerance": tol}
    # ---- ETF (raw g^2; reference at Q = 1)
    D = etf_designs(mask=True)
    eff_q = (1.0, 1.5, 2.0, 3.0)
    for i, seg in enumerate(("A", "B", "gap", "HO")):
        r = PL.q_stats(D[seg], eff_q, n_rep, C.SEED + 100 + i)
        ev = _eval(r["stats"], 1.0, half, lambda x: x > 1.0)
        W = C.cluster_counts(len(np.unique(D[seg]["month"])), 2000, 5)
        bq = [ST.q_quick(T, W) for T in r["totals"][1.0][:200]]
        out[f"etf_{seg}"] = {"by_effect": ev, "bootstrap_rule_at_1": {"pass_rate": float(np.mean([b[1] for b in bq])),
                                                                     "fail_rate": float(np.mean([b[2] for b in bq]))}}
        C.log("d etf", seg, {k: (round(v["median"], 3), v["pass_rate"], v["fail_rate"]) for k, v in ev.items()})
    for seg in ("A", "B", "gap", "HO"):
        b = out[f"etf_{seg}"]["by_effect"]
        ch[f"etf_size_{seg}"] = b["1.0"]["pass_rate"] <= tol and b["1.0"]["fail_rate"] <= tol
    for seg in ("A", "B"):
        b = out[f"etf_{seg}"]["by_effect"]
        ch[f"etf_null_recovers_1_{seg}"] = abs(b["1.0"]["median"] - 1) < 0.25
        ch[f"etf_effect_recovered_{seg}"] = all(0.8 <= b[str(c)]["median"] / (c * b["1.0"]["median"]) <= 1.25 for c in (1.5, 2.0, 3.0))
    out["power_MEC-RELGAP-ETF_joint"] = {c: out["etf_A"]["by_effect"][str(c)]["pass_rate"] * out["etf_B"]["by_effect"][str(c)]["pass_rate"] for c in eff_q}
    out["power_MEC-RELGAP-ETF-L_proxy_gap_year"] = {c: out["etf_gap"]["by_effect"][str(c)]["pass_rate"] for c in eff_q}
    del D
    # ---- ES / NQ (winsorised r^2; reference at RR = 1.5)
    rel = C.releases()
    sets = C.release_day_sets()
    reld = sets["cpi"] | sets["nfp"]
    evd = C.event_days()
    FA = es_inputs(mask=True)
    es_days = [d for d in FA["days"] if d < "2026-12-23" and np.isfinite(FA["X"][FA["pos"][d]]).any()]
    poole = PL.pool(es_days, reld, evd, nyse_only=True)
    eff_es = (1.0, 1.5, 2.0, 3.0, 4.0)
    for i, (seg, (lo, hi)) in enumerate(C.ES_SEGS.items()):
        an = DA.anchors_for(es_rel(rel), evd, lo, hi)
        r = PL.rr_stats(FA["X"], FA["pos"], an, poole, evd, eff_es, n_rep, C.SEED + 200 + i, None, None, FA["med"], C.CAP_K)
        ev = _eval(r["stats"], C.RR_H0_ES, half, lambda x: x >= C.RR_H1_ES)
        out[f"es_{seg}"] = {"by_effect": ev, "bootstrap_rule_at_boundary": _boot_rule_rates(r["totals"][C.RR_H0_ES], C.RR_H0_ES, C.RR_H1_ES)}
        ru = PL.rr_stats(FA["X"], FA["pos"], an, poole, evd, (1.0,), 200, C.SEED + 250 + i)
        out[f"es_{seg}"]["uncapped_null_median"] = float(np.nanmedian(ru["stats"][1.0]))
        C.log("d es", seg, {k: (round(v["median"], 3), v["pass_rate"], v["fail_rate"]) for k, v in ev.items()})
        ch[f"es_size_{seg}"] = ev["1.5"]["pass_rate"] <= tol and ev["1.5"]["fail_rate"] <= tol
        ch[f"es_null_recovers_1_{seg}"] = abs(ev["1.0"]["median"] - 1) < 0.25
        ch[f"es_effect_recovered_{seg}"] = all(0.75 <= ev[str(c)]["median"] / (c * ev["1.0"]["median"]) <= 1.33 for c in (2.0, 3.0))
    out["power_MEC-REL0830-ES_joint"] = {c: out["es_IS"]["by_effect"][str(c)]["pass_rate"] * out["es_HO"]["by_effect"][str(c)]["pass_rate"] for c in eff_es}
    out["power_MEC-REL0830-ES-L_proxy_HO"] = {c: out["es_HO"]["by_effect"][str(c)]["pass_rate"] for c in eff_es}
    del FA
    # ---- bn1h (winsorised r^2; reference at RR = 1.2)
    P = bn_inputs(mask=True)
    bn_days = [d for d in P["days"] if np.isfinite(P["Xet"][P["pos"][d]]).any()]
    poolb = PL.pool(bn_days, reld, evd, nyse_only=False)
    eff_bn = (1.0, 1.2, 1.5, 2.0, 2.5, 3.0)
    n_bn = max(n_rep // 2, 400)                                   # 1,000 crypto draws (500 reference, 500 tested)
    half_bn = n_bn // 2
    tolb = 0.05 + 2.576 * math.sqrt(2 * 0.05 * 0.95 / half_bn)
    out["size_tolerance_bn"] = tolb
    for i, (seg, (lo, hi)) in enumerate(C.BN_SEGS.items()):
        an = DA.anchors_for(rel, evd, lo, hi)
        uo = np.array([n[seg] >= C.BN_MIN_BARS for n in P["nseg"]], bool)
        r = PL.rr_stats(P["Xet"], P["pos"], an, poolb, evd, eff_bn, n_bn, C.SEED + 300 + i, uo, P["first_ms"], P["med"], C.CAP_K)
        ev = _eval(r["stats"], C.RR_H0_BN, half_bn, lambda x: x >= C.RR_H1_BN)
        out[f"bn_{seg}"] = {"by_effect": ev, "bootstrap_rule_at_boundary": _boot_rule_rates(r["totals"][C.RR_H0_BN], C.RR_H0_BN, C.RR_H1_BN, 100)}
        ru = PL.rr_stats(P["Xet"], P["pos"], an, poolb, evd, (1.0,), 100, C.SEED + 350 + i, uo, P["first_ms"])
        out[f"bn_{seg}"]["uncapped_null_median"] = float(np.nanmedian(ru["stats"][1.0]))
        C.log("d bn", seg, {k: (round(v["median"], 3), v["pass_rate"], v["fail_rate"]) for k, v in ev.items()})
        ch[f"bn_size_{seg}"] = ev["1.2"]["pass_rate"] <= tolb and ev["1.2"]["fail_rate"] <= tolb
        ch[f"bn_null_recovers_1_{seg}"] = abs(ev["1.0"]["median"] - 1) < 0.25
        ch[f"bn_effect_recovered_{seg}"] = all(0.75 <= ev[str(c)]["median"] / (c * ev["1.0"]["median"]) <= 1.33 for c in (1.5, 2.0, 3.0))
    out["power_AUD-D2-RELHR_joint"] = {c: float(np.prod([out[f"bn_{s}"]["by_effect"][str(c)]["pass_rate"] for s in ("E1", "E2", "E3")])) for c in eff_bn}
    C.save("premise_d.json", {"checks": ch, **out})
    C.log("d", ch)
    return ch


# =============================================================================================================== (e) code
def premise_e() -> dict:
    ch: dict[str, bool] = {}
    rng = np.random.default_rng(7)
    # q_test on synthetic months: release rows x3 pass, null rarely
    k = 36
    T = {"months": np.arange(k), "A_rel": rng.chisquare(1, k) * 2 * 3, "N_rel": np.full(k, 2.0), "A_ctl": rng.chisquare(1, k) * 15,
         "N_ctl": np.full(k, 15.0), "rel_days": 72}
    T["A_rel"] = np.array([np.sum(rng.standard_normal(2) ** 2) * 3 for _ in range(k)])
    T["A_ctl"] = np.array([np.sum(rng.standard_normal(15) ** 2) for _ in range(k)])
    ch["q_synthetic_3x_passes"] = ST.q_test(T)["pass"]
    T0 = dict(T)
    T0["A_rel"] = np.array([np.sum(rng.standard_normal(2) ** 2) for _ in range(k)])
    r0 = ST.q_test(T0)
    ch["q_synthetic_null_point_near_1"] = 0.6 < r0["Q"] < 1.6
    T1 = dict(T)
    T1["rel_days"] = 3
    ch["q_few_releases_inconclusive"] = ST.q_test(T1)["verdict"] == "inconclusive"
    N = rng.chisquare(1, 40) * 3
    Dd = np.ones(40)
    ch["rr_synthetic_3x_passes"] = ST.rr_test(N, Dd, 1.2, 1.5)["pass"]
    ch["rr_null_fails_or_inconclusive"] = not ST.rr_test(rng.chisquare(1, 40), Dd, 1.2, 1.5)["pass"]
    ch["rr_empty_inconclusive"] = ST.rr_test(np.zeros(0), np.zeros(0), 1.2, 1.5)["verdict"] == "inconclusive"
    # DST bar hours
    ch["bar_hour_edt_12"] = DA.bar_hour_0830("2025-07-15") == 12
    ch["bar_hour_est_13"] = DA.bar_hour_0830("2025-01-15") == 13
    ch["bar_hour_dst_switch"] = DA.bar_hour_0830("2026-03-06") == 13 and DA.bar_hour_0830("2026-03-11") == 12
    # pairs_matrix on a toy grid
    days = DA.day_grid("2026-01-01", "2026-04-01")
    pos = {d: i for i, d in enumerate(days)}
    X = np.ones((len(days), 2))
    X[pos["2026-03-10"]] = [4.0, 9.0]
    an = [(0, "2026-03-10", [C.add_days("2026-03-10", -7 * k) for k in range(1, 9)])]
    pm = DA.pairs_matrix(X, pos, an)
    ch["pairs_toy"] = pm["N"][0] == 13.0 and pm["D"][0] == 2.0 and pm["pairs"][0] == 2
    # the later-read pins
    from . import later as L

    pins = L.pins()
    ch["pins_frozen_match"] = pins == L.PINS if L.PINS else False
    C.save("premise_e.json", {"checks": ch, "pins": pins, "n_pins": len(pins)})
    C.log("e", ch)
    return ch


def combine() -> dict:
    checks = {}
    for s in "abcde":
        if not C.exists(f"premise_{s}.json"):
            checks[f"{s}:missing"] = False
            continue
        for k, v in C.load(f"premise_{s}.json")["checks"].items():
            checks[f"{s}:{k}"] = bool(v)
    allp = all(checks.values())
    C.save("premise.json", {"all_pass": allp, "checks": checks, "n_checks": len(checks), "n_pass": sum(checks.values()),
                            "ts": datetime.now(UTC).isoformat()})
    C.log("premise", allp, f"{sum(checks.values())} / {len(checks)}", [k for k, v in checks.items() if not v])
    return {"all_pass": allp}


if __name__ == "__main__":
    steps = sys.argv[1:] or ["a", "b", "c", "d", "e"]
    for st in steps:
        if st == "combine":
            combine()
        else:
            globals()[f"premise_{st}"]()
    combine()
