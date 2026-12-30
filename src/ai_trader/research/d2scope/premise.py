"""D2SCOPE premise D-D2SCOPE-P (charter v4 PS-1 / PS-1(d) / RB-1 / IP-1). Committed alone before registration and before any
statistic on a D2SCOPE target. No target value is read: the Binance panel runs with the FOMC-date 15:00 / 16:00 ET values
replaced by the sentinel -1 and the Deribit panel with every 2020 CPI / NFP date blanked (validity kept, value never read).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name d2scope --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.d2scope.premise [a b c d e]

a  calendar and counts: FOMC rows (14:00 ET, schedule known, per era 16 / 12 / 16 / 4, 2027: 8), the ET-bar UTC hours across
   DST, bn1h units / meetings / pairs per era for the 15:00 bar (masked), the 2020 NFP / CPI rows, the Deribit 2020 bars and
   the NFP meetings with a pair (masked), the lake's Bybit 1h coverage of the later read's 12 symbols.
b  RB-1: RELGAP's FOMC statement-bar arm (14:00 ET; 3.16 / 5.98 / 1.73 / 1.59, seen) and its crypto release bar
   (AUD-D2-RELHR 1.893 / 3.204 / 1.627 / 1.484) rebuilt with RELGAP's frozen code to 1e-9; d2scope's loader equal to
   RELGAP's on the 14:00 bar and the FOMC arm rebuilt through d2scope; D2GATE's AUD-D2-TAIL-FOMC 13.858 / 8.000 rebuilt from
   bins.parquet with d2gate.stats.
c  PS-1(d) on the real designs: same-month placebo nulls (real calendar, real fat tails, real intraday profile, real vol
   state) with injected multipliers; size of the registered rule at the boundary, power at RR 1.5 / 2 / 3 with the era
   clause, the holdout's power (IP-1), the ideation's bootstrap rule at the boundary (disclosed), the Deribit NFP design and
   the later read's one-year proxy (8 meetings 2025-07 .. 2026-06, the 12 later symbols on bn1h).
e  code checks (synthetic) and the later read's pins.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C
from . import data as DA
from . import stats as ST

EXPECT_FOMC = {"E1": 16, "E2": 12, "E3": 16, "HO": 4}
REF_RELGAP_FOMC = {}               # read from RELGAP's stored result (res_bn.json) at run time
EFFECTS = (1.0, 1.2, 1.5, 2.0, 3.0)


def fomc_rel() -> pl.DataFrame:
    return C.releases(("fomc",))


def sets() -> dict[str, set[str]]:
    r = C.releases(("cpi", "nfp", "fomc"))
    out: dict[str, set[str]] = {}
    for k, ds in zip(r["kind"].to_list(), r["ds"].to_list(), strict=True):
        out.setdefault(k, set()).add(ds)
    return out


def bn_masked() -> dict:
    S = sets()
    return DA.bn_panel(mask_days=S["fomc"], mask_hours=(15, 16))


def nfp2020() -> pl.DataFrame:
    r = C.releases(("nfp",))
    return r.filter((pl.col("release_ms") >= C.NFP_LO) & (pl.col("release_ms") < C.NFP_HI))


def cpi2020() -> pl.DataFrame:
    r = C.releases(("cpi",))
    return r.filter((pl.col("release_ms") >= C.NFP_LO) & (pl.col("release_ms") < C.NFP_HI))


def design_bn(P: dict, hour: int = C.TARGET_BAR) -> dict:
    from ai_trader.research.relgap import data as RDA
    from ai_trader.research.relgap import placebo as RPL

    S = sets()
    evd = C.event_days()
    X = P["X"][hour]
    excl = np.array([d in S["fomc"] for d in P["days"]])
    med = RDA.trailing_median(X, excl, C.MED_WINDOW, C.MED_MIN)
    fo = fomc_rel()
    an_is = RDA.anchors_for(fo, evd, C.ERAS["E1"][0], C.ERAS["E3"][1])
    an_ho = RDA.anchors_for(fo, evd, *C.HO)
    days_ok = [d for d in P["days"] if np.isfinite(X[P["pos"][d]]).any()]
    pool = RPL.pool(days_ok, S["fomc"] | S["cpi"] | S["nfp"], evd, nyse_only=False)
    return {"X": X, "med": med, "an_is": an_is, "an_ho": an_ho, "pool": pool, "evd": evd}


def design_db(Pd: dict) -> dict:
    from ai_trader.research.relgap import data as RDA
    from ai_trader.research.relgap import placebo as RPL

    S = sets()
    evd = C.event_days()
    excl = np.array([d in (S["cpi"] | S["nfp"]) for d in Pd["days"]])
    med = RDA.trailing_median(Pd["X"], excl, C.MED_WINDOW, C.MED_MIN)
    an = RDA.anchors_for(nfp2020(), evd, C.NFP_LO, C.NFP_HI)
    an_cpi = RDA.anchors_for(cpi2020(), evd, C.NFP_LO, C.NFP_HI)
    days_ok = [d for d in Pd["days"] if np.isfinite(Pd["X"][Pd["pos"][d]]).any()]
    pool = RPL.pool(days_ok, S["fomc"] | S["cpi"] | S["nfp"], evd, nyse_only=False)
    return {"X": Pd["X"], "med": med, "an": an, "an_cpi": an_cpi, "pool": pool, "evd": evd}


# =============================================================================================================== (a)
def premise_a() -> dict:
    from ai_trader.research.relgap import data as RDA

    ch: dict[str, bool] = {}
    out: dict = {}
    ev = C.releases(("fomc",))
    allfo = pl.read_parquet(C.ROOT / "data" / "research" / "news" / "events" / "events.parquet").filter(pl.col("kind") == "fomc")
    out["fomc_rows_all"] = allfo.height
    out["fomc_unscheduled_dropped"] = allfo.height - ev.height
    out["fomc_hm"] = sorted(set(ev["hm"].to_list()))
    ch["fomc_all_1400_et"] = out["fomc_hm"] == ["14:00"]
    cnt = {s: int(((ev["release_ms"] >= a) & (ev["release_ms"] < b)).sum()) for s, (a, b) in C.SEGS.items()}
    out["fomc_per_era"] = cnt
    ch["fomc_counts_eq_ideation"] = cnt == EXPECT_FOMC
    out["fomc_dates"] = {s: [d for t, d in zip(ev["release_ms"].to_list(), ev["ds"].to_list(), strict=True) if a <= t < b] for s, (a, b) in C.SEGS.items()}
    out["fomc_2027"] = [d for d in ev["ds"].to_list() if d.startswith("2027")]
    ch["fomc_2027_eight"] = len(out["fomc_2027"]) == 8
    out["fomc_not_wednesday_2021_2027"] = [d for d in ev["ds"].to_list() if "2021" <= d[:4] <= "2027" and datetime.fromisoformat(d).isoweekday() != 3]
    ch["fomc_wednesday_but_2024_11_07"] = out["fomc_not_wednesday_2021_2027"] == ["2024-11-07"]      # Thursday after the US election
    hrs = {}
    for d in ("2025-07-30", "2025-01-29", "2026-03-18", "2025-12-10"):
        hrs[d] = [datetime.fromtimestamp(C.et_ms(d, h) / 1000, UTC).hour for h in C.ET_BARS]
    out["et_bar_utc_hours"] = hrs
    ch["dst_hours"] = hrs["2025-07-30"] == [18, 19, 20] and hrs["2025-01-29"] == [19, 20, 21] and hrs["2025-12-10"] == [19, 20, 21]
    # bn1h (masked)
    P = bn_masked()
    D = design_bn(P)
    out["bn_coins"] = len(P["syms"])
    ch["bn_spy_absent"] = "SPYUSDT" not in P["syms"]
    fod = set(ev["ds"].to_list())
    ch["bn_masked_15_16"] = all(np.all((P["X"][h][[P["pos"][d] for d in fod if d in P["pos"]]] == -1.0) | ~np.isfinite(P["X"][h][[P["pos"][d] for d in fod if d in P["pos"]]]))
                                for h in (15, 16))
    for s in C.SEGS:
        an = D["an_is"] if s in C.IS_ERAS else D["an_ho"]
        an = [a for a in an if C.era_of(a[0]) == s]
        uo = DA.unit_ok_rows(P, an)
        pm = RDA.pairs_matrix(D["X"], P["pos"], an, uo, P["first_ms"], D["med"], C.CAP_K)
        units = int(DA.unit_ok(P, s).sum())
        out[f"bn_{s}"] = {"units": units, "meetings_in_window": len(an), "meetings_with_pair": int((pm["pairs"] > 0).sum()),
                          "pairs": int(pm["pairs"].sum()), "median_units_per_meeting": float(np.median(pm["pairs"][pm["pairs"] > 0])) if (pm["pairs"] > 0).any() else 0,
                          "without_pair": [a[1] for a, n in zip(an, pm["pairs"], strict=True) if n == 0],
                          "btc_eth_pairs": int(sum(np.isfinite(pm["r0"][:, j]).sum() for j, x in enumerate(P["syms"]) if x in ("BTCUSDT", "ETHUSDT")))}
    out["bn_IS_meetings_with_pair"] = sum(out[f"bn_{s}"]["meetings_with_pair"] for s in C.IS_ERAS)
    ch["bn_eras_reach_min"] = all(out[f"bn_{s}"]["meetings_with_pair"] >= C.MIN_REL_IS for s in C.IS_ERAS)
    ch["bn_ho_reach_min"] = out["bn_HO"]["meetings_with_pair"] >= C.MIN_REL_HO
    out["bn_filler_removed_total"] = int(sum(P["removed"].values()))
    out["pool_months"] = len(D["pool"])
    out["pool_days_median_per_month"] = float(np.median([len(v) for v in D["pool"].values()]))
    del P, D
    # Deribit 2020 (masked)
    S = sets()
    Pd = DA.deribit_panel(mask_days=S["cpi"] | S["nfp"])
    Dd = design_db(Pd)
    out["deribit_bars"] = Pd["nbars"]
    ch["deribit_2020_bars"] = all(v["bars_2020"] >= 8000 for v in Pd["nbars"].values())
    n20, c20 = nfp2020(), cpi2020()
    out["nfp_2020"] = n20["ds"].to_list()
    out["cpi_2020"] = c20["ds"].to_list()
    ch["nfp_2020_twelve"] = n20.height == 12
    ch["cpi_2020_twelve"] = c20.height == 12
    ch["nfp_2020_0830"] = sorted(set(n20["hm"].to_list())) == ["08:30"]
    for nm, an in (("nfp", Dd["an"]), ("cpi", Dd["an_cpi"])):
        pm = RDA.pairs_matrix(Dd["X"], Pd["pos"], an, None, None, Dd["med"], C.CAP_K)
        out[f"deribit_{nm}"] = {"in_window": len(an), "with_pair": int((pm["pairs"] > 0).sum()), "pairs": int(pm["pairs"].sum()),
                                "without_pair": [a[1] for a, n in zip(an, pm["pairs"], strict=True) if n == 0],
                                "baseline_min_date": min((min(a[2]) for a, n in zip(an, pm["pairs"], strict=True) if n > 0), default=None)}
    ch["deribit_nfp_reach_min"] = out["deribit_nfp"]["with_pair"] >= C.MIN_REL_NFP
    ch["deribit_baselines_in_2020"] = (out["deribit_nfp"]["baseline_min_date"] or "") >= "2020-01-01"
    ch["deribit_masked"] = bool(np.all((Pd["X"][[Pd["pos"][d] for d in (S["cpi"] | S["nfp"]) if d in Pd["pos"]]] == -1.0)
                                       | ~np.isfinite(Pd["X"][[Pd["pos"][d] for d in (S["cpi"] | S["nfp"]) if d in Pd["pos"]]])))
    # later read's venue coverage (Bybit lake 1h)
    from . import later as L

    M = L.bybit_matrix(C.DB_AS_OF)
    cov = {s: {"last": C.iso(M["last_ms"][s]), "valid_15et_bars_2026H2": int(np.isfinite(M["X"][[M["pos"][d] for d in M["days"] if "2026-08-01" <= d < "2026-12-29"], j]).sum())}
           for j, s in enumerate(M["syms"])}
    out["later_bybit_coverage"] = cov
    ch["later_symbols_live_in_lake"] = all(v["last"] is not None and v["last"] >= "2026-12-29" for v in cov.values())
    C.save("premise_a.json", {"checks": ch, **out})
    C.log("a", ch)
    return ch


# =============================================================================================================== (b) RB-1
def premise_b() -> dict:
    ch: dict[str, bool] = {}
    out: dict = {}
    from ai_trader.research.relgap import common as RC
    from ai_trader.research.relgap import data as RDA
    from ai_trader.research.relgap import premise as RPR
    from ai_trader.research.relgap import run as RRUN

    res = json.loads((RC.OUT / "res_bn.json").read_text(encoding="utf-8"))
    ref_fomc = {s: res["arms"][s]["fomc_statement_bar"]["rr"] for s in ("E1", "E2", "E3", "HO")}
    ref_rel = {s: res["segments"][s]["rr"] for s in ("E1", "E2", "E3", "HO")}
    out["relgap_stored"] = {"fomc_statement_bar": ref_fomc, "aud_d2_relhr": ref_rel}
    # RELGAP's own loader and code (values of the 08:30 and 14:00 bars: both seen in RELGAP's report)
    P = RPR.bn_inputs(mask=False)
    rel = RC.releases()
    fomc = RC.releases(("fomc",))
    evd = RC.event_days()
    Xfo = RRUN._hour_matrix(P, 14, 0)
    fod = set(fomc["ds"].to_list())
    med_fo = RDA.trailing_median(Xfo, np.array([d in fod for d in P["days"]]), RC.MED_WINDOW, RC.MED_MIN)
    for s, (lo, hi) in RC.BN_SEGS.items():
        an = RDA.anchors_for(rel, evd, lo, hi)
        pm = RDA.pairs_matrix(P["Xet"], P["pos"], an, RPR.bn_unit_ok(P, s, len(an)), P["first_ms"], P["med"], RC.CAP_K)
        k = pm["D"] > 0
        rr = float(pm["N"][k].sum() / pm["D"][k].sum())
        out[f"relgap_relhr_{s}"] = rr
        ch[f"rb1_relgap_relhr_{s}"] = abs(rr - ref_rel[s]) < 1e-9
        af = RDA.anchors_for(fomc, evd, lo, hi)
        pm = RDA.pairs_matrix(Xfo, P["pos"], af, RPR.bn_unit_ok(P, s, len(af)), P["first_ms"], med_fo, RC.CAP_K)
        k = pm["D"] > 0
        rr = float(pm["N"][k].sum() / pm["D"][k].sum())
        out[f"relgap_fomc14_{s}"] = rr
        ch[f"rb1_relgap_fomc14_{s}"] = abs(rr - ref_fomc[s]) < 1e-9
    # d2scope's loader on the 14:00 bar (unmasked hour) against RELGAP's
    Q = DA.bn_panel(hours=(14,))
    same_syms = Q["syms"] == P["syms"]
    X14 = Q["X"][14]
    ch["loader_syms_eq_relgap"] = bool(same_syms)
    ch["loader_14_eq_relgap"] = bool(same_syms and np.array_equal(np.isfinite(X14), np.isfinite(Xfo))
                                     and np.allclose(X14[np.isfinite(X14)], Xfo[np.isfinite(Xfo)], rtol=0, atol=1e-15))
    ch["loader_first_ms_eq"] = bool(same_syms and np.array_equal(Q["first_ms"], P["first_ms"]))
    ch["loader_nseg_eq"] = bool(same_syms and [{s: n[s] for s in ("E1", "E2", "E3", "HO")} for n in P["nseg"]] == [{s: n[s] for s in ("E1", "E2", "E3", "HO")} for n in Q["nseg"]])
    del P
    D = design_bn(Q, 14)
    for s in C.SEGS:
        an = [a for a in (D["an_is"] if s in C.IS_ERAS else D["an_ho"]) if C.era_of(a[0]) == s]
        pm = ST.totals(D["X"], Q["pos"], an, DA.unit_ok_rows(Q, an), Q["first_ms"], D["med"])
        rr = ST.rr_by(pm, (s,))
        out[f"d2scope_fomc14_{s}"] = rr
        ch[f"rb1_d2scope_fomc14_{s}"] = rr is not None and abs(rr - ref_fomc[s]) < 1e-9
    del Q, D
    # D2GATE AUD-D2-TAIL-FOMC from bins.parquet (relgap.premise_b's code path)
    from ai_trader.research.d2gate import stats as DS
    from ai_trader.research.d2gate.common import OUT as DOUT
    from ai_trader.research.d2gate.common import SEG, TARGET

    pl.enable_string_cache()
    B = pl.read_parquet(DOUT / "bins.parquet", columns=["symbol", "release_ms", "kind", "k", "off_min", "ok", "y"]).with_columns(
        pl.col("symbol").cast(pl.Categorical), pl.col("kind").cast(pl.Categorical))
    V = B.filter(pl.col("symbol").cast(pl.String) != "BTCUSDT")
    base = DS.pair_sums(V, *TARGET)
    elig = base.filter((pl.col("N") >= 6) & (pl.col("M") >= 48)).select("symbol", "release_ms")
    PP = base.join(elig, on=["symbol", "release_ms"], how="semi")
    for s, v in {"IS": 13.858325337010088, "HO": 8.0}.items():
        a_, b_ = SEG[s]
        q = PP.filter((pl.col("release_ms") >= a_) & (pl.col("release_ms") < b_) & (pl.col("kind").cast(pl.String) == "fomc"))
        rr = DS.rr_of(q["J"], q["N"], q["B"], q["M"])
        out[f"d2gate_fomc_{s}"] = rr
        ch[f"rb1_d2gate_fomc_{s}"] = rr is not None and abs(rr - v) < 1e-9
    C.save("premise_b.json", {"checks": ch, **out})
    C.log("b", ch)
    return ch


# =============================================================================================================== (c) PS-1(d)
def premise_c(n_rep: int = 1000) -> dict:
    ch: dict[str, bool] = {}
    half = n_rep // 2
    tol = 0.05 + 2.576 * math.sqrt(2 * 0.05 * 0.95 / half)
    out: dict = {"n_rep": n_rep, "n_ref": half, "size_tolerance": tol, "effects": EFFECTS}
    P = bn_masked()
    D = design_bn(P)

    def uo_fn(pa):
        return DA.unit_ok_rows(P, pa)

    # primary: pooled IS with the era clause
    sim = ST.placebo_stats(D["X"], P["pos"], D["an_is"], D["pool"], D["evd"], EFFECTS, n_rep, C.SEED + 100, uo_fn, P["first_ms"], D["med"])
    ev = ST.eval_rule(sim, half, primary=True)
    out["primary_IS"] = {"by_effect": ev, "bootstrap_rule_at_boundary": ST.boot_rule_rates(sim["totals"][C.RR_H0], C.RR_H0, C.RR_H1, 100),
                         "era_medians": {str(c): {e: float(np.nanmedian([x.get(e) if x.get(e) is not None else np.nan for x in sim["eras"][c]]))
                                                  for e in C.IS_ERAS} for c in EFFECTS},
                         "era_below_1_rate_at_1": float(np.mean([sum(1 for v in x.values() if v is not None and v < 1) >= 2 for x in sim["eras"][1.0]]))}
    C.log("c primary", {k: (round(v["median"], 3), v["pass_rate"], v["fail_rate"]) for k, v in ev.items()})
    ch["primary_size_pass"] = ev["1.2"]["pass_rate"] <= tol
    ch["primary_size_fail"] = ev["1.2"]["fail_rate"] <= tol
    ch["primary_contradiction_at_1.5_le_tol"] = ev["1.5"]["fail_rate"] <= tol
    ch["primary_null_recovers_1"] = abs(ev["1.0"]["median"] - 1) < 0.25
    ch["primary_monotone"] = all(ev[str(a)]["median"] < ev[str(b)]["median"] for a, b in zip(EFFECTS[:-1], EFFECTS[1:], strict=True))
    # holdout (4 meetings)
    sh = ST.placebo_stats(D["X"], P["pos"], D["an_ho"], D["pool"], D["evd"], EFFECTS, n_rep, C.SEED + 200, uo_fn, P["first_ms"], D["med"],
                          eras=None, min_rel=C.MIN_REL_HO)
    eh = ST.eval_rule(sh, half, primary=False)
    out["HO"] = {"by_effect": eh}
    C.log("c HO", {k: (round(v["median"], 3), v["pass_rate"], v["fail_rate"]) for k, v in eh.items()})
    ch["ho_size_pass"] = eh["1.2"]["pass_rate"] <= tol
    ch["ho_size_fail"] = eh["1.2"]["fail_rate"] <= tol
    # BTC / ETH arm design (power only, no verdict weight)
    sel = np.isin(np.array(P["syms"]), ["BTCUSDT", "ETHUSDT"])
    Pb = {"pos": P["pos"], "syms": [s for s, k in zip(P["syms"], sel, strict=True) if k], "nseg": [n for n, k in zip(P["nseg"], sel, strict=True) if k]}
    sb = ST.placebo_stats(D["X"][:, sel], P["pos"], D["an_is"], D["pool"], D["evd"], (1.0, 1.2, 2.0), 400, C.SEED + 250,
                          lambda pa: DA.unit_ok_rows(Pb, pa), P["first_ms"][sel], D["med"][:, sel])
    out["btc_eth_IS"] = {"by_effect": ST.eval_rule(sb, 200, primary=True)}
    # later read's one-year proxy: 8 meetings 2025-07 .. 2026-06, the 12 later symbols present in bn1h, no unit mask
    from . import later as L

    sel2 = np.isin(np.array(P["syms"]), list(L.LATER_SYMS))
    an_y = [a for a in D["an_is"] if C.ms(2025, 7, 1) <= a[0] < C.CUT]
    sl = ST.placebo_stats(D["X"][:, sel2], P["pos"], an_y, D["pool"], D["evd"], EFFECTS, n_rep, C.SEED + 300, None, None, D["med"][:, sel2],
                          eras=None, min_rel=L.MIN_MEETINGS)
    out["later_proxy"] = {"meetings": [a[1] for a in an_y], "symbols": [s for s, k in zip(P["syms"], sel2, strict=True) if k],
                          "by_effect": ST.eval_rule(sl, half, primary=False)}
    C.log("c later proxy", {k: (v["median"], v["pass_rate"], v["fail_rate"]) for k, v in out["later_proxy"]["by_effect"].items()})
    del P, D
    # Deribit 2020 NFP
    S = sets()
    Pd = DA.deribit_panel(mask_days=S["cpi"] | S["nfp"])
    Dd = design_db(Pd)
    sd = ST.placebo_stats(Dd["X"], Pd["pos"], Dd["an"], Dd["pool"], Dd["evd"], EFFECTS, n_rep, C.SEED + 400, None, None, Dd["med"],
                          eras=None, min_rel=C.MIN_REL_NFP)
    ed = ST.eval_rule(sd, half, primary=False)
    out["nfp2020"] = {"by_effect": ed, "bootstrap_rule_at_boundary": ST.boot_rule_rates(sd["totals"][C.RR_H0], C.RR_H0, C.RR_H1, 100)}
    C.log("c nfp2020", {k: (v["median"], v["pass_rate"], v["fail_rate"]) for k, v in ed.items()})
    ch["nfp_size_pass"] = ed["1.2"]["pass_rate"] <= tol
    ch["nfp_size_fail"] = ed["1.2"]["fail_rate"] <= tol
    ch["nfp_null_recovers_1"] = ed["1.0"]["median"] is not None and abs(ed["1.0"]["median"] - 1) < 0.35
    # IP-1
    out["power"] = {"REP-D2FOMC-BN1H_IS": {c: ev[str(c)]["pass_rate"] for c in EFFECTS},
                    "REP-D2FOMC-BN1H_HO": {c: eh[str(c)]["pass_rate"] for c in EFFECTS},
                    "PH-D2-NFP-2020": {c: ed[str(c)]["pass_rate"] for c in EFFECTS},
                    "REP-D2FOMC-1H-L_proxy": {c: out["later_proxy"]["by_effect"][str(c)]["pass_rate"] for c in EFFECTS}}
    out["ip1_holdout_power_at_2"] = eh["2.0"]["pass_rate"]
    out["ip1_later_read_needed"] = bool(eh["2.0"]["pass_rate"] < 0.5)
    C.save("premise_c.json", {"checks": ch, **out})
    C.log("c", ch)
    return ch


# =============================================================================================================== (e) code
def premise_e() -> dict:
    from ai_trader.research.relgap import data as RDA

    ch: dict[str, bool] = {}
    rng = np.random.default_rng(11)
    N = rng.chisquare(1, 40) * 2
    Dd = rng.chisquare(4, 40) / 4
    qm = ST.qmle(N, Dd)
    ch["qmle_eq_ratio_of_sums"] = bool(abs(qm["rr"] - N.sum() / Dd.sum()) < 1e-12)
    ch["era_clause_all_above"] = ST.era_clause({"E1": 1.1, "E2": 1.3, "E3": 1.01}) == (True, 0)
    ch["era_clause_two_below"] = ST.era_clause({"E1": 0.9, "E2": 0.8, "E3": 2.0}) == (False, 2)
    ch["era_clause_missing"] = ST.era_clause({"E1": None, "E2": 1.3, "E3": 1.5}) == (False, 0)
    ref = rng.normal(1.2, 0.15, 2000)
    d = ST.decide_primary(2.5, {"E1": 1.5, "E2": 3.0, "E3": 2.0}, ref)
    ch["decide_pass"] = d["verdict"] == "supports"
    d = ST.decide_primary(2.5, {"E1": 0.9, "E2": 3.0, "E3": 2.0}, ref)
    ch["decide_era_blocks_pass"] = d["verdict"] == "inconclusive"
    era_refs = {e: rng.normal(1.2, 0.3, 2000) for e in C.IS_ERAS}
    d = ST.decide_primary(1.3, {"E1": 0.2, "E2": 0.25, "E3": 2.0}, ref, era_refs)
    ch["decide_two_eras_sig_low_contradict"] = d["verdict"] == "contradicts"
    d = ST.decide_primary(1.3, {"E1": 0.95, "E2": 0.97, "E3": 2.0}, ref, era_refs)
    ch["decide_raw_era_clause_alone_not_contradict"] = d["verdict"] != "contradicts" and d["contradicts_by_ideation_era_clause"]
    d = ST.decide_primary(0.7, {"E1": 1.1, "E2": 1.05, "E3": 1.02}, ref)
    ch["decide_low_contradicts"] = d["verdict"] == "contradicts"
    days = DA.day_grid("2026-01-01", "2026-04-01")
    pos = {x: i for i, x in enumerate(days)}
    X = np.ones((len(days), 2))
    X[pos["2026-03-18"]] = [4.0, 9.0]
    an = [(C.et_ms("2026-03-18", 14), "2026-03-18", [C.add_days("2026-03-18", -7 * k) for k in range(1, 9)])]
    pm = RDA.pairs_matrix(X, pos, an)
    ch["pairs_toy"] = bool(pm["N"][0] == 13.0 and pm["D"][0] == 2.0)
    ch["era_of"] = C.era_of(C.ms(2022, 12, 14, 19)) == "E1" and C.era_of(C.ms(2024, 7, 31, 18)) == "E3" and C.era_of(C.ms(2026, 12, 9, 19)) == "HO"
    from . import later as L

    p = L.pins()
    ch["pins_frozen_match"] = bool(L.PINS) and p == L.PINS
    C.save("premise_e.json", {"checks": ch, "pins": p, "n_pins": len(p)})
    C.log("e", ch)
    return ch


def combine() -> dict:
    checks = {}
    for s in "abce":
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
    steps = sys.argv[1:] or ["a", "b", "c", "e"]
    for st in steps:
        if st != "combine":
            globals()[f"premise_{st}"]()
    combine()
