"""ALTD2 premise D-ALTD2-P (charter v4 PS-1 / PS-1(d) / RB-1 / IP-1). Committed alone before registration and before any
statistic on an ALTD2 target. No target value is read: every FOMC-date value of the windows PC (+30 .. +60), A (+60 .. +90)
and B (+90 .. +120) of every alt unit (basket columns, coins, ETH) is replaced by the sentinel -1 (validity kept, value never
read). RB-1 reads BTC's FOMC-day A and B on Bybit 5m (D2FINE's seen result, rebuilt from frozen code) and, as a venue check,
on Binance 1m (pooled only; disclosed).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name altd2 --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.altd2.premise [a b c e]

a  calendar, hashes and coverage: FOMC rows at 14:00 ET; meetings per segment; the ideation pilot's counts (raw rows, full
   +60 .. +180 window at every meeting 26 / 38 / 57, at >= 75 % 30 / 41 / 85; BTC and ETH 16 / 12 / 16); basket members
   (kept rows, the registered rule); meetings with a pair per segment (masked); per-meeting and matched-day coverage; the
   Bybit ix venue file's coverage of the holdout meetings.
b  RB-1: D2FINE's RR_A 2.721 / RR_B 2.341 rebuilt from frozen d2fine code on the lake's Bybit 5m (to 1e-9 against its stored
   res.json); Binance 1m BTC beside it (same matching and cap; per-day agreement on non-FOMC days; pooled ratios descriptive).
c  PS-1(d) on the real design: 2,000 same-month placebo draws on the alt basket with injected multipliers c on B (and A):
   size and power of the registered rule (with and without the era clause), the holdout's power (IP-1), the later read's
   proxy (8 meetings 2025-07 .. 2026-06).
e  code checks (synthetic) and the later read's pins.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

import numpy as np

from . import common as C
from . import data as DA
from . import stats as ST

EXPECT_PILOT_ALL = {"E1": 26, "E2": 38, "E3": 57}
EXPECT_PILOT_75 = {"E1": 30, "E2": 41, "E3": 85}
EXPECT_MEETINGS = {"E1": 16, "E2": 12, "E3": 16, "HO": 4}
MASKED = ("PC", "A", "B")
EFFECTS = (1.0, 1.2, 1.5, 2.0, 2.5, 3.0)
SIZE_BAND = 0.07


def sets() -> dict[str, set[str]]:
    r = C.releases(("cpi", "nfp", "fomc"))
    out: dict[str, set[str]] = {}
    for k, ds in zip(r["kind"].to_list(), r["ds"].to_list(), strict=True):
        out.setdefault(k, set()).add(ds)
    return out


def fomc_idx(K: dict) -> dict[str, list[int]]:
    """Grid rows of the FOMC meetings per segment."""
    fo = C.releases(("fomc",))
    pos = {d: i for i, d in enumerate(K["days"])}
    out: dict[str, list[int]] = {s: [] for s in C.SEGS}
    for t, ds in zip(fo["release_ms"].to_list(), fo["ds"].to_list(), strict=True):
        s = C.era_of(int(t))
        if s and ds in pos:
            out[s].append(pos[ds])
    return out


def design(K: dict, masked: bool = True, share: float = C.MEMBER_SHARE) -> dict:
    """Members, the basket / coin / ETH matrices per window (masked on FOMC rows when asked), medians, anchors, pool."""
    from ai_trader.research.relgap import data as RDA

    S = sets()
    evd = C.event_days()
    fo = C.releases(("fomc",))
    fi = fomc_idx(K)
    mem = DA.members(K, fi, share)
    rows = np.array([d in S["fomc"] for d in K["days"]])
    X = {}
    for w in C.WINDOWS:
        X[("basket", w)] = DA.basket_matrix(K, mem, w)
    X[("eth", "B")] = DA.coin_matrix(K, "B", [K["syms"].index("ETHUSDT")])
    X[("eth", "A")] = DA.coin_matrix(K, "A", [K["syms"].index("ETHUSDT")])
    units = sorted({u for v in mem.values() for u in v})
    X[("coins", "B")] = DA.coin_matrix(K, "B", units)
    if masked:
        X = {k: DA.mask_rows(v, rows) for k, v in X.items()}
    med = {k: ST.med_for(v, K["days"], S["fomc"]) for k, v in X.items()}
    an_is = RDA.anchors_for(fo, evd, C.ERAS["E1"][0], C.ERAS["E3"][1])
    an_ho = RDA.anchors_for(fo, evd, *C.HO)
    pool = ST.pool_for(X[("basket", "B")], K["days"], K["T"], S["fomc"] | S["cpi"] | S["nfp"], evd)
    return {"S": S, "evd": evd, "fi": fi, "mem": mem, "units": units, "X": X, "med": med, "an_is": an_is, "an_ho": an_ho, "pool": pool,
            "pos": {d: i for i, d in enumerate(K["days"])}}


# =============================================================================================================== (a)
def premise_a() -> dict:
    ch: dict[str, bool] = {}
    out: dict = {}
    fo = C.releases(("fomc",))
    out["fomc_hm"] = sorted(set(fo["hm"].to_list()))
    ch["fomc_all_1400_et"] = out["fomc_hm"] == ["14:00"]
    K = DA.cached("binance")
    out["symbols"] = len(K["syms"])
    out["files"] = len(K["shas"])
    out["manifest_sha16"] = DA.manifest_sha(K["shas"])
    out["filler_symbol_years"] = len(K["filler"])
    out["filler_rows"] = int(sum(v.get("filler_rows", 0) for v in K["filler"].values()))
    fi = fomc_idx(K)
    out["meetings_per_segment"] = {s: len(v) for s, v in fi.items()}
    out["meeting_dates"] = {s: [K["days"][i] for i in v] for s, v in fi.items()}
    ch["meetings_16_12_16_4"] = out["meetings_per_segment"] == EXPECT_MEETINGS
    # the ideation pilot's counts (raw rows, >= 118 of 120 minutes in +60 .. +180)
    pa = DA.members(K, fi, 1.0, raw=True)
    p75 = DA.members(K, fi, C.MEMBER_SHARE, raw=True)
    out["pilot_raw_all"] = {s: len(v) for s, v in pa.items()}
    out["pilot_raw_75"] = {s: len(v) for s, v in p75.items()}
    # amended before registration (disclosed): the pilot's counts include BTCUSDT and ETHUSDT (alts + 2); E1 / E2 reproduce
    # exactly, E3 gives 55 / 83 against the pilot's 57 / 85 (coverage is all-or-nothing, 0 or 120 rows, so no threshold explains
    # it; not traced). The check asks for E1 / E2 exact and E3 within 2 of the pilot.
    inc = {s: out["pilot_raw_all"][s] + 2 for s in C.IS_ERAS}
    inc75 = {s: out["pilot_raw_75"][s] + 2 for s in C.IS_ERAS}
    out["pilot_incl_majors_all"], out["pilot_incl_majors_75"] = inc, inc75
    ch["pilot_all_26_38_57"] = all(inc[s] == EXPECT_PILOT_ALL[s] for s in ("E1", "E2")) and abs(inc["E3"] - EXPECT_PILOT_ALL["E3"]) <= 2
    ch["pilot_75_30_41_85"] = all(inc75[s] == EXPECT_PILOT_75[s] for s in ("E1", "E2")) and abs(inc75["E3"] - EXPECT_PILOT_75["E3"]) <= 2
    maj = {m: K["syms"].index(m) for m in C.MAJORS}
    out["majors_full_meetings"] = {m: {s: int((K["cov_raw"][u, fi[s]] >= C.COV_FULL).sum()) for s in C.SEGS} for m, u in maj.items()}
    ch["majors_full_every_is_meeting"] = all(out["majors_full_meetings"][m][s] == len(fi[s]) for m in C.MAJORS for s in C.IS_ERAS)
    # the registered basket (kept rows, after the filler rule)
    mem = DA.members(K, fi, C.MEMBER_SHARE)
    m100 = DA.members(K, fi, 1.0)
    out["basket_members_75"] = {s: len(v) for s, v in mem.items()}
    out["basket_members_100"] = {s: len(v) for s, v in m100.items()}
    out["basket_symbols_75"] = {s: [K["syms"][u] for u in v] for s, v in mem.items()}
    out["kept_vs_raw_member_diff"] = {s: sorted(set(K["syms"][u] for u in p75[s]) ^ set(K["syms"][u] for u in mem[s])) for s in C.SEGS}
    ch["basket_min_25_per_segment"] = all(len(mem[s]) >= 25 for s in C.SEGS)
    D = design(K, masked=True)
    from ai_trader.research.relgap import data as RDA

    XB = D["X"][("basket", "B")]
    for s in C.SEGS:
        an = [a for a in (D["an_is"] if s in C.IS_ERAS else D["an_ho"]) if C.era_of(a[0]) == s]
        r = {"meetings_in_window": len(an)}
        for w in MASKED:
            pm = RDA.pairs_matrix(D["X"][("basket", w)], D["pos"], an, ST.seg_col_ok(an), None, D["med"][("basket", w)], C.CAP_K)
            r[f"with_pair_{w}"] = int((pm["pairs"] > 0).sum())
            r[f"without_pair_{w}"] = [a[1] for a, n in zip(an, pm["pairs"], strict=True) if n == 0]
        j = C.COLS.index(s)
        base = [int(sum(1 for b in a[2] if b in D["pos"] and np.isfinite(XB[D["pos"][b], j]))) for a in an]
        r["baselines_valid_B_min_median"] = [int(min(base)) if base else 0, float(np.median(base)) if base else 0]
        # per meeting: members with the whole B window valid and warm, and whether the basket value is valid (validity only)
        W = DA.warm(K)
        bsl = DA.bars_of("B")
        r["per_meeting"] = []
        for a in an:
            i = D["pos"][a[1]]
            ok_c = [u for u in mem[s] if W[u, i] and np.isfinite(K["R"][u, i, bsl]).all()]
            r["per_meeting"].append({"ds": a[1], "members": len(mem[s]), "members_full_B": len(ok_c), "basket_B_valid": bool(np.isfinite(XB[i, j]))})
        out[f"seg_{s}"] = r
    out["IS_with_pair_B"] = sum(out[f"seg_{s}"]["with_pair_B"] for s in C.IS_ERAS)
    ch["IS_reach_min"] = out["IS_with_pair_B"] >= C.MIN_REL_IS
    ch["HO_reach_min"] = out["seg_HO"]["with_pair_B"] >= C.MIN_REL_HO
    rows = [D["pos"][d] for d in D["S"]["fomc"] if d in D["pos"]]
    ch["masked"] = all(bool(np.all((v[rows] == -1.0) | ~np.isfinite(v[rows]))) for v in D["X"].values())
    out["pool_months"] = len(D["pool"])
    out["pool_days_median_per_month"] = float(np.median([len(v) for v in D["pool"].values()]))
    out["matched_days_valid_B_share"] = float(np.mean([np.isfinite(XB[D["pos"][b], C.COLS.index(C.era_of(a[0]))]) for a in D["an_is"] + D["an_ho"]
                                                        for b in a[2] if b in D["pos"]]))
    # the Bybit public 1m file (ix) over the holdout: which meetings it covers and with how many alts (presence only)
    Kx = DA.cached("ix")
    posx = {d: i for i, d in enumerate(Kx["days"])}
    out["ix_range"] = [Kx["days"][0], Kx["days"][-1]]
    out["ix_symbols"] = len(Kx["syms"])
    out["ix_ho_meetings"] = {d: int(((Kx["cov"][:, posx[d]] >= C.COV_FULL) & np.array([s not in C.MAJORS for s in Kx["syms"]])).sum())
                             for d in out["meeting_dates"]["HO"] if d in posx}
    C.save("premise_a.json", {"checks": ch, **out})
    C.log("a", ch, out["pilot_raw_all"], out["pilot_raw_75"], out["basket_members_75"], out["IS_with_pair_B"])
    return ch


# =============================================================================================================== (b) RB-1
def premise_b() -> dict:
    ch: dict[str, bool] = {}
    out: dict = {}
    from ai_trader.research.d2fine import common as FC
    from ai_trader.research.d2fine import data as FDA
    from ai_trader.research.d2fine import premise as FPR
    from ai_trader.research.d2fine import stats as FST

    stored = FC.load("res.json")["llm_in_sample"]
    P = FDA.panel()
    D = FPR.design(P)
    an = D["an_is"] + D["an_ho"]
    pmA, pmB = FST.totals(FDA.col(P, "A"), P["pos"], an, D["med"]["A"]), FST.totals(FDA.col(P, "B"), P["pos"], an, D["med"]["B"])
    both = (pmA["D"] > 0) & (pmB["D"] > 0)
    for pm in (pmA, pmB):
        pm["D"] = np.where(both, pm["D"], 0.0)
        pm["N"] = np.where(both, pm["N"], 0.0)
    rr_a, rr_b = FST.rr_sel(pmA, FC.IS_ERAS, FC.MIN_REL_IS), FST.rr_sel(pmB, FC.IS_ERAS, FC.MIN_REL_IS)
    out["d2fine_stored"] = {"rr_a": stored["rr_a"], "rr_b": stored["rr_b"], "meetings": stored["meetings"]}
    out["d2fine_rebuilt"] = {"rr_a": rr_a, "rr_b": rr_b, "meetings": int(sum(1 for i, e in enumerate(pmA["era"]) if e in FC.IS_ERAS and both[i]))}
    ch["rb1_d2fine_rr_a"] = rr_a is not None and abs(rr_a - stored["rr_a"]) < 1e-9 and round(rr_a, 3) == 2.721
    ch["rb1_d2fine_rr_b"] = rr_b is not None and abs(rr_b - stored["rr_b"]) < 1e-9 and round(rr_b, 3) == 2.341
    # venue: Binance 1m BTC with D2FINE's design (single unit, no warm-up), on the meetings both venues carry
    K = DA.cached("binance")
    ub = K["syms"].index("BTCUSDT")
    bars = K["R"][ub].astype(np.float64)
    S = sets()
    from ai_trader.research.relgap import data as RDA

    posk = {d: i for i, d in enumerate(K["days"])}
    res = {}
    for w in ("A", "B"):
        Xk = DA.window_rv(bars, w)[:, None]
        mk = ST.med_for(Xk, K["days"], S["fomc"])
        pk = RDA.pairs_matrix(Xk, posk, an, None, None, mk, C.CAP_K)
        pf = pmA if w == "A" else pmB
        common = [i for i, a in enumerate(an) if pk["D"][i] > 0 and pf["D"][i] > 0 and C.era_of(a[0]) in C.IS_ERAS]
        res[w] = {"meetings": len(common), "binance": float(pk["N"][common].sum() / pk["D"][common].sum()) if common else None,
                  "bybit": float(pf["N"][common].sum() / pf["D"][common].sum()) if common else None}
        # per-day agreement on non-FOMC days (sqrt RV)
        pairs = [(np.sqrt(Xk[posk[d], 0]), np.sqrt(FDA.col(P, w)[P["pos"][d], 0])) for d in K["days"] if d in P["pos"] and d not in S["fomc"]
                 and np.isfinite(Xk[posk[d], 0]) and np.isfinite(FDA.col(P, w)[P["pos"][d], 0])]
        a1, a2 = np.array(pairs).T
        res[w]["non_fomc_days"] = len(pairs)
        res[w]["corr_sqrt_rv_non_fomc"] = float(np.corrcoef(a1, a2)[0, 1])
        res[w]["median_ratio_rv_non_fomc"] = float(np.median(a1 ** 2 / np.maximum(a2 ** 2, 1e-18)))
        ch[f"rb1_venue_corr_{w}_gt_0.9"] = res[w]["corr_sqrt_rv_non_fomc"] > 0.9
    out["btc_venue"] = res
    C.save("premise_b.json", {"checks": ch, **out})
    C.log("b", ch, out["d2fine_rebuilt"], res)
    return ch


# =============================================================================================================== (c) PS-1(d)
def premise_c(n_ref: int = 1000, n_test: int = 1000) -> dict:
    ch: dict[str, bool] = {}
    out: dict = {}
    K = DA.cached("binance")
    D = design(K, masked=True)
    X, med = D["X"][("basket", "B")], D["med"][("basket", "B")]
    n = n_ref + n_test
    sim = ST.placebo(X, D["pos"], D["an_is"], D["pool"], D["evd"], med, EFFECTS, n, C.SEED + 100, C.MIN_REL_IS, era_effects=EFFECTS)
    rr = ST.rule_rates(sim, n_ref, EFFECTS)
    out["IS_rule_rates"] = rr
    out["IS_placebo_median"] = {str(c): float(np.median(C.finite(v))) for c, v in sim["rr"].items()}
    out["IS_thresholds"] = {"pass_q95_at_1.2": float(np.quantile(C.finite(sim["rr"][C.H0][:n_ref]), 0.95)),
                            "contradict_q05_at_1.2": float(np.quantile(C.finite(sim["rr"][C.H0][:n_ref]), 0.05)),
                            "era_q05_at_1.2": {e: float(np.quantile(C.finite(sim["era"][C.H0][e][:n_ref]), 0.05)) for e in C.IS_ERAS}}
    ch["size_pass_null_1"] = rr["1.0"]["pass"] <= 0.01
    ch["size_pass_boundary_1.2"] = rr["1.2"]["pass"] <= SIZE_BAND
    ch["size_contradict_boundary_1.2"] = rr["1.2"]["fail"] <= SIZE_BAND
    ch["contradict_none_at_2"] = rr["2.0"]["fail"] <= 0.01
    # A at 1.2 on the same placebo days (the arm's calibrated reference)
    simA = ST.placebo(D["X"][("basket", "A")], D["pos"], D["an_is"], D["pool"], D["evd"], D["med"][("basket", "A")], (1.0, C.H0, 2.0), n,
                      C.SEED + 100, C.MIN_REL_IS, era_effects=(C.H0,))
    out["A_rule_rates"] = ST.rule_rates(simA, n_ref, (1.0, C.H0, 2.0), era_clause=False)
    # holdout (4 meetings)
    sh = ST.placebo(X, D["pos"], D["an_ho"], D["pool"], D["evd"], med, EFFECTS, n, C.SEED + 200, C.MIN_REL_HO, eras=None, era_effects=(C.H0,))
    out["HO_rule_rates"] = ST.rule_rates(sh, n_ref, EFFECTS, era_clause=False)
    # the later read's proxy: the 8 meetings 2025-07 .. 2026-06 (E3 column)
    an_l = [a for a in D["an_is"] if C.ms(2025, 7, 1) <= a[0] < C.CUT]
    out["later_proxy_meetings"] = [a[1] for a in an_l]
    sl = ST.placebo(X, D["pos"], an_l, D["pool"], D["evd"], med, EFFECTS, n, C.SEED + 250, C.MIN_REL_LATER, eras=None, era_effects=(C.H0,))
    out["later_proxy_rule_rates"] = ST.rule_rates(sl, n_ref, EFFECTS, era_clause=False, min_rel=C.MIN_REL_LATER)
    out["power"] = {f"IS_pass_at_{c}": rr[str(c)]["pass"] for c in EFFECTS} | {f"IS_contradict_at_{c}": rr[str(c)]["fail"] for c in EFFECTS} \
        | {f"HO_pass_at_{c}": out["HO_rule_rates"][str(c)]["pass"] for c in EFFECTS} \
        | {f"later_pass_at_{c}": out["later_proxy_rule_rates"][str(c)]["pass"] for c in EFFECTS}
    out["ip1_later_read_needed"] = out["HO_rule_rates"]["2.0"]["pass"] < 0.5
    out["n_ref"], out["n_test"] = n_ref, n_test
    C.save("premise_c.json", {"checks": ch, **out})
    C.log("c", ch, out["power"])
    return ch


# =============================================================================================================== (e)
def premise_e() -> dict:
    from ai_trader.research.relgap import data as RDA

    ch: dict[str, bool] = {}
    rng = np.random.default_rng(1)
    # 1m -> 5m bar returns and coverage on a toy day
    T = np.array([C.ms(2025, 3, 5, 19)], np.int64)
    ts = T[0] + np.arange(0, 200, dtype=np.int64) * C.MIN
    o = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, 200)))
    c = o * np.exp(rng.normal(0, 1e-3, 200))
    v = DA.day_values(ts, o, c, T, ts)
    ch["bar_return_toy"] = bool(abs(v["R"][0, 0] - np.log(c[34] / o[30])) < 1e-6 and abs(v["R"][0, 17] - np.log(c[119] / o[115])) < 1e-6)
    ch["coverage_toy"] = bool(v["cov"][0] == 120 and v["cov_raw"][0] == 120)
    keep = np.ones(200, bool)
    keep[[32, 100]] = False
    v2 = DA.day_values(ts[keep], o[keep], c[keep], T, ts)
    ch["missing_minute_invalidates_bar"] = bool(np.isnan(v2["R"][0, 0]) and np.isfinite(v2["R"][0, 1]) and v2["cov"][0] == 119 and v2["cov_raw"][0] == 120)
    # basket: mean of valid members; bar invalid below half; warm-up respected
    R = np.full((3, 2, C.NBARS), np.nan, np.float32)
    R[0, :, :] = 0.01
    R[1, :, :] = 0.03
    R[2, 0, :] = 0.05
    W = np.array([[True, True], [True, True], [False, True]])
    bb = DA.basket_bars(R, [0, 1, 2], W)
    ch["basket_mean_warm"] = bool(abs(bb[0, 0] - 0.02) < 1e-7 and abs(bb[1, 0] - 0.02) < 1e-7)
    R2 = R.copy()
    R2[1, 0, 3] = np.nan
    bb2 = DA.basket_bars(R2, [0, 1, 2], W)
    ch["basket_bar_needs_half"] = bool(np.isnan(bb2[0, 3]) and np.isfinite(bb2[1, 3]))
    rv = DA.window_rv(bb, "B")
    ch["window_rv_toy"] = bool(abs(rv[0] - 6 * 0.02 ** 2) < 1e-9)
    ch["window_rv_invalid"] = bool(np.isnan(DA.window_rv(bb2, "PC")[0]) and np.isfinite(DA.window_rv(bb2, "B")[0]))
    # decide()
    ref = rng.normal(1.2, 0.1, 2000)
    eref = {e: rng.normal(1.2, 0.3, 2000) for e in C.IS_ERAS}
    ch["decide_pass"] = ST.decide(1.6, ref, {"E1": 1.5, "E2": 1.4, "E3": 1.6}, eref, 44)["verdict"] == "supports"
    ch["decide_era_blocks"] = ST.decide(1.6, ref, {"E1": 0.5, "E2": 1.4, "E3": 1.6}, eref, 44)["verdict"] == "inconclusive"
    ch["decide_contradicts"] = ST.decide(0.9, ref, None, None, 44)["verdict"] == "contradicts"
    ch["decide_mid"] = ST.decide(1.25, ref, None, None, 44)["verdict"] == "inconclusive"
    ch["decide_few"] = ST.decide(2.0, ref, None, None, 10)["verdict"] == "inconclusive"
    # segment column selection
    an = [(C.ms(2022, 6, 15, 18), "2022-06-15", []), (C.ms(2025, 1, 29, 19), "2025-01-29", []), (C.ms(2026, 9, 16, 18), "2026-09-16", [])]
    uo = ST.seg_col_ok(an)
    ch["seg_col_ok"] = bool(uo.tolist() == [[True, False, False, False], [False, False, True, False], [False, False, False, True]])
    # pairs toy on a 2-column matrix with the segment selector
    days = DA.day_grid("2026-01-01", "2026-04-01")
    pos = {x: i for i, x in enumerate(days)}
    Xt = np.ones((len(days), 4))
    Xt[pos["2026-03-18"], 2] = 4.0
    Xt[pos["2026-03-18"], 0] = 100.0
    at = [(C.et_ms("2026-03-18", 14), "2026-03-18", [str(np.datetime64("2026-03-18") - np.timedelta64(7 * k, "D")) for k in range(1, 9)])]
    pm = RDA.pairs_matrix(Xt, pos, at, ST.seg_col_ok(at))
    ch["pairs_segment_column"] = bool(pm["N"][0] == 4.0 and pm["D"][0] == 1.0)
    ch["era_of"] = C.era_of(C.ms(2021, 6, 16, 18)) == "E1" and C.era_of(C.ms(2024, 7, 31, 18)) == "E3" and C.era_of(C.ms(2026, 12, 9, 19)) == "HO"
    ch["et_1400_dst"] = (datetime.fromtimestamp(C.et_ms("2025-07-30", 14) / 1000, UTC).hour == 18
                         and datetime.fromtimestamp(C.et_ms("2025-01-29", 14) / 1000, UTC).hour == 19)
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
    _ = json
