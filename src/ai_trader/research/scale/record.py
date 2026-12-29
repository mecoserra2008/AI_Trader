"""Record SCALE results (hypotheses.record) and diary entries; Holm over the secondaries, Sidak at ledger N.
Appended bytes of the shared files are copied to data/research/scale/appended_<name> for the commit helper.

    .venv/Scripts/python.exe scripts/ops/governor.py lock repo -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.scale.record
"""

from __future__ import annotations

from ai_trader.research import diary, hypotheses, ledger
from ai_trader.research.scale import common as C

SHARED = {"results": C.ROOT / "research" / "hypotheses_results.jsonl", "diary_index": C.ROOT / "research" / "diary" / "index.jsonl"}


class Capture:
    """Collect exactly the bytes this process appends to the shared files (size before / after each write)."""

    def __init__(self):
        self.buf: dict[str, bytes] = {}

    def run(self, path, fn, *a, **k):
        size = path.stat().st_size if path.exists() else 0
        out = fn(*a, **k)
        with open(path, "rb") as f:
            f.seek(size)
            self.buf[str(path)] = self.buf.get(str(path), b"") + f.read()
        return out


def build() -> dict:
    s1, sec, s2, imp = C.load("s1_results.json"), C.load("secondary_results.json"), C.load("s2_results.json"), C.load("impact_results.json")
    d0 = {k: C.load(f"d0_{k}.json") for k in ("v1c", "liqpit", "as1", "pit", "mapping", "pit_f3")}
    s4, s5 = sec["H-SCALE-4"], sec["H-SCALE-5"]
    p_s2 = max(s2["p_decisive"]["IS"], s2["p_decisive"]["HO"])
    hl = C.holm({"H-SCALE-2": p_s2, "H-SCALE-4": s4["p_decisive"], "H-SCALE-5": s5["p_decisive"]})
    nF = ledger.n_trials("FORECAST") + 4        # + D-SCALE-0, H-SCALE-1, -4, -5 recorded now
    nT = ledger.n_trials("TREND_OVERLAY") + 2   # + H-SCALE-2, D-SCALE-2d
    nP = ledger.n_trials("PROGRAM") + 6
    mt = {"holm_secondaries": hl, "N_FORECAST": nF, "N_TREND_OVERLAY": nT, "N_PROGRAM": nP,
          "sidak_family": {"H-SCALE-1": C.sidak(s1["primary"]["bootstrap"]["p_decisive"], nF), "H-SCALE-2": C.sidak(p_s2, nT),
                           "H-SCALE-4": C.sidak(s4["p_decisive"], nF), "H-SCALE-5": C.sidak(s5["p_decisive"], nF)},
          "sidak_program": {"H-SCALE-1": C.sidak(s1["primary"]["bootstrap"]["p_decisive"], nP), "H-SCALE-2": C.sidak(p_s2, nP),
                            "H-SCALE-4": C.sidak(s4["p_decisive"], nP), "H-SCALE-5": C.sidak(s5["p_decisive"], nP)}}
    C.save("multiple_testing.json", mt)
    return {"s1": s1, "s4": s4, "s5": s5, "s2": s2, "imp": imp, "d0": d0, "mt": mt, "p_s2": p_s2}


def rows(x: dict) -> list[tuple]:
    s1, s4, s5, s2, imp, d0, mt = x["s1"], x["s4"], x["s5"], x["s2"], x["imp"], x["d0"], x["mt"]
    p = s1["primary"]
    base = {"programme": "SCALE", "registration": "57a6ed8"}
    out = []
    out.append(("D-SCALE-0", "pooled", "inconclusive", {**base, "descriptive": True, "pass": {k: v.get("pass", v.get("counts_pass")) for k, v in d0.items() if k != "mapping"},
                "v1c_sharpe": [d0["v1c"]["sharpe_IS"], d0["v1c"]["sharpe_HO"], d0["v1c"]["sharpe_HO_sqzh_window"]],
                "liqpit_counts_pass": d0["liqpit"]["counts_pass"], "liqpit_max_turn_rel_diff": d0["liqpit"]["max_turn_rel_diff"],
                "liqpit_max_S_rel_diff": d0["liqpit"]["max_S_rel_diff"], "as1_A_h30": d0["as1"]["A_h30"]["mean"], "as1_A_t": d0["as1"]["A_h30"]["t"],
                "as1_B_h30": d0["as1"]["B_h30"]["mean"], "as1_B_t": d0["as1"]["B_h30"]["t"], "as1_events": d0["as1"]["n_events_all"],
                "pit_checks": len(d0["pit"]["flow_1m"]) + len(d0["pit"]["bars"]) + len(d0["pit"]["instruments"]) + len(d0["pit_f3"]["checks"]),
                "mapping_turn_log_ratio_median": d0["mapping"]["turn_log_ratio_median"], "mapping_rv_log_ratio_median": d0["mapping"]["rv_log_ratio_median"]},
                "reproductions and PIT checks, all pass"))
    out.append(("H-SCALE-1", "clean_holdout", p["verdict"], {**base, "tier3a": False, "n_A": p["n_A"], "n_B": p["n_B"], "coef_A": p["coef"],
                "r2_A": p["r2_A"], "r2_B": p["r2_B"], "r2_B_ci90": p["bootstrap"]["r2_B_ci90"], "slope": p["slope"], "slope_ci90": p["bootstrap"]["slope_ci90"],
                "mean_err_B": p["mean_err_B"], "p_decisive": p["bootstrap"]["p_decisive"], "gate_open": p["gate_open"],
                "part_A": "in-sample fit R2 %.3f" % p["r2_A"], "part_B": "OOS R2 %.3f slope %.3f" % (p["r2_B"], p["slope"]),
                "robustness": {k: {kk: v.get(kk) for kk in ("r2_B", "slope", "n_A", "n_B")} for k, v in s1["robustness"].items() if k != "daily_panel_HAC"},
                "daily_panel": {"r2_mean": s1["robustness"]["daily_panel_HAC"]["r2"]["mean"], "slope_mean": s1["robustness"]["daily_panel_HAC"]["slope"]["mean"]},
                "D25_arm_bootstrap": s1["robustness"]["D25_arm"]["bootstrap"], "sidak_family": mt["sidak_family"]["H-SCALE-1"],
                "N_FORECAST": mt["N_FORECAST"]},
                "R2_B 0.786 and slope 1.07 inside the band, but the R2 90 % lower bound 0.654 < 0.70; gate for H-SCALE-2 open"))
    bt = s2["bootstrap"]["1000000"]
    for segname, k in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        out.append(("H-SCALE-2", segname, s2["segment_verdicts"][k], {**base, "tier3a": False, "segment": k, "Q_usd": 1e6, "model": "M1",
                    "sleeve_sharpe_base": s2["base"][k]["sleeve"], "sleeve_sharpe_1M": s2["table"]["M1"]["1000000"]["sleeve"][k],
                    "rho": s2["table"]["M1"]["1000000"]["rho"][k], "rho_ci90": bt[k]["rho_ci90"], "p_lt_0.9": bt[k]["p_lt_0.9"],
                    "Y": imp["primary"]["Y"], "Y_ci90": imp["bootstrap"]["Y_ci90"], "capacity90_usd_M1": s2["breakeven"]["M1"]["capacity90_Q_USD"],
                    "overall_verdict": s2["verdict"], "holm": mt["holm_secondaries"]["H-SCALE-2"], "sidak_family": mt["sidak_family"]["H-SCALE-2"],
                    "N_TREND_OVERLAY": mt["N_TREND_OVERLAY"], "depth": "modelled for every leg (extrapolated from turnover and RV)"},
                    "rho(1M) point %.3f, 90 %% interval [%.3f, %.3f]" % (s2["table"]["M1"]["1000000"]["rho"][k], *bt[k]["rho_ci90"])))
    out.append(("H-SCALE-4", "clean_holdout", s4["verdict"], {**base, "tier3a": False, "n_both": s4["n_both"], "rho": s4["rho"], "rho_ci90": s4["rho_ci90"],
                "g_tick": s4["ols_B_both"]["g"][1], "p_tick": s4["ols_B_both"]["p_g1_pos"], "g_age": s4["ols_B_both"]["g"][2],
                "p_age": s4["ols_B_both"]["p_g2_neg"], "p_decisive": s4["p_decisive"], "holm": mt["holm_secondaries"]["H-SCALE-4"],
                "sidak_family": mt["sidak_family"]["H-SCALE-4"], "meas_over_model_median": [s4["median_meas_over_model_A"], s4["median_meas_over_model_B"]]},
                "residual persistent (rho 0.96) and loads on tick/price; listing-age slope -0.13 misses (p 0.061)"))
    out.append(("H-SCALE-5", "clean_holdout", s5["verdict"], {**base, "tier3a": False, "part_A": {k: s5["A"][k] for k in ("delta", "se_nw24", "p_support", "p_contra", "verdict", "top_hours")},
                "part_B": {k: s5["B"][k] for k in ("delta", "se_nw24", "p_support", "p_contra", "verdict", "top_hours")},
                "B_no_dup_delta": s5["B_no_dup"]["delta"], "p_decisive": s5["p_decisive"], "holm": mt["holm_secondaries"]["H-SCALE-5"]},
                "stress-hour depth residual is not lower than in other hours (A +0.04, B +0.21 log points)"))
    tab = {name: {q: v["rho"] for q, v in r.items()} for name, r in s2["table"].items()}
    out.append(("D-SCALE-2d", "pooled", "inconclusive", {**base, "descriptive": True, "tier3a": False, "rho_table": tab,
                "breakeven": {k: {kk: v[kk] for kk in ("breakeven_Q_USD", "capacity90_Q_USD")} for k, v in s2["breakeven"].items()},
                "books_M1": s2["books_M1"], "share_legs_beyond_calibrated_x": s2["share_legs_beyond_calibrated_x"]},
                "capacity tables, all models and bands"))
    return out


DIARY = [
    ("test", "SCALE: D-SCALE-0 reproductions and PIT checks before any SCALE statistic",
     "Ran after the registration (57a6ed8) was on origin. (a) v1c through execv1c.Builder: OFFICIAL coin streams equal W (max 1.4e-14), "
     "book equals book_daily_v1c.parquet (8.8e-17), Sharpe 1.396 IS / 1.427 HO / 1.428 on SQZH's window. (b) LIQPIT hourly counts exact "
     "(104 / 33,359 / 27,228; 239 / 134,003 / 129,517); 12 symbol-hours of turnover vs lake flow_1m within 2.2e-8 relative, spread within "
     "5e-5 (per-minute vs per-candle weighting). (c) H-AS1 from UNTESTED-2's cache: A +0.436 bp t 13.27, B +0.441 t 10.08, 1,095,926 events. "
     "(d) 12 flow_1m + 20 bar + 10 instrument + 12 flow_3s spot checks equal the whole-glob read_asof; max known_ts read 2026-12-28 00:00:02 "
     "< AS_OF. (e) on 126 full coin-days, flow_1m turnover / Bybit 1d turnover median log ratio -0.0003, RV from hour-end mids / 1h bars +0.009."),
    ("result", "SCALE: H-SCALE-1 inconclusive (R2_B 0.786, slope 1.07, R2 lower bound 0.654); gate for H-SCALE-2 open",
     "Part A fit on 61 crypto perps (November has many collector gaps): y = -5.04 + 0.881 lnT - 1.46 lnRV, R2_A 0.853. Part B (172 perps): "
     "OOS R2 0.786 [0.654, 0.858], calibration slope 1.066 [0.942, 1.144]. The slope is fine; the R2 interval crosses 0.70, so the registered "
     "interval rule reads inconclusive (decisive p 0.12). December depth sits 0.54 log points below the November fit on average (a level shift "
     "that costs R2, not slope). Robustness: no 12-09..18 0.784 / 1.04; symbols in both parts 0.878 / 1.00; reverse B->A 0.760 / 0.92; daily "
     "panel mean R2 0.685, slope 1.03 (25 days). The D25 arm passes the interval rule as a descriptive arm: R2_B 0.838 [0.749, 0.888], slope 0.99 "
     "[0.91, 1.05]. 30 crypto perps lack 5 valid days in either part, mostly books that never reach 100 bp (BTC, HYPE, BNB)."),
    ("observation", "SCALE: the flow_3s impact curve is concave at small flows and close to square root where size matters",
     "8.86 M candles, 21 perps, 60 s horizon, flow / depth-100 bins. Mean signed move in sigma_1m units rises from 0.18 at x = 1e-4 to 0.37 at "
     "x = 7e-3 and 2.13 at x = 0.23 (the largest bin with n >= 200). Power fit (equal-weight bins) delta 0.34; square root through the origin "
     "Y 4.38 [3.83, 4.81] fits the 1e-3..0.2 range and over-predicts small flows. 3 s / 60 s / 300 s give Y 3.83 / 4.38 / 4.22, so the move does "
     "not decay (as H-AS1 found). On H-AS1 event candles Y is 5.73. Feedback trading biases Y up: conservative for capacity."),
    ("result", "SCALE: H-SCALE-2 inconclusive -- the six-coin crypto sleeve keeps 93.6 % (IS) / 95.7 % (HO) of its Sharpe at USD 1M per trade",
     "M1 (square-root, depth from turnover and RV). Base sleeve Sharpe 1.314 IS / 1.949 HO. rho(1M) 0.936 [0.846, 0.965] IS, 0.957 [0.790, 1.140] HO "
     "(model + sampling bootstrap, 1,000 reps). Lower bounds < 0.90, so inconclusive (p 0.165 / 0.134). 90 %-capacity per trade: M1 USD 2.5M, "
     "M2 7.1M, M3 (linear book walk) 1.8M, M4 (sqrt ADV, Y 1) 0.52M, M1 at the depth prediction low band 0.97M. No v1c trade leg fell in the "
     "flow-covered window, so every leg's depth is extrapolated from turnover (the main assumption). At USD 1M, 21 % of legs need flow / depth "
     "beyond the largest calibrated bin."),
    ("result", "SCALE: H-SCALE-4 inconclusive, H-SCALE-5 contradicts",
     "H-SCALE-4: the TRENDX spread-model residual is persistent across parts (Spearman 0.96 [0.91, 0.98], 61 perps) and loads on ln tick/price "
     "(+0.58, p < 1e-15), but the listing-age slope -0.13 misses (p 0.061): inconclusive. Measured / model half-spread median 0.77 in Nov, 1.01 in "
     "Dec. H-SCALE-5: in top-decile market-RV hours the depth residual is higher, not lower, than in other hours (A +0.04, B +0.21 log points, "
     "NW-24 SE 0.06-0.07): contradicts in both parts. No stress haircut beyond the turnover / RV model is indicated. Holm over secondaries: "
     "S4 0.18, S2 0.33, S5 1.0."),
    ("mistake", "SCALE: registration commit first built on a stale base; working-tree registry was locked",
     "My first registration commit (35ee3fe) was made locally on d6f045a while the desk pushed 742ab74 (PIPELINE.md) to origin, so the push was "
     "rejected. Per the coordinator I rebuilt the same tree on origin/main (57a6ed8), pushed it, and moved local main with a compare-and-swap; "
     "no SCALE statistic was computed before 57a6ed8 was on origin. Separately, `git checkout HEAD -- research/hypotheses.yaml` failed (file held "
     "open by another process); I appended the exact HEAD bytes in place instead. Lesson: fetch and pin origin/main, not local HEAD, as the parent."),
    ("decision", "SCALE: SCALE-3 not run; capacity statement for the server plan",
     "SCALE-3 (depth resilience) was not registered: it is the heaviest flow_3s job and was conditional on SCALE-1 passing, which it did not "
     "strictly. Capacity statement (recommendation only): under the primary model the v1c crypto sleeve keeps >= 90 % of its Sharpe up to about "
     "USD 1-2.5M per trade; the conservative turnover-only model says about USD 0.5M. A server package should cap the crypto sleeve at about USD "
     "0.5M per trade until forward fills measure real impact; AVAX, ENA and SUI bind first."),
]


def run() -> dict:
    x = build()
    cap = Capture()
    rec = []
    for hid, segm, verdict, metrics, note in rows(x):
        rec.append(cap.run(SHARED["results"], hypotheses.record, hid, segm, verdict, metrics, note, "data/research/scale/"))
    d = diary._dir()
    for kind, title, body in DIARY:
        from ai_trader.core.time import now

        md = d / f"{now():%Y-%m-%d}.md"
        size_md = md.stat().st_size if md.exists() else 0
        cap.run(SHARED["diary_index"], diary.entry, kind, title, body, tags=["SCALE"],
                hypotheses=["H-SCALE-1", "H-SCALE-2", "H-SCALE-4", "H-SCALE-5"])
        with open(md, "rb") as f:
            f.seek(size_md)
            cap.buf[str(md)] = cap.buf.get(str(md), b"") + f.read()
    for path, b in cap.buf.items():
        name = path.replace("\\", "/").split("/research/")[-1].replace("/", "__")
        with open(C.guard(C.OUT / f"appended__{name}"), "wb") as f:
            f.write(b)
    return {"rows": len(rec), "files": list(cap.buf)}


if __name__ == "__main__":
    print(run())
