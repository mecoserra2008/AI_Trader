"""INTAKE1 result rows (block rule in research/hypotheses_pending/INTAKE1.yaml) -> data/research/intake1/rows.jsonl.

    python -m ai_trader.research.intake1.rows
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

from ai_trader.research.intake1.analyse import BASE, RES, js

DATA = ("data/research/intake1 (x4/, x6/, x3/, others/, res/*.json, res/streams_*.parquet); "
        "research/reports/intake1_2026-12-24.md")
NOTE = "registered in block INTAKE1 (5f87e7b, research/hypotheses_pending/INTAKE1.yaml); DSR N = 1,375"


def _m(d: dict) -> dict:
    return {k: d.get(k) for k in ("n", "mean", "sharpe", "nw_t", "p_one", "first", "last") if k in d}


def build_rows() -> list[dict]:
    x4 = json.loads((RES / "x4.json").read_text())
    x6 = json.loads((RES / "x6.json").read_text())
    x3 = json.loads((RES / "x3.json").read_text())
    ot = json.loads((RES / "others.json").read_text())
    mg = json.loads((RES / "marginal.json").read_text())
    rows: list[dict] = []
    ts = datetime.now(UTC).isoformat()

    def add(hid, v, mis, mho, note=""):
        for seg, verdict, m in (("llm_in_sample", v[0], mis), ("clean_holdout", v[1], mho)):
            rows.append({"ts": ts, "id": hid, "segment": seg, "verdict": verdict, "metrics": js(m), "data": DATA,
                         "note": NOTE + ("; " + note if note else "")})

    def std(hid, res, extra_is=None, note=""):
        s = res["stats"]
        mi = {"stats": _m(s["IS"]), "tier3a": res.get("tier3a"), **(extra_is or {})}
        mh = {"stats": _m(s.get("HO", {})), "same_sign": (s.get("HO", {}).get("mean") or 0) > 0}
        add(hid, res["verdict"], mi, mh, note)

    a = x4["H-IN1-01"]
    std("H-IN1-01", a, {"m1_book": _m(a["m1_book"]["IS"]), "gross_m1": _m(a["gross_m1"]["IS"]), "cost2x_m1": _m(a["cost2x_m1"]["IS"]),
                        "per_year": a["per_year_m1"], "payoff": a["payoff_m1"], "dsr": a["dsr_N_total"], "dsr_within": a["dsr_within"],
                        "units": "R per day (R = 0.4 ATR5), equal-weight across markets"},
        "HO = O1 1m (42 d) + six ETF 5m tiers (56 d)")
    b = x4["H-IN1-02"]
    pm = {t: {"IS": _m(v["stats"]["IS"]), "HO": _m(v["stats"]["HO"]), "tier3a": v["tier3a"]} for t, v in b["per_market"].items()}
    add("H-IN1-02", b["verdict"], {"per_market": pm, "m1_3a_passes": b["m1_3a_passes"], "binom_p": b["binom_p"]},
        {"per_market_HO": {t: v["HO"] for t, v in pm.items()}},
        "per-asset lead: NAS100 1m IS p 0.052 with QQQ 5m HO +0.19 R/day (p 0.064, 56 d); parent trials 12 cells x 10 markets")
    c = x4["H-IN1-03"]["neighbourhood"]
    add("H-IN1-03", x4["H-IN1-03"]["verdict"], {"positive": c["positive"], "cells": c["cells"], "cell_means": c["cell_means"],
                                                "avg": _m(c["avg"]["IS"])}, {"avg": _m(c["avg"]["HO"])})
    d = x4["H-IN1-04"]
    add("H-IN1-04", d["verdict"], {k: d[k] for k in ("obs_IS_mean", "null_mean", "null_p95", "p", "per_market_p")}, {})
    for f in ("F1", "F2"):
        e = x4["H-IN1-05"][f]
        add("H-IN1-05", e["verdict"], {"filter": f, **{k: e[k] for k in ("kept_n", "removed_n", "kept_mean", "removed_mean", "diff", "p_one")},
                                        "filtered_book": _m(e["filtered_book"]["IS"])},
            {"filter": f, "e5_filtered_HO": _m(e["e5_filtered_HO"])}, f"filter {f} ({'primary' if f == 'F1' else 'alternative'})")
    e = x4["H-IN1-06"]
    std("H-IN1-06", e, {"pool8": _m(e["pool8"]["IS"]), "gross_btceth": _m(e["gross_btceth"]["IS"]), "null_p": e["null_p"]},
        "gross +0.050 R/day (t 3.05) and both BTC / ETH beat their random-entry nulls (p <= 0.004), but costs take it all")
    for hid in ("H-IN1-07", "H-IN1-08", "H-IN1-09", "H-IN1-10"):
        r = x6[hid]
        std(hid, r, {"trade_level": r.get("trade_level"), "per_market": r.get("per_market"), "dsr": r.get("dsr_N_total"),
                     "per_year": r.get("per_year")}, "units: daily-ATR R per day (sum of exits), equal-weight across markets")
    h11 = x6["H-IN1-11"]
    add("H-IN1-11", h11["verdict"], {g: {"1h_minus_2d": h11[g]["1h_minus_2d"], "10h_minus_2d": h11[g]["10h_minus_2d"], "verdict": h11[g]["verdict"],
                                         "hold_curve_IS": h11[g]["hold_curve_IS"]} for g in ("crypto", "cfd")}, {},
        "supports on CFDs (1h / 10h >> 2-day); crypto is the opposite (2-day best)")
    h12 = x6["H-IN1-12"]
    add("H-IN1-12", h12["verdict"], {g: {"positive": h12[g]["positive"], "cells": h12[g]["cells"], "pass": h12[g]["pass"],
                                         "avg": _m(h12[g]["avg"]["IS"]), "cell_means": h12[g]["cell_means"]} for g in ("crypto", "cfd")},
        {g: _m(h12[g]["avg"]["HO"]) for g in ("crypto", "cfd")},
        "cell-average treats no-exit days as 0 within each cell's span (implementation fix after the first run, disclosed: the first "
        "run averaged only the cells with exits on each day and gave a CFD average p of 0.81)")
    h13 = x6["H-IN1-13"]
    add("H-IN1-13", h13["verdict"], {g: h13[g] for g in ("crypto", "cfd")}, {},
        "FLAWED NULL (disclosed): the random same-day entry keeps the trade's side, which is the day's realised breakout direction, so "
        "random entries before the breakout earn the run-up (null mean 0.23-0.38 R at 10h / 2d); recorded as computed, uninformative")
    a = x3["H-IN1-14"]
    std("H-IN1-14", a, {"cagr_excess": a["cagr_excess"], "max_dd": a["max_dd"], "exposure": a["exposure"], "qqq_bh": _m(a["qqq_bh"]["IS"]),
                        "qqq_timing": _m(a["qqq_timing"]["IS"]), "per_year": a["per_year"], "dsr": a["dsr_N_total"],
                        "turnover_cost_ann": a["turnover_cost_ann"]},
        "SURVIVORSHIP: members without scanner prices are missing (32 % in 2010, 5 % in 2020); EW covered members beat QQQE by "
        "1.7 %/yr (t 3.0): upward bias")
    b = x3["H-IN1-15"]
    std("H-IN1-15", b, {"sharpe_diff_IS": b["sharpe_diff_IS"], "vs_ew_members_filter": _m(b["vs_ew_members_filter"]["IS"])},
        "mean difference positive but the Sharpe difference vs QQQ timing is -0.03 (X3 vol ~29 %); survivorship flag")
    c = x3["H-IN1-16"]["neighbourhood"]
    add("H-IN1-16", x3["H-IN1-16"]["verdict"], {"positive": c["positive"], "cells": c["cells"], "avg": _m(c["avg"]["IS"])},
        {"avg": _m(c["avg"]["HO"])}, "deviation: F100 cells are compared with the F200 QQQ timing control; survivorship flag")
    add("H-IN1-17", ("inconclusive", "inconclusive"), x3["H-IN1-17"], {}, "descriptive (no verdict)")
    a = ot["H-IN1-18"]
    std("H-IN1-18", a, {k: _m(a[k]["IS"]) for k in ("gross", "maker", "eth", "pool8", "pool8_gross")}
        | {"per_year_gross": a["per_year_gross_btc"], "dsr": a["dsr_N_total"]}, "units: daily log return; costs 2 x (5.5 + 0.5) bp")
    n = ot["H-IN1-19"]["neighbourhood"]
    g = ot["H-IN1-19"]["gross_btc"]
    add("H-IN1-19", ot["H-IN1-19"]["verdict"], {"positive": n["positive"], "avg": _m(n["avg"]["IS"]), "cell_means": n["cell_means"],
                                                "gross_btc": {"positive": g["positive"], "avg": _m(g["avg"]["IS"])}},
        {"avg": _m(n["avg"]["HO"]), "gross_avg": _m(g["avg"]["HO"])},
        "a gross evening effect exists in-sample (7/10 windows, avg +2 bp/day, p 0.012) but is smaller than costs and negative in the holdout")
    for hid in ("H-IN1-20", "H-IN1-21"):
        a = ot[hid]
        std(hid, a, {"m1_book": _m(a["m1_book"]["IS"]), "gross_m1": _m(a["gross_m1"]["IS"]), "hi_tercile_info": a["hi_signal_tercile_IS_info"],
                     "dsr": a["dsr_N_total"]}, "units: ATR14 R per day")
    a = ot["H-IN1-22"]
    add("H-IN1-22", a["verdict"], {"rod_t30": _m(a["rod_t30"]["IS"]), "f60_t30": _m(a["f60_t30"]["IS"])},
        {"rod_t30": _m(a["rod_t30"]["HO"]), "f60_t30": _m(a["f60_t30"]["HO"])})
    a = ot["H-IN1-23"]
    std("H-IN1-23", a, {"rod": _m(a["rod"]["IS"]), "gross": _m(a["gross"]["IS"]), "c00_f30": _m(a["c00_btc_eth_f30"]["IS"]),
                        "c00_rod": _m(a["c00_btc_eth_rod"]["IS"])})
    n = ot["H-IN1-24"]["neighbourhood"]
    add("H-IN1-24", ot["H-IN1-24"]["verdict"], {"positive": n["positive"], "avg": _m(n["avg"]["IS"]), "cell_means": n["cell_means"]},
        {"avg": _m(n["avg"]["HO"])})
    a = ot["H-IN1-25"]
    std("H-IN1-25", a, {k: a[k] for k in ("max_dd", "worst_day", "worst_day_date", "worst_month", "corr_ivv", "share_short_vol", "share_long_vol")}
        | {"ivv": _m(a["ivv"]["IS"]), "sharpe_vs_ivv_IS": a["sharpe_vs_ivv_IS"], "since_2016": _m(a["since_2016"]), "dsr": a["dsr_N_total"],
           "per_year": a["per_year"]},
        "the 'lag-0' information row is a look-ahead (close-t signal applied to the close-t return) and is discarded; Sharpe equals IVV's "
        "(diff +0.06, p 0.41); corr 0.48 with IVV")
    n = ot["H-IN1-26"]["neighbourhood"]
    add("H-IN1-26", ot["H-IN1-26"]["verdict"], {"positive": n["positive"], "avg": _m(n["avg"]["IS"]), "cell_sharpes_IS": ot["H-IN1-26"]["cell_sharpes_IS"]},
        {"avg": _m(n["avg"]["HO"])})
    a = ot["H-IN1-27"]
    std("H-IN1-27", a, {"episodes": a["episodes"], "per_year": a["per_year"], "dsr": a["dsr_N_total"]},
        "3a book candidate (IS p 0.003, HO same sign); units: daily return of the vol-targeted two-leg book (10 %/yr per leg in episodes)")
    n = ot["H-IN1-28"]["neighbourhood"]
    add("H-IN1-28", ot["H-IN1-28"]["verdict"], {"positive": n["positive"], "avg": _m(n["avg"]["IS"]), "cell_means": n["cell_means"]},
        {"avg": _m(n["avg"]["HO"])})
    a = ot["H-IN1-29"]
    add("H-IN1-29", a["verdict"], {"rows": {k: v["IS"] for k, v in a["rows"].items()}, "verdicts_all_rows": a["verdicts_all_rows"]},
        {"rows": {k: v["HO"] for k, v in a["rows"].items()}}, "primary row = equity gated (11 IS events)")
    keep = {k: v for k, v in mg.items() if not k.startswith("_")}
    places = {k: bool(v.get("dSharpe", -1) > 0 and v.get("p_gain_le0", 1) < 0.15 and v.get("dSharpe_gated", -1) > 0) for k, v in keep.items()}
    is3a = {"mef": True}
    sup = any(places.get(k) and is3a.get(k, False) for k in keep)
    add("H-IN1-30", ("supports" if sup else "inconclusive", "inconclusive"),
        {"earns_place_registered": places,
         "per_stream": {k: {kk: v.get(kk) for kk in ("days", "corr_book", "corr_crypto", "corr_fut", "sharpe_book", "sharpe_B1", "dSharpe",
                                                    "p_gain_le0", "dSharpe_gated", "gate_on_share", "IS_dSharpe", "floored")} for k, v in keep.items()}},
        {k: v.get("HO_dSharpe") for k, v in keep.items()},
        "MEF earns a place (dSharpe +0.13, p 0.127; gated +0.11) and is a 3a candidate; VIX2 earns a place (+0.18, p 0.071) but its HO "
        "is negative so it is not a 3a candidate; HO book gains are negative for both (175 days); x6_cfd_net_h600 is a post-hoc lead "
        "(+0.39, p 0.065), not a verdict; 'floored' = disclosed post-hoc scale floor for intermittent streams")
    return rows


def main() -> None:
    rows = build_rows()
    out = BASE / "rows.jsonl"
    out.write_text("".join(json.dumps(r, default=float) + "\n" for r in rows), encoding="utf-8")
    print(len(rows), "rows ->", out)


if __name__ == "__main__":
    main()
