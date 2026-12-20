"""JUMPX report: research/reports/jumpx_2026-12-20.md (+ CSV tables in research/reports/jumpx_tables/).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.jumpx_report
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from ai_trader.research import jumpx_data as J

ROOT = J.ROOT
EV = J.OUT / "eval"
REP = ROOT / "research" / "reports" / "jumpx_2026-12-20.md"
TAB = ROOT / "research" / "reports" / "jumpx_tables"
SEG = {"llm_in_sample": "IS", "clean_holdout": "HO"}


def L(name: str) -> dict:
    p = EV / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def f(x, d=2, pct=False) -> str:
    if x is None:
        return "-"
    try:
        if x != x:
            return "-"
    except TypeError:
        return str(x)
    return f"{x * 100:.{d}f}" if pct else f"{x:.{d}f}"


def p_(x) -> str:
    if x is None or x != x:
        return "-"
    return f"{x:.3f}" if x >= 0.001 else f"{x:.1e}"


def md_table(head: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def counts_table(desc: dict) -> str:
    rows = []
    for w in ("WKND", "WKDY"):
        for up in (True, False):
            r = [w, "UP" if up else "not"]
            for seg in SEG:
                for b in ("B1", "B2", "B3", "B4", "B5"):
                    c = next((c for c in desc["cells"] if c["segment"] == seg and c["window"] == w and c["btc_up"] == up and c["band"] == b), None)
                    r.append(c["n"] if c else 0)
            rows.append(r)
    head = ["window", "BTC_UP", *[f"{SEG[s]} {b}" for s in SEG for b in ("B1", "B2", "B3", "B4", "B5")]]
    return md_table(head, rows)


def user_case(desc: dict) -> str:
    out = []
    for seg in SEG:
        c = next(c for c in desc["cells"] if c["segment"] == seg and c["window"] == "WKND" and c["btc_up"] and c["band"] == "B2")
        out.append(f"**{SEG[seg]}** ({seg}): {c['n']} events, {c['weeks']} weeks, {c['symbols']} tokens.\n")
        rows = []
        for h, lab in (("1", "1 h"), ("4", "4 h"), ("12", "12 h"), ("24", "24 h"), ("sun", "to Sun 20:00 ET")):
            if f"mfe_{h}_pct" not in c:
                continue
            m, a, ms, r = c[f"mfe_{h}_pct"], c[f"mae_{h}_pct"], c[f"mfe_{h}_sig"], c[f"r_{h}"]
            rows.append([lab, f(m["q25"], 1), f(m["q50"], 1), f(m["q75"], 1), f(m["q90"], 1), f(ms["q50"], 1), f(ms["q90"], 1),
                         f(a["q50"], 1), f(a["q10"], 1), f(r["median_pct"], 2), f(r["p_pos"], 2)])
        out.append(md_table(["horizon", "MFE q25 %", "MFE q50 %", "MFE q75 %", "MFE q90 %", "MFE q50 sigma", "MFE q90 sigma",
                             "MAE q50 %", "MAE q10 %", "R median %", "P(R>0)"], rows))
        fp = [[f"+-{k} %", f(c[f"fp_{k}"]["p_up"], 3), f(c[f"fp_{k}"]["se"], 3), f(c[f"fp_{k}"]["z_vs_half"], 2), c[f"fp_{k}"]["n_res"],
               c[f"fp_{k}"]["n_unres"], f(c.get(f"fpsun_{k}", {}).get("p_up"), 3)] for k in (3, 5, 10)]
        out.append("\nFirst passage (driftless benchmark 0.5; week-clustered SE):\n")
        out.append(md_table(["barrier", "P(up first) 24 h", "SE", "z vs 0.5", "resolved", "unresolved 24 h", "P(up first) to Sun"], fp))
        g = c.get("gb", {})
        out.append(f"\nGive-back GB = 1 - R_sun / MFE_sun: median {f(g.get('median'))} (IQR {f(g.get('q25'))} .. {f(g.get('q75'))}); "
                   f"share with GB > 1 (below entry by Sunday close) {f(g.get('p_gb_gt_1'), 2)}; n {g.get('n')}.\n")
    tiers = desc.get("user_case_by_tier", [])
    if tiers:
        rows = [[SEG[t["segment"]], t["tier_group"], t["n"], f(t["mfe_24_pct"]["q50"], 1), f(t["mfe_24_pct"]["q90"], 1),
                 f(t["mae_24_pct"]["q50"], 1), f(t["fp_5"]["p_up"], 3), f(t["r_24"]["median_pct"], 2), f(t.get("gb", {}).get("median"))]
                for t in tiers]
        out.append("\nUser's case by liquidity tier (descriptive cut):\n")
        out.append(md_table(["seg", "tier", "n", "MFE24 q50 %", "MFE24 q90 %", "MAE24 q50 %", "FP_5 up", "R24 median %", "GB median"], rows))
    return "\n".join(out)


def big_tables(desc: dict) -> tuple[str, str, str]:
    A, B, C = [], [], []
    csv = []
    for c in desc["cells"]:
        key = [SEG[c["segment"]], c["window"], "UP" if c["btc_up"] else "not", c["band"], c["n"]]
        g = lambda k, q: c.get(k, {}).get(q)
        A.append(key + [f(g("mfe_1_pct", "q50"), 1), f(g("mfe_4_pct", "q50"), 1), f(g("mfe_12_pct", "q50"), 1), f(g("mfe_24_pct", "q50"), 1),
                        f(g("mfe_24_pct", "q75"), 1), f(g("mfe_24_pct", "q90"), 1), f(g("mfe_sun_pct", "q50"), 1), f(g("mfe_sun_pct", "q90"), 1),
                        f(g("mae_24_pct", "q50"), 1), f(g("mae_24_pct", "q10"), 1)])
        B.append(key + [f(g("mfe_1_sig", "q50"), 2), f(g("mfe_4_sig", "q50"), 2), f(g("mfe_12_sig", "q50"), 2), f(g("mfe_24_sig", "q50"), 2),
                        f(g("mfe_24_sig", "q90"), 2), f(g("mfe_sun_sig", "q50"), 2), f(g("mfe_sun_sig", "q90"), 2), f(g("mae_24_sig", "q50"), 2),
                        f(g("mae_24_sig", "q10"), 2)])
        C.append(key + [f(c["fp_3"]["p_up"], 3), f(c["fp_5"]["p_up"], 3), f(c["fp_5"]["se"], 3), f(c["fp_10"]["p_up"], 3),
                        c["fp_10"]["n_unres"], f(c["r_24"]["median_pct"], 2), f(c["r_24"]["p_pos"], 2), f(c.get("gb", {}).get("median"))])
        row = {"segment": c["segment"], "window": c["window"], "btc_up": c["btc_up"], "band": c["band"], "n": c["n"], "weeks": c["weeks"]}
        for k, v in c.items():
            if isinstance(v, dict):
                for kk, vv in v.items():
                    if isinstance(vv, (int, float)) or vv is None:
                        row[f"{k}.{kk}"] = vv
        csv.append(row)
    TAB.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(csv, infer_schema_length=None).write_csv(TAB / "cells.csv")
    k = ["seg", "window", "BTC", "band", "n"]
    ta = md_table(k + ["MFE1h q50", "MFE4h q50", "MFE12h q50", "MFE24h q50", "MFE24h q75", "MFE24h q90", "MFEsun q50", "MFEsun q90",
                       "MAE24h q50", "MAE24h q10"], A)
    tb = md_table(k + ["1h q50", "4h q50", "12h q50", "24h q50", "24h q90", "sun q50", "sun q90", "MAE24h q50", "MAE24h q10"], B)
    tc = md_table(k + ["FP3 up", "FP5 up", "FP5 SE", "FP10 up", "FP10 unres", "R24 med %", "P(R24>0)", "GB med"], C)
    return ta, tb, tc


def verdict_rows() -> list[list]:
    rows = []
    for h in ("h1", "h2", "h3", "h4", "h5", "h6", "h7"):
        d = L(h)
        v = d.get("verdict", {})
        rows.append([f"H-JUMPX-{h[1:]}", v.get("llm_in_sample", "-"), v.get("clean_holdout", "-")])
    s2 = L("s2")
    for k in ("S1", "S2"):
        v = s2.get(k, {}).get("verdict", {})
        rows.append([f"H-JUMPX-{k}", v.get("llm_in_sample", "not run (gate)"), v.get("clean_holdout", "not run (gate)")])
    return rows


SQ = ["AB", "AC", "BC", "ABC"]


def hyp_sections() -> str:
    h1, h2, h3, h4, h5, h6, h7, lq, s2 = (L(x) for x in ("h1", "h2", "h3", "h4", "h5", "h6", "h7", "liq", "s2"))
    desc = L("desc")
    cov = desc.get("coverage", {})
    o = ["## Stage 1: hypotheses", ""]
    rows = []
    for seg in SEG:
        t = h1["tests"][seg]
        for k in ("FP_3", "FP_5", "FP_10", "R_24h"):
            v = t[k]
            rows.append([SEG[seg], k, f(v["mean"], 3), v["n"], v["G"], f(v["z"], 2), p_(v["p_gt"]), p_(v["holm_gt"]), p_(v["holm_lt"])])
    ti, th = h1["tests"]["llm_in_sample"], h1["tests"]["clean_holdout"]
    o += ["### H-JUMPX-1: WKND, BTC_UP, B2 continuation vs a driftless walk", "",
          "Statistic = share hitting +k before -k (FP) or share with R_24h > 0 (sign test); null 0.5; week-clustered.", "",
          md_table(["seg", "test", "share", "n", "weeks", "z", "p (up)", "Holm p up", "Holm p down"], rows), "",
          f"IS: none of the 4 passes upward; only R_24h is significant, and it points down (median R_24h {f(100 * ti['R_24h']['median'], 2)} %, "
          f"Holm p down {p_(ti['R_24h']['holm_lt'])}). HO: FP_3 / FP_5 point up (FP_5 {f(th['FP_5']['mean'], 3)}, raw p {p_(th['FP_5']['p_gt'])}, "
          f"Holm {p_(th['FP_5']['holm_gt'])}), FP_10 flat, R_24h down (Holm {p_(th['R_24h']['holm_lt'])}). Verdict "
          f"{h1['verdict']['llm_in_sample']} / {h1['verdict']['clean_holdout']}; registered 'same way in >= 3 of 4' holdout reading: "
          f"{h1['registered_holdout_same_way']}. Counting ambiguous bars against the long changes FP by < 0.005.", ""]
    for name, d, var, lab in (("H-JUMPX-2: BTC / ETH rally raises continuation (WKND B2-B3)", h2, "btc_upi", "BTC_UP"),
                              ("H-JUMPX-5: weekend jumps continue more than weekday jumps (B2-B3)", h5, "wknd", "WKND")):
        rows = []
        for seg in SEG:
            t = d["tests"][seg]
            lo, ol, r = t["logit_fp5"]["coef"][var], t["ols_r24_pct"]["coef"][var], t["raw"]
            rows.append([SEG[seg], t["logit_fp5"]["n"], f(lo["b"], 3), f(lo["z"], 2), p_(lo["p_gt"]), f(ol["b"], 2), f(ol["z"], 2), p_(ol["p_gt"]),
                         f(r["fp5_on"], 3), f(r["fp5_off"], 3), f(100 * r["r24_med_on"], 2), f(100 * r["r24_med_off"], 2)])
        o += [f"### {name}", "", md_table(["seg", "n", f"logit {lab} b", "z", "p (>0)", f"OLS R24 % {lab} b", "z", "p (>0)",
                                           f"FP5 {lab}", "FP5 other", f"R24 med % {lab}", "R24 med % other"], rows), "",
              f"Verdict {d['verdict']['llm_in_sample']} / {d['verdict']['clean_holdout']}.", ""]
    o += ["### H-JUMPX-3: squeeze signature (A = funding < 0 or 90d pct < 0.2, B = d log OI since open < 0, C = signed flow > 0)", ""]
    rows = []
    for seg in SEG:
        t = h3["tests"][seg]
        if "error" in t:
            rows.append([SEG[seg], t.get("n"), "error", "", "", "", "", "", ""])
            continue
        j = t["joint_interaction"]
        c = t["cells"].get("A1B1C1", {})
        rows.append([SEG[seg], t["n"], t["G"], *[f"{f(t['coef'][k]['b'], 2)} (Holm {p_(t['holm_int'][k])})" for k in SQ],
                     f"{f(j['b'], 3)} (p {p_(j['p2'])})", f"{f(c.get('p_up'), 3)} (n {c.get('n')})"])
    o += [md_table(["seg", "n", "weeks", "AB", "AC", "BC", "ABC", "joint interaction", "P(FP5 up) in A&B&C"], rows), "",
          f"Flow-sampled WKND B2-B4 events only. Verdict {h3['verdict']['llm_in_sample']} / {h3['verdict']['clean_holdout']}: no interaction "
          "survives Holm in either segment; the joint term is negative in both but not significant.", ""]
    rows = []
    for seg in SEG:
        t = h4["tests"][seg]
        if "error" in t:
            continue
        rows.append([SEG[seg], t["n"], t["weeks"], f(t["tau0.5"]["b"], 3), f(t["tau0.5"]["se_boot"], 3), p_(t["tau0.5"]["p_gt"]), p_(t["tau0.5"]["p_lt"]),
                     f(t["tau0.9"]["b"], 3), f(t["tau0.9"]["se_boot"], 3), p_(t["tau0.9"]["p_gt"]), p_(t["tau0.9"]["p_lt"])])
    o += ["### H-JUMPX-4: thin books and the overshoot (MFE_24h / sigma; thinness = log(median 1h turnover / depth +-1 %))", "",
          md_table(["seg", "n", "weeks", "tau .5 b", "SE", "p (>0)", "p (<0)", "tau .9 b", "SE", "p (>0)", "p (<0)"], rows), "",
          f"The coefficient is NEGATIVE: thinner books (relative to turnover) go with SMALLER sigma-scaled overshoots (IS tau 0.9 Holm p "
          f"{p_(h4['tests']['llm_in_sample']['holm_lt'][1])}; HO tau 0.5 p {p_(h4['tests']['clean_holdout']['tau0.5']['p_lt'])}). It is not "
          f"significant at both tau in either segment, so the coded reading (both tau) gives {h4['verdict']['llm_in_sample']} / "
          f"{h4['verdict']['clean_holdout']}; a one-tau reading of 'contradicts iff negative with p < 0.05' would give contradicts IS. "
          "Thin books already carry a high sigma, which the scaling absorbs.", ""]
    i, h = h6["is_fp5"], h6["ho_fp5"]
    o += ["### H-JUMPX-6: calibrated continuation probabilities from the registered factors", "",
          md_table(["seg", "n", "Brier model", "Brier base", "skill", "DM z", "logloss model", "logloss base"],
                   [["IS (purged week CV)", i["n"], f(i["brier_model"], 4), f(i["brier_base"], 4), f(100 * i["skill"], 2) + " %", f(i["dm"]["z"], 2),
                     f(i["logloss_model"], 4), f(i["logloss_base"], 4)],
                    ["HO (all-IS fit)", h["n"], f(h["brier_model"], 4), f(h["brier_base"], 4), f(100 * h["skill"], 2) + " %", f(h["dm"]["z"], 2),
                     f(h["logloss_model"], 4), f(h["logloss_base"], 4)]]), "",
          "Reliability (OOS deciles, predicted -> realised): IS " + ", ".join(f"{f(r['p_mean'], 2)}->{f(r['y_mean'], 2)}" for r in h6["reliability_is"])
          + "; HO " + ", ".join(f"{f(r['p_mean'], 2)}->{f(r['y_mean'], 2)}" for r in h6["reliability_ho"]) + ". The OOS curve slopes the wrong way. "
          "An in-sample fit is calibrated (skill +0.5 %) and coefficients keep their signs across folds (BTC 4h -, ETH 4h +), so the "
          "structure is clustered in time and does not carry over from one block of weeks to the next (bug check: none found).", ""]
    rows = []
    for k, v in h6["qr"].items():
        rows.append([k, f(v["is"]["loss_model"], 5), f(v["is"]["loss_uncond"], 5), f(v["is"]["loss_cell"], 5), f(v["is"]["dm_vs_uncond"]["z"], 2),
                     f(v["ho"]["loss_model"], 5), f(v["ho"]["loss_uncond"], 5), f(v["ho"]["loss_cell"], 5), f(v["ho"]["dm_vs_uncond"]["z"], 2)])
    o += [md_table(["target / tau", "IS pinball model", "IS uncond", "IS band x window", "IS DM z", "HO model", "HO uncond", "HO cell", "HO DM z"], rows), "",
          "The overshoot-size quantile models beat unconditional quantiles in both segments (mostly volatility scaling). The "
          f"direction-probability model fails. Verdict {h6['verdict']['llm_in_sample']} / {h6['verdict']['clean_holdout']} (IS Brier skill < 0, "
          f"DM p {p_(i['dm']['p_lt'])}; HO skill < 0, p {p_(h['dm']['p_lt'])}).", ""]
    rows = []
    for seg in SEG:
        t = h7["tests"][seg]
        b = t["btc_up"]
        rows.append([SEG[seg], t["n"], t["weeks"], f(t["median"], 3), f"{f(t['ci95'][0], 3)} .. {f(t['ci95'][1], 3)}", f(b["median_up"], 3),
                     f(b["median_not"], 3), f(b["diff"], 3), f"{f(b['ci95'][0], 3)} .. {f(b['ci95'][1], 3)}", p_(b["p_lt_boot"]),
                     ", ".join(f"{k} {f(v, 2)}" for k, v in t["by_band"].items())])
    o += ["### H-JUMPX-7: give-back after weekend jumps (WKND B2-B5)", "",
          md_table(["seg", "n", "weeks", "median GB", "95 % CI", "GB BTC_UP", "GB other", "diff", "diff CI", "p (diff < 0)", "by band"], rows), "",
          "Median give-back is about 1.47 in both segments, so by Sunday 20:00 ET the typical position opened after the trigger is BELOW "
          "entry (GB > 1), far outside [0.30, 0.55]. ALTWK's 55-61 % retention was measured from the window start, before the spike. "
          "Measured from an entry after a +8..20 % day, most of the move has already happened. "
          f"Verdict {h7['verdict']['llm_in_sample']} / {h7['verdict']['clean_holdout']}. "
          "BTC_UP part: more give-back IS (+0.20, n.s.), less give-back HO (-0.31, p 0.015), so there is no stable effect.", ""]
    o += ["## Stage 2", "", f"- H-JUMPX-S1: not run (gate). {s2.get('S1', {}).get('gate', '')}",
          f"- H-JUMPX-S2: not run (gate). {s2.get('S2', {}).get('gate', '')}", ""]
    if lq:
        sp = lq.get("split_by_short_share", {})
        o += ["## Liquidations (collector, 2026-11-09 .., descriptive only)", "",
              f"{lq['n_with_collector_symbol']} of {lq['n_events_since_11_09']} events since 2026-11-09 are on collector symbols "
              f"({lq['symbols_in_collector']} tokens). {f(100 * lq['share_any_short_liq_in_jump'], 0)} % had a short liquidation during the jump. "
              f"Events with short-liquidation share above the median ({f(sp.get('median_share'), 2)}): P(FP5 up) {f(sp.get('hi', {}).get('fp5'), 3)}, "
              f"R24 median {f(sp.get('hi', {}).get('r24_med_pct'), 2)} % (n {sp.get('hi', {}).get('n')}); at or below it: {f(sp.get('lo', {}).get('fp5'), 3)}, "
              f"{f(sp.get('lo', {}).get('r24_med_pct'), 2)} % (n {sp.get('lo', {}).get('n')}). Five weekends; no test.", ""]
    w = cov.get("wknd_b2b4", {})
    rows = [[c, f(100 * cov["all"].get(c, 0), 1), *[f(100 * w.get(sg, {}).get(c, 0), 1) for sg in SEG]] for c in cov.get("all", {})]
    o += ["## Data coverage", "", md_table(["factor", "% of all events", "% WKND B2-B4 IS", "% WKND B2-B4 HO"], rows), "",
          "Sources and PIT rules: research/hypotheses.yaml (JUMPX operational clarifications). Seeded cost-cap samples: trade archives for "
          "1,500 IS / 1,000 HO WKND B2-B4 symbol-days (4,722 events, 25.1 GB transferred); ob200 for 500 / 500 of those days (1,915 events, "
          "31.4 GB; book state at the trigger a median 0.07 s old). Raw archives were deleted after extraction: raw disk peak 0.53 GB "
          "(cap 5 GB); data/research/jumpx is 132 MB. 15-min OI covers 123,867 of 123,884 events. CoinGecko market caps are point-in-time for "
          f"{f(100 * cov.get('mcap_pit_share', 0), 0)} % of events and backfilled otherwise; FDV overhang is a static snapshot.", ""]
    o += ["## Limitations", "",
          "- 76 % of events are tier-5 / innovation-zone tokens, where spreads and depth make any trade expensive. The tier cut of the user's "
          "case is shown above.",
          "- Universe = Bybit listings incl. delisted (no Bybit-side survivorship). Token age is the perp's age, not the token's.",
          "- Book depth comes from the top 200 levels of the archive; thinness is relative to the token's own turnover.",
          "- The 2026-12-18..20 weekend is not in the sample (outcomes not observable at run time).",
          "- Events overlap: one token can produce B1..B5 events on the same day and many tokens jump together; all tests cluster by week.",
          "- H-JUMPX-6's QR uses convolution-smoothed QR (IRLS did not converge at n ~ 100k); pinball loss is evaluated on the ordinary loss.",
          ""]
    o += ["## Mistakes logged (diary)", "",
          "- A 16-thread HEAD probe got public.bybit.com throttled. The probe read 403 as missing; downloads treat 403 as a throttle.",
          "- A diary entry quoted OI coverage from the preliminary merge (34 % instead of ~100 %); corrected in a new entry.", ""]
    return "\n".join(o)


def write(extra: str = "") -> Path:
    desc = L("desc")
    ta, tb, tc = big_tables(desc)
    body = [
        "# JUMPX: overshoot and continuation of alt jumps (+8..20 % on the day) into and over the weekend",
        "",
        "Registered 2026-12-20 (draft 5102705, registration 9d92f03, before any outcome statistic). Code: "
        "src/ai_trader/research/jumpx_{data,feat,stats,eval,report,record}.py, crates/at-part/src/depth.rs (part-depth), "
        "tests/test_jumpx.py. Data: data/research/jumpx/. Segments: llm_in_sample (IS) < 2026-07-01 <= clean_holdout (HO).",
        "",
        "## Verdicts",
        "",
        md_table(["hypothesis", "llm_in_sample", "clean_holdout"], verdict_rows()),
        "",
        extra,
        "## Events",
        "",
        "Event = first 5m close of the UTC day whose return vs the 00:00 UTC open crosses a band's lower bound (kept iff still "
        "inside the band); entry P0 = open of the next 5m bar. WKND = trigger Fri 12:00 .. Sun 18:00 UTC; BTC_UP = BTC and ETH "
        "both > +1 % over the prior 24 h. Universe = every Bybit USDT perp incl. delisted (DCX PIT tiers), 2024-12-08 .. "
        "2026-12-17. Counts (events with complete outcomes):",
        "",
        counts_table(desc),
        "",
        "## The user's case: WKND, BTC_UP, band B2 (+10..12 % on the day)",
        "",
        "MFE = best price reached after entry (the overshoot), MAE = worst; % = 100 (e^x - 1) of log moves from P0; sigma = "
        "token's trailing 7-day 1h sigma.",
        "",
        user_case(desc),
        "",
        "## Overshoot distribution, all cells (%, quantiles across events)",
        "",
        ta,
        "",
        "## Overshoot in sigma units (MFE / trailing 7-day 1h sigma)",
        "",
        tb,
        "",
        "## First passage, 24 h return and give-back",
        "",
        "FP_k = share of resolved events hitting +k % before -k % (log barriers, 24 h); benchmark 0.5. GB median > 1 means the "
        "typical event is below its entry by Sunday 20:00 ET.",
        "",
        tc,
        "",
        "Full per-cell statistics (all quantiles, SEs): research/reports/jumpx_tables/cells.csv.",
        "",
        hyp_sections(),
    ]
    REP.write_text("\n".join(body), encoding="utf-8")
    return REP


if __name__ == "__main__":
    print(write())
