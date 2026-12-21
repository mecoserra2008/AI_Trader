"""RELX-R2b report tables from data/research/relx_r2b/res/*.json and verdicts.json.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.relx_r2b_tables [--out research/reports/relx_r2b_tables_2026-12-21.md]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ai_trader.research import relx_r2b_data as B
from ai_trader.research.relx_r2b_record import TITLES, _f, load


def f(x, d=4):
    x = _f(x)
    if not np.isfinite(x):
        return "n/a"
    return f"{x:+.{d}f}" if (abs(x) >= 10 ** -d or x == 0) else f"{x:+.2e}"


def pf(x):
    x = _f(x)
    return "n/a" if not np.isfinite(x) else (f"{x:.3f}" if x >= 0.001 else f"{x:.1e}")


def tbl(head, rows) -> str:
    s = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
    return s + "".join("| " + " | ".join(str(x) for x in r) + " |\n" for r in rows)


def seg(c, s):
    d = c.get(s, {})
    return d if isinstance(d, dict) else {}


def verdict_tables(V) -> list[str]:
    out = []
    rows = []
    for n in range(23, 40):
        v = V[f"H-RELX-{n}"]
        cells = v.get("cells", [])
        c0 = cells[0] if cells else {}
        i, h = seg(c0, "IS"), seg(c0, "HO")
        eff = f"{c0.get('cell', '')}: IS {f(i.get('est'))} [{f(i.get('lo'))}, {f(i.get('hi'))}] / HO {f(h.get('est'))}" if c0 else ""
        rows.append([f"H-RELX-{n}", TITLES[n], v["IS"], v["HO"], v["overall"], eff])
    out.append("## Verdict table\n\n" + tbl(["id", "title", "IS", "HO", "overall", "first claim cell: estimate [95% CI]"], rows))
    rows = []
    for n in range(23, 40):
        for c in V[f"H-RELX-{n}"].get("cells", []):
            i, h = seg(c, "IS"), seg(c, "HO")
            rows.append([f"H-RELX-{n}", c["cell"], f(i.get("est")), pf(i.get("p")), pf(i.get("p_holm", i.get("p"))), pf(i.get("p_opp")),
                         f(h.get("est")), pf(h.get("p")), pf(h.get("p_opp"))])
    out.append("## All claim cells\n\np = claim-direction p (StepM-adjusted for H-RELX-28 / 29; intersections take the largest part p); Holm "
               "within the hypothesis.\n\n" + tbl(["id", "cell", "IS est", "IS p", "IS p Holm", "IS p opposite", "HO est", "HO p",
                                                    "HO p opposite"], rows))
    return out


def detail_tables() -> list[str]:
    o = {n: load(n) for n in range(23, 40)}
    out = []
    t = o[23]["tables"]
    rows = []
    for v, hs in (("bn", "Binance"), ("by", "Bybit")):
        for sg in ("IS", "HO"):
            c = t["curves"][v][sg]
            cols = [f"{f(b)} ({se:.4f})" for b, se in zip(c["b0"], c["se0"])]
            cols += [""] * (5 - len(cols))
            rows.append([hs, sg] + cols + [f(c["ratio"], 2), c["peak_h"], int(c["n"])])
    out.append("## H-RELX-23: flow decay b_0(h)\n\nSlope of z_(t,h) on S_t in the registered LP (S lags 1..5 and AR(5) controls), two-way SE in "
               "brackets. Binance columns h = 1, 5, 15, 60, 240 min; Bybit columns h = 5, 15, 60, 240 min.\n\n" +
               tbl(["venue", "seg", "h1", "h2", "h3", "h4", "h5", "R = b(60) / peak", "peak h", "n"], rows))
    rows = []
    for key, nm in (("dm_vs_ar5_binance", "Binance"), ("dm_vs_ar5_bybit", "Bybit")):
        for h, d in t[key].items():
            rows.append([nm, h] + [f"{f(d[s]['oos_r2_full'], 5)} / {f(d[s]['oos_r2_small'], 5)} (DM t {d[s]['dm_t']:+.2f})" for s in ("IS", "HO")])
    out.append("OOS R^2, full model (flow + AR5) / AR(5) only, 2-fold scheme:\n\n" + tbl(["venue", "h (min)", "IS", "HO"], rows))
    if "robust" in t:
        rows = [[k] + [f"{f(v[s]['b'])} ({f(v[s]['se'])})" for s in ("IS", "HO")] for k, v in t["robust"].items()]
        out.append("Descriptive robustness (added after the registered run; not a verdict input): slope of S_t without the AR controls.\n\n" +
                   tbl(["spec", "IS b (se)", "HO b (se)"], rows))
    rows = []
    for c in o[24]["cells"]:
        if c["cell"].startswith("concave"):
            for sg in ("IS", "HO"):
                d = c[sg]
                rows.append([c["cell"], sg, f(d["slope_lower_tail"]), f(d["slope_center"]), f(d["slope_upper_tail"]), f(d["est"]),
                             pf(d["p"]), pf(d["wald_p"]), f(d["slope_lin"])])
    out.append("## H-RELX-24: spline shape\n\nRestricted cubic spline in S_t, knots at the IS 5 / 35 / 65 / 95 % quantiles "
               f"({', '.join(f'{k:.3f}' for k in o[24]['tables']['knots'])}). Contrast C = mean tail slope - centre slope.\n\n" +
               tbl(["cell", "seg", "slope lower tail", "slope centre", "slope upper tail", "C", "p (C < 0)", "spline Wald p", "linear slope"], rows))
    rows = []
    for c in o[24]["cells"]:
        if c["cell"].startswith("reversal"):
            for sg in ("IS", "HO"):
                d = c[sg]
                rows.append([c["cell"], sg, f(d["b_lin_part"]), f(d["delta"]), f(d["est"]), pf(d["p_two"]), f(d["hansen"]["sup_wald"], 1),
                             pf(d["hansen"]["p"])])
    out.append(f"Threshold |S| > {o[24]['tables']['gamma'][4]:.2f} (IS 99.5 % of |S|):\n\n" +
               tbl(["cell", "seg", "b1 (inner)", "delta", "b_ext", "two-sided p", "Hansen sup-Wald", "Hansen p"], rows))
    rows = []
    for k, v in o[25]["tables"].items():
        for sg in ("IS", "HO"):
            j, d = v["jt"][sg], v["dm"][sg]
            rows.append([k, sg, f(d["oos_r2_full"] - d["oos_r2_small"], 6), f(d["dm_t"], 2)] +
                        [f"{f(j['tier_median_gain'][f'T{x}'], 6)} (n {j['tier_n'][f'T{x}']})" for x in (1, 2, 3)] + [f(j["z"], 2)])
    out.append("## H-RELX-25: cross-impact OOS R^2 gain (own + BTC + ETH flow vs own flow)\n\n" +
               tbl(["target", "seg", "pooled alt gain", "DM t", "T1 median", "T2 median", "T3 median", "JT z"], rows))
    rows = []
    for nm in ("1h", "4h"):
        for sg in ("IS", "HO"):
            r = o[26]["tables"][nm][sg]
            rows.append([nm, sg] + [f(r["mean_qlike"][k], 5) for k in ("har", "har_tfi", "har_vpin", "har_both")] +
                        [f(r["dm"]["har_both"]["t"], 2), ", ".join(r.get("mcs_included", []))])
    out.append("## H-RELX-26: mean QLIKE (lower = better)\n\n" + tbl(["target", "seg", "HAR", "+|TFI|", "+VPIN", "+both", "DM t (both)", "MCS 90 %"], rows))
    rows = []
    for sg in ("IS", "HO"):
        r = o[31]["tables"]["rv_1h"][sg]
        b = o[31]["tables"]["burst"][f"bybit_{sg}"]
        rows.append([sg, f(r["mean_qlike"]["har"], 5), f(r["mean_qlike"]["har_lam"], 5), f(r["dm"]["har_lam"]["t"], 2), f(r["coef"]["har_lam"][-1]),
                     f(b["slope_low_lambda"]), f(b["slope_high_lambda"]), f(b["b"][3]), f(b["se"][3]), b["n"]])
    out.append("## H-RELX-31: Kyle lambda\n\nRV cell (log-HAR + D_lambda) and burst-reversal interaction (Bybit z15 on S, H, S x H).\n\n" +
               tbl(["seg", "QLIKE HAR", "QLIKE + D_lambda", "DM t", "coef D_lambda", "burst slope low lambda", "burst slope high lambda",
                    "interaction", "SE", "bursts"], rows))
    rows = []
    for c in o[28]["cells"]:
        i, h = c["IS"], c["HO"]
        rows.append([c["cell"], i.get("n_a"), i.get("n_b"), f(i["est"]), f(i["est_cont"], 3), pf(i["p_stepm_mean"]), pf(i["p_stepm_cont"]),
                     h.get("n_a"), f(h["est"]), f(h["est_cont"], 3), pf(h["p"])])
    out.append("## H-RELX-28: flow-confirmed Donchian breakouts\n\nDifference in mean K-bar z-return and continuation rate, filtered minus "
               "comparator; StepM over 8 cells.\n\n" + tbl(["cell", "IS n F5", "IS n comparator", "IS d z", "IS d cont", "StepM p z",
                                                           "StepM p cont", "HO n F5", "HO d z", "HO d cont", "HO p"], rows))
    rows = []
    for c in o[29]["cells"]:
        i, h = c["IS"], c["HO"]
        rows.append([c["cell"], i.get("n"), f(i.get("mean_event_y")), f(i.get("mean_matched_control")), f(i["est"]), pf(i["p"]), h.get("n"),
                     f(h.get("mean_event_y")), f(h["est"]), pf(h["p"]), pf(h["p_opp"])])
    out.append("## H-RELX-29: flow / OI 30-day highs without a price breakout\n\ny = sign(x) x K-bar z-return.\n\n" +
               tbl(["cell", "IS events", "IS mean y", "IS matched ctl", "IS diff", "StepM p", "HO events", "HO mean y", "HO diff", "HO p",
                    "HO p opposite"], rows))
    ms = o[30]["tables"]["monthly"]
    out.append("## H-RELX-30: PC1 share of 5m flow across T1-T2 names (monthly windows)\n\n" +
               tbl(["month", "PC1 share", "names", "1 / N"], [[m["month"], f"{m['share']:.3f}", m["n_names"], f"{m['null_1_over_n']:.3f}"] for m in ms]))
    rows = []
    for h in ("5m", "15m"):
        for sg in ("IS", "HO"):
            r = o[30]["tables"][f"dm_{h}"][sg]
            rows.append([h, sg, f(r["oos_r2_flowpc"], 5), f(r["oos_r2_btc"], 5), f(r["dm"]["t"], 2), r["rows_eval"]])
    out.append(tbl(["h", "seg", "OOS R^2 flow PC1", "OOS R^2 BTC flow", "DM t", "eval rows"], rows))
    rows = []
    for c in o[32]["cells"]:
        tf = c["cell"].split("_")[1]
        tb = o[32]["tables"][tf]
        for sg in ("IS", "HO"):
            d, dm = c[sg], tb["dm"][sg]
            rows.append([tf, sg, f"{tb['gamma_hat']:.3f} (q {tb['gamma_hat_q']})", f(d["b1"]), f(d["se_b1"]), f(d["b2"]), f(d["se_b2"]),
                         f(d["ar1_linear"]), f(d["share_confirmed"], 3), f(d["hansen"]["sup_wald"], 1), pf(d["hansen"]["p"]),
                         f(dm["vs_ar1"]["t"], 2), f(dm["vs_tvar_rv"]["t"], 2)])
    out.append("## H-RELX-32: flow-switched TAR(1)\n\nb1 = slope when q <= gamma (unconfirmed), b2 = slope when q > gamma (flow-confirmed).\n\n" +
               tbl(["TF", "seg", "gamma_hat", "b1", "SE", "b2", "SE", "linear AR(1)", "share q > gamma", "Hansen sup-Wald", "Hansen p",
                    "DM t vs AR(1)", "DM t vs RV-TVAR"], rows))
    for n, nm in ((27, "absorption"), (33, "flush interaction (z x 1{dlogOI bottom 5 %})"), (34, "top-trader minus account L/S z"),
                  (35, "taker-ratio extremes")):
        rows = []
        for c in o[n]["cells"]:
            for sg in ("IS", "HO"):
                d = c[sg]
                extra = ""
                if n == 33:
                    extra = (f"slope base {f(d['slope_base'])}, flush {f(d['slope_flush'])}, n flush {d['n_flush']}; |z| > 1 subsample "
                             f"interaction {f(d['big_move_interaction'])} ({f(d['big_move_se'])})")
                if n == 34:
                    fm = d.get("fm", {})
                    extra = f"FM b {f(fm.get('b'))} (t {f(fm.get('t'), 2)}); QR b_D {d.get('qr_b_D')}; 2025+ PIT {d.get('pit2025')}"
                if n == 27:
                    extra = (f"buy-abs {d.get('n_buy_abs')} / sell-abs {d.get('n_sell_abs')}; declustered {f(d.get('declustered_mean'))} "
                             f"(n {d.get('declustered_n')}); matched diff {f(d.get('matched_diff_mean'))}")
                rows.append([c["cell"], sg, f(d["est"]), f(d.get("lo")), f(d.get("hi")), pf(d.get("p")), d.get("n"), extra])
        out.append(f"## H-RELX-{n}: {nm}\n\n" + tbl(["cell", "seg", "estimate", "lo", "hi", "p", "n", "notes"], rows))
    rows = []
    for c in o[36]["cells"]:
        for sg in ("IS", "HO"):
            d = c[sg]
            rows.append([c["cell"], sg + (" (seen)" if sg == "IS" else ""), f(d["est"]), f(d["lo"]), f(d["hi"]), f(d["z"], 2), pf(d["p"]), d["days"]])
    out.append("## H-RELX-36: within-sector reversal (T1-T4)\n\n" + tbl(["cell", "seg", "mean", "lo", "hi", "NW t", "p (< 0)", "days"], rows))
    rows = []
    for c in o[37]["cells"]:
        d = c["HO"]
        rows.append([c["cell"], f(d["est"]), f(d["lo"]), f(d["hi"]), pf(d["p"]), d["n"], d["days"], f(d["mde_day_clustered"], 3), f(d["mde_iid"], 3)])
    out.append("## H-RELX-37: cross-venue divergence (HO only)\n\ny = sign(TFI_Binance) x Bybit z.\n\n" +
               tbl(["cell", "mean", "lo", "hi", "p", "events", "days", "MDE (day-clustered)", "MDE (iid)"], rows) +
               f"\nCoverage: {o[37]['tables']['coverage']}\n")
    rows = []
    for sg in ("IS", "HO"):
        tb = o[38]["tables"][sg]
        rows.append([sg, f(tb["oos_r2"]["lstm"], 5), f(tb["oos_r2"]["ridge"], 5), f(tb["oos_r2"]["lp"], 5), f(tb["dm_vs_ridge"]["t"], 2),
                     f(tb["dm_vs_lp"]["t"], 2), tb["train"]["epochs"], tb["params"], tb["n_train"], tb["n_test"]])
    out.append("## H-RELX-38: LSTM vs ridge vs LP (subset S38, Bybit z_5)\n\n" +
               tbl(["seg", "OOS R^2 LSTM", "ridge", "LP", "DM t vs ridge", "DM t vs LP", "epochs", "params", "train", "test"], rows) +
               f"\nS38 = {', '.join(o[38]['tables']['symbols'])}\n")
    if o[39]:
        rows = []
        for sg in ("IS", "HO"):
            tb = o[39]["tables"][sg]
            for t_, m_ in tb["mse"].items():
                rows.append([sg, t_] + [f(m_.get(k), 5) for k in ("ridge", "har", "dlinear", "patchtst")] +
                            [f(tb["dm"][f"dlinear_{t_}"]["t"], 2), f(tb["dm"][f"patchtst_{t_}"]["t"], 2), str(tb["mcs"].get(t_))])
        out.append("## H-RELX-39: hourly sequence challengers\n\nTest MSE; DM t vs ridge (z targets) or log-HAR (ln RV targets).\n\n" +
                   tbl(["seg", "target", "ridge", "log-HAR", "DLinear", "PatchTST", "DM t DLinear", "DM t PatchTST", "MCS 90 %"], rows))
    return out


def batch_table(V) -> str:
    bt = sorted(V["_batch"], key=lambda r: r["p"])
    nby = sum(r["p_by"] < 0.05 for r in bt)
    nho = sum(r["p_holm"] < 0.05 for r in bt)
    return (f"## Batch-wide multiplicity (descriptive)\n\n{len(bt)} IS claim cells (H-RELX-36 / 37 excluded: HO-only verdicts). "
            f"Benjamini-Yekutieli q < 0.05: {nby}; Holm p < 0.05: {nho}. p = claim-direction p, so contradictions do not appear as survivors.\n\n" +
            tbl(["id", "cell", "p (IS)", "BY", "Holm"], [[r["id"], r["cell"], pf(r["p"]), pf(r["p_by"]), pf(r["p_holm"])] for r in bt[:12]]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="research/reports/relx_r2b_tables_2026-12-21.md")
    a = ap.parse_args()
    V = json.loads((B.OUT / "verdicts.json").read_text(encoding="utf-8"))
    txt = "# RELX-R2b tables (2026-12-21)\n\nGenerated by `relx_r2b_tables` from data/research/relx_r2b/res. Report: relx_r2b_2026-12-21.md.\n\n"
    txt += "\n".join(verdict_tables(V) + detail_tables() + [batch_table(V)])
    Path(a.out).write_text(txt, encoding="utf-8")
    print(a.out, len(txt))


if __name__ == "__main__":
    main()
