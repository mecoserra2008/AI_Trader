"""TRB: record verdicts (research/hypotheses_results.jsonl) from data/research/trb/eval/*.json (block TRB, registered 87ab719).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.trb_record [--dry]
"""

from __future__ import annotations

import argparse
import json
import math

from ai_trader.research import trb_run as TR
from ai_trader.research.hypotheses import record

REPORT = "research/reports/trb_2026-12-20.md"
SEGS = TR.SEGS


def _r(x, nd=4):
    if isinstance(x, float):
        return round(x, nd) if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _r(v, nd) for k, v in x.items()}
    if isinstance(x, list):
        return [_r(v, nd) for v in x[:12]]
    return x


def rows() -> list[tuple]:
    out = []
    v1 = TR.h1_verdict()
    for s in SEGS:
        m = {}
        for tf in TR.TFS:
            g = TR.load(f"h1_{tf}")["segments"][s]
            m[tf] = _r({k: g[k] for k in ("symbols", "pairs", "median_corr_trend", "median_corr_ret", "diff", "diff_ci90", "p_corr",
                                          "share_trend_below_ret", "enb_trend_gm", "enb_ret_gm", "enb_ratio_gm", "enb_ratio_ci90", "p_enb")})
            m[tf]["enb_windows"] = len(g["enb_windows"])
        m.update({k: v1[k] for k in ("registered_point_reading_ho", "ho_points_hold", "ho_tests_pass")})
        out.append(("H-TRB-1", s, v1[s], m, (f"TRB ({REPORT}); TRX C per-pair EW-of-10 trend streams vs pair returns, pairwise-complete "
                    "correlations (>= 180 / 60 common bars), stationary bootstrap (mean block 20 bars, 500 reps); ENB per quarter (4h) / "
                    "half-year (1d) on balanced panels, geometric-mean ratio vs 2"), "data/research/trb/eval/h1_4h.json, h1_1d.json"))
    h2 = TR.load("h2")
    for s in SEGS:
        m = {}
        for tf in TR.TFS:
            g = h2["tfs"][tf]["regressions"][s]
            m[tf] = _r({"days": h2["tfs"][tf]["days"][s], "alpha_pct_10vol_both": g["both"]["alpha_ann_pct_10vol"], "t_both": g["both"]["t"][0],
                        "p_both": g["both"]["p_gt"][0], "alpha_pct_10vol_btc": g["btc"]["alpha_ann_pct_10vol"], "t_btc": g["btc"]["t"][0],
                        "alpha_pct_10vol_basket": g["basket"]["alpha_ann_pct_10vol"], "t_basket": g["basket"]["t"][0],
                        "book_sharpe": g["book_sharpe_ann"], "basket_net_sharpe": g["basket_net_sharpe_ann"], "btc_sharpe": g["btc_sharpe_ann"],
                        "book_minus_basket_p": g["book_vs_basket"]["p_gt"],
                        "alpha_series_t": h2["tfs"][tf]["alpha_series"]["ew"][s]["t"]})
            if s == SEGS[0]:
                st = h2["std"][tf]
                m[tf].update(_r({"holm_p": st["holm_p"], "dsr": st["dsr"]["dsr"], "pbo": st["pbo"]["pbo"], "std": st["std"]}))
        out.append(("H-TRB-2", s, h2["verdict"][s], m, (f"TRB ({REPORT}); EW trend book (TRX positions, weight-change / exit costs) daily, OLS "
                    "on BTC and the EW long basket (NW lag 5); alpha series with IS betas; std (Holm over 2 TFs, DSR N 8, PBO over 4 constructions)"),
                    "data/research/trb/eval/h2.json"))
    h3 = TR.load("h3")
    for s in SEGS:
        m = {}
        for tf in TR.TFS:
            r = h3["tfs"][tf][s]
            m[tf] = _r({c: {"sharpe": r[c]["sharpe_ann"], **({"diff_vs_ew": r[c]["vs_ew"]["diff_ann"], "p_gt": r[c]["vs_ew"]["p_gt"],
                                                              "holm_p": r[c]["vs_ew"].get("holm_p")} if c != "ew" else {})} for c in TR.CONS})
        m["is_supporting"] = h3["verdict"]["is_supporting"]
        m["registered_sign_reading_ho"] = h3["verdict"]["registered_sign_reading_ho"]
        out.append(("H-TRB-3", s, h3["verdict"][s], m, (f"TRB ({REPORT}); IV / ERC (R_s = 0.5 R + 0.5 I) / HRP vs EW on the same per-pair trend "
                    "streams, daily re-estimated weights (90 d), bar-level Sharpe, paired stationary bootstrap (mean block 20 bars, 2,000), Holm over 6"),
                    "data/research/trb/eval/h3.json"))
    h4 = TR.load("h4")
    for s in SEGS:
        g = h4["main"]["segments"].get(s, {})
        m = _r({"window": [h4["main"]["start_day"], h4["main"]["end_day"]], "days": g.get("days"), "portfolio_sharpe": g.get("portfolio_sharpe_ann"),
                "single_sharpe": g.get("single_sharpe_ann"), "best_single_is": h4["main"]["best_single_is"],
                "diff_vs_best": g.get("vs_best", {}).get("diff_ann"), "p_gt": g.get("vs_best", {}).get("p_gt"),
                "p_lt": g.get("vs_best", {}).get("p_lt"), "volx": "not available", "dcx_paper": "descriptive only (3 trades)",
                "three_stream": {k: v.get("portfolio_sharpe_ann") for k, v in h4["three"]["segments"].items()},
                "corr": h4["corr_main_window"].get(s, {}).get("corr")})
        m["registered_sign_reading_ho"] = h4["verdict"]["registered_sign_reading_ho"]
        out.append(("H-TRB-4", s, h4["verdict"][s], m, (f"TRB ({REPORT}); daily inverse-vol (trailing 90 d) portfolio of T4, T1 (EW trend books), XSD "
                    "LV90 and the H-INTX-11 weekend continuation stream (built here, with costs) vs the best IS single stream (WK); window 2025-03-06 .. "
                    "2026-12-07; paired stationary bootstrap (mean block 20 d, 2,000)"), "data/research/trb/eval/h4.json"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    for hid, seg, v, m, note, data in rows():
        print(hid, seg, v)
        if not a.dry:
            record(hid, seg, v, m, note=note, data=data)
    if a.dry:
        print(json.dumps(rows()[2][3])[:400])


if __name__ == "__main__":
    main()
