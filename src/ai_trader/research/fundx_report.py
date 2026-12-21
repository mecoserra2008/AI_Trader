"""FUNDX verdicts (recorded in protocol order), figures and summary numbers.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.fundx_report record-signals-is
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.fundx_report record-signals-ho
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.fundx_report record-macro
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.fundx_report record-port
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.fundx_report figures

Each record-* command appends to research/hypotheses_results.jsonl once (rows are never edited). In-sample verdicts are
recorded before the holdout statistics are read (protocol 3b).
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np

from ai_trader.research.fundx_data import OUT, ROOT
from ai_trader.research.fundx_signals import F1, F2, HID, deflated_sharpe, nw_t

DATA = "data/research/fundx/"
FIG = ROOT / "research" / "figures" / "fundx"


NOTE_PREFIX = ""   # set by the "corrected" commands: rows recorded after the duplicate-row fix supersede earlier ones


def _rec(hid: str, seg: str, verdict: str, metrics: dict, note: str, data: str) -> None:
    from ai_trader.research.hypotheses import record
    record(hid, seg, verdict, json.loads(json.dumps(metrics, default=float)), note=NOTE_PREFIX + note, data=data)


def _sig_metrics(v: dict, seg: str) -> dict:
    a = v["ar_r21"][seg]
    return {"ic": a["ic"], "t_ic": a["t_ic"], "p_ic": a["p_ic"], "months": a["months"], "fm": a["fm"], "t_fm": a["t_fm"],
            "d10_d1": a["spread"], "t_d10_d1": a["t_spread"], "sharpe_d10_d1_ann": a["sharpe_spread_ann"],
            "ic_arff": v["arff_r21"][seg]["ic"], "t_ic_arff": v["arff_r21"][seg]["t_ic"],
            "ic_h63": v["ar_r63"][seg]["ic"], "t_ic_h63": v["ar_r63"][seg]["t_ic"],
            "ic_h5": v["ar_r5"][seg]["ic"], "t_ic_h5": v["ar_r5"][seg]["t_ic"],
            "ic_bybit": v["bybit_ar_r21"][seg]["ic"], "t_ic_bybit": v["bybit_ar_r21"][seg]["t_ic"], "mean_n": a["mean_n"]}


def record_signals_is() -> None:
    r = json.loads((OUT / "signals.json").read_text(encoding="utf-8"))
    for s in F1 + F2 + ["S11_dcf"]:
        v = r["signals"][s]
        m = _sig_metrics(v, "llm_in_sample")
        holm = r["holm_F1"].get(s, r["holm_F2"].get(s))
        m["p_holm"] = holm
        if s == "S17_act":
            m["event"] = r["events"]["activist_13d"]["llm_in_sample"]
        if s == "S12_ear":
            m["event"] = r["events"]["earnings_ear_tercile"]["llm_in_sample"]
        if s == "S9_refi":
            m["interaction_rate_up"] = r["refi_interaction"]
        if m["months"] == 0 or not np.isfinite(m["ic"]):
            verdict, note = "inconclusive", "no in-sample observations (data starts inside or after the holdout)"
        elif s == "S17_act":
            ev = m["event"]["car_2_63"]
            verdict = "contradicts" if ev["mean"] <= 0 else ("supports" if ev["t"] > 1.645 and holm is not None and holm < 0.05 else "inconclusive")
            note = "registered drift CAR(+2,+63) is negative"
        elif m["ic"] <= 0:
            verdict, note = "contradicts", "in-sample IC has the wrong sign"
        elif holm is not None and holm < 0.05:
            verdict, note = "supports", "Holm-adjusted p < 0.05 in-sample; holdout pending"
        else:
            verdict, note = "inconclusive", "right sign, not significant after Holm"
        _rec(HID[s], "llm_in_sample", verdict, m, note, DATA + "signals.json")
        print(HID[s], s, verdict, round(m["ic"], 4) if np.isfinite(m["ic"]) else None, round(m["t_ic"], 2) if np.isfinite(m["t_ic"]) else None, holm)
    c = r["cpcv"]
    lin = {k: v["split_ic_median"] for k, v in c.items() if k.startswith("single:") or k in ("ew_composite", "ridge")}
    best_lin = max(lin, key=lin.get)
    m = {k: {kk: vv for kk, vv in v.items()} for k, v in c.items()}
    m["best_linear_by_median_split_ic"] = best_lin
    m["dsr_gbr_ic_series"] = dsr_cpcv("gbr_d3")
    adopt = c["gbr_d3"]["splits_beating_ridge_by_0.005"] >= int(math.ceil(5 / 7 * c["gbr_d3"]["splits"]))
    m["gbr_adopted_as_challenger"] = bool(adopt)
    verdict = "contradicts" if (best_lin != "ew_composite" or adopt) else ("supports" if c["_pbo"]["pbo"] < 0.5 else "inconclusive")
    _rec("H-FUNDX-20", "llm_in_sample", verdict, m,
         f"best linear = {best_lin}; GBR(d3) beats ridge by >= 0.005 IC in {c['gbr_d3']['splits_beating_ridge_by_0.005']}/{c['gbr_d3']['splits']} CPCV splits; PBO {c['_pbo']['pbo']:.2f}",
         DATA + "signals.json")
    print("H-FUNDX-20", verdict, best_lin, adopt)


def dsr_cpcv(cfg: str, n_trials: int = 120) -> dict:
    import polars as pl
    d = pl.read_parquet(OUT / "cpcv_ic.parquet")
    x = d[cfg].drop_nans().drop_nulls().to_numpy()
    sr = x.mean() / x.std(ddof=1) * math.sqrt(12)
    from scipy import stats
    return {"sr_ann_of_ic": float(sr), "months": len(x), "n_trials": n_trials,
            "dsr": deflated_sharpe(sr, len(x), n_trials, float(stats.skew(x)), float(stats.kurtosis(x, fisher=False)))}


def record_signals_ho() -> None:
    r = json.loads((OUT / "signals.json").read_text(encoding="utf-8"))
    from ai_trader.research.hypotheses import results
    is_v = {row["id"]: row["verdict"] for row in results() if row["id"].startswith("H-FUNDX-") and row["segment"] == "llm_in_sample"}
    for s in F1 + F2 + ["S11_dcf"]:
        v = r["signals"][s]
        m = _sig_metrics(v, "clean_holdout")
        hid = HID[s]
        if s == "S17_act":
            m["event"] = r["events"]["activist_13d"]["clean_holdout"]
        if s == "S12_ear":
            m["event"] = r["events"]["earnings_ear_tercile"]["clean_holdout"]
        ok = np.isfinite(m["ic"]) and m["months"] >= 3
        if not ok:
            verdict, note = "inconclusive", "fewer than 3 holdout months"
        elif m["ic"] <= 0:
            verdict, note = "contradicts", "holdout IC has the wrong sign"
        elif m["p_ic"] < 0.05 and is_v.get(hid) == "supports":
            verdict, note = "supports", "holdout one-sided p < 0.05 and in-sample supported"
        else:
            verdict, note = "inconclusive", f"right sign in the holdout (p {m['p_ic']:.2f}); in-sample verdict {is_v.get(hid)}"
        _rec(hid, "clean_holdout", verdict, m, note, DATA + "signals.json")
        print(hid, s, verdict, m["months"], round(m["ic"], 4) if np.isfinite(m["ic"]) else None, round(m["t_ic"], 2) if np.isfinite(m["t_ic"]) else None)
    ho = r.get("holdout_models", {})
    _rec("H-FUNDX-20", "clean_holdout", ho.get("verdict", "inconclusive"), ho, ho.get("note", "selected-model holdout IC"), DATA + "signals.json")


def record_macro() -> None:
    r = json.loads((OUT / "macro.json").read_text(encoding="utf-8"))
    for h, v in r["M"].items():
        i, o = v["llm_in_sample"], v["clean_holdout"]
        ph = r["holm_M"].get(h)
        sign = {"H-FUNDX-M2": 0, "H-FUNDX-M5": -1, "H-FUNDX-M7": -1}.get(h, 1)
        right = (i["diff"] != 0) if sign == 0 else (np.sign(i["diff"]) == sign)
        if not np.isfinite(i["diff"]):
            vi = "inconclusive"
        elif not right:
            vi = "contradicts"
        elif ph is not None and ph < 0.05:
            vi = "supports"
        else:
            vi = "inconclusive"
        _rec(h, "llm_in_sample", vi, i | {"p_holm": ph, "robust_expanding_Q": r.get("M_exp", {}).get(h)}, "Holm across M1..M7; scenario FUNDX-A1", DATA + "macro.json")
        n1, n0 = o["months_in_state"], o["months_other"]
        if n1 < 3 or n0 < 3 or not np.isfinite(o["diff"]):
            vo = "inconclusive"
            note = f"holdout months in state {n1} / other {n0}: too few"
        elif (sign == 0 and np.sign(o["diff"]) != np.sign(i["diff"])) or (sign != 0 and np.sign(o["diff"]) != sign):
            vo, note = "contradicts", "wrong sign in the holdout"
        elif o["p"] < 0.05 and vi == "supports":
            vo, note = "supports", "holdout p < 0.05"
        else:
            vo, note = "inconclusive", "holdout right sign, not significant or in-sample not supported"
        _rec(h, "clean_holdout", vo, o, note, DATA + "macro.json")
        print(h, vi, vo, round(i["diff"], 4), round(i["t"], 2), ph)
    pq = r["persistence"]
    lo_ok, pt_ok = True, True
    for k in ("Q", "C", "E", "R"):
        for s, n in pq[k]["months"].items():
            if n >= 12:
                lo_ok &= pq[k]["boot90"][s][0] >= 0.7
                pt_ok &= pq[k]["stay"][s] >= 0.8
    _rec("H-FUNDX-M8", "llm_in_sample", "supports" if (lo_ok and pt_ok) else "contradicts",
         {k: {"stay": pq[k]["stay"], "boot90": pq[k]["boot90"], "months": pq[k]["months"], "exp_duration_m": pq[k]["exp_duration_m"]} for k in pq},
         "every state with >= 12 months: stay >= 0.8 and bootstrap 5 % bound >= 0.7", DATA + "macro.json")
    record_m9(r)


def record_m9(r: dict | None = None) -> None:
    r = r or json.loads((OUT / "macro.json").read_text(encoding="utf-8"))
    m9 = r.get("M9", {})
    if m9:
        i, o = m9["llm_in_sample"], m9["clean_holdout"]
        vi = "contradicts" if i["diff"] <= 0 else ("supports" if i["p"] < 0.05 else "inconclusive")
        _rec("H-FUNDX-M9", "llm_in_sample", vi, i, "S1 IC, inflation-up minus inflation-down quadrants", DATA + "macro.json")
        vo = "inconclusive" if o["months_up"] < 3 or not np.isfinite(o["diff"]) else ("contradicts" if o["diff"] <= 0 else ("supports" if o["p"] < 0.05 and vi == "supports" else "inconclusive"))
        _rec("H-FUNDX-M9", "clean_holdout", vo, o, "", DATA + "macro.json")


def record_port() -> None:
    r = json.loads((OUT / "portfolio.json").read_text(encoding="utf-8"))
    for hid, key in (("H-FUNDX-P1", "ls"), ("H-FUNDX-P2", None)):
        if key:
            i = r["walk_forward"][key]["llm_in_sample"]["net"]
            o = r["walk_forward"][key]["clean_holdout"]["net"]
        else:
            i, o = r["P2_rel"]["llm_in_sample"], r["P2_rel"]["clean_holdout"]
        vi = "contradicts" if i.get("mean_m", 0) <= 0 else ("supports" if i.get("t", 0) > 1.645 else "inconclusive")
        _rec(hid, "llm_in_sample", vi, i, "walk-forward, net of fees + modelled half-spread + funding", DATA + "portfolio.json")
        from scipy import stats
        if o.get("months", 0) < 3:
            vo = "inconclusive"
        else:
            p = float(stats.t.sf(o["t"], df=o["months"] - 1))
            vo = "contradicts" if o["mean_m"] <= 0 else ("supports" if p < 0.05 and vi == "supports" else "inconclusive")
        _rec(hid, "clean_holdout", vo, o, "", DATA + "portfolio.json")
        print(hid, vi, vo, i.get("mean_m"), i.get("t"))


def main(argv: list[str] | None = None) -> int:
    global NOTE_PREFIX
    a = (argv or sys.argv[1:]) or ["figures"]
    if a[0].startswith("corrected-"):
        NOTE_PREFIX = ("[corrected: duplicate-security fix and calendar-month matching of panel D to scenario D (M9 had used 131 "
                       "of 186 months); supersedes the earlier 2026-12-19 rows for this id] ")
        a[0] = a[0][len("corrected-"):]
    elif a[0].startswith("mcapfix-"):
        NOTE_PREFIX = ("[correction 2026-12-21: market-cap unit-error filter (XSEQ rule: drop panel rows with mcap / median "
                       "21 d dollar volume > 2e4 or mcap > 6e12), in-house factors / AR_ff / size control / AR_sec "
                       "cross-section rebuilt; supersedes the 2026-12-19 row for this id and segment] ")
        a[0] = a[0][len("mcapfix-"):]
    {"record-signals-is": record_signals_is, "record-signals-ho": record_signals_ho, "record-macro": record_macro,
     "record-port": record_port, "record-m9": record_m9, "figures": lambda: __import__("ai_trader.research.fundx_figures", fromlist=["x"]).main()}[a[0]]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
