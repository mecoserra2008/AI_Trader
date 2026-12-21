"""RELX-R2b verdicts (the 'rel' rule and the stated special rules), batch-wide BY / Holm view, result rows and report tables.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.relx_r2b_record verdicts | record | tables
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from ai_trader.research import relx_r2a_stats as S
from ai_trader.research import relx_r2b_data as B

RES = B.OUT / "res"
M = {23: 3, 24: 6, 25: 4, 26: 2, 27: 2, 28: 8, 29: 4, 30: 3, 31: 2, 32: 3, 33: 2, 34: 2, 35: 4, 36: 2, 37: 2, 38: 1, 39: 8}
TITLES = {
    23: "Predictive decay of trade-flow imbalance (R2-b1)", 24: "Concave flow response and exhaustion at extremes (R2-b2)",
    25: "Cross-impact from BTC / ETH flow to alts (R2-b4)", 26: "Flow toxicity predicts volatility beyond HAR (R2-b5)",
    27: "Absorption: strong flow, no price move -> move against the flow (R2-b6)", 28: "Flow confirmation of Donchian breakouts (R2-d5)",
    29: "Flow and OI 30-day highs as events (R2-d6)", 30: "A common flow factor predicts the market factor (R2-e3)",
    31: "Time-varying Kyle lambda as a liquidity state (R2-f3)", 32: "Flow-switched autoregression (R2-g2)",
    33: "Flush reversal at 1h with Binance 5m OI (refines H-RELX-13)", 34: "Top-trader vs account long/short divergence (own)",
    35: "Taker buy/sell volume ratio extremes revert at 1h-4h (own)", 36: "Within-sector short-horizon reversal (XSX lead; HO only)",
    37: "Cross-venue flow divergence (HO only)", 38: "LSTM challenger on 1m flow (R2-h1)", 39: "DLinear / PatchTST on 1h bars (R2-h3)"}
DATA = ("RELX-R2b (registered 8d6bdf2): R1 Binance USD-M 1m klines (taker-buy flow) + 5m metrics (known ts5 + 5 min) for the 180 "
        "mapped names, universe C (23 majors 2021-24 survivors + DCX PIT T1-T3 2025+); Bybit targets (VOLTF 5m / DCX k5-k1, lake 1h, TRX C "
        "4h / 1d); lake flow_1m (H-RELX-37, HO); XSX T1-T4 panel (H-RELX-36); edge 2026-12-18 21:00 UTC")


def load(n: int) -> dict | None:
    p = RES / f"H-RELX-{n}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def rel_verdict(n: int, o: dict) -> dict:
    cells = [c for c in o["cells"] if c.get("claim") and isinstance(c.get("IS"), dict) and "p" in c["IS"]]
    m = M[n]
    p_is = np.array([_f(c["IS"].get("p")) for c in cells])
    p_opp = np.array([_f(c["IS"].get("p_opp")) for c in cells])
    adj = S.holm_m(np.nan_to_num(p_is, nan=1.0), m)
    adj_opp = S.holm_m(np.nan_to_num(p_opp, nan=1.0), m)
    for c, a, ao in zip(cells, adj, adj_opp):
        c["IS"]["p_holm"], c["IS"]["p_opp_holm"] = float(a), float(ao)
        h = c.get("HO", {})
        c["HO"] = h
        h["p_dir"], h["p_dir_opp"] = _f(h.get("p")), _f(h.get("p_opp"))
    is_sup = bool(len(cells) and np.all(adj < 0.05))
    is_con = bool(np.any(adj_opp < 0.05))
    ho_pass = [np.isfinite(c["HO"]["p_dir"]) and c["HO"]["p_dir"] < 0.05 for c in cells]
    ho_opp = [np.isfinite(c["HO"]["p_dir_opp"]) and c["HO"]["p_dir_opp"] < 0.05 for c in cells]
    ho_v = "supports" if (cells and all(ho_pass)) else ("contradicts" if any(ho_opp) else "inconclusive")
    is_v = "supports" if is_sup else ("contradicts" if is_con else "inconclusive")
    overall = "supports" if (is_v == "supports" and ho_v == "supports") else ("contradicts" if is_v == "contradicts" else "inconclusive")
    return {"IS": is_v, "HO": ho_v, "overall": overall, "cells": cells}


def ho_only_verdict(n: int, o: dict) -> dict:
    cells = [c for c in o["cells"] if c.get("claim")]
    ph = np.array([_f(c["HO"].get("p")) for c in cells])
    po = np.array([_f(c["HO"].get("p_opp")) for c in cells])
    adj, adj_o = S.holm_m(np.nan_to_num(ph, nan=1.0), M[n]), S.holm_m(np.nan_to_num(po, nan=1.0), M[n])
    for c, a, ao in zip(cells, adj, adj_o):
        c["HO"]["p_holm"], c["HO"]["p_opp_holm"] = float(a), float(ao)
    ho_v = "supports" if np.all(adj < 0.05) else ("contradicts" if np.any(adj_o < 0.05) else "inconclusive")
    is_v = "not run"
    if all(isinstance(c.get("IS"), dict) and "p" in c["IS"] for c in cells):
        pi = S.holm_m(np.nan_to_num(np.array([_f(c["IS"]["p"]) for c in cells]), nan=1.0), M[n])
        pio = S.holm_m(np.nan_to_num(np.array([_f(c["IS"]["p_opp"]) for c in cells]), nan=1.0), M[n])
        for c, a in zip(cells, pi):
            c["IS"]["p_holm"] = float(a)
        is_v = "supports" if np.all(pi < 0.05) else ("contradicts" if np.any(pio < 0.05) else "inconclusive")
    return {"IS": is_v, "HO": ho_v, "overall": ho_v, "cells": cells, "is_seen": True}


def h28_verdict(o: dict) -> dict:
    cells = o["cells"]
    by = {}
    for c in cells:
        by.setdefault((c["tf"], c["side"]), {})[c["cmp"]] = c
    con = any(np.isfinite(_f(c["IS"]["p_opp"])) and _f(c["IS"]["p_opp"]) < 0.05 for c in cells)
    pass_is = [k for k, v in by.items() if all(np.isfinite(_f(v[x]["IS"]["p"])) and _f(v[x]["IS"]["p"]) < 0.05 for x in ("a", "b"))]
    pass_ho = [k for k in pass_is if all(np.isfinite(_f(by[k][x]["HO"]["p"])) and _f(by[k][x]["HO"]["p"]) < 0.05 for x in ("a", "b"))]
    is_v = "supports" if (pass_is and not con) else ("contradicts" if con and not pass_is else "inconclusive")
    ho_v = "supports" if pass_ho else "inconclusive"
    return {"IS": is_v, "HO": ho_v, "overall": "supports" if (is_v == "supports" and pass_ho) else ("contradicts" if is_v == "contradicts" else "inconclusive"),
            "cells": cells, "pass_is": [f"{a}_{b}" for a, b in pass_is], "pass_ho": [f"{a}_{b}" for a, b in pass_ho]}


def h29_verdict(o: dict) -> dict:
    cells = o["cells"]
    is_pass = [c for c in cells if np.isfinite(_f(c["IS"]["p"])) and _f(c["IS"]["p"]) < 0.05]
    con = [c for c in cells if np.isfinite(_f(c["IS"]["p_opp"])) and _f(c["IS"]["p_opp"]) < 0.05]
    ho_pass = [c for c in is_pass if np.isfinite(_f(c["HO"]["p"])) and _f(c["HO"]["p"]) < 0.05]
    is_v = "supports" if (is_pass and not con) else ("contradicts" if (con and not is_pass) else "inconclusive")
    ho_v = "supports" if (is_v == "supports" and ho_pass) else "inconclusive"
    return {"IS": is_v, "HO": ho_v, "overall": "supports" if ho_v == "supports" else ("contradicts" if is_v == "contradicts" else "inconclusive"),
            "cells": cells}


def verdicts() -> dict:
    out = {}
    allp = []
    for n in range(23, 40):
        o = load(n)
        hid = f"H-RELX-{n}"
        if o is None:
            out[hid] = {"IS": "not run", "HO": "not run", "overall": "not run", "cells": []}
            continue
        if n in (36, 37):
            v = ho_only_verdict(n, o)
        elif n == 28:
            v = h28_verdict(o)
        elif n == 29:
            v = h29_verdict(o)
        else:
            v = rel_verdict(n, o)
        if n not in (36, 37):
            for c in v["cells"]:
                if isinstance(c.get("IS"), dict) and "p" in c["IS"]:
                    allp.append((hid, c["cell"], _f(c["IS"]["p"])))
        out[hid] = v
    ps = np.array([np.nan_to_num(p, nan=1.0) for _, _, p in allp])
    by, hb = S.by_adjust(ps), S.holm(ps)
    out["_batch"] = [{"id": h, "cell": c, "p": float(p), "p_by": float(b), "p_holm": float(x)} for (h, c, p), b, x in zip(allp, by, hb)]
    (B.OUT / "verdicts.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out


def compact(cell: dict, seg: str) -> dict:
    d = cell.get(seg, {})
    if not isinstance(d, dict):
        return {}
    keys = ("est", "se", "lo", "hi", "z", "p", "p_holm", "p_dir", "p_opp", "n", "days", "est_cont", "p_stepm_mean", "p_stepm_cont",
            "b1", "b2", "not_run")
    return {k: d[k] for k in keys if k in d and not isinstance(d[k], (dict, list))}


def record() -> None:
    from ai_trader.research.hypotheses import record as rec

    V = json.loads((B.OUT / "verdicts.json").read_text(encoding="utf-8"))
    for n in range(23, 40):
        hid = f"H-RELX-{n}"
        v = V[hid]
        if v["overall"] == "not run":
            continue
        for seg, key in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
            if v[key] == "not run":
                continue
            metrics = {"overall": v["overall"], "cells": {c["cell"]: compact(c, key) for c in v.get("cells", [])}}
            note = "relationship test (R2), not a trading result; Holm within hypothesis, batch BY in report"
            if n == 36:
                note += ("; verdict on HO only (IS seen in XSX, contaminated)" if key == "HO" else
                         "; IS was SEEN in XSX before registration: descriptive, not confirmatory")
            if n == 37:
                note += "; HO-only variable (lake flow_1m from 2026-11-07); MDE in metrics"
                c0 = v["cells"][0]["HO"]
                metrics["mde"] = {c["cell"]: c["HO"].get("mde_day_clustered") for c in v["cells"]}
                metrics["events"] = c0.get("n")
            rec(hid, seg, v[key], metrics, note=note, data=DATA)
    print("recorded")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["verdicts", "record"])
    a = ap.parse_args()
    if a.cmd == "verdicts":
        V = verdicts()
        for k, v in V.items():
            if k != "_batch":
                print(k, v["IS"], v["HO"], v["overall"])
    else:
        record()
