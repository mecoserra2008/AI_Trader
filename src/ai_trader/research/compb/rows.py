"""COMPB result rows -> data/research/compb/rows.jsonl (block COMPB, research/hypotheses_pending/COMPB.yaml, 01b3d12).

    python -m ai_trader.research.compb.rows
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

from ai_trader.research.compb import common as C

DATA = "data/research/compb (res/*.json, *_daily.parquet, sax_trades.parquet, list_events.parquet); research/reports/compb_2026-12-24.md"
NOTE = "registered in block COMPB (01b3d12, research/hypotheses_pending/COMPB.yaml); DSR N = 1,932"
KEYS = ("n", "mean", "sharpe", "nw_t", "t", "p_one", "p_neg", "first", "last", "weeks")


def _m(d):
    if not isinstance(d, dict):
        return d
    return {k: d.get(k) for k in KEYS if k in d}


def _g(d):
    return {k: d.get(k) for k in ("n", "sharpe_a", "sharpe_b", "gain", "p_gain_le0", "maxdd_a", "maxdd_b") if k in d}


def build() -> list[dict]:
    R = {g: json.loads((C.RES / f"{g}.json").read_text()) for g in ("stbl", "sax", "xvf", "prem", "list", "marginal")}
    ts = datetime.now(UTC).isoformat()
    rows = []

    def add(hid, v, mis, mho, note=""):
        for seg, verdict, m in (("llm_in_sample", v[0], mis), ("clean_holdout", v[1], mho)):
            rows.append({"ts": ts, "id": hid, "segment": seg, "verdict": verdict, "metrics": C.js(m), "data": DATA,
                         "note": NOTE + ("; " + note if note else "")})

    s = R["stbl"]
    c = s["H-CB-ST1"]["cell"]
    add("H-CB-ST1", s["H-CB-ST1"]["verdict"], {"gain": _g(c["gain"]["IS"]), "on_share": c["on_share_IS"], "reconcile": s["reconcile"]},
        {"gain": _g(c["gain"]["HO"]), "on_share": c["on_share_HO"]}, "overlay g on the CRYPTO streams of the recomposed Book v1b")
    d = s["H-CB-ST2"]
    add("H-CB-ST2", d["verdict"], {"positive": d["positive"], "cells": d["cells"], "avg_diff": _m(d["avg_diff"]["IS"]), "cells_gain": d["cells_gain"]},
        {"avg_diff": _m(d["avg_diff"]["HO"])})
    d = s["H-CB-ST3"]
    add("H-CB-ST3", d["verdict"], {k: d[k] for k in ("obs_gain_IS", "placebo_q50", "placebo_q90", "placebo_p")} |
        {"stbl_minus_price_gate": _m(d["stbl_minus_price_gate"]["IS"]), "price_gate_gain": _g(d["price_gate_gain"]["IS"])}, {})
    d = s["H-CB-ST4"]
    add("H-CB-ST4", d["verdict"], {"paired": _g(d["paired"]["IS"]), "on_share": d["on_share"]}, {"paired": _g(d["paired"]["HO"])}, "information")
    x = R["sax"]
    e1 = x["H-CB-SX1"]["cells"]
    add("H-CB-SX1", x["H-CB-SX1"]["verdict"], {str(T): {"gain_R": _m(e1[T]["IS"]), "fill_rate": e1[T]["fill_rate"], "gain_filled": e1[T]["mean_gain_filled"],
                                                       "gain_missed": e1[T]["mean_gain_missed"]} for T in ("5", "15", "60")} |
        {"robust_all_T_positive": x["H-CB-SX1"]["robust_all_T_positive"], "recon": x["recon"], "n_trades": x["n_trades"]},
        {str(T): _m(e1[T]["HO"]) for T in ("5", "15", "60")}, "unit: net R per trade (paired difference vs base); week-block bootstrap")
    e2 = x["H-CB-SX2"]["stats"]
    add("H-CB-SX2", x["H-CB-SX2"]["verdict"], {"gain_R": _m(e2["IS"]), "share_affected": e2["share_affected"], "gain_affected": e2["mean_gain_affected_R"],
                                              "immaterial": x["H-CB-SX2"].get("immaterial", False)}, {"gain_R": _m(e2["HO"])},
        "immaterial: Book v1b Sharpe gain < 0.01")
    d = x["H-CB-SX3"]
    add("H-CB-SX3", d["verdict"], {"E3": _g(d["E3"]["IS"]), "E1": _g(d["E1_only"]["IS"]), "E2": _g(d["E2_only"]["IS"]), "trade": _m(d["e3_trade"]["IS"])},
        {"E3": _g(d["E3"]["HO"]), "E1": _g(d["E1_only"]["HO"]), "E2": _g(d["E2_only"]["HO"]), "trade": _m(d["e3_trade"]["HO"])})
    gi = {g: {k: v.get(k) for k in ("n_flag", "delta", "t", "bh_q", "rw_p", "discovery")} for g, v in x["gates"]["IS"].items()}
    gh = {g: {k: v.get(k) for k in ("n_flag", "delta", "t")} for g, v in x["gates"]["HO"].items()}
    add("H-CB-SX4", x["H-CB-SX4"]["verdict"], {"discoveries": x["H-CB-SX4"]["discoveries"], "min_bh_q": x["H-CB-SX4"]["min_bh_q"], "gates": gi},
        {"gates": gh}, "G02 identical to G01 on the 4h entry grid (disclosed)")
    add("H-CB-SX5", x["H-CB-SX5"]["verdict"], {}, {g: {"same_sign": v["same_sign"], "HO": _m(v["HO"]) | {"delta": v["HO"].get("delta")}}
                                                  for g, v in x["H-CB-SX5"]["per"].items()})
    d = x["H-CB-SX6"]
    add("H-CB-SX6", d["verdict"], {"gain": _g(d["gain"]["IS"]) if "gain" in d else None, "dropped_share": d.get("dropped_share")},
        {"gain": _g(d["gain"]["HO"]) if "gain" in d else None}, "approximation: flagged trades dropped, no re-arm")
    v = R["xvf"]
    for hid in ("H-CB-XV1", "H-CB-XV2"):
        d = v[hid]
        add(hid, d["verdict"], {"stats": _m(d["stats"]["IS"]), "decomp_bp_day": {k: (vv["IS"].get("mean") or 0) * 1e4 for k, vv in d["decomposition"].items()},
                                "maker": _m(d["maker"]["IS"]), "info": d["info"], "dsr": d["dsr"], "tier3a": d["tier3a"]},
            {"stats": _m(d["stats"]["HO"]), "decomp_bp_day": {k: (vv["HO"].get("mean") or 0) * 1e4 for k, vv in d["decomposition"].items()},
             "maker": _m(d["maker"]["HO"])}, "HO ends 2026-12-01 (RELX Binance funding archive end)")
    d = v["H-CB-XV3"]
    add("H-CB-XV3", d["verdict"], {U: {"positive": d[U]["positive"], "cells": d[U]["cells"], "avg": _m(d[U]["avg"]["IS"]), "cell_means": d[U]["cell_means"]}
                                   for U in ("U1", "U2")}, {U: _m(d[U]["avg"]["HO"]) for U in ("U1", "U2")})
    d = v["H-CB-XV4"]
    add("H-CB-XV4", d["verdict"], {k: d[k] for k in ("obs_mean", "null_mean", "null_p95", "p", "n_trades_IS")}, {})
    p = R["prem"]
    for hid in ("H-CB-KP1", "H-CB-KP2"):
        d = p[hid]
        b = d["BTC"]
        add(hid, d["verdict"], {"events": _m(b["events"]["IS"]), "daily": _m(b["daily"]["IS"]), "perp_era": _m(b["perp_era"]["IS"]),
                                "n_events": b["n_events"], "long_share": b["long_share"], "dsr": b["dsr"], "tier3a": b["tier3a"],
                                "ETH_info": {"events": _m(d["ETH_info"]["events"]["IS"])}},
            {"events": _m(b["events"]["HO"]), "daily": _m(b["daily"]["HO"]), "ETH_info": {"events": _m(d["ETH_info"]["events"]["HO"])}},
            "event-level t (week-clustered); pre-2020-03 spot close as trade price (disclosed)")
    d = p["H-CB-KP3"]
    add("H-CB-KP3", d["verdict"], {r: {"positive": d[r]["positive"], "cells": d[r]["cells"], "avg": _m(d[r]["avg"]["IS"]), "pass": d[r]["pass"]} for r in ("KF", "KZ")},
        {r: _m(d[r]["avg"]["HO"]) for r in ("KF", "KZ")})
    d = p["H-CB-KP4"]
    add("H-CB-KP4", d["verdict"], {"KF": d["KF"], "KZ": d["KZ"]}, {})
    d = p["H-CB-CB1"]
    add("H-CB-CB1", d["verdict"], {"stats": _m(d["stats"]["IS"]), "events": _m(d["events"]["IS"]), "n_events": d["n_events"], "dsr": d["dsr"],
                                   "tier3a": d["tier3a"]}, {"stats": _m(d["stats"]["HO"]), "events": _m(d["events"]["HO"])},
        "source sample (CryptoQuant, to 2026-12-07) includes our HO: not outside the author's selection")
    d = p["H-CB-CB2"]
    add("H-CB-CB2", d["verdict"], {r: {"IS": _m(v_.get("IS", {})), "hit": v_.get("hit_IS")} for r, v_ in d["per_rule"].items()} |
        {"uncond_30d": d["uncond_30d_IS"], "rules_passing": d["rules_passing"]}, {r: _m(v_.get("HO", {})) for r, v_ in d["per_rule"].items()})
    d = p["H-CB-CB3"]["neigh"]
    add("H-CB-CB3", p["H-CB-CB3"]["verdict"], {"positive": d["positive"], "cells": d["cells"], "avg": _m(d["avg"]["IS"]), "cell_means": d["cell_means"]},
        {"avg": _m(d["avg"]["HO"])})
    add("H-CB-CB4", p["H-CB-CB4"]["verdict"], p["H-CB-CB4"]["null"], {})
    li = R["list"]
    d = li["H-CB-LS1"]
    add("H-CB-LS1", d["verdict"], {"daily": _m(d["stats"]["IS"]), "events": _m(d["events"]["IS"]), "decomp": d["decomp_IS"], "worst_event": d["worst_event"],
                                   "n_listings": li["n_listings"], "dsr": d["dsr"], "tier3a": d["tier3a"]},
        {"daily": _m(d["stats"]["HO"]), "events": _m(d["events"]["HO"]), "decomp": d["decomp_HO"]}, "static short MTM (first run used a rebalanced MTM; fixed before recording)")
    d = li["H-CB-LS2"]["neigh"]
    add("H-CB-LS2", li["H-CB-LS2"]["verdict"], {"positive": d["positive"], "cells": d["cells"], "avg": _m(d["avg"]["IS"]), "cell_means": d["cell_means"]},
        {"avg": _m(d["avg"]["HO"])})
    d = li["H-CB-LS3"]
    add("H-CB-LS3", d["verdict"], {"mean_diff": d["mean_diff_IS"], "q05": d["q05_IS"], "share_draws_pos": d["share_draws_pos_IS"], "event_t": _m(d["event_t_IS"])},
        {"mean_diff": d["mean_diff_HO"], "share_draws_pos": d["share_draws_pos_HO"]})
    d = li["H-CB-LS4"]
    add("H-CB-LS4", d["verdict"], {"share_positive_long": d["share_positive_long_IS"], "median_long": d["median_long_IS"], "by_quarter": d["by_quarter"]},
        {"share_positive_long": d["share_positive_long_HO"], "median_long": d["median_long_HO"]}, "descriptive")
    mg = R["marginal"]
    per = {k: {x: v.get(x) for x in ("days", "corr_book", "corr_crypto", "corr_fut", "dSharpe", "p_gain_le0", "dSharpe_gated", "IS_dSharpe", "maxdd_book", "maxdd_B1")}
           | {"floored": {x: v.get("floored", {}).get(x) for x in ("dSharpe", "p_gain_le0", "IS_dSharpe")}} for k, v in mg["per_stream"].items()}
    add("H-CB-M1", mg["H-CB-M1"]["verdict"], {"per_stream": per, "tier3a": mg["tier3a"], "earns_place": mg["earns_place"],
                                             "enhancers": {k: ({"IS": _g(v["IS"]), "earns_place": v["earns_place"]} if v else None) for k, v in mg["enhancers"].items()}},
        mg["H-CB-M1"]["HO_gains"], "registered scaling explodes for intermittent streams (CBP, KIMP); floored variant reported, no verdict depends on it")
    return rows


if __name__ == "__main__":
    rows = build()
    (C.OUT / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "rows")
