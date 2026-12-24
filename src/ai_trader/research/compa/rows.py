"""COMPA result rows -> data/research/compa/rows.jsonl (block COMPA, research/hypotheses_pending/COMPA.yaml, 7d2be92).

    python -m ai_trader.research.compa.rows
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

from ai_trader.research.compa import core as C
from ai_trader.research.compa.analyse import RES, js, verdict

DATA = "data/research/compa (res/*.json, res/streams_*.parquet); research/reports/compa_2026-12-24.md"
NOTE = "registered in block COMPA (7d2be92, research/hypotheses_pending/COMPA.yaml); DSR N = 1,597"
KEYS = ("n", "mean", "sharpe", "nw_t", "p_one", "first", "last")


def _m(d: dict | None) -> dict:
    d = d or {}
    return {k: d.get(k) for k in KEYS if k in d}


def build_rows() -> list[dict]:
    R = {g: json.loads((RES / f"{g}.json").read_text()) for g in ("fval", "fxc", "babf", "tauc", "tme", "fomcc", "dynt", "marginal")}
    rows: list[dict] = []
    ts = datetime.now(UTC).isoformat()

    def add(hid, v, mis, mho, note=""):
        for seg, vd, m in (("llm_in_sample", v[0], mis), ("clean_holdout", v[1], mho)):
            rows.append({"ts": ts, "id": hid, "segment": seg, "verdict": vd, "metrics": js(m), "data": DATA,
                         "note": NOTE + ("; " + note if note else "")})

    def primary(fam, hid, extra_is=(), note=""):
        a = R[fam][hid]
        v = verdict(a["stats"])
        mis = {"stream": _m(a["stats"]["IS"]), "tier3a": a["tier3a"], "dsr": a["dsr"].get("dsr"),
               "gross": _m(a["gross"]["IS"]), "cost_x1.5": _m(a["cost15"]["IS"])}
        for k in extra_is:
            if k in a:
                mis[k] = a[k] if not isinstance(a[k], dict) or "IS" not in a[k] else _m(a[k]["IS"])
        add(hid, v, mis, {"stream": _m(a["stats"]["HO"])}, note)

    def null(fam, hid, note=""):
        a = R[fam][hid]
        if "xs" in a:
            add(hid, tuple(a["verdict"]), {k: {kk: a[k][kk] for kk in ("obs", "null_mean", "null_p95", "p", "draws")} for k in ("xs", "usd")}, {}, note)
        else:
            add(hid, tuple(a["verdict"]), {k: a[k] for k in ("obs", "null_mean", "null_p05", "null_p95", "p", "draws")}, {}, note)

    def nb(fam, hid, note=""):
        a = R[fam][hid]
        add(hid, tuple(a["verdict"]), {"positive": a["positive"], "cells": a["cells"], "avg": _m(a["avg"]["IS"]),
                                       "cell_means": a["cell_means"]}, {"avg": _m(a["avg"].get("HO"))}, note)

    primary("fval", "H-COMPA-01", ("n_instruments",), "IS from 1992 (index proxies); value = 5-year reversal, raw front closes")
    null("fval", "H-COMPA-02", "within-class permutation of v each month")
    nb("fval", "H-COMPA-03")
    a = R["fval"]["H-COMPA-04"]
    add("H-COMPA-04", tuple(a["verdict"]), {"corr": a["corr"], "momentum": _m(a["mom"]["IS"]), "combo_50_50": _m(a["combo_50_50"]["IS"])},
        {"momentum": _m(a["mom"]["HO"]), "combo_50_50": _m(a["combo_50_50"]["HO"])}, "weekly sums, IS, Fisher z")
    primary("fxc", "H-COMPA-05", (), "OECD 3m rates lag 2 months; ESTR / SONIA for EUR / GBP from 2026-02")
    primary("fxc", "H-COMPA-06", ("share_long_usd_short",))
    null("fxc", "H-COMPA-07", "XS: monthly permutation of carry across currencies; USD: random monthly sign")
    nb("fxc", "H-COMPA-08")
    primary("babf", "H-COMPA-09")
    null("babf", "H-COMPA-10", "within-class permutation of betas each month (500 draws)")
    nb("babf", "H-COMPA-11")
    primary("tauc", "H-COMPA-12", ("pre_only", "post_only", "nogate", "post_2011", "n_auctions"), "HO 2026-07-01 .. 2026-10-29 (auction data end)")
    null("tauc", "H-COMPA-13", "per-auction time shift U{-40..-10, 10..40} grid days; p on the IS mean")
    nb("tauc", "H-COMPA-14")
    a = R["tauc"]["H-COMPA-15"]
    add("H-COMPA-15", tuple(a["verdict"]), {"stream": _m(a["stats"]["IS"])}, {"stream": _m(a["stats"]["HO"])}, "TAUC with month-end-earning positions removed; IS-only id")
    primary("tme", "H-COMPA-16", ("post_2019", "corr"))
    null("tme", "H-COMPA-17", "random 3-day windows ending L-15..L-5; p on the IS mean")
    nb("tme", "H-COMPA-18")
    primary("fomcc", "H-COMPA-19", ("even_only", "buy_hold"), "every observation post-publication (CMVJ 1994-2016)")
    null("fomcc", "H-COMPA-20", "per-meeting shift U{-15..-3, 3..15}; p on the IS mean")
    nb("fomcc", "H-COMPA-21")
    primary("dynt", "H-COMPA-22", ("static",))
    a = R["dynt"]["H-COMPA-23"]
    add("H-COMPA-23", tuple(a["verdict"]), {"diff": _m(a["stats"]["IS"]), "sharpe_diff": a["sharpe_diff_IS"], "p_diff_le0": a["p_diff_le0"],
                                            "corr_dyn_v11": a["corr_dyn_v11"], "corr_sta_v11": a["corr_sta_v11"]},
        {"diff": _m(a["stats"]["HO"]), "sharpe_diff": a["sharpe_diff_HO"]})
    null("dynt", "H-COMPA-24", "a_Co, a_Re ~ U(0,1) per asset per re-estimation")
    nb("dynt", "H-COMPA-25", "on the difference stream (dynamic - static)")
    M = R["marginal"]
    prim = ["FVAL", "FXC_XS", "FXC_USD", "BABF", "TAUC", "TME", "FOMCC", "DYNT"]
    tier = {"FVAL": R["fval"]["H-COMPA-01"]["tier3a"], "FXC_XS": R["fxc"]["H-COMPA-05"]["tier3a"],
            "FXC_USD": R["fxc"]["H-COMPA-06"]["tier3a"], "BABF": R["babf"]["H-COMPA-09"]["tier3a"],
            "TAUC": R["tauc"]["H-COMPA-12"]["tier3a"], "TME": R["tme"]["H-COMPA-16"]["tier3a"],
            "FOMCC": R["fomcc"]["H-COMPA-19"]["tier3a"], "DYNT": R["dynt"]["H-COMPA-22"]["tier3a"]}
    sup = any(M[s]["earns_place"] and tier[s] for s in prim if s in M)
    mis, mho = {}, {}
    for s in prim:
        m = M.get(s)
        if not m:
            continue
        fl = m.get("floored") or {}
        dec = m["decisive_scaling"]
        mis[s] = {"scaling": dec, "dSharpe": m.get("dSharpe") if dec == "registered" else fl.get("dSharpe"),
                  "p_gain_le0": m.get("p_gain_le0") if dec == "registered" else fl.get("p_gain_le0"),
                  "dSharpe_gated": m.get("dSharpe_gated"), "corr_book": m.get("corr_book"), "earns_place": m["earns_place"],
                  "tier3a": tier[s], "tail_corr": m["tail"]["tail_corr_worst_decile_weeks"],
                  "maxdd_book": m["tail"]["maxdd_book"], "maxdd_B1": m["tail"]["maxdd_B1"],
                  "cvar95_book": m["tail"]["cvar95_book"], "cvar95_B1": m["tail"]["cvar95_B1"],
                  "IS_dSharpe": m.get("IS_dSharpe") if dec == "registered" else fl.get("IS_dSharpe")}
        mho[s] = m.get("HO_dSharpe") if dec == "registered" else fl.get("HO_dSharpe")
    mis["_over_book_plus_mef"] = M.get("_over_book_plus_mef")
    mis["_joint"] = M.get("_joint")
    add("H-COMPA-26", ("supports" if sup else "inconclusive", "inconclusive"), mis, mho,
        "HO metric = HO Sharpe gain (information); DYNT static / difference marginals in the report")
    return rows


def main() -> None:
    rows = build_rows()
    p = C.OUT / "rows.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "rows ->", p)


if __name__ == "__main__":
    main()
