"""CARRYX verdicts from data/research/carryx/*_results_<seg>.json, applying the registered rules (CARRYX_r1.yaml) literally.

    python -m ai_trader.research.carryx.verdicts --seg is [--record]     # IS rows (before any holdout read)
    python -m ai_trader.research.carryx.verdicts --seg ho [--record]     # HO rows (after the IS rows are recorded)

Returns a list of (id, segment, verdict, metrics) rows; --record appends them through research.hypotheses.record.
"""

from __future__ import annotations

import argparse
import json

from ai_trader.research.carryx.xs import XOUT

DATA = ("src/ai_trader/research/carryx (xs.py, hedge.py, book.py); data/research/carryx/*_results_{seg}.json; lake as_of 2026-12-25 (L), "
        "ALTWK raw (W), CARRY-F panel as_of 2026-12-08 (hedge); BOOKX streams (book)")


def _j(name: str, seg: str) -> dict:
    return json.loads((XOUT / f"{name}_{seg}.json").read_text(encoding="utf-8"))


def _pick(s: dict, keys=("ann_ret", "ann_vol", "sharpe", "nw_t", "p_one", "max_dd", "worst_day", "cvar_1pct", "cvar_5pct", "longest_underwater_days", "days")) -> dict:
    return {k: s.get(k) for k in keys}


def _is(mean_pos: bool, p: float, level: float = 0.05) -> str:
    if mean_pos and p is not None and p < level:
        return "supports"
    return "inconclusive" if mean_pos else "contradicts"


def _ho(is_v: str, mean_pos: bool | None, p: float | None) -> str:
    if mean_pos is None:
        return "inconclusive"
    if not mean_pos:
        return "contradicts"
    return "supports" if (is_v == "supports" and p is not None and p < 0.05) else "inconclusive"


def rows(seg: str) -> list[tuple]:
    xs, hg, bk = _j("xs_results", seg), _j("hedge_results", seg), _j("book_results", seg)
    out = []
    S = "IS" if seg == "is" else "HO"
    sname = "llm_in_sample" if seg == "is" else "clean_holdout"
    prev = {} if seg == "is" else {k: v for k, v in rows_is_cache().items()}

    def verdict(hid, mean, p, is_level=0.05, extra_ok=True, contra=None):
        if seg == "is":
            v = _is(mean > 0, p, is_level) if contra is None else contra
            if v == "supports" and not extra_ok:
                v = "inconclusive"
            return v
        return _ho(prev.get(hid), mean > 0 if mean is not None else None, p)

    for hid, u, comp in (("H-CARRYX-1", "W", "funding_minus_cost"), ("H-CARRYX-2", "L", "funding_minus_cost"),
                         ("H-CARRYX-3", "W", "net"), ("H-CARRYX-4", "L", "net"), ("H-CARRYX-5", "W", "price")):
        r = xs[u]
        c = r["cells"][r["primary"]][S]
        st = c[comp]
        extra = True
        if comp == "net":
            extra = c["net"]["ann_ret"] > r["placebo"]["stale_30d"][S]["net"]["ann_ret"]
        v = verdict(hid, st["ann_ret"], st["p_one"], extra_ok=extra)
        m = {"universe": u, "cell": r["primary"], "component": comp, **_pick(st), "decomp_ann": c["decomp_ann"], "turnover_ann": c["turnover_ann"],
             "cost_bp_per_unit_traded": c["mean_cost_per_unit_traded_bp"], "names_long": c["mean_names_long"], "names_short": c["mean_names_short"],
             "legs_ann": c["legs_ann"], "net": _pick(c["net"]), "placebo_stale30_net_ann": r["placebo"]["stale_30d"][S]["net"]["ann_ret"],
             "placebo_stale90_net_ann": r["placebo"]["stale_90d"][S]["net"]["ann_ret"],
             "maker_net": _pick(r["sens"]["maker"][S]["net"], ("ann_ret", "sharpe", "p_one")),
             "no_beta_neutral_net": _pick(r["sens"]["no_beta_neutral"][S]["net"], ("ann_ret", "sharpe", "p_one")),
             "per_name": {k: r["per_name"][S][k] for k in ("names", "positive", "binom_p_one")}, "n_trials": 60}
        if seg == "is":
            m["dsr"] = r["dsr_IS"]["dsr"]
        m["tier3a"] = bool(st["ann_ret"] > 0 and st["p_one"] < 0.15) if seg == "is" else None
        out.append((hid, sname, v, m))
    # H-CARRYX-6
    r = xs["L"]
    nb, wf = r["neighbourhood"][S], r["wf_select"][S]
    if seg == "is":
        v = "supports" if (nb["positive_cells"] >= 6 and wf["ann_ret"] > 0 and wf["p_one"] < 0.15) else ("contradicts" if nb["positive_cells"] <= 3 else "inconclusive")
    else:
        v = _ho(prev.get("H-CARRYX-6"), wf["ann_ret"] > 0, wf["p_one"])
    out.append(("H-CARRYX-6", sname, v, {"universe": "L", "positive_cells": nb["positive_cells"], "cells": nb["cells"], "cell_average": _pick(nb["cell_average"]),
                                         "wf_select": _pick(wf), "wf_picks": r["wf_picks"], "W_positive_cells": xs["W"]["neighbourhood"][S]["positive_cells"],
                                         "W_wf_select": _pick(xs["W"]["wf_select"][S])}))
    # H-CARRYX-7
    c = hg["cells"]["H30_zero"][S]
    st = c["net"]
    ok = st["worst_day"] >= -0.005 and c["entries"] >= 222 and st["ann_ret"] > hg["sens"]["placebo_stale30"][S]["net"]["ann_ret"] if seg == "is" else True
    v = verdict("H-CARRYX-7", st["ann_ret"], st["p_one"], extra_ok=ok)
    m = {"cell": "H30_zero", **_pick(st), "decomp": c["decomp"], "entries": c["entries"], "liquidations": c["liquidations"], "median_hold_days": c["median_hold_days"],
         "time_in_market": c["time_in_market"], "mean_names": c["mean_names"], "deployed_capital_mean": c["deployed_capital_mean"],
         "per_name": {k: c.get("per_name", {}).get(k) for k in ("names", "positive", "binom_p_one")},
         "sens": {k: {"ann_ret": vv[S]["net"]["ann_ret"], "sharpe": vv[S]["net"].get("sharpe"), "entries": vv[S]["entries"]} for k, vv in hg["sens"].items()}}
    if seg == "is":
        m["dsr"] = hg["dsr_IS"]["dsr"]
    out.append(("H-CARRYX-7", sname, v, m))
    # H-CARRYX-8
    nb = hg["neighbourhood"][S]
    if seg == "is":
        v = "supports" if (nb["positive_cells"] >= 3 and nb["cell_average"]["p_one"] < 0.15) else ("contradicts" if nb["positive_cells"] <= 1 else "inconclusive")
    else:
        v = _ho(prev.get("H-CARRYX-8"), nb["cell_average"]["ann_ret"] > 0, nb["cell_average"]["p_one"])
    out.append(("H-CARRYX-8", sname, v, {"positive_cells": nb["positive_cells"], "cells": nb["cells"], "cell_average": _pick(nb["cell_average"]),
                                         "cells_net": {k: {"ann_ret": vv[S]["net"]["ann_ret"], "sharpe": vv[S]["net"].get("sharpe"), "entries": vv[S]["entries"]} for k, vv in hg["cells"].items()}}))
    # H-CARRYX-9a / 9b
    for hid, key in (("H-CARRYX-9a", "8a_hedge_v1b"), ("H-CARRYX-9b", "8b_xsL_v1")):
        pg = bk[key]["paired_gain"][S]
        if seg == "is":
            v = "supports" if (pg["gain"] > 0 and pg["p_gain_le0"] < 0.15) else ("contradicts" if (pg["gain"] < 0 and pg["p_gain_le0"] > 0.95) else "inconclusive")
        else:
            v = "contradicts" if pg.get("gain", 0) <= 0 else ("supports" if prev.get(hid) == "supports" and pg["p_gain_le0"] < 0.05 else "inconclusive")
        out.append((hid, sname, v, {"paired_gain": pg, "wf_paired_gain": bk[key]["wf_paired_gain"][S], "carry_var_share_IS": bk[key]["carry_var_share_IS"],
                                    "carry_contrib_ann_IS": bk[key]["carry_contrib_ann_IS"],
                                    "tier3a": bool(pg["gain"] > 0 and pg["p_gain_le0"] < 0.15) if seg == "is" else None}))
    return out


def rows_is_cache() -> dict:
    p = XOUT / "verdicts_is.json"
    return {r[0]: r[2] for r in json.loads(p.read_text())} if p.exists() else {}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="carryx.verdicts")
    ap.add_argument("--seg", default="is", choices=["is", "ho"])
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args(argv)
    rs = rows(a.seg)
    (XOUT / f"verdicts_{a.seg}.json").write_text(json.dumps(rs, indent=1, default=str), encoding="utf-8")
    for r in rs:
        print(r[0], r[1], r[2])
    if a.record:
        import sys

        sys.path.insert(0, str(XOUT))
        from ai_trader.research.hypotheses import record

        for hid, sg, v, m in rs:
            record(hid, sg, v, m, note="CARRYX round 1 (research/hypotheses_pending/CARRYX_r1.yaml); IS recorded before the holdout was read" if sg == "llm_in_sample"
                   else "CARRYX round 1; clean_holdout read once after the IS rows", data=DATA.format(seg=a.seg))


if __name__ == "__main__":
    main()


def rows2(seg: str) -> list[tuple]:
    """Round 2 (CARRYX_r2.yaml): H-CARRYX-10 / 10L judged on the clean holdout alone (their IS selected them), H-CARRYX-11
    on the common rule, H-CARRYX-12 as H-CARRYX-9a."""
    S = "IS" if seg == "is" else "HO"
    sname = "llm_in_sample" if seg == "is" else "clean_holdout"
    sh, h2, b2 = _j("xs_short_results", seg), _j("hedge2_results", seg), _j("book2_results", seg)
    prev = {} if seg == "is" else {r[0]: r[2] for r in json.loads((XOUT / "verdicts2_is.json").read_text())}
    out = []
    for hid, u in (("H-CARRYX-10", "W"), ("H-CARRYX-10L", "L")):
        r = sh[u]
        c = r["summary"][S]
        st = c["net"]
        pl30 = r["placebo"]["stale_30d"][S]["net"]["ann_ret"]
        if seg == "is":
            v = "inconclusive"   # the IS selected the design (registration): reported, not evidence
        else:
            v = "contradicts" if st["ann_ret"] <= 0 else ("supports" if (st["p_one"] < 0.05 and st["ann_ret"] > pl30) else "inconclusive")
        out.append((hid, sname, v, {"universe": u, **_pick(st), "decomp_ann": c["decomp_ann"], "legs_ann": c["legs_ann"], "turnover_ann": c["turnover_ann"],
                                    "names_short": c["mean_names_short"], "placebo_stale30_net_ann": pl30,
                                    "placebo_stale90_net_ann": r["placebo"]["stale_90d"][S]["net"]["ann_ret"],
                                    "maker_net": _pick(r["sens"]["maker"][S]["net"], ("ann_ret", "sharpe", "p_one")),
                                    "per_name": {k: r["per_name"][S][k] for k in ("names", "positive", "binom_p_one")},
                                    "tier3a": bool(st["ann_ret"] > 0 and st["p_one"] < 0.15) if seg == "ho" else None,
                                    "is_used_for_selection": seg == "is"}))
    c = h2["main"][S]
    st = c["net"]
    if seg == "is":
        ok = st["worst_day"] >= -0.005 and st["ann_ret"] > h2["sens"]["placebo_stale30"][S]["net"]["ann_ret"]
        v = _is(st["ann_ret"] > 0, st["p_one"])
        v = "inconclusive" if (v == "supports" and not ok) else v
    else:
        v = _ho(prev.get("H-CARRYX-11"), st["ann_ret"] > 0 if st.get("days", 0) > 1 else None, st.get("p_one"))
    m = {"cell": "P30_band", **_pick(st), "decomp": c["decomp"], "entries": c["entries"], "liquidations": c["liquidations"], "median_hold_days": c["median_hold_days"],
         "time_in_market": c["time_in_market"], "mean_names": c["mean_names"], "deployed_capital_mean": c["deployed_capital_mean"],
         "per_name": {k: c.get("per_name", {}).get(k) for k in ("names", "positive", "binom_p_one")},
         "sens": {k: {"ann_ret": vv[S]["net"].get("ann_ret"), "sharpe": vv[S]["net"].get("sharpe"), "entries": vv[S]["entries"], "worst_day": vv[S]["net"].get("worst_day")}
                  for k, vv in h2["sens"].items()}, "n_trials": 64}
    if seg == "is":
        m["dsr"] = h2["dsr_IS"]["dsr"]
    out.append(("H-CARRYX-11", sname, v, m))
    pg = b2["12_hedge_p30_v1b"]["paired_gain"][S]
    if seg == "is":
        v = "supports" if (pg["gain"] > 0 and pg["p_gain_le0"] < 0.15) else ("contradicts" if (pg["gain"] < 0 and pg["p_gain_le0"] > 0.95) else "inconclusive")
    else:
        v = "contradicts" if pg.get("gain", 0) <= 0 else ("supports" if prev.get("H-CARRYX-12") == "supports" and pg["p_gain_le0"] < 0.05 else "inconclusive")
    out.append(("H-CARRYX-12", sname, v, {"paired_gain": pg, "wf_paired_gain": b2["12_hedge_p30_v1b"]["wf_paired_gain"][S],
                                          "carry_var_share_IS": b2["12_hedge_p30_v1b"]["carry_var_share_IS"],
                                          "carry_contrib_ann_IS": b2["12_hedge_p30_v1b"]["carry_contrib_ann_IS"]}))
    return out


def rows3(seg: str) -> list[tuple]:
    """Round 3a (CARRYX_r3.yaml): H-CARRYX-13 (net > 0), -14 (excess over T-bill > 0), -15 (hurdle neighbourhood), -16 (book
    v1c + basis), D-CARRYX-2 (descriptive)."""
    S = "IS" if seg == "is" else "HO"
    sname = "llm_in_sample" if seg == "is" else "clean_holdout"
    b, bk = _j("basis_results", seg), _j("book3_results", seg)
    cf = json.loads((XOUT / f"book3_cashfair_{seg}.json").read_text()) if (XOUT / f"book3_cashfair_{seg}.json").exists() else {}
    prev = {} if seg == "is" else {r[0]: r[2] for r in json.loads((XOUT / "verdicts3_is.json").read_text())}
    c = b["cells"]["h0"][S]
    common = {"time_in_market": c["time_in_market"], "episodes_closed": c["episodes_closed"], "episodes_positive": c["episodes_positive"],
              "episode_ret_mean": c["episode_ret_mean"], "episode_ann_mean": c["episode_ann_mean"], "nb_entry_mean": c["nb_entry_mean"],
              "entries_per_year": c["entries_per_year"], "tbill_mean": c["tbill_mean"], "per_coin": {k: _pick(v[S]) for k, v in b["per_coin"].items()},
              "placebo": {k: _pick(v[S], ("ann_ret", "sharpe", "p_one")) for k, v in b["placebo"].items()}, "n_trials": 70}
    if seg == "is":
        common["dsr"] = b["dsr_IS"]["dsr"]
    out = []
    for hid, key in (("H-CARRYX-13", "net"), ("H-CARRYX-14", "excess_over_tbill")):
        st = c[key]
        v = _is(st["ann_ret"] > 0, st["p_one"]) if seg == "is" else _ho(prev.get(hid), st["ann_ret"] > 0, st["p_one"])
        out.append((hid, sname, v, {"cell": "h0", "series": key, **_pick(st), "net": _pick(c["net"]), **common}))
    nb = b["neighbourhood"][S]
    if seg == "is":
        v = "contradicts" if nb["cells_excess_pos"] == 0 else ("inconclusive" if nb["cells_excess_pos"] < 2 else "supports_is_pending_ho")
        v = "inconclusive" if v == "supports_is_pending_ho" else v     # needs >= 2 of 3 in BOTH segments (registered rule)
    else:
        is_cells = next(r[3]["cells_excess_pos"] for r in json.loads((XOUT / "verdicts3_is.json").read_text()) if r[0] == "H-CARRYX-15")
        v = "supports" if (nb["cells_excess_pos"] >= 2 and is_cells >= 2) else ("contradicts" if nb["cells_excess_pos"] == 0 else "inconclusive")
    out.append(("H-CARRYX-15", sname, v, {"cells_excess_pos": nb["cells_excess_pos"], "cells": nb["cells"], "note": "joint rule: >= 2 of 3 in IS AND HO; the IS row cannot support alone",
                                          "cells_detail": {k: {"net_ann": x[S]["net"]["ann_ret"], "excess_ann": x[S]["excess_over_tbill"]["ann_ret"],
                                                               "excess_p": x[S]["excess_over_tbill"]["p_one"], "entries": x[S]["episodes_closed"]} for k, x in b["cells"].items()}}))
    pg = bk["16_basis_v1c"]["paired_gain"][S]
    if seg == "is":
        v = "supports" if (pg["gain"] > 0 and pg["p_gain_le0"] < 0.15) else ("contradicts" if (pg["gain"] < 0 and pg["p_gain_le0"] > 0.95) else "inconclusive")
    else:
        v = "contradicts" if pg.get("gain", 0) <= 0 else ("supports" if prev.get("H-CARRYX-16") == "supports" and pg["p_gain_le0"] < 0.05 else "inconclusive")
    out.append(("H-CARRYX-16", sname, v, {"paired_gain": pg, "wf_paired_gain": bk["16_basis_v1c"]["wf_paired_gain"][S],
                                          "carry_var_share_IS": bk["16_basis_v1c"]["carry_var_share_IS"], "carry_contrib_ann_IS": bk["16_basis_v1c"]["carry_contrib_ann_IS"],
                                          "info_vs_v1c_with_tbill_third": cf.get("basis_vs_v1c_plus_tbill_third", {}).get(S),
                                          "info_v1c_tbill_third_vs_v1c": cf.get("v1c_plus_tbill_vs_v1c", {}).get(S)}))
    out.append(("D-CARRYX-2", sname, "inconclusive", {"descriptive": True, **b["describe"][S]}))
    return out


def rows4(seg: str) -> list[tuple]:
    """Round 3b (CARRYX_r3b.yaml): H-CARRYX-17 (net > 0 joint), -18 (excess over T-bill), -19 (breadth), -20 (book), D-CARRYX-3."""
    S = "IS" if seg == "is" else "HO"
    sname = "llm_in_sample" if seg == "is" else "clean_holdout"
    a, bk = _j("altwide_results", seg), _j("book4_results", seg)
    cf = json.loads((XOUT / f"book4_cashfair_{seg}.json").read_text()) if (XOUT / f"book4_cashfair_{seg}.json").exists() else {}
    prev = {} if seg == "is" else {r[0]: r[2] for r in json.loads((XOUT / "verdicts4_is.json").read_text())}
    c = a["cells"]["H30"][S]
    st = c["net"]
    sens = {k: {"ann_ret": v[S]["net"].get("ann_ret"), "sharpe": v[S]["net"].get("sharpe"), "worst_day": v[S]["net"].get("worst_day"),
                "liquidations": v[S].get("liquidations")} for k, v in a["sens"].items()}
    common = {"universe_registered": a["universe_registered"], "universe_ever_eligible": a["universe_ever_eligible"], "decomp": c["decomp"],
              "entries": c["entries"], "liquidations": c["liquidations"], "median_hold_days": c["median_hold_days"], "mean_names": c["mean_names"],
              "deployed_spot_notional_mean": c["deployed_spot_notional_mean"], "sens": sens, "n_trials": 74}
    if seg == "is":
        common["dsr"] = a["dsr_IS"]["dsr"]
        ok = st["worst_day"] >= -0.01 and st["ann_ret"] > a["sens"]["placebo_stale30"]["IS"]["net"]["ann_ret"]
        v = _is(st["ann_ret"] > 0, st["p_one"])
        v = "inconclusive" if (v == "supports" and not ok) else v
    else:
        v = _ho(prev.get("H-CARRYX-17"), st["ann_ret"] > 0, st["p_one"])
    out = [("H-CARRYX-17", sname, v, {"cell": "H30", **_pick(st), **common})]
    ex = c["excess_over_tbill"]
    v = _is(ex["ann_ret"] > 0, ex["p_one"]) if seg == "is" else _ho(prev.get("H-CARRYX-18"), ex["ann_ret"] > 0, ex["p_one"])
    out.append(("H-CARRYX-18", sname, v, {"cell": "H30", **_pick(ex), "net": _pick(st)}))
    exs = {k: a["cells"][k][S]["excess_over_tbill"]["ann_ret"] for k in a["cells"]}
    pn = c.get("per_name", {})
    both = all(x > 0 for x in exs.values())
    breadth = pn.get("names", 0) > 0 and pn["positive"] / pn["names"] > 0.5 and (pn.get("binom_p_one") or 1) < 0.05
    if both and breadth:
        v = "supports" if seg == "is" or prev.get("H-CARRYX-19") == "supports" else "inconclusive"
    elif all(x <= 0 for x in exs.values()):
        v = "contradicts"
    else:
        v = "inconclusive"
    out.append(("H-CARRYX-19", sname, v, {"excess_ann_by_cell": exs, "per_name": {k: pn.get(k) for k in ("names", "positive", "binom_p_one")}}))
    pg = bk["20_altwide_v1c"]["paired_gain"][S]
    if seg == "is":
        v = "supports" if (pg["gain"] > 0 and pg["p_gain_le0"] < 0.15) else ("contradicts" if (pg["gain"] < 0 and pg["p_gain_le0"] > 0.95) else "inconclusive")
    else:
        v = "contradicts" if pg.get("gain", 0) <= 0 else ("supports" if prev.get("H-CARRYX-20") == "supports" and pg["p_gain_le0"] < 0.05 else "inconclusive")
    out.append(("H-CARRYX-20", sname, v, {"paired_gain": pg, "wf_paired_gain": bk["20_altwide_v1c"]["wf_paired_gain"][S], "window_from": "2025-01-01",
                                          "info_vs_v1c_with_tbill_third": cf.get("basis_vs_v1c_plus_tbill_third", {}).get(S),
                                          "info_v1c_tbill_third_vs_v1c": cf.get("v1c_plus_tbill_vs_v1c", {}).get(S)}))
    out.append(("D-CARRYX-3", sname, "inconclusive", {"descriptive": True, "capacity": c.get("capacity"), "squeeze": c.get("squeeze"),
                                                      "liquidations_L1": c["liquidations"], "liquidations_L0.5": a["sens"]["lev_half"][S].get("liquidations")}))
    return out
