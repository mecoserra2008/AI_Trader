"""CASCLONG result rows (block CASCLONG): one llm_in_sample and one clean_holdout row per id (failures included), with the
registered verdict rules, BH over the family, and the decision rule D-CASCLONG-R.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.casclong.record [--dry]
"""

from __future__ import annotations

import json
import math
import sys

from ai_trader.research.casclong import common as C
from ai_trader.research.casclong import data as D
from ai_trader.research.casclong import journal as J

OUT = D.OUT
FAMILY = ("H-CASCLONG-1", "H-CASCLONG-1F", "H-CASCLONG-1S", "H-CASCLONG-1R", "H-CASCLONG-1D", "H-CASCLONG-2", "H-CASCLONG-3",
          "H-CASCLONG-4", "H-CASCLONG-5", "H-CASCLONG-P1", "H-CASCLONG-P2", "H-CASCLONG-M1", "H-CASCLONG-M2", "H-CASCLONG-M3", "H-CASCLONG-B")


def _r(x):
    if isinstance(x, float):
        return None if not math.isfinite(x) else round(x, 5)
    if isinstance(x, dict):
        return {k: _r(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_r(v) for v in x]
    return x


def seg_v(mean, p_gt, p_lt, alpha=0.05) -> str:
    if mean is None or not math.isfinite(mean):
        return "inconclusive"
    if mean > 0 and p_gt < alpha:
        return "supports"
    if mean < 0 and p_lt < alpha:
        return "contradicts"
    return "inconclusive"


def overall(vi: str, vh: str) -> str:
    if vi == "supports" and vh == "supports":
        return "supports"
    if "contradicts" in (vi, vh):
        return "contradicts"
    return "inconclusive"


def ex_metrics(b: dict) -> dict:
    e = b.get("excess", {})
    return {"n": b.get("n"), "days": b.get("days"), "event_mean_z": b.get("event_mean"), "null_mean_z": b.get("null_mean"),
            "excess": e.get("mean"), "se": e.get("se"), "t": e.get("t"), "p_gt0": e.get("p_gt0"), "p_lt0": e.get("p_lt0"),
            "perm_p": b.get("perm_p"), "t_loc_excess": b.get("t_loc_excess", {}).get("loc")}


def build() -> tuple[list[tuple], dict]:
    st = json.load(open(OUT / "study.json", encoding="utf-8"))
    mo = json.load(open(OUT / "money.json", encoding="utf-8"))
    bk = json.load(open(OUT / "book.json", encoding="utf-8"))
    lq = json.load(open(OUT / "liqs.json", encoding="utf-8"))
    rows, p_is, p_ho, verdicts = [], {}, {}, {}

    def add(hid, vi, vh, mi, mh, note, ov=None, pis=None, pho=None):
        ov = ov or overall(vi, vh)
        verdicts[hid] = {"IS": vi, "HO": vh, "overall": ov}
        rows.append((hid, "llm_in_sample", vi, mi, note))
        rows.append((hid, "clean_holdout", vh, mh, note))
        if pis is not None:
            p_is[hid] = pis
        if pho is not None:
            p_ho[hid] = pho

    S = st["sets"]
    ev_ids = {"H-CASCLONG-1F": ("S1", "flush"), "H-CASCLONG-1S": ("S1", "squeeze"), "H-CASCLONG-1R": ("S1", "rel"),
              "H-CASCLONG-2": ("S2", "all"), "H-CASCLONG-3": ("S3", "all"), "H-CASCLONG-4": ("S4", "all"), "H-CASCLONG-5": ("S5", "all")}
    # primary
    s1 = S["S1"]
    bi, bh_ = s1["IS"]["all"], s1["HO"]["all"]
    mi, mh = ex_metrics(bi), ex_metrics(bh_)
    gates = {"cluster_p_lt_005": bi["excess"]["p_gt0"] < 0.05, "perm_p_lt_005": bi["perm_p"] < 0.05,
             "real_gt_placebo_p42": bi["excess"]["mean"] > s1["IS"]["placebo_p42"]["excess"]["mean"],
             "assets_ge2_positive": s1["IS"]["per_asset"]["positive"] >= 2}
    vi = "supports" if (bi["excess"]["mean"] > 0 and all(gates.values())) else seg_v(bi["excess"]["mean"], 1.0, bi["excess"]["p_lt0"])
    vh = seg_v(bh_["excess"]["mean"], bh_["excess"]["p_gt0"], bh_["excess"]["p_lt0"])
    mi |= {"gates": gates, "placebo_p42": ex_metrics(s1["IS"]["placebo_p42"]), "placebo_m42": ex_metrics(s1["IS"]["placebo_m42"]),
           "per_asset": {k: s1["IS"]["per_asset"][k] for k in ("assets_ge5", "positive", "share_pos", "sign_p_gt")},
           "per_year": s1["IS"]["per_year"], "unconditional_long_z": s1["IS"]["unconditional_long"]["mean"], "simple_bp": s1["IS"]["simple_bp"],
           "mde_sigma": 0.117}
    mh |= {"placebo_p42": ex_metrics(s1["HO"]["placebo_p42"]), "per_asset": {k: s1["HO"]["per_asset"][k] for k in ("assets_ge5", "positive")},
           "unconditional_long_z": s1["HO"]["unconditional_long"]["mean"], "simple_bp": s1["HO"]["simple_bp"], "mde_sigma": 0.335}
    repl = all(gates.values()) and bh_["excess"]["mean"] > 0
    add("H-CASCLONG-1", vi, vh, mi, mh, "PRIMARY. S1 Binance USD-M non-L20, DEF-P verbatim; 24h z_long minus matched random-long null; day-cluster CR1 t. "
        f"'Replicates on new assets' label: {repl}.", pis=bi["excess"]["p_gt0"], pho=bh_["excess"]["p_gt0"])
    for hid, (sid, k) in ev_ids.items():
        b_i, b_h = S[sid]["IS"][k], S[sid]["HO"][k]
        if b_i.get("n", 0) == 0:
            continue
        vi = seg_v(b_i["excess"]["mean"], b_i["excess"]["p_gt0"], b_i["excess"]["p_lt0"])
        vh = seg_v(b_h["excess"]["mean"], b_h["excess"]["p_gt0"], b_h["excess"]["p_lt0"])
        mi, mh = ex_metrics(b_i), ex_metrics(b_h)
        if k == "all":
            for seg, m in (("IS", mi), ("HO", mh)):
                o = S[sid][seg]
                m |= {"flush": ex_metrics(o["flush"]), "squeeze": ex_metrics(o["squeeze"]), "rel": ex_metrics(o["rel"]),
                      "placebo_p42": ex_metrics(o["placebo_p42"]), "placebo_m42": ex_metrics(o["placebo_m42"]),
                      "per_asset": {kk: o["per_asset"].get(kk) for kk in ("assets_ge5", "positive", "sign_p_gt")}, "per_year": o["per_year"]}
        note = {"H-CASCLONG-2": "Binance L20: venue replication, NOT clean (same assets and times as the PAYSCAN set)."}.get(hid, f"{sid} {k}.")
        add(hid, vi, vh, mi, mh, note, pis=None if hid == "H-CASCLONG-2" else b_i["excess"]["p_gt0"], pho=b_h["excess"]["p_gt0"])
    dj = st["S1_disjoint"]
    vi = seg_v(dj["IS"]["excess"]["mean"], dj["IS"]["excess"]["p_gt0"], dj["IS"]["excess"]["p_lt0"])
    vh = seg_v(dj["HO"]["excess"]["mean"], dj["HO"]["excess"]["p_gt0"], dj["HO"]["excess"]["p_lt0"])
    add("H-CASCLONG-1D", vi, vh, ex_metrics(dj["IS"]) | {"share_of_S1_events": dj["share_of_events"]}, ex_metrics(dj["HO"]),
        "S1 events > 24 h from every L20 (S0) cascade close.", pis=dj["IS"]["excess"]["p_gt0"], pho=dj["HO"]["excess"]["p_gt0"])
    # S0 replication (descriptive)
    s0 = S["S0"]
    for seg in ("IS", "HO"):
        o = s0[seg]
        m = {"descriptive": True, "contaminated": True, "all": ex_metrics(o["all"]), "flush": ex_metrics(o["flush"]), "squeeze": ex_metrics(o["squeeze"]),
             "placebo_p42": ex_metrics(o["placebo_p42"]), "placebo_m42": ex_metrics(o["placebo_m42"]), "unconditional_long_z": o["unconditional_long"]["mean"],
             "per_asset": {k: o["per_asset"].get(k) for k in ("assets_ge5", "positive", "sign_p_gt")}, "per_year": o["per_year"], "simple_bp": o["simple_bp"]}
        rows.append(("D-CASCLONG-0", "llm_in_sample" if seg == "IS" else "clean_holdout", "inconclusive", m,
                     "Descriptive replication on the PAYSCAN set (contaminated in both segments; never evidence)."))
    # payer
    pay = st["payer_S1"]
    pi_, ph_ = pay["IS"]["P1"], pay["HO"]["P1"]

    def p1v(p):
        b, pg = p["coef"][1], p["p_gt0"][1]
        return seg_v(b, pg, 1 - pg), {"n": p["n"], "clusters": p["clusters"], "slope_per_sd": b, "t": p["t"][1], "p_gt0": pg, "intercept": p["coef"][0]}
    vi, mi = p1v(pi_)
    vh, mh = p1v(ph_)
    mi["terciles"], mh["terciles"] = pay["IS"].get("P1_terciles"), pay["HO"].get("P1_terciles")
    add("H-CASCLONG-P1", vi, vh, mi, mh, "Flush rebound on event-bar net taker selling share (Binance 1m taker flow), S1.", pis=pi_["p_gt0"][1], pho=ph_["p_gt0"][1])

    def p2(seg):
        a, b = pay[seg]["squeeze_imb_post"]["excess"], pay[seg]["squeeze_doi_post"]["excess"]
        ok = a["mean"] > 0 and a["p_gt0"] < 0.05 and b["mean"] < 0 and b["p_lt0"] < 0.05
        con = (a["mean"] < 0 and a["p_lt0"] < 0.05) or (b["mean"] > 0 and b["p_gt0"] < 0.05)
        v = "supports" if ok else ("contradicts" if con else "inconclusive")
        return v, {"imb_post_excess": a["mean"], "imb_t": a["t"], "imb_p_gt0": a["p_gt0"], "doi_post_excess": b["mean"], "doi_t": b["t"],
                   "doi_p_lt0": b["p_lt0"], "n": pay[seg]["squeeze_imb_post"]["n"],
                   "flush_imb_post_excess": pay[seg]["flush_imb_post"]["excess"]["mean"], "flush_imb_t": pay[seg]["flush_imb_post"]["excess"]["t"],
                   "flush_doi_post_excess": pay[seg]["flush_doi_post"]["excess"]["mean"], "flush_doi_t": pay[seg]["flush_doi_post"]["excess"]["t"],
                   "desc": pay[seg]["desc"]}, max(a["p_gt0"], b["p_lt0"])
    vi, mi, pi2 = p2("IS")
    vh, mh, ph2 = p2("HO")
    add("H-CASCLONG-P2", vi, vh, mi, mh, "Squeezes: post-event 24h net taker flow (> null) AND OI change (< null), S1; both legs required.", pis=pi2, pho=ph2)
    for seg in ("IS", "HO"):
        m = {"descriptive": True, "S1": pay[seg]["desc"], "S2": st["payer_S2"][seg]["desc"],
             "S2_P1_slope": st["payer_S2"][seg]["P1"]["coef"][1], "S2_P1_t": st["payer_S2"][seg]["P1"]["t"][1]}
        if seg == "HO":
            m["recorded_liquidations"] = lq
        rows.append(("D-CASCLONG-P", "llm_in_sample" if seg == "IS" else "clean_holdout", "inconclusive", m, "Payer tables (descriptive)."))
    # monetisation
    for hid, mdl in (("H-CASCLONG-M1", "M1"), ("H-CASCLONG-M2", "M2"), ("H-CASCLONG-M3", "M3")):
        a, b = mo["S1"][mdl]["IS"], mo["S1"][mdl]["HO"]
        vi = seg_v(a["R"]["mean"], a["R"]["p_gt0"], a["R"]["p_lt0"])
        vh = seg_v(b["R"]["mean"], b["R"]["p_gt0"], b["R"]["p_lt0"])
        tier = a["R"]["mean"] > 0 and a["R"]["p_gt0"] < 0.15 and b["R"]["mean"] > 0
        info = {"S0_contaminated": {s: mo["S0"][mdl][s]["R"]["mean"] for s in ("IS", "HO")},
                "S2": {s: mo["S2"][mdl][s]["R"]["mean"] for s in ("IS", "HO")}}
        if mdl != "M3":
            info["S4"] = {s: mo["S4"][mdl][s]["R"]["mean"] for s in ("IS", "HO")}
        mi = {k: a[k] for k in a if k != "R"} | {"R": a["R"]["mean"], "t": a["R"]["t"], "p_gt0": a["R"]["p_gt0"], "tier3a": tier, "other_sets": info}
        mh = {k: b[k] for k in b if k != "R"} | {"R": b["R"]["mean"], "t": b["R"]["t"], "p_gt0": b["R"]["p_gt0"]}
        add(hid, vi, vh, mi, mh, f"S1 {mdl}; R at the 3.97-sigma stop; section-3a tier: {tier}.", pis=a["R"]["p_gt0"], pho=b["R"]["p_gt0"])
    # book
    vb = bk["verdict_B"]
    cis, cho = bk["compare"]["llm_in_sample"], bk["compare"]["clean_holdout"]
    mi = {"diff": vb["diff_IS"], "p_le0": vb["p_IS"], "gate": bk["gates"]["S1"], "static": cis["S1|ST|BASE"], "S0_WF": cis["S0|WF|BASE"],
          "S0_ST": cis["S0|ST|BASE"], "flush_ST": cis["S1_flush|ST|BASE"], "squeeze_ST": cis["S1_squeeze|ST|BASE"], "base_sharpe": cis["S1|WF|BASE"]["base_sharpe"],
          "dsr": bk["dsr"]}
    mh = {"diff": vb["diff_HO"], "gate_never_open": not any(bk["gates"]["S1"].values()), "static": cho["S1|ST|BASE"], "S0_WF": cho["S0|WF|BASE"],
          "flush_ST": cho["S1_flush|ST|BASE"], "squeeze_ST": cho["S1_squeeze|ST|BASE"], "base_sharpe": cho["S1|WF|BASE"]["base_sharpe"]}
    verdicts["H-CASCLONG-B"] = {"IS": vb["llm_in_sample"], "HO": vb["clean_holdout"], "overall": vb["verdict"]}
    rows.append(("H-CASCLONG-B", "llm_in_sample", vb["llm_in_sample"], mi, "Section 3a, S1 M1 stream as a 4th cluster of v1c, WF gate."))
    rows.append(("H-CASCLONG-B", "clean_holdout", vb["clean_holdout"], mh, "Section 3a; the WF gate never opened, so the HO book equals v1c."))
    p_is["H-CASCLONG-B"], p_ho["H-CASCLONG-B"] = vb["p_IS"], cho["S1|WF|BASE"]["p_le0"]
    for seg in ("IS", "HO"):
        rows.append(("D-CASCLONG-H", "llm_in_sample" if seg == "IS" else "clean_holdout", "inconclusive",
                     {"descriptive": True, **bk["hedge"][seg]} | ({"last13w": bk["hedge"]["last13w"]} if seg == "HO" else {}), "Hedge / bad-week measurement (descriptive)."))
    # BH and decision rule
    bh_is = C.bh({k: v for k, v in p_is.items() if k in FAMILY}, 0.10)
    bh_ho = C.bh({k: v for k, v in p_ho.items() if k in FAMILY}, 0.10)
    v1 = verdicts["H-CASCLONG-1"]
    tiers = [r[3].get("tier3a") for r in rows if r[0] in ("H-CASCLONG-M1", "H-CASCLONG-M2") and r[1] == "llm_in_sample"]
    fwd = (v1["overall"] == "supports" or repl) and any(tiers) and verdicts["H-CASCLONG-B"]["overall"] != "contradicts"
    rule = {"primary": v1, "replicates_on_new_assets": repl, "m_tier3a": tiers, "forward_read": fwd,
            "lead_closed": (not fwd) and (v1["overall"] != "supports"), "bh_is": bh_is, "bh_ho": bh_ho, "p_is": p_is, "p_ho": p_ho}
    rows.append(("D-CASCLONG-R", "pooled", "inconclusive", {"descriptive": True, **rule, "verdicts": verdicts},
                 "Decision rule: no forward read; the lead is closed (no further variants)." if not fwd else "Decision rule: forward read warranted."))
    return rows, {"verdicts": verdicts, "rule": rule}


def main(dry: bool = False) -> dict:
    rows, summ = build()
    (OUT / "verdicts.json").write_text(json.dumps(_r(summ), indent=1), encoding="utf-8")
    if not dry:
        for hid, seg, v, m, note in rows:
            J.record(hid, seg, v, _r(m), note=note, data="data/research/casclong/{study,money,book,liqs}.json")
    return summ


if __name__ == "__main__":
    s = main(dry="--dry" in sys.argv)
    print(json.dumps(_r(s), indent=1))
