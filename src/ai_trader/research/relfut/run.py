"""RELFUT run (block RELFUT in research/hypotheses.yaml; frozen at the premise commit). RB-1: refuses to start unless premise.json
exists with every check passed and the pinned inputs unchanged.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.relfut.run [stats]

stats -> data/research/relfut/res_relfut.json (the four measured ids per era, arms, Holm, Sidak, the later reader's dry run).

Registered verdict rule (stats module doc): per era RR (ratio of sums of z^2 pooled over the id's contracts) against thresholds from
the era's own design null (seeds premise.SEEDS, identical to the premise's: the run checks the thresholds equal premise.json's);
pass iff RR >= 1 and RR > q95; fail iff RR < q05; IS row supports iff every IS era passes, contradicts iff some IS era fails; HO
row supports iff IS supports and HO passes, contradicts iff HO fails. Month-block bootstrap bounds and the GLM are reported beside.
"""

from __future__ import annotations

import sys

from ai_trader.research.fomcx import stats as FS

from . import common as C
from . import data as DA
from . import design as DE
from . import stats as ST


def _slim(r: dict) -> dict:
    return {k: v for k, v in r.items() if k != "per_event_ratio"}


def _arm(pp: list[dict], segs, seed: int) -> dict:
    return {e: _slim(ST.ratio_rule(DE.by_seg(pp, e), 2000, seed, with_glm=False)) for e in segs}


def one(h: str, tabs: dict, thr_reg: dict, cal=None, rolls: dict | None = None, strict: dict | None = None) -> dict:
    from .premise import SEEDS

    sp = C.SPEC[h]
    cal = cal or C.calendar()
    by_kind, _ = cal
    segs = (*sp["eras"], "GAP", "HO")
    pp = DE.pairs(sp["insts"], sp["kinds"], sp["eras"], tables=tabs, cal=cal)["pairs"]
    R = {}
    for i, e in enumerate(segs):
        q = DE.by_seg(pp, e)
        r = ST.calibrated(ST.ratio_rule(q, C.N_BOOT, C.SEED + 11 + i, with_glm=True), q, SEEDS[(h, e)])
        t0 = thr_reg[e]
        r["thr_equals_premise"] = bool(abs(r["thr"]["pass_q95"] - t0["pass_q95"]) < 1e-12 and abs(r["thr"]["fail_q05"] - t0["fail_q05"]) < 1e-12)
        R[e] = r
    a_pass, a_fail = FS.eras_is({e: R[e] for e in sp["eras"]})
    va, vb = FS.two_part(a_pass, a_fail, R["HO"]["pass"], R["HO"]["fail"])
    out = {"primary": R, "verdict": {"llm_in_sample": va, "clean_holdout": vb}}
    arms: dict = {}
    s = C.SEED + 100
    arms["raw_r2"] = _arm(DE.pairs(sp["insts"], sp["kinds"], sp["eras"], value="raw", tables=tabs, cal=cal)["pairs"], segs, s + 1)
    if rolls is not None:
        arms["roll_days_dropped"] = _arm(DE.pairs(sp["insts"], sp["kinds"], sp["eras"], tables=tabs, cal=cal, drop=rolls)["pairs"], segs, s + 2)
    if strict is not None:
        arms["strict_qa_volume0_flat_dropped"] = _arm(DE.pairs(sp["insts"], sp["kinds"], sp["eras"], tables=strict, cal=cal)["pairs"], segs, s + 11)
    for inst in sp["insts"]:
        arms[f"only_{inst}"] = _arm([p for p in pp if p["inst"] == inst], segs, s + 3)
    if h != "REP-FOMCDAY-ZN":
        for k in ("cpi", "nfp"):
            ev = set(by_kind[k])
            arms[f"{k}_only"] = _arm([p for p in pp if p["event"] in ev], segs, s + 4)
    if h in ("MEC-RELDAY-ZN", "REP-FOMCDAY-ZN"):
        arms["day_after"] = _arm(DE.pairs(sp["insts"], sp["kinds"], sp["eras"], value="next", tables=tabs, cal=cal)["pairs"], segs, s + 5)
    if h == "MEC-RELDAY-ZN":
        arms["TLT_IEF_close_to_close"] = _arm(DE.pairs(C.CASH_BONDS, sp["kinds"], sp["eras"], tables=tabs, cal=cal)["pairs"], segs, s + 6)
    if h == "REP-FOMCDAY-ZN":
        rel = set(by_kind["cpi"]) | set(by_kind["nfp"])
        arms["without_cpi_nfp_same_day"] = _arm([p for p in pp if p["event"] not in rel], segs, s + 7)
        evu = sorted(set(by_kind["fomc"]) | set(C.unscheduled_bars()))
        arms["with_unscheduled_bars"] = _arm(DE.pairs(sp["insts"], sp["kinds"], sp["eras"], tables=tabs, cal=cal, events=evu)["pairs"], segs, s + 12)
    if h == "MEC-RELDAY-FXM":
        arms["fx_only"] = _arm([p for p in pp if p["inst"] in C.FX_ONLY], segs, s + 8)
        arms["metals_only"] = _arm([p for p in pp if p["inst"] in C.METALS], segs, s + 9)
        arms["CL_energy_placebo"] = _arm(DE.pairs(C.ENERGY, sp["kinds"], sp["eras"], tables=tabs, cal=cal)["pairs"], segs, s + 10)
    for e in segs:
        arms[f"per_event_ratio_{e}"] = R[e]["per_event_ratio"]
    out["arms"] = arms
    for e in segs:
        R[e].pop("per_event_ratio", None)
    return out


def stats() -> dict:
    pr = C.gate()
    thr = pr["thresholds"]
    cal = C.calendar()
    tabs = {s: DA.table(s) for s in (*C.FUTURES, *C.CASH_BONDS)}
    rolls = {s: DA.roll_dates(s) for s in C.FUTURES}
    strict = {s: DA.table(s, strict=True) for s in C.FUTURES}
    res: dict = {"premise_power": pr["power"]}
    for h in C.IDS:
        res[h] = one(h, tabs, thr[h], cal, rolls, strict)
        C.log(h, res[h]["verdict"], {e: (round(r["rr"], 3), r["pass"], r["fail"]) for e, r in res[h]["primary"].items()})
    p = {h: max(res[h]["primary"][e]["p_cal"] for e in C.SPEC[h]["eras"]) for h in C.IDS}
    res["holm_IS"] = {"p": p, "holm": C.holm(p)}
    n = {"FORECAST": C.n_trials("FORECAST"), "PROGRAM": C.n_trials("PROGRAM")}
    res["n_trials"] = n
    res["sidak_IS"] = {h: {k: C.sidak(p[h], v) for k, v in n.items()} for h in C.IDS}
    res["thr_equals_premise_all"] = all(res[h]["primary"][e]["thr_equals_premise"] for h in C.IDS for e in res[h]["primary"])
    from . import later as LA

    lr = LA.read(dry_run=True)
    hz = res["MEC-RELDAY-ZN"]["primary"]["HO"]["rr"]
    res["later_reader_dry_run_HO"] = {"rr": lr["rule"]["rr"], "equals_primary_HO": bool(abs(lr["rule"]["rr"] - hz) < 1e-12),
                                      "verdict": lr["verdict"], "thr": lr["thr"]}
    C.save("res_relfut.json", res)
    C.log("holm", res["holm_IS"], "thr_equal", res["thr_equals_premise_all"], "later dry", res["later_reader_dry_run_HO"]["equals_primary_HO"])
    return res


if __name__ == "__main__":
    for s in sys.argv[1:] or ["stats"]:
        {"stats": stats}[s]()
