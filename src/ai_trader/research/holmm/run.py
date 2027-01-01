"""HOLMM run (after registration): MEC-USHOL-VOLU as registered; arms carry no verdict weight.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.holmm.run   -> data/research/holmm/res.json

Refuses unless premise.json all_pass (common.gate). The registered lines are the premise's (premise_c.json); the run recomputes
them with the same seeds and records whether they are identical (if not, the premise's lines decide).
"""

from __future__ import annotations

from datetime import date, timedelta

from ai_trader.research.holopt import common as HC
from ai_trader.research.holopt import stats as HS
from ai_trader.research.ushol import data as UD

from . import common as C
from . import data as D
from . import stats as S


def _read_val(val: dict, days, hs, cal, is_segs, seed, verdict_rule=True, with_ho=True) -> dict:
    ev = S.events(days, val, hs, cal)
    return S.read(ev, S.ordinary(val, hs, cal), is_segs, seed, verdict_rule=verdict_rule, with_ho=with_ho)


def slim(r: dict) -> dict:
    out = {}
    for p in ("IS", "HO"):
        if p in r and r[p].get("n"):
            out[p] = {k: v for k, v in r[p].items() if k not in ("per_day", "lines")}
            out[p]["sd_iid"] = r[p]["lines"]["sd_iid"]
    return out


def main() -> dict:
    pr = C.gate()
    pc = C.load("premise_c.json")
    hol_all = HC.holidays()
    hol_l = [d for d in hol_all if d >= date(2021, 1, 1)]
    hs = set(hol_all)
    cal = HC.calendar()
    names = UD.hand_holidays(2015, 2026)
    sb = D.series("BTCUSDT")
    res: dict = {"version": C.VERSION, "premise_all_pass": pr["all_pass"]}
    hid = "MEC-USHOL-VOLU"
    r = _read_val(sb["ratio"], hol_l, hs, cal, C.IS_SEGS, C.SEED)
    r["thr_equals_premise"] = bool(r["IS"]["thr"] == pc["IS"]["thr"] and r["HO"]["thr"] == pc["HO"]["thr_ho"])
    if not r["thr_equals_premise"]:
        r["IS"]["rule"] = HS.rule(r["IS"]["mean"], r["IS"]["cell_means"], r["IS"]["cnt"], pc["IS"]["thr"], C.IS_SEGS)
        r["HO"]["rule"] = HS.ho_rule(r["HO"]["mean"], r["HO"]["n"], pc["HO"]["thr_ho"]["q05"], pc["HO"]["thr_ho"]["q95"])
    va, vb = HS.two_part(r["IS"]["rule"]["pass"], r["IS"]["rule"]["contra"], r["HO"]["rule"]["pass"], r["HO"]["rule"]["fail"])
    r["verdict"] = {"llm_in_sample": va, "clean_holdout": vb}
    r["decisive_p_IS"] = max(r["IS"]["p_low_iid"], r["IS"]["p_low_placebo"])
    r["decisive_p_high_IS"] = max(r["IS"]["p_high_iid"], r["IS"]["p_high_placebo"])
    res[hid] = r
    C.log(hid, va, vb, r["IS"]["mean"], r["HO"].get("mean"))
    # ---------------------------------------------------------------- arms (no verdict weight)
    A: dict = {}
    A["decomp_rv_lr"] = _read_val(sb["rv"], hol_l, hs, cal, C.IS_SEGS, C.SEED + 500, verdict_rule=False)
    A["decomp_qv_lv"] = _read_val(sb["qv"], hol_l, hs, cal, C.IS_SEGS, C.SEED + 510, verdict_rule=False)
    A["per_trade_rv_over_n"] = _read_val(sb["per_trade"], hol_l, hs, cal, C.IS_SEGS, C.SEED + 520, verdict_rule=False)
    A["decomp_n_lv"] = _read_val(sb["n"], hol_l, hs, cal, C.IS_SEGS, C.SEED + 530, verdict_rule=False)
    se = D.series("ETHUSDT")
    A["ETH_ratio"] = _read_val(se["ratio"], hol_l, hs, cal, C.IS_SEGS, C.SEED + 540, verdict_rule=False)
    A["ETH_qv_lv"] = _read_val(se["qv"], hol_l, hs, cal, C.IS_SEGS, C.SEED + 545, verdict_rule=False)

    def sub(nm, f, seed):
        A[nm] = _read_val(sb["ratio"], [d for d in hol_l if f(d)], hs, cal, C.IS_SEGS, seed, verdict_rule=False)

    sub("monday_only", lambda d: d.weekday() == 0, C.SEED + 550)
    sub("year_end_only", lambda d: names.get(d) in ("thanksgiving", "christmas", "new_year"), C.SEED + 560)
    sub("no_year_end", lambda d: names.get(d) not in ("thanksgiving", "christmas", "new_year"), C.SEED + 570)
    # alt basket (per-coin x averaged over >= 10 coins)
    wd = D.weekdays(date(2020, 12, 1), HC.SEGS["HO"][1] + timedelta(days=35))
    bx, bn = D.basket_x(wd, hs, cal)
    rel = cal["fomc"] | cal["cpi"] | cal["nfp"]
    xmap = {d: x for d, x in bx.items() if d not in hs and d not in rel and C.seg_of(d) is not None and d >= date(2021, 1, 1)}
    ev = [{"date": d, "seg": C.seg_of(d), "wd": d.weekday(), "month": d.month, "n_matched": bn.get(d), "x": bx[d]} for d in hol_l if d in bx and C.seg_of(d)]
    A["alt_basket_ratio"] = S.read(ev, xmap, C.IS_SEGS, C.SEED + 580, verdict_rule=False)
    A["alt_basket_ratio"]["coins_median_holiday"] = float(sorted(bn.get(e["date"], 0) for e in ev)[len(ev) // 2]) if ev else None
    res["arms"] = A
    res["arms_slim"] = {k: slim(v) for k, v in A.items()}
    C.save("res.json", res)
    C.log("arms", {k: round(v["IS"]["mean"], 3) for k, v in A.items() if v.get("IS", {}).get("n")})
    return res


if __name__ == "__main__":
    main()
