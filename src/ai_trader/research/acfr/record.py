"""ACFR verdicts by the registered rules (research/hypotheses.yaml block ACFR, 99335a1) from res/*.json; optional --record
appends rows through ai_trader.research.hypotheses.record.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.acfr.record [--record]   -> res/verdicts.json
"""

from __future__ import annotations

import json
import sys

import numpy as np

from ai_trader.research.acfr import data as D

RES = D.OUT / "res"
SEGS = ("llm_in_sample", "clean_holdout")
DATA = ("Binance USD-M 1m klines (data/research/relx/binance_klines_1m, 2021-01..2026-12-19) -> 5m..1d bars, A20 "
        "(8 MODX crypto + 12 universe-L); filtered PIT regime labels; src/ai_trader/research/acfr; data/research/acfr/res")


def holm(p: dict) -> dict:
    from ai_trader.research.modx.harness import holm as h

    return h(p)


def J(name):
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def pooled(v_is: str, v_ho: str) -> str:
    if v_is == "contradicts" or v_ho == "contradicts":
        return "contradicts"
    if v_is == "supports" and v_ho == "supports":
        return "supports"
    return "inconclusive"


def h1(p1) -> dict:
    out = {}
    for seg in SEGS:
        tot, ok, fails = 0, 0, []
        for key, tab in p1["acf"].items():
            fq, se = key.split("|")
            if se not in ("absr", "lrv"):
                continue
            for val, c in tab[seg].items():
                if val.startswith("all") or val.startswith("g1"):
                    continue
                if c["n"][0] < 2000:
                    continue
                for stat, est, sd in (("rho1", c["rho"][0], c["se_dk"][0]), ("q20", c["q20"], c["q20_se"])):
                    if est is None or sd is None or not np.isfinite(est):
                        continue
                    tot += 1
                    if est - 1.96 * sd > 0:
                        ok += 1
                    else:
                        fails.append(f"{key}|{val}|{stat}:{est:.3f}+-{sd:.3f}")
        share = ok / max(tot, 1)
        out[seg] = {"cells": tot, "pass": ok, "share": share, "fails": fails[:30],
                    "verdict": "supports" if share >= 0.95 else ("contradicts" if share < 0.5 else "inconclusive")}
    return out


def family_rule(p1, cells: list[str], sim: dict | None, sim_fams: tuple[str, ...] = ()) -> dict:
    """Holm over IS Wald p; HO: IS-largest contrast one-sided in the IS direction."""
    pis = {}
    info = {}
    for c in cells:
        t = p1["tests"].get(c)
        if t is None:
            continue
        pis[c] = t["wald_IS"]["p"]
        info[c] = {"wald_IS_p": t["wald_IS"]["p"], "pair": t["pair"], "diff_IS": t["contrast_IS"]["diff"],
                   "z_IS": t["contrast_IS"]["z"], "diff_HO": (t["contrast_HO"] or {}).get("diff"),
                   "p_HO_gt0": (t["contrast_HO"] or {}).get("p_gt0"), "values": t["values"],
                   "boot_IS": t.get("boot_IS"), "boot_IS_block20": t.get("boot_IS_block20")}
        fq, se, fam, stat = c.split("|")
        if sim and fam in sim_fams:
            k = f"acf_{fq}_{fam}_{stat}_maxdiff"
            p95 = sim["summary"].get(k, {}).get("p95")
            info[c]["sim_p95"] = p95
            info[c]["beyond_sim"] = bool(p95 is not None and abs(t["contrast_IS"]["diff"]) > p95)
    hp = holm(pis)
    passing = [c for c in pis if hp[c] < 0.05 and info[c].get("beyond_sim", True)]
    ho_ok = [c for c in passing if info[c]["p_HO_gt0"] is not None and info[c]["diff_HO"] > 0 and info[c]["p_HO_gt0"] < 0.05]
    any_raw = any(v < 0.05 for v in pis.values())
    v_is = "supports" if passing else ("contradicts" if not any_raw else "inconclusive")
    v_ho = "supports" if ho_ok else ("inconclusive" if passing or any_raw else "contradicts")
    for c in info:
        info[c]["holm_IS"] = hp.get(c)
    return {"n_cells": len(pis), "passing_IS": passing, "passing_HO": ho_ok, "verdict_IS": v_is, "verdict_HO": v_ho,
            "cells": info}


def main(rec: bool = False) -> dict:
    p1 = J("p1.json")
    sim = J("sim.json")
    V = {}
    if p1:
        V["H-ACFR-1"] = h1(p1)
        c2 = [f"{fq}|lrv|{f}|{s}" for fq in ("1h", "4h") for f in ("g2", "g3", "g4", "g5", "g6", "g7") for s in ("rho1", "q20")
              if not (f == "g6" and fq == "4h")]
        V["H-ACFR-2"] = family_rule(p1, c2, sim, ("g2", "g3"))
        c3 = [f"{fq}|z|{f}|{s}" for fq in ("5m", "15m", "1h", "4h", "1d") for f in ("g2", "g3", "g4", "g5", "g6", "g7")
              for s in ("rho1", "q5") if not (f == "g6" and fq in ("4h", "1d"))]
        V["H-ACFR-3"] = family_rule(p1, c3, None)
        V["H-ACFR-5"] = h5()
    lb = J("lebaron.json")
    if lb:
        V["H-ACFR-4"] = h4(lb)
    p2 = J("p2.json")
    if p2:
        V["H-ACFR-6"] = h6(p2, sim)
        V["H-ACFR-7"] = h7(p2)
    p3 = J("p3vol.json")
    if p3:
        V["H-ACFR-8"] = h8(p3)
    rets = {fq: J(f"p3ret_{fq}.json") for fq in ("5m", "15m", "1h", "4h")}
    if all(rets.values()):
        V["H-ACFR-9"] = h9(rets)
    for k, f in (("H-ACFR-10", "p4_s1.json"), ("H-ACFR-11", "p4_voltarget.json"), ("H-ACFR-12", "p4_vrp.json")):
        r = J(f)
        if r is not None:
            V[k] = r
    (RES / "verdicts.json").write_text(json.dumps(V, default=float, indent=1), encoding="utf-8")
    if rec:
        record_all(V)
    return V


def h5() -> dict:
    from ai_trader.research.acfr import p1_analyse as A
    from ai_trader.research.acfr import stats as S

    cells, pis = {}, {}
    for fq in ("5m", "15m", "1h", "4h"):
        d = A.load(fq, "f_ds")
        vals = [str(v) for v in d["values"]]
        for nm, (a, b) in (("g2_high-low", ("g2:2", "g2:0")), ("g7_trend-flat", ("g7:1", "g7:0"))):
            ia, ib = vals.index(a), vals.index(b)
            r = {}
            for seg in SEGS:
                ca = A.stat_cell(d, ia, seg, [1], A.LAG_RET)
                cb = A.stat_cell(d, ib, seg, [1], A.LAG_RET)
                r[seg] = {**S.contrast(ca["q"], cb["q"], ca["psi"], cb["psi"], A.LAG_RET), "rho_a": ca["q"], "rho_b": cb["q"]}
                qa = A.stat_cell(d, ia, seg, list(range(1, 6)), A.LAG_RET)
                qb = A.stat_cell(d, ib, seg, list(range(1, 6)), A.LAG_RET)
                r[seg]["q5_diff"] = qa["q"] - qb["q"]
            cells[f"{fq}|{nm}"] = r
            pis[f"{fq}|{nm}"] = r[SEGS[0]]["p_gt0"]
    hp = holm(pis)
    pas = [c for c in pis if hp[c] < 0.05]
    ho = [c for c in pas if cells[c][SEGS[1]]["p_gt0"] < 0.05]
    allneg = all(cells[c][SEGS[0]]["diff"] < 0 for c in cells)
    v_is = "supports" if pas else ("contradicts" if allneg else "inconclusive")
    v_ho = "supports" if ho else ("contradicts" if all(cells[c][SEGS[1]]["diff"] < 0 for c in cells) and allneg else "inconclusive")
    return {"cells": cells, "holm_IS": hp, "verdict_IS": v_is, "verdict_HO": v_ho}


def h4(lb) -> dict:
    pis = {fq: lb["z"][fq]["llm_in_sample"]["c_p_lt0"] for fq in lb["z"] if "llm_in_sample" in lb["z"][fq]}
    hp = holm(pis)
    pas = [f for f in pis if hp[f] < 0.05]
    ho = [f for f in pas if lb["z"][f].get("clean_holdout", {}).get("c_p_lt0", 1) < 0.05]
    opp = [f for f in pis if lb["z"][f]["llm_in_sample"]["c_p_gt0"] < 0.05]
    v_is = "supports" if pas else ("contradicts" if len(opp) >= 3 else "inconclusive")
    opp_ho = [f for f in pis if lb["z"][f].get("clean_holdout", {}).get("c_p_gt0", 1) < 0.05]
    v_ho = "supports" if ho else "inconclusive"
    return {"holm_IS": hp, "opposite_IS": opp, "opposite_HO": opp_ho, "verdict_IS": v_is, "verdict_HO": v_ho,
            "c": {f: {s: (lb["z"][f].get(s, {}).get("beta", [None] * 4)[2], lb["z"][f].get(s, {}).get("t", [None] * 4)[2])
                      for s in SEGS} for f in lb["z"]}}


def h6(p2, sim) -> dict:
    cells, pis = {}, {}
    for grid, fams in (("daily_origin", ("g2", "g7", "g3", "g4")), ("hourly_origin", ("g2", "g3", "g4", "g5", "g6", "g7"))):
        for f in fams:
            r = p2[grid].get(f, {})
            if "R_IS" not in r:
                continue
            key = f"{grid}|{f}"
            nm = "daily" if grid.startswith("daily") else "hourly"
            p95 = sim["summary"].get(f"H_{nm}_{f}_R", {}).get("p95") if sim else None
            bi, bh = r["boot"]["llm_in_sample"], r["boot"]["clean_holdout"]
            cells[key] = {"R_IS": r["R_IS"], "H_IS": r["llm_in_sample"]["H"], "H_HO": r["clean_holdout"]["H"], "pair": r["pair"],
                          "boot_IS": bi, "boot_HO": bh, "sim_p95": p95,
                          "beyond_sim": bool(p95 is not None and r["R_IS"] > p95)}
            pis[key] = bi["p_two"] if bi["p_two"] is not None else 1.0
    hp = holm(pis)
    pas = [c for c in cells if cells[c]["R_IS"] >= 0.05 and hp[c] < 0.05 and cells[c]["beyond_sim"]]
    ho = [c for c in pas if (cells[c]["boot_HO"]["diff"] or -1) > 0 and (cells[c]["boot_HO"]["p_gt0"] or 1) < 0.05]
    con = all(cells[c]["R_IS"] < 0.05 and not cells[c]["beyond_sim"] for c in cells)
    for c in cells:
        cells[c]["holm_IS"] = hp[c]
    return {"cells": cells, "passing_IS": pas, "passing_HO": ho, "verdict_IS": "supports" if pas else ("contradicts" if con else "inconclusive"),
            "verdict_HO": "supports" if ho else ("contradicts" if con else "inconclusive")}


def h7(p2) -> dict:
    r = {seg: p2["monthly"][seg]["d_lw"] for seg in SEGS}
    ris = r[SEGS[0]]
    pis = {"share_high": ris["p_two"][0], "share_trend": ris["p_two"][1]}
    hp = holm(pis)
    pas = [k for i, k in enumerate(("share_high", "share_trend")) if hp[k] < 0.05]
    ho = []
    for i, k in enumerate(("share_high", "share_trend")):
        if k in pas and "b" in r[SEGS[1]]:
            sgn = np.sign(ris["b"][i])
            pho = r[SEGS[1]]["p_gt0"][i] if sgn > 0 else r[SEGS[1]]["p_lt0"][i]
            if np.sign(r[SEGS[1]]["b"][i]) == sgn and pho < 0.05:
                ho.append(k)
    con = all(abs(t) < 1 for t in ris["t"])
    return {"d_lw": r, "holm_IS": hp, "verdict_IS": "supports" if pas else ("contradicts" if con else "inconclusive"),
            "verdict_HO": "supports" if ho else ("contradicts" if con else "inconclusive"),
            "others": {seg: {k: p2["monthly"][seg][k] for k in ("d_gph", "H", "d_lw_abs")} for seg in SEGS},
            "dispersion": p2["dispersion"]}


def h8(p3) -> dict:
    out = {}
    for seg in SEGS:
        pis, tt, rf = {}, {}, {}
        for h in ("1", "4", "24"):
            r = p3[h].get(seg)
            if r is None:
                continue
            d = r["dm"]["q:V2_g2-HAR_log"]
            pis[h] = d["p_lt0"]
            tt[h] = d["t"]
            rf[h] = r["dm"]["q:V2_g2-RFSV"]
        hp = holm(pis)
        win = [h for h in pis if hp[h] < 0.05 and tt[h] < 0]
        sup = len(win) >= 2 and all(t <= 2 for t in tt.values()) and any(rf[h]["t"] < 0 and rf[h]["p_lt0"] < 0.05 for h in win)
        con = all(p3[h][seg]["dm"]["q:V2_g2-HAR_log"]["mean"] >= 0 for h in pis)
        out[seg] = {"holm": hp, "t": tt, "vs_rfsv": {h: (rf[h]["mean"], rf[h]["t"]) for h in rf},
                    "verdict": "supports" if sup else ("contradicts" if con else "inconclusive")}
    return out


def h9(rets) -> dict:
    pis, cells = {}, {}
    for fq, r in rets.items():
        for seg in SEGS:
            pass
        dis = r["segments"]["llm_in_sample"]["dm"]
        dho = r["segments"]["clean_holdout"]["dm"]
        for k, v in dis.items():
            if not k.startswith("se:C1_") or not k.split("-")[0].endswith("_p1"):
                continue
            nm = k.split(":")[1].split("-")[0]
            key = f"{fq}|{nm}"
            pis[key] = v.get("p_lt0", 1.0)
            cells[key] = {"IS": v, "HO": dho.get(k), "brier_IS": dis.get(f"brier_platt:{nm}-base"),
                          "brier_HO": dho.get(f"brier_platt:{nm}-base"),
                          "r2_IS": r["segments"]["llm_in_sample"]["oos_r2"].get(nm),
                          "r2_HO": r["segments"]["clean_holdout"]["oos_r2"].get(nm),
                          "r2_U1_IS": r["segments"]["llm_in_sample"]["oos_r2"].get("U1p1"),
                          "r2_U1_HO": r["segments"]["clean_holdout"]["oos_r2"].get("U1p1")}
    hp = holm(pis)
    pas = [c for c in pis if hp[c] < 0.05 and cells[c]["IS"]["mean"] < 0]
    sup = [c for c in pas if (cells[c]["HO"] or {}).get("p_lt0", 1) < 0.05 and (cells[c]["brier_IS"] or {}).get("mean", 1) < 0
           and (cells[c]["brier_HO"] or {}).get("mean", 1) < 0]
    raw = [c for c in pis if pis[c] < 0.05 and cells[c]["IS"]["mean"] < 0]
    for c in cells:
        cells[c]["holm_IS"] = hp[c]
    return {"n_cells": len(pis), "passing_IS": pas, "supports_cells": sup, "raw_IS": raw, "cells": cells,
            "verdict_IS": "supports" if pas else ("contradicts" if not raw else "inconclusive"),
            "verdict_HO": "supports" if sup else "inconclusive"}


def record_all(V: dict) -> None:
    from ai_trader.research.hypotheses import record

    def rec3(hid, v_is, v_ho, m_is, m_ho, note):
        record(hid, SEGS[0], v_is, m_is, note=note, data=DATA)
        record(hid, SEGS[1], v_ho, m_ho, note=note, data=DATA)
        record(hid, "pooled", pooled(v_is, v_ho), {"llm_in_sample": v_is, "clean_holdout": v_ho}, note="pooled per protocol", data=DATA)

    notes = json.loads((RES / "notes.json").read_text(encoding="utf-8")) if (RES / "notes.json").exists() else {}
    for hid, r in V.items():
        n = notes.get(hid, "")
        if hid == "H-ACFR-1":
            rec3(hid, r[SEGS[0]]["verdict"], r[SEGS[1]]["verdict"], r[SEGS[0]], r[SEGS[1]], n)
        elif hid == "H-ACFR-8":
            rec3(hid, r[SEGS[0]]["verdict"], r[SEGS[1]]["verdict"], r[SEGS[0]], r[SEGS[1]], n)
        elif hid in ("H-ACFR-10", "H-ACFR-11", "H-ACFR-12"):
            vi = r.get("verdict", {}).get("IS", "inconclusive")
            vh = r.get("verdict", {}).get("HO", "inconclusive")
            rec3(hid, vi, vh, {k: v for k, v in r.items() if k not in ("HO",)}, r.get("HO", {"note": r.get("note")}), n)
        else:
            slim = {k: v for k, v in r.items() if k not in ("cells",)}
            if "cells" in r:
                slim["cells_top"] = dict(sorted(r["cells"].items(), key=lambda kv: kv[1].get("holm_IS", 1) or 1)[:8])
            rec3(hid, r["verdict_IS"], r["verdict_HO"], slim, slim, n)


if __name__ == "__main__":
    main("--record" in sys.argv)
