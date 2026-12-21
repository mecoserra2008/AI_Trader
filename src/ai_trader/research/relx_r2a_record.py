"""RELX-R2a verdicts, batch-wide multiplicity view, report and result rows (registered c2fbbe6).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.relx_r2a_record verdicts      -> data/research/relx_r2a/verdicts.json
    ... report                                                                                  -> research/reports/relx_r2a_2026-12-21.md
    ... record                                                                                  (run under governor lock results)
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime

import numpy as np

from ai_trader.research import relx_r2a_data as R
from ai_trader.research import relx_r2a_stats as S

RES = R.OUT / "res"
REPORT = R.ROOT / "research" / "reports" / "relx_r2a_2026-12-21.md"
M = {1: 6, 2: 4, 3: 1, 4: 2, 5: 2, 7: 2, 8: 1, 9: 6, 10: 2, 11: 2, 12: 2, 13: 2, 14: 2, 15: 2, 16: 4, 18: 1, 19: 2, 20: 2, 21: 2, 22: 1}
TITLES = {}


def load(hid: str) -> dict | None:
    p = RES / f"{hid}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def fnum(x, d=3):
    try:
        if x is None or not np.isfinite(float(x)):
            return "n/a"
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if x != 0 and (abs(x) < 10 ** -d or abs(x) >= 1e5):
        return f"{x:.2e}"
    return f"{x:.{d}f}"


def ho_p(cell: dict) -> tuple[float, float]:
    h = cell.get("HO", {})
    if cell.get("sign", 1) == 0:
        ise = cell.get("IS", {}).get("est", np.nan)
        if not np.isfinite(ise):
            return np.nan, np.nan
        return (h.get("p_pos", np.nan), h.get("p_neg", np.nan)) if ise > 0 else (h.get("p_neg", np.nan), h.get("p_pos", np.nan))
    return h.get("p", np.nan), h.get("p_opp", np.nan)


def rel_verdict(n: int, o: dict) -> dict:
    cells = [c for c in o["cells"] if c.get("claim") and "IS" in c]
    m = M[n]
    p_is = np.array([c["IS"].get("p", np.nan) for c in cells], float)
    p_opp = np.array([c["IS"].get("p_opp", np.nan) if c.get("sign", 1) != 0 else np.nan for c in cells], float)
    adj = S.holm_m(np.nan_to_num(p_is, nan=1.0), m)
    adj_opp = S.holm_m(np.nan_to_num(p_opp, nan=1.0), m)
    for c, a, ao in zip(cells, adj, adj_opp):
        c["IS"]["p_holm"] = float(a)
        c["IS"]["p_opp_holm"] = float(ao)
        hp, hpo = ho_p(c)
        c["HO"] = c.get("HO", {})
        c["HO"]["p_dir"], c["HO"]["p_dir_opp"] = hp, hpo
    is_sup = bool(len(cells) and np.all(adj < 0.05))
    is_con = bool(np.any(adj_opp < 0.05))
    ho_pass = [c["HO"]["p_dir"] < 0.05 if np.isfinite(c["HO"]["p_dir"]) else False for c in cells]
    ho_opp = [c["HO"]["p_dir_opp"] < 0.05 if np.isfinite(c["HO"]["p_dir_opp"]) else False for c in cells]
    ho_v = "supports" if (cells and all(ho_pass)) else ("contradicts" if any(ho_opp) else "inconclusive")
    is_v = "supports" if is_sup else ("contradicts" if is_con else "inconclusive")
    overall = "supports" if (is_v == "supports" and ho_v == "supports") else ("contradicts" if is_v == "contradicts" else "inconclusive")
    return {"IS": is_v, "HO": ho_v, "overall": overall, "cells": cells}


def h6_verdict(o: dict) -> dict:
    c = o["criteria"]
    is_ok = c["1h_IS"]["all_ok"] and c["1d_IS"]["all_ok"]
    ho_ok = c["1h_HO"]["all_ok"] and c["1d_HO"]["all_ok"]
    contra = c["1h_IS"]["contra"] or c["1d_IS"]["contra"]
    is_v = "supports" if is_ok else ("contradicts" if contra else "inconclusive")
    ho_v = "supports" if ho_ok else ("contradicts" if (c["1h_HO"]["contra"] or c["1d_HO"]["contra"]) else "inconclusive")
    overall = "supports" if is_ok and ho_ok else ("contradicts" if contra else "inconclusive")
    return {"IS": is_v, "HO": ho_v, "overall": overall, "cells": []}


def h17_verdict(o: dict) -> dict:
    per = {}
    for c in o["cells"]:
        f = c["filter"]
        isp, hop = c["IS"]["p"], c["HO"]["p"]
        c["is_pass"] = bool(np.isfinite(isp) and isp < 0.05)
        c["is_contra"] = bool(np.isfinite(c["IS"]["p_opp"]) and c["IS"]["p_opp"] < 0.05)
        c["ho_pass"] = bool(c["is_pass"] and np.isfinite(hop) and hop < 0.05)
        per.setdefault(f, []).append(c)
    fv = {}
    for f, cs in per.items():
        is_s = any(c["is_pass"] for c in cs) and not any(c["is_contra"] for c in cs)
        ho_s = is_s and any(c["ho_pass"] for c in cs)
        con = any(c["is_contra"] for c in cs) and not any(c["is_pass"] for c in cs)
        fv[f] = {"IS": "supports" if is_s else ("contradicts" if con else "inconclusive"), "HO": "supports" if ho_s else "inconclusive",
                 "overall": "supports" if (is_s and ho_s) else ("contradicts" if con else "inconclusive")}
    is_v = "supports" if any(v["IS"] == "supports" for v in fv.values()) else (
        "contradicts" if all(v["IS"] == "contradicts" for v in fv.values()) else "inconclusive")
    ho_v = "supports" if any(v["overall"] == "supports" for v in fv.values()) else "inconclusive"
    overall = "supports" if ho_v == "supports" else ("contradicts" if is_v == "contradicts" else "inconclusive")
    return {"IS": is_v, "HO": ho_v, "overall": overall, "filters": fv, "cells": o["cells"]}


def verdicts() -> dict:
    out = {}
    allp = []
    for n in range(1, 23):
        hid = f"H-RELX-{n}"
        o = load(hid)
        if o is None:
            out[hid] = {"IS": "not run", "HO": "not run", "overall": "not run"}
            continue
        if n == 6:
            v = h6_verdict(o)
        elif n == 17:
            v = h17_verdict(o)
            for c in v["cells"]:
                allp.append((hid, c["cell"], c["IS"]["p"]))
        else:
            v = rel_verdict(n, o)
            for c in v["cells"]:
                allp.append((hid, c["cell"], c["IS"].get("p", np.nan)))
        out[hid] = v
    ps = np.array([np.nan_to_num(p, nan=1.0) for _, _, p in allp])
    by = S.by_adjust(ps)
    hb = S.holm(ps)
    out["_batch"] = [{"id": h, "cell": c, "p": float(p), "p_by": float(b), "p_holm": float(hh)} for (h, c, p), b, hh in zip(allp, by, hb)]
    (R.OUT / "verdicts.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out


def compact(cell: dict, seg: str) -> dict:
    d = cell.get(seg, {})
    keys = ("est", "se", "lo", "hi", "z", "p", "p_holm", "p_dir", "n", "est_cont", "p_stepm_mean", "p_stepm_cont")
    return {k: d[k] for k in keys if k in d and not isinstance(d[k], (dict, list))}


def record() -> None:
    from ai_trader.research.hypotheses import record as rec

    V = json.loads((R.OUT / "verdicts.json").read_text(encoding="utf-8"))
    data = ("RELX-R2a (registered c2fbbe6): universe C (TRX / TRB: 23 majors 2021-24 survivors + DCX PIT T1-T3 2025+), lake 1h / "
            "VOLTF 5m / DCX k5-k1 / ALTWK 15m bars, TRX C 4h / 1d, lake + ALTWK 4h OI, funding, lake ls_ratio (23 majors), flow_1m HO; "
            "edge 2026-12-18 21:00 UTC")
    for n in range(1, 23):
        hid = f"H-RELX-{n}"
        v = V[hid]
        if v["IS"] == "not run":
            continue
        for seg, key in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
            metrics = {"overall": v["overall"], "cells": {c["cell"]: compact(c, key) for c in v.get("cells", [])}}
            if n == 6:
                o = load(hid)
                metrics["criteria"] = {k: {kk: vv for kk, vv in c.items() if not isinstance(vv, (dict, list))} for k, c in o["criteria"].items()
                                       if k.endswith(key)}
            if n == 17:
                metrics["filters"] = v["filters"]
            note = "relationship test (R2), not a trading result; Holm within hypothesis, batch BY in report"
            rec(hid, seg, v[key], metrics, note=note, data=data)
    print("recorded")


# ------------------------------------------------------------------ report


def table(rows: list[list], head: list[str]) -> str:
    s = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
    for r in rows:
        s += "| " + " | ".join(str(x) for x in r) + " |\n"
    return s


def report(extra: str = "") -> str:
    import yaml

    V = json.loads((R.OUT / "verdicts.json").read_text(encoding="utf-8"))
    reg = yaml.safe_load((R.ROOT / "research" / "hypotheses.yaml").read_text(encoding="utf-8"))["hypotheses"]
    L = ["# RELX-R2a: relationship map, batch 1 (2026-12-21)\n",
         "Registered c2fbbe6 (H-RELX-1..22 from the f0d929f draft + dated operational clarifications, before any statistic). "
         "Relationship tests (stage R2): effect sizes, CIs and verdicts; nothing here is a trading result. "
         "Segments: llm_in_sample (IS) < 2026-07-01 <= clean_holdout (HO); data edge 2026-12-18 21:00 UTC.\n"]
    L.append(extra)
    rows = []
    for n in range(1, 23):
        hid = f"H-RELX-{n}"
        v = V[hid]
        key = ""
        cs = v.get("cells", [])
        if cs and n not in (6, 17):
            c = cs[0]
            key = f"{c['cell']}: IS {fnum(c['IS'].get('est'), 4)} [{fnum(c['IS'].get('lo'), 4)}, {fnum(c['IS'].get('hi'), 4)}] / HO {fnum(c.get('HO', {}).get('est'), 4)}"
        rows.append([hid, reg[hid]["title"], v["IS"], v["HO"], v["overall"], key])
    L.append("## Verdict table\n")
    L.append(table(rows, ["id", "title", "IS", "HO", "overall", "first cell: estimate [95% CI]"]))
    b = V["_batch"]
    n_by = sum(1 for x in b if x["p_by"] < 0.05)
    n_h = sum(1 for x in b if x["p_holm"] < 0.05)
    L.append(f"\n## Batch-wide multiplicity (descriptive)\n\n{len(b)} IS verdict cells (H-RELX-6 has criteria, no p). "
             f"Benjamini-Yekutieli q < 0.05: {n_by}; Holm (stand-in for a batch Romano-Wolf step-down, which needs a joint "
             f"resampling distribution that heterogeneous tests do not share) p < 0.05: {n_h}. Note that p here is the claim-direction "
             f"p: cells significant in the OPPOSITE direction (contradictions) do not appear as survivors.\n")
    L.append(table([[x["id"], x["cell"], fnum(x["p"], 4), fnum(x["p_by"], 4), fnum(x["p_holm"], 4)] for x in sorted(b, key=lambda x: x["p"])],
                   ["id", "cell", "p (IS, claim direction)", "BY", "Holm"]))
    L.append("\n## Plots as tables\n" + special_tables())
    L.append("\n## Per-hypothesis cells\n")
    for n in range(1, 23):
        hid = f"H-RELX-{n}"
        v = V[hid]
        L.append(f"\n### {hid}: {reg[hid]['title']}\n\nVerdict IS **{v['IS']}**, HO **{v['HO']}**, overall **{v['overall']}**.\n")
        cs = v.get("cells", [])
        if n == 17:
            L.append(table([[c["cell"], fnum(c["IS"]["est"], 3), fnum(c["IS"]["est_cont"], 3), fnum(c["IS"]["p_stepm_mean"], 3),
                             fnum(c["IS"]["p_stepm_cont"], 3), c["IS"].get("n_f", ""), c["IS"].get("n_all", ""), fnum(c["HO"]["est"], 3),
                             fnum(c["HO"]["est_cont"], 3), fnum(c["HO"]["p"], 3), c["HO"].get("n_f", "")] for c in cs],
                           ["cell", "IS d mean z", "IS d cont", "StepM p mean", "StepM p cont", "IS n filt", "IS n all", "HO d mean z",
                            "HO d cont", "HO p (max)", "HO n filt"]))
            L.append("\nFilter verdicts: " + "; ".join(f"{f}: {x['IS']} / {x['HO']}" for f, x in v["filters"].items()) + "\n")
            continue
        if n == 6:
            continue
        rws = []
        for c in cs:
            i, h = c["IS"], c.get("HO", {})
            rws.append([c["cell"], {1: "+", -1: "-", 0: "2s"}.get(c.get("sign", 1)), fnum(i.get("est"), 4),
                        f"[{fnum(i.get('lo'), 4)}, {fnum(i.get('hi'), 4)}]", fnum(i.get("p"), 4), fnum(i.get("p_holm"), 4), i.get("n", i.get("k", "")),
                        fnum(h.get("est"), 4), f"[{fnum(h.get('lo'), 4)}, {fnum(h.get('hi'), 4)}]", fnum(h.get("p_dir"), 4), h.get("n", h.get("k", ""))])
        if rws:
            L.append(table(rws, ["cell", "sign", "IS est", "IS 95% CI", "IS p", "IS Holm", "IS n", "HO est", "HO 95% CI", "HO p (dir)", "HO n"]))
    return "\n".join(L)


def special_tables() -> str:
    """Plots-as-tables: H-RELX-1 horizon signature, tiers and mid vs close; H-RELX-3 transition matrix; H-RELX-6 congruence
    series; H-RELX-9 / 10 details."""
    L = []
    o = load("H-RELX-1")
    if o:
        L.append("\n### Table A. Horizon signature of serial dependence (H-RELX-1): random-effects pooled robust ACF lags 1-5, mean PACF "
                 "lags 1-3, median VR(q), share of symbols with lag-1 robust t beyond +-1.96\n")
        rows = []
        for tf in ("1m", "5m", "15m", "1h", "4h", "1d"):
            for seg in ("IS", "HO"):
                s = o["signature"].get(f"{tf}_{seg}")
                if not s:
                    rows.append([tf, seg] + ["n/a"] * 11)
                    continue
                rows.append([tf, seg] + [fnum(x, 4) for x in s["rho_re"][:5]] + [fnum(x, 4) for x in s["pacf_mean"][:3]]
                            + [fnum(s["vr2_median"], 3), fnum(s["vr16_median"], 3), f"{fnum(s['share_t1_lt_m196'], 2)} / {fnum(s['share_t1_gt_196'], 2)}"]
                            + [s["n_sym"]])
        L.append(table(rows, ["bar", "seg", "rho1", "rho2", "rho3", "rho4", "rho5", "pacf1", "pacf2", "pacf3", "VR2", "VR16",
                              "share t1<-1.96 / >1.96", "symbols"]))
        L.append("\nPooled lag-1 rho by tier (RE; M = 2022-24 majors without a PIT tier):\n")
        rows = []
        for k, v in o["tiers"].items():
            rows.append([k] + [f"{fnum(v[t]['rho1'], 4)} (z {fnum(v[t]['z'], 2)}, k {v[t]['k']})" if t in v else "" for t in ("M", "T1", "T2", "T3")])
        L.append(table(rows, ["bar_seg", "M", "T1", "T2", "T3"]))
        L.append("\nHO close vs mid (flow_1m, 2026-11-07 .. 2026-12-18, PIT T1-T3 collector symbols; reported only):\n")
        L.append(table([[k, fnum(v["rho1_re"], 4), fnum(v["z"], 2), v["k"]] for k, v in o["mid_ho"].items()], ["bar_price", "rho1 (RE)", "z", "symbols"]))
    o = load("H-RELX-3")
    if o:
        L.append("\n### Table B. Cointegration transition matrix (H-RELX-3): pair-windows in the top-30 at window k, classified in k and k+1\n")
        rows = []
        for seg, t in o["tables"]["transition"].items():
            rows.append([seg, t["I0->I0"], t["I0->not"], t["not->I0"], t["not->not"], fnum(t["P(I0_k+1|I0_k)"], 3), fnum(t["P(I0_k+1)"], 3),
                         fnum(t["chi2"], 1), fnum(t["chi2_p"], 4), t["windows"], t["pairs"]])
        L.append(table(rows, ["seg", "I0->I0", "I0->not", "not->I0", "not->not", "P(I0 k+1 | I0 k)", "P(I0 k+1)", "chi2", "p", "windows", "pair-windows"]))
        n = o["tables"]["crw_null"]
        L.append(f"\nCorrelated-random-walk null: share classified I(0) {fnum(n['share_i0'], 3)} (n {n['n']}), persistence difference "
                 f"{fnum(n['persistence_diff'], 3)}.\n")
        sw = o["tables"]["share_i0_by_window"]
        L.append("Share I(0) by window: " + ", ".join(f"{k}: {fnum(v, 2)}" for k, v in sw.items()) + "\n")
    o = load("H-RELX-6")
    if o:
        L.append("\n### Table C. PCA structure by month (H-RELX-6): Onatski factors, PC1-EW correlation, PC shares, Tucker congruence vs previous month\n")
        for tf in ("1h", "1d"):
            rows = [[datetime.fromtimestamp(r_["month"] / 1000, UTC).strftime("%Y-%m"), "HO" if r_["seg"] else "IS", r_["N"], r_["onatski"], r_["mp_count"],
                     fnum(r_["pc1_ew_corr"], 4), fnum(r_["pc1_share"], 3), fnum(r_["pc2_share"], 3), fnum(r_["pc3_share"], 3),
                     fnum(r_["tucker2"], 3), fnum(r_["tucker3"], 3)] for r_ in o["tables"][tf]]
            L.append(f"\n{tf} z-returns:\n")
            L.append(table(rows, ["month", "seg", "N", "Onatski", "MP", "corr(PC1, EW)", "PC1 sh", "PC2 sh", "PC3 sh", "Tucker PC2", "Tucker PC3"]))
        L.append("\nCriteria:\n")
        L.append(table([[k, fnum(c["onatski_median"], 1), c["onatski_dist"], fnum(c["pc1_ew_median"], 4), fnum(c["tucker2_share"], 3),
                         c["tucker2_ci"], fnum(c["tucker3_share"], 3), c["tucker3_ci"], c["all_ok"], c["contra"]] for k, c in o["criteria"].items()],
                       ["tf_seg", "Onatski median", "Onatski dist", "PC1-EW median", "Tucker2 >0.8 share", "CI", "Tucker3 >0.8 share", "CI", "all ok", "contra"]))
    o = load("H-RELX-9")
    if o:
        L.append("\n### Table D. Kalman vs comparators (H-RELX-9): DM t (comparator loss - Kalman loss; > 0 = Kalman better)\n")
        rows = []
        for c in o["cells"]:
            for seg in ("IS", "HO"):
                d = c[seg].get("detail")
                if not d:
                    rows.append([c["cell"], seg] + ["n/a"] * 6)
                    continue
                rows.append([c["cell"], seg] + [fnum(d[k]["t"], 2) for k in ("rolling_mse", "rolling_logs", "ewma_mse", "ewma_logs", "const_mse", "const_logs")]
                            + [c[seg].get("n_sym"), fnum(c[seg].get("share_t"), 2)])
        L.append(table(rows, ["cell", "seg", "roll MSE", "roll LS", "EWMA MSE", "EWMA LS", "const MSE", "const LS", "symbols", "share t-dist"]))
    o = load("H-RELX-10")
    if o:
        L.append("\n### Table E. QAR(1) slopes by tau (H-RELX-10)\n")
        rows = []
        for c in o["cells"]:
            for seg in ("IS", "HO"):
                d = c[seg]
                rows.append([c["cell"], seg] + [fnum(v, 4) for v in d["slopes"].values()] + [fnum(d["wald"], 1), fnum(d["p_wald"], 4),
                            fnum(d["pinball_qar"], 4), fnum(d["pinball_olsskt"], 4), fnum(d["dm_t"], 2)])
        L.append(table(rows, ["tf", "seg", "b 0.05", "b 0.25", "b 0.5", "b 0.75", "b 0.95", "Wald", "p", "pinball QAR", "pinball OLS+skt", "DM t"]))
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["verdicts", "record", "report"])
    a = ap.parse_args()
    if a.cmd == "verdicts":
        v = verdicts()
        for k, x in v.items():
            if not k.startswith("_"):
                print(k, x["IS"], x["HO"], x["overall"])
    elif a.cmd == "record":
        record()
    else:
        nar = R.OUT / "narrative.md"
        txt = report(nar.read_text(encoding="utf-8") if nar.exists() else "")
        REPORT.write_text(txt, encoding="utf-8")
        print(REPORT, len(txt))


if __name__ == "__main__":
    main()
