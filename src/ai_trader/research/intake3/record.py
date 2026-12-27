"""Record the INTAKE3 verdicts (registered 6e3ae84) into research/hypotheses_results.jsonl (one row per id and segment,
failures included) and copy the written rows to `--copy <path>` (the commit is the HEAD blob plus exactly these lines).
Also computes the family BH (q 0.10), the deflated Sharpe (D-IN3-3) and the D-IN3-R recommendation.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.intake3.record [--dry] --copy <scratch>/rows.jsonl
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from ai_trader.research.intake3 import common as C

SEGS = ("llm_in_sample", "clean_holdout")
SK = {"llm_in_sample": "IS", "clean_holdout": "HO"}
NOTE = "INTAKE3 (registered 6e3ae84 before any INTAKE3 statistic); "
K_IN3 = 42   # GEX regressions 8, NBP 4, M-GEXP 1, straddle sets 3, FSKEW 1 + 3 LOCO, FIN 1, payer 1, VCF 7, M-VCF 1, book 10 + 2 exploratory (FSKEW-FIN WF / ST)
DATA_OPT = "data/research/intake3/{opt.json, opt_panel.parquet, opt_streams.parquet, flow_*.parquet, perp_*.parquet, optdays_*.parquet, straddle_*.parquet}; research/reports/intake3_2026-12-27.md"
DATA_FS = "data/research/intake3/{fskew.json, fskew_streams.parquet}; research/reports/intake3_2026-12-27.md"
DATA_VCF = "data/research/intake3/{vcf.json, vcf_streams.parquet}; research/reports/intake3_2026-12-27.md"
DATA_BK = "data/research/intake3/book.json; research/reports/intake3_2026-12-27.md"


def _load(name: str) -> dict:
    return json.loads((C.OUT / f"{name}.json").read_text(encoding="utf-8"))


def mean_verdict(m: dict, sign: int = 1) -> tuple[str, float]:
    pr, pw = (m["p_pos"], m["p_neg"]) if sign > 0 else (m["p_neg"], m["p_pos"])
    return C.verdict(m["mean"], pr, pw), pr


def flag3a(p_is: float, est_is: float, est_ho: float, sign: int = 1) -> bool:
    return bool(np.isfinite(p_is) and p_is < 0.15 and np.sign(est_is) == sign and np.sign(est_ho) == sign)


def dsr_all() -> dict:
    from ai_trader.research.metals import book as MB

    o = pd.read_parquet(C.OUT / "opt_streams.parquet")
    o.index = pd.to_datetime(o.index)
    f = pd.read_parquet(C.OUT / "fskew_streams.parquet")
    f.index = pd.to_datetime(f.index)
    v = pd.read_parquet(C.OUT / "vcf_streams.parquet")
    v.index = pd.to_datetime(v.index)
    streams = {"M-GEXP": (o["M-GEXP"].loc[:"2026-06-30"], 365), "M-GEXV": (o["M-GEXV"].loc[:"2026-06-30"], 365), "M-NBP": (o["M-NBP"].loc[:"2026-06-30"], 365),
               "STRAD-ALL": (o["STRAD-ALL"].loc[:"2026-06-30"], 365), "FSKEW": (f["FSKEW"].loc["2005-01-01":"2026-06-30"], 252),
               "FSKEW-FIN": (f["FSKEW-FIN"].loc["2005-01-01":"2026-06-30"], 252), "M-VCF": (v["M-VCF"].loc["2010-01-01":"2026-06-30"], 252)}
    sr = {k: float(x.mean() / x.std() * np.sqrt(p)) for k, (x, p) in streams.items()}
    N = C.N_PRIOR + K_IN3
    sr_lin = [v_ for k, v_ in sr.items() if k in ("M-GEXP", "FSKEW", "FSKEW-FIN", "M-VCF")]     # info: without the option-straddle streams
    return {"N": N, "K_IN3": K_IN3, "sr_ann": sr, "dsr": {k: MB.dsr(x.to_numpy(), list(sr.values()), N, p) for k, (x, p) in streams.items()},
            "dsr_var_excl_straddles": {k: MB.dsr(x.to_numpy(), sr_lin, N, p) for k, (x, p) in streams.items()}}


def verdicts() -> dict:
    op, fs, vc, bk = _load("opt"), _load("fskew"), _load("vcf"), _load("book")
    V, P, F3 = {}, {}, {}
    for h in ("H-IN3-01", "H-IN3-02", "H-IN3-05"):
        V[h] = {s: op[h][SK[s]]["verdict"] for s in SEGS}
        P[h] = op[h]["IS"]["p_right"]
        F3[h] = flag3a(P[h], -op[h]["IS"]["b"], -op[h]["HO"]["b"])
    m3 = op["H-IN3-03"]
    for s in SEGS:
        v, p = mean_verdict(m3[SK[s]]["daily_net"])
        if v == "supports" and not all(x > 0 for x in m3[SK[s]]["per_coin_net_bp"].values()):
            v = "inconclusive"
        V.setdefault("H-IN3-03", {})[s] = v
    P["H-IN3-03"] = m3["IS"]["daily_net"]["p_pos"]
    F3["H-IN3-03"] = flag3a(P["H-IN3-03"], m3["IS"]["daily_net"]["mean"], m3["HO"]["daily_net"]["mean"])
    for h in ("H-IN3-04", "H-IN3-06"):
        V[h] = {s: mean_verdict(op[h][SK[s]]["net"])[0] for s in SEGS}
        P[h] = op[h]["IS"]["net"]["p_pos"]
        F3[h] = flag3a(P[h], op[h]["IS"]["net"]["mean"], op[h]["HO"]["net"]["mean"])
    for h, k in (("H-IN3-07", "FSKEW"), ("H-IN3-08", "FSKEW-FIN")):
        V[h] = {s: mean_verdict(fs[k][SK[s]]["net"])[0] for s in SEGS}
        P[h] = fs[k]["IS"]["net"]["p_pos"]
        F3[h] = flag3a(P[h], fs[k]["IS"]["net"]["mean"], fs[k]["HO"]["net"]["mean"])
    py = fs["FSKEW"]["payer"]
    V["H-IN3-09"] = {s: mean_verdict(py[SK[s]]["rho_S"])[0] for s in SEGS}
    P["H-IN3-09"] = py["IS"]["rho_S"]["p_pos"]
    F3["H-IN3-09"] = flag3a(P["H-IN3-09"], py["IS"]["rho_S"]["mean"], py["HO"]["rho_S"]["mean"])
    for h, k in (("H-IN3-10", "SPX"), ("H-IN3-12", "STOXX")):
        r = vc[k]
        V[h] = {s: C.verdict(r[SK[s]]["b"], r[SK[s]]["p_pos"], r[SK[s]]["p_neg"]) for s in SEGS}
        P[h] = r["IS"]["p_pos"]
        F3[h] = flag3a(P[h], r["IS"]["b"], r["HO"]["b"])
    e = vc["SPX"]["era_diff"]
    V["H-IN3-11"] = {"llm_in_sample": C.verdict(e["diff"], e["p_pos"], e["p_neg"]), "clean_holdout": "inconclusive"}
    P["H-IN3-11"] = e["p_pos"]
    F3["H-IN3-11"] = False
    mv = vc["SPX"]["M-VCF"]
    V["H-IN3-13"] = {s: mean_verdict(mv[SK[s]]["net"])[0] for s in SEGS}
    P["H-IN3-13"] = mv["IS"]["net"]["p_pos"]
    F3["H-IN3-13"] = flag3a(P["H-IN3-13"], mv["IS"]["net"]["mean"], mv["HO"]["net"]["mean"])
    for h, x in bk["verdicts"].items():
        V[h] = {s: x[s] for s in SEGS} | {"block": x["verdict"]}
        P[h] = x["p_IS"]
        F3[h] = x["verdict"] == "supports"
    fam = C.bh(P, 0.10)
    # D-IN3-R
    pairs = {"H-IN3-03": "H-IN3-14a", "H-IN3-04": "H-IN3-14b", "H-IN3-06": "H-IN3-14c", "H-IN3-07": "H-IN3-14d", "H-IN3-13": "H-IN3-14e"}
    fwd = [a for a, b in pairs.items() if F3[a] and bk["verdicts"][b]["verdict"] == "supports"]
    desk = [h for h in ("H-IN3-01", "H-IN3-02", "H-IN3-05") if V[h]["llm_in_sample"] == "supports" and V[h]["clean_holdout"] == "supports"]
    rr = {"forward_read_streams": fwd, "desk_input_candidates": desk,
          "text": ("register forward paper reads for " + ", ".join(fwd)) if fwd else "no forward read; no desk input; nothing changed"}
    return {"V": V, "P": P, "F3": F3, "bh": fam, "rec": rr, "op": op, "fs": fs, "vc": vc, "bk": bk}


def main(copy: str | None = None, dry: bool = False) -> list[dict]:
    from ai_trader.research.hypotheses import record as rec

    R = verdicts()
    V, P, F3, fam, rr, op, fs, vc, bk = (R[k] for k in ("V", "P", "F3", "bh", "rec", "op", "fs", "vc", "bk"))
    rows = []
    put = (lambda *a, **k: rows.append({"id": a[0], "segment": a[1], "verdict": a[2]})) if dry else (lambda *a, **k: rows.append(rec(*a, **k)))
    base = lambda h: {"bh": fam[h], "section3a_flag": F3[h]}
    nge = NOTE + "Deribit signed ticks (customer = taker), GEX / NBP at D 08:00 UTC, sample 2025-01-01 ..; stacked OLS BTC + ETH, DK lag 5; IS < 2026-07-01"
    for h in ("H-IN3-01", "H-IN3-02"):
        for s in SEGS:
            put(h, s, V[h][s], {**base(h), "est": op[h][SK[s]], "placebo_shift": op[h]["placebo"] if s == "llm_in_sample" else None,
                                "variants": {n: x[SK[s]] for n, x in op[h]["variants"].items()}, "diagnostics": op["D-IN3-2"]}, data=DATA_OPT, note=nge)
    for s in SEGS:
        put("H-IN3-03", s, V["H-IN3-03"][s], {**base("H-IN3-03"), **op["H-IN3-03"][SK[s]], "cost_rt": C.TAKER_RT}, data=DATA_OPT,
            note=NOTE + "gamma-regime 4 h fade (LONG) / follow (SHORT) on Binance perps, |r_prev| > sigma4h, 15 bp RT")
        for h, nm in (("H-IN3-04", "long-gamma days"), ("H-IN3-06", "top-tercile customer vega buying days")):
            put(h, s, V[h][s], {**base(h), **op[h][SK[s]], "all_days": op["straddle_all_days"][SK[s]], "units": "net / CAP per trade day, coins averaged"},
                data=DATA_OPT, note=NOTE + f"short D+1 ATM straddle (o6fomc.build.straddle, BAND10 MCHASE, OPTW3 'hier') on {nm}")
        put("H-IN3-05", s, V["H-IN3-05"][s], {**base("H-IN3-05"), "est": op["H-IN3-05"][SK[s]], "blocks_included": op["H-IN3-05"]["blocks_included"][SK[s]]},
            data=DATA_OPT, note=NOTE + "dlogDVOL(D -> D+1) on NBPz_D (customer net vega, blocks / combos excluded), controls dlogDVOL, logDVOL, r, |r|")
        for h, k in (("H-IN3-07", "FSKEW"), ("H-IN3-08", "FSKEW-FIN")):
            x = fs[k]
            m = {**base(h), "net": x[SK[s]]["net"], "gross": x[SK[s]]["gross"], "codes": x["codes"], "mean_eligible": x["mean_eligible"]}
            if s == "llm_in_sample":
                m.update(cost_ann=x["IS"]["cost_ann"], kstar=x["kstar"], sub=x["sub"])
                if k == "FSKEW":
                    m.update(placebo=x["placebo"], loco={c: y["IS"] for c, y in x["loco"].items()})
            put(h, s, V[h][s], m, data=DATA_FS, note=NOTE + "monthly 252-day skew sort, inverse-vol legs, tick + commission costs; IS 2005-01..2026-06, HO 2026-07..12-22")
        py = fs["FSKEW"]["payer"][SK[s]]
        put("H-IN3-09", s, V["H-IN3-09"][s], {**base("H-IN3-09"), **py}, data=DATA_FS,
            note=NOTE + "monthly Spearman(SKEW, speculator net / OI of the latest released COT report), 13 commodities, NW lag 3")
        put("H-IN3-10", s, V["H-IN3-10"][s], {**base("H-IN3-10"), **vc["SPX"][SK[s]], **({"placebo": vc["SPX"]["placebo"], "sub": vc["SPX"]["sub"],
                                                                                        "reversal_next": vc["SPX"]["reversal_next_IS"], "flow_desc": vc["SPX"]["flow_desc"]} if s == "llm_in_sample" else {})},
            data=DATA_VCF, note=NOTE + "S&P DJI risk-control 10 % rule on ^GSPC (EWMA 0.94 / 0.97 max, lag 2, cap 150 %); z_t on fz_t + z_{t-1}, NW lag 5; IS 2010..2026H1")
        put("H-IN3-11", s, V["H-IN3-11"][s], ({**base("H-IN3-11"), **vc["SPX"]["era_diff"], "era_1990_2007": vc["SPX"]["ERA"]} if s == "llm_in_sample"
                                              else {"note": "not applicable (no HO segment for this id)"}), data=DATA_VCF, note=NOTE + "b(2010-2026H1) - b(1990-2007)")
        put("H-IN3-12", s, V["H-IN3-12"][s], {**base("H-IN3-12"), **vc["STOXX"][SK[s]], **({"reversal_next": vc["STOXX"]["reversal_next_IS"]} if s == "llm_in_sample" else {})},
            data=DATA_VCF, note=NOTE + "same rule on ^STOXX50E")
        put("H-IN3-13", s, V["H-IN3-13"][s], {**base("H-IN3-13"), **vc["SPX"]["M-VCF"][SK[s]]}, data=DATA_VCF,
            note=NOTE + "ES r_cc close t-1 -> t with sign(f_t) when |fz_t| > trailing 80th pct; 1 tick + 2.5 USD per side")
        for h in ("H-IN3-14a", "H-IN3-14b", "H-IN3-14c", "H-IN3-14d", "H-IN3-14e"):
            c = bk["compare"][s]
            put(h, s, V[h][s], {**base(h), "block_verdict": V[h]["block"], "WF": c[f"{h}|WF|BASE"], "ST_info": c[f"{h}|ST|BASE"], "gate": bk["streams"][h]["gate"],
                                "stream": bk["streams"][h]["col"], "reconcile_base": bk["reconcile_base"]}, data=DATA_BK,
                note=NOTE + "fourth cluster through the frozen bookv1.spec.compose (metals A4 construction); v1c IS 2021-01..2026-06, HO 2026-07..12-22; section 3a")
    nd = NOTE + "descriptive (no verdict; 'inconclusive' is the placeholder)"
    ds = dsr_all()
    for s in SEGS:
        put("D-IN3-1", s, "inconclusive", {"descriptive": True, "screen": "see research/reports/intake3_2026-12-27.md section 1 (12 candidates, 4 families tested, 3 data-blocked, 5 dropped as duplicates or calendar rules)"},
            data="research/reports/intake3_2026-12-27.md", note=nd)
        put("D-IN3-2", s, "inconclusive", {"descriptive": True, "diagnostics": op["D-IN3-2"], "variants_H01": {n: x[SK[s]] for n, x in op["H-IN3-01"]["variants"].items()},
                                           "variants_H02": {n: x[SK[s]] for n, x in op["H-IN3-02"]["variants"].items()}}, data=DATA_OPT, note=nd)
        put("D-IN3-3", s, "inconclusive", ({"descriptive": True, **ds} if s == "llm_in_sample" else {"descriptive": True, "note": "DSR is an IS statistic"}), data=DATA_BK, note=nd)
        put("D-IN3-4", s, "inconclusive", {"descriptive": True, "excl_blocks": op["D-IN3-4"]["excl_blocks"][SK[s]], "incl_blocks": op["D-IN3-4"]["incl_blocks"][SK[s]]},
            data=DATA_OPT, note=nd)
        put("D-IN3-R", s, "inconclusive", ({"descriptive": True, **rr, "bh": fam, "section3a_flags": F3,
                                            "verdicts": {h: x for h, x in V.items()}} if s == "llm_in_sample" else {"descriptive": True, "note": "recommendation only; nothing started"}),
            data=DATA_BK, note=nd)
    if copy and not dry:
        with open(copy, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, default=float) + "\n" for r in rows)
    return rows


if __name__ == "__main__":
    cp = sys.argv[sys.argv.index("--copy") + 1] if "--copy" in sys.argv else None
    dry = "--dry" in sys.argv
    out = main(cp, dry)
    if dry:
        R = verdicts()
        print(json.dumps({"V": R["V"], "bh": R["bh"], "F3": R["F3"], "rec": R["rec"]}, indent=1, default=float))
    print(len(out))
