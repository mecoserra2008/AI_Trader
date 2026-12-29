"""GATEAUD runner: compute each registered id's statistic (one light process per id), then record the rows.

    .venv/Scripts/python.exe -m ai_trader.research.gateaud.run compute d3|cap|corr|nu|jmp|ptp
    .venv/Scripts/python.exe -m ai_trader.research.gateaud.run record

RB-1: compute refuses unless every premise_<part>.json and d0.json exist with all checks passed.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C

REG_COMMIT = "ebbecb9"
SEC = ("H-AUD-CAP", "H-AUD-CORR", "H-AUD-NU", "H-TRT-JMP", "H-AUD-PTP")


def refuse_unless_reproduced() -> None:
    for p in ("d3", "cap", "corr", "nu", "jmp", "ptp"):
        f = C.OUT / f"premise_{p}.json"
        if not f.is_file() or not json.loads(f.read_text(encoding="utf-8")).get("all_checks_pass"):
            raise SystemExit(f"RB-1: {f.name} missing or failed: no GATEAUD target is computed")
    f = C.OUT / "d0.json"
    if not f.is_file() or not json.loads(f.read_text(encoding="utf-8")).get("all_pass"):
        raise SystemExit("RB-1: d0.json missing or failed: no GATEAUD target is computed")


# ============================================================================ compute


def compute_d3() -> dict:
    from ai_trader.live import gates as G

    from . import d3

    m1 = d3.read_cache(hi_ms=C.D3_B[1])
    lo = int(m1["minute"].min()) * C.MIN
    liq, linfo = d3.read_liq(lo - 31 * C.H1, C.D3_B[1], G.POOL)
    p = d3.panel(m1, liq, d3.releases_ms(), G.POOL)
    a, b = d3.part_stats(p, *C.D3_A), d3.part_stats(p, *C.D3_B)
    return {"id": "H-AUD-D3", "A": a, "B": b, "verdict": d3.verdict(a, b), "liq": linfo, "threshold": G.THRESHOLD}


def compute_cap() -> dict:
    from . import cap

    st = cap.load_stream()
    out = {"id": "H-AUD-CAP", "symbols": st["symbols"]}
    for seg, (lo, hi), n_t in (("IS", C.CAP_IS, C.CAP_N), ("HO", C.CAP_HO, None)):
        rp = cap.replay(st, lo, hi)
        tr = rp["trades"]
        truth = cap.truth_walk(st, tr)
        stat = cap.statistic(rp["path"], tr, truth, n_target=C.CAP_N)
        cut = int(datetime.fromisoformat(stat["monday"].replace("Z", "+00:00")).timestamp() * 1000)
        bt = cap.boot(tr, truth, cut, n_t)
        cens = cap.censored_q90(tr, cut)
        out[seg] = {"stat": stat, "boot": bt, "censored_alt": cens, "trades": int(tr.height),
                    "path": [{**x, "monday": C.iso(x["monday_ms"])} for x in rp["path"][:: max(1, len(rp["path"]) // 60)]] + [{**rp["path"][-1], "monday": C.iso(rp["path"][-1]["monday_ms"])}],
                    "cap_end": rp["path"][-1]["cap"], "winners_end": rp["path"][-1]["n_winners"],
                    "pass_point": bool(stat["cap"] is not None and stat["cap"] < 3.5 and np.isfinite(stat["gap"]) and stat["gap"] >= 0.5)}
        tr.write_parquet(C.out(f"cap_trades_{seg}.parquet"))
        truth.write_parquet(C.out(f"cap_truth_{seg}.parquet"))
    return out


def compute_corr() -> dict:
    from . import corr

    P = corr.load_panel()
    cls = corr.classify_all(P, C.CORR_IS[0], C.CORR_HO[1])
    df = corr.outcomes(P, cls)
    df.write_parquet(C.out("corr_rows.parquet"))
    return {"id": "H-AUD-CORR", "IS": corr.segment_stat(df, *C.CORR_IS), "HO": corr.segment_stat(df, *C.CORR_HO), "sectors": corr.sector_overlap()}


def compute_nu() -> dict:
    from . import nu

    out = {"id": "H-AUD-NU"}
    for h in ("4h", "1d"):
        p = nu.panel(h)
        out[h] = {"IS": nu.ratio_stat(p, h, *C.NU_IS), "HO": nu.ratio_stat(p, h, *C.NU_HO)}
    return out


def compute_jmp() -> dict:
    from . import jmp

    tp = jmp.trait_panel("row_present")
    tp.write_parquet(C.out("jmp_panel.parquet"))
    st = jmp.trait_stat(tp)
    # frozen per-coin A+B trait for H-TRT-JMP-L
    w = tp.group_by("symbol").agg(pl.col("bins").sum(), pl.col("jumps").sum(), pl.col("btc_jumps").sum())
    elig = tp.pivot(on="part", index="symbol", values=["bins", "jumps", "part_bins"]).filter(
        (pl.col("bins_A") >= C.JMP_MIN_COVER * pl.col("part_bins_A")) & (pl.col("bins_B") >= C.JMP_MIN_COVER * pl.col("part_bins_B")) & (pl.col("jumps_A") >= C.JMP_MIN_JUMPS_A))
    w = w.filter(pl.col("symbol").is_in(elig["symbol"].to_list())).with_columns(
        ((pl.col("jumps") + 0.5) / (pl.col("btc_jumps") + 0.5)).log().alias("x_AB"))
    w.write_parquet(C.out("jmp_trait_AB.parquet"))
    return {"id": "H-TRT-JMP", "stat": st, "panel_coins": int(tp["symbol"].n_unique())}


def compute_ptp() -> dict:
    from . import ptp

    out = {"id": "H-AUD-PTP"}
    for seg, (lo, hi) in (("IS", C.PTP_IS), ("HO", C.PTP_HO)):
        df = ptp.panel(lo, hi)
        df.write_parquet(C.out(f"ptp_{seg}.parquet"))
        out[seg] = ptp.stat(df)
    # resolution check (descriptive): BTC 5m vs 1h on common IS origins (5m ends 2026-09-27)
    b5 = ptp.outcomes("BTCUSDT", C.PTP_IS[0], C.PTP_IS[1], freq="5m")
    b1 = ptp.outcomes("BTCUSDT", C.PTP_IS[0], C.PTP_IS[1], freq="1h")
    j = b1.join(b5.select("origin", "side", "k", "m", pl.col("y").alias("y5"), pl.col("res").alias("res5")), on=["origin", "side", "k", "m"])
    out["btc_resolution"] = {"n": int(j.height), "mean_e_1h": float((j["y"] - j["p"]).mean()), "mean_e_5m": float((j["y5"] - j["p"]).mean()),
                             "agree": float((j["y"] == j["y5"]).mean()), "ties_1h": float((j["res"] == "tie").mean()), "ties_5m": float((j["res5"] == "tie").mean())}
    return out


COMPUTE = {"d3": compute_d3, "cap": compute_cap, "corr": compute_corr, "nu": compute_nu, "jmp": compute_jmp, "ptp": compute_ptp}


# ============================================================================ verdicts and rows


def nu_p(seg: dict) -> tuple[float, str]:
    """Holm-min over the two horizons of the k = 4 one-sided p in the observed direction."""
    p4, p1 = seg["4h"]["k4"]["p"], seg["1d"]["k4"]["p"]
    pm = min(1.0, 2.0 * min(p4, p1))
    d = seg["4h"]["k4"]["direction"] if p4 <= p1 else seg["1d"]["k4"]["direction"]
    return pm, d


def verdicts(R: dict) -> dict:
    """Apply the registered BLOCK VERDICT RULE to the computed results."""
    out = {}
    d3 = R["d3"]
    out["H-AUD-D3"] = {"clean_holdout": d3["verdict"], "overall": d3["verdict"], "p": max(d3["A"]["p_le1"], d3["B"]["p_le1"])}
    seg_p = {"IS": {}, "HO": {}}
    info = {}
    # CAP
    c = R["cap"]
    for s in ("IS", "HO"):
        seg_p[s]["H-AUD-CAP"] = c[s]["boot"]["p"]
    info["H-AUD-CAP"] = {s: {"cond": c[s]["pass_point"], "contra": c[s]["boot"]["p_opp"] < 0.05, "dir": "down"} for s in ("IS", "HO")}
    # CORR
    k = R["corr"]
    for s in ("IS", "HO"):
        seg_p[s]["H-AUD-CORR"] = k[s]["p"]
    info["H-AUD-CORR"] = {s: {"cond": k[s]["pass"], "contra": k[s]["fail"], "dir": "up"} for s in ("IS", "HO")}
    # NU
    n = R["nu"]
    for s in ("IS", "HO"):
        seg = {"4h": n["4h"][s], "1d": n["1d"][s]}
        pm, d = nu_p(seg)
        seg_p[s]["H-AUD-NU"] = pm
        info.setdefault("H-AUD-NU", {})[s] = {"cond": True, "contra": bool(seg["4h"]["k4"]["inside_band"] and seg["1d"]["k4"]["inside_band"]), "dir": d}
    # JMP (clean only)
    j = R["jmp"]["stat"]
    seg_p["HO"]["H-TRT-JMP"] = j["p"]
    info["H-TRT-JMP"] = {"HO": {"cond": bool(j.get("spearman") is not None and j["spearman"] >= 0.5 and (j.get("top_tercile_B_ratio_to_btc") or 0) >= 1.5),
                                "contra": bool(j.get("fail")), "dir": "up"}}
    # PTP
    t = R["ptp"]
    for s in ("IS", "HO"):
        seg_p[s]["H-AUD-PTP"] = t[s]["p"]
    info["H-AUD-PTP"] = {s: {"cond": True, "contra": t[s]["inside_band"], "dir": t[s]["direction"]} for s in ("IS", "HO")}
    holm = {s: C.holm_by_segment(seg_p[s]) for s in seg_p}
    for hid in SEC:
        if hid == "H-TRT-JMP":
            i = info[hid]["HO"]
            ph = holm["HO"][hid]
            v = "supports" if (i["cond"] and ph < 0.05) else ("contradicts" if i["contra"] else "inconclusive")
            out[hid] = {"clean_holdout": v, "overall": v, "p_raw": {"HO": seg_p["HO"][hid]}, "p_holm": {"HO": ph}}
            continue
        iv, hv = info[hid]["IS"], info[hid]["HO"]
        pis, pho = holm["IS"][hid], holm["HO"][hid]
        is_v = "supports" if (iv["cond"] and pis < 0.05) else ("contradicts" if iv["contra"] else "inconclusive")
        same = iv["dir"] == hv["dir"]
        if is_v == "supports" and hv["cond"] and pho < 0.05 and same:
            ho_v = "supports"
        elif hv["contra"]:
            ho_v = "contradicts"
        else:
            ho_v = "inconclusive"
        ov = "supports" if (is_v == "supports" and ho_v == "supports") else ("contradicts" if "contradicts" in (is_v, ho_v) else "inconclusive")
        out[hid] = {"llm_in_sample": is_v, "clean_holdout": ho_v, "overall": ov, "p_raw": {"IS": seg_p["IS"][hid], "HO": seg_p["HO"][hid]},
                    "p_holm": {"IS": pis, "HO": pho}, "direction": {"IS": iv["dir"], "HO": hv["dir"]}}
    return out


def harsh(p: float | None) -> dict:
    from ai_trader.research import ledger

    nf, npg = ledger.n_trials("FORECAST"), ledger.n_trials("PROGRAM")
    return {"N_FORECAST": nf, "N_PROGRAM": npg, "sidak_FORECAST": C.sidak(p, nf), "sidak_PROGRAM": C.sidak(p, npg)}


def load_results() -> dict:
    return {k: C.load_json(f"res_{k}.json") for k in COMPUTE}


def record_all(dry: bool = False) -> dict:
    from . import notes

    R = load_results()
    V = verdicts(R)
    rows = []
    base = {"block": "GATEAUD", "registered": REG_COMMIT, "code": "src/ai_trader/research/gateaud", "tier3a_eligible": False, "tier3a": False, "run": True}
    d0 = C.load_json("d0.json")
    rows.append(("D-GATEAUD-0", "pooled", "inconclusive", {**base, "descriptive": True, "spot_summary": d0["spot_summary"],
                 "premise": {k: v["all_checks_pass"] for k, v in d0["premise"].items()}, "all_pass": d0["all_pass"]}, "reproductions and PIT spot checks: all pass"))
    d3 = R["d3"]
    keep = ("ratio_el", "lb95", "ub95", "p_le1", "jumps_el", "sum_mu_el", "elevated_bins", "valid_bins", "days", "ratio_non_el", "relative_risk",
            "calibration_el", "calibration_in_band", "mean_ratio_pred_el", "pass", "fail_up", "by_component")
    rows.append(("H-AUD-D3", "clean_holdout", V["H-AUD-D3"]["clean_holdout"],
                 {**base, "part_A": {k: d3["A"].get(k) for k in keep}, "part_B": {k: d3["B"].get(k) for k in keep}, "threshold": d3["threshold"],
                  "overall": V["H-AUD-D3"]["overall"], "p_primary": V["H-AUD-D3"]["p"], **harsh(V["H-AUD-D3"]["p"])}, "internal split; raw (primary)"))
    c = R["cap"]
    for s, seg in (("IS", "llm_in_sample"), ("HO", "clean_holdout")):
        rows.append(("H-AUD-CAP", seg, V["H-AUD-CAP"][seg], {**base, "stat": c[s]["stat"], "boot": c[s]["boot"], "censored_alternative_not_applied": c[s]["censored_alt"],
                     "cap_end": c[s]["cap_end"], "winners_end": c[s]["winners_end"], "trades": c[s]["trades"], "p_raw": V["H-AUD-CAP"]["p_raw"][s],
                     "p_holm": V["H-AUD-CAP"]["p_holm"][s], "overall": V["H-AUD-CAP"]["overall"], **harsh(V["H-AUD-CAP"]["p_raw"][s])},
                     "H-STOP1 is user-pinned: measured only"))
    k = R["corr"]
    for s, seg in (("IS", "llm_in_sample"), ("HO", "clean_holdout")):
        rows.append(("H-AUD-CORR", seg, V["H-AUD-CORR"][seg], {**base, **k[s], "p_raw": V["H-AUD-CORR"]["p_raw"][s], "p_holm": V["H-AUD-CORR"]["p_holm"][s],
                     "overall": V["H-AUD-CORR"]["overall"], **harsh(V["H-AUD-CORR"]["p_raw"][s])}, ""))
    n = R["nu"]
    for s, seg in (("IS", "llm_in_sample"), ("HO", "clean_holdout")):
        rows.append(("H-AUD-NU", seg, V["H-AUD-NU"][seg], {**base, "4h": n["4h"][s], "1d": n["1d"][s], "p_raw": V["H-AUD-NU"]["p_raw"][s],
                     "p_holm": V["H-AUD-NU"]["p_holm"][s], "direction": V["H-AUD-NU"]["direction"][s], "overall": V["H-AUD-NU"]["overall"],
                     **harsh(V["H-AUD-NU"]["p_raw"][s])}, "direction chosen by the data (nominal 10 % two-sided)"))
    j = R["jmp"]
    rows.append(("H-TRT-JMP", "clean_holdout", V["H-TRT-JMP"]["clean_holdout"], {**base, **j["stat"], "p_holm": V["H-TRT-JMP"]["p_holm"]["HO"],
                 "overall": V["H-TRT-JMP"]["overall"], **harsh(j["stat"]["p"])}, "internal split; validity = flow_1m row present"))
    t = R["ptp"]
    for s, seg in (("IS", "llm_in_sample"), ("HO", "clean_holdout")):
        m = {kk: vv for kk, vv in t[s].items()}
        rows.append(("H-AUD-PTP", seg, V["H-AUD-PTP"][seg], {**base, **m, "p_raw": V["H-AUD-PTP"]["p_raw"][s], "p_holm": V["H-AUD-PTP"]["p_holm"][s],
                     "overall": V["H-AUD-PTP"]["overall"], "btc_resolution_check": t.get("btc_resolution"), **harsh(V["H-AUD-PTP"]["p_raw"][s])},
                     "1h bars (5m is BTC-only); direction chosen by the data (nominal 10 % two-sided)"))
    if not dry:
        for hid, seg, v, met, note in rows:
            notes.record(hid, seg, v, met, note=note, data="lake as of 2026-12-29 00:00 UTC; data/live/gates_cache")
    C.save("verdicts.json", {"verdicts": V, "rows": [(a, b, c_) for a, b, c_, _, _ in rows], "recorded_at": datetime.now(UTC).isoformat(), "dry": dry})
    return V


def main(argv: list[str] | None = None) -> int:
    a = argv if argv is not None else sys.argv[1:]
    if a[0] == "compute":
        refuse_unless_reproduced()
        for name in a[1:]:
            r = COMPUTE[name]()
            r["computed_at"] = datetime.now(UTC).isoformat()
            C.save(f"res_{name}.json", r)
            print(name, "done", flush=True)
    elif a[0] == "record":
        V = record_all(dry="--dry" in a)
        print(json.dumps(C.jsonable(V), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
