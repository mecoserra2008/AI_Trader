"""LIQPIT result rows (block LIQPIT, registered b7f37f4): one clean_holdout row per id (all flow_3s data are post-cutoff;
there is no llm_in_sample segment), failures included. Part A / Part B statistics and verdicts sit inside each row; the
recorded verdict is the block's overall rule. Every row carries top-level tier3a: false. A copy of every written row goes to
scratchpad/liqpit/out/result_rows.jsonl so the commit appends exactly these lines to the HEAD blob.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.liqpit.record [--dry]
"""

from __future__ import annotations

import json
import sys

import numpy as np
import polars as pl

from ai_trader.research import hypotheses as H
from ai_trader.research.liqpit import common as C

SEG = "clean_holdout"
DATA = "data/research/liqpit/ (minute cache, hourly panel); scratchpad/liqpit/out/"


def _r(x, n=6):
    if isinstance(x, float):
        return round(x, n) if np.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _r(v, n) for k, v in x.items()}
    if isinstance(x, list):
        return [_r(v, n) for v in x]
    return x


def part_stats() -> dict:
    """Per id and part: (mean, p_one, p_neg, metrics) of the registered statistic."""
    l3, l5, l4 = C.load("liq3.json"), C.load("liq5.json"), C.load("liq4.json")
    S = {}
    for hid in ("H-LIQ-3", "H-LIQ-3a"):
        S[hid] = {p: (l3[hid][p]["dm"]["mean"], l3[hid][p]["dm"]["p_one"], l3[hid][p]["dm"]["p_neg"], l3[hid][p]) for p in ("A", "B")}
    S["H-LIQ-5"] = {p: (l5["tests"][p]["dm"]["mean"], l5["tests"][p]["dm"]["p_one"], l5["tests"][p]["dm"]["p_neg"], l5["tests"][p]) for p in ("A", "B")}
    for hid in ("H-LIQ-4", "H-LIQ-4f"):
        S[hid] = {p: (l4[hid][p]["dm"]["mean"], l4[hid][p]["dm"]["p_one"], l4[hid][p]["dm"]["p_neg"], l4[hid][p]) for p in ("A", "B")}
    return S


def verdicts(S: dict) -> dict:
    V = {}
    adj = {p: C.holm({h: S[h][p][1] for h in C.SECONDARIES}) for p in ("A", "B")}
    for h in ("H-LIQ-3", *C.SECONDARIES):
        v = {}
        for p in ("A", "B"):
            m, po, pn, _ = S[h][p]
            v[p] = C.part_verdict(m, po, pn, None if h == "H-LIQ-3" else adj[p][h])
        V[h] = {"A": v["A"], "B": v["B"], "overall": C.overall(v["A"], v["B"]),
                "p_holm_A": adj["A"].get(h), "p_holm_B": adj["B"].get(h)}
    return V


def dsr(n_trials: int) -> dict:
    from ai_trader.research.metals import book as MB

    r = pl.read_parquet(C.out("liq3_forecasts.parquet")).filter((pl.col("part") == "B") & pl.col("f_base_frz").is_not_nan())

    def dser(base: str, chal: str) -> np.ndarray:
        y = r["target"].to_numpy()
        d = (y - r[f"f_{base}_frz"].to_numpy()) ** 2 - (y - r[f"f_{chal}_frz"].to_numpy()) ** 2
        return pl.DataFrame({"o": r["origin"], "d": d}).group_by("o").agg(pl.col("d").mean()).sort("o")["d"].to_numpy()

    x = dser("base", "full")
    x3a = dser("full", "fulli")
    l5 = pl.read_parquet(C.out("liq5_forecasts.parquet")).filter(pl.col("part") == "B")
    d5 = C.qlike(l5["rv"].to_numpy(), l5["hb"].to_numpy()) - C.qlike(l5["rv"].to_numpy(), l5["ha"].to_numpy())
    srs = [float(z.mean() / z.std(ddof=1) * np.sqrt(8760)) for z in (x, x3a, d5)]
    return {**MB.dsr(x, srs, n_trials, 8760.0), "variant_sr_ann": dict(zip(("H-LIQ-3", "H-LIQ-3a", "H-LIQ-5"), srs, strict=True))}


def _write(hid: str, verdict: str, metrics: dict, note: str, dry: bool) -> dict:
    metrics = {"tier3a": False, "segment_note": "all data post-cutoff: clean_holdout only, internal split Part A Nov / Part B Dec", **metrics}
    if dry:
        return {"id": hid, "verdict": verdict}
    row = H.record(hid, SEG, verdict, _r(C.jsonable(metrics)), note=note, data=DATA)
    with C.out("result_rows.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, default=float) + "\n")
    return row


NOTES = {
    "H-LIQ-3": "Primary. Pooled HAR-spread + hour-of-week vs + lnRV, lnT, funding clock; next-hour log quoted spread, MSE on logs. Part A Nov daily walk-forward, Part B Dec frozen at the Nov fit; DM NW 24 on the per-hour cross-sectional mean loss difference; Clark-West reported.",
    "H-LIQ-3a": "Arm: + hourly |taker imbalance| beyond the H-LIQ-3 full model. Holm over the four secondaries within each part.",
    "H-LIQ-4": "Trend-side shortfall (bp) in the 10 min after 4h closes minus the matched mid-bar 10 min; per-bar mean over symbols, NW lag 6. Holm over the four secondaries.",
    "H-LIQ-4f": "Aligned taker imbalance after 4h closes minus matched mid-bar; per-bar mean over symbols, NW lag 6. Holm over the four secondaries.",
    "H-LIQ-5": "Walk-forward PC1 of standardised hourly U66 log-spread changes added to a log-HAR of the U66 equal-weight index RV; next-hour QLIKE, daily expanding refits in both parts, DM NW 24. Holm over the four secondaries.",
}


def run(dry: bool = False) -> dict:
    from ai_trader.research import ledger as L

    S = part_stats()
    V = verdicts(S)
    ids_left = 7                                   # D-LIQ-0, H-LIQ-3, 3a, 4, 4f, 5 and H-F2 (flow -> FORECAST), not yet recorded
    n = L.n_trials("FORECAST") + ids_left
    D = dsr(n)
    rows = []
    rep = C.load("repro.json")
    rows.append(_write("D-LIQ-0", "inconclusive", {"descriptive": True, **rep},
                       f"Descriptive (no verdict). (a) H-OF6 via the chunked reader: ratio {rep['a_of6'].get('ratio')} pass {rep['a_of6'].get('pass')}; "
                       f"(b) minute cache = fa.rollup_1m: {rep['b_equivalence']['all_equal']}; (c) whole-glob spot checks max |diff| "
                       f"{rep['c_spot_checks']['max_abs_diff']:.2e} pass {rep['c_spot_checks']['pass']}.", dry))
    for h in ("H-LIQ-3", *C.SECONDARIES):
        met = {"verdict_A": V[h]["A"], "verdict_B": V[h]["B"], "overall": V[h]["overall"], "n_trials_forecast": n}
        for p in ("A", "B"):
            mean, po, pn, m = S[h][p]
            met[f"part_{p}"] = {"registered_stat_mean": mean, "p_one": po, "p_neg": pn, **m}
        if h != "H-LIQ-3":
            met["p_holm_A"], met["p_holm_B"] = V[h]["p_holm_A"], V[h]["p_holm_B"]
        met["p_sidak_B"] = C.sidak(S[h]["B"][1], n)
        if h == "H-LIQ-3":
            met["dsr_B"] = D
            l3 = C.load("liq3.json")
            met["robustness"] = l3["robust_H-LIQ-3"]
            met["coefs_frozen"] = l3["coefs_frozen"]
        elif h == "H-LIQ-3a":
            met["robustness"] = C.load("liq3.json")["robust_H-LIQ-3a"]
        elif h == "H-LIQ-5":
            l5 = C.load("liq5.json")
            met["robustness"] = {k: v for k, v in l5["tests"].items() if k not in ("A", "B")}
            met["c_by_refit"] = [(r["day"], r["c"]) for r in l5["refits"]]
        else:
            l4 = C.load("liq4.json")
            met["robustness"] = l4["robust"]["dIS" if h == "H-LIQ-4" else "dA"]
            met["levels_descriptive"] = l4["levels_descriptive"]
        rows.append(_write(h, V[h]["overall"], met, NOTES[h] + f" Part A {V[h]['A']}, Part B {V[h]['B']}.", dry))
    mi = C.load("micro.json")
    rows.append(_write("H-AS2", mi["H-AS2"]["verdict"], {"operationalisation": "block LIQPIT (b7f37f4), minute cache", **mi["H-AS2"]},
                       "Registered rule as operationalised in block LIQPIT: events = depth within 25 bp <= -2 sd vs trailing 60 min while the "
                       "spread is above its trailing mean; ratio |r_h| / (sigma1 sqrt(h) sqrt(2/pi)), h = 1 and 5 min; median with an hour-cluster "
                       "bootstrap CI; control = every 10th non-event minute. Full window; Part A / B reported.", dry))
    rows.append(_write("H-F2", mi["H-F2"]["verdict"], {"operationalisation": "block LIQPIT (b7f37f4), minute cache; banded = obi_10, obi_25",
                                                        "n_trials_forecast": n, **mi["H-F2"]},
                       "Registered rule as operationalised in block LIQPIT: Tier A (20), per symbol-day OOS gain of obi_10 + obi_25 over obi_l1 + "
                       "normalised OFI for next 1 / 5 min mid returns (expanding fit on earlier days); share of symbol-days with gain > 0, "
                       "day-level t vs 0.5. 'Banded' = the stored cumulative band imbalances (a 10-25 bp ring cannot be formed).", dry))
    res = {"verdicts": V, "dsr": D, "n_trials": n, "n_rows": len(rows), "as2": mi["H-AS2"]["verdict"], "f2": mi["H-F2"]["verdict"]}
    C.save("verdicts.json", res)
    return res


if __name__ == "__main__":
    r = run("--dry" in sys.argv)
    print(json.dumps(_r(C.jsonable(r)), indent=1))
