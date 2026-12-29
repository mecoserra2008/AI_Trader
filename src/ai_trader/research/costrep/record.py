"""COSTREP: record the result rows (hypotheses.record; appended bytes captured for the AC-1 commit) from the saved outputs.
Trial counts N come from origin/main's ledger files (trials.yaml, registry, results) plus COSTREP's own ids as tested today.
Refuses unless D-COSTREP-0 passed (RB-1).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.costrep.record
"""

from __future__ import annotations

import json
import subprocess

from ai_trader.research.costrep import common as C

IDS = ("D-COSTREP-0", "H-MEC-C1M", "H-REP-TFPEG", "H-REP-COST-SPOT", "H-REP-COST-SPOT-P")


def origin_root():
    """A scratch root holding origin/main's ledger inputs, with today's COSTREP ids added as tested."""
    from ai_trader.core.time import now

    r = C.OUT.parent / "origin_ledger"
    subprocess.run(["git", "fetch", "-q", "origin"], cwd=C.ROOT, check=True)
    for rel in ("research/ledger/trials.yaml", "research/ledger/forward_reads.yaml", "research/hypotheses.yaml", "research/hypotheses_results.jsonl"):
        b = subprocess.run(["git", "show", f"origin/main:{rel}"], cwd=C.ROOT, check=True, capture_output=True).stdout
        p = C.guard(r / rel)
        p.write_bytes(b)
    with (r / "research" / "hypotheses_results.jsonl").open("a", encoding="utf-8") as f:
        for hid in IDS:
            f.write(json.dumps({"ts": now().isoformat(), "id": hid, "segment": "clean_holdout", "verdict": "inconclusive", "metrics": {}}) + "\n")
    return r


def _harsh(p, fam: str, root, p_an=None) -> dict:
    from ai_trader.research import ledger as L

    nf, npg = L.n_trials(fam, root=root), L.n_trials("PROGRAM", root=root)
    return {"N_family": nf, "family": fam, "N_program": npg, "p_sidak_family": C.sidak(p, nf), "p_sidak_program": C.sidak(p, npg),
            "p_analytic": p_an, "p_analytic_sidak_family": C.sidak(p_an, nf), "p_analytic_sidak_program": C.sidak(p_an, npg)}


def main() -> list[dict]:
    rep = C.load("repro_all.json")
    if not rep.get("pass"):
        raise RuntimeError("D-COSTREP-0 did not pass: no target rows")
    R = C.load("stats_results.json")
    root = origin_root()
    rows = []
    d0 = {k: rep[k] for k in ("repro", "convention", "pit_m1", "pit_s3", "pit_c3", "kmax", "tfpeg_rows", "pass_c1m", "pass_tfpeg", "pass_spot")}
    d0["premise"] = {k: C.load(f"premise_{k}.json") for k in ("comparators", "sanity", "power", "pilot")}
    rows.append(C.record("D-COSTREP-0", "inconclusive", {"pass": rep["pass"], "items": d0, **_harsh(None, "OTHER", root)},
                         note="COSTREP step 0: COSTAUD tier means and COSTTRT rho reproduced exactly; 12/12 PIT rows per cache (m1, s3, c3) equal Lake.read_asof; COSTAUD's TradFi peg rows re-derived from c3 for AAPL/SPY/XAU (exact); minute convention. Descriptive."))
    c = R["H-MEC-C1M"]
    rows.append(C.record("H-MEC-C1M", c["verdict"], {"arm_verdicts": c["arm_verdicts"], "posthoc_descriptive_no_verdict": C.load("posthoc.json"), "decisive": c["decisive"], "holm": c["holm"],
                                                      "analytic_decisive": c["analytic_decisive"], "arms": c["arms"], "recorded": c["recorded"],
                                                      **_harsh(c["p_id"], "TREND_OVERLAY", root, c["p_id_analytic"])},
                         note="MEC-C1M: flow_1m taker / minute-REPEG peg / minute stop proxies vs COSTAUD's 3 s truth per unit, Nov and Dec; Spearman >= 0.9 (p10 > 0.85) and MAE <= 0.5 bp (stop: MARE <= 0.20); Holm over three arms; id = taker AND peg."))
    t = R["H-REP-TFPEG"]
    rows.append(C.record("H-REP-TFPEG", t["verdict"], {"primary": t["primary"], "symbols": t["symbols"], "S1_session": t["S1"], "S2_persistence": t["S2"],
                                                        "holm_secondaries": t["holm_secondaries"], "S1_pass": t["S1_pass"], "S2_pass": t["S2_pass"],
                                                        "arms": t["arms"], **_harsh(t["p_dec"], "TREND_OVERLAY", root, t["p_dec"])},
                         note="REP-TFPEG: COSTAUD's frozen TradFi peg rows (15-min grid, USD 100, fee gap 2.75), 35 symbols (CORZ, MARA excluded), two-way clustered mean vs 1.3 bp per part."))
    s = R["SPOT"]
    tr = {k: v for k, v in s["trait"].items() if k != "values"}
    rows.append(C.record("H-REP-COST-SPOT", s["verdicts"]["H-REP-COST-SPOT"], {"trait": tr, "values": s["trait"].get("values"), "mae_ratio": s["mae_ratio"],
                                                                               "p_holm": s["holm"]["H-REP-COST-SPOT"], "per_pair": s["per_pair"],
                                                                               **_harsh(tr["rule"].get("p_decisive"), "FORECAST", root, tr.get("p_analytic"))},
                         note="REP-COST-SPOT: spot per-pair taker slip at USD 100 (COSTAUD code on the s3 cache), Nov vs Dec, COSTTRT's trait rule; Holm with -P."))
    rows.append(C.record("H-REP-COST-SPOT-P", s["verdicts"]["H-REP-COST-SPOT-P"], {"peg": s["peg"], "peg_fee_free": s["peg_fee_free"], "btc_eth": s["btc_eth"],
                                                                                   "p_holm": s["holm"]["H-REP-COST-SPOT-P"],
                                                                                   **_harsh(s["peg"]["p_dec"], "TREND_OVERLAY", root, s["peg"]["p_dec"])},
                         note="REP-COST-SPOT-P: spot REPEG peg cost (tick from prices, fee gap 3.5 bp), two-way clustered mean vs 1.3 bp per part; Holm with REP-COST-SPOT."))
    C.save("recorded.json", rows)
    return rows


if __name__ == "__main__":
    for r in main():
        print(r["id"], r["verdict"])
