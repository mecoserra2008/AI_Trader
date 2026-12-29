"""TFRISK verdicts and result rows (block TFRISK in research/hypotheses.yaml).

Rules (registered):
- AUD-SIG-TFSESS (primary; two segments): per segment the stock / ETF cash arm passes iff lb95 > ln 1.2, L >= ln 1.5 and
  its Holm-adjusted p < 0.05 (Holm over the cash and closed arms of that segment); fails iff ub95 < ln 1.2.
  llm_in_sample supports iff it passes, contradicts iff it fails; clean_holdout supports iff IS supports and HO passes,
  contradicts iff HO fails; overall supports iff both support, contradicts iff either contradicts. The closed arm (L <=
  ln 0.67) and the commodity arm are reported with their own verdict labels in metrics.
- AUD-CORR-TF and AUD-D3-TFPX (clean holdout, Part A / Part B): a part supports iff it passes, contradicts iff it fails;
  Part B supports iff A supports and B passes, contradicts iff B fails; overall as above.
- Harsh readings: Sidak at ledger.n_trials(FORECAST) and n_trials('PROGRAM') from an origin copy of the ledger, on the
  decisive p (the larger part / segment p) and on the analytic companion p; programme Holm over the three primaries.
One row per segment for AUD-SIG-TFSESS, one clean_holdout row for the others, one pooled descriptive row for D-TFRISK-0.
The later read AUD-CORR-TF-L gets no row now.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tfrisk.record record <registered> <premise>
"""

from __future__ import annotations

import sys
from pathlib import Path

from . import common as C
from . import stats as ST

IDS = ("AUD-SIG-TFSESS", "AUD-CORR-TF", "AUD-D3-TFPX")
PREMISE = ("comparator", "proxy", "counts", "sanity", "power")


def origin_root() -> Path:
    r = C.OUT / "origin_root"
    for rel in ("research/ledger/trials.yaml", "research/ledger/forward_reads.yaml", "research/hypotheses.yaml",
                "research/hypotheses_results.jsonl", "scripts/ops/desk_start.sh"):
        p = C.guard(r / rel)
        p.write_text(C.origin_text(rel), encoding="utf-8", newline="\n")
    return r


def label(ok: bool, bad: bool) -> str:
    return "supports" if ok else ("contradicts" if bad else "inconclusive")


def decide() -> dict:
    ts, co, d3 = C.load("res_tfsess.json"), C.load("res_corr.json"), C.load("res_d3.json")
    V, dec, an, extra = {}, {}, {}, {}
    # AUD-SIG-TFSESS: Holm over {cash, closed} within each segment
    seg = {}
    for s in ("IS", "HO"):
        cash, closed = ts["segments"][s]["stock_etf:cash"], ts["segments"][s]["stock_etf:closed"]
        h = ST.holm({"cash": cash["p"], "closed": closed["p"]})
        ha = ST.holm({"cash": cash["p_an"], "closed": closed["p_an"]})
        ok = bool(cash["lb95"] is not None and cash["lb95"] > ST.math.log(1.2) and cash["L"] >= ST.math.log(1.5) and h.get("cash", 1) < 0.05)
        seg[s] = {"pass": ok, "fail": bool(cash["fail"]), "holm": h, "holm_an": ha,
                  "closed_label": "supports" if (closed["ub95"] is not None and closed["ub95"] < ST.math.log(0.67) and h.get("closed", 1) < 0.05)
                  else ("contradicts" if closed["fail"] else "inconclusive"),
                  "commodity_cash_label": label(ts["segments"][s]["commodity:cash"]["pass"], ts["segments"][s]["commodity:cash"]["fail"])}
    va, vb, ov = ST.two_part(seg["IS"]["pass"], seg["IS"]["fail"], seg["HO"]["pass"], seg["HO"]["fail"])
    V["AUD-SIG-TFSESS"] = {"A": va, "B": vb, "overall": ov}
    dec["AUD-SIG-TFSESS"] = max(seg[s]["holm"].get("cash", 1.0) for s in ("IS", "HO"))
    an["AUD-SIG-TFSESS"] = max((seg[s]["holm_an"].get("cash") or 1.0) for s in ("IS", "HO"))
    extra["AUD-SIG-TFSESS"] = seg
    for hid, r in (("AUD-CORR-TF", co["parts"]), ("AUD-D3-TFPX", d3["parts"])):
        va, vb, ov = ST.two_part(r["A"]["pass"], r["A"]["fail"], r["B"]["pass"], r["B"]["fail"])
        V[hid] = {"A": va, "B": vb, "overall": ov}
        dec[hid] = max((r[q]["p"] if r[q]["p"] is not None else 1.0) for q in "AB")
        an[hid] = max((r[q]["p_an"] if r[q].get("p_an") is not None else 1.0) for q in "AB")
    return {"verdicts": V, "decisive": dec, "analytic": an, "tfsess_segments": extra["AUD-SIG-TFSESS"],
            "programme_holm": ST.holm(dec), "programme_holm_analytic": ST.holm(an)}


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials

    D = decide()
    root = origin_root()
    fam = family_of("DESKAUD", root=root)
    n = {fam: n_trials(fam, root=root), "PROGRAM": n_trials("PROGRAM", root=root)}
    D["family"], D["n_trials"] = fam, n
    D["sidak"] = {h: {"family": ST.sidak(p, n[fam]), "program": ST.sidak(p, n["PROGRAM"])} for h, p in D["decisive"].items()}
    D["analytic_sidak"] = {h: {"p": p, "family": ST.sidak(p, n[fam]), "program": ST.sidak(p, n["PROGRAM"])} for h, p in D["analytic"].items()}
    C.save("verdicts.json", D)
    return D


def record(registered: str, premise_commit: str) -> list[dict]:
    C.registry_patch()
    V = verdicts()
    pr = {p: C.load(f"premise_{p}.json") for p in PREMISE}
    common = {"registered": registered, "premise_commit": premise_commit, "n_trials": V["n_trials"], "family_ledger": V["family"],
              "programme_holm": V["programme_holm"], "programme_holm_analytic": V["programme_holm_analytic"]}
    rows = [C.record("D-TFRISK-0", "pooled", "inconclusive",
                     {**common, "descriptive": True, "checks": {p: r["checks"] for p, r in pr.items()},
                      "power": {k: v for k, v in pr["power"].items() if k != "checks"}, "btc_state": pr["counts"]["btc_state"],
                      "tfsess_counts": pr["counts"]["tfsess"]},
                     note="TFRISK step 0: premise checks pass (sigma, corr and BTC D3 reproduced; validity proxy 99.9 %); AUD-SIGRANGE-TF not registered (premise wrong); descriptive")]
    ts, co, d3 = C.load("res_tfsess.json"), C.load("res_corr.json"), C.load("res_d3.json")
    h = "AUD-SIG-TFSESS"
    v = V["verdicts"][h]
    for s, segname, verdict in (("IS", "llm_in_sample", v["A"]), ("HO", "clean_holdout", v["B"])):
        m = {**common, "family": "DESKAUD", "overall": v["overall"], "segment_verdict": verdict, "decisive_p": V["decisive"][h],
             "sidak": V["sidak"][h], "analytic": V["analytic_sidak"][h], "segment_rules": V["tfsess_segments"][s],
             "arms": ts["segments"][s], "per_symbol": ts["per_symbol"][s]}
        rows.append(C.record(h, segname, verdict, m, note=f"TFRISK {h} {segname}: {verdict} (overall {v['overall']})"))
    for h, r, extra in (("AUD-CORR-TF", co, {"control": co["control"], "per_symbol": co["per_symbol"]}),
                        ("AUD-D3-TFPX", d3, {"crypto_arm": d3["crypto_arm"]})):
        v = V["verdicts"][h]
        m = {**common, "family": "DESKAUD", "overall": v["overall"], "part_A_verdict": v["A"], "part_B_verdict": v["B"],
             "decisive_p": V["decisive"][h], "sidak": V["sidak"][h], "analytic": V["analytic_sidak"][h],
             "part_A": r["parts"]["A"], "part_B": r["parts"]["B"], **extra,
             "segment_note": "clean_holdout only (post-cutoff, one regime); Part A / Part B internal split, not an LLM-cutoff holdout"}
        rows.append(C.record(h, "clean_holdout", v["overall"], m, note=f"TFRISK {h}: {v['overall']} (A {v['A']}, B {v['B']})"))
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "verdicts":
        import json

        print(json.dumps(C.jsonable(verdicts()), indent=1)[:4000])
    elif sys.argv[1] == "record":
        for row in record(sys.argv[2], sys.argv[3]):
            print(row["id"], row["segment"], row["verdict"])
