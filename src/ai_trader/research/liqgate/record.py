"""LIQGATE verdicts and result rows (research/hypotheses_pending/LIQGATE.yaml).

Rules (registered):
- H-REP-WS05-10-NP (primary, raw): a part passes iff the day-bootstrap lb95 of RR > 1; fails iff ub95 < 1.25.
- Secondaries (Holm over their decisive p): -NP-BTC (as the primary, on the BTC-matched cells), H-AUD-D3LIQ-DECAY ((0, 60]
  bucket: passes iff ub95 of C_liq < 1, fails iff lb95 > 1), H-MEC-LQ-LAG (passes iff lb95 of the p90 ratio > 1, ratio >= 2
  and p90(cluster) >= 2 s; fails iff ub95 < 2), H-TRT-LQBURST / H-TRT-LQELAST (one A-vs-B statistic: passes iff rho >= 0.2
  and permutation p < 0.05; fails iff the Fisher 95 % upper bound < 0.2). Decisive p = the larger of the two parts'
  bootstrap p (one p for a trait). A secondary supports only if it passes AND its Holm-adjusted decisive p < 0.05.
- Two-part ids: Part A supports iff it passes, contradicts iff it fails; Part B supports iff A supports and B passes,
  contradicts iff B fails; overall supports iff both support, contradicts iff either contradicts, else inconclusive.
- Harsh readings: Sidak at ledger.n_trials(FORECAST) and ('PROGRAM') from origin's ledger (LIQGATE_LEDGER_ROOT), on the
  decisive p (bootstrap floor 1 / 2001, permutation floor 1 / 10001) and on the analytic companion (not floored).
One clean_holdout row per id (parts in metrics), plus D-LIQGATE-0 (pooled, descriptive).

    LIQGATE_LEDGER_ROOT=<origin copy> LIQGATE_REGISTRY=<origin hypotheses.yaml> PYTHONIOENCODING=utf-8 \
        .venv/Scripts/python.exe -m ai_trader.research.liqgate.record verdicts|record <registered> <premise>
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from . import common as C

PRIMARY = "H-REP-WS05-10-NP"
SECONDARY = ("H-REP-WS05-10-NP-BTC", "H-AUD-D3LIQ-DECAY", "H-TRT-LQBURST", "H-TRT-LQELAST", "H-MEC-LQ-LAG")
FAMILY = {"H-REP-WS05-10-NP": "jumps", "H-REP-WS05-10-NP-BTC": "jumps", "H-AUD-D3LIQ-DECAY": "DESKAUD", "H-TRT-LQBURST": "TRAIT",
          "H-TRT-LQELAST": "TRAIT", "H-MEC-LQ-LAG": "LIQ"}
ORIG = {"H-REP-WS05-10-NP": "H-WS05-10 (23-coin pool, 1m LM jumps, Nov 2026): RR (0,5] 14.4, (30,60] 6.3, (0,60] 7.08 vs a matched cell",
        "H-REP-WS05-10-NP-BTC": "H-REP-D3PX-BN: BTC-elevated bins carry 2.5-2.6x a non-pool coin's baseline (Binance)",
        "H-AUD-D3LIQ-DECAY": "H-AUD-D3: calibration in elevated bins 0.73 (A) / 0.48 (B); liq-dominated elevated bins 4.0x / 1.6x mu",
        "H-TRT-LQBURST": "none (new trait)", "H-TRT-LQELAST": "none (new trait)", "H-MEC-LQ-LAG": "none (mechanical)"}


def _two(ra: dict, rb: dict) -> tuple[str, str, str]:
    return C.two_seg(ra["pass"], ra["fail"], rb["pass"], rb["fail"])


def seg_rules() -> dict:
    n = C.load("res_np.json")
    d = C.load("res_decay.json")
    b = C.load("res_burst.json")["burst"]
    e = C.load("res_elast.json")["elast"]
    lg = C.load("res_lag.json")
    an = lambda r, k="p_gt": (r.get("analytic") or {}).get(k)  # noqa: E731
    out = {
        "H-REP-WS05-10-NP": {"A": n["A"]["primary"], "B": n["B"]["primary"], "p": max(n["A"]["primary"]["p"], n["B"]["primary"]["p"]),
                             "p_an": max(an(n["A"]["primary"]) or 1.0, an(n["B"]["primary"]) or 1.0)},
        "H-REP-WS05-10-NP-BTC": {"A": n["A"]["btc"], "B": n["B"]["btc"], "p": max(n["A"]["btc"]["p"], n["B"]["btc"]["p"]),
                                 "p_an": max(an(n["A"]["btc"]) or 1.0, an(n["B"]["btc"]) or 1.0)},
        "H-AUD-D3LIQ-DECAY": {"A": d["A"]["0_60"], "B": d["B"]["0_60"], "p": max(d["A"]["0_60"]["p"], d["B"]["0_60"]["p"]),
                              "p_an": max(an(d["A"]["0_60"], "p_lt") or 1.0, an(d["B"]["0_60"], "p_lt") or 1.0)},
        "H-MEC-LQ-LAG": {"A": lg["A"], "B": lg["B"], "p": max(lg["A"]["p"], lg["B"]["p"]), "p_an": max(an(lg["A"]) or 1.0, an(lg["B"]) or 1.0)},
        "H-TRT-LQBURST": {"T": b, "p": b["p_perm"], "p_an": b.get("p_fisher") or 1.0},
        "H-TRT-LQELAST": {"T": e, "p": e["p_perm"], "p_an": e.get("p_fisher") or 1.0},
    }
    return out


def decide() -> dict:
    sr = seg_rules()
    dec = {h: v["p"] for h, v in sr.items()}
    hp = C.holm({h: dec[h] for h in SECONDARY})
    hp_an = C.holm({h: sr[h]["p_an"] for h in SECONDARY})
    hp_all = C.holm(dec)
    V = {}
    for h, v in sr.items():
        g = True if h == PRIMARY else (hp[h] is not None and hp[h] < 0.05)
        if "T" in v:
            t = v["T"]
            ov = "supports" if (t["pass"] and g) else "contradicts" if t["fail"] else "inconclusive"
            V[h] = {"A": None, "B": None, "overall": ov}
        else:
            a = dict(v["A"], **{"pass": v["A"]["pass"] and g})
            b = dict(v["B"], **{"pass": v["B"]["pass"] and g})
            va, vb, ov = _two(a, b)
            V[h] = {"A": va, "B": vb, "overall": ov}
    return {"segments": sr, "decisive": dec, "analytic": {h: v["p_an"] for h, v in sr.items()}, "holm_secondaries": hp,
            "holm_secondaries_analytic": hp_an, "holm_programme_all6": hp_all, "verdicts": V}


def verdicts() -> dict:
    from ai_trader.research.ledger import family_of, n_trials

    D = decide()
    env = os.environ.get("LIQGATE_LEDGER_ROOT")
    root = Path(env) if env else None
    fam = family_of("jumps", root=root)
    assert all(family_of(f, root=root) == fam for f in FAMILY.values()), "every LIQGATE family must map to one ledger family"
    n_f, n_p = n_trials(fam, root=root), n_trials("PROGRAM", root=root)
    D["family"] = fam
    D["n_trials"] = {fam: n_f, "PROGRAM": n_p}
    D["sidak"] = {h: {"family": C.sidak(p, n_f), "program": C.sidak(p, n_p)} for h, p in D["decisive"].items()}
    D["analytic_sidak"] = {h: {"p": p, "family": C.sidak(p, n_f), "program": C.sidak(p, n_p)} for h, p in D["analytic"].items()}
    C.save("verdicts.json", D)
    return D


def record(registered: str, premise_commit: str) -> list[dict]:
    from . import run as R

    R.registry()                                   # in-memory registry patch (LIQGATE_REGISTRY)
    V = verdicts()
    pr = {p: C.load(f"premise_{p}.json") for p in ("constants", "repro_ws05", "repro_gateaud", "repro_d3x", "coverage", "proxy", "units", "pit", "sanity")}
    common = {"registered": registered, "premise_commit": premise_commit, "n_trials": V["n_trials"], "holm_secondaries": V["holm_secondaries"],
              "holm_secondaries_analytic": V["holm_secondaries_analytic"], "holm_programme_all6": V["holm_programme_all6"]}
    rows = [C.record("D-LIQGATE-0", "pooled", "inconclusive", {**common, "descriptive": True, "checks": {p: r["checks"] for p, r in pr.items()},
                                                               "coverage": pr["coverage"]["per_part"], "proxy": pr["proxy"]["agreement"]},
                     note="LIQGATE step 0: every premise check passes (constants, reproductions, coverage, proxy, units, PIT, sanity); descriptive")]
    for h in (PRIMARY, *SECONDARY):
        v = V["verdicts"][h]
        s = V["segments"][h]
        m = {**common, "source_numbers": ORIG[h], "family": FAMILY[h], "overall": v["overall"], "part_A_verdict": v["A"], "part_B_verdict": v["B"],
             "decisive_p": V["decisive"][h], "holm_p": V["holm_secondaries"].get(h), "sidak": V["sidak"][h], "analytic": V["analytic_sidak"][h],
             "segment_note": "clean_holdout only (liquidations start 2026-11-08); internal split Part A / Part B, one Nov-Dec regime"}
        if "T" in s:
            m["trait"] = {k: x for k, x in s["T"].items() if k != "symbols"}
            m["symbols"] = s["T"].get("symbols")
        else:
            m["part_A"], m["part_B"] = s["A"], s["B"]
        note = f"LIQGATE {h}: {v['overall']} (A {v['A']}, B {v['B']})"
        ph = C.OUT / "posthoc_cells.json"
        if h in ("H-REP-WS05-10-NP", "H-REP-WS05-10-NP-BTC") and ph.is_file():
            P = C.load("posthoc_cells.json")
            k = "primary_alt" if h == "H-REP-WS05-10-NP" else "btc_alt"
            m["post_hoc_diagnostic"] = {"note": "POST HOC (after results): matched-cell pseudo-count centred on the coin-part rate instead of 0.5; descriptive, not the verdict",
                                        **{p_: {x: P[p_][k].get(x) for x in ("rr", "lb95", "ub95", "p", "exp")} for p_ in ("A", "B")},
                                        "btc_cell_n_median": {p_: P[p_]["btc_cell_n_median"] for p_ in ("A", "B")}}
            if h == "H-REP-WS05-10-NP-BTC":
                m["artefact_flag"] = "the registered 0.5 pseudo-count inflates small BTC-split cells (median 117 bins in Part A); with a coin-centred pseudo-count RR is 2.51 [1.32, 3.51] (A) / 4.77 [3.39, 6.52] (B): the recorded contradiction does not stand as evidence"
                note += "; ARTEFACT: small-cell pseudo-count (see metrics.artefact_flag)"
        rows.append(C.record(h, "clean_holdout", v["overall"], m, note=note))
    return rows


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "verdicts"
    if cmd == "verdicts":
        print(json.dumps(C.jsonable(verdicts()), indent=1)[:6000])
    else:
        print(len(record(sys.argv[2], sys.argv[3])), "rows recorded")
