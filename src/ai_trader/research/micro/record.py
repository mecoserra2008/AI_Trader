"""MICRO verdicts and result rows (block BLOCK VERDICT RULE, registered 82a5790).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.micro.record summary|write
"""

from __future__ import annotations

import json
import sys

from ai_trader.research.micro import common as C


def pmax(xs) -> float:
    """Decisive p: the largest one-sided p; an untestable part (None) counts as 1 (it cannot pass)."""
    return max(1.0 if x is None else float(x) for x in xs)


def gather() -> dict:
    m1, m4, m2, mk, ox = (C.load(f) for f in ("min1.json", "min4.json", "min2.json", "mkh.json", "ofix.json"))
    dec = {
        "H-MIN-1a": pmax(m1["H-MIN-1a"]["primary"][p]["p_dir"] for p in ("A", "B")),
        "H-MIN-1s": pmax(m1["H-MIN-1s"]["primary"][p]["p_dir"] for p in ("A", "B")),
        "H-MIN-2": m2["decisive_p"], "H-MIN-4": m4["decisive_p"], "H-L2-MKH": mk["decisive_p"], "H-L2-OFIX": ox["decisive_p"],
    }
    adj = C.holm(dec)
    rows = {}

    def parts(res: dict, padj: float | None) -> dict:
        return {p: C.part_verdict(res[p]["p_dir"], res[p]["p_opp"], padj) for p in ("A", "B")}

    # primary
    r = m1["H-MIN-1"]["primary"]
    pv = parts(r, None)
    rows["H-MIN-1"] = {"parts": pv, "verdict": C.overall(pv["A"], pv["B"]), "p_dec": pmax(r[p]["p_dir"] for p in ("A", "B")),
                       "res": r, "extra": {"no_dup": m1["H-MIN-1"]["no_dup"], "descriptive": m1["descriptive"]}}
    for hid in ("H-MIN-1a", "H-MIN-1s"):
        r = m1[hid]["primary"]
        pv = parts(r, adj[hid])
        rows[hid] = {"parts": pv, "verdict": C.overall(pv["A"], pv["B"]), "p_dec": dec[hid], "p_holm": adj[hid], "res": r,
                     "extra": {"no_dup": m1[hid]["no_dup"]}}
    r = m2["m60_primary"]
    pv = parts(r, adj["H-MIN-2"])
    v = C.overall(pv["A"], pv["B"])
    if v == "supports" and not m2["floor_met"]:
        v = "inconclusive"
    rows["H-MIN-2"] = {"parts": pv, "verdict": v, "p_dec": dec["H-MIN-2"], "p_holm": adj["H-MIN-2"], "res": r,
                       "extra": {k: m2[k] for k in m2 if k not in ("m60_primary",)}}
    legs = {leg: parts(m4["primary"][leg], adj["H-MIN-4"]) for leg in ("pre", "post")}
    rows["H-MIN-4"] = {"parts": legs, "verdict": C.overall(*[legs[l][p] for l in legs for p in ("A", "B")]), "p_dec": dec["H-MIN-4"],
                       "p_holm": adj["H-MIN-4"], "res": m4["primary"], "extra": {k: m4[k] for k in m4 if k != "primary"}}
    ci = "supports" if (mk["comp_i_pass"] and adj["H-L2-MKH"] < 0.05) else ("contradicts" if mk["p_i_contra"] < 0.05 else "inconclusive")
    cii = "supports" if (mk["t_bu"] < 0 and adj["H-L2-MKH"] < 0.05) else ("contradicts" if mk["p_ii_contra"] < 0.05 else "inconclusive")
    rows["H-L2-MKH"] = {"parts": {"persistence": ci, "book_trait": cii}, "verdict": C.overall(ci, cii), "p_dec": dec["H-L2-MKH"],
                        "p_holm": adj["H-L2-MKH"], "res": mk, "extra": {}}
    r = ox["primary"]
    pv = parts(r, adj["H-L2-OFIX"])
    rows["H-L2-OFIX"] = {"parts": pv, "verdict": C.overall(pv["A"], pv["B"]), "p_dec": dec["H-L2-OFIX"], "p_holm": adj["H-L2-OFIX"],
                         "res": r, "extra": {k: ox[k] for k in ox if k != "primary"}}
    for hid, row in rows.items():
        row["deflation"] = C.sidak_n(row["p_dec"], C.FAMILY[hid])
    return {"rows": rows, "holm": adj, "decisive": dec}


def summary() -> dict:
    g = gather()
    return {k: {"verdict": v["verdict"], "parts": v["parts"], "p_dec": v["p_dec"], "p_holm": v.get("p_holm"),
                "sidak_fam": v["deflation"]["p_sidak_family"], "sidak_prog": v["deflation"]["p_sidak_program"]}
            for k, v in g["rows"].items()}


NOTES = {
    "H-MIN-1": "MICRO primary: minutes 0-1 spread vs the day's median minute-of-hour spread (LIQPIT minute cache, crypto perps)",
    "H-MIN-1a": "MICRO arm: settlement hours only",
    "H-MIN-1s": "MICRO arm: USDT 10k taker shortfall (half spread + uniform walk of depth within 25 bp)",
    "H-MIN-2": "MICRO: 60 s markout, liquidation-driven extreme OFI minus matched no-liquidation events",
    "H-MIN-4": "MICRO: payer-signed perp-spot basis change into / out of settlement, 14 Tier-A pairs",
    "H-L2-MKH": "MICRO (LEADS-2 item): per-coin 30 s markout persistence Nov -> Dec and the book-updates-per-trade slope",
    "H-L2-OFIX": "MICRO (LEADS-2 item): (5, 60] min signed move after extreme 3 s OFI, non-Tier-A perps + 20 spot books",
}


def write() -> list:
    g = gather()
    out = []
    d0 = {k: C.load(f) for k, f in (("as1_u2", "repro_as1_u2.json"), ("as1_micro", "repro_as1_micro.json"),
                                    ("liqpit", "repro_liqpit.json"), ("spot", "repro_spot.json"), ("pit", "repro_pit.json"),
                                    ("d0", "d0.json"))}
    spot_counts = {k: {"n": len(v), "ok": sum(c["ok"] for c in v)} for k, v in d0["spot"].items() if isinstance(v, list)}
    m = {"as1_u2": d0["as1_u2"], "as1_micro": d0["as1_micro"], "liqpit_cache": d0["liqpit"], "spot_checks": spot_counts,
         "pit": d0["pit"], **d0["d0"], "pass": {k: d0[k]["pass"] for k in ("as1_u2", "as1_micro", "liqpit", "spot", "pit")}}
    out.append(C.record("D-MICRO-0", "inconclusive", m, "MICRO step 0 (descriptive): reproductions, spot checks, PIT, D-MIC-0a/b",
                        data="data/research/micro; LIQPIT minute cache; lake liquidations / funding / instruments at 2026-12-29 05:30 UTC"))
    for hid, row in g["rows"].items():
        met = {"verdict_parts": row["parts"], "p_decisive": row["p_dec"], "p_holm_secondaries": row.get("p_holm"),
               "holm_family": list(C.SECONDARIES), **row["deflation"], "result": row["res"], "robustness_descriptive": row["extra"],
               "split": "Part A 2026-11-07..11-30 / Part B 2026-12-01..12-28 (internal clean_holdout split)",
               "as_of": C.AS_OF.isoformat(), "registered": "82a5790"}
        out.append(C.record(hid, row["verdict"], met, NOTES[hid], data="flow_3s via data/research/micro (+ LIQPIT minute cache for MIN-1)"))
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "summary"
    r = summary() if cmd == "summary" else write()
    print(json.dumps(C.jsonable(r), indent=1)[:8000])
