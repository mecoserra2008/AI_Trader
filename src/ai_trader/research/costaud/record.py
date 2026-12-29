"""COSTAUD: record the result rows (hypotheses.record, appended bytes captured for the AC-1 commit) from the saved outputs.
Refuses unless D-COSTAUD-0 passed (RB-1).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.costaud.record
"""

from __future__ import annotations

import json

from ai_trader.research.costaud import common as C


def _sidak(p, fam):
    from ai_trader.research import ledger as L

    nf, npg = L.n_trials(fam), L.n_trials("PROGRAM")
    return {"N_family": nf, "family": fam, "N_program": npg, "p_sidak_family": C.sidak(p, nf), "p_sidak_program": C.sidak(p, npg)}


def _strip(d):
    if isinstance(d, dict):
        return {k: _strip(v) for k, v in d.items() if k != "draws"}
    if isinstance(d, list):
        return [_strip(v) for v in d]
    return d


def main() -> list[dict]:
    rep = C.load("repro_all.json")
    if not rep.get("pass"):
        raise RuntimeError("D-COSTAUD-0 did not pass: no target rows")
    R = C.load("stats_results.json")
    rows = []
    d0 = {k: C.load(f"repro_{k}.json") for k in ("as1", "scale", "spot", "pit")}
    d0["premise"] = {k: C.load(f"premise_{k}.json") for k in ("comparators", "proxy", "counts", "pilot")}
    for k in ("comparators", "proxy"):
        d0["premise"][k] = {kk: vv for kk, vv in d0["premise"][k].items() if kk in ("checks", "rust_tests", "rank_le_10", "rank_le_50", "rank_turnover_tier_agree", "ln_turnover_flow_over_kline")}
    d0["premise"]["counts"] = {kk: vv for kk, vv in d0["premise"]["counts"].items() if kk not in ("tradfi_symbols",)}
    rows.append(C.record("D-COSTAUD-0", "inconclusive", {"pass": True, "items": d0, **_sidak(None, "OTHER")},
                         note="COSTAUD step 0: H-AS1 (published + MICRO-corrected pooling) and SCALE Y reproduced; spot checks; c3 = MICRO cache on shared columns; PIT. Descriptive."))
    holm = R["holm_secondaries"]["adjusted"]
    s = R["H-AUD-SLIPT"]
    rows.append(C.record("H-AUD-SLIPT", s["rule"]["verdict"], {"rule": s["rule"], "tests": _strip(s["tests"]), "desc": s["desc"], "robustness": _strip(s["robustness"]),
                                                               "per_symbol_share_gt2": s["per_symbol_share_gt2"], **_sidak(s["rule"]["p_id"], "FORECAST")},
                         note="AUD-SLIPT primary: two-sided taker slip vs 2.0 bp, mid / illiquid tiers, Part A Nov / Part B Dec."))
    for hid, fam in (("H-AUD-SLIPT-S", "FORECAST"), ("H-AUD-SLIPT-P", "FORECAST"), ("H-AUD-TFSLIP", "FORECAST")):
        x = R[hid]
        r = dict(x["rule"])
        ph = holm.get(hid)
        v = r["verdict"]
        if v == "supports" and not (ph is not None and ph < 0.05):
            v = "inconclusive"                                       # block Holm over the four secondaries
        rows.append(C.record(hid, v, {"rule": r, "p_holm_block": ph, "tests": _strip(x["tests"]), "desc": _strip(x.get("desc")),
                                      **{k: _strip(x[k]) for k in ("mid_trigger_robustness", "counts", "stop_by_session") if k in x}, **_sidak(r["p_id"], fam)},
                             note=f"COSTAUD {hid}; verdict after Holm over the four secondaries."))
    t = R["H-TRT-PEG"]
    ph = holm.get("H-TRT-PEG")
    rho = t["spearman"].get("rho")
    v = "supports" if (rho is not None and rho >= 0.5 and ph is not None and ph < 0.10) else ("contradicts" if t["contradicts"] else "inconclusive")
    rows.append(C.record("H-TRT-PEG", v, {"spearman": t["spearman"], "p_holm_block": ph, "desc": t["desc"], **_sidak(t["p_dec"], "TREND_OVERLAY")},
                         note="TRT-PEG: per-coin 15-min peg fill rate persistence, Nov -> Dec."))
    C.save("recorded.json", rows)
    return rows


if __name__ == "__main__":
    for r in main():
        print(r["id"], r["verdict"])
    print(json.dumps({"ok": True}))
