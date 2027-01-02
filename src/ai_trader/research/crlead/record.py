"""CRLEAD bookkeeping (added after the run; not frozen): multiplicity and the result rows via hypotheses.record (captured appends).
The forward id OSA-SHORTBR-TAIL-F and the later read DIR-STOPBURST-BASK-L have no result yet (they read in 2028).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.crlead.record
"""

from __future__ import annotations

from . import common as C

HID = "DIR-STOPBURST-BASK"
ARM_KEYS = ("n", "M", "t_cr1", "hi", "lo", "placebo_centre", "p_hi", "p_lo", "pass", "contra")


def record() -> list[dict]:
    res, pr = C.load("res.json"), C.load("premise.json")
    nu = C.load("premise_nulls.json")
    nt = {f: C.n_trials(f) for f in ("FORECAST", "PROGRAM")}
    p = res["primary"]["IS"]["p_hi"]
    mult = {"decisive_p": p, "holm": p, "n_forecast": nt["FORECAST"], "n_program": nt["PROGRAM"],
            "sidak_forecast": 1 - (1 - p) ** nt["FORECAST"], "sidak_program": 1 - (1 - p) ** nt["PROGRAM"],
            "family_label_check": C.ledger_family("DESKAUD")}
    C.save("multiplicity.json", mult)
    arms = res["arms"]

    def arm(a: str, c: str) -> dict | None:
        d = (arms.get(a) or {}).get(c)
        return {k: d.get(k) for k in ARM_KEYS} if isinstance(d, dict) and not d.get("skipped") else None

    rows = []
    for seg, ck in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
        c = res["primary"][ck]
        m = {k: c.get(k) for k in ("n", "episodes", "M", "median", "share_pos", "t_cr1", "se_cr1", "G", "hi", "lo", "placebo_centre",
                                   "p_hi", "p_lo", "M_long_stopped", "M_short_stopped", "n_long_stopped", "by_family")}
        m.update({"K": res["K"], "holm": mult["holm"], "sidak_forecast": mult["sidak_forecast"], "sidak_program": mult["sidak_program"],
                  "n_forecast": nt["FORECAST"], "n_program": nt["PROGRAM"], "tier3a": False, "prior": C.PRIOR[HID],
                  "premise_power_0.2": nu[ck]["power_above_centre"]["0.2"], "premise_power_0.2_haircut": nu[ck]["power_above_centre_haircut"]["0.2"],
                  "arms": {a: arm(a, ck) for a in ("h24", "h168", "no_dominance", "K3", "long_stopped_only", "short_stopped_only",
                                                   "btc_hedged", "declustered")},
                  "arm_bybit_only": (arms.get("bybit_only") or {}).get(ck), "arm_net_and_raw": (arms.get("net_and_raw") or {}).get(ck)})
        if ck == "IS":
            m["eras"] = {e: {k: res["primary"][e].get(k) for k in ("n", "M", "t_cr1", "hi", "lo", "placebo_centre", "p_hi", "p_lo")}
                         for e in C.IS_ERAS}
        if isinstance(m["arm_bybit_only"], dict):
            m["arm_bybit_only"] = {k: m["arm_bybit_only"].get(k) for k in ARM_KEYS}
        note = (f"CRLEAD {HID} {seg}: mean basket 72 h move signed against the stopped side after a spec A stop burst (K {res['K']}, "
                f"dominance 0.75), sigma_72 units; M {c['M']:+.3f} (n {c['n']}) vs lines {c['lo']:.3f} / {c['hi']:.3f}; near-placebo "
                f"centre {c['placebo_centre']:+.3f}; BTC-hedged arm {(arm('btc_hedged', ck) or {}).get('M')}")
        rows.append(C.record(HID, seg, res["verdicts"][seg], m, note, data="data/research/crlead/res.json"))
    rows.append(C.record("D-CRLEAD-P", "llm_in_sample", "inconclusive",
                         {"descriptive": True, "checks": pr["checks"], "n_pass": sum(bool(v) for v in pr["checks"].values()), "K": pr["K"],
                          "registered": pr["registered"], "ip1": pr["ip1"], "tier3a": False},
                         "CRLEAD premise descriptive (placeholder verdict)", data="data/research/crlead/premise.json"))
    C.log("[record]", len(rows), [(x["id"], x["segment"], x["verdict"]) for x in rows])
    return rows


if __name__ == "__main__":
    record()
