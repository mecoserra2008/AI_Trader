"""LEADS bookkeeping (added after the run; not frozen): multiplicity and the result rows via hypotheses.record (captured appends).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.leads.record
"""

from __future__ import annotations

from . import common as C

IDS = ("MEC-DRVHEDGE-BY", "MEC-CASC2-BN")


def multiplicity(res: dict) -> dict:
    p = {h: res[h]["decisive_p"] for h in IDS}
    nf, npg = C.n_trials("FORECAST"), C.n_trials("PROGRAM")
    out = {"p": p, "holm": C.DX.holm(p) if hasattr(C.DX, "holm") else None, "n_forecast": nf, "n_program": npg,
           "sidak_forecast": {h: C.DX.sidak(v, nf) for h, v in p.items()}, "sidak_program": {h: C.DX.sidak(v, npg) for h, v in p.items()},
           "family_label_check": C.ledger_family("DESKAUD")}
    C.save("multiplicity.json", out)
    return out


def record() -> list[dict]:
    res, pr = C.load("res.json"), C.load("premise.json")
    mu = multiplicity(res)
    rows = []
    for h in IDS:
        r = res[h]
        key = "IS"
        for seg, ck in (("llm_in_sample", key), ("clean_holdout", "HO")):
            c = r["cells"][ck]
            arm = r["arms"][ck]
            hed = arm.get("R72") if h == "MEC-DRVHEDGE-BY" else arm.get("hR72")
            m = {"D": c["D"], "se": c["se"], "t": c["t"], "lo": c["lo"], "hi": c["hi"], "p_lo": c["p_lo"], "p_hi": c["p_hi"], "G": c["G"],
                 "n_a": c["n_a"], "n_b": c["n_b"], "mean_a": c["mean_a"], "mean_b": c["mean_b"],
                 "arm_other": {k: hed.get(k) for k in ("D", "se", "t", "lo", "hi", "p_lo", "p_hi")} if hed else None,
                 "holm": (mu["holm"] or {}).get(h), "sidak_forecast": mu["sidak_forecast"][h], "sidak_program": mu["sidak_program"][h],
                 "n_forecast": mu["n_forecast"], "n_program": mu["n_program"], "tier3a": False, "post_hoc": True, "prior": C.PRIOR[h],
                 "premise_power_-0.2": pr["power"][h][ck]["0.2"]}
            if h == "MEC-CASC2-BN":
                m["eras"] = {e: {k: r["cells"][e][k] for k in ("D", "t", "lo", "hi", "n_a", "n_b")} for e in C.IS_ERAS}
            what = ("BTC-beta-hedged R72 (point on - off), by stream" if h == "MEC-DRVHEDGE-BY" else "net R72 (cascade - one-stop), bn universe L, same-bet classes")
            note = (f"LEADS {h} {seg}: {what}; D {c['D']:+.4f}, t {c['t']:+.2f} vs lines {c['lo']:.3f} / {c['hi']:.3f}; "
                    f"{'net' if h == 'MEC-DRVHEDGE-BY' else 'hedged'} arm D {hed['D']:+.4f} t {hed['t']:+.2f}")
            rows.append(C.record(h, seg, r["verdicts"][seg], m, note, data=str(C.OUT / "res.json").replace("\\", "/").split("AI_Trader/")[-1]))
    d = C.load("premise.json")
    rows.append(C.record("D-LEADS-P", "llm_in_sample", "inconclusive", {"descriptive": True, "checks": d["checks"], "n_pass": d["n_pass"],
                                                                         "registered": d["registered"], "ip1": d["ip1"], "tier3a": False},
                         "LEADS premise descriptive (placeholder verdict)", data="data/research/leads/premise.json"))
    C.log("[record]", len(rows), [(x["id"], x["segment"], x["verdict"]) for x in rows])
    return rows


if __name__ == "__main__":
    record()
