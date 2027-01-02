"""DEADZ bookkeeping (added after the run; not frozen): result rows via hypotheses.record (captured appends) and the programme's
diary entries.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.deadz.record rows diary
"""

from __future__ import annotations

import json
import sys

from . import common as C

DIARY_PATH = C.OUT / "diary_entries.json"


def sidak(p: float, n: int) -> float:
    return float(1.0 - (1.0 - min(max(p, 0.0), 1.0)) ** n)


def rows() -> list[dict]:
    r, pr = C.load("res.json"), C.load("premise.json")
    m, a = r["PH-V11-DEADZ-0509"], r["arms"]
    nf = C.n_trials(C.ledger_family(C.FAM_V11))
    p = m["p"]["p_lo"]
    ov = a["overlay_2005_09"]
    nl = pr["nulls"]
    metrics = {"M": m["M"], "n_bin": m["n_bin"], "lines": m["lines"], "p": m["p"], "decisive_p": p, "holm": p,
               "sidak_family": sidak(p, nf), "n_family": nf, "ledger_family": C.ledger_family(C.FAM_V11), "registry_family": C.FAM_V11,
               "prior": C.PRIOR["PH-V11-DEADZ-0509"], "post_hoc": True, "tier3a": False,
               "power_x05": {k: v["haircut_x05"] for k, v in nl["power"].items()},
               "premise_fixes": ["support line widest q025 (q05: common-shift held-out false support 6.7 %)",
                                 "overlay family risk-matched (plain zeroing removes ~5x the gross risk; power <= 0.01)",
                                 "overlay lines q025 / q975 (q95 held-out false support 7.2 % / 5.6 %)"],
               "arms": {k: a[k] for k in ("raw_z", "bins_demeaned", "bins_raw", "by_class", "by_year", "leave_one_year_out")},
               "overlay_2005_09": {k: ov[k] for k in ("D", "sr_dz", "sr_v11", "dSR_daily", "lo", "hi", "verdict", "riskmatched", "boot",
                                                     "arm_plain_randflat", "flat_share_live", "turnover_v11", "turnover_dz",
                                                     "traded_risk_ratio", "gross_risk_ratio", "weeks")}}
    ar = a["raw_z"]
    note = (f"DEADZ PH-V11-DEADZ-0509 llm_in_sample (post hoc; 2005-09, effectively 2006-09): M = mean sign(S) x demeaned z over "
            f"{m['n_bin']} market-weeks with 0 < |S| < 5 = {m['M']:+.4f} vs lines {m['lines']['lo']:+.4f} / {m['lines']['hi']:+.4f} "
            f"(lower p {p:.2f}); raw-z arm {ar['M']:+.4f} on {ar['n']} ({ar['lo']:+.4f} / {ar['hi']:+.4f}); overlay arm 2005-09 weekly "
            f"dSR {ov['D']:+.3f} vs {ov['lo']:+.3f} / {ov['hi']:+.3f} ({ov['verdict']}), traded risk x{ov['traded_risk_ratio']:.3f}, "
            f"gross risk x{ov['gross_risk_ratio']:.3f}; power x0.5 0.02-0.08")
    out = [C.record("PH-V11-DEADZ-0509", "llm_in_sample", m["verdict"], metrics, note, data="data/research/deadz/res.json")]
    b = pr["build"]
    out.append(C.record("D-DEADZ-P", "llm_in_sample", "inconclusive",
                        {"descriptive": True, "checks": pr["checks"], "n_pass": pr["n_pass"], "rb1": b["rb1"], "units": b["units"],
                         "counts": b["counts"], "positions": b["positions"], "printed_2005_09": b["printed_2005_09"],
                         "lines": nl["lines"], "rates_heldout": nl["rates_heldout"], "fix_before": nl["fix"]["before"],
                         "naive_M_lt_0": nl["naive_M_lt_0"], "power": nl["power"], "feed": pr["fwd"]["feed"],
                         "fwd_sets": pr["fwd"]["proxy"]["sets"], "fwd_families": pr["fwd"]["proxy"]["families"], "tier3a": False},
                        "DEADZ premise descriptive (placeholder verdict); RB-1 exact (17 / 17); demeaned bin 1,838 (2005 lost); dead zone "
                        "6.1 % of gross risk, traded risk +1.8 % when flattened; three fixes disclosed",
                        data="data/research/deadz/premise.json"))
    C.log("[record]", [(x["id"], x["segment"], x["verdict"]) for x in out])
    return out


def diary() -> None:
    for e in json.loads(DIARY_PATH.read_text(encoding="utf-8")):
        C.diary(e["kind"], e["title"], e["body"], hyps=tuple(e.get("hyps", ("PH-V11-DEADZ-0509", "OVL-V11-DEADZ-F"))))
    C.log("[diary] done")


if __name__ == "__main__":
    for step in (sys.argv[1:] or ["rows"]):
        {"rows": rows, "diary": diary}[step]()
