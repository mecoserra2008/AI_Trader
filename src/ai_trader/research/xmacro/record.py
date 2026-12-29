"""Record XMACRO results (data/research/xmacro/results.json) with hypotheses.record(): two rows per verdict id
(llm_in_sample, clean_holdout) and one pooled descriptive row for D-XMAC-0. H-XMAC-1L gets no row until its read.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.xmacro.record
"""

from __future__ import annotations

import json

from ai_trader.research.hypotheses import record
from ai_trader.research.xmacro import common as C

DATA = "data/research/xmacro/results.json"
LOSS = {
    "H-XMAC-1": "QLIKE of Monday ES/NQ Garman-Klass variance; A = HAR + VIX9D + ln crypto weekend RV vs B = HAR + VIX9D",
    "H-XMAC-1r": "QLIKE; R = A + |weekend return| vs B",
    "H-XMAC-1ES": "QLIKE ES; A vs B", "H-XMAC-1NQ": "QLIKE NQ; A vs B", "H-XMAC-1YM": "QLIKE YM; A vs B",
    "H-XMAC-1RTY": "QLIKE RTY; A vs B",
    "H-XMAC-1s": "in-segment DK slope of ln GK(Monday) on ln crypto weekend RV (ES+NQ stacked)",
    "H-XMAC-2": "class-averaged QLIKE of next-5-session futures variance; pooled HAR + dNFCI vs pooled HAR",
    "H-XMAC-3": "QLIKE of next-24h BTC/ETH RV from 22:00 UTC; HAR + DVOL + dlogVIX vs HAR + DVOL",
    "H-XMAC-3e": "QLIKE next-24h BTC/ETH RV; + dlogVIX + ln GK_ES vs HAR + DVOL",
    "H-XMAC-4": "in-segment DK slope of next-7d ln RV on ln(VIX9D/VIX3M) (BTC+ETH stacked)",
    "H-XMAC-4d": "QLIKE next-7d BTC/ETH RV; + ln(VIX9D/VIX3M) vs HAR + DVOL",
    "H-XMAC-6": "QLIKE next-7d BTC/ETH RV from the NFCI release; + dNFCI vs HAR + DVOL",
    "H-XMAC-7": "QLIKE next-week CL/GC Garman-Klass variance; HAR + weekly GRI vs HAR",
}


def main() -> list[dict]:
    res = json.loads((C.ROOT / DATA).read_text(encoding="utf-8"))
    mt = res["multiple_testing"]
    rows = []
    d0 = res["D-XMAC-0"]
    rows.append(record("D-XMAC-0", "pooled", "inconclusive", {
        "descriptive": True, "a_daily_span": d0["a_daily_span"], "b_ext_vs_cotx": d0["b_ext_vs_cotx"],
        "c_lake": d0["c_lake"]["summary"], "d_volmon": d0["d_volmon"], "daily_cleaning": d0["daily_cleaning"],
        "nfci_coverage": res["nfci_coverage"]}, note="descriptive checks; 'inconclusive' is the placeholder", data=DATA))
    extra = {"H-XMAC-1": {"n_eval": res.get("n_eval"), "eligible": res.get("eligible"), "robustness": res.get("robustness")},
             "H-XMAC-2": {"by_class": res.get("xmac2_by_class"), "n": res.get("xmac2_n"), "coefs_last": res.get("xmac2_coefs_last")},
             "H-XMAC-3": {"rob": res.get("xmac3_rob"), "n": res.get("xmac3_n")},
             "H-XMAC-4": {"rob": res.get("xmac4_rob"), "n": res.get("xmac4_n")},
             "H-XMAC-4d": {"n": res.get("xmac4_n")},
             "H-XMAC-6": {"n": res.get("xmac6_n")},
             "H-XMAC-7": {"per_asset": res.get("xmac7_per_asset"), "n": res.get("xmac7_n")}}
    for k in C.VERDICT_IDS:
        if k not in res or k not in res["verdicts"]:
            continue
        v = res["verdicts"][k]
        for seg in ("llm_in_sample", "clean_holdout"):
            m = {"verdict_overall": v["overall"], "loss_or_test": LOSS[k], "test": res[k][seg],
                 "multiple_testing": {"p_is_registered": mt["p_is"].get(k), "holm_block": mt["holm"].get(k),
                                      "bh_q_block": mt["bh"].get(k), "n_trials_forecast": mt["n_trials_forecast"],
                                      "sidak_ledger": mt["sidak_ledger"].get(k)}}
            if seg == "llm_in_sample" and k in extra:
                m["detail"] = extra[k]
            rows.append(record(k, seg, v[seg], C.jsonable(m), data=DATA, note="XMACRO (block registered 9727ced)"))
    return rows


if __name__ == "__main__":
    out = main()
    print(len(out), "rows recorded")
