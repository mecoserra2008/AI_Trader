"""Record the XSEQ verdicts (research/hypotheses_results.jsonl) from data/research/xseq/{stats,book}.json.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.xseq_record
"""

from __future__ import annotations

import json

from ai_trader.research.hypotheses import record
from ai_trader.research.xseq_data import OUT

REPORT = "research/reports/xseq_2026-12-21.md"
DATA = f"data/research/xseq (monthly / weekly panels, stats.json, pred_*.parquet, book.json); {REPORT}"
SEGS = ("llm_in_sample", "clean_holdout")


def _slim(d: dict, seg: str) -> dict:
    return {k: v[seg] for k, v in d.items() if isinstance(v, dict) and seg in v}


def main() -> None:
    st = json.loads((OUT / "stats.json").read_text(encoding="utf-8"))
    cov = st["coverage"]
    for hid, key in (("H-XSEQ-1", "cells"), ("H-XSEQ-2", "signals"), ("H-XSEQ-3", "cells")):
        r = st[hid]
        for seg in SEGS:
            m = {"coverage": cov, key: _slim(r[key], seg)}
            if hid == "H-XSEQ-1":
                m["fama_macbeth"] = _slim(r["fm"], seg)
                m["deciles_ew"] = {k: v.get(seg) for k, v in r["deciles"].items()}
                m["best_cell"] = r.get("best_cell")
            if hid == "H-XSEQ-2":
                m["joint"] = r["joint"].get(seg)
                m["best_signal"] = r.get("best_signal")
            if hid == "H-XSEQ-3":
                m["reliability"] = {c: v.get(seg) for c, v in r["reliability"].items()}
            note = {"H-XSEQ-1": "monthly decile L/S on U_US, open-to-open, net of 5 bp per side; Holm over a/b/c x VW/EW (IS); HO test of the best IS-passing cell (D7a one-sided)",
                    "H-XSEQ-2": "weekly FM of next-week return relative to the in-house VW index; Holm over rev / RSI x index / sector (IS, two-sided); HO same sign + one-sided p",
                    "H-XSEQ-3": "ridge walk-forward score (fit on U_US, refit monthly, purged); IC one-sided NW; Holm over horizon x universe; U_BY survivor / attention-biased"}[hid]
            record(hid, seg, r["verdict"][seg], m, note=note, data=DATA)
    bp = OUT / "book.json"
    if st.get("gate_S1") and bp.exists():
        b = json.loads(bp.read_text(encoding="utf-8"))
        for seg in SEGS:
            m = {"selected": b["selected"], "primary": b["primary"], "checks": b["checks"], "dsr": b["dsr"], "pbo": b["pbo"],
                 "vs_baseline_IS": b["vs_baseline_IS"], "vs_baseline_HO": b["vs_baseline_HO"],
                 "variants": {n: {"net": v["net"][seg], "decomp_pct_yr": v["decomp_IS_pct_yr" if seg == SEGS[0] else "decomp_HO_pct_yr"]}
                              for n, v in b["variants"].items()},
                 "baseline": b["baseline"]["net"][seg], "us_reference": {k: v.get(seg) for k, v in b["us_reference"].items()}}
            record("H-XSEQ-S1", seg, b["verdict"][seg], m, note="std rule; U_BY = 2026 survivor / attention selection (biased upward for long legs); "
                   "QQQ hedge; taker 5.5 bp + DCXT half-spread; realised funding else 10 %/yr on longs", data=DATA)
    else:
        for seg in SEGS:
            record("H-XSEQ-S1", seg, "inconclusive", {"gate": False, "reason": "no llm_in_sample 'supports' among H-XSEQ-1..3"},
                   note="not run: registered gate closed (verdict field = inconclusive by convention)", data=DATA)


if __name__ == "__main__":
    main()
