"""JUMPX: record verdicts (research/hypotheses_results.jsonl) from data/research/jumpx/eval/*.json.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.jumpx_record [--dry]
"""

from __future__ import annotations

import argparse
import json

from ai_trader.research import jumpx_data as J
from ai_trader.research.hypotheses import record

REPORT = "research/reports/jumpx_2026-12-20.md"
EV = J.OUT / "eval"
SEGS = ("llm_in_sample", "clean_holdout")


def L(n: str) -> dict:
    return json.loads((EV / f"{n}.json").read_text(encoding="utf-8"))


def _slim(d, depth=0):
    if isinstance(d, dict):
        return {k: _slim(v, depth + 1) for k, v in d.items() if k not in ("cov", "names", "reliability_is", "reliability_ho") and depth < 5}
    if isinstance(d, float):
        return round(d, 5)
    if isinstance(d, list) and len(d) > 12:
        return d[:12]
    return d


def rows() -> list[tuple]:
    out = []
    notes = {
        "h1": "WKND BTC_UP B2: FP_3/5/10 vs 0.5 and clustered sign test of R_24h, week-clustered, Holm over 4",
        "h2": "WKND B2-B3: BTC_UP coefficient in logit(FP_5) and OLS(R_24h %), band FE, week-clustered, one-sided",
        "h3": "WKND B2-B4 flow-sampled events: squeeze interactions A x B x C in logit(FP_5), Holm over 4 interaction terms, joint Wald",
        "h4": "WKND B2-B4 book-sampled events: QR of MFE_24h/sigma on book thinness, tau 0.5/0.9, week-cluster bootstrap",
        "h5": "B2-B3 all windows: WKND coefficient in logit(FP_5) and OLS(R_24h %), BTC_UP and band controls, one-sided",
        "h6": "L2 logit FP_5 (grouped purged week CV, Brier skill vs band x window base rate) + linear QR of MFE_24h / MFE_sun",
        "h7": "WKND B2-B5 give-back median with week-cluster bootstrap CI vs [0.30, 0.55]; BTC_UP difference",
    }
    for h, note in notes.items():
        d = L(h)
        m = {"tests": _slim(d.get("tests", {k: v for k, v in d.items() if k not in ("verdict",)}))}
        for k in ("registered_holdout_same_way", "registered_holdout_sign_pos", "registered_holdout", "registered_holdout_sign",
                  "direction_label", "inside", "pinball_improves"):
            if k in d:
                m[k] = d[k]
        if h == "h6":
            m = {k: _slim(d[k]) for k in ("is_fp5", "ho_fp5", "qr", "pinball_improves", "registered_holdout") if k in d}
        for seg in SEGS:
            out.append((f"H-JUMPX-{h[1:]}", seg, d["verdict"][seg], m, f"JUMPX ({REPORT}); {note}", f"data/research/jumpx/eval/{h}.json"))
    s2p = EV / "s2.json"
    s2 = json.loads(s2p.read_text(encoding="utf-8")) if s2p.exists() else {}
    for k in ("S1", "S2"):
        r = s2.get(k)
        for seg in SEGS:
            if r is None or r.get("status") == "not run (gate)":
                gate = (r or {}).get("gate", "gate not met")
                out.append((f"H-JUMPX-{k}", seg, "inconclusive", {"gate": gate}, f"Not run (gate): {gate}", ""))
            else:
                out.append((f"H-JUMPX-{k}", seg, r["verdict"][seg], _slim(r.get("metrics", {})), f"JUMPX stage 2 ({REPORT})",
                            "data/research/jumpx/eval/s2.json"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    for hid, seg, verdict, m, note, data in rows():
        if a.dry:
            print(hid, seg, verdict, len(json.dumps(m, default=float)))
        else:
            record(hid, seg, verdict, json.loads(json.dumps(m, default=float)), note=note, data=data)
    print("ok")


if __name__ == "__main__":
    main()
