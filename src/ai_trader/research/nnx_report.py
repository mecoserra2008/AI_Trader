"""NNX stage 2 headline table from the recorded rows (research/hypotheses_results.jsonl, ids H-NNX-*).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.nnx_report
"""

from __future__ import annotations

import json

from ai_trader.research.hypotheses import results


def _f(x, nd=4):
    if x is None:
        return "-"
    try:
        return f"{float(x):+.{nd}f}" if abs(float(x)) < 1e3 else f"{float(x):.3g}"
    except (TypeError, ValueError):
        return str(x)


def headline() -> str:
    rows = [r for r in results() if r["id"].startswith("H-NNX-")]
    last: dict = {}
    for r in rows:
        last[(r["id"], r["segment"])] = r
    ids = sorted({k[0] for k in last}, key=lambda s: int(s.split("-")[-1]))
    out = ["| id | segment | estimate | 95% CI | p | Holm p | verdict |", "|---|---|---|---|---|---|---|"]
    for hid in ids:
        for seg in ("llm_in_sample", "clean_holdout"):
            r = last.get((hid, seg))
            if not r:
                continue
            m = r["metrics"]
            est, ci = m.get("headline_est"), m.get("headline_ci")
            out.append(f"| {hid} | {seg} | {_f(est)} | {('[' + _f(ci[0]) + ', ' + _f(ci[1]) + ']') if ci else '-'} | "
                       f"{_f(m.get('p'), 3)} | {_f(m.get('holm_p'), 3)} | {r['verdict']} |")
    return "\n".join(out)


if __name__ == "__main__":
    print(headline())
    print(json.dumps({"n": len([r for r in results() if r["id"].startswith("H-NNX-")])}))
