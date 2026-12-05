"""GX: decide H-GX-7 (delivery = 07:30-08:00 XAUT index mean) and H-GX-8 (Mon-08:00 option day variance > Sun-08:00) on the
public settlement history written by scripts/gx_facts.py (data/research/gx/facts/settlements.json). Registered rules only.

    .venv/Scripts/python.exe scripts/gx_settle_tests.py [--record]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
CUT = "2026-07-01"


def seg_rows(rows, seg):
    return [r for r in rows if (r["date"] < CUT) == (seg == "llm_in_sample")]


def h7(rows, seg):
    d = [abs(1e4 * math.log(r["delivery"] / r["index_twap_0730"])) for r in seg_rows(rows, seg) if "index_twap_0730" in r]
    k = sum(x <= 2.0 for x in d)
    n = len(d)
    lb = stats.binomtest(k, n).proportion_ci(0.95, method="exact").low if n else float("nan")
    d59 = [abs(1e4 * math.log(r["delivery"] / r["index_last_0759"])) for r in seg_rows(rows, seg) if "index_last_0759" in r]
    return {"n": n, "within_2bp": k, "share": k / n if n else None, "share_lb95": lb, "max_abs_bp": max(d) if d else None,
            "mean_abs_bp": sum(d) / n if n else None, "vs_0759_close_mean_abs_bp": sum(d59) / len(d59) if d59 else None}


def h8(moves, seg):
    mon = [m["r_bp"] for m in moves if m["weekday"] == "Mon" and (m["date"] < CUT) == (seg == "llm_in_sample")]
    sun = [m["r_bp"] for m in moves if m["weekday"] == "Sun" and (m["date"] < CUT) == (seg == "llm_in_sample")]
    sat = [m["r_bp"] for m in moves if m["weekday"] == "Sat" and (m["date"] < CUT) == (seg == "llm_in_sample")]
    out = {"n_mon": len(mon), "n_sun": len(sun), "n_sat": len(sat)}
    if len(mon) < 2 or len(sun) < 2:
        return out
    var = lambda x: sum((v - sum(x) / len(x)) ** 2 for v in x) / (len(x) - 1)  # noqa: E731
    out.update({"sd_mon_bp": math.sqrt(var(mon)), "sd_sun_bp": math.sqrt(var(sun)), "sd_sat_bp": math.sqrt(var(sat)) if len(sat) > 1 else None,
                "ratio": var(mon) / var(sun)})
    # Brown-Forsythe: |x - median| per group; two groups -> pooled t on the deviations, one-sided Mon > Sun
    med = lambda x: sorted(x)[len(x) // 2] if len(x) % 2 else sum(sorted(x)[len(x) // 2 - 1:len(x) // 2 + 1]) / 2  # noqa: E731
    zm = [abs(v - med(mon)) for v in mon]
    zs = [abs(v - med(sun)) for v in sun]
    t = stats.ttest_ind(zm, zs, equal_var=True, alternative="greater")
    out.update({"bf_t": float(t.statistic), "bf_p_one_sided": float(t.pvalue)})
    rng = random.Random(7)
    rs = []
    for _ in range(4000):
        a = [rng.choice(mon) for _ in mon]
        b = [rng.choice(sun) for _ in sun]
        vb = var(b)
        if vb > 0:
            rs.append(var(a) / vb)
    rs.sort()
    out.update({"ratio_ci95": [rs[int(0.025 * len(rs))], rs[int(0.975 * len(rs)) - 1]]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args()
    s = json.loads((ROOT / "data" / "research" / "gx" / "facts" / "settlements.json").read_text())
    res = {}
    for seg in ("llm_in_sample", "clean_holdout"):
        res[("H-GX-7", seg)] = h7(s["rows"], seg)
        res[("H-GX-8", seg)] = h8(s["moves"], seg)
    # verdicts by the registered rules
    i7, c7 = res[("H-GX-7", "llm_in_sample")], res[("H-GX-7", "clean_holdout")]
    v7 = "supports" if (i7["share"] or 0) >= 0.95 and (c7["share"] or 0) >= 0.95 else ("contradicts" if (c7["share"] or 0) < 0.80 else "inconclusive")
    i8, c8 = res[("H-GX-8", "llm_in_sample")], res[("H-GX-8", "clean_holdout")]
    if c8.get("bf_p_one_sided", 1) < 0.05 and i8.get("ratio", 0) > 1:
        v8 = "supports"
    elif c8.get("ratio_ci95", [0, 2])[1] < 1:
        v8 = "contradicts"
    else:
        v8 = "inconclusive"
    verdict_in = {"H-GX-7": "supports" if (i7["share"] or 0) >= 0.95 else "inconclusive",
                  "H-GX-8": "supports" if i8.get("ratio", 0) > 1 else "contradicts"}
    final = {"H-GX-7": v7, "H-GX-8": v8}
    for (hid, seg), m in res.items():
        v = final[hid] if seg == "clean_holdout" else verdict_in[hid]
        print(hid, seg, v, json.dumps(m))
        if a.record:
            from ai_trader.research import hypotheses
            hypotheses.record(hid, seg, v, m, note="GX stage 1, public settlement history since 2026-06-13 (scripts/gx_settle_tests.py)",
                              data="data/research/gx/facts/settlements.json")


if __name__ == "__main__":
    main()
