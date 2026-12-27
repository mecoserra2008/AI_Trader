"""XFUND result rows (descriptive): an llm_in_sample and a clean_holdout row per D-XFUND id with every table row and
descriptive block it covers, plus a pooled row for the D-XFUND-R screen.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.xfund.record
"""

from __future__ import annotations

import json
import math

from ai_trader.research.xfund import data as XD
from ai_trader.research.xfund import journal as J

IDS = {"D-XFUND-1": ["XF-DN", "XF-DN-30", "XF-ORACLE"], "D-XFUND-2": ["XF-DN-W"], "D-XFUND-3": ["CME-BASIS-BTC", "CME-BASIS-ETH"],
       "D-XFUND-4": ["CME-PERP-BTC", "CME-PERP-ETH"], "D-XFUND-5": []}
DESC = {"D-XFUND-2": ["XF-PER-COIN", "XF-W-PER-COIN", "XF-BASIS-HOURLY"], "D-XFUND-1": ["XF-BUCKETS"],
        "D-XFUND-4": ["CME-VS-BASISQ-BTC", "CME-VS-BASISQ-ETH", "CME-VS-PERP-BTC", "CME-VS-PERP-ETH"], "D-XFUND-5": ["LEADLAG-BTC", "LEADLAG-ETH"]}
KEYS = ("n", "gross", "cost", "margin", "margin_lo", "margin_hi", "screen_mean", "screen_lo", "risk_gross", "risk_margin",
        "gross_ann_pct_notional", "cost_ann_pct_notional", "margin_ann_pct_capital", "screen_ann_pct_capital", "screen_lo_ann_pct_capital",
        "first_day", "last_day")


def _clean(x):
    if isinstance(x, float):
        return None if not math.isfinite(x) else round(x, 7)
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


def _desc_seg(block: dict, key: str) -> dict:
    """The segment's part of a descriptive block (IS / HO keyed blocks), or the whole block for the IS row."""
    if key in block:
        return block[key]
    if key == "IS":
        return block
    return {}


def main() -> None:
    T = json.loads((XD.OUT / "table.json").read_text())
    rows = T["rows"]
    for hid, rids in IDS.items():
        for seg, key in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
            met = {"descriptive": True}
            for rid in rids:
                s = rows[rid]
                m = {k: s[key].get(k) for k in KEYS if k in s[key]}
                m["class"] = s["class"]
                m["unit"] = s["unit"]
                if key == "IS":
                    m["persistence"] = s["persistence"]
                    m["years"] = s["years"]
                    if "screen" in s:
                        m["screen"] = {k: s["screen"].get(k) for k in ("status", "failed", "S3_detail", "is_lo", "is_mean", "ho_n", "ho_mean")}
                        m["subrows"] = {k: v.get("status") for k, v in s.get("subrows", {}).items()}
                        m["dsr"] = T["dsr"].get(rid)
                    m["extra"] = {k: v for k, v in s["extra"].items() if k not in ("names",)}
                met[rid] = m
            for d in DESC.get(hid, []):
                blk = T["descriptive"].get(d, {})
                if d.endswith("PER-COIN"):
                    met[d] = blk.get("counts") if key == "IS" else {"see": "IS row (counts cover both segments)"}
                    if key == "IS" and "coins" in blk:
                        met[d + "-coins"] = {c: {sg: {kk: v[sg].get(kk) for kk in ("n", "ann_pct", "lo", "hi")} for sg in ("IS", "HO")}
                                             for c, v in blk["coins"].items()}
                elif d == "XF-BASIS-HOURLY":
                    met[d] = {k: v for k, v in blk.items() if k != "coins"} if key == "IS" else {"HO_median_coin": blk.get("HO_median_coin")}
                else:
                    met[d] = _desc_seg(blk, key)
            J.record(hid, seg, "inconclusive", _clean(met), note="descriptive (XFUND); see research/reports/xfund_2026-12-27.md",
                     data="data/research/xfund/table.json")
    ss = T["screen_summary"]
    J.record("D-XFUND-R", "pooled", "inconclusive", _clean({"descriptive": True, **ss, "dsr": T["dsr"],
             "rule": "D-PAY-R verbatim: S1 IS lower 80 % NW bound > 0 (after cash for C-cash / L); S2 HO point > 0 with min n; S3 persistence; sub-rows Bonferroni over six"}),
             note="screen result: 0 / 3 rows clear (XF-DN fails S1 S2 S3; CME-BASIS-BTC passes S1 and fails S2; CME-BASIS-ETH fails S1 S2); 0 sub-rows clear, 5 WATCH (HO-thin)",
             data="data/research/xfund/table.json")


if __name__ == "__main__":
    main()
